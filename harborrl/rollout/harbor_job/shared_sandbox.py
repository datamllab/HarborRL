"""Single-host Hub admission. Keep the private local directory across worker restarts.

A lease is durable before launch. Its flock only distinguishes an active owner
from cleanup debt. Never rotate the directory or change deployment settings until
all pullers are stopped and every outstanding allocation is independently cleared.
"""
import asyncio
import json
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from harborrl.trajectories.native import digest, publish, read_json

from .reliability import CleanupUnresolved
from .sandbox_config import task_binding, validate_sandbox


DIRECTORY = 'HARBORRL_SANDBOX_ADMISSION_DIR'


def worker_sandbox(requested):
    """Only worker environment selects the pool and its complete runtime lock."""
    directory = os.environ.get(DIRECTORY)
    if directory is None:
        return requested or None, None
    if not Path(directory).is_absolute():
        raise ValueError(f'{DIRECTORY} requires an absolute directory')
    try:
        deployed = json.loads(os.environ['HARBORRL_NATIVE_SANDBOX'])
        cfg = validate_sandbox(deployed)
    except (KeyError, ValueError, TypeError, OSError):
        raise ValueError('invalid worker HARBORRL_NATIVE_SANDBOX') from None
    if requested is not None and digest(requested) not in {digest(deployed), digest(cfg)}:
        raise ValueError('sandbox differs from worker deployment')
    return cfg, SharedSandboxAdmission(directory, cfg)


def _private_directory(directory):
    if sys.platform != 'linux':
        raise RuntimeError('shared sandbox admission requires Linux local storage')
    directory = Path(directory)
    if not directory.is_absolute() or directory.resolve() != directory:
        raise ValueError('canonical absolute sandbox admission directory required')
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError('sandbox admission requires a private worker-owned directory')
    # Match the actual mount, including bind mounts, rather than guessing by path prefix.
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fields = Path(f'/proc/self/fdinfo/{fd}').read_text().splitlines()
        mount = next(line.split()[1] for line in fields if line.startswith('mnt_id:'))
        entries = Path('/proc/self/mountinfo').read_text().splitlines()
        filesystem = next(line.split(' - ', 1)[1].split()[0] for line in entries
                          if line.startswith(mount + ' '))
    finally:
        os.close(fd)
    if filesystem not in {'ext4', 'xfs', 'btrfs', 'overlay', 'zfs', 'tmpfs'}:
        raise ValueError('unsupported sandbox admission filesystem')
    return directory


def _try_lock(handle):
    import fcntl
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


async def _wait(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('shared sandbox admission deadline exceeded')
    await asyncio.sleep(min(.05, remaining))


def _resolved(record):
    from .reconcile import cleanup_resolved

    root = Path(record['root'])
    if not cleanup_resolved(root):
        return False
    lifecycle = read_json(root / 'runner/sandbox-lifecycle.json')
    owner = read_json(root / 'runner-process.json')
    if (lifecycle.get('admission_id') != record['id']
            or lifecycle.get('runtime_digest') != record['runtime_digest']
            or owner.get('attempt_id') != record['attempt_id']
            or lifecycle.get('state') == 'creation_unknown'):
        return False
    if lifecycle.get('sandbox_id'):
        return lifecycle.get('image') == record['image']
    return (lifecycle.get('state') in {'pending', 'waiting', 'reserved'}
            and not (root / 'runner/sandbox-creating').exists())


class SharedSandboxAdmission:
    def __init__(self, directory, cfg):
        self.directory = _private_directory(directory)
        self.runtime_digest = digest(cfg)
        self.cfg = cfg

    @asynccontextmanager
    async def _mutex(self, deadline):
        fd = os.open(self.directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            while not _try_lock(fd):
                await _wait(deadline)
            if time.monotonic() >= deadline:
                raise TimeoutError('shared sandbox admission deadline exceeded')
            yield fd
        finally:
            os.close(fd)

    def _available(self, binding, fd):
        policy = self.directory / 'runtime.json'
        if not policy.exists():
            publish(policy, {'runtime_digest': self.runtime_digest})
        if read_json(policy) != {'runtime_digest': self.runtime_digest}:
            raise ValueError('shared sandbox deployment drift')
        live = same_image = starting = 0
        for path in list(self.directory.iterdir()):
            if path.suffix != '.lease':
                continue
            record = read_json(path)
            if record['runtime_digest'] != self.runtime_digest or record['id'] != path.stem:
                raise CleanupUnresolved('invalid shared sandbox lease')
            with path.open('rb') as owner:
                if _try_lock(owner):
                    # Even a dead puller may have a running child or an in-flight POST.
                    if not _resolved(record):
                        raise CleanupUnresolved(f'unresolved shared sandbox lease {path.stem}')
                    path.unlink()
                    os.fsync(fd)
                    continue
            live += 1
            same_image += record['image'] == binding['image']
            ready = Path(record['root']) / 'runner/sandbox-ready.json'
            if not ready.is_file() or read_json(ready) != {'admission_id': record['id']}:
                starting += 1
        return (live < self.cfg['max_live_instances']
                and same_image < binding['max_live_instances']
                and starting < self.cfg['startup_concurrency'])

    @asynccontextmanager
    async def lease(self, task_path, root, attempt_id):
        if digest(self.cfg) != self.runtime_digest:
            raise ValueError('worker sandbox configuration changed')
        binding = task_binding(self.cfg, task_path)
        record = {'id': secrets.token_hex(16), 'root': str(Path(root).resolve()),
                  'attempt_id': attempt_id, 'image': binding['image'], 'runtime_digest': self.runtime_digest}
        path = self.directory / (record['id'] + '.lease')
        deadline = time.monotonic() + self.cfg['create_timeout_s']
        owner = None
        try:
            while owner is None:
                async with self._mutex(deadline) as fd:
                    if self._available(binding, fd):
                        publish(path, record)
                        owner = path.open('rb')
                        if not _try_lock(owner):
                            raise CleanupUnresolved('shared sandbox lease ownership conflict')
                if owner is None:
                    await _wait(deadline)
            try:
                yield {'id': record['id'], 'image': record['image']}
            finally:
                resolved = _resolved(record)
                if resolved:
                    async with self._mutex(time.monotonic() + self.cfg['cleanup_timeout_s']) as fd:
                        path.unlink()
                        os.fsync(fd)
                else:
                    # A failed launch may have no runner evidence at all. Preserve the
                    # original error and any more specific notice. The lease is durable.
                    notice = Path(record['root']) / 'cleanup-required.json'
                    if not notice.exists():
                        with suppress(OSError, ValueError):
                            publish(notice, {'admission_id': record['id'],
                                             'reason': 'Shared sandbox cleanup unverified'})
            if not resolved:
                raise CleanupUnresolved(f'unresolved shared sandbox lease {path.stem}')
        finally:
            if owner is not None:
                owner.close()
