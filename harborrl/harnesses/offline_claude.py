"""Pinned native Claude executable deployment, without package-manager fallback."""
import asyncio
import hashlib
import json
import os
import secrets
import shlex
import threading
from pathlib import Path

from harbor.agents.installed.claude_code import ClaudeCode

from harborrl.harnesses import agent_install
from harborrl.trajectories.native import publish


def binary_checksum(binary, cancelled=None):
    with binary.open('rb') as source:
        if cancelled is None:
            return hashlib.file_digest(source, 'sha256').hexdigest()
        stamp = file_stamp(source)
        checksum = hashlib.sha256()
        while not cancelled.is_set():
            block = source.read(1024 * 1024)
            if not block:
                return stamp, checksum.hexdigest()
            checksum.update(block)


def file_stamp(source):
    # Use handle metadata both times. Windows path stat and fstat can
    # report different ctime values even for the same unchanged file.
    info = os.fstat(source.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class PendingChecksum:
    """One local read owned by the creating environment until install or stop."""

    def __init__(self, lock, sandbox):
        self.lock = dict(lock)
        self.sandbox = sandbox
        self.cancelled = threading.Event()
        self.future = asyncio.get_running_loop().run_in_executor(
            None, binary_checksum, Path(lock['binary']), self.cancelled)

    def cancel(self):
        # Cancelling a Future alone cannot interrupt an executor thread. Only
        # the file and stop flag reach the worker, never the SDK or sandbox.
        self.cancelled.set()
        if not self.future.cancel() and not self.future.cancelled():
            self.future.exception()  # Observe errors even when installation was skipped.

    async def consume(self, lock, environment):
        try:
            stamp, checksum = await self.future
            if (environment._pending_checksum is not self or self.sandbox is not environment._sandbox
                    or self.lock != lock):
                raise ValueError('offline checksum owner or installation mismatch')
            with Path(lock['binary']).open('rb') as source:
                if stamp != file_stamp(source):
                    raise ValueError('offline Claude binary changed during preparation')
            return checksum
        finally:
            if environment._pending_checksum is self:
                environment._pending_checksum = None
            self.cancel()


class TokenOnlyClaudeCode(ClaudeCode):
    """Keep Harbor's token accounting and leave monetary metrics unset."""

    def _estimate_step_costs(self, steps):
        # Harbor invokes this hook for every trajectory, before reading the CLI total.
        return None

    def _parse_total_cost_from_stream_json(self):
        return None


class OfflineClaudeCode(TokenOnlyClaudeCode):
    def __init__(self, *args, installation, **kwargs):
        self.installation = installation
        super().__init__(*args, **kwargs)

    async def _batch_install(self, environment, binary=None):
        lock = self.installation
        script = Path(agent_install.__file__).read_text(encoding='utf-8')
        name = lock['binary'] if binary is None else '.upload-' + secrets.token_hex(16)

        async def invoke(mode):
            command = shlex.join(['python3', '-I', '-S', '-c', script, mode, name, lock['sha256'], lock['version']])
            result = await environment.exec(command)
            if type(result.return_code) is not int or result.return_code != 0:
                raise ValueError(f'offline Claude {mode} failed')
            receipt = json.loads(result.stdout or '')
            system = receipt.get('platform') if isinstance(receipt, dict) else None
            if (not isinstance(system, dict) or system.get('system') != 'Linux'
                    or system.get('machine') != 'x86_64' or not str(system.get('libc')).startswith('glibc ')):
                raise ValueError('invalid offline installation platform')
            return receipt, agent_install.checked_path(system.get('home')) / '.local/bin'

        if binary is not None:
            _, folder = await invoke('prepare')
            await environment.upload_file(binary, str(folder / name / 'upload'))
        else:
            agent_install.checked_path(name, image=True)
        receipt, installed = await invoke(lock['mode'])
        if (binary is not None and installed != folder) or receipt != {
                'mode': lock['mode'], 'version': lock['version'], 'sha256': lock['sha256'],
                'target': str(installed / 'claude'), 'platform': receipt['platform']}:
            raise ValueError('offline Claude installation receipt mismatch')
        publish(self.logs_dir / 'offline-installation.json', receipt)

    async def install(self, environment):
        lock = self.installation
        if lock['mode'] == 'image_binary':
            return await self._batch_install(environment)
        binary = Path(lock['binary'])
        pending = getattr(environment, '_pending_checksum', None)
        if pending is None:
            checksum = await asyncio.to_thread(binary_checksum, binary)
        else:
            checksum = await pending.consume(lock, environment)
        if checksum != lock['sha256']:
            raise ValueError('offline Claude binary checksum mismatch')
        if lock.get('batch_install') is True:
            return await self._batch_install(environment, binary)
        # Harbor invokes Claude with this HOME-local prefix on every command.
        probe = ('import json, os, platform; print(json.dumps(dict('
                 'system=platform.system(), machine=platform.machine(), '
                 'libc=os.confstr("CS_GNU_LIBC_VERSION"), home=os.environ.get("HOME", ""))))')
        result = await environment.exec('python3 -c ' + shlex.quote(probe))
        try:
            system = json.loads(result.stdout or '')
        except ValueError:
            system = {}
        if (result.return_code or system.get('system') != 'Linux' or system.get('machine') != 'x86_64'
                or not str(system.get('libc', '')).startswith('glibc ')):
            raise ValueError('offline binary requires Linux x86_64 glibc and a writable HOME')
        home = system.get('home', '')
        agent_install.checked_path(home)
        target = home + '/.local/bin/claude'
        staging = target + '.harborrl-upload'
        result = await environment.exec('mkdir -p ' + shlex.quote(home + '/.local/bin'))
        if result.return_code:
            raise ValueError('agent tool directory is not writable')
        await environment.upload_file(binary, staging)
        command = (f'printf "%s  %s\\n" {shlex.quote(lock["sha256"])} {shlex.quote(staging)} | sha256sum -c -'
                   f' && chmod 755 {shlex.quote(staging)} && mv {shlex.quote(staging)} {shlex.quote(target)}')
        result = await environment.exec(command)
        if result.return_code:
            raise ValueError('offline Claude installation checksum/permissions failed')
        result = await environment.exec(f'{shlex.quote(target)} --version')
        version = (result.stdout or '').strip().split()
        if result.return_code or not version or version[0] != lock['version']:
            raise ValueError('offline Claude installation/version probe failed')
        publish(self.logs_dir / 'offline-installation.json', {
            'version': lock['version'], 'sha256': lock['sha256'], 'target': target,
            'platform': system, 'mode': lock['mode']})
