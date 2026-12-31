"""Batch only missing type hints during one unfiltered Harbor log download."""
import asyncio
import re
import shlex
from contextvars import ContextVar

from harborrl.profiling import Span


_TYPES = ContextVar('harborrl_log_types', default=None)
_DEADLINE = 10
# No file contents pass through stdout. Open each directory without following
# links, and keep failures associated with their original search entry.
_PROBE = '''import os, stat, sys
fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
for part in ('logs', sys.argv[1]):
    child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
    os.close(fd)
    fd = child
for name in sys.argv[2:]:
    try:
        mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
        kind = 'D' if stat.S_ISDIR(mode) else 'F' if stat.S_ISREG(mode) else 'X'
        if stat.S_ISLNK(mode):
            kind = 'E'
    except OSError:
        kind = 'E'
    sys.stdout.write(kind)
'''


async def _probe(env, root):
    query = env._load_opensandbox()['SearchEntry'](path=root, pattern='**')
    entries = await env._sandbox.files.search(query)
    paths = []
    for entry in entries:
        path = entry.path
        if (type(path) is not str or not path.startswith(root + '/') or '\\' in path
                or not path.isprintable() or any(part in ('', '.', '..') for part in path.split('/')[1:])):
            raise ValueError('unsafe sandbox log entry')
        name = path[len(root) + 1:]
        kind = str(getattr(entry, 'entry_type', '')).lower()
        if kind.endswith(('directory', 'file')) or '/' in name:
            continue
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}', name):
            continue
        paths.append(path)
        if len(paths) > 64 or path in paths[:-1]:
            return {}
    if len(paths) < 2:
        return {}
    command = shlex.join(['python3', '-I', '-S', '-c', _PROBE, root.split('/')[-1],
                          *(p[len(root) + 1:] for p in paths)])
    with Span('harbor.logs.probe', entries=len(paths)):
        result = await env.exec(command=command, timeout_sec=_DEADLINE, user=None)
    out = result.stdout
    if (type(result.return_code) is not int or result.return_code or result.stderr != ''
            or type(out) is not str or len(out) != len(paths) or not re.fullmatch('[DFXE]+', out)):
        raise RuntimeError('invalid sandbox log type response')
    if 'E' in out:
        raise RuntimeError(f'sandbox log type check failed at entry {out.index("E")}')
    return dict(zip(paths, out, strict=True))


def _lookup(env, path, user):
    batch = _TYPES.get()
    if (batch and user is None and type(path) is str and batch[0] == id(env)
            and batch[1] == id(asyncio.current_task())):
        return batch[2].get(path)
    return None


class BatchLogTypes:
    async def download_dir(self, source_dir, target_dir):
        kinds = {}
        if (self.cfg.get('batch_log_types') is True and type(source_dir) is str
                and source_dir in ('/logs/agent', '/logs/verifier') and self._sandbox
                and self.capabilities.mounted is False and getattr(self.os, 'value', self.os) == 'linux'):
            async with asyncio.timeout(_DEADLINE):
                kinds = await _probe(self, source_dir)
        token = _TYPES.set((id(self), id(asyncio.current_task()), kinds) if kinds else None)
        try:
            return await super().download_dir(source_dir=source_dir, target_dir=target_dir)
        finally:
            kinds.clear()
            _TYPES.reset(token)

    async def is_dir(self, path, user=None):
        kind = _lookup(self, path, user)
        return kind == 'D' if kind else await super().is_dir(path, user=user)

    async def is_file(self, path, user=None):
        kind = _lookup(self, path, user)
        return kind == 'F' if kind else await super().is_file(path, user=user)
