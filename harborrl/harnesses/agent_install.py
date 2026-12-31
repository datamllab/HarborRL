"""Standalone stdlib installer sent to the sandbox via python3 -I -S -c."""
import hashlib
import json
import os
import platform
import re
import secrets
import stat
import subprocess
import sys
from contextlib import contextmanager, suppress
from pathlib import PurePosixPath


def checked_path(value, *, image=False):
    if (not isinstance(value, str) or not value.startswith('/') or value.startswith('//')
            or value == '/' or not value.isprintable() or '\\' in value
            or str(PurePosixPath(value)) != value or '..' in PurePosixPath(value).parts
            or (image and not re.fullmatch(r'/opt/(?:[\w-]+/)*[\w-][\w.-]*', value, re.ASCII))):
        raise ValueError('invalid agent image path or HOME')
    return PurePosixPath(value)


@contextmanager
def directory(path, create=False):
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open('/', flags)
    try:
        for part in path.parts[1:]:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, 0o755, dir_fd=fd)
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def install(source, destination, expected, image):
    with directory(source.parent) as parent, directory(destination, create=True) as target:
        fd = os.open(source.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
        with os.fdopen(fd, 'rb') as src:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= 512 << 20:
                raise ValueError('invalid Claude binary')
            if image and not os.fstatvfs(fd).f_flag & os.ST_RDONLY:
                raise ValueError('image binary requires a read-only mount')
            name = '.claude-' + secrets.token_hex(16)
            out = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=target)
            try:
                checksum = hashlib.sha256()
                with os.fdopen(out, 'wb') as dst:
                    while block := src.read(1 << 20):
                        if dst.tell() + len(block) > info.st_size:
                            raise ValueError('binary changed during installation')
                        checksum.update(block)
                        dst.write(block)
                    if dst.tell() != info.st_size or checksum.hexdigest() != expected:
                        raise ValueError('offline Claude binary checksum mismatch')
                    dst.flush()
                    os.fchmod(out, 0o755)
                os.replace(name, 'claude', src_dir_fd=target, dst_dir_fd=target)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=target)
            if not image:
                os.unlink(source.name, dir_fd=parent)


def run(mode, name, expected, version):
    if mode not in ('prepare', 'offline_binary', 'image_binary') or (
            mode != 'image_binary' and not re.fullmatch(r'\.upload-[0-9a-f]{32}', name)):
        raise ValueError('invalid Claude staging path')
    home = checked_path(os.environ['HOME'])
    system = dict(system=platform.system(), machine=platform.machine(),
                  libc=os.confstr('CS_GNU_LIBC_VERSION'), home=str(home))
    if system['system'] != 'Linux' or system['machine'] != 'x86_64' or not system['libc'].startswith('glibc '):
        raise ValueError('unsupported platform')
    destination = home / '.local/bin'
    if mode == 'prepare':
        with directory(destination, create=True) as fd:
            # The SDK receives a fresh private directory, never an existing link.
            os.mkdir(name, 0o700, dir_fd=fd)
        return {'platform': system}
    image = mode == 'image_binary'
    source = checked_path(name, image=True) if image else destination / name / 'upload'
    install(source, destination, expected, image)
    if not image:
        with directory(destination) as fd:
            os.rmdir(name, dir_fd=fd)
    target = str(destination / 'claude')
    probe = subprocess.run([target, '--version'], check=True, stdout=subprocess.PIPE, timeout=30)
    if probe.stdout.split()[:1] != [version.encode()]:
        raise ValueError('offline Claude version mismatch')
    return dict(platform=system, target=target, version=version, sha256=expected, mode=mode)


if __name__ == '__main__':
    print(json.dumps(run(*sys.argv[1:])))
