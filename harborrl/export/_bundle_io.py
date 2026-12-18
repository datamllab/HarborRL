"""Bounded, local file operations for Native IR bundles."""
from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path


class BundleError(ValueError):
    """A diagnostic safe to report without exposing paths or trajectory data."""


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BundleError("duplicate JSON key")
        result[key] = value
    return result


def _integer(text):
    if len(text) > 128:
        raise BundleError("JSON integer exceeds size limit")
    return int(text)


def _nonfinite(_):
    raise BundleError("nonfinite JSON value")


def decode(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique,
                      parse_int=_integer, parse_constant=_nonfinite)


def _check(path, kind):
    info = path.lstat()
    if (not kind(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise BundleError("unexpected file type or symbolic link")
    return info


def local_path(value, *, directory=False, create=False):
    """Check ancestors without resolving links or normalizing traversal away."""
    path = Path(value)
    if ".." in path.parts or (os.name == "nt" and (
        path.drive.startswith("\\\\") or any(
            ":" in part or part.endswith((".", " ")) for part in path.parts if part != path.anchor
        )
    )):
        raise BundleError("unsafe bundle path")
    path = path.absolute()
    for parent in reversed(path.parents):
        _check(parent, stat.S_ISDIR)
    if create:
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            raise BundleError("bundle destination already exists") from None
    if directory or create:
        _check(path, stat.S_ISDIR)
    return path


def read_bytes(path, limit):
    info = _check(path, stat.S_ISREG)
    if not 0 < info.st_size <= limit:
        raise BundleError("empty file or file size limit exceeded")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise BundleError("file changed while opening")
        data = stream.read(info.st_size + 1)
    if len(data) != info.st_size:
        raise BundleError("file changed while reading")
    return data


def check_entries(root, expected):
    remaining = set(expected)
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name == "receipts":
                _check(root / entry.name, stat.S_ISDIR)
            elif entry.name in remaining:
                remaining.remove(entry.name)
            else:
                raise BundleError("unexpected bundle entry")
    if remaining:
        raise BundleError("incomplete bundle")


def _save(stream, data):
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())


def write_new(path, data):
    with path.open("xb") as stream:
        _save(stream, data)


def _match_receipt(path, data):
    try:
        if read_bytes(path, len(data)) == data:
            return
    except BundleError:
        pass
    raise BundleError("conflicting immutable receipt")


def publish_once(path, data, *, receipt=False):
    """Link a complete record exclusively, comparing bounded bytes on replay."""
    if receipt:
        try:
            return _match_receipt(path, data)
        except FileNotFoundError:
            pass
    fd, pending = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            _save(stream, data)
        try:
            os.link(pending, path)
        except FileExistsError:
            if not receipt:
                raise BundleError("bundle already committed") from None
            _match_receipt(path, data)
    finally:
        os.unlink(pending)
