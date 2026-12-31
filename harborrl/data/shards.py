"""Local text indexes with bounded JSONL shards and resumable iteration.

    index_dataset("rows.csv", "index", source="example", license="MIT", input_column="q")
    reader = ShardReader("index")
    first = next(reader)
    remaining = ShardReader("index", cursor=reader.cursor)

The dataset digest covers normalized UTF-8 records in input order, independent
of the input path, column names, format and shard boundaries. The cursor names
that digest and the next zero-based row. Treat a published directory as immutable.
Checksums detect damage, not an untrusted publisher replacing the entire index.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sqlite3
import stat
import struct
import tempfile
from bisect import bisect_right
from contextlib import closing
from pathlib import Path

from harborrl.data._records import _text, decode_object, decode_sample, encode_line, samples
from harborrl.trajectories.native import digest

DEFAULT_SHARD_ROWS = 4096
DEFAULT_SHARD_BYTES = 4 * 1024 * 1024
MAX_ROW_BYTES = 128 * 1024
_MAX_SHARD_BYTES = 16 * 1024 * 1024
_MAX_SHARD_ROWS = 65536
_MAX_MANIFEST = 2 * MAX_ROW_BYTES
_SCHEMA = "text-shards-v1"
# Fixed-width entries allow binary search even when the byte budget cuts a shard short.
# First row, row count, byte length, SHA-256. Filenames are derived, never supplied.
_ENTRY = struct.Struct(">QII32s")


def _bounded(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")


def _limits(shard_rows, shard_bytes, max_row_bytes):
    _bounded(shard_rows, "shard_rows", _MAX_SHARD_ROWS)
    _bounded(shard_bytes, "shard_bytes", _MAX_SHARD_BYTES)
    _bounded(max_row_bytes, "max_row_bytes", MAX_ROW_BYTES)


def _check_link(path):
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode) or
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Symlinks and reparse points are not allowed: {path}")
    return info


def _local_path(value):
    path = Path(value)
    if ".." in path.parts or path.drive.startswith("\\\\"):
        raise ValueError("Expected a local path without traversal")
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        try:
            _check_link(part)
        except FileNotFoundError:
            break
    return path


def _open_file(path):
    if not stat.S_ISREG(_check_link(path).st_mode):
        raise ValueError(f"Expected a regular file: {path.name}")
    return path.open("rb")


def _new_output(path):
    output = _local_path(path)
    if output.exists():
        raise ValueError(f"Output must be a new directory: {output}")
    return output


def _shard_name(number):
    return f"part-{number:08d}.jsonl"


def _write_shards(root, records, ids, shard_rows, shard_bytes):
    ids.execute("CREATE TABLE ids (id TEXT PRIMARY KEY, line INTEGER) WITHOUT ROWID")
    content = hashlib.sha256()
    table = hashlib.sha256()
    total = number = 0
    pending = next(records, None)
    if pending is None:
        raise ValueError("Empty sample source")
    with (root / "shards.idx").open("xb") as index:
        while pending is not None:
            checksum = hashlib.sha256()
            count = size = 0
            with (root / _shard_name(number)).open("xb") as shard:
                while pending is not None and count < shard_rows:
                    line, sample_id, raw = pending
                    if len(raw) > shard_bytes:
                        raise ValueError(f"line {line}: sample exceeds shard byte budget")
                    if size + len(raw) > shard_bytes:
                        break
                    try:
                        ids.execute("INSERT INTO ids VALUES (?, ?)", (sample_id, line))
                    except sqlite3.IntegrityError as exc:
                        first, = ids.execute("SELECT line FROM ids WHERE id = ?", (sample_id,)).fetchone()
                        raise ValueError(f"line {line}: duplicate sample_id (first line {first})") from exc
                    shard.write(raw)
                    checksum.update(raw)
                    content.update(raw)
                    size += len(raw)
                    count += 1
                    pending = next(records, None)
            entry = _ENTRY.pack(total, count, size, checksum.digest())
            index.write(entry)
            table.update(entry)
            total += count
            number += 1
    return dict(count=total, shard_count=number, dataset_digest=content.hexdigest(),
                index_sha256=table.hexdigest())


def index_dataset(input_path, output, *, source: str, license: str, file_format=None,
                  id_column=None, input_column=None, target_column=None, split_column=None,
                  shard_rows=DEFAULT_SHARD_ROWS, shard_bytes=DEFAULT_SHARD_BYTES,
                  max_row_bytes=MAX_ROW_BYTES) -> dict:
    """Index one UTF-8 JSONL or CSV file into a new directory and return its summary.

    Column options select top-level fields. Absent IDs are derived from the
    normalized record, including provenance. Optional target and split values
    may be absent, null or empty. Both raw and encoded rows must fit the budget.
    """
    path = _local_path(input_path)
    output = _new_output(output)
    file_format = path.suffix.lower()[1:] if file_format is None else file_format
    if file_format not in ("jsonl", "csv"):
        raise ValueError("Expected JSONL or CSV input, specify --format jsonl or csv")
    _limits(shard_rows, shard_bytes, max_row_bytes)
    _text(source, "source")
    _text(license, "license")
    columns = dict(id=id_column, input=input_column, target=target_column, split=split_column)
    for field, column in columns.items():
        if column is not None:
            _text(column, f"{field}_column")
    with _open_file(path) as stream:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".index-") as staging:
            root = Path(staging) / "dataset"
            root.mkdir()
            records = samples(stream, file_format, max_row_bytes, columns, source, license)
            with closing(sqlite3.connect(Path(staging) / "ids.sqlite")) as ids:
                info = _write_shards(root, records, ids, shard_rows, shard_bytes)
            info.update(schema_version=_SCHEMA, source=source, license=license,
                        shard_rows=shard_rows, shard_bytes=shard_bytes, max_row_bytes=max_row_bytes)
            info["manifest_digest"] = digest(info)
            (root / "manifest.json").write_bytes(encode_line(info))
            root.rename(_new_output(output))
    return info


def _manifest(root):
    with _open_file(root / "manifest.json") as stream:
        raw = stream.read(_MAX_MANIFEST + 1)
    if len(raw) > _MAX_MANIFEST:
        raise ValueError("Oversized manifest")
    info = decode_object(raw)
    expected = {"schema_version", "count", "shard_count", "dataset_digest", "index_sha256",
                "source", "license", "shard_rows", "shard_bytes", "max_row_bytes"}
    checksum = info.pop("manifest_digest", None)
    if set(info) != expected or info["schema_version"] != _SCHEMA or checksum != digest(info):
        raise ValueError("Invalid manifest schema or checksum")
    _limits(info["shard_rows"], info["shard_bytes"], info["max_row_bytes"])
    _bounded(info["count"], "count", 2**63 - 1)
    _bounded(info["shard_count"], "shard_count", info["count"])
    for name in ("source", "license", "dataset_digest", "index_sha256"):
        _text(info[name], name)
    for name in ("dataset_digest", "index_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", info[name]):
            raise ValueError(f"Invalid manifest {name}")
    return dict(info, manifest_digest=checksum)


def _entry(stream, number, info):
    stream.seek(number * _ENTRY.size)
    raw = stream.read(_ENTRY.size)
    if len(raw) != _ENTRY.size:
        raise ValueError(f"Missing index entry for {_shard_name(number)}")
    start, count, size, checksum = _ENTRY.unpack(raw)
    if (not 1 <= count <= info["shard_rows"] or not 1 <= size <= info["shard_bytes"]
            or start + count > info["count"] or (number == 0 and start != 0)
            or (number == info["shard_count"] - 1 and start + count != info["count"])):
        raise ValueError(f"Invalid index entry for {_shard_name(number)}")
    return start, count, size, checksum


def _locate(root, info, offset):
    with _open_file(root / "shards.idx") as index:
        if os.fstat(index.fileno()).st_size != info["shard_count"] * _ENTRY.size:
            raise ValueError("Incorrect shards.idx length")
        checksum = hashlib.sha256()
        while block := index.read(65536):
            checksum.update(block)
        if checksum.hexdigest() != info["index_sha256"]:
            raise ValueError("Invalid shards.idx checksum")
        return bisect_right(range(info["shard_count"]), offset,
                            key=lambda number: _entry(index, number, info)[0]) - 1


def _verified_shard(root, number, info, offset):
    _check_link(root)
    name = _shard_name(number)
    with _open_file(root / "shards.idx") as index:
        start, count, size, checksum = _entry(index, number, info)
    if not start <= offset < start + count:
        raise ValueError(f"Invalid row range for {name}")
    with _open_file(root / name) as shard:
        raw = shard.read(size + 1)
    if (len(raw) != size or hashlib.sha256(raw).digest() != checksum
            or raw.count(b"\n") != count or not raw.endswith(b"\n")):
        raise ValueError(f"Corrupt shard {name} (rows {start}..{start + count - 1})")
    # Consume exactly the verified bytes, including when resuming inside this shard.
    rows = io.BytesIO(raw)
    for _ in range(offset - start):
        rows.readline()
    return rows


class ShardReader:
    """Iterate verified samples lazily, skipping all earlier shards on resume.

    Opening validates the small manifest and streams the fixed-width index
    checksum. Each visited shard is checked in full before its first row.
    Save ``reader.cursor`` after consuming a row to resume at the next one.
    """

    def __init__(self, directory, *, cursor: str | None = None):
        self._root = _local_path(directory)
        self._info = _manifest(self._root)
        self._offset = 0
        if cursor is not None:
            if not isinstance(cursor, str) or not re.fullmatch(r"[0-9a-f]{64}:(0|[1-9][0-9]{0,18})", cursor):
                raise ValueError("Invalid cursor, expected DATASET_DIGEST:OFFSET")
            identity, offset = cursor.split(":")
            if identity != self.digest:
                raise ValueError("Cursor belongs to a different dataset")
            self._offset = int(offset)
            if self._offset > self._info["count"]:
                raise ValueError("Cursor offset out of bounds")
        self._number = _locate(self._root, self._info, self._offset)
        self._rows = io.BytesIO()

    @property
    def summary(self) -> dict:
        return self._info.copy()

    @property
    def digest(self) -> str:
        return self._info["dataset_digest"]

    @property
    def cursor(self) -> str:
        return f"{self.digest}:{self._offset}"

    @property
    def done(self) -> bool:
        return self._offset == self._info["count"]

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        if self.done:
            raise StopIteration
        raw = self._rows.readline()
        if not raw:
            self._rows.truncate(0)  # Release the previous shard before reading the next one.
            self._rows = _verified_shard(self._root, self._number, self._info, self._offset)
            self._number += 1
            raw = self._rows.readline()
        try:
            if len(raw) > self._info["max_row_bytes"]:
                raise ValueError("Oversized row")
            row = decode_sample(raw, self._info["source"], self._info["license"])
        except (ValueError, ArithmeticError, RecursionError) as exc:
            self._rows.seek(-len(raw), io.SEEK_CUR)
            raise ValueError(f"{_shard_name(self._number - 1)} at row {self._offset}: {exc}") from exc
        self._offset += 1
        return row
