"""Shared text validation and bounded, local record decoding."""

import csv
import json
import math
from decimal import Decimal

from harborrl.trajectories.native import digest, encode

SPLITS = ("train", "validation", "test")
_LINE_ESCAPES = str.maketrans({"\x85": r"\u0085", "\u2028": r"\u2028", "\u2029": r"\u2029"})


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field {name!r}")
        result[name] = value
    return result


def _invalid_number(value):
    raise ValueError(f"invalid JSON number {value}")


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field} is not valid UTF-8 text") from exc
    return value


def _column(row, explicit, aliases, flag):
    if explicit is not None:
        return explicit
    matches = [name for name in aliases if name in row]
    if len(matches) != 1:
        reason = "ambiguous" if matches else "missing"
        raise ValueError(f"{reason} {'/'.join(aliases)} column, specify {flag}")
    return matches[0]


def _finite_decimal(value):
    if not math.isfinite(float(value)):
        _invalid_number(value)
    return Decimal(value)


_DECODER = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_invalid_number,
                            parse_float=_finite_decimal)


def decode_object(raw):
    row = _DECODER.decode(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    return row


def encode_line(row):
    return encode(row).decode().translate(_LINE_ESCAPES).encode() + b"\n"


def _records(stream, file_format, max_row_bytes):
    # csv.reader may request multiple physical lines for one quoted field.
    line = 0
    remaining = max_row_bytes

    def lines():
        nonlocal line, remaining
        while raw := stream.readline(remaining + 1):
            line += 1
            remaining -= len(raw)
            if remaining < 0:
                raise ValueError(f"record exceeds {max_row_bytes} bytes")
            yield raw.decode("utf-8-sig" if line == 1 else "utf-8")

    rows = lines() if file_format == "jsonl" else csv.reader(lines(), strict=True)
    header = None
    while True:
        start = line + 1
        remaining = max_row_bytes
        try:
            record = next(rows, None)
            if record is None:
                return
            if file_format == "jsonl":
                row = decode_object(record)
            elif header is None:
                if not record or len(set(record)) != len(record):
                    raise ValueError("empty or duplicate CSV header")
                header = [_text(name, "CSV column") for name in record]
                continue
            else:
                if len(record) != len(header):
                    raise ValueError(f"expected {len(header)} CSV columns, got {len(record)}")
                row = dict(zip(header, record))
        except (ValueError, csv.Error, ArithmeticError, RecursionError) as exc:
            raise ValueError(f"line {start}: {exc}") from exc
        yield start, row


_ALIASES = {
    "input": ("input", "text", "prompt", "question"),
    "id": ("sample_id", "id", "task_id"),
    "target": ("target", "answer", "reference"),
    "split": ("split",),
}


def _sample(row, columns, source, license):
    values = {}
    used = {"source", "license"}
    for field, aliases in _ALIASES.items():
        explicit = columns[field]
        if field != "input" and explicit is None and not any(key in row for key in aliases):
            continue
        key = _column(row, explicit, aliases, f"--{field}-column")
        if key in used:
            raise ValueError(f"columns must be distinct, got {key!r} twice")
        if key not in row:
            raise ValueError(f"missing {field} column {key!r}")
        used.add(key)
        value = row[key]
        if field in ("target", "split") and value in (None, ""):
            continue
        if (field in ("id", "target") and type(value) is int) or (
            field == "target" and isinstance(value, Decimal)
        ):
            value = str(value)
        values[field] = _text(value, f"{field} ({key})")
    if "split" in values and values["split"] not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    for key, value in (("source", source), ("license", license)):
        if row.get(key) not in (None, "", value):
            raise ValueError(f"{key} conflicts with --{key}")
        values[key] = value
    sample_id = values.pop("id", None)
    values["sample_id"] = sample_id or digest(values)
    return values


def decode_sample(raw, source, license):
    row = decode_object(raw)
    if row != _sample(row, dict.fromkeys(_ALIASES), source, license):
        raise ValueError("Invalid indexed sample fields")
    return row


def samples(stream, file_format, max_row_bytes, columns, source, license):
    for line, row in _records(stream, file_format, max_row_bytes):
        try:
            sample = _sample(row, columns, source, license)
            data = encode_line(sample)
            if len(data) > max_row_bytes:
                raise ValueError(f"encoded sample exceeds {max_row_bytes} bytes")
        except ValueError as exc:
            raise ValueError(f"line {line}: {exc}") from exc
        yield line, sample["sample_id"], data
