"""Native task lock validation shared by file readers and trusted producers."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path

from harborrl.trajectories.native import RewardProfile, encode

_LOCK_FIELDS = {"id", "revision", "path", "task_digest", "reward_profile"}


def strict_json(text):
    """Decode a catalog, JSONL record or JSON setting without ambiguous values."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def number(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite JSON number: {text}")
        return value

    return json.loads(text, object_pairs_hook=unique, parse_constant=number, parse_float=number)


def validate_task_ids(values):
    if (not isinstance(values, (list, tuple)) or not values
            or any(not isinstance(value, str) or not value.strip() for value in values)):
        raise ValueError("task selectors must be nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError("duplicate task selector")
    return tuple(values)


def _validate_lock(entry, seen):
    """Validate the record without accessing its task directory."""
    if (not isinstance(entry, dict) or set(entry) != _LOCK_FIELDS
            or any(not isinstance(entry[key], str) or not entry[key].strip()
                   for key in ("id", "revision"))):
        raise ValueError("invalid catalog identity")
    name = entry["id"]
    if name in seen:
        raise ValueError(f"duplicate catalog identity: {name}")
    seen.add(name)
    if (not isinstance(entry["path"], str) or not entry["path"].strip()
            or not isinstance(entry["reward_profile"], dict)
            or not isinstance(entry["task_digest"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["task_digest"])):
        raise ValueError(f"invalid native task lock: {name}")
    try:
        profile = RewardProfile(**entry["reward_profile"])
        if not profile.key.strip():
            raise ValueError("reward key is required")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid reward_profile for {name}: {exc}") from exc
    return profile


def _inspect_entry(entry, parent):
    from harborrl.data.harbor.native_inspector import inspect_native

    path = (parent / entry["path"]).resolve()
    report = inspect_native(path, expected_digest=entry["task_digest"])
    if report["status"] != "NEEDS_PROBE":
        raise ValueError(f'task preflight failed: {entry["id"]}: {report["reasons"]}')
    return {**entry, "path": str(path)}


def _read_entries(path, *, jsonl, inspect_tasks):
    seen = set()

    def validate(entry):
        profile = _validate_lock(entry, seen)
        if inspect_tasks:
            entry = _inspect_entry(entry, path.parent)
        return entry, profile

    if jsonl:
        with path.open("rb") as source:
            for index, line in enumerate(source, 1):
                if not line.strip():
                    raise ValueError(f"blank JSONL catalog line: {index}")
                try:
                    yield validate(strict_json(line.decode("utf-8")))
                except (ValueError, OSError) as exc:
                    raise ValueError(f"invalid JSONL catalog line {index}: {exc}") from exc
        if not seen:
            raise ValueError("catalog must contain at least one JSONL task lock")
    else:
        entries = strict_json(path.read_bytes())
        if not isinstance(entries, list) or not entries:
            raise ValueError("catalog must be a nonempty JSON list")
        for index, entry in enumerate(entries, 1):
            try:
                yield validate(entry)
            except (ValueError, OSError) as exc:
                raise ValueError(f"invalid JSON catalog entry {index}: {exc}") from exc


def select_lock(path: Path, task_id: str) -> tuple[dict, RewardProfile]:
    """Check the entire catalog but leave path handling to the single-task reader."""
    validate_task_ids([task_id])
    selected = None
    for entry, profile in _read_entries(path, jsonl=path.suffix == ".jsonl", inspect_tasks=False):
        if entry["id"] == task_id:
            selected = entry, profile
    if selected is None:
        raise ValueError("expected one matching catalog ID")
    return selected


def read_catalog(config, *, jsonl):
    tasks = config["tasks"]
    locks = _read_entries(Path(tasks["catalog"]), jsonl=jsonl, inspect_tasks=True)
    entries = [entry for entry, _ in locks]
    if "ids" not in tasks and not hasattr(config, "task_ids"):
        return entries
    selected = set(validate_task_ids(tasks["ids"] if "ids" in tasks else config.task_ids))
    missing = selected - {entry["id"] for entry in entries}
    if missing:
        raise ValueError(f"task selector not found in catalog: {min(missing)}")
    return [entry for entry in entries if entry["id"] in selected]


def write_catalog(path: str | Path, entries: Iterable[dict]) -> Path:
    """Publish native locks from a trusted caller, e.g. write_catalog(path, adapter.catalog(config)).

    Provide id, revision, path, task_digest and reward_profile for each task.
    Relative paths are interpreted from the catalog directory. Every lock is
    statically rechecked against the native task before publication.
    """
    path = Path(path)
    if path.suffix not in {".json", ".jsonl"}:
        raise ValueError("catalog path must end in .json or .jsonl")
    parent = path.parent.resolve()
    target = parent / path.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"catalog already exists: {target}")
    seen, locks = set(), []
    for entry in entries:
        _validate_lock(entry, seen)
        lock = _inspect_entry(entry, parent)
        root = Path(lock["path"])
        if target.is_relative_to(root):
            raise ValueError(f"catalog cannot be inside a locked task: {lock['id']}")
        lock["path"] = Path(os.path.relpath(root, parent)).as_posix()
        locks.append(lock)
    if not locks:
        raise ValueError("catalog requires at least one NEEDS_PROBE task")
    records = locks if path.suffix == ".jsonl" else [locks]
    payload = b"".join(encode(record) + b"\n" for record in records)
    parent.mkdir(parents=True, exist_ok=True)
    # Link a complete file once, including when a concurrent writer targets the same name.
    pending = tempfile.NamedTemporaryFile(dir=parent, delete=False)
    try:
        with pending:
            pending.write(payload)
        os.link(pending.name, target)
    finally:
        Path(pending.name).unlink(missing_ok=True)
    return target
