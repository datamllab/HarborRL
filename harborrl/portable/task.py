"""Lock one local native task without loading any task code."""
from __future__ import annotations

import re
import stat
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from harborrl.data.harbor.native_inspector import inspect_native
from harborrl.trajectories.native import RewardProfile, read_json


def local_path(path):
    if PureWindowsPath(path).drive.startswith("\\\\"):
        raise ValueError("a local filesystem path is required")
    return Path(path)


def _check_file(path):
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("task links and reparse points are forbidden")
    if stat.S_ISDIR(info.st_mode):
        return 0
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("expected a regular task file without hard links")
    return info.st_size


def _inspect(root, expected=None):
    # Check the tree before the native inspector hashes files, including on Windows.
    _check_file(root)
    _check_file(root / "task.toml")
    total = 0
    for count, path in enumerate(root.rglob("*"), 1):
        total += _check_file(path)
        if count > 1024 or total > 16 * 1024 * 1024:
            raise ValueError("portable task exceeds 1024 entries or 16 MiB")
    report = inspect_native(root, expected_digest=expected)
    if report["status"] != "NEEDS_PROBE":
        raise ValueError("native task preflight failed: " + ", ".join(report["reasons"]))
    return report["task_digest"]


@dataclass(frozen=True)
class LockedTask:
    path: Path
    task_digest: str
    reward_profile: RewardProfile

    def verify(self):
        _inspect(self.path, self.task_digest)


def lock_task(path, *, catalog=None):
    """Accept a directory or one exact ID from a native catalog, never a fallback."""
    expected, profile = None, RewardProfile()
    if catalog is not None:
        catalog = local_path(catalog)
        entries = read_json(catalog)
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise ValueError("expected a native task catalog")
        # Only open the selected task. Other entries can refer to private datasets.
        matches = [e for e in entries if e.get("id") == path]
        if len(matches) != 1 or not isinstance(path, str) or not path.strip():
            raise ValueError("expected one matching catalog ID")
        entry = matches[0]
        if (set(entry) != {"id", "revision", "path", "task_digest", "reward_profile"}
                or not isinstance(entry["revision"], str) or not entry["revision"].strip()
                or not isinstance(entry["path"], str) or not entry["path"].strip()
                or not isinstance(entry["task_digest"], str)
                or not re.fullmatch("[0-9a-f]{64}", entry["task_digest"])
                or not isinstance(entry["reward_profile"], dict)):
            raise ValueError("invalid native catalog lock")
        path = catalog.parent / local_path(entry["path"])
        expected = entry["task_digest"]
        profile = RewardProfile(**entry["reward_profile"])
    root = local_path(path).absolute()
    return LockedTask(root, _inspect(root, expected), profile)
