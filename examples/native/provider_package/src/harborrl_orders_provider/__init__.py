"""Create native locks for a local collection of order tasks."""
from dataclasses import asdict
from pathlib import Path

from harborrl.data.harbor.native_inspector import inspect_native
from harborrl.tasks import write_catalog
from harborrl.tasks.provider import NativeTaskProvider
from harborrl.trajectories.native import RewardProfile


def write_orders_catalog(tasks_dir: Path, revision: str, output: Path) -> Path:
    """Lock the entire collection, using each task directory name as its ID."""
    if not revision.strip():
        raise ValueError("Supply a nonempty source revision")
    tasks = NativeTaskProvider().discover(tasks_dir.resolve())
    if not tasks:
        raise ValueError("No task.toml found in the supplied directory")
    entries = []
    for task in tasks:
        report = inspect_native(task)
        if report["status"] != "NEEDS_PROBE":
            raise ValueError(f"Task {task.name!a} failed inspection ({report['status']}): {report['reasons']!a}")
        entries.append({
            "id": task.name, "revision": revision, "path": report["path"],
            "task_digest": report["task_digest"], "reward_profile": asdict(RewardProfile()),
        })
    return write_catalog(output, entries)
