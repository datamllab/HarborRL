"""CPU-only inspection of locally fetched native Harbor tasks."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from harborrl.math_registry import NATIVE_TASK_PROVIDER
from harborrl.tasks import write_catalog
from harborrl.tasks.locks import validate_task_ids
from harborrl.trajectories.native import RewardProfile, read_json


def _inspection_rows(args):
    if not args.tasks_dir.is_dir():
        raise ValueError("tasks-dir must exist")
    tasks = NATIVE_TASK_PROVIDER.adapter.discover(args.tasks_dir)
    if not tasks:
        raise ValueError("no task.toml found")
    rows = []
    for task in tasks:
        result = NATIVE_TASK_PROVIDER.adapter.inspect(task)
        rows.append({
            **result,
            "dataset": args.dataset,
            "task": task.name,
            "revision": args.revision,
            "execution_backend": "harbor_job",
            "stage": "inspect",
            "evaluable": False,
            "trainable": False,
            "later_stages": "not_attempted",
        })
    return rows


def _locks(rows, args):
    by_id = {}
    for row in rows:
        name = row["task"]
        if name in by_id:
            raise ValueError(f"duplicate discovered task ID: {name}")
        by_id[name] = row
    if args.task is None:
        selected = [row for row in rows if row["status"] == "NEEDS_PROBE"]
    else:
        selected = []
        for name in validate_task_ids(args.task):
            if name not in by_id:
                raise ValueError(f"unknown task ID: {name}")
            row = by_id[name]
            if row["status"] != "NEEDS_PROBE":
                raise ValueError(f"{name}: {row['status']}: {row['reasons']}")
            selected.append(row)
    profile = read_json(args.reward_profile) if args.reward_profile else asdict(RewardProfile())
    return [{"id": row["task"], "path": row["path"], "revision": row["revision"],
             "task_digest": row["task_digest"], "reward_profile": profile} for row in selected]


def _record(args, rows):
    run_dir = args.run_dir.resolve()
    if args.write_catalog and any(run_dir.is_relative_to(Path(row["path"]).resolve()) for row in rows):
        raise ValueError("inspection output cannot be inside a task")
    run_dir.mkdir(parents=True, exist_ok=True)
    output = run_dir / f"{uuid4().hex}.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    # Preserve cumulative summaries for the original command. Catalog creation
    # never consumes historical attempts, even when a run directory is reused.
    counts = Counter(row["status"] for row in rows)
    if not args.write_catalog:
        for path in run_dir.glob("*.jsonl"):
            if path == output:
                continue
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip() and "status" in (row := json.loads(line)):
                        counts[row["status"]] += 1
    report = run_dir / "report.md"
    if report.is_symlink():
        raise ValueError("inspection report cannot be a symlink")
    report.write_text(
        "# Harbor native task inspection\n\n"
        "This report only records static task format checks. Execution, reward, and "
        "training are not attempted.\n\n"
        + "\n".join(
            f"- {name}: {count} inspection(s)" for name, count in sorted(counts.items())
        )
        + "\n", encoding="utf-8"
    )
    return {
        "attempts": counts.total(),
        "status_counts": dict(counts),
        "scope": "local native format inspection only; no execution or training evidence",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("inspect", help="inspect local tasks without Docker or model dependencies")
    probe.add_argument("--tasks-dir", type=Path, required=True)
    probe.add_argument("--dataset", required=True)
    probe.add_argument("--revision", required=True, help="source revision recorded with the content digest")
    probe.add_argument("--run-dir", type=Path, required=True)
    probe.add_argument("--write-catalog", type=Path, metavar="PATH",
                       help="create a new .json or .jsonl lock from this inspection's NEEDS_PROBE tasks")
    probe.add_argument("--task", action="append", metavar="ID",
                       help="lock only this task directory name (repeatable)")
    probe.add_argument("--reward-profile", type=Path, metavar="PATH",
                       help="reward profile JSON for selected tasks (default: reward in [0, 1], unchanged)")
    args = parser.parse_args(argv)
    if args.write_catalog and args.write_catalog.suffix not in {".json", ".jsonl"}:
        parser.error("catalog path must end in .json or .jsonl")
    if (args.task or args.reward_profile) and not args.write_catalog:
        parser.error("--task and --reward-profile require --write-catalog")
    try:
        rows = _inspection_rows(args)
        summary = _record(args, rows)
        if args.write_catalog:
            locks = _locks(rows, args)
            summary["catalog"] = str(write_catalog(args.write_catalog, locks))
            summary["locked_tasks"] = [lock["id"] for lock in locks]
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
