"""Offline math reward diagnostics. No behavior policy, training batch or update."""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from harborrl.export.native import group_statistics
from harborrl.math.data import load_tasks, verify
from harborrl.trajectories.native import finite


def _unique_fields(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError(f"duplicate field {key!r}")
        row[key] = value
    return row


def _load_groups(path, tasks):
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Sample file exceeds the 16 MiB input limit")
    groups = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line, object_pairs_hook=_unique_fields)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"Sample line {number}: {exc}") from exc
            if not isinstance(row, dict) or set(row) - {"task_id", "response", "group_id"}:
                raise ValueError(f"Sample line {number}: expected task_id, response and optional group_id")
            task_id = row.get("task_id")
            group_id = row.get("group_id", task_id)
            response = row.get("response")
            if any(not isinstance(v, str) or not v.strip() for v in (task_id, group_id)):
                raise ValueError(f"Sample line {number}: task_id and group_id must be nonempty strings")
            if not isinstance(response, str):
                raise ValueError(f"Sample line {number}: response must be a string")
            if task_id not in tasks:
                raise ValueError(f"Sample line {number}: unknown task_id {task_id!r}")
            group = groups.setdefault(group_id, {"task_id": task_id, "samples": []})
            if group["task_id"] != task_id:
                raise ValueError(f"Sample line {number}: group_id {group_id!r} mixes tasks")
            group["samples"].append((number, response))
    if not groups:
        raise ValueError("Empty sample source")
    return groups


def _load_reward_fn(spec):
    module, _, name = spec.partition(":")
    if not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("--reward-fn requires MODULE:FUNCTION")
    try:
        # Trusted extensions may print at import time. Keep stdout for the report.
        with redirect_stdout(sys.stderr):
            fn = getattr(importlib.import_module(module), name)
    except (Exception, SystemExit) as exc:
        raise ValueError(f"Cannot load --reward-fn {spec}: {exc}") from exc
    if not callable(fn):
        raise ValueError(f"--reward-fn {spec} is not callable")
    return fn


def _custom_reward(fn, task, response, group_id, number):
    metadata = {k: v for k, v in task.items() if k not in ("prompt", "reference")}
    metadata["group_id"] = group_id
    try:
        with redirect_stdout(sys.stderr):
            value = fn(prompt=task["prompt"], response=response,
                       reference=task["reference"], metadata=metadata)
        if not finite(value):
            raise ValueError("expected a finite number (int or float)")
        return float(value)
    except (Exception, SystemExit) as exc:
        raise ValueError(f"Sample line {number}: --reward-fn failed: {exc}") from exc


def _diagnose_group(task, group_id, samples, fn):
    rows = []
    for number, response in samples:
        result = verify(response, task["reference"], task["verifier"])
        reward = result["reward"] if fn is None else _custom_reward(fn, task, response, group_id, number)
        rows.append({"line": number, "status": result["status"], "parsed": result["parsed"],
                     "empty_response": not response.strip(),
                     "verifier_reward": result["reward"], "reward": reward})

    rewards = [row["reward"] for row in rows]
    counts = Counter(row["status"] for row in rows)
    warnings = []
    if len(rows) == 1:
        mean, variance, advantages = rewards[0], 0.0, [None]
        warnings.append("singleton_no_grpo_advantage")
    else:
        try:
            mean, _, advantages = group_statistics(rewards)
            variance = math.fsum(a * a for a in advantages) / len(rows)
        except OverflowError as exc:
            raise ValueError(f"Group {group_id!r}: reward statistics overflow") from exc
        if not finite(variance) or not all(map(finite, advantages)):
            raise ValueError(f"Group {group_id!r}: nonfinite reward statistics")
        if variance == 0:
            warnings.append("zero_variance")
        if not counts["correct"] and max(advantages) > 0:
            warnings.append("positive_advantage_without_correct_answer")
        wrong = [r["reward"] for r in rows if r["status"] == "incorrect"]
        unparsed = [r["reward"] for r in rows if r["status"] == "unparseable"]
        if wrong and unparsed and max(unparsed) > min(wrong):
            warnings.append("unparseable_outscores_incorrect")
    for row, advantage in zip(rows, advantages, strict=True):
        row["advantage"] = advantage
    return {"group_id": group_id, "task_id": task["task_id"], "verifier": task["verifier"],
            "size": len(rows), "mean": mean, "variance": variance, "status_counts": dict(counts),
            "warnings": warnings, "samples": rows}


def _report(args):
    path = args.dataset / "tasks.jsonl" if args.dataset.is_dir() else args.dataset
    tasks = {task["task_id"]: task for task in load_tasks(path)}
    groups = _load_groups(args.samples, tasks)
    fn = _load_reward_fn(args.reward_fn) if args.reward_fn is not None else None
    results = []
    counts = Counter(correct=0, incorrect=0, unparseable=0, unsupported=0)
    for group_id, group in groups.items():
        result = _diagnose_group(tasks[group["task_id"]], group_id, group["samples"], fn)
        counts.update(result["status_counts"])
        results.append(result)
    return {
        "trainable": False, "scope": __doc__, "reward_fn": args.reward_fn,
        "summary": {"samples": counts.total(), "groups": len(results), "status_counts": dict(counts),
                    "empty_responses": sum(s["empty_response"] for g in results for s in g["samples"]),
                    "singleton_groups": sum(g["size"] == 1 for g in results),
                    "zero_variance_groups": sum("zero_variance" in g["warnings"] for g in results)},
        "groups": results,
    }


def _print_report(report):
    print(f"{report['scope']} trainable=false")
    if report["reward_fn"]:
        print(f"Custom reward: {report['reward_fn']} (statuses from task verifiers)")
    for group in report["groups"]:
        print(f"group={group['group_id']!r} task={group['task_id']!r} verifier={group['verifier']} "
              f"size={group['size']} mean={group['mean']:.6g} variance={group['variance']:.6g}")
        for row in group["samples"]:
            advantage = "N/A" if row["advantage"] is None else f"{row['advantage']:.6g}"
            print(f"  line={row['line']} status={row['status']} reward={row['reward']:.6g} "
                  f"advantage={advantage} verifier_reward={row['verifier_reward']:.6g}"
                  f" empty_response={str(row['empty_response']).lower()}")
        for warning in group["warnings"]:
            print(f"  WARNING {warning}")
    summary = report["summary"]
    print(f"samples={summary['samples']} groups={summary['groups']} empty_responses={summary['empty_responses']} "
          f"singleton_groups={summary['singleton_groups']} zero_variance_groups={summary['zero_variance_groups']}")
    print(" ".join(f"{key}={value}" for key, value in summary["status_counts"].items()))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="harborrl reward", description=__doc__)
    sub = parser.add_subparsers(required=True)
    test = sub.add_parser("test", help="diagnose centered GRPO rewards locally", allow_abbrev=False)
    test.add_argument("--dataset", required=True, type=Path, help="math task file or directory with tasks.jsonl")
    test.add_argument("--samples", required=True, type=Path,
                      help="JSONL with task_id, string response and optional group_id. "
                           "Empty or whitespace-only responses are scored unchanged and flagged as empty_response.")
    test.add_argument("--json", action="store_true")
    test.add_argument("--reward-fn", metavar="MODULE:FUNCTION",
                      help="run trusted local Python code with prompt, response, reference and metadata")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code
    try:
        report = _report(args)
        if args.json:
            print(json.dumps(report, allow_nan=False))
        else:
            _print_report(report)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        print(f"reward test: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
