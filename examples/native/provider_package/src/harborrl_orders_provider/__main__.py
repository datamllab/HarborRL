"""Inspect local order tasks and write a native lock without running tasks or training."""
import argparse
from pathlib import Path

from . import write_orders_catalog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tasks-dir", type=Path, required=True,
                        help="Local task or collection to inspect recursively. Task directory names must be unique.")
    parser.add_argument("--revision", required=True, help="Source revision to record for all tasks")
    parser.add_argument("--output", type=Path, required=True, help="New .json or .jsonl file outside the tasks")
    args = parser.parse_args(argv)
    try:
        path = write_orders_catalog(args.tasks_dir, args.revision, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote native lock {str(path)!a}. Execution and training remain unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
