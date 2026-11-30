"""Inspect, watch and export profiles without GPU dependencies."""
import argparse
import csv
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .aggregate import Aggregator


def main(argv=None):
    parser = argparse.ArgumentParser(prog="harborrl profile")
    parser.add_argument("command", choices=("inspect", "watch", "export"))
    parser.add_argument("run_dir")
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    parser.add_argument("--output")
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive")
    if not Path(args.run_dir).is_dir():
        parser.error('run directory does not exist')
    aggregator = Aggregator(args.run_dir)
    try:
        with open(args.output, "w", encoding="utf-8", newline="") if args.output else nullcontext(sys.stdout) as stream:
            while True:
                result = aggregator.scan()
                if args.format == "csv":
                    writer = csv.writer(stream)
                    writer.writerow(("rollout_id", "status", "wall_sec", "stage", "count", "worker_sec", "p95_sec", "max_sec"))
                    for row in result["rollouts"]:
                        for stage, metric in row["stages"].items():
                            writer.writerow((row["rollout_id"], row["status"], row["wall_sec"], stage,
                                             metric["count"], metric["sum"], metric["p95"], metric["max"]))
                else:
                    print(json.dumps(result, indent=None if args.command == "watch" else 2), file=stream, flush=True)
                if args.command != "watch" or args.once:
                    return int(result["invalid_events"] > 0)
                time.sleep(min(args.interval, 60))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
