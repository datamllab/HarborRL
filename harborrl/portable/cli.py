"""Replay an order lookup on CPU. No model inference or training is performed."""
import argparse
import json
import re
from http.client import HTTPException
from pathlib import Path

from . import run
from .task import local_path


def _site(value):
    if value in ("local", "hub"):
        return value
    path = local_path(value)
    if path.suffix in (".yaml", ".yml") and path.is_file() and path.stat().st_size <= 1024:
        # Accept just the literal single-field subset, without a YAML object loader.
        match = re.fullmatch(r"\s*mode:[ \t]+(local|hub)\s*", path.read_text(encoding="utf-8"))
        if match:
            return match[1]
    raise ValueError("site must be local, hub or a YAML file containing only 'mode: local' or 'mode: hub'")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="harborrl run", description=__doc__, allow_abbrev=False,
        epilog="Example: harborrl run examples/native/tasks/orders --replay --to slime --output out",
    )
    parser.add_argument("path", help="native task directory with table.json (target string), or exact catalog ID")
    parser.add_argument("--catalog", type=Path, help="native .json or .jsonl lock from hub inspect --write-catalog")
    parser.add_argument("--site", default="local", help="local (default), hub (loopback HTTP), or mode-only YAML")
    parser.add_argument("--to", choices=("bundle", "slime"), default="bundle",
                        help="native bundle (default) or Slime sample summary")
    parser.add_argument("--output", type=Path, required=True, help="destination directory outside the task")
    parser.add_argument("--replay", action="store_true", required=True,
                        help="explicitly allow synthetic CONTRACT_READY evidence only")
    args = parser.parse_args(argv)
    try:
        summary = run(args.path, catalog=args.catalog, site=_site(args.site), to=args.to,
                      output=args.output, replay=args.replay)
    except (ValueError, TypeError, OSError, HTTPException, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0
