"""Adapt an orders/v1 record to a native lock and receive a synthetic CPU replay."""
import argparse
import json
import tempfile
from pathlib import Path

from harborrl.export.bundle import acknowledge_bundle, read_bundle
from harborrl.export.validate import validate_batch
from harborrl.portable import run
from harborrl.tasks import write_catalog
from harborrl.tasks.content import tree_digest
from harborrl.trajectories.native import read_json

EXAMPLE = {"schema": "orders/v1", "order_id": "parcel-7", "revision": "v1", "status": "packed"}


def adapt(record, task):
    """Map trusted input to data files at fixed paths. No input selects executable code."""
    if (not isinstance(record, dict) or set(record) != set(EXAMPLE) or record["schema"] != "orders/v1"
            or not all(isinstance(v, str) and v.strip() for v in record.values())):
        raise ValueError("expected an orders/v1 record with order_id, revision and status")
    (task / "tests").mkdir(parents=True)
    (task / "instruction.md").write_text("Look up target and return its status.\n", encoding="utf-8")
    (task / "table.json").write_text(json.dumps({"target": record["status"]}), encoding="utf-8")
    (task / "task.toml").write_text('[environment]\ndocker_image = "python:3.11-slim"\n', encoding="utf-8")
    # Static inspection requires this file. Replay never runs it. Fail closed if run elsewhere.
    (task / "tests/test.sh").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    return {"id": record["order_id"], "revision": record["revision"], "path": str(task),
            "task_digest": tree_digest(task), "reward_profile": {"key": "correct"}}


def receive(bundle):
    batch, _ = read_bundle(bundle, allow_synthetic=True)
    validate_batch(batch)
    receipt = acknowledge_bundle(bundle, consumer="orders-reader", allow_synthetic=True)
    return batch, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="trusted JSON record (default: built-in example)")
    parser.add_argument("--output", type=Path, help="new directory (default: fresh temporary directory)")
    args = parser.parse_args()
    record = read_json(args.input) if args.input else EXAMPLE
    if args.output is None:
        root = Path(tempfile.mkdtemp(prefix="orders-"))
    else:
        root = args.output.absolute()
        root.mkdir()
    lock = adapt(record, root / "task")
    catalog = write_catalog(root / "catalog.jsonl", [lock])
    bundle = root / "bundle"
    summary = run(lock["id"], catalog=catalog, output=bundle, replay=True)
    batch, receipt = receive(bundle)
    if (receipt["bundle_id"] != summary["bundle_id"] or receipt["training_committed"]
            or receive(bundle) != (batch, receipt)):
        raise ValueError("inconsistent bundle receipt")
    print(json.dumps({"directory": str(root), "batch_schema": batch.schema_version,
                      "rewards": [unit.reward for unit in batch.groups[0].trajectories], "receipt": receipt}))


if __name__ == "__main__":
    main()
