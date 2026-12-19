"""Deliver complete Native IR v2 groups and reproduce their TrainingBatch offline."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict
from functools import wraps
from itertools import islice
from pathlib import Path

from harborrl.export._bundle_io import (
    BundleError,
    check_entries,
    decode,
    local_path,
    publish_once,
    read_bytes,
    write_new,
)
from harborrl.export.contract import SCHEMA_VERSION, TrainingBatch
from harborrl.export.native import export_training_batch
from harborrl.trajectories.native import Identity, digest, encode

BUNDLE_VERSION = "harborrl-bundle-v1"
_MAX_GROUPS = 1024
_MAX_TRAJECTORIES = 16384
_MAX_TOKENS = 4_000_000
_MAX_SHARD = 16 * 1024**2
_MAX_TOTAL = 64 * 1024**2
_MAX_MANIFEST = 1024**2


def _safe_errors(function):
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except BundleError:
            raise
        except OSError:
            raise BundleError("bundle file operation failed or file missing") from None
        except (ValueError, TypeError, LookupError, AttributeError, OverflowError, RecursionError):
            raise BundleError("invalid bundle, Native IR or training batch") from None
    return checked


def _record(value):
    return encode(value) + b"\n"


def _filename(index):
    return f"group-{index:06d}.json"


def _shard(index, data):
    return {"index": index, "file": _filename(index), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def _commit(raw_manifest):
    return _record({"manifest_sha256": hashlib.sha256(raw_manifest).hexdigest()})


def _export(groups, *, allow_synthetic, **options):
    if type(allow_synthetic) is not bool:
        raise BundleError("allow_synthetic must be a boolean")
    seen = {"attempt_id": set(), "trajectory_id": set(), "harbor_trial_id": set()}
    group_ids = set()
    synthetic = False
    tokens = 0
    versions = set()
    for group in groups:
        if not group:
            raise BundleError("empty Native IR group")
        identity = group[0]["identity"]
        key = (identity["run_id"], identity["batch_id"], identity["group_id"])
        if key in group_ids:
            raise BundleError("duplicate native group ID")
        group_ids.add(key)
        for ir in group:
            for field, ids in seen.items():
                value = ir[field] if field == "harbor_trial_id" else ir["identity"][field]
                if value in ids:
                    raise BundleError(f"duplicate {field}")
                ids.add(value)
            if ir["evaluation"].get("evidence_kind") != "harbor":
                synthetic = True
            for turn in ir["turns"]:
                if turn.get("evidence_kind") != "serving":
                    synthetic = True
                versions.add((turn["tokenizer_digest"], turn["template_digest"]))
                tokens += len(turn["input_ids"]) + len(turn["output_ids"])
                if tokens > _MAX_TOKENS:
                    raise BundleError("bundle token limit exceeded")
    if synthetic and not allow_synthetic:
        raise BundleError("synthetic replay requires explicit opt-in")
    if len(versions) > 1:
        raise BundleError("mixed tokenizer or template versions")
    batch = export_training_batch(groups, allow_synthetic=allow_synthetic, **options)
    return batch, synthetic


def _manifest(batch, synthetic, shards, epsilon):
    view = asdict(batch)
    view["policy_versions"] = sorted(batch.policy_versions)
    body = {
        "schema_version": BUNDLE_VERSION,
        "ir_schema_version": "2",
        "batch_schema_version": batch.schema_version,
        "batch_sha256": digest(view),
        "mode": "synthetic_replay" if synthetic else "real",
        "synthetic": synthetic,
        "group_count": len(batch.groups),
        "trajectory_count": sum(group.group_size for group in batch.groups),
        "rollout_ids": [group.trajectories[0].rollout_id for group in batch.groups],
        "epsilon": float(epsilon),
        "shards": shards,
    }
    return {**body, "bundle_id": digest(body)}


def _prepare(ir_groups):
    groups, payloads = [], []
    remaining = _MAX_TRAJECTORIES
    budget = _MAX_TOTAL
    for group in ir_groups:
        if len(groups) >= _MAX_GROUPS:
            raise BundleError("too many groups")
        group = list(islice(group, remaining + 1))
        remaining -= len(group)
        if remaining < 0:
            raise BundleError("too many trajectories")
        data = _record(group)
        if len(data) > min(budget, _MAX_SHARD):
            raise BundleError("bundle size limit exceeded")
        snapshot = decode(data)
        if snapshot != group:
            raise BundleError("Native IR must be JSON data")
        budget -= len(data)
        payloads.append(data)
        groups.append(snapshot)
    return groups, payloads


@_safe_errors
def write_bundle(path, ir_groups, *, allow_synthetic=False, group_size=None,
                 rollout_ids=None, rollout_id_base=0, epsilon=1e-6) -> dict:
    """Create a new directory in an existing parent. Publish the commit last."""
    groups, payloads = _prepare(ir_groups)
    if rollout_ids is not None:
        rollout_ids = list(islice(rollout_ids, len(groups) + 1))
    batch, synthetic = _export(groups, allow_synthetic=allow_synthetic, group_size=group_size,
                               rollout_ids=rollout_ids, rollout_id_base=rollout_id_base, epsilon=epsilon)
    shards = [_shard(index, data) for index, data in enumerate(payloads)]
    manifest = _manifest(batch, synthetic, shards, epsilon)
    raw = _record(manifest)
    if len(raw) > _MAX_MANIFEST or decode(raw) != manifest:
        raise BundleError("invalid or oversized manifest")
    root = local_path(path, create=True)
    for shard, data in zip(shards, payloads, strict=True):
        write_new(root / shard["file"], data)
    write_new(root / "manifest.json", raw)
    publish_once(root / "COMMITTED", _commit(raw))
    return manifest


def _read(path, allow_synthetic):
    root = local_path(path, directory=True)
    commit = read_bytes(root / "COMMITTED", 256)
    raw = read_bytes(root / "manifest.json", _MAX_MANIFEST)
    if commit != _commit(raw):
        raise BundleError("manifest commit mismatch")
    manifest = decode(raw)
    if (manifest["schema_version"] != BUNDLE_VERSION or manifest["ir_schema_version"] != "2"
            or manifest["batch_schema_version"] != SCHEMA_VERSION):
        raise BundleError("unsupported bundle, IR or batch version")
    shards = manifest["shards"]
    if not isinstance(shards, list) or not 1 <= len(shards) <= _MAX_GROUPS:
        raise BundleError("invalid shard count")
    check_entries(root, {"COMMITTED", "manifest.json", *map(_filename, range(len(shards)))})
    groups = []
    remaining = _MAX_TRAJECTORIES
    budget = _MAX_TOTAL
    for index, shard in enumerate(shards):
        # Only locally generated names can reach the filesystem.
        data = read_bytes(root / _filename(index), min(budget, _MAX_SHARD))
        if encode(shard) != encode(_shard(index, data)):
            raise BundleError("shard order, length or SHA-256 mismatch")
        budget -= len(data)
        group = decode(data)
        if not isinstance(group, list) or len(group) > remaining or data != _record(group):
            raise BundleError("invalid or oversized Native IR group")
        remaining -= len(group)
        groups.append(group)
    batch, synthetic = _export(groups, allow_synthetic=allow_synthetic,
                               rollout_ids=manifest["rollout_ids"], epsilon=manifest["epsilon"])
    expected = _manifest(batch, synthetic, shards, manifest["epsilon"])
    if raw != _record(expected):
        raise BundleError("bundle metadata or reconstructed batch mismatch")
    return batch, groups, expected


@_safe_errors
def read_bundle(path, *, allow_synthetic=False) -> tuple[TrainingBatch, list[list[dict]]]:
    """Verify the commit and all bytes, then reproduce and validate the native batch."""
    batch, groups, _ = _read(path, allow_synthetic)
    return batch, groups


def _expected_receipt(path, consumer, allow_synthetic):
    if not isinstance(consumer, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", consumer):
        raise BundleError("invalid consumer identifier")
    _, _, manifest = _read(path, allow_synthetic)
    return {
        "schema_version": "harborrl-bundle-receipt-v1",
        "bundle_id": manifest["bundle_id"],
        "consumer": consumer,
        "mode": manifest["mode"],
        "synthetic": manifest["synthetic"],
        "status": "received",
        "training_committed": False,
    }


@_safe_errors
def verify_receipt(path, *, consumer, allow_synthetic=False) -> dict:
    """Recheck the bundle and match an existing receipt byte for byte, without writing."""
    receipt = _expected_receipt(path, consumer, allow_synthetic)
    expected = _record(receipt)
    try:
        directory = local_path(Path(path) / "receipts", directory=True)
        actual = read_bytes(directory / f"{digest(consumer)}.json", len(expected))
    except FileNotFoundError:
        raise BundleError("missing bundle receipt for consumer") from None
    if actual != expected:
        raise BundleError("conflicting immutable receipt")
    return receipt


@_safe_errors
def acknowledge_bundle(path, *, consumer, allow_synthetic=False) -> dict:
    """Verify on every call and record receipt only, never a training commit."""
    receipt = _expected_receipt(path, consumer, allow_synthetic)
    directory = Path(path) / "receipts"
    directory.mkdir(mode=0o700, exist_ok=True)
    directory = local_path(directory, directory=True)
    publish_once(directory / f"{digest(consumer)}.json", _record(receipt), receipt=True)
    return receipt


def _inputs(paths):
    """Preserve explicit groups, or assemble individual IR files in input order."""
    if len(paths) > _MAX_TRAJECTORIES:
        raise BundleError("too many input files")
    grouped = {}
    budget = _MAX_TOTAL
    for path in paths:
        data = read_bytes(local_path(path), budget)
        budget -= len(data)
        value = decode(data)
        if isinstance(value, list) and value and isinstance(value[0], list):
            if len(paths) != 1 or not all(isinstance(group, list) for group in value):
                raise BundleError("use one grouped input or individual trajectories")
            return value
        for ir in (value if isinstance(value, list) else [value]):
            key = Identity(**ir["identity"]).group_key
            grouped.setdefault(key, []).append(ir)
    return list(grouped.values())


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes untrusted arguments, including input paths.
        super().error("invalid arguments, see --help")


@_safe_errors
def _run(args):
    if args.action == "ack":
        return acknowledge_bundle(args.path, consumer=args.consumer, allow_synthetic=args.allow_synthetic)
    if args.action == "write":
        manifest = write_bundle(args.path, _inputs(args.input), group_size=args.group_size,
                                rollout_id_base=args.rollout_id_base, allow_synthetic=args.allow_synthetic)
    else:
        _, _, manifest = _read(args.path, args.allow_synthetic)
    return {key: manifest[key] for key in ("bundle_id", "batch_sha256", "mode", "synthetic",
                                            "group_count", "trajectory_count")}


def main(argv=None):
    """Command entry point for ``harborrl bundle`` and direct module invocation."""
    parser = _Parser(prog="harborrl bundle", description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    write = actions.add_parser("write", allow_abbrev=False, help="create a new Native IR bundle")
    verify = actions.add_parser("verify", allow_abbrev=False, help="verify and summarize a bundle")
    ack = actions.add_parser("ack", allow_abbrev=False, help="record receipt without committing training")
    for command in (write, verify, ack):
        command.add_argument("path", help="bundle directory")
        command.add_argument("--allow-synthetic", action="store_true", help="allow synthetic evidence for replay")
    write.add_argument("--input", action="extend", nargs="+", required=True, metavar="JSON",
                       help="one nested Native IR v2 array or individual trajectory files grouped by identity")
    write.add_argument("--group-size", type=int, help="require this many trajectories per group")
    write.add_argument("--rollout-id-base", type=int, default=0, help="first rollout ID (default 0)")
    ack.add_argument("--consumer", required=True, help="consumer ID matching [A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
    args = parser.parse_args(argv)
    try:
        result = _run(args)
    except BundleError as exc:
        print(f"harborrl bundle: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
