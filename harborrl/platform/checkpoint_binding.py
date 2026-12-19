"""Verify a trusted training commit against local delivery and input evidence."""
from dataclasses import dataclass
import hashlib
import re

from harborrl.data._records import encode_line
from harborrl.data.shards import ShardReader
from harborrl.export.bundle import verify_receipt
from harborrl.trajectories.native import digest


@dataclass(frozen=True, kw_only=True)
class BackendCommit:
    """Independent trainer confirmation supplied at both save and recovery.

    Obtain the entire record, including the canonical next-row cursor, from
    the trusted backend after durable consumption. Use public, opaque identifiers.
    A bundle receipt alone cannot establish this record.
    """

    step: int
    trainer_id: str
    commit_id: str
    consumption_id: str
    status: str
    bundle_id: str
    consumer: str
    dataset_digest: str
    cursor: str


def verify_binding(step, *, dataset, cursor, bundle, backend_commit):
    """Return only portable evidence and a reader at the verified next row."""
    commit = backend_commit
    if (type(commit) is not BackendCommit or commit.status != "committed"
            or type(commit.step) is not int or commit.step != step):
        raise ValueError("expected a committed backend record for this checkpoint step")
    for field in ("trainer_id", "commit_id", "consumption_id"):
        value = getattr(commit, field)
        if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value)
                or value.lower() in {"unknown", "none", "null", "pending", "uncommitted"}):
            raise ValueError(f"invalid or unknown backend {field}")
    if dataset is None or bundle is None or cursor is None:
        raise ValueError("checkpoint binding requires a dataset, cursor and bundle")

    receipt = verify_receipt(bundle, consumer=commit.consumer)
    if receipt["bundle_id"] != commit.bundle_id:
        raise ValueError("backend bundle ID does not match the verified receipt")
    reader = ShardReader(dataset, cursor=cursor)
    if reader.digest != commit.dataset_digest:
        raise ValueError("backend dataset digest mismatch")
    if (type(commit.cursor) is not str or type(cursor) is not str
            or commit.cursor != cursor or cursor != reader.cursor):
        raise ValueError("backend cursor must match the exact checkpoint cursor")
    # Opening a reader verifies the index only. Check even skipped shards and
    # the end-of-data case without advancing the reader returned to the caller.
    checksum = hashlib.sha256()
    for row in ShardReader(dataset):
        checksum.update(encode_line(row))
    if checksum.hexdigest() != reader.digest:
        raise ValueError("verified rows do not match the dataset digest")

    return {
        "trainer_id": commit.trainer_id,
        "backend_commit_id": commit.commit_id,
        "consumption_id": commit.consumption_id,
        "status": commit.status,
        "bundle_id": receipt["bundle_id"],
        "consumer": receipt["consumer"],
        "receipt_digest": digest(receipt),
        "dataset_digest": reader.digest,
        "cursor": commit.cursor,
    }, reader
