"""Offline checkpoint recovery with independent trainer and delivery evidence."""
from dataclasses import asdict, replace
import hashlib
import json
import sys

import pytest
from test_checkpoint_guard import archive, checkpoint, expected_files, writer_data
from test_export_bundle import groups

from harborrl.data.shards import ShardReader, index_dataset
from harborrl.export.bundle import acknowledge_bundle, verify_receipt, write_bundle
from harborrl.platform import checkpoint_guard as guard
from harborrl.platform.checkpoint_binding import BackendCommit
from harborrl.trajectories.native import digest, encode


TRACKER = "latest_checkpointed_iteration.txt"


@pytest.fixture
def save(tmp_path):
    source = tmp_path / "rows.jsonl"
    source.write_bytes(b'{"input":"first"}\n{"input":"second"}\n')
    dataset = tmp_path / "index"
    info = index_dataset(source, dataset, source="example", license="MIT", shard_rows=1)
    dataset_digest = info["dataset_digest"]
    reader = ShardReader(dataset)
    next(reader)
    bundle = tmp_path / "bundle"
    manifest = write_bundle(bundle, groups())
    acknowledge_bundle(bundle, consumer="loader")
    commit = BackendCommit(step=1, status="committed", trainer_id="trainer", commit_id="update-1",
                           consumption_id="item-1", bundle_id=manifest["bundle_id"], consumer="loader",
                           dataset_digest=dataset_digest, cursor=f"{dataset_digest}:1")
    root = tmp_path / "checkpoints"
    checkpoint(root, 0)
    path = root / "iter_0000001"
    path.mkdir()
    for name, data in writer_data(1).items():
        (path / name).write_bytes(data)
    return root, reader, dict(dataset=dataset, bundle=bundle, backend_commit=commit)


def publish(root, reader, evidence):
    marker = guard.commit_checkpoint(root, 1, expected_files=expected_files(1), cursor=reader.cursor, **evidence)
    (root / TRACKER).write_text("1")
    return marker


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


@pytest.mark.parametrize("at_end", [False, True])
def test_portable_read_only_recovery_and_repeat(tmp_path, save, at_end):
    root, reader, evidence = save
    commit = evidence["backend_commit"]
    if at_end:
        next(reader)
        commit = replace(commit, commit_id="update-2", consumption_id="item-2", cursor=f"{commit.dataset_digest}:2")
        evidence["backend_commit"] = commit
    marker = publish(*save)
    raw = marker.with_suffix(".json").read_bytes()
    assert marker.read_text() == hashlib.sha256(raw).hexdigest()
    record = json.loads(raw)
    receipt = verify_receipt(evidence["bundle"], consumer="loader")
    assert receipt["training_committed"] is False
    assert record["files"] == expected_files(1) and record["step"] == 1
    assert record["binding"] == dict(trainer_id="trainer", backend_commit_id=commit.commit_id,
                                     consumption_id=commit.consumption_id, status="committed",
                                     bundle_id=receipt["bundle_id"], consumer="loader", receipt_digest=digest(receipt),
                                     dataset_digest=reader.digest, cursor=commit.cursor)
    for key in ("dataset", "bundle"):
        evidence[key] = evidence[key].rename(tmp_path / f"moved-{key}")
    root = root.rename(tmp_path / "moved-checkpoints")
    before = snapshot(tmp_path)
    for _ in range(2):
        result = guard.restore_checkpoint(root, **evidence)
        assert result["step"] == 1 and result["path"] == root / "iter_0000001"
        assert result["reader"].cursor == reader.cursor
        assert [row["input"] for row in result["reader"]] == ([] if at_end else ["second"])
    with pytest.raises(ValueError, match="already committed"):
        publish(root, reader, evidence)
    assert snapshot(tmp_path) == before


def test_save_rejects_reader_past_the_confirmed_position(save):
    root, reader, evidence = save
    fields = asdict(evidence["backend_commit"])
    del fields["cursor"]
    with pytest.raises(TypeError, match="cursor"):
        BackendCommit(**fields)
    before = snapshot(root)
    next(reader)
    assert reader.done
    with pytest.raises(ValueError, match="backend cursor"):
        publish(*save)
    assert snapshot(root) == before


@pytest.mark.parametrize("variant", ["missing", "offset", "uppercase", "padded"])
def test_only_the_exact_backend_cursor_can_save_or_restore(save, variant):
    root, reader, evidence = save
    commit = evidence["backend_commit"]
    cursor = {"missing": None, "offset": f"{commit.dataset_digest}:2",
              "uppercase": commit.cursor.upper(), "padded": f"{commit.dataset_digest}:01"}[variant]
    changed = dict(evidence, backend_commit=replace(commit, cursor=cursor))
    with pytest.raises(ValueError, match="backend cursor"):
        publish(root, reader, changed)
    publish(*save)
    with pytest.raises(ValueError, match="backend cursor"):
        guard.restore_checkpoint(root, **changed)


@pytest.mark.parametrize("change", [
    {"status": "unknown"}, {"status": "received"}, {"step": True}, {"step": 2}, {"commit_id": "unknown"},
    {"commit_id": None}, {"trainer_id": "../trainer"}, {"consumption_id": ""}, {"consumer": "other"},
    {"bundle_id": "0" * 64}, {"dataset_digest": "0" * 64},
])
def test_invalid_backend_cannot_publish(save, change):
    root, reader, evidence = save
    evidence["backend_commit"] = replace(evidence["backend_commit"], **change)
    before = snapshot(root)
    with pytest.raises(ValueError):
        publish(root, reader, evidence)
    assert snapshot(root) == before


def test_receipt_is_never_a_commit_and_partial_binding_cannot_publish(tmp_path, save):
    root, reader, evidence = save
    receipt = verify_receipt(evidence["bundle"], consumer="loader")
    options = dict(evidence, cursor=reader.cursor)
    before = snapshot(tmp_path)
    for change in ({"backend_commit": receipt}, {"backend_commit": None}, {"dataset": None}, {"bundle": None},
                   {"cursor": None}, {"cursor": f"{reader.digest}:3"}, {"cursor": f"{reader.digest}:01"}):
        with pytest.raises(ValueError):
            guard.commit_checkpoint(root, 1, expected_files=expected_files(1), **{**options, **change})
    files = expected_files(1)
    files["common.pt"]["path"] = str(tmp_path)
    with pytest.raises(ValueError, match="only bytes and sha256"):
        guard.commit_checkpoint(root, 1, expected_files=files, **options)
    assert snapshot(tmp_path) == before


def test_requires_existing_receipt_and_rejects_synthetic_delivery(tmp_path, save):
    root, reader, evidence = save
    directory = evidence["bundle"] / "receipts"
    next(directory.iterdir()).unlink()
    directory.rmdir()
    with pytest.raises(ValueError, match="missing bundle receipt"):
        publish(*save)
    assert not directory.exists()
    replay = tmp_path / "replay"
    manifest = write_bundle(replay, groups(replay=True), allow_synthetic=True)
    acknowledge_bundle(replay, consumer="loader", allow_synthetic=True)
    commit = replace(evidence["backend_commit"], bundle_id=manifest["bundle_id"])
    with pytest.raises(ValueError, match="synthetic"):
        publish(root, reader, dict(evidence, bundle=replay, backend_commit=commit))
    assert not (root / ".harborrl-commits" / "iter_0000001.json").exists()


@pytest.mark.parametrize("damage", ["checkpoint", "marker", "manifest", "cursor", "bundle", "delivery",
                                    "missing-receipt", "receipt", "index", "past-row", "next-row"])
def test_restore_checks_all_bytes_without_repair_or_fallback(tmp_path, save, damage):
    root, reader, evidence = save
    marker = publish(*save)
    manifest = marker.with_suffix(".json")
    bundle, dataset = evidence["bundle"], evidence["dataset"]
    receipt = next((bundle / "receipts").iterdir())
    if damage == "checkpoint":
        (root / "iter_0000001" / "0.distcp").write_bytes(archive(b"edit"))
    elif damage == "marker":
        marker.write_bytes(b"invalid")
    elif damage == "manifest":
        manifest.unlink()
    elif damage == "cursor":
        manifest.write_bytes(manifest.read_bytes().replace(reader.cursor.encode(), f"{reader.digest}:2".encode()))
    elif damage == "bundle":
        (bundle / "group-000000.json").write_bytes(b"[]")
    elif damage == "delivery":
        (bundle / "COMMITTED").unlink()
    elif damage == "missing-receipt":
        receipt.unlink()
    elif damage == "receipt":
        receipt.write_bytes(encode({**json.loads(receipt.read_bytes()), "training_committed": True}) + b"\n")
    elif damage == "index":
        (dataset / "shards.idx").write_bytes(b"")
    else:
        (dataset / ("part-00000000.jsonl" if damage == "past-row" else "part-00000001.jsonl")).write_bytes(b"{}\n")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError):
        guard.restore_checkpoint(root, **evidence)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("change", [{"trainer_id": "other"}, {"commit_id": "other"}, {"consumption_id": "other"},
                                    {"consumer": "other"}, {"status": "unknown"}, {"step": 0}])
def test_restore_requires_independent_matching_confirmation(save, change):
    root, _, evidence = save
    publish(*save)
    acknowledge_bundle(evidence["bundle"], consumer="other")
    evidence["backend_commit"] = replace(evidence["backend_commit"], **change)
    with pytest.raises(ValueError, match="binding|backend"):
        guard.restore_checkpoint(root, **evidence)


def test_other_valid_inputs_and_receipt_cannot_replace_the_saved_ones(tmp_path, save):
    root, _, evidence = save
    publish(*save)
    other_data = tmp_path / "other-index"
    index_dataset(tmp_path / "rows.jsonl", other_data, source="other", license="MIT")
    other_bundle = tmp_path / "other-bundle"
    manifest = write_bundle(other_bundle, groups(result="different"))
    receipt = acknowledge_bundle(other_bundle, consumer="loader")
    commit = replace(evidence["backend_commit"], bundle_id=manifest["bundle_id"])
    with pytest.raises(ValueError, match="different dataset"):
        guard.restore_checkpoint(root, **dict(evidence, dataset=other_data))
    with pytest.raises(ValueError, match="binding conflicts"):
        guard.restore_checkpoint(root, **dict(evidence, bundle=other_bundle, backend_commit=commit))
    for invalid in (None, receipt):
        with pytest.raises(ValueError, match="backend record"):
            guard.restore_checkpoint(root, **dict(evidence, backend_commit=invalid))


@pytest.mark.parametrize("change", [None, "offset", {"cursor": None}, {"cursor": "0" * 64 + ":1"},
                                    {"status": "received"}, {"receipt_digest": "0" * 64}, {"extra": True}])
def test_resealed_binding_still_requires_valid_evidence(save, change):
    root, _, evidence = save
    marker = publish(*save)
    manifest = marker.with_suffix(".json")
    record = json.loads(manifest.read_bytes())
    if change is None:
        del record["binding"]
    elif change == "offset":
        record["binding"]["cursor"] = f"{record['binding']['dataset_digest']}:2"
    else:
        record["binding"].update(change)
    manifest.write_bytes(encode(record))
    marker.write_text(hashlib.sha256(manifest.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        guard.restore_checkpoint(root, **evidence)
    assert guard.prune(root, 1) == [] and (root / "iter_0000000").exists()


def test_interrupted_publication_allows_only_the_original_retry(save, monkeypatch):
    root, reader, evidence = save
    original = guard._publish

    def interrupt(path, data):
        if path.suffix == ".commit":
            raise OSError("interrupted before commit")
        original(path, data)

    with monkeypatch.context() as context:
        context.setattr(guard, "_publish", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            publish(*save)
    assert (root / TRACKER).read_text() == "0"
    (root / TRACKER).write_text("1")
    with pytest.raises(ValueError, match="missing trusted writer commit"):
        guard.restore_checkpoint(root, **evidence)
    assert guard.prune(root, 1) == [] and (root / "iter_0000000").exists()
    with pytest.raises(ValueError, match="conflicting pending"):
        guard.commit_checkpoint(root, 1, expected_files=expected_files(1))
    commit = evidence["backend_commit"]
    changed = dict(evidence, backend_commit=replace(commit, cursor=f"{commit.dataset_digest}:2"))
    with pytest.raises(ValueError, match="conflicting pending"):
        guard.commit_checkpoint(root, 1, expected_files=expected_files(1), cursor=f"{reader.digest}:2", **changed)
    publish(*save)
    assert guard.restore_checkpoint(root, **evidence)["reader"].cursor == reader.cursor


def test_bound_checkpoint_blocks_ordinary_launch_and_retention(tmp_path, save, monkeypatch, capsys):
    root, _, evidence = save
    with pytest.raises(ValueError, match="missing or unsupported checkpoint binding"):
        guard.restore_checkpoint(root, **evidence)
    marker = publish(*save)
    assert [entry["step"] for entry in guard.complete_checkpoints(root)] == [0]
    monkeypatch.setattr(guard.subprocess, "Popen", lambda *a, **kw: pytest.fail("child started"))
    monkeypatch.setattr(sys, "argv", ["guard", "--checkpoint-root", str(tmp_path / "output"),
                                      "--resume-root", str(root), "--min-free-gb", "0", "--", "train"])
    with pytest.raises(RuntimeError, match="restore_checkpoint"):
        guard.main()
    monkeypatch.setattr(sys, "argv", ["guard", "commit", "--checkpoint-root", str(root),
                                      "--manifest", str(marker.with_suffix(".json"))])
    with pytest.raises(SystemExit) as error:
        guard.main()
    assert error.value.code == 2 and "original evidence" in capsys.readouterr().err
    assert guard.prune(root, 1) == []
    checkpoint(root, 2)
    assert guard.prune(root, 1) == []
    assert (root / "iter_0000000").exists() and (root / "iter_0000001").exists()


def test_restore_rechecks_tracker_before_return(save, monkeypatch):
    root, _, evidence = save
    publish(*save)
    original = guard._sha256

    def move_tracker(path):
        (root / TRACKER).write_text("0")
        return original(path)

    monkeypatch.setattr(guard, "_sha256", move_tracker)
    with pytest.raises(ValueError, match="tracker changed"):
        guard.restore_checkpoint(root, **evidence)
