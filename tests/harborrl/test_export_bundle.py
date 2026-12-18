"""Offline delivery contracts for complete native groups, including tool events."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import zipapp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest

from harborrl.export import bundle
from harborrl.export.bundle import BundleError, acknowledge_bundle, main, read_bundle, write_bundle
from harborrl.export.native import export_training_batch
from harborrl.trajectories.native import Identity, RewardProfile, assemble, digest, encode


def trajectory(group, slot, *, replay=False, result="row", tokenizer="tok", **changes):
    tag = f"{group}-{slot}"
    sampling = {"temperature": 1.0, "top_p": 1.0}
    profile = RewardProfile()
    fields = dict(run_id="run", batch_id="batch", group_id=group, slot_id=str(slot),
                  attempt_id=f"attempt-{tag}", trajectory_id=f"trajectory-{tag}", task_digest="task",
                  policy_version="1", harness_digest="profile", reward_digest=profile.digest,
                  sampling_digest=digest(sampling))
    identity = Identity(**{**fields, **changes})
    trial = f"trial-{tag}"
    context = {"identity": identity.to_dict(), "harbor_trial_id": trial}
    evaluation = {**context, **profile.resolve({"reward": slot}), "evaluation_status": "valid",
                  "source_result_digest": digest(tag), "source_artifact_digest": digest(slot),
                  "evidence_kind": "synthetic" if replay else "harbor"}
    call = {"type": "tool_use", "name": "lookup", "id": tag, "input": {"key": "target"}}
    observation = {"type": "tool_result", "tool_use_id": tag, "content": result}
    turns = []
    for index, block in enumerate((call, {"type": "text", "text": "done"})):
        request = {"tools": [{"name": "lookup"}], "messages": []}
        if index:
            request["messages"].append({"role": "user", "content": [observation]})
        turn = {**context, "request_id": f"q-{tag}-{index}", "response_id": f"a-{tag}-{index}",
                "engine_id": "engine", "policy_version": identity.policy_version, "role": "policy",
                "input_ids": [1, 2], "output_ids": [3], "logprobs": [-0.5], "logprob_semantics": "raw_model",
                "tokenizer_digest": tokenizer, "template_digest": "template", "delivery": "consumed_confirmed",
                "consumption_ref": "trace#consumed", "sampling": sampling, "client_request": request,
                "serving_input": {"input_ids": [1, 2]}, "response": {"content": [block]},
                "finish_reason": "end_turn" if index else "tool_use",
                "evidence_kind": "synthetic" if replay else "serving"}
        for key in ("client_request", "serving_input", "response"):
            turn[key + "_digest"] = digest(turn[key])
        turns.append(turn)
    seal = {**context, "pending_requests": 0, "status": "sealed", "errors": [],
            "request_ids": [turn["request_id"] for turn in turns], "turns_digest": digest(turns)}
    return assemble(identity, trial, turns, seal, evaluation)


def groups(**options):
    return [[trajectory(group, slot, **options) for slot in (0, 1)] for group in ("a", "b")]


def test_exact_native_round_trip_and_content_identity(tmp_path):
    original = groups()
    root = tmp_path / "bundle"
    manifest = write_bundle(root, original, group_size=2, rollout_ids=[7, 8])
    assert json.loads(json.dumps(manifest)) == manifest
    assert manifest == write_bundle(tmp_path / "copy", map(iter, original), rollout_id_base=7,
                                    allow_synthetic=True)
    assert manifest["mode"] == "real" and manifest["synthetic"] is False
    batch, restored = read_bundle(root)
    assert batch == export_training_batch(original, rollout_ids=[7, 8])
    assert restored == original
    assert digest({**asdict(batch), "policy_versions": sorted(batch.policy_versions)}) == manifest["batch_sha256"]
    for index, shard in enumerate(manifest["shards"]):
        raw = (root / shard["file"]).read_bytes()
        assert json.loads(raw) == original[index]
        assert shard["index"] == index and shard["bytes"] == len(raw)
        assert hashlib.sha256(raw).hexdigest() == shard["sha256"]
    changed = write_bundle(tmp_path / "changed", groups(result="other"), rollout_id_base=7)
    assert changed["batch_sha256"] == manifest["batch_sha256"]
    assert changed["bundle_id"] != manifest["bundle_id"]


def test_replay_requires_explicit_permission_at_each_boundary(tmp_path, capsys):
    root = tmp_path / "replay"
    original = groups(replay=True)
    for group in original:
        for ir in group:
            ir["readiness"] = "RL_READY"
    for flag in (False, 1, "false"):
        with pytest.raises(BundleError):
            write_bundle(root, original, allow_synthetic=flag)
    manifest = write_bundle(root, original, allow_synthetic=True)
    assert manifest["mode"] == "synthetic_replay" and manifest["synthetic"] is True
    with pytest.raises(BundleError, match="synthetic"):
        read_bundle(root)
    with pytest.raises(BundleError, match="synthetic"):
        acknowledge_bundle(root, consumer="reader")
    assert not (root / "receipts").exists()
    assert read_bundle(root, allow_synthetic=True)[1] == original
    assert main(["verify", str(root)]) != 0
    assert main(["verify", str(root), "--allow-synthetic"]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "synthetic_replay"
    receipt = acknowledge_bundle(root, consumer="reader", allow_synthetic=True)
    assert receipt["mode"] == "synthetic_replay" and receipt["training_committed"] is False
    with pytest.raises(BundleError, match="synthetic"):
        acknowledge_bundle(root, consumer="reader")


@pytest.mark.parametrize("change", ["duplicate-trajectory", "duplicate-attempt", "group", "policy", "tokenizer",
                                     "version", "seal", "reward", "incomplete", "extra-id", "duplicate-id"])
def test_export_rejections_do_not_publish(tmp_path, change):
    data = groups()
    ids = [7, 8]
    if change.startswith("duplicate-") and change != "duplicate-id":
        field = change.removeprefix("duplicate-") + "_id"
        data[1][0] = trajectory("b", 0, **{field: data[0][0]["identity"][field]})
    elif change == "group":
        data[1] = [trajectory("b", i, group_id="a", task_digest="other") for i in (0, 1)]
    elif change == "policy":
        data[1] = [trajectory("b", i, policy_version="2") for i in (0, 1)]
    elif change == "tokenizer":
        data[1][0] = trajectory("b", 0, tokenizer="other")
    elif change == "version":
        data[1][0]["schema_version"] = "3"
    elif change == "seal":
        data[1][0]["turns"].pop()
    elif change == "reward":
        data[1][0]["evaluation"]["training_reward"] = 1
    elif change == "incomplete":
        data[1].pop()
    else:
        ids = [7, 8, 9] if change == "extra-id" else [7, 7]
    with pytest.raises(BundleError):
        write_bundle(tmp_path / "bad", data, rollout_ids=ids, allow_synthetic=True)
    assert not (tmp_path / "bad").exists()


def test_failed_publication_is_never_consumable_or_overwritten(tmp_path, monkeypatch):
    def interrupt(*args):
        raise OSError("private-diagnostic")

    root = tmp_path / "bundle"
    monkeypatch.setattr(bundle, "publish_once", interrupt)
    with pytest.raises(BundleError) as error:
        write_bundle(root, groups())
    assert "private-diagnostic" not in str(error.value)
    assert not (root / "COMMITTED").exists()
    with pytest.raises(BundleError):
        read_bundle(root)
    with pytest.raises(BundleError, match="already exists"):
        write_bundle(root, groups())


@pytest.mark.parametrize("damage", ["missing", "extra", "whitespace", "truncated", "marker", "manifest"])
def test_byte_damage_prevents_read_and_receipt(tmp_path, damage):
    root = tmp_path / "bundle"
    write_bundle(root, groups())
    shard = root / "group-000000.json"
    if damage == "missing":
        shard.unlink()
    elif damage == "extra":
        (root / "group-000002.json").write_bytes(shard.read_bytes())
    elif damage == "marker":
        (root / "COMMITTED").write_bytes(b"{}")
    elif damage == "manifest":
        path = root / "manifest.json"
        path.write_bytes(path.read_bytes() + b" ")
    else:
        raw = shard.read_bytes()
        shard.write_bytes(raw[:-1] if damage == "whitespace" else raw[:100])
    with pytest.raises(BundleError):
        read_bundle(root)
    with pytest.raises(BundleError):
        acknowledge_bundle(root, consumer="reader")
    assert not (root / "receipts").exists()


def reseal(root, manifest):
    body = {k: v for k, v in manifest.items() if k != "bundle_id"}
    raw = encode({**body, "bundle_id": digest(body)}) + b"\n"
    (root / "manifest.json").write_bytes(raw)
    (root / "COMMITTED").write_bytes(encode({"manifest_sha256": hashlib.sha256(raw).hexdigest()}) + b"\n")


@pytest.mark.parametrize("damage", ["order", "path", "duplicate-key", "trajectory", "rollout", "batch",
                                     "schema_version", "ir_schema_version", "batch_schema_version",
                                     "mode", "count", "extra"])
def test_recheck_semantics_even_with_fresh_outer_hashes(tmp_path, damage):
    root = tmp_path / "bundle"
    manifest = write_bundle(root, groups())
    shard = manifest["shards"][0]
    if damage == "order":
        manifest["shards"].reverse()
    elif damage == "path":
        shard["file"] = "../untrusted.json"
    elif damage in {"duplicate-key", "trajectory"}:
        path = root / shard["file"]
        data = path.read_bytes()
        if damage == "duplicate-key":
            data = data.replace(b'"role":"policy"', b'"role":"policy","role":"policy"', 1)
        else:
            data = data.replace(b'"training_reward":0.0', b'"training_reward":1.0', 1)
        path.write_bytes(data)
        shard.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    elif damage == "rollout":
        manifest["rollout_ids"] = [10, 11]
    elif damage == "batch":
        manifest["batch_sha256"] = "0" * 64
    elif damage.endswith("version"):
        manifest[damage] = "unsupported"
    elif damage == "mode":
        manifest.update(mode="synthetic_replay", synthetic=True)
    elif damage == "count":
        manifest["group_count"] = 2.0
    else:
        manifest["extra_id"] = "unexpected"
    reseal(root, manifest)
    with pytest.raises(BundleError):
        read_bundle(root, allow_synthetic=True)


def test_receipts_are_per_consumer_idempotent_and_conflict_checked(tmp_path):
    root = tmp_path / "bundle"
    manifest = write_bundle(root, groups())
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(lambda name: acknowledge_bundle(root, consumer=name), ["a", "a", "b"]))
    assert receipts[0] == receipts[1] != receipts[2]
    assert receipts[0]["bundle_id"] == manifest["bundle_id"]
    assert receipts[0]["status"] == "received" and receipts[0]["training_committed"] is False
    files = list((root / "receipts").iterdir())
    assert len(files) == 2
    path = next(path for path in files if json.loads(path.read_bytes())["consumer"] == "a")
    conflict = encode({**receipts[0], "training_committed": True}) + b"\n"
    path.write_bytes(conflict)
    with pytest.raises(BundleError, match="conflict"):
        acknowledge_bundle(root, consumer="a")
    assert path.read_bytes() == conflict
    with pytest.raises(BundleError):
        acknowledge_bundle(root, consumer="../bad")
    (root / "COMMITTED").unlink()
    with pytest.raises(BundleError):
        acknowledge_bundle(root, consumer="b")


@pytest.mark.parametrize("limit", ["_MAX_TRAJECTORIES", "_MAX_GROUPS", "_MAX_TOKENS", "_MAX_SHARD",
                                   "_MAX_TOTAL", "_MAX_MANIFEST"])
def test_limits_apply_to_both_sides(tmp_path, monkeypatch, limit):
    root = tmp_path / "bundle"
    write_bundle(root, groups())
    monkeypatch.setattr(bundle, limit, 1)
    with pytest.raises(BundleError):
        read_bundle(root)
    with pytest.raises(BundleError):
        write_bundle(tmp_path / "new", groups())
    assert not (tmp_path / "new").exists()


def test_traversal_and_symlinks_are_rejected(tmp_path):
    root = tmp_path / "bundle"
    write_bundle(root, groups())
    with pytest.raises(BundleError):
        read_bundle(root / ".." / "bundle")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows symlink creation privilege unavailable")
    with pytest.raises(BundleError):
        read_bundle(alias)
    with pytest.raises(BundleError):
        write_bundle(alias / "new", groups())
    (root / "receipts").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(BundleError):
        acknowledge_bundle(root, consumer="reader")
    (root / "receipts").unlink()
    shard = root / "group-000000.json"
    target = shard.rename(tmp_path / "target.json")
    shard.symlink_to(target)
    with pytest.raises(BundleError):
        read_bundle(root)


def test_cli_rejects_private_input_without_echo(tmp_path, capsys):
    source = tmp_path / "private-name.json"
    source.write_bytes(b'{"private-key":0,"private-key":1}')
    assert main(["write", str(tmp_path / "out"), "--input", str(source)]) == 2
    with pytest.raises(SystemExit):
        main(["verify", str(source), "--private-argument"])
    captured = capsys.readouterr()
    assert not captured.out and "duplicate JSON key" in captured.err
    assert "private" not in captured.err and "Traceback" not in captured.err
    assert not (tmp_path / "out").exists()


def test_cli_grouped_and_individual_files_across_isolated_processes(tmp_path):
    # Only the packaged Python modules are available, with no site packages or examples.
    stage = tmp_path / "package"
    source = Path(bundle.__file__).parents[1]
    for folder in ("export", "trajectories"):
        destination = stage / "harborrl" / folder
        destination.mkdir(parents=True)
        for module in (source / folder).glob("*.py"):
            shutil.copyfile(module, destination / module.name)
    shutil.copyfile(source / "__init__.py", stage / "harborrl" / "__init__.py")
    app = tmp_path / "bundle.pyz"
    zipapp.create_archive(stage, app, main="harborrl.export.bundle:main")

    def invoke(*args):
        result = subprocess.run([sys.executable, "-B", "-I", "-S", app, *args],
                                text=True, capture_output=True, check=True, timeout=20)
        assert not result.stderr and "private" not in result.stdout
        return json.loads(result.stdout)

    data = groups(result="private tool observation", replay=True)
    nested = tmp_path / "native-ir.json"
    nested.write_bytes(encode(data))
    root = tmp_path / "grouped"
    summary = invoke("write", root, "--input", nested, "--allow-synthetic", "--rollout-id-base", "7")
    assert summary["mode"] == "synthetic_replay" and summary["trajectory_count"] == 4
    assert invoke("verify", root, "--allow-synthetic") == summary
    args = ["ack", root, "--consumer", "loader", "--allow-synthetic"]
    receipt = invoke(*args)
    assert receipt == invoke(*args) and receipt["bundle_id"] == summary["bundle_id"]
    files = []
    for index, ir in enumerate((data[0][0], data[1][0], data[0][1], data[1][1])):
        path = tmp_path / f"trajectory-{index}.json"
        path.write_bytes(encode(ir))
        files.append(path)
    other = tmp_path / "individual"
    assert invoke("write", other, "--input", *files, "--group-size", "2", "--rollout-id-base", "7",
                  "--allow-synthetic") == summary
    assert read_bundle(other, allow_synthetic=True)[1] == data
    denied = subprocess.run([sys.executable, "-B", "-E", "-S", "-m", "harborrl.export.bundle", "verify", root],
                            text=True, capture_output=True, timeout=20)
    assert denied.returncode == 2 and "synthetic" in denied.stderr and not denied.stdout
