"""End-to-end CLI matrix for a checkout containing the production bundle receiver."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harborrl.cli import main
from harborrl.portable import lock_task
from harborrl.trajectories.native import RewardProfile, digest, read_json


def test_portable_production_receiver_matrix(tmp_path, capsys):
    before = set(sys.modules)
    from harborrl.export.bundle import acknowledge_bundle, read_bundle

    source = Path(__file__).resolve().parents[2] / "examples/native/tasks/orders"
    task = shutil.copytree(source, tmp_path / "external")
    (task / "table.json").write_text('{"target":"dispatched-51"}')
    digests, bundle_ids = set(), set()
    for receiver in ("bundle", "slime"):
        for site in ("local", "hub"):
            output = tmp_path / f"{site}-{receiver}"
            args = ["run", str(task), "--site", site, "--output", str(output), "--replay"]
            if (site, receiver) != ("local", "bundle"):
                args.extend(["--to", receiver])
            assert main(args) == 0
            summary = json.loads(capsys.readouterr().out)
            assert summary["receiver"] == receiver and summary["evidence_kind"] == "synthetic"
            digests.add(summary["ir_digest"])
            if receiver == "bundle":
                batch, groups = read_bundle(output, allow_synthetic=True)
                assert digest(groups) == summary["ir_digest"]
                assert batch.groups[0].group_size == 2 and len(groups) == 1
                assert groups[0][1]["turns"][1]["model_output_text"] == "dispatched-51"
                assert summary["bundle_id"]
                bundle_ids.add(summary["bundle_id"])
                acknowledge_bundle(output, consumer="portable-cpu", allow_synthetic=True)
                assert not {"torch", "slime", "ray", "transformers"}.intersection(set(sys.modules) - before)
            else:
                assert read_json(output / "slime-summary.json") == summary
                assert [s["trajectory_id"] for s in summary["samples"]] == [
                    unit.trajectory_id for unit in batch.groups[0].trajectories for _ in unit.turns
                ]
    assert len(digests) == len(bundle_ids) == 1


def test_inspected_catalog_replays_selected_profile_across_formats(tmp_path, capsys):
    from harborrl.export.bundle import read_bundle
    from harborrl.tasks.jsonl_provider import JsonlTaskProvider
    from harborrl.tasks.provider import NativeTaskProvider

    source = Path(__file__).resolve().parents[2] / "examples/native/tasks/orders"
    tasks = tmp_path / "external tasks"
    orders = shutil.copytree(source, tasks / "orders")
    other = shutil.copytree(source, tasks / "orders-old")
    (other / "table.json").write_text('{"target":"unavailable"}')
    profile = {"key": "accuracy", "scale": 3, "offset": -1, "raw_range": [0, 1]}
    settings = tmp_path / "profile.json"
    settings.write_text(json.dumps(profile))
    catalogs = [tmp_path / "locks" / name for name in ("tasks.json", "tasks.jsonl")]
    for path, provider in zip(catalogs, (NativeTaskProvider(), JsonlTaskProvider()), strict=True):
        assert main(["hub", "inspect", "--tasks-dir", str(tasks), "--dataset", "orders",
                     "--revision", "v1", "--run-dir", str(tmp_path / "reports"),
                     "--task", other.name, "--task", orders.name, "--reward-profile", str(settings),
                     "--write-catalog", str(path)]) == 0
        assert json.loads(capsys.readouterr().out)["locked_tasks"] == [other.name, orders.name]
        _, entry = provider.catalog({"tasks": {"catalog": str(path)}})
        assert entry["reward_profile"] == profile and entry["path"] == str(orders.resolve())

    other.rename(tmp_path / "offline")
    results = []
    for site, path in zip(("local", "hub"), catalogs, strict=True):
        output = tmp_path / site
        args = ["run", orders.name, "--catalog", str(path), "--site", site, "--output", str(output)]
        with pytest.raises(SystemExit):
            main(args)
        assert not output.exists()
        assert main([*args, "--replay"]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert main(["bundle", "verify", str(output), "--allow-synthetic"]) == 0
        assert json.loads(capsys.readouterr().out)["bundle_id"] == summary["bundle_id"]
        batch, groups = read_bundle(output, allow_synthetic=True)
        assert summary["task_digest"] == entry["task_digest"]
        assert [unit.reward for unit in batch.groups[0].trajectories] == [-1.0, 2.0]
        for slot, ir in enumerate(groups[0]):
            assert ir["identity"]["reward_digest"] == RewardProfile(**profile).digest
            assert ir["evaluation"]["raw_rewards"] == {"accuracy": slot}
            assert ir["evaluation"]["reward_profile"] == profile
        results.append((summary, batch, groups))
        with pytest.raises(ValueError, match="matching"):
            lock_task(str(orders), catalog=path)
    assert results[0] == results[1]


def test_standalone_orders_adapter(tmp_path, monkeypatch):
    from harborrl.export.bundle import BundleError, acknowledge_bundle, read_bundle
    from harborrl.export.contract import TrainingBatch
    from harborrl.export.validate import validate_batch

    root = Path(__file__).resolve().parents[2]
    script = tmp_path / "orders_adapter.py"
    shutil.copyfile(root / "examples/native/orders_adapter.py", script)
    # Make only the core package available from this checkout.
    package = tmp_path / "package"
    shutil.copytree(root / "harborrl", package / "harborrl", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setenv("PYTHONPATH", str(package))
    source = tmp_path / "order.json"
    output = tmp_path / "new directory"
    record = {"schema": "orders/v1", "order_id": "id-9", "revision": "r3", "status": "on hold"}
    command = [sys.executable, "-B", script.name, "--input", source.name, "--output", output.name]
    source.write_text(json.dumps(record))
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert read_json(output / "catalog.jsonl")["id"] == record["order_id"]
    bundle = output / "bundle"
    with pytest.raises(BundleError, match="synthetic"):
        read_bundle(bundle)
    batch, groups = read_bundle(bundle, allow_synthetic=True)
    assert isinstance(batch, TrainingBatch) and batch.schema_version == summary["batch_schema"]
    validate_batch(batch)
    assert groups[0][1]["turns"][-1]["model_output_text"] == record["status"]
    assert summary["rewards"] == [0.0, 1.0]
    receipt = acknowledge_bundle(bundle, consumer="orders-reader", allow_synthetic=True)
    assert receipt == summary["receipt"] and receipt["status"] == "received"
    assert receipt["synthetic"] and not receipt["training_committed"]
    assert len(list((bundle / "receipts").iterdir())) == 1

    source.write_text(json.dumps({**record, "schema": "orders/v2"}))
    rejected = subprocess.run([*command[:-1], "rejected"], cwd=tmp_path, text=True, capture_output=True, timeout=30)
    assert rejected.returncode != 0 and "expected an orders/v1 record" in rejected.stderr
    assert not (tmp_path / "rejected/catalog.jsonl").exists()
