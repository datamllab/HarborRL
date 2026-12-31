"""CPU contracts for the portable runner, independent of the bundle receiver."""
import json
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from harborrl.cli import main
from harborrl.portable import collect, hub, lock_task, replay, run
from harborrl.trajectories.native import digest, encode, read_json, require_ready, validate_v2

ORDERS = Path(__file__).resolve().parents[2] / "examples/native/tasks/orders"


@pytest.fixture
def orders(tmp_path):
    root = shutil.copytree(ORDERS, tmp_path / "external orders")
    (root / "table.json").write_text('{"target":"in transit-27","other":"unused"}')
    (root / "tests/test.sh").write_text("#!/bin/sh\nexit 93\n")
    return root


@pytest.fixture
def loopback(monkeypatch):
    servers, calls = [], []
    make, send = hub.make_hub_server, hub.HTTPConnection.request

    def record_server(manager, **kwargs):
        assert kwargs["host"] == "127.0.0.1" and kwargs["port"] == 0
        server = make(manager, **kwargs)
        servers.append((manager, server))
        return server

    def record_request(client, method, path, *args, **kwargs):
        assert (client.host, client.port) == servers[-1][1].server_address
        assert 0 < client.timeout <= 5
        calls.append((method, path))
        return send(client, method, path, *args, **kwargs)

    monkeypatch.setattr(hub, "make_hub_server", record_server)
    monkeypatch.setattr(hub.HTTPConnection, "request", record_request)
    yield calls
    assert servers
    for manager, server in servers:
        assert server.fileno() == -1 and not manager.scheduler_thread.is_alive()
        assert not manager.run_root.exists()
    assert all(t.name != "portable-hub" for t in threading.enumerate())


def test_real_loopback_replays_external_table_without_changing_identity(orders, tmp_path, loopback):
    locked = lock_task(orders)
    batch, groups = collect(locked, replay=True)
    assert not loopback
    copy = shutil.copytree(orders, tmp_path / "relocated")
    assert collect(copy, site="hub", replay=True) == (batch, groups)
    assert loopback == [("POST", "/hub/rollout_tasks"), ("GET", "/pull/rollout_task"),
                        ("POST", "/report/rollout_result"), ("POST", "/hub/rollout_tasks/status")]
    assert lock_task(copy).task_digest == lock_task(orders).task_digest == locked.task_digest
    assert str(tmp_path) not in str(groups)
    assert [unit.reward for unit in batch.groups[0].trajectories] == [0.0, 1.0]
    for slot, ir in enumerate(groups[0]):
        assert not validate_v2(ir) and ir["readiness"] == "CONTRACT_READY"
        with pytest.raises(ValueError, match="synthetic_evidence"):
            require_ready(ir)
        first, second = ir["turns"]
        receipt = ir["evaluation"]
        assert first["evidence_kind"] == second["evidence_kind"] == receipt["evidence_kind"] == "synthetic"
        call, = first["response"]["content"]
        event, = receipt["tool_events"]
        observed = second["serving_input"]["messages"][-1]
        assert event["tool_use_id"] == event["consumed_id"] == call["id"] == observed["tool_call_id"]
        assert event["result_digest"] == event["consumed_digest"] == digest("in transit-27")
        assert observed["content"] == "in transit-27"
        assert bytes(second["input_ids"]) == encode(second["serving_input"])
        assert (bytes(second["output_ids"]).decode() == "in transit-27") == bool(slot)


def test_slime_cli_validates_samples_preserving_training_gate(orders, tmp_path, capsys):
    from harborrl.backends.slime_v032.converter import convert_samples_to_train_data
    from harborrl.backends.slime_v032.rollout import to_slime_samples

    site = tmp_path / "site.yaml"
    site.write_text("mode: hub\n")
    results = []
    for name in ("local", str(site)):
        dest = tmp_path / f"dest-{len(results)}"
        assert main(["run", str(orders), "--site", name, "--to", "slime",
                     "--output", str(dest), "--replay"]) == 0
        summary = read_json(dest / "slime-summary.json")
        assert json.loads(capsys.readouterr().out) == summary
        results.append(summary)
    assert results[0] == results[1]
    assert summary["sample_count"] == 4 and summary["group_sizes"] == [2]
    assert not summary["training_data_validated"]
    assert [s["rollout_id"] for s in summary["samples"]] == [0, 0, 1, 1]
    assert [s["turn"] for s in summary["samples"]] == [0, 1, 0, 1]
    assert all(0 < s["mask_sum"] == s["response_length"] < s["tokens"] for s in summary["samples"])
    batch, groups = collect(orders, replay=True)
    assert summary["ir_digest"] == digest(groups)
    samples = to_slime_samples(batch, groups, sample_factory=SimpleNamespace)
    with pytest.raises(ValueError, match="synthetic_evidence"):
        convert_samples_to_train_data(SimpleNamespace(n_samples_per_prompt=2), samples)


def test_cli_requires_explicit_replay_and_declarative_site(orders, tmp_path):
    dest = tmp_path / "output"
    args = ["run", str(orders), "--to", "slime", "--output", str(dest)]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    site = tmp_path / "site.yaml"
    site.write_text("mode: hub\ncommand: run\n")
    with pytest.raises(SystemExit):
        main([*args, "--replay", "--site", str(site)])
    assert not dest.exists()
    with pytest.raises(ValueError, match="outside"):
        run(orders, output=orders / "results", replay=True, to="slime")


def test_selected_catalog_lock_and_runtime_recheck(orders, tmp_path):
    entry = {"id": "order", "revision": "v1", "path": orders.name,
             "task_digest": lock_task(orders).task_digest, "reward_profile": {}}
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([entry, {**entry, "id": "another", "path": "absent"}]))
    locked = lock_task("order", catalog=catalog)
    assert locked == lock_task(orders)
    with pytest.raises(ValueError, match="matching"):
        lock_task("missing", catalog=catalog)
    (orders / "table.json").write_text('{"target":"changed"}')
    with pytest.raises(ValueError, match="content changed"):
        lock_task("order", catalog=catalog)
    with pytest.raises(ValueError, match="content changed"):
        collect(locked, replay=True)


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_catalog_does_not_bypass_local_file_checks(orders, tmp_path, suffix):
    entry = {"id": "orders", "revision": "v1", "path": orders.name,
             "task_digest": lock_task(orders).task_digest, "reward_profile": {}}
    catalog = tmp_path / ("catalog" + suffix)

    def select(path):
        row = {**entry, "path": str(path)}
        catalog.write_text(json.dumps(row if suffix == ".jsonl" else [row]))
        return lock_task("orders", catalog=catalog)

    with pytest.raises(ValueError, match="local filesystem"):
        select("//server/share/orders")
    os.link(orders / "table.json", tmp_path / "alias")
    with pytest.raises(ValueError, match="regular task file"):
        select(orders.name)
    (tmp_path / "alias").unlink()
    alias = tmp_path / "linked"
    alias.symlink_to(orders, target_is_directory=True)
    with pytest.raises(ValueError, match="links"):
        select(alias)


def test_trusted_sources_still_require_matching_valid_evidence(orders):
    batch, groups = collect(orders, replay=True)
    with pytest.raises(ValueError, match="exactly one"):
        collect(orders, replay=True, ir_groups=groups)
    with pytest.raises(ValueError, match="synthetic_evidence"):
        collect(orders, ir_groups=groups)
    assert collect(orders, collector=replay.replay_orders, allow_synthetic=True) == (batch, groups)
    assert collect(orders, ir_groups=groups, allow_synthetic=True) == (batch, groups)
    with pytest.raises(ValueError, match="locked task"):
        collect(ORDERS, ir_groups=groups, allow_synthetic=True)
    groups[0][0]["turns"][1]["output_ids"][0] += 1
    with pytest.raises(ValueError, match="request_completeness"):
        collect(orders, ir_groups=groups, allow_synthetic=True)


@pytest.mark.parametrize("data", ['{}', '{"target":true}', '{"target":"../secret"}',
                                  '{"target":"a","target":"b"}', '{"target":"<tool_call>"}'])
def test_bad_table_fails_closed(orders, data):
    (orders / "table.json").write_text(data)
    with pytest.raises(ValueError):
        collect(orders, replay=True)


def test_reject_link_and_unsupported_native_profile(orders, tmp_path):
    os.link(orders / "table.json", tmp_path / "alias")
    with pytest.raises(ValueError, match="regular task file"):
        lock_task(orders)
    (tmp_path / "alias").unlink()
    (orders / "task.toml").write_text("[environment]\ngpus = 1\ndocker_image = 'unused'\n")
    with pytest.raises(ValueError, match="accelerator"):
        lock_task(orders)


def test_reject_extra_arguments_and_changed_observation(orders, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(replay, "_LOOKUP", replay._LOOKUP.replace('"target"', '"target","path":"other"'))
        with pytest.raises(ValueError, match="only lookup"):
            collect(orders, replay=True)
    lookup = replay._lookup
    monkeypatch.setattr(replay, "_lookup", lambda *args: {**lookup(*args), "content": "mismatch"})
    with pytest.raises(ValueError, match="not consumed"):
        collect(orders, replay=True)


def test_hub_reports_failed_execution_and_releases_resources(orders, loopback):
    def change_task(task):
        assert loopback[-1] == ("GET", "/pull/rollout_task")
        groups = replay.replay_orders(task)
        (task.path / "table.json").write_text('{"target":"changed"}')
        return groups

    with pytest.raises(ValueError, match="content changed"):
        collect(orders, site="hub", collector=change_task, allow_synthetic=True)
    assert loopback[-2:] == [("POST", "/report/rollout_result"), ("POST", "/hub/rollout_tasks/status")]


@pytest.mark.parametrize("failed", [False, True], ids=["completed", "failed"])
@pytest.mark.parametrize("forged", [False, True], ids=["valid", "forged"])
def test_hub_report_digest(orders, loopback, monkeypatch, failed, forged):
    request = hub._request
    posted = None

    def with_digest(port, path, body=None, **kwargs):
        nonlocal posted
        reply = request(port, path, body, **kwargs)
        if path == "/report/rollout_result":
            posted = body["result"]
        elif path == "/hub/rollout_tasks/status":
            assert posted["success"] is not failed
            state = reply["tasks"][body["task_ids"][0]]
            state["report_digest"] = digest(None) if forged else digest(posted)
        return reply

    monkeypatch.setattr(hub, "_request", with_digest)
    if failed:
        (orders / "table.json").write_text("{}")
    if forged or failed:
        with pytest.raises(ValueError, match="Hub receipt mismatch" if forged else "bounded order table"):
            collect(orders, site="hub", replay=True)
    else:
        assert collect(orders, site="hub", replay=True) == collect(orders, replay=True)
    assert loopback[-1] == ("POST", "/hub/rollout_tasks/status")


@pytest.mark.parametrize("endpoint,reason", [("/pull/rollout_task", "assignment"),
                                              ("/report/rollout_result", "acknowledgement"),
                                              ("/hub/rollout_tasks/status", "receipt")])
def test_hub_rejects_changed_response(orders, loopback, monkeypatch, endpoint, reason):
    request = hub._request

    def corrupt(port, path, *args, **kwargs):
        reply = request(port, path, *args, **kwargs)
        if path == endpoint:
            if "tasks" in reply:
                next(iter(reply["tasks"].values()))["result"]["ir_digest"] = "changed"
            else:
                reply["task_id"] = "unrelated"
        return reply

    monkeypatch.setattr(hub, "_request", corrupt)
    with pytest.raises(ValueError, match=reason):
        collect(orders, site="hub", replay=True)
