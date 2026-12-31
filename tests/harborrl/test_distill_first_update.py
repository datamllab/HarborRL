"""Local recipe planning, CPU optimizer evidence and optional synthetic integration."""
import hashlib
import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from examples.distill.check_update import assess, check_update
from harborrl.config import ROOT
from harborrl.distill.config import load
from harborrl.distill.data import load_tasks
from harborrl.trajectories.native import digest, publish


RECIPE = ROOT / "examples/distill/first-update.yaml"


@pytest.mark.parametrize("rate", [1e-5, 5e-5])
def test_published_learning_rate_round_trip(tmp_path, rate):
    overrides = {"tasks": {"path": str(ROOT / "examples/math/tasks.jsonl")},
                 "student": {"checkpoint": str(tmp_path / "student")},
                 "teacher": {"checkpoint": str(tmp_path / "teacher")}}
    config = load(RECIPE, overrides=overrides)
    assert config["training"]["learning_rate"] == 1e-5
    config["training"]["learning_rate"] = rate
    path = tmp_path / "config.json"
    publish(path, config)
    assert f'"learning_rate":{rate}' in path.read_text(encoding="utf-8")
    restored = load(path)
    assert restored == config and type(restored["training"]["learning_rate"]) is float

    # Preserve strict scalar validation for both user YAML and published JSON.
    config["training"]["learning_rate"] = str(rate)
    publish(tmp_path / "invalid.json", config)
    yaml_path = tmp_path / "invalid.yaml"
    yaml_path.write_text(f'training:\n  learning_rate: "{rate}"\nstudent: {{kind: hf_local}}\n'
                         'teacher: {kind: hf_local}\n', encoding="utf-8")
    for invalid in (tmp_path / "invalid.json", yaml_path):
        with pytest.raises(ValueError, match="training.learning_rate must be positive and finite"):
            load(invalid, overrides=overrides)


def test_single_checkpoint_cli(capsys):
    from harborrl.distill.cli import main

    assert main(["train", str(RECIPE.with_name("reinforce.yaml")), "--student-checkpoint", "student",
                 "--tasks", str(ROOT / "examples/math/tasks.jsonl"), "--out-dir", "runs/single",
                 "--device", "cpu", "--steps", "1", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    config = plan["config"]
    assert config["method"] == "reinforce" and config["student"]["kind"] == "hf_local"
    assert config["teacher"]["kind"] == config["prm"]["kind"] == "none"
    assert "--allow-synthetic" not in plan["command"]


def test_first_update_cli_dry_run():
    tasks = "examples/math/tasks.jsonl"
    result = subprocess.run([
        sys.executable, "-B", "-m", "harborrl.distill.cli", "train", str(RECIPE),
        "--tasks", tasks, "--student-checkpoint", "local student", "--teacher-checkpoint", "local teacher",
        "--out-dir", "runs/first update", "--device", "cpu", "--dry-run",
    ], cwd=ROOT, capture_output=True, text=True, check=True)
    plan = json.loads(result.stdout)
    config = plan["config"]
    assert config["tasks"]["path"] == str((ROOT / tasks).resolve())
    assert plan["tasks_digest"] == digest(load_tasks(ROOT / tasks))
    assert config["deployment"] == {"device": "cpu", "world_size": 1, "file": None}
    assert config["method"] == "opd" and config["training"]["steps"] == 1
    assert config["sampling"]["max_context"] == 128
    for role in ("student", "teacher"):
        assert config[role]["kind"] == "hf_local"
        assert config[role]["checkpoint"] == str((ROOT / f"local {role}").resolve())
    assert plan["command"] == [sys.executable, "-m", "harborrl.distill.runner", "--config",
                               str((ROOT / "runs/first update/config.json").resolve())]
    with pytest.raises(ValueError, match="student.checkpoint"):
        load(RECIPE, overrides={"tasks": {"path": str(ROOT / tasks)}})


def test_cpu_optimizer_evidence():
    """An analytic scalar loss exercises real AdamW without loading any model weights."""
    torch = pytest.importorskip("torch")
    from harborrl.distill.models import parameter_digest, parameter_digests
    from harborrl.distill.runner import optimizer_step

    scalar = torch.nn.Parameter(torch.ones(1, device="cpu"))
    frozen = torch.nn.Parameter(torch.zeros(1, device="cpu"), requires_grad=False)
    params = torch.nn.ParameterDict({"weight": scalar, "weight_tied": scalar, "frozen": frozen})
    params.register_buffer("counter", torch.zeros(1, device="cpu"))
    optimizer = torch.optim.AdamW(params.parameters(), lr=0.01, weight_decay=0)
    version, before = parameter_digests(params)
    legacy = hashlib.sha256()
    for name, tensor in params.state_dict().items():
        legacy.update(name.encode())
        legacy.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    assert version == legacy.hexdigest()
    assert before == hashlib.sha256(b"weight" + scalar.detach().numpy().tobytes()).hexdigest()
    params.counter.add_(1)
    frozen.add_(1)
    new_version, unchanged = parameter_digests(params)
    assert new_version != version and unchanged == before
    scalar.square().sum().backward()
    update = optimizer_step(params, optimizer, 1.0)
    assert update["gradient_norm"] == 2.0 and update["optimizer_step_succeeded"]
    assert update["effective_update"] and update["parameter_changed"] and scalar.item() < 1.0
    assert update["trainable_digest_before"] == before != update["trainable_digest_after"]

    # Adam momentum may still move a parameter with zero fresh signal.
    optimizer.zero_grad(set_to_none=True)
    (scalar * 0).sum().backward()
    with patch.object(params, "state_dict", wraps=params.state_dict) as snapshots:
        zero = optimizer_step(params, optimizer, 1.0, trainable_before=update["trainable_digest_after"])
        assert snapshots.call_count == 1
    assert zero["trainable_digest_before"] == update["trainable_digest_after"]
    assert zero["updated_version"] == parameter_digest(params)
    assert zero["gradient_norm"] == 0 and zero["parameter_changed"] and not zero["effective_update"]
    optimizer.zero_grad(set_to_none=True)
    (scalar * float("inf")).sum().backward()
    with pytest.raises(RuntimeError, match="non-finite"):
        optimizer_step(params, optimizer, 1.0)
    assert parameter_digest(params, trainable_only=True) == zero["trainable_digest_after"]


@pytest.mark.parametrize("norm,success,changed", [(0.0, True, True), (1.0, False, False), (1.0, True, False)])
def test_no_effective_update(norm, success, changed):
    run = {"student_kind": "tiny_qwen", "teacher_kind": "tiny_qwen", "device": "cpu"}
    summary = {"optimizer_steps": int(success), "nonzero_gradient_steps": int(norm > 0), "parameter_changed": changed,
               "effective_update_steps": 0, "first_effective_step": None}
    metric = {"step": 1, "gradient_norm": norm, "optimizer_step_succeeded": success,
              "student_behavior_version": digest(0), "updated_version": digest(int(changed)),
              "trainable_digest_before": digest(0), "trainable_digest_after": digest(int(changed)),
              "parameter_changed": changed, "effective_update": False}
    assert not assess(run, summary, metric)["effective_update"]
    with pytest.raises(ValueError, match="disagrees"):
        assess(run, summary, {**metric, "effective_update": True})
    with pytest.raises(ValueError, match="gradient norm"):
        assess(run, summary, {**metric, "gradient_norm": float("nan")})


def test_tiny_qwen_one_step_and_evaluation(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from harborrl.distill.runner import evaluate, train

    config = load(ROOT / "examples/distill/opd.yaml", allow_synthetic=True, overrides={
        "output": {"directory": str(tmp_path)}, "teacher": {"kind": "tiny_qwen"},
        "training": {"steps": 1, "batch_size": 1, "microbatch_size": 1},
    })
    train(config, allow_synthetic=True)
    report = check_update(tmp_path)
    assert report["student_kind"] == report["teacher_kind"] == "tiny_qwen"
    assert report["effective_update"] and report["device"] == "cpu"
    evaluation = evaluate(config, tmp_path / "checkpoint-000001.pt")
    assert evaluation["split"] == "test" and evaluation["samples"]
