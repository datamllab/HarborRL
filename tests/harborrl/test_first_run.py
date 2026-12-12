"""CPU-only public CLI, shared offline validation and GPU preflight contracts."""
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from harborrl.config import ROOT, load_config
from harborrl.deployment import preflight, schema
from harborrl.options.validation import validate_mappings, validate_paths

MATH = ROOT / "examples/math/train.yaml"
TASKS = MATH.with_name("tasks.jsonl")
EMBEDDED = ROOT / "examples/native/deployment-embedded.yaml"
SERVICE = ROOT / "examples/native/deployment-service.yaml"


def cli(cwd, *args, code=0):
    result = subprocess.run([sys.executable, "-m", "harborrl.cli", *args], cwd=cwd,
                            env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True,
                            text=True, timeout=30, check=False)
    assert result.returncode == code, (result.stdout, result.stderr)
    assert "Traceback" not in result.stderr
    return result


def write(path, mapping):
    path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    return path


def math_config():
    training = yaml.safe_load(MATH.read_text(encoding="utf-8"))
    training["tasks"]["path"] = str(TASKS)
    return training


@pytest.mark.parametrize("source_root", [True, False])
def test_public_math_first_run(tmp_path, source_root):
    cwd = ROOT if source_root else tmp_path
    path = MATH.relative_to(ROOT) if source_root else MATH
    plan = json.loads(cli(cwd, "train", path, "--dry-run").stdout)
    assert Path(plan["config"]["tasks"]["path"]) == TASKS
    deployment = plan["deployment"]
    assert deployment["source"] == "embedded-local"
    assert deployment["worker_ids"] == []
    assert deployment["run_root"] == plan["config"]["output"]["root"]
    assert deployment["config"]["gpu_target"]["expected_gpus"] == 4
    report = json.loads(cli(cwd, "validate", path, "--json").stdout)
    assert report["deployment_source"] == "embedded-local"
    assert report["status"] == "valid_with_deferred_checks"
    assert {c["code"] for c in report["checks"] if c["status"] == "deferred"} == {
        "files_not_checked", "live_preflight"}
    assert not list(tmp_path.iterdir())


def test_math_import_reward_and_dry_run(tmp_path):
    dataset = tmp_path / "math"
    cli(ROOT, "data", "import", "examples/math/questions.jsonl", "--output", dataset,
        "--source", "HarborRL arithmetic demo", "--license", "MIT", "--verifier", "exact_rational_v1")
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    assert manifest["mapping"] == {"prompt": "question", "reference": "answer"}
    assert manifest["splits"] == {"train": 1, "validation": 1}
    tasks = dataset / "tasks.jsonl"
    addition, subtraction = map(json.loads, tasks.read_bytes().splitlines())
    assert "2 + 6" in addition["prompt"] and addition["reference"] == "8"

    trials = Path("examples/math/reward_trials.jsonl")
    samples = [json.loads(line) for line in (ROOT / trials).read_bytes().splitlines()]
    assert [s["response"] for s in samples if s["task_id"] == "add-2-6"] == ["7", "6", "5", "?"]
    result = cli(ROOT, "reward", "test", "--dataset", dataset, "--samples", trials, "--json")
    report = json.loads(result.stdout)
    assert report["trainable"] is False
    counterexample, mixed = report["groups"]
    assert counterexample["task_id"] == addition["task_id"] == "add-2-6"
    rows = counterexample["samples"]
    assert [row["parsed"] for row in rows] == ["7", "6", "5", None]
    assert [row["reward"] for row in rows] == [-1, -1, -1, 0]
    assert rows[-1]["status"] == "unparseable" and rows[-1]["advantage"] == 0.75
    assert set(counterexample["warnings"]) == {
        "positive_advantage_without_correct_answer", "unparseable_outscores_incorrect",
    }
    assert mixed["task_id"] == subtraction["task_id"] == "subtract-9-4"
    assert [row["status"] for row in mixed["samples"]] == ["correct", "incorrect"]
    assert not mixed["warnings"]

    plan = json.loads(cli(ROOT, "train", "examples/math/train.yaml", "--set",
                          f"tasks.path={tasks}", "--dry-run").stdout)
    assert Path(plan["config"]["tasks"]["path"]) == tasks.resolve()
    assert plan["config"]["execution"]["backend"] == "text_math"
    assert plan["math"]["algorithm"]["id"] == "grpo"


@pytest.mark.parametrize("name", ["grpo", "dapo"])
@pytest.mark.parametrize("flag", [None, "grpo", "dapo"])
def test_algorithm_selection(tmp_path, name, flag):
    config = math_config()
    config["algorithm"]["name"] = name
    if name == "dapo":
        config["dapo"] = dict(clip_low=.2, clip_high=.28, overlong_buffer_tokens=2,
                              overlong_penalty=1., max_refill_batches=3)
    path = write(tmp_path / "train.yaml", config)
    args = ["train", "--config", path, "--dry-run"]
    if flag:
        args.extend(["-alg", flag])
    if flag and flag != name:
        result = cli(tmp_path, *args, code=2)
        assert not result.stdout
        assert f"-alg {flag}" in result.stderr and f"algorithm.name={name}" in result.stderr
        return
    plan = json.loads(cli(tmp_path, *args).stdout)
    assert plan["config"]["algorithm"]["name"] == plan["math"]["algorithm"]["id"] == name
    assert plan["environment"]["HARBORRL_MATH_ALGORITHM"] == name
    assert ("HARBORRL_DAPO" in plan["environment"]) == (name == "dapo")


def test_opd_is_preserved_without_contacting_teacher(tmp_path):
    config = math_config()
    config["algorithm"]["name"] = "opd"
    config["teacher"] = dict(checkpoint="missing", endpoint="http://teacher.invalid", weight_version="1")
    path = write(tmp_path / "opd.yaml", config)
    plan = json.loads(cli(tmp_path, "train", path, "-alg", "opd", "--dry-run").stdout)
    assert plan["environment"]["HARBORRL_MATH_ALGORITHM"] == "opd"
    report = validate_paths(path, check_files=True)
    assert "training.teacher.checkpoint" in failures(report)


def failures(report):
    assert report["status"] == "invalid", report
    return {row["path"]: row["message"] for row in report["checks"] if row["status"] == "failed"}


def test_explicit_deployment_and_gpu_budgets(tmp_path):
    args = ["train", MATH, "--dry-run", "--deployment"]
    plan = json.loads(cli(tmp_path, *args, EMBEDDED).stdout)
    assert plan["deployment"]["source"] == str(EMBEDDED)
    assert plan["deployment"]["config"]["gpu_target"]["expected_gpus"] == 8
    assert validate_paths(MATH, EMBEDDED)["status"] == "valid_with_deferred_checks"
    for path, message in [(SERVICE, "text_math"), (tmp_path / "missing.yaml", "not found")]:
        assert message in cli(tmp_path, *args, path, code=2).stderr
        assert any(message in error for error in failures(validate_paths(MATH, path)).values())
    config = math_config()
    config["deployment"]["num_gpus"] = 2
    short = write(tmp_path / "short.yaml", config)
    assert "deployment.num_gpus" in cli(tmp_path, "train", short, "--dry-run", code=2).stderr
    assert "deployment.num_gpus" in failures(validate_paths(short))["training"]

    deployment = yaml.safe_load(EMBEDDED.read_text(encoding="utf-8"))
    deployment["gpu_target"]["expected_gpus"] = 2
    site = write(tmp_path / "deployment.yaml", deployment)
    error = cli(tmp_path, "train", MATH, "--dry-run", code=2).stderr
    report = json.loads(cli(tmp_path, "validate", MATH, "--deployment", site, "--json", code=1).stdout)
    detail = failures(report)["deployment.gpu_target.expected_gpus"]
    assert detail in error and "2" in detail and "4" in detail
    checks = preflight.preflight({"config": load_config(MATH)}, deployment, live=False)
    assert any(not row["ok"] and row["detail"] == detail for row in checks)


def test_shared_file_checks_and_relative_paths(tmp_path):
    config = math_config()
    config["tasks"]["path"] = "locked.jsonl"
    config["model"].update(checkpoint="model", reference="ref")
    config["training"]["resume"] = "resume"
    path = write(tmp_path / "config.yaml", config)
    site = schema.embedded_local(expected_gpus=4)
    site["gpu_target"]["environment_file"] = None
    original = deepcopy((config, site))
    assert validate_mappings(config, site, config_path=path)["status"] == "valid_with_deferred_checks"
    result = cli(tmp_path, "validate", path, "--json", "--check-files", code=1)
    report = json.loads(result.stdout)
    assert report["scope"] == "structure_and_local_files"
    assert set(failures(report)) == {"training.tasks.path", "training.model.checkpoint",
                                     "training.model.reference", "training.training.resume"}
    assert "locked.jsonl" in cli(tmp_path, "train", path, "--dry-run", code=2).stderr
    for name in ("model", "ref", "resume"):
        (tmp_path / name).mkdir()
    tasks = tmp_path / "locked.jsonl"
    tasks.write_text("{}\n", encoding="utf-8")
    assert "training.tasks.path" in failures(validate_mappings(config, site, config_path=path, check_files=True))
    tasks.write_bytes(TASKS.read_bytes())
    report = validate_mappings(config, site, config_path=path, check_files=True)
    assert report["status"] == "valid_with_deferred_checks"
    assert [c["code"] for c in report["checks"] if c["status"] == "deferred"] == ["live_preflight"]
    assert (config, site) == original


def test_web_start_rejects_missing_math_references(tmp_path, monkeypatch):
    from harborrl.webui.server import Console

    console = Console(tmp_path)
    root = console.directory("example")
    root.mkdir()
    config = math_config()
    config["model"]["reference"] = "missing-ref"
    write(root / "config.yaml", config)
    site = schema.embedded_local(expected_gpus=4)
    site["gpu_target"]["environment_file"] = None
    write(root / "deployment.yaml", site)
    (root / "setup-manifest.json").write_text('{"preset":"embedded-local"}', encoding="utf-8")
    monkeypatch.setattr(console.jobs, "start", lambda *args: pytest.fail("invalid job started"))
    with pytest.raises(ValueError, match="missing-ref"):
        console.start({"configuration": "example", "mode": "dry-run"})


def test_visible_gpu_budget_cannot_exceed_inventory(tmp_path, monkeypatch):
    from harborrl.platform import preflight as platform

    result = subprocess.CompletedProcess([], 0, "0\n1\n", "")
    monkeypatch.setattr(platform.shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    budget = platform._gpu_budget(4)
    assert not budget["ok"] and budget["available"] == 2 and budget["required"] == 4
    monkeypatch.setattr(preflight, "_local_runner", lambda: (lambda *args, **kwargs: result, lambda expr: (True, None)))
    checks = preflight.gpu_checks({"config": load_config(MATH)}, schema.embedded_local(expected_gpus=8))
    shortage = next(c for c in checks if c["check"] == "gpu_target.expected_gpus")
    assert not shortage["ok"] and "2 visible GPUs" in shortage["detail"]
    assert "expected_gpus=8" in shortage["detail"] and "num_gpus=4" in shortage["detail"]


def test_command_discovery_and_missing_default(tmp_path):
    help_text = cli(tmp_path, "--help").stdout
    for name in ("hello", "data import", "reward test", "list", "options", "init", "validate",
                 "web", "hub", "profile", "distill", "train", "doctor"):
        assert name in help_text
    result = cli(tmp_path, "train", "-model", "qwen3-8B", "-harness", "claude-code",
                 "-task", "terminal-bench", "-alg", "grpo", code=2)
    assert all(s in result.stderr for s in ("config.yaml", "--config", "harborrl init"))
