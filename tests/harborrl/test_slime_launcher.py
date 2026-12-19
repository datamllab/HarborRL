"""CPU contracts for Slime hook selection and offline launch previews."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from harborrl.backends.slime_v032 import launcher, placement
from harborrl.config import ROOT, launch_plan, load_config
from harborrl.data.harbor.native_inspector import inspect_native


requires_bash = pytest.mark.skipif(sys.platform == "win32", reason="Requires the Linux Bash launcher")


@pytest.fixture(params=[
    ("harbor_job", "grpo", False, "advantage", "loss"),
    ("text_math", "grpo", False, "advantage", "loss"),
    ("text_math", "grpo", True, "prm", "loss"),
    ("text_math", "dapo", False, "advantage", "dapo"),
    ("text_math", "opd", False, "opd", "opd"),
], ids=["native", "math", "prm", "dapo", "opd"])
def hook_case(request):
    backend, algorithm, prm, advantage, loss = request.param
    env = {
        "HARBORRL_NATIVE_SLIME_CONTRACT": "slime-v032",
        "HARBORRL_EXECUTION_BACKEND": backend,
        "HARBORRL_MATH_ALGORITHM": algorithm,
        "HARBORRL_PROCESS_REWARD": "reward manifest" if prm else "",
    }
    if algorithm == "dapo":
        env["HARBORRL_DAPO"] = json.dumps({"clip_low": 0.2, "clip_high": 0.28})
    if algorithm == "opd":
        env["HARBORRL_OPD_TEACHER"] = "teacher manifest"
    selection = dict(backend=backend, algorithm=algorithm, process_reward=prm)
    return env, selection, advantage, loss


def test_hook_arguments_match_doctor_and_shell_input(hook_case):
    env, selection, advantage, loss = hook_case
    args = launcher.hook_arguments(**selection)
    native = selection["backend"] == "harbor_job"
    modules = {
        "rollout": "rollout" if native else "math_rollout",
        "converter": "converter" if native else "math_rollout",
        "advantage": advantage, "loss": loss, "postprocess": "postprocess",
    }
    paths = {name: f"harborrl.backends.slime_v032.{module}" for name, module in modules.items()}
    assert launcher.hook_modules(**selection) == paths
    assert args == [
        "--rollout-function-path", paths["rollout"] + ".generate_rollout",
        "--custom-convert-samples-to-train-data-path", paths["converter"] + ".convert_samples_to_train_data",
        "--custom-advantage-function-path", paths["advantage"] + ".compute_advantages_and_returns",
        "--loss-type", "custom_loss",
        "--custom-loss-function-path", paths["loss"] + ".loss_function",
        "--rollout-data-postprocess-path", paths["postprocess"] + ".rollout_data_postprocess",
    ]
    runtime = {key: os.environ[key] for key in ("PATH", "SystemRoot") if key in os.environ}
    child = subprocess.run(
        [sys.executable, "-B", "-m", launcher.__name__], cwd=ROOT, env={**runtime, **env},
        capture_output=True, timeout=30, check=True,
    )
    assert child.stdout == b"\0".join(map(os.fsencode, args)) + b"\0"


def test_runtime_rejects_unknown_contracts_and_isolates_math():
    env = {"HARBORRL_NATIVE_SLIME_CONTRACT": "slime-v032", "HARBORRL_MATH_ALGORITHM": "opd",
           "HARBORRL_PROCESS_REWARD": "reward"}
    assert launcher.runtime_hook_arguments(env) == launcher.hook_arguments()
    with pytest.raises(ValueError, match="PRM currently requires GRPO"):
        launcher.runtime_hook_arguments({**env, "HARBORRL_EXECUTION_BACKEND": "text_math"})
    with pytest.raises(ValueError, match="Unsupported math algorithm"):
        launcher.hook_arguments(backend="text_math", algorithm="other")
    with pytest.raises(ValueError, match="unsupported backend contract"):
        launcher.hook_modules("slime-legacy")
    with pytest.raises(ValueError, match="unsupported backend contract"):
        launcher.runtime_hook_arguments({"HARBORRL_NATIVE_SLIME_CONTRACT": "unknown"})


def test_placement_rejects_hook_drift(capsys):
    env = {"HARBORRL_NATIVE_SLIME_CONTRACT": "slime-v032", "ACTOR_GPUS": "2", "ROLLOUT_GPUS": "2",
           "NUM_GPUS": "4", "TP_SIZE": "2", "ROLLOUT_NUM_GPUS_PER_ENGINE": "2"}
    base = ("--actor-num-nodes 1 --actor-num-gpus-per-node 2 --rollout-num-gpus 2 --num-gpus-per-node 4 "
            "--tensor-model-parallel-size 2 --rollout-num-gpus-per-engine 2 --rollout-batch-size 1 "
            "--n-samples-per-prompt 2 --num-steps-per-rollout 1").split()
    hooks = launcher.hook_arguments()
    placement.validate(base + hooks, env)
    for invalid in (hooks[2:], hooks[:2] + hooks, ["--loss-type=custom_loss", *hooks],
                    hooks[2:] + hooks[:2], [*hooks[:-1], "other.function"]):
        with pytest.raises(SystemExit):
            placement.validate(base + invalid, env)
        assert "Slime hook arguments" in capsys.readouterr().err


@requires_bash
def test_shell_rejects_unknown_contract_before_loading_slime(tmp_path):
    env = {"PATH": os.environ["PATH"], "TRAIN_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1",
           "DRY_RUN": "1", "SLIME_DIR": str(tmp_path), "HARBORRL_NATIVE_SLIME_CONTRACT": "unknown"}
    result = subprocess.run(["bash", ROOT / "harborrl/platform/slime_train.sh"], cwd=tmp_path,
                            env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode != 0 and "unsupported backend contract" in result.stderr
    assert not list(tmp_path.iterdir())


@requires_bash
def test_shell_final_hook_argv(tmp_path, hook_case):
    options, selection, _, _ = hook_case
    slime = tmp_path / "slime checkout"
    models = slime / "scripts/models"
    models.mkdir(parents=True)
    (models / "fixture.sh").write_text('MODEL_ARGS=(--hidden-size 4096)\n')
    (slime / "train.py").write_text('raise AssertionError("unexpected training")\n')
    run = tmp_path / "run directory"
    config = run / "config/rollout_config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("{}\n")
    env = {
        **options, "PATH": os.environ["PATH"], "DRY_RUN": "1", "TRAIN_PYTHON": sys.executable,
        "PYTHONDONTWRITEBYTECODE": "1",
        "SLIME_DIR": str(slime), "RUN_DIR": str(run), "MODEL_ARGS_FILE": "fixture",
        "ROLLOUT_PROMPT_DATA": "prompt data $(printf changed) *", "HF_CKPT": "model path",
        "REF_LOAD": "reference", "ACTOR_GPUS": "2", "ROLLOUT_GPUS": "2", "NUM_GPUS": "4",
        "TP_SIZE": "2", "ROLLOUT_NUM_GPUS_PER_ENGINE": "2", "N_SAMPLES": "3",
    }
    result = subprocess.run(["bash", ROOT / "harborrl/platform/slime_train.sh"], cwd=tmp_path,
                            env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    record, = (run / "dry-run-commands").glob("*.json")
    data = json.loads(record.read_bytes())
    assert data["mode"] == "dry_run"
    command = data["command"]
    hooks = launcher.hook_arguments(**selection)
    flags = hooks[::2]
    assert [arg for arg in command if arg.partition("=")[0] in flags] == flags
    assert command[command.index(flags[0]):] == [*hooks, "--custom-config-path", str(config)]
    assert command[command.index("--prompt-data") + 1] == env["ROLLOUT_PROMPT_DATA"]
    steps = "1" if selection["backend"] == "harbor_job" else "3"
    assert command[command.index("--num-steps-per-rollout") + 1] == steps
    assert ("--calculate-per-token-loss" in command) == (selection["algorithm"] == "dapo")
    if selection["algorithm"] == "dapo":
        start = command.index("--eps-clip")
        assert command[start:start + 4] == ["--eps-clip", "0.2", "--eps-clip-high", "0.28"]


@pytest.fixture
def offline_config(tmp_path):
    example = ROOT / "examples/native"
    config = tmp_path / "train_qwen_native.yaml"
    for name in (config.name, "claude-code-profile.json"):
        shutil.copyfile(example / name, tmp_path / name)

    # File modes contribute to the digest. Lock the copy with its actual local modes.
    entry, = json.loads((example / "catalog.json").read_bytes())
    assert entry["id"] == "hello_world"
    for source in (example / entry["path"]).rglob("*"):
        if source.is_file():
            target = tmp_path / source.relative_to(example)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    report = inspect_native(tmp_path / entry["path"])
    assert report["status"] == "NEEDS_PROBE", report["reasons"]
    entry["task_digest"] = report["task_digest"]
    (tmp_path / "catalog.json").write_text(json.dumps([entry]), encoding="utf-8")
    return config


def test_offline_preview_plan(offline_config):
    plan = launch_plan(load_config(offline_config))
    assert plan["config"]["execution"]["backend"] == "harbor_job"
    assert plan["config"]["tasks"]["catalog"] == str(offline_config.with_name("catalog.json"))
    assert plan["config"]["harness"]["profile"] == str(offline_config.with_name("claude-code-profile.json"))


@requires_bash
@pytest.mark.parametrize("existing", [False, True])
def test_offline_preview_never_installs_or_sources_backends(tmp_path, existing, offline_config):
    # Even a regression must not run the real bootstrap in this test.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "launch_native.sh"
    shutil.copyfile(ROOT / "scripts/launch_native.sh", script)
    (scripts / "bootstrap_backends.sh").write_text('echo bootstrap > "$MARKER"\nexit 1\n')
    prefix = tmp_path / "backend prefix"
    if existing:
        prefix.mkdir()
        (prefix / "harborrl-backend.env").write_text('echo sourced > "$MARKER"\nexit 1\n')
    marker = tmp_path / "side_effect"
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT), "HARBORRL_PYTHON": sys.executable,
           "MARKER": str(marker)}
    result = subprocess.run(["bash", script, "--config", offline_config, "--backends", prefix, "--dry-run"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert not marker.exists()
    assert prefix.exists() == existing
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["config"]["execution"]["backend"] == "harbor_job"
    if not existing:
        assert "offline --dry-run" in result.stderr and "harborrl-backend.env" in result.stderr
