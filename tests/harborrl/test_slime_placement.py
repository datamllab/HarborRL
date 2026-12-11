import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from harborrl.backends.slime_v032.placement import validate


@pytest.mark.parametrize("layout,budget,preset,error", [
    ("colocate", 2, "", None),
    ("split", 4, "", None),
    (None, 4, "", None),
    ("split", 2, "", "split placement needs 4 GPUs, configured NUM_GPUS budget is 2"),
    ("split", 4, "--colocate", "conflicts with 1 final --colocate"),
    ("colocate", 2, "--colocate", "conflicts with 2 final --colocate"),
    ("colocate", 2, "--debug-rollout-only", "remove debug-only"),
])
def test_metrics_launcher_placement(tmp_path, layout, budget, preset, error, capsys):
    models = tmp_path / "scripts/models"
    models.mkdir(parents=True)
    (models / "fixture.sh").write_text(f"MODEL_ARGS=({preset})\n")
    (tmp_path / "train.py").touch()
    # Capture the production exec before the checkpoint guard or trainer starts.
    recorder = tmp_path / "python"
    recorder.write_text(
        '#!/bin/bash\nif [[ "$1" == -u ]]; then\n'
        '  printf "%s\\0" "$@" > "$RUN_DIR/exec.argv"\n  exit 0\nfi\n'
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    recorder.chmod(0o755)
    env = {
        "PATH": os.environ["PATH"], "TRAIN_PYTHON": str(recorder), "SLIME_DIR": str(tmp_path),
        "RUN_DIR": str(tmp_path), "MODEL_ARGS_FILE": "fixture", "ROLLOUT_PROMPT_DATA": "prompts",
        "HF_CKPT": "checkpoint", "REF_LOAD": "reference", "ACTOR_GPUS": "2", "ROLLOUT_GPUS": "2",
        "NUM_GPUS": str(budget), "TP_SIZE": "2", "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
        "HARBORRL_NATIVE_SLIME_CONTRACT": "slime-v032", "HARBORRL_PROFILING_MODE": "metrics",
    }
    if layout:
        env["HARBORRL_GPU_LAYOUT"] = layout
    launcher = Path(__file__).resolve().parents[2] / "harborrl/platform/slime_train.sh"
    result = subprocess.run(["bash", launcher], env=env, text=True, capture_output=True, timeout=30)
    capture = tmp_path / "exec.argv"
    if error:
        assert result.returncode != 0 and error in result.stderr, result.stderr
        assert not capture.exists()
        return
    assert result.returncode == 0, result.stderr
    command = json.loads((tmp_path / "effective-command.json").read_text())["command"]
    assert capture.read_bytes().decode().split("\0")[:-1] == command[1:]
    args = command[command.index("harborrl.platform.profile_train") + 1:]
    assert args.count("--colocate") == int(layout == "colocate")
    for flag in ("--actor-num-gpus-per-node", "--rollout-num-gpus"):
        assert args[args.index(flag) + 1] == "2"
    if layout == "colocate":
        args.remove("--colocate")
        with pytest.raises(SystemExit):
            validate(args, env)
        assert "placement needs 4 GPUs, configured budget 2" in capsys.readouterr().err
        args.append("--colocate")
        with pytest.raises(SystemExit):
            validate([*args, "--actor-num-nodes=2"], env)
        assert "final --actor-num-nodes=2 conflicts" in capsys.readouterr().err
