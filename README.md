<p align="center">
  <img src="assets/HarborRL-title.jpg" alt="HarborRL" width=800>
</p>

<p align="center">
  <strong>HarborRL: A lightweight agentic reinforcement learning framework for everyone</strong>
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.1.0-blue.svg" alt="Version"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg" alt="PyTorch 2.4+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License"></a>
  <a href="https://datamllab.github.io/HarborRL/"><img src="https://img.shields.io/badge/Documentation-526CFE?logo=materialformkdocs&amp;logoColor=white" alt="Documentation"></a>
</p>

<p align="center">
  English · <a href="README_zh.md">简体中文</a>
</p>

---

HarborRL lets you bring your own tasks, switch where rollouts run and read verified trajectory batches from a separate Python program.

## Replay an external task on CPU

After [installation](#install), run this from the checkout in a POSIX shell. It copies [orders](examples/native/tasks/orders) outside the repository, replays a read-only lookup and opens the bundle in a fresh process.

```bash
work="$(mktemp -d)" || exit 1
cp -R examples/native/tasks/orders "$work/orders"
uv run harborrl run "$work/orders" --replay --output "$work/bundle"
uv run harborrl bundle verify "$work/bundle" --allow-synthetic
uv run python - "$work/bundle" <<'PY'
import sys
from harborrl.export.bundle import read_bundle
batch, _ = read_bundle(sys.argv[1], allow_synthetic=True)
print(batch.schema_version, [t.reward for t in batch.groups[0].trajectories])
PY
```

`CONTRACT_READY` means synthetic evidence only. Replay runs no task scripts, model or training. See [task locks, deployment options and the standalone adapter](docs/deployment.md#portable-tasks) for the next steps.

## News

- **2026-12-31** Marked the V2 stable baseline: multi-node GPU topology validation, strict update evidence, bounded synchronous rollout supply, and detailed rollout activity profiling.
- **2026-12-10** Added detailed profiling to pinpoint wait times. Native Claude rollouts skip cost recording to avoid pricing lookup timeouts.
- **2026-12-07** Added [continuous profiling](docs/profiling-completeness.md) for training and rollout: structured event streams, live per-rollout summaries, resource sampling, and optional PyTorch/SGLang traces and memory snapshots, configurable per training config.
- **2026-11-24** Enabled [Hub training](docs/deployment.md#hub-training-with-remote-workers) with Docker and OpenSandbox workers.
- **2026-11-24** Improved [rollout recovery and cleanup](docs/sandbox-rollout.md), with checkpoint retention and resume support.
- **2026-11-12** Updated the [documentation](https://datamllab.github.io/HarborRL/) with installation, configuration, training and deployment guides, tutorials, and API references.
- **2026-11-12** Added elastic gateway scaling with static routing, remote-first auto-growth and automatic retirement.
- **2026-11-12** Added Hub deployment mode for one-way-firewall clusters: nodes pull tasks over HTTP, no cross-machine SSH required.
- **2026-11-12** Unified multiple training algorithms on the shared Slime pipeline, validated on mathematical reasoning tasks.
- **2026-11-12** Improved the configuration wizard, web console and sandbox rollout with audited cleanup.
- **2026-10-26** Added an [offline configuration wizard](docs/configuration-wizard.md) and a [local Web console](docs/web-console.md) for configuration, validation, dry-runs, training launch, and logs.
- **2026-10-26** Added [controller/GPU deployment configuration](docs/deployment.md), optional [OpenSandbox execution](docs/sandbox-rollout.md), and opt-in [train/inference consistency checks](docs/train-inference-consistency.md).
- **2026-10-12** 📣📣📣 HarborRL released

## About

HarborRL is a lightweight framework for training tool-using agents on verifiable, sandboxed tasks. It makes model serving, trajectory generation, tool execution, verifier rewards, and policy updates into a single reproducible pipeline.

HarborRL organizes training around **Models × Algorithms × Tasks × Harnesses (MATH)**. The Harbor ecosystem spans **200+** tasks and **40+** harnesses. These counts do not imply that every training combination has been verified.

- The [native registry](harborrl/math_registry.py) covers Qwen (`qwen`), GRPO (`grpo`), the `native_harbor` and `harbor_jsonl` task providers, and Claude Code (`claude_code`).
- Native GRPO makes one update per rollout batch of `sampling.groups_per_batch × sampling.group_size` trajectories. All turns of a trajectory share one Slime rollout ID. The loss averages response tokens within each trajectory, trajectories within each group, then groups within the batch.
- For math, use the separate [`text_math` configuration](examples/math/train.yaml). It defaults to GRPO. DAPO and OPD require their own algorithm settings.

## Quick Start

The [user guides](docs/README.md) cover configuration, execution and diagnosis.

The default CPU install does not need a Sandbox SDK or cluster account.
For controller placement, see [deployment](docs/deployment.md). For optional
standard OpenSandbox execution, see [Sandbox rollout](docs/sandbox-rollout.md).
The independently installed [H-cluster practice](practices/h_cluster/README.md)
contains Brainbox-specific deployment and restricted-network relay examples.

### Install

Use Python 3.10 or newer. Runtime dependencies, development dependencies, and the `harborrl` command are locked by [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock). The CPU development install does not require CUDA, Docker, model weights, Slime, Megatron-LM, or SGLang.

Install [uv](https://docs.astral.sh/uv/) 0.9 or newer, then synchronize the locked CPU development environment:

```bash
uv sync --extra dev
```

Expected result: uv reads `uv.lock`, creates `.venv/`, and installs HarborRL with `pytest` and `ruff`. The command does not install CUDA kernels, Docker, model weights, Slime, Megatron-LM, or SGLang.

Run commands through the locked environment:

```bash
uv run harborrl --help
uv run pytest
```

`uv run` uses the installed entry point without manual activation. Keep the optional `prm` extra in a separate environment from either `distill` or `sandbox`.

### Try math on CPU

From the Linux checkout root, import [two questions](examples/math/questions.jsonl), score [sample answers](examples/math/reward_trials.jsonl), then preview a training plan. No model weights or GPU are required.

```bash
work="$(mktemp -d)" || exit 1
DATA="$work/data"
uv run harborrl data import examples/math/questions.jsonl --output "$DATA" \
  --source "HarborRL arithmetic demo" --license MIT --verifier exact_rational_v1
uv run harborrl reward test --dataset "$DATA" --samples examples/math/reward_trials.jsonl
uv run harborrl train examples/math/train.yaml --set "tasks.path=$DATA/tasks.jsonl" --dry-run
```

For `2 + 6 = 8`, the answers `7`, `6`, `5` each score −1. The unparseable `?` scores 0, so its advantage over the group mean is +0.75 despite no correct answer. Compare this warning with the correct and incorrect answers to `9 − 4`. `--dry-run` checks the configuration and prints the plan without updating weights.

- Import requires a new output directory, the dataset origin (`--source`) and its license (`--license`). It writes `tasks.jsonl` and `manifest.json`. It detects `question` or `prompt` and `answer` or `reference`. Use `--prompt-column` and `--answer-column` for other or ambiguous names.
- JSONL and JSON arrays work by default. Optional `pyarrow` adds local Hugging Face `save_to_disk` directories and Parquet files. Total input and the generated `tasks.jsonl` are each limited to 16 MiB. Prompts may contain up to 8,192 characters.
- `reward test --reward-fn MODULE:FUNCTION` runs local Python code. Choose a trusted function. Its scores are for diagnostics only and do not change the training reward.

### Native training stack

For native training, install the pinned backend stack in a writable location:

```bash
bash scripts/bootstrap_backends.sh "$BACKEND_DIR"
. "$BACKEND_DIR/harborrl-backend.env"
```

### Train

Prepare a native training YAML and set `CONFIG` to its path. The four flags override an existing configuration. Without `--config`, the shorthand requires `config.yaml` in the working directory.

```bash
# Override four dimensions. The locked catalog must contain the terminal-bench ID.
uv run harborrl train --config "$CONFIG" -model qwen3-8B -harness claude-code -task terminal-bench -alg grpo

# Load a complete, reproducible training configuration.
uv run harborrl train "$CONFIG"
```

Preview the plan offline with the command below. Removing `--dry-run` can install missing backends and launch training. Obtain approval first.

```bash
bash scripts/launch_native.sh --config "$CONFIG" --backends "$BACKEND_DIR" --dry-run
```

The YAML pins checkpoints, workers, serving settings, GPU topology, sampling limits, and output locations. Start from [examples/native/train_qwen_native.yaml](examples/native/train_qwen_native.yaml) and keep site-specific files outside the repository.

## See HarborRL in Action

These 25-second walkthroughs show the same CPU Hello World example through the CLI and Web console: run a task, inspect verifier rewards, and find the exported GRPO batch. The example uses scripted task execution and fixture tokens; it does not run model inference or GPU training.

### Command line

After [installation](#install), run:

```bash
work="$(mktemp -d)" || exit 1
uv run harborrl hello --out-dir "$work/hello"
```

![HarborRL CLI demo: run Hello World, inspect rewards 0 and 1, and list the exported files](assets/demos/harborrl-cli-en.gif)

### Web console

Start the local console, click **Run Hello World**, and inspect the run status, logs, and artifact directory:

```bash
uv run harborrl web
```

![HarborRL Web demo: run Hello World and view the successful run, verifier rewards, and artifact directory](assets/demos/harborrl-web-en.gif)

## AI-assisted Configure

Use `harborrl options` to browse capabilities offline, `harborrl init` for interactive or answer-file setup, and `harborrl web` for the local console. See the [configuration guide](docs/deployment.md#configuration-wizard) for the full workflow including AI-agent deployment.


## Task Configuration

Training uses one YAML file. Start with the [native training example](examples/native/train_qwen_native.yaml) and follow the [configuration guide](docs/deployment.md#configuration-wizard) to prepare task paths and digests.


## License

HarborRL is released under the MIT license.

## Citation

If you use HarborRL for your research, please cite our technical report:
```

```

## Acknowledgement

We thank [Slime](https://github.com/THUDM/slime) and [Harbor](https://github.com/harbor-framework/harbor) for developing the foundational infrastructure for training and task execution.
