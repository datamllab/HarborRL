# Configure and launch training

[简体中文](zh/deployment.md) · [Guide index](README.md)

Keep task selection and sampling in the training YAML. Use the [deployment examples](../examples/native) for machine roles, interpreters, ports and shared paths. An explicit deployment takes priority over the working directory's `deployment.yaml`. With neither, the launcher uses embedded-local placement.

<a id="environment-check"></a>

## Check the environment by role

Start by naming the intended acceptance level, the configuration, and the controller, runner and GPU roles. Begin with read-only checks. Ask before writing configuration, installing packages, downloading weights, pulling images, mounting storage or starting services. Never request or expose credentials. Rerun the affected check after each approved change.

### CPU development

Use a Git checkout, Python 3.10+ and uv 0.9+. Preview the locked install with `uv sync --extra dev --dry-run`. Once approved, run the following on the controller. Record `cpu_development` only after the CLI and tests pass.

```bash
uv sync --extra dev
uv run harborrl --help
uv run pytest
```

### Native deployment

Check each path on its owning machine. On the Linux runner verify Python 3.12+, Harbor 0.23.0, task visibility and Docker or the selected Sandbox adapter. On the GPU target check device visibility, model and tokenizer access and backend imports. For a pinned install, set `BACKEND_DIR` to the target installation directory and load its environment in the launch shell.

```bash
bash scripts/bootstrap_backends.sh "$BACKEND_DIR"
. "$BACKEND_DIR/harborrl-backend.env"
```

Check shared storage at identical paths, SSH access where selected, and routing and name resolution from every caller, including the task container.

<a id="configuration-wizard"></a>

## Generate the configuration bundle

The offline wizard pairs training schema 2 with deployment schema 1. Browse registered capabilities before choosing a model, task provider or harness. Dataset support and the presence of local task files are separate catalog fields.

```bash
harborrl options deployments --json
harborrl options fields --json
```

Inspect pinned Harbor tasks with `harborrl hub inspect --tasks-dir "$TASKS" --dataset "$DATASET" --revision "$REVISION" --run-dir "$INSPECTION"`. Use eligible `NEEDS_PROBE` records to build a [catalog](../examples/native/catalog.jsonl) with a stable `id`, `revision`, computed `path` and `task_digest`, and the verifier's `reward_profile`. Preserve invalid and unsupported statuses.

Stage the checkpoint and reference on the GPU target. Load the actual tokenizer there and call `harborrl.rollout.runtime.tokenizer_fingerprint(tokenizer)` for the tokenizer and template digests. Prepare the pinned harness profile and any Sandbox image bindings. Replace all placeholder values in the [answer templates](../examples/options).

```bash
harborrl init --answers "$ANSWERS" --out-dir "$NEW_SITE"
harborrl validate "$NEW_SITE/config.yaml" --deployment "$NEW_SITE/deployment.yaml" --check-files --json
```

Omit `--answers` for an interactive preview. Noninteractive use requires complete answers and a fresh output directory. The parent directory must already exist. Paths in training overrides resolve beside the final config. The bundle includes `config.yaml`, `deployment.yaml` and `setup-manifest.json` with digests and deferred checks. Basic validation checks schema and cross-file consistency. `--check-files` inspects local references on the controller.

## Verify the launch plan

On the controller, use the bundle you just validated.

```bash
CONFIG="$NEW_SITE/config.yaml"
DEPLOYMENT="$NEW_SITE/deployment.yaml"
harborrl train "$CONFIG" --deployment "$DEPLOYMENT" --dry-run
harborrl doctor --config "$CONFIG" --deployment "$DEPLOYMENT"
```

The dry run resolves the plan. Doctor checks the controller, GPU target, workers and control-loop addresses. In service mode advertise reachable non-loopback origins with matching ports. Keep secrets outside YAML. SSH targets use their own checkout and interpreter.

Report each role as `ready`, `not_ready` or `unknown`, with the command, exit status, evidence, the reason for deferral and the smallest corrective action. `deployment_preflight` requires all static role checks, doctor and the resolved plan. Live gateway and image checks may remain pending. Start actual training only with consent and reserve `training` for evidence from an actual training run.

## Hub training with remote workers

Set `manager.mode: hub`, `hub_port`, a reachable `hub_url`, a GPU pool and `rollout.provider: hub_pull`. The Hub coordinates attempts. Workers pull them, run tasks and publish trajectory records. The trainer verifies digests, slot identities, readiness and policy versions before admission. Docker is the default. [Sandbox](sandbox-rollout.md) uses the same contract.

Set `HARBORRL_HUB_URL` and `HARBORRL_HUB_TOKEN_FILE` on the trainer. Ray can load these from `HARBORRL_HUB_ENV_FILE`. Every worker needs `HARBORRL_HUB_ATTEMPT_MIRROR` at the same absolute shared path visible to the trainer. Map differing task roots with `HARBORRL_HUB_TASK_PATH_MAP` (`shared_path=worker_path`, comma-separated). Test gateway reachability from inside the environment.

To overlap the first Transformers import with trainer model startup, start each persistent `python -m harborrl.deployment.hub_client --node-type rollout` process early and add `--prewarm-transformers` to its usual arguments (including `--profile`). This is off by default. Each process imports `AutoTokenizer` once before polling, without claiming a task or loading a model. The `prewarm_transformers` log records PID, status and elapsed seconds. If the import fails, polling continues. Live requests still import, load and verify their own tokenizer.

## Service shutdown and recovery

The GPU target runs one Slime job. RolloutService passes paths and digests over HTTP and stores trajectories on shared storage. After a submission times out, poll the original group. On restart, completed groups return the durable result. An unknown group blocks admission. Verify resource cleanup, preserve evidence and use a fresh run. Shutdown must await Runner cleanup as well as generation drain. See [runtime recovery](sandbox-rollout.md#runtime-recovery).

<a id="web-console"></a>

## Launch from the Web console

```bash
harborrl web --workspace "$WORKSPACE"
```

Keep the server terminal open. One process owns each workspace and runs one job at a time. Build a configuration from the [wizard inputs](#configuration-wizard), check local files and review the generated YAML. Save a new bundle, inspect the dry run, then run doctor before launching training. Windows supports configuration and dry run. Live doctor and training require a POSIX controller and the intended training environment.

### Remote controller

Start the console on the controller, then forward its loopback port from the workstation. Keep the printed URL's token fragment when opening it locally. The session token protects both reads and writes. Keep it private and keep the single-user service off public proxies.

```bash
harborrl web --workspace "$WORKSPACE" --port 8765 --no-browser
```

```bash
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 "$CONTROLLER"
```

### Runs and shutdown

Each job snapshots its inputs and retains `job.json` and `console.log`. The Runs view shows the controller log tail and a separate GPU log when available. A quiet controller log does not establish GPU progress. Stop requests an interrupt. Closing the tab leaves the job running. Wait for cleanup before reusing resources.

After a crash, `unknown` jobs block new launches. Inspect target processes, shared records and Sandbox cleanup evidence. Use **Confirm cleanup** only after external cleanup is verified. Confirmation records the operator's decision and never signals a recovered PID.
