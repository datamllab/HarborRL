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

### Schedule attempts under one policy

Training remains strictly synchronous. A complete rollout batch precedes the update. `deployment.layout: split` separates GPU allocations. Multiple worker slots overlap inference, tools and verification under one weight version. Neither setting enables training concurrently with generation for another version.

On the trainer, supply `RUN_ID`, `RUN_DIR`, `HARBORRL_HUB_SERVING_ENDPOINT` (the same pool as the trainer's router) and `HARBORRL_HUB_HF_CKPT` (readable by workers). Point `HARBORRL_HUB_TOKENIZER_DIGEST` and `HARBORRL_HUB_TEMPLATE_DIGEST` at the corresponding digest values. Set `HARBORRL_HUB_MAX_OUTPUT_TOKENS` and `HARBORRL_HUB_MAX_CONTEXT` to the intended gateway limits (defaults 8192 and 32768). Hub sampling uses temperature and top-p 1, top-k -1 and the request's stop list. The gateway output limit determines the sampling digest even if Slime's response limit differs.

For a multi-slot Sandbox worker, set `harbor.environment.runtime: sandbox` and `harbor.environment.config` in the training YAML. Use the same trusted Sandbox configuration on every worker. The example below resolves it to JSON before launching the puller. Use absolute deployment paths, including the restricted credential file path. Keep credential contents outside the JSON.

```bash
export HARBORRL_HUB_ATTEMPT_MIRROR="$SHARED_ATTEMPTS"
export HARBORRL_SANDBOX_ADMISSION_DIR="$LOCAL_POOL"
HARBORRL_NATIVE_SANDBOX=$(python -c 'import json, sys
from harborrl.rollout.harbor_job.sandbox_config import load_sandbox
print(json.dumps(load_sandbox(sys.argv[1])))' "$SANDBOX_CONFIG") || exit 1
export HARBORRL_NATIVE_SANDBOX
python -m harborrl.deployment.hub_client --node-type rollout \
  --hub-url "$HUB_URL" --token-file "$HUB_TOKEN_FILE" --node-id "$WORKER_ID" \
  --profile "$PROFILE_JSON" --runner-python "$RUNNER_PYTHON" \
  --gateway-host "$WORKER_HOST" --working-dir "$LOCAL_WORK" --log-dir "$LOCAL_LOGS" \
  --rollout-slots 4 --max-inflight-inference 2 --prewarm-transformers
```

Use a unique worker ID per launcher. `--gateway-host` is the host reachable from the sandbox on the worker's dynamically bound ports. Each slot gets its own process, working directory and log. The parent pulls one attempt per ready slot and refills it after reporting the result, without waiting for sibling slots. A lost acknowledgement triggers a status check before any resend.

| Control | Scope and defaults |
| --- | --- |
| `--rollout-slots` | `1` (default, in process), `2`, `4` or `8`. Both concurrency options require `--node-type rollout` and `--profile`. |
| `--max-inflight-inference` | `1`–`32767` concurrent generation calls across **one launcher**. Multi-slot defaults to its slot count. A single slot has no additional limiter by default. Token counting and tools do not consume permits. Budget separate launchers together. |
| `max_live_instances` | Positive integer in Sandbox configuration, default `2` across the pool. Each image also requires its own positive `bindings[].max_live_instances`. Both limits apply. |
| `startup_concurrency` | Positive integer, default `1`. A matching ready record frees startup capacity. The live lease remains held through cleanup. |

**Keep the lock directory local.** All pullers sharing capacity must use the same canonical absolute directory on one Linux host, owned by the worker account with mode `0700`, local `flock` and `/proc` available. Use persistent local storage separate from the shared IR mirror and per-slot work trees. This pool cannot coordinate multiple hosts. Setting the directory opts even single-slot workers into the trusted deployment. Multi-slot Sandbox requests require it. A supplied sandbox must match the worker JSON or its normalized form. Task fields cannot select the directory or raise limits. For ordinary Docker workers leave both Sandbox variables unset.

On interruption or slot failure the supervisor stops refilling, drains outstanding work and terminates remaining processes after bounded waits. Inspect slot logs, Hub task status and [cleanup evidence](sandbox-rollout.md#runtime-recovery). A dead owner or an unverified allocation can block the whole pool. Preserve the attempt roots, leases and pinned runtime digest across restarts. Reconcile on the owning host before resuming. A delete acknowledgement alone cannot release capacity. Never rotate the directory to evade outstanding leases. Stop all pullers and verify cleanup before changing the deployment.

### Native Dynamic Sampling

For native centered GRPO with Hub dispatch, add `dynamic_sampling_max_extra_groups: 3` to the existing `sampling` section of the training YAML. The launcher forwards this nonnegative integer as `HARBORRL_NATIVE_DYNAMIC_SAMPLING_MAX_EXTRA_GROUPS`. Omission or `0` keeps the original batch, including uniform-reward groups. Positive budgets require the default reward profile (`reward`, scale `1`, offset `0`, range `[0, 1]`). Leave this option off for RolloutService, embedded dispatch and text math. Unset `HARBORRL_ROLLOUT_SERVICE_URL` for Hub dispatch.

For `B = groups_per_batch`, `S = group_size` and extra budget `E`, the trainer fetches and consumes the entire prefix of `min(B + E, floor(A / S))` groups once, including unused candidates. `A` is `max_attempts_per_rollout` in the trainer's `HARBORRL_NATIVE_GENERATION_POLICY` JSON (default `32` per generation). Hub dispatch takes one attempt per slot. If `A < B × S`, the batch cannot start. `sampling.max_attempts` does not increase this budget.

The first wave dispatches `B` groups. After validating every trajectory, keep complete groups with at least two distinct exported training rewards in candidate order. Dispatch only the remaining deficit in each subsequent wave. For example, with `B=2`, `S=2`, `E=3` and `A=9`, four groups are consumed. If one initial group is uniform and its replacement qualifies, only three groups run. Invalid evidence, worker errors or policy drift fail the rollout. Exhaustion terminates without exporting a partial batch or restoring filtered groups.

Journaled Hub rollouts lock the serving pool before dispatch and recheck the live pool and published version before selection. Inspect `inputs.json`, `generation-*/dynamic-sampling.json` (when enabled) and `selected.json` under `RUN_DIR/rollout-generations/rollout-<id>/`. Only a complete selection may proceed. Preserve failed generations and use a fresh run for recovery.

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
