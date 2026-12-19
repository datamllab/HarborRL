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

<a id="portable-tasks"></a>

## Bring a task to the CPU runner

Run the examples from the checkout in a POSIX shell with the installed core environment active (`. .venv/bin/activate` after the uv install). Use a fresh local directory for every output and keep it outside the task. The CPU path needs no model, container, PyTorch or Slime.

### Inspect, lock and replay

```bash
work="$(mktemp -d)" || exit 1
mkdir "$work/tasks"
cp -R examples/native/tasks/orders "$work/tasks/orders"
catalog="$work/tasks.jsonl"
harborrl hub inspect --tasks-dir "$work/tasks" --dataset example --revision v1 \
  --run-dir "$work/inspection" --task orders --write-catalog "$catalog"
harborrl run orders --catalog "$catalog" --replay --site local --to bundle --output "$work/bundle"
harborrl bundle verify "$work/bundle" --allow-synthetic
```

`hub inspect` reads local tasks without contacting a Hub. `NEEDS_PROBE` means static checks passed. Only eligible tasks from this inspection can enter the new `.json` array or `.jsonl` file. Repeat `--task ID` for a subset or omit it for all eligible tasks. Use a pinned source revision. `--reward-profile FILE` binds one JSON profile to the selection, for example `{"key":"accuracy","scale":2,"offset":-1,"raw_range":[0,1]}`. Use a key the verifier actually supplies.

Each lock contains a unique `id`, `revision`, catalog-relative `path`, `task_digest` and `reward_profile`. Replay checks every record, opens only the exact ID's tree and rejects content drift. Keep the catalog and task local and free of links. You may also pass a task directory directly, using the default reward profile. `--replay` is mandatory. This two-turn orders lookup reads `instruction.md` and a bounded `table.json` with a string `target`. It never runs task scripts or a Harbor job.

Keep the same command and change `--site`, `--to` and the new `--output` directory. `--site` also accepts a YAML file containing only `mode: local` or `mode: hub`.

| Site | `--to bundle` (default) | `--to slime` |
| --- | --- | --- |
| `--site local` (default) | Collect in process and publish a verified bundle | Check turn samples and write `slime-summary.json` |
| `--site hub` | Submit, pull and report over loopback, then publish the bundle | Use the same loopback exchange and check the turn samples |

The temporary Hub binds a random port on `127.0.0.1` and closes on return. All four modes produce synthetic `CONTRACT_READY` evidence. Slime mode checks sample conversion without starting a trainer. Training rejects synthetic evidence.

### Materialize offline

Use the same catalog with the [training template](../examples/native/train_qwen_native.yaml). Keep the model and deployment placeholders for this preview only. Training checks **every** locked task directory before applying `-task ID` or YAML `tasks.ids` in catalog order.

```bash
harborrl train examples/native/train_qwen_native.yaml --set "tasks.catalog=$catalog" \
  -task orders --dry-run > "$work/plan.json"
python -m harborrl.platform.native_train "$work/plan.json" --materialize-only "$work/inputs"
```

`--materialize-only` rechecks the frozen native plan and writes `config/native_catalog.json` and `config/native_tasks.jsonl` under the new directory. Keep the original files in place. If the task or configuration changes, review it and generate a new lock and plan. No live probes or training run here.

### Extend and read from another program

Copy the [standalone adapter](../examples/native/orders_adapter.py) to any directory. It accepts an optional `--input` JSON record such as `{"schema":"orders/v1","order_id":"parcel-7","revision":"v1","status":"packed"}`. Without input it uses a built-in record. Trusted Python maps it to a static task, calls `harborrl.tasks.write_catalog` and replays the chosen ID.

```bash
ext="$(mktemp -d)" || exit 1
cp examples/native/orders_adapter.py "$ext/"
(cd "$ext" && python orders_adapter.py --output delivery)
python - "$ext/delivery/bundle" <<'PY'
import sys
from harborrl.export.bundle import read_bundle, acknowledge_bundle
from harborrl.export.validate import validate_batch
batch, groups = read_bundle(sys.argv[1], allow_synthetic=True)
validate_batch(batch)
print(batch.schema_version, len(groups))
print(acknowledge_bundle(sys.argv[1], consumer="orders-reader", allow_synthetic=True))
PY
```

`read_bundle` checks the commit, manifest and shards, then reconstructs a `TrainingBatch` and grouped Native IR v2. Repeating `harborrl bundle ack "$ext/delivery/bundle" --consumer orders-reader --allow-synthetic` verifies again and returns the same receipt. `received` confirms delivery only (`training_committed: false`). For real evidence omit synthetic opt-ins. Pass exactly one trusted `collector(locked_task)` or `ir_groups` to `harborrl.portable.collect` or `run` instead of replay. Both sources must supply nested lists of complete IR matching the task and reward digests. Collectors run in the caller and own their timeouts.

For a separate Messages/Qwen tool check run `bash examples/native/cpu_contract_smoke.sh`. Add `--checkpoint "$LOCAL_QWEN"` for offline inference with trusted tool-capable safetensors, tokenizer, PyTorch and Transformers. `python -m examples.native.export_contract` checks synthetic export separately.

## Index text and resume reading

`data index` streams one UTF-8 JSONL or CSV file into ordered shards. Specify `--input-column`, `--id-column`, `--target-column` or `--split-column` for custom fields. Targets are optional for indexing. Keep the published directory immutable.

```bash
text="$(mktemp -d)" || exit 1
harborrl data index examples/math/questions.jsonl --source example --license MIT --output "$text/index"
harborrl data sample "$text/index" --limit 1 --json > "$text/page.json"
cursor="$(python -c 'import json, sys; print(json.load(sys.stdin)["cursor"])' < "$text/page.json")"
harborrl data sample "$text/index" --cursor "$cursor" --limit 1 --json
harborrl data sample "$text/index" --limit 2 --for-import > "$text/rows.jsonl"
harborrl data import "$text/rows.jsonl" --source example --license MIT \
  --verifier exact_rational_v1 --output "$text/math"
```

`sample` verifies each visited shard and reads up to 100 rows per call (default 1). Save `cursor` after consuming the page and stop at `done`. The cursor binds the dataset digest to the next row offset. Without `--json`, rows go to stdout and the cursor to stderr. The last two commands start at row zero and map labeled samples to `task_id`, `prompt` and `reference`. The existing math importer still checks the source, license, verifier, split leakage and 16 MiB input and output limits. Use its `tasks.jsonl` for math training. A text index cannot replace a native task catalog.

<a id="configuration-wizard"></a>

## Generate the configuration bundle

The wizard pairs training schema 2 with deployment schema 1. Browse registered capabilities before choosing a model, task provider or harness. Dataset support and the presence of local task files are separate catalog fields.

```bash
harborrl options deployments --json
harborrl options fields --json
```

[Inspect and lock](#portable-tasks) your pinned Harbor tasks. Set `training.tasks.catalog` in the answers to that catalog. Keep the inspection report for invalid and unsupported tasks.

Stage the checkpoint and reference on the GPU target. Load the actual tokenizer there and call `harborrl.rollout.runtime.tokenizer_fingerprint(tokenizer)` for the tokenizer and template digests. Prepare the pinned harness profile and any Sandbox image bindings. Replace all placeholder values in the [answer templates](../examples/options).

`init` runs the target Python to load the local tokenizer when either fingerprint is missing, during interactive setup or with `--prepare-model`. Authorize target access first, including SSH where configured. To stay offline, supply both digests in the answers or save a draft with `--save-draft` and resume later with `--resume DRAFT_JSON`.

```bash
site="$(mktemp -d)" || exit 1
NEW_SITE="$site/configuration"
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
```

Preview resolves the plan without installing backends. `bash scripts/launch_native.sh --config "$CONFIG" --dry-run` also stays offline. The wrapper uses the default deployment lookup and, if given `--backends`, requires an existing `harborrl-backend.env` for preview. Outside preview even `--doctor` on the wrapper can bootstrap missing backends when `--backends` is supplied.

After authorizing live checks, run `harborrl doctor --config "$CONFIG" --deployment "$DEPLOYMENT"` to check the controller, GPU target, workers and control-loop addresses. In service mode advertise reachable non-loopback origins with matching ports. Keep secrets outside YAML. SSH targets use their own checkout and interpreter.

Report each role as `ready`, `not_ready` or `unknown`, with the command, exit status, evidence, the reason for deferral and the smallest corrective action. `deployment_preflight` requires all static role checks, doctor and the resolved plan. Live gateway and image checks may remain pending. Start actual training only with consent and reserve `training` for evidence from an actual training run.

## Hub training with remote workers

Use a trusted network and authorize service startup and task execution separately. Configure `manager.mode: hub`, `manager.hub_port`, a reachable `manager.hub_url`, `manager.gpu_pool`, `manager.run_token_file`, persistent `storage.run_root` and `rollout.provider: hub_pull`. Start one manager with `python -m harborrl.deployment.hub_server "$DEPLOYMENT"`. Selecting a deployment YAML alone does not submit a job. The manager accepts reviewed plan and deployment objects via `POST /hub/runs`. Workers pull attempts and publish trajectory records. The trainer checks digests, slot identities, readiness and policy versions. Docker is the default. [Sandbox](sandbox-rollout.md) uses the same contract.

For real Hub rollouts, unset `HARBORRL_ROLLOUT_SERVICE_URL` and supply `HARBORRL_HUB_URL` and `HARBORRL_HUB_TOKEN_FILE` to the trainer. For local launches and Ray, export `HARBORRL_HUB_ENV_FILE` pointing to a shared JSON object of these settings and the trainer options below. Process values take precedence. Every worker needs `HARBORRL_HUB_ATTEMPT_MIRROR` at the same absolute shared path visible to the trainer. Map differing task roots on the trainer with `HARBORRL_HUB_TASK_PATH_MAP` (`shared_path=worker_path`, comma-separated). Test gateway reachability from inside the environment.

| Optional control | Behavior |
| --- | --- |
| Trainer `HARBORRL_HUB_SUBMIT_BATCH_SIZE=8` | Accepts 1–64, default 1. Larger sizes negotiate `GET /hub/rollout_tasks/capabilities` and respect the server limit. A missing limit or HTTP 404, 405 or 501 falls back to single submissions. Never retry an ambiguous batch POST as individual tasks. |
| Trainer `HARBORRL_HUB_STATUS_WAIT_S=10` | Wait for any pending attempt to settle. Without `long_poll` in the reply the trainer resumes ordinary polling. |
| Rollout worker `--pull-wait-s 10` | Wait for work. A quick empty reply still triggers backoff. Both waits default to 0 and are capped at 20 seconds. A saturated manager can reply immediately. |

### Cancel and recover a managed run

Use the returned run ID and the configured token for `DELETE /hub/runs/{run_id}`. Poll `GET /hub/runs/{run_id}` for `cancelled` and `unconfirmed_tasks`. Cancellation fences new submissions and queued work. It cannot stop remote processes. Assigned GPU capacity stays busy until the owner reports. Late reports cannot turn cancelled work into success. Reconcile worker processes, containers and `cleanup_required` tasks on their hosts before reusing resources.

Keep **one manager per run root**. Preserve `hub-events.jsonl` and `hub-rollout-reports.jsonl` together. Restarting with the same root restores identities, cancellations and recorded outcomes. Unfinished work becomes `unknown` and is never automatically requeued. Check original task IDs via `POST /hub/rollout_tasks/status` with `{"task_ids":["..."]}`. Reconcile pending reports with the original owners. Stop on damaged journals, retain the evidence and use a fresh run after cleanup.

### Schedule attempts under one policy

To overlap the first Transformers import with trainer model startup, start each persistent `python -m harborrl.deployment.hub_client --node-type rollout` process early and add `--prewarm-transformers` to its usual arguments (including `--profile`). This is off by default. Each process imports `AutoTokenizer` once before polling, without claiming a task or loading a model. The `prewarm_transformers` log records PID, status and elapsed seconds. If the import fails, polling continues. Live requests still import, load and verify their own tokenizer.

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

## Commit and resume checkpoints

Point `training.resume` at the previous **checkpoint root** containing `latest_checkpointed_iteration.txt` and `iter_<step>` directories. The native launcher saves under `$CKPT_ROOT/$RUN_ID`. Use a fresh output root for the next run. `training.max_ckpt_keep` defaults to 2.

A trusted writer must record the complete planned file set and each file's actual byte count and SHA-256 as it writes. Include `.metadata`, `common.pt`, `metadata.json` (backend `torch_dist`) and every top-level `.distcp` shard. The JSON below shows the shape for one shard. Replace every example size and digest with writer records. `step` is a nonnegative integer, `bytes` is positive and each digest has 64 lowercase hex characters. Never infer completeness by scanning the saved directory.

```json
{
  "step": 7,
  "files": {
    ".metadata": {"bytes": 123, "sha256": "<writer digest>"},
    "common.pt": {"bytes": 456, "sha256": "<writer digest>"},
    "metadata.json": {"bytes": 78, "sha256": "<writer digest>"},
    "__0_0.distcp": {"bytes": 900, "sha256": "<writer digest>"}
  }
}
```

After all ranks finish, **before updating the tracker**, have the writer pass its manifest file to the guard once. Advance the tracker only on success.

```bash
python -m harborrl.platform.checkpoint_guard commit \
  --checkpoint-root "$CKPT_ROOT/$RUN_ID" --manifest "$WRITER_JSON"
```

Python writers can instead call `harborrl.platform.checkpoint_guard.commit_checkpoint(root, step, expected_files=manifest["files"])`. Restrict writes to `.harborrl-commits` to the trusted writer. Its manifest and marker detect corruption but cannot authenticate the writer. An unmodified Slime writer does **not** produce this proof automatically.

Legacy saves may appear in `complete_checkpoints(root)` with `verified=False`. They are protected from automatic deletion and cannot authorize resume. A missing or invalid proof for the tracked latest save blocks pruning and guarded resume, with no fallback to an older step. Check `retention.jsonl` for `retention_blocked`. Use original trusted writer records to commit an uncommitted save, or create a new verified save. Preserve legacy files until separately reviewed.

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
