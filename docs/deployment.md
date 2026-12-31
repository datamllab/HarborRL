# Configure and launch training

[简体中文](zh/deployment.md) · [Guide index](README.md)

Keep task selection and sampling in the training YAML. Use the [deployment examples](../examples/native) for machine roles, interpreters, ports and shared paths. An explicit deployment takes priority over the working directory's `deployment.yaml`. With neither, the launcher uses embedded-local placement.

## One synchronous job on two GPU nodes

Preview [text_math on 2 × 8 GPUs](../examples/math/train-2x8.yaml) or the native example from the checkout. These commands only build plans. They need no Ray address, GPUs or running services.

```bash
harborrl train examples/math/train-2x8.yaml --dry-run
harborrl train examples/native/train_qwen_native.yaml --dry-run \
  --set deployment.layout=colocate --set deployment.num_nodes=2 --set deployment.gpus_per_node=8 \
  --set deployment.num_gpus=16 --set deployment.actor_gpus=16 --set deployment.rollout_gpus=16 \
  --set sampling.groups_per_batch=8
```

The native command assumes the checked-in Linux task lock matches local file modes and paths. For a different checkout, use a reviewed [local catalog](#portable-tasks) with `--set "tasks.catalog=$catalog"`. Replace the example model paths and native gateway digests before live training.

In schema 2, omit both topology fields for the historical single node. Otherwise set both positive integers. `num_nodes` supports 1, 2 or 4. Multiple nodes require `colocate` and `num_gpus = actor_gpus = rollout_gpus = num_nodes × gpus_per_node`. One Slime job alternates generation and synchronized updates of one model on the same cards. Actor TP and GPUs per rollout engine must each divide the local count. Here Slime receives `--actor-num-nodes 2 --num-gpus-per-node 8 --actor-num-gpus-per-node 8 --rollout-num-gpus 16`. Each host runs two four-GPU engines.

- For `harbor_job` and `text_math`, use embedded mode with a local GPU target and embedded rollout. Run `harborrl doctor` with the same configuration, then `harborrl train` **once on the GPU head**, omitting `--dry-run`. Service/SSH training targets, split placement and heterogeneous GPU nodes are unsupported.
- Native managed Hub also supports `--deployment FILE --submit-hub` with `http_pull` and `hub_pull`. Assign one GPU puller on the head. Its pool entry and `gpu_target.expected_gpus` each describe the **local 8**. The Hub dispatches external rollout tasks against the trainer's serving pool. Keep the existing `HARBORRL_HUB_SERVING_ENDPOINT` and Hub settings. Additional GPU targets represent independent jobs. The worker performs live checks after assignment.
- Provision an isolated Ray cluster beforehand. Set `RAY_ADDRESS` to its exact GCS `host:port` in the head job or GPU puller's environment only. YAML, `auto`, `local` and Ray Client URLs are unsupported. Both hosts need the same pinned Slime, Megatron, Ray, SGLang and HarborRL environments, reachable NCCL and serving routes, and identical shared paths for code, model, inputs and output. Set `SLIME_DIR` and, for a separate checkout, `MEGATRON_DIR`. Check that PyTorch sees exactly eight GPUs on the head in this example. The driver checks the connected head and exactly two active GPU hosts with matching GPU counts and Ray accelerator labels before Slime placement. Dead and CPU-only nodes do not count. HarborRL does not create the cluster or reserve it against other jobs.
- On a token-authenticated cluster, set `RAY_AUTH_MODE=token` and an absolute `HOME` in the GPU job. Ray reads its default token file there. Keep the mode, home, tokens and custom token paths out of plans and launcher overrides.

## Four GPU nodes and update verification

The [4 × 8 native example](../examples/native/train-4x8.yaml) uses three synchronous rollouts of four groups with two trajectories each. All 32 GPUs are colocated. TP4 stays on one host, PP and CP are both 1, DP is 8 and each host runs two four-GPU engines. The launcher rejects conflicting preset flags. Both native and `text_math` support this placement. Use embedded/local or the native managed Hub arrangement above, with one driver and `expected_gpus` set to 8.

Supply a reviewed catalog for this checkout and replace the example paths and digests. Preview the strict configuration offline with the following command.

```bash
harborrl train examples/native/train-4x8.yaml --dry-run \
  --set "tasks.catalog=$catalog" --set training.strict_update_check=true
```

For live use, run `harborrl doctor` on the allocated head with the same file and overrides. Omit `--dry-run` from training only when ready. Hub submission checks the frozen plan and the assigned GPU worker performs live checks. Four nodes require an authenticated, dedicated Ray cluster. Set `RAY_AUTH_MODE=token`, absolute `HOME` and `RAY_TMPDIR` in the GPU job. On the head use its private IPv4 address for `SLIME_HOST_IP` and the host part of `RAY_ADDRESS`. Configure local interface selection, Ray storage and Slime addresses on each node before Ray starts. The driver does not distribute its own node settings or credentials. Keep the run directory shared at the same path. The connected cluster must have exactly four distinct live nodes including the driver head and one common accelerator label. Extra CPU-only nodes are rejected. The live Slime router must be on a verified member at port 1024–65535. Four-node Hub uses that route and ignores static serving endpoint overrides.

The default metrics driver writes `updates/<rollout>/batch.json`, `rank-*.json` and `summary.json` under `RUN_DIR` even with representative timeline profiling. `varying_groups` counts accepted groups with different trajectory rewards. Nonzero advantage tokens come from the actual masked loss, summed once per DP shard after TP agreement. Missing values are `null`. Read `grad_norm_min`, `grad_norm_max`, optimizer call and success counts, `no_signal_streak`, coverage and policy versions separately. Optimizer success and version progression alone cannot establish an update. The default adds no final engine RPC or parameter snapshots.

- `--set training.final_pool_readback=true` reads all managed engines once after the last sync and KV restore, before disposal. A 30-second Ray wait budget covers lookup, membership, health and version. Only a healthy, unanimous advance over the last serving snapshot is published to `policy-pool.json` and its history. The version must match the observed updater when available. No intermediate versions are synthesized.
- `--set training.strict_update_check=true` includes that readback even with profiling off. It requires synchronous native GRPO with one optimizer step per rollout, PP=CP=1, no critic, evaluation or actor release. Each rank samples at most 8,192 owned model elements immediately around `optimizer.step`. `active_changed` counts positions that both changed and had a nonzero gradient. Only full rank and TP/DP coverage, aligned versions, positive signal, intersecting changes on every rank in every rollout and a matching final readback allow `verified_update=true` in the last summary. This is sampled evidence. Missing shard APIs, missing evidence or `no_signal` prevent verification and result in a nonzero exit. Strict checks do not skip optimizer steps, checkpoints or syncs. `text_math` supports the statistics and optional readback only.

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

Each lock records a unique `id`, `revision`, catalog-relative `path`, `task_digest` and `reward_profile`. The digest covers each file's path relative to the task root, permission bits and contents. When moving to another site, preserve the layout and permissions. If paths, modes or contents change, review the copy and rerun `hub inspect --write-catalog` there with a fresh output name. Never disable verification.

Replay validates every record and opens only the exact ID's tree. Keep tasks and catalogs local and free of links. A direct task directory uses the default reward profile. `--replay` is mandatory. The two-turn orders lookup reads `instruction.md` and a bounded `table.json` with a string `target`. It never runs task scripts or a Harbor job.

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

### Install a trusted lock producer

Review the [standalone provider package](../examples/native/provider_package) first. Installation and explicitly running the producer can execute code. After approval, use an activated, isolated environment with the core package already installed. From the checkout, run these commands in order.

```bash
uv pip install --no-deps ./examples/native/provider_package
harborrl options providers --json
python - <<'PY'
from harborrl.tasks.external_providers import resolve_provider
print(resolve_provider('orders', 1))
PY
```

The CLI, Web console and `resolve_provider` read installed declarations without importing or running the provider. `declared` implies neither verification nor training support. Protocol `harborrl.task_providers.v1` names the provider by its entry point ID and targets `module:main`. Resolution requires v1 and rejects duplicate IDs within that version or names reserved by built-in tasks. Remove conflicting packages or rename the entry before continuing.

```bash
orders="$(mktemp -d)" || exit 1
cp -R examples/native/tasks/orders "$orders/orders"
harborrl-orders --tasks-dir "$orders/orders" --revision v1 --output "$orders/lock.jsonl"
harborrl run orders --catalog "$orders/lock.jsonl" --replay --output "$orders/bundle"
```

`python -m harborrl_orders_provider` accepts the same arguments as `harborrl-orders`. It locks the entire collection with default rewards, using unique task directory names as IDs. Every task must pass static inspection. The core can reuse the `.json` or `.jsonl` lock after uninstalling the provider as long as the original tasks remain unchanged at the recorded paths.

### Extend and read from another program

Copy the [standalone adapter](../examples/native/orders_adapter.py) to any directory. It accepts an optional `--input` JSON record such as `{"schema":"orders/v1","order_id":"parcel-7","revision":"v1","status":"packed"}`. Without input it uses a built-in record. Trusted Python maps it to a static task, calls `harborrl.tasks.write_catalog` and replays the chosen ID.

```bash
ext="$(mktemp -d)" || exit 1
cp examples/native/orders_adapter.py "$ext/"
(cd "$ext" && python orders_adapter.py --output delivery)
python - "$ext/delivery/bundle" <<'PY'
import sys
from harborrl.export.bundle import read_bundle, verify_receipt
from harborrl.export.validate import validate_batch
batch, groups = read_bundle(sys.argv[1], allow_synthetic=True)
validate_batch(batch)
print(batch.schema_version, len(groups))
print(verify_receipt(sys.argv[1], consumer="orders-reader", allow_synthetic=True))
PY
```

`read_bundle` checks the commit, manifest and shards, then reconstructs a `TrainingBatch` and grouped Native IR v2. `verify_receipt` rechecks the bundle and compares the adapter's existing receipt byte for byte without writing. A missing or changed receipt fails verification. To record delivery, use `acknowledge_bundle` or `harborrl bundle ack "$ext/delivery/bundle" --consumer orders-reader --allow-synthetic`. Repeating the acknowledgement returns the same receipt. `received` confirms delivery only (`training_committed: false`).

For real evidence omit synthetic opt-ins. Pass exactly one trusted `collector(locked_task)` or `ir_groups` to `harborrl.portable.collect` or `run` instead of replay. Both sources must supply nested lists of complete IR matching the task and reward digests. Collectors run in the caller and own their timeouts.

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

`harborrl doctor --config "$CONFIG" --deployment "$DEPLOYMENT"` depends on placement. For embedded or service deployments, authorize live checks of the controller, GPU target and workers first. Service mode needs reachable non-loopback origins with matching ports. SSH targets use their own checkout and interpreter.

**Hub doctor is offline.** It checks the frozen plan, deployment and native locks. It does not probe the manager, serving endpoint or GPU. The assigned GPU worker runs live preflight. Neither `--dry-run` (even with `--submit-hub`) nor `--materialize-only` submits work. Keep pending checks marked `unknown` until verified on the relevant host.

## Hub training with remote workers

[CPU replay](#portable-tasks) with `--site hub` stays on loopback and produces synthetic evidence. The following modes use real workers on a trusted network. Obtain separate approval to start services, execute tasks and submit training. Each rollout worker needs `HARBORRL_HUB_ATTEMPT_MIRROR` at the same absolute shared path visible to the trainer. Verify gateway access from inside the task environment. Docker is the default. [Sandbox](sandbox-rollout.md) uses the same contract.

### Route only rollouts through the Hub

Keep your existing trainer launch and its `RUN_ID` and `RUN_DIR`. Leave `HARBORRL_ROLLOUT_SERVICE_URL` unset. Supply `HARBORRL_HUB_URL`, `HARBORRL_HUB_TOKEN_FILE`, `HARBORRL_HUB_SERVING_ENDPOINT` (the trainer's serving pool), `HARBORRL_HUB_HF_CKPT` (worker-readable), `HARBORRL_HUB_TOKENIZER_DIGEST` and `HARBORRL_HUB_TEMPLATE_DIGEST`. For local launches and Ray, export `HARBORRL_HUB_ENV_FILE` pointing to a shared JSON object of these settings. Trainer process values take precedence.

Only this mode allows `HARBORRL_HUB_TASK_PATH_MAP` on the trainer (`shared_path=worker_path`, comma-separated). `HARBORRL_HUB_MAX_OUTPUT_TOKENS` and `HARBORRL_HUB_MAX_CONTEXT` default to 8192 and 32768. This sends attempts to workers without submitting the training plan.

### Submit a whole native training plan

Use a trusted manager and clients on the same HarborRL release. Set `CONFIG` and `DEPLOYMENT` to reviewed training and deployment files. Keep the schema 1 deployment sections and check these settings before submission.

- **Training** requires `execution.backend: harbor_job` and `gateway.audited_raw_logprobs: true`. For a local Harbor probe on the GPU node use `harbor.runner_transport: local` and `harbor.workers: []` with a valid `harbor.python`.
- Set `manager.mode: hub`. Use a reachable non-loopback HTTP(S) origin for `manager.hub_url` with `manager.hub_port` distinct from the control and gateway ports. Supply the same private token via `manager.run_token_file` and each puller's `--token-file` (nonempty printable ASCII, POSIX mode `0600`). Keep its contents out of arguments, YAML and JSON. Use a protected direct connection. Clients do not follow redirects.
- **Placement** requires `rollout.provider: hub_pull`, `rollout.workers: []`, `gpu_target.transport: http_pull` and `gpu_target.ssh: null`. Omit `gpu_target.provision`, `manager.gateway_shards` and `manager.gateway_hosts`. In `manager.gpu_pool`, match the target's `id`, `transport`, `source_dir`, `train_python`, `expected_gpus` and `environment_file`. Set that member's `pull_url` to `manager.hub_url`.
- **Storage** requires `storage.mode: shared_fs` with `manager_writable`, `gpu_writable` and `worker_writable` all true. Match persistent `storage.run_root` to `output.root`. Mount the same trusted checkout at `gpu_target.source_dir` on the submitter and GPU node. Keep the deployment, catalog, tasks and profiles at identical absolute paths for all readers. The GPU interpreter must match `gpu_target.train_python`.
- **Serving** uses the verified Slime router on four nodes. Single- and two-node runs require an explicit `HARBORRL_HUB_SERVING_ENDPOINT` on the submitter and GPU worker. Use the same reachable, non-loopback HTTP(S) origin as the serving pool, without a path or credentials. Set it in the environment or in the shared JSON object named by `gpu_target.environment_file` (otherwise `HARBORRL_HUB_ENV_FILE`). The managed launcher derives the Hub URL, token path, model, digests and sampling limits from the plan.

Leave `RUN_ID`, `RUN_NAME`, `RUN_DIR` and `HARBORRL_HUB_RUN_ID` to the manager. Remove `HARBORRL_ROLLOUT_SERVICE_URL`, `HARBORRL_HUB_TASK_PATH_MAP` and inline `HARBORRL_HUB_TOKEN` from both the environment and JSON. If set, `HARBORRL_ROLLOUT_MODE` must be `hub`. Conflicting settings, changed locks or a missing submission flag stop a managed launch. There is no implicit local fallback.

After authorization, start one manager with `python -m harborrl.deployment.hub_server "$DEPLOYMENT"`. Start the rollout pullers described below. On the GPU node, set `HUB_URL`, `HUB_TOKEN_FILE` and `GPU_ID` to `manager.hub_url`, `manager.run_token_file` and `gpu_target.id`. Start the puller with the same trusted **`--deployment FILE`**.

```bash
gpu_work="$(mktemp -d)" || exit 1
python -m harborrl.deployment.hub_client --node-type gpu --deployment "$DEPLOYMENT" \
  --hub-url "$HUB_URL" --token-file "$HUB_TOKEN_FILE" --node-id "$GPU_ID" --working-dir "$gpu_work"
```

On the submitter, run this **once, only after authorizing real training**. `--submit-hub` requires `train` and an explicit Hub `--deployment FILE`. Neither `doctor`, a default deployment file nor an environment variable grants submission permission.

```bash
harborrl train "$CONFIG" --deployment "$DEPLOYMENT" --submit-hub
```

The client checks `GET /hub/status` for the expected manager, protocol, token requirement and GPU, then sends one `POST /hub/runs`. `submitted` confirms acceptance only. Save `run_id` and `status_url`. If the acknowledgement is missing or ambiguous, reconcile with the manager before retrying. Never resubmit blindly.

### Execute an assigned GPU job

The GPU puller invokes `--hub-worker` internally. It rechecks the plan and deployment, verifies the active assignment before preflight and again before launch, and runs the trainer locally once under `storage.run_root/training/<run_id>`. It refuses an existing run directory and never submits the plan again. Do not invoke the worker role manually or supply a replacement command or environment in a task.

### Tune rollout traffic

Leave all three controls unset for automatic operation. At first use, the rollout worker and trainer read `GET /hub/rollout_tasks/capabilities`. Each client uses `max_wait_s` for bounded waits and `max_batch_size` for batching. A missing limit disables only the corresponding automatic feature. HTTP 404, 405 or 501 disables both. Authentication and transport errors propagate. Never replay a submission with an unknown outcome.

| Control | Automatic behavior | Disable |
| --- | --- | --- |
| Rollout worker `--pull-wait-s` | Wait up to 3 seconds for work. Enqueuing a task wakes the worker. A quick empty reply still triggers backoff. | `--pull-wait-s 0` |
| Trainer `HARBORRL_HUB_STATUS_WAIT_S` | Wait up to 3 seconds for any pending attempt to settle. Without `long_poll` in the reply the trainer resumes ordinary polling. | `HARBORRL_HUB_STATUS_WAIT_S=0` |
| Trainer `HARBORRL_HUB_SUBMIT_BATCH_SIZE` | Submit up to 8 attempts per request, within the Hub limit. Send the final partial batch immediately. | `HARBORRL_HUB_SUBMIT_BATCH_SIZE=1` |

Set each control independently. Trainer environment variables take precedence over the shared JSON file, including numeric `0` and `1` in the file. Explicit waits are capped at 20 seconds and bounded by the request timeout and any remaining rollout deadline. A saturated manager may respond immediately. Batch sizes accept 1–64 and respect the advertised limit. Setting all three disable values skips negotiation.

### Cancel and recover a managed run

Use the manager's `run_id` and authenticate with `X-Api-Key` from the configured token file. Query `GET /hub/runs/{run_id}`. After approval, cancel with `DELETE /hub/runs/{run_id}` and check `cancelled` and `unconfirmed_tasks` again. Cancellation blocks new submissions and queued work. Claimed GPUs stay busy until their owners report. Late reports cannot turn cancellation into success.

For cooperative interruption of active attempts, add `--watch-cancel` to a `--node-type rollout` puller with `--profile`. It defaults to off and supports one or multiple slots. Only a matching, unreported cancellation signals the attempt. This gives no guarantee of killing remote processes. Even after reporting, verify processes, containers, external cleanup and any `cleanup_required` tasks on their hosts before reusing resources.

Keep **one manager per run root**. Preserve `hub-events.jsonl` and `hub-rollout-reports.jsonl` together. Restarting with the same root restores identities, cancellations and recorded outcomes. Unfinished work becomes `unknown` and is never automatically requeued. Check original task IDs via `POST /hub/rollout_tasks/status` with `{"task_ids":["..."]}`. Reconcile pending reports with the original owners. Stop on damaged journals, retain the evidence and use a fresh run after cleanup.

### Schedule attempts under one policy

To overlap the first Transformers import with trainer model startup, start each persistent `python -m harborrl.deployment.hub_client --node-type rollout` process early and add `--prewarm-transformers` to its usual arguments (including `--profile`). This is off by default. Each process imports `AutoTokenizer` once before polling, without claiming a task or loading a model. The `prewarm_transformers` log records PID, status and elapsed seconds. If the import fails, polling continues. Live requests still import, load and verify their own tokenizer.

Training remains strictly synchronous. A complete rollout batch precedes the update. `deployment.layout: split` separates GPU allocations. Multiple worker slots overlap inference, tools and verification under one weight version. Neither setting enables training concurrently with generation for another version.

The trainer checks digests, slot identities, readiness and policy versions. Hub sampling uses temperature and top-p 1, top-k -1 and the request's stop list. The gateway output limit determines the sampling digest even if Slime's response limit differs.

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
  --rollout-slots 4 --max-inflight-inference 2 --prewarm-transformers --watch-cancel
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

For ordinary **unbound** saves, point `training.resume` at the previous checkpoint root containing `latest_checkpointed_iteration.txt` and `iter_<step>` directories. The native launcher saves under `$CKPT_ROOT/$RUN_ID`. Use a fresh run directory for the next job. `training.max_ckpt_keep` defaults to 2.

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

For either kind of save, commit **after all ranks finish and before updating the tracker**. Advance the tracker only on success. For an unbound checkpoint, have the writer submit its manifest once.

```bash
python -m harborrl.platform.checkpoint_guard commit \
  --checkpoint-root "$CKPT_ROOT/$RUN_ID" --manifest "$WRITER_JSON"
```

Python writers can instead call `harborrl.platform.checkpoint_guard.commit_checkpoint(root, step, expected_files=manifest["files"])`. Restrict writes to `.harborrl-commits` to the trusted writer. Its manifest and marker detect corruption but cannot authenticate the writer. An unmodified Slime writer does **not** produce this proof automatically.

Legacy saves may appear in `complete_checkpoints(root)` with `verified=False`. They are protected from automatic deletion and cannot authorize resume. A missing or invalid proof for the tracked latest save blocks pruning and guarded resume, with no fallback to an older step. Check `retention.jsonl` for `retention_blocked`. Use original trusted writer records to commit an uncommitted save, or create a new verified save. Preserve legacy files until separately reviewed.

### Bind a checkpoint to consumed data

For a bound save, use only the Python API below. Pass the directories of the indexed dataset and a real, acknowledged bundle. Synthetic replay is rejected. A delivery receipt cannot prove that training consumed a batch.

At save and restore, obtain all nine `BackendCommit` fields independently from the trusted training backend's durable record. They are `step`, `trainer_id`, `commit_id`, `consumption_id`, `status` (must be `committed`), `bundle_id`, `consumer`, `dataset_digest` and `cursor`. The backend's canonical next-row cursor (`DATASET_DIGEST:OFFSET`) must exactly match `reader.cursor` at the checkpoint boundary. Never fill missing fields from a receipt, a checkpoint or a reader after the fact.

```python
from harborrl.platform.checkpoint_binding import BackendCommit
from harborrl.platform.checkpoint_guard import commit_checkpoint, restore_checkpoint


def save_bound(root, manifest, dataset, reader, bundle, backend_record):
    return commit_checkpoint(
        root, manifest["step"], expected_files=manifest["files"],
        dataset=dataset, cursor=reader.cursor, bundle=bundle,
        backend_commit=BackendCommit(**backend_record),
    )


def resume_bound(root, dataset, bundle, backend_record):
    return restore_checkpoint(
        root, dataset=dataset, bundle=bundle, backend_commit=BackendCommit(**backend_record),
    )
```

Pass the writer's manifest and the `ShardReader` at the next unconsumed row to `save_bound`. Both calls verify the checkpoint files, bundle, existing receipt and backend record. They stream **all rows in order**, including skipped shards, even when the cursor is at the end.

`restore_checkpoint` checks the tracked step read-only and returns a dictionary with `step`, `path` and a positioned `reader`. The backend must load the weights itself. Ordinary `training.resume` and `--resume-root` cannot restore a bound checkpoint. The `commit` CLI cannot publish bindings, and automatic pruning stops when it encounters one.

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
