# HarborRL continuous profiling

HarborRL profiling is a framework capability: once it is enabled in a training config, every rollout writes structured events, live per-rollout summaries, final run summaries, and optional diagnostic traces. It is not a one-off wrapper around a training command.

The implementation targets the current Slime v0.3.2 integration and Harbor v0.23.0 runtime. It extends HarborRL at its supported hook and actor-factory boundaries, rather than modifying the vendored upstream checkouts.

## Enabling profiling

Native and math training configs accept a `profiling` section. The normal low-overhead mode is the default:

```yaml
profiling:
  mode: metrics
  rank_scope: representative
  emit:
    jsonl: true
    wandb: true
    tensorboard: false
  trace:
    rollouts: []
    pytorch: false
    sglang: false
  memory:
    snapshot_rollouts: []
    recorder: torch
  resource_sampler:
    interval_sec: 10
```

Commands that support config overrides can change one field:

```bash
harborrl train CONFIG --set profiling.mode=off
harborrl train CONFIG --set profiling.mode=detailed \
  --set profiling.trace.rollouts=[10,11] \
  --set profiling.trace.pytorch=true
```

The values are:

- `mode: off`: no event writers and no training-loop changes.
- `mode: metrics`: continuous host-side stage timing, request metrics, resource summaries, JSONL, and live aggregation. This is the default for Native and text-math training.
- `mode: detailed`: everything in `metrics`, plus scheduled PyTorch/SGLang traces and memory snapshots for explicitly selected rollout IDs.

`rank_scope: representative` records worker timing for global rank 0. `rank_scope: all` records worker timing for every rank. Representative mode matches the launcher's current pipeline-parallel configuration, where global rank 0 is the meaningful host-side representative. All-rank mode increases event volume and should be used deliberately.

Standalone processes without an explicit configuration read `HARBORRL_PROFILING`; the ambient default is `off`. The launcher and runtime config propagate validated settings to Ray workers, rollout services, Gateway shards, Harbor Runner requests, and Hub rollout executors.

## Output layout

All output is relative to the run directory:

```text
RUN_DIR/
  profile/
    config.json
    events/*.jsonl
    rollouts/000000.json
    rollouts/000001.json
    summary.json
    index.json
    tensorboard/
    torch/
    sglang/
    memory/
```

Each process writes its own JSONL journal, keyed by root, role, rank, PID, and session. This avoids multi-process file contention. The aggregator only reads completed newline-terminated records, so a crash or partial final line does not corrupt earlier summaries.

The event schema is:

```json
{
  "schema_version": "harborrl-profile-event-v1",
  "event_id": "unique-id",
  "time_utc": "2026-11-30T00:00:00.000000+00:00",
  "monotonic_time": 123.456,
  "process": {"role": "actor", "rank": 0, "pid": 123, "worker": "host", "session": "session-id"},
  "context": {"rollout_id": 3, "group_id": "group-0", "attempt_id": "..."},
  "stage": "training.total",
  "state": "begin | end | error | sample",
  "span_id": "...",
  "parent_span_id": "...",
  "duration_sec": 1.25,
  "attributes": {"microbatch_count": 4}
}
```

Only finite scalar attributes and a small allowlist of diagnostic strings are persisted. Prompts, responses, credentials, URLs, and SDK exception text are not written.

## Stage coverage

| Area | Stages |
|---|---|
| Driver | `iteration`, `iteration.rollout`, `iteration.train`, `iteration.checkpoint`, `iteration.weight_sync`, `iteration.offload_train`, `iteration.eval`, `startup.models`, `shutdown.rollout` |
| Actor | `startup.actor`, `training.total`, `training.data_preprocess`, `training.log_probs`, `training.forward`, `training.backward`, `training.forward_backward`, `training.optimizer`, `training.optimizer_step`, `training.weight_sync`, `training.checkpoint`, `training.offload`, `training.onload` |
| Native rollout | rollout data fetch, policy lock, generation, runner execution, export, retry, attempt, and batch conversion stages |
| Text math | generation batch, semaphore admission, request e2e, verification, teacher/PRM scoring, DAPO refill, conversion, and export |
| Gateway | request scope, tokenization, decode validation, SGLang request timing, prefix-cache and token metrics when the engine returns them |
| Harbor Runner | `environment-start`, `agent-start`, `agent-end`, `verification-start`, terminal result phases, reconciliation, session audit, and cleanup |
| Services | rollout service queue/running/failure timing, Gateway shard queue/started/completed, runner retry and backoff |
| Reliability | generation journal, rerun reservation, reward artifact audit, sandbox lifecycle, checkpoint retention, evidence materialization |
| Resources | periodic RSS/CPU/disk sampling and optional `nvidia-smi`; actor CUDA allocated/reserved/peak after training |

Histogram fields are count, sum, min, mean, p50, p90, p95, p99, and max. The quantiles use a sparse logarithmic representation and are approximate upper bounds, not exact order statistics.

## Inspecting a run

The CLI has no GPU or Slime dependency:

```bash
harborrl profile inspect RUN_DIR
harborrl profile watch RUN_DIR --interval 2
harborrl profile watch RUN_DIR --once
harborrl profile export RUN_DIR --format csv --output profile.csv
```

`inspect` scans once and exits nonzero if invalid events are detected. `watch` rescans incrementally. `export --format csv` writes one row per rollout stage:

```text
rollout_id,status,wall_sec,stage,count,worker_sec,p95_sec,max_sec
```

The Web console Jobs API reads `profile/index.json` and exposes the latest profile rows in the job detail response. The console only reads these files and does not affect the training lifecycle.

## Timing semantics

The summary distinguishes wall time and worker time:

- `wall_sec` is the explicit driver `iteration` duration from rollout generation through the final periodic action.
- `accounted_wall_sec` is the union of immediate driver-child intervals, such as rollout, train, checkpoint, and weight sync. Overlapping child phases are counted once.
- `unattributed_sec` is the non-overlapping remainder of the driver iteration.
- Stage distributions are worker or process elapsed time. They may overlap, run concurrently, and occur on multiple ranks, so they must not be summed to wall time.
- The same rule applies to per-rank distributions.

This prevents double-counting when a critic and actor train concurrently or when a service emits child spans from multiple workers.

## Detailed traces

Detailed mode uses explicit rollout IDs. IDs are Slime rollout IDs, are zero-based, and can be nonconsecutive; resumed runs can select only the rollouts that will execute.

- `trace.pytorch` captures CPU/CUDA activity with `torch.profiler` only on selected actor windows.
- `trace.sglang` starts and stops SGLang profiling only on selected driver rollout windows.
- `memory.snapshot_rollouts` captures Torch memory history or Memray snapshots for selected windows.

The profile entrypoint disables Slime's own automatic profiler switches to avoid duplicate trace files and duplicate capture state. Its training loop is a version-locked mirror of the upstream synchronous v0.3.2 loop with explicit iteration spans. The actor is installed through Slime's supported `actor_cls` factory so instrumentation is present inside Ray actors.

Trace start/stop failures are diagnostic and do not invalidate training data. The original training exception is preserved if profiling cleanup also fails.

## Failure behavior

- Event writes are asynchronous and bounded. Writer failures, disk pressure, and queue overflow log warnings and increment dropped-event counters; they never change training semantics.
- Aggregation is incremental and atomic. A malformed final partial line is ignored until completed by another flush.
- Terminal spans flush their process journal. The driver runs a live aggregator every two seconds and performs a final flush at shutdown.
- Failed attempts, cancelled groups, service failures, and cleanup paths emit their own events, so failures remain visible in `profile/rollouts`.

## Known capability boundaries

- Actor timing is host elapsed time. It includes enqueue and synchronization as visible to Python, but it is not a CUDA kernel or NCCL operation breakdown.
- `rank_scope: all` reports host timing for all ranks; kernel-level rank skew still requires the scheduled PyTorch trace.
- SGLang queue, decode, and prefix-cache values are emitted only when the engine returns them in request metadata. Missing values are recorded as capability events rather than approximated as zero.
- Harbor v0.23.0 does not emit an `environment-end` hook. The final environment duration is closed from the terminal trial result.
- Exact tool execution duration is not available from the current Gateway trace contract. Tool calls are counted, but durations are not guessed.
- GPU resource samples are node-level when collected through `nvidia-smi`; they include GPUs visible to the node, not only the actor's assigned device.
- CUDA peak memory in `resource.actor` is cumulative for the process rather than reset per rollout.

No live GPU/SGLang training run was available during development. Validation covered the event contract, aggregation, actor installation, driver loop, trace lifecycle, config propagation, failure handling, Web API, and the existing CPU test suite. A production GPU run should confirm trace file size and capture overhead for the selected rollout windows.

## Implementation map

- `harborrl/profiling/config.py`: validation, defaults, nested overrides, and environment serialization.
- `harborrl/profiling/events.py`: process-local journals, `Span`, context propagation, decorators, and flush behavior.
- `harborrl/profiling/metrics.py`: bounded sparse distributions.
- `harborrl/profiling/aggregate.py`: incremental aggregation, atomic output, live summary thread.
- `harborrl/profiling/cli.py`: `inspect`, `watch`, and `export`.
- `harborrl/profiling/resources.py`: CPU, disk, RSS, and optional GPU sampling.
- `harborrl/profiling/sinks.py`: Slime metric/timer mirror while preserving upstream W&B and TensorBoard sinks.
- `harborrl/profiling/inference.py`: SGLang metadata, `Sample.trace`, token counts, and missing-capability reporting.
- `harborrl/profiling/detailed.py`: scheduled PyTorch, SGLang, and memory captures.
- `harborrl/profiling/harbor.py`: Harbor v0.23.0 hook and result timing normalization.
- `harborrl/backends/slime_v032/profile_actor.py`: Ray actor mixin and training-boundary instrumentation.
- `harborrl/platform/profile_train.py`: profile-enabled synchronous training loop and launcher entrypoint.
