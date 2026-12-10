# HarborRL continuous profiling

HarborRL profiling is a framework capability: once it is enabled in a training config, every rollout writes structured events, live per-rollout summaries, final run summaries, and optional diagnostic traces. It is not a one-off wrapper around a training command.

The implementation targets the current Slime v0.3.2 integration and Harbor v0.23.0 runtime. It extends HarborRL at its supported hook and actor-factory boundaries, rather than modifying the vendored upstream checkouts.

For measured rollout bottlenecks, workload denominators and follow-up experiments, see [GPU utilization in native agent training](gpu-utilization.md).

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
    interval_sec: 1
  engine_sampler:
    interval_sec: 1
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
  "schema_version": "harborrl-profile-event-v2",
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
- Harbor 0.23 lacks per-tool start/end hooks. The native harness audit reads a single identified tool result's explicit `toolUseResult.durationMs` when present. Each missing duration has a reason. Hook-capable harness events carry a hashed call ID and UTC boundaries.
- `resource.gpu` is node-wide. Actor, serving scheduler and gateway processes also read their own PID samples via NVML.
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


## Continuous measurements (schema v2)

Install HarborRL in the SGLang environment so its `sglang.srt.plugins` entry point is discoverable. If the deployment selects plugins with `SGLANG_PLUGINS`, include `harborrl_profile`. Install `nvidia-ml-py` in each sampling environment. Profiling off registers no engine hooks. In metrics mode the training driver enables SGLang metrics. The gateway continues using non-streaming generation.

| Observation | Source and interpretation |
| --- | --- |
| TTFT and decode | The SGLang scheduler returns its request-receive, forward-start, prefill-finish, first accepted output and final accepted output timestamps. `ttft_sec` starts at scheduler receipt. `prefill_sec` covers forward entry to prefill completion. `decode_sec` spans first to last token. These are host-side engine observations. Tokenizer receipt, when exposed, is separately labeled. With missing or unordered boundaries, the corresponding latency stays absent. |
| Request throughput | `completion_tokens / client_e2e_sec` includes waiting. Decode uses `(completion_tokens - 1) / decode_sec`. The raw engine rate is flagged for an invalid unit domain, at most one token, over one million tokens/s, or more than a factor of two from a measured decode rate. Look at the flag before interpreting an engine rate. |
| Scheduling | Each sampled scheduling decision records its actual batch size, current running decode batch and normal waiting queue length. `queue_depth` counts entries in that queue. Shard host, PID, rank and session identify each timeline. DP/TP ranks can report overlapping work. The interval controls downsampling and zero disables snapshots. Special-purpose queues and unsampled decisions have no inferred values. |
| GPU | Each process polls NVML independently of actor span rank selection. PID-filtered SM utilization is integrated over consecutive device timestamps at most two seconds apart. `busy_process_sec` and `covered_process_sec` add process-seconds within a host, role and physical NVML index. Two busy PIDs can overlap. A first observation or a gap contributes no covered interval. NVML/driver/PID-namespace visibility and sparsely reported samples limit coverage. The driver retains independent node-wide NVML or `nvidia-smi` load. Set `resource_sampler.interval_sec` to downsample or zero to disable. |
| Turn identity | Successful turns carry request/trajectory context, token counts, the first 16 hex digits of SHA-256 over little-endian unsigned 64-bit token IDs and each nonempty sequence's final ID. The profiling journal contains only these summaries. |
| Checkpoint | A completed iteration records the observed save call boundary or `not_scheduled` with the scheduler reason. A completed call describes the driver operation. Async storage durability requires storage-side evidence. |
| Clock | The first event per writer carries a bracketed monotonic/Unix anchor. Sampler threads query local `chronyc -n tracking` every 60 seconds. A normal leap status and signed offset permit conversion to the NTP reference. Root delay and dispersion describe its quality. Missing or stale calibration leaves `reference_unix_sec` null. Local observation time, host and monotonic order remain available. |

`harborrl profile inspect` accepts a run directory or an extracted profile directory containing `events/`. V1 and v2 journals can coexist. Offline inspect reconstructs the full queue timeline. Live summaries retain a single latest processed sample and the total count. Raw journals remain the source of per-request evidence. `continuous.missing` and the GPU/queue missing reasons record coverage limitations.

### Metrics budget from the heldout replay

Windows CPU simulation, 1,000 one-second intervals, one active actor PID/GPU, one active serving PID/GPU and one scheduler. NVML input and scheduling decisions were simulated. The test used the actual metrics producers, asynchronous writer, uncompressed JSONL and inspect command. Producer wall time includes enqueue, process CPU includes the writer, and flush is included in drained wall time.

| Source | Events per 1,000 s | JSONL bytes per 1,000 s | Producer wall ms | Process CPU ms | Drained wall ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actor GPU | 1,000 | 477,887 | 21.485 | 46.875 | 34.752 |
| Serving GPU | 1,000 | 479,871 | 20.471 | 31.250 | 34.530 |
| Scheduler | 1,000 | 495,881 | 21.866 | 46.875 | 35.700 |
| Total | 3,000 | 1,453,639 | 63.822 | 125.000 | 104.982 |

For this topology, sampling every 10 s projects approximately 0.145 MB per 1,000 s for these three event streams. Scale GPU rows by reporting process/device pairs and scheduler rows by scheduler count. Clock observations, missing capabilities, request/turn events, baseline driver sampling, real NVML calls and production inference cost are outside this estimate. Windows process CPU counters have coarse resolution. A hardware training slowdown was not measured.

The original held-out export yielded 20,182 valid events from eight rollouts. Process GPU coverage and queue snapshots were missing. An overlay of simulated v2 producer events reconstructed 250 actor and 750 serving busy process-seconds on device 0 and 1,000 scheduler samples, with zero additional drops or invalid events.
