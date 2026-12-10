# Trace training and rollout stages

[简体中文](zh/profiling-completeness.md) · [Guide index](README.md)

Native and math configurations default to `profiling.mode: metrics`. Process-local JSONL journals capture host-side spans without requiring a GPU trace for every iteration. `off` disables the writers. Use `detailed` for selected zero-based rollout IDs when a stage needs closer inspection.

## Inspecting a run

```bash
harborrl profile watch "$RUN_DIR" --once
harborrl profile inspect "$RUN_DIR"
harborrl profile export "$RUN_DIR" --format csv --output "$CSV"
```

Watch shows the latest processed scheduler sample and count. Offline inspect rebuilds the full sampled timeline from `events/` in a run or extracted profile directory. Follow the driver from rollout through training, weight sync and checkpoint. A completed save call measures the driver boundary. Asynchronous storage needs its own durability evidence.

## Timing semantics

Use driver spans for stage wall time. Concurrent worker durations can overlap. In-flight counts include waiting. Scheduler TTFT starts at request receipt, prefill spans forward start to prefill completion, and decode spans first to last accepted token. End-to-end throughput includes queueing. Missing or unordered timestamps leave the affected metric absent.

Install HarborRL in the SGLang environment and include `harborrl_profile` if selecting plugins with `SGLANG_PLUGINS`. Set `engine_sampler.interval_sec` under `profiling` to sample scheduler decisions (zero disables sampling). Read queue and running batch by shard, PID and rank. Shards may overlap. Install `nvidia-ml-py` in each sampler environment. PID-filtered NVML samples integrate consecutive device timestamps at most two seconds apart. `resource_sampler.interval_sec` controls cadence (zero disables it).

Check `continuous.missing`, dropped events and clock calibration before comparing hosts. Without fresh calibration, use local monotonic order. Missing coverage is distinct from observed zero. Use [GPU diagnosis](gpu-utilization.md) to narrow the cause before changing a setting.

## Detailed traces

Select rollout IDs in `profiling.trace.rollouts` and enable `trace.pytorch` or `trace.sglang` under `profiling`. Use `memory.snapshot_rollouts` for selected memory snapshots. Bounded writers can drop events under pressure. Capture and flush errors are diagnostic and preserve the original training exception.
