# Profile runs and check log probabilities

[简体中文](zh/profiling-completeness.md) · [Guide index](README.md)

Native and math configurations default to `profiling.mode: metrics`. Process-local JSONL journals capture host-side spans without requiring a GPU trace for every iteration. `off` disables the writers. Use `detailed` for selected zero-based rollout IDs when a stage needs closer inspection.

## Inspecting a run

```bash
harborrl profile watch "$RUN_DIR" --once
harborrl profile inspect "$RUN_DIR"
harborrl profile export "$RUN_DIR" --format csv --output "$CSV"
```

Watch shows the latest processed scheduler sample and count. Offline inspect rebuilds the full sampled timeline from `events/` in a run or extracted profile directory. Follow the driver from rollout through training, weight sync and checkpoint. A completed save call measures the driver boundary. Asynchronous storage needs its own durability evidence.

## Diagnosing cold starts

Use `startup.models` for the driver total. Its children time placement, tracking, rollout manager creation, training model creation, initial weight sync and any requested weight loading, comparison or KV loading. `startup.models.initial_weight_sync` includes the wait for actor-side `training.weight_sync` and any consistency checks inside the call. Adding those intervals together would count overlapping work twice.

In a Hub worker journal, match `rollout.hub.*` and `rollout.attempt` to the same `rollout.hub_attempt` via `parent_span_id`. Subtract the parent's begin `monotonic_time` from the attempt's begin time. The parent also covers execution and cleanup, so its full duration overstates this gap. The children separate imports, tokenizer loading, fingerprint computation and checks, backend setup, gateway startup and attempt preparation. Leave any remaining gap unattributed. `first_in_process` marks the first Hub entry per worker process, including failed or synthetic requests. It does not guarantee cold imports or a cold filesystem cache.

## Timing semantics

Use driver spans for stage wall time. Scheduler TTFT starts at request receipt, prefill spans forward start to prefill completion, and decode spans first to last accepted token. End-to-end throughput includes queueing. Missing or unordered timestamps leave the affected metric absent.

Install HarborRL in the SGLang environment and include `harborrl_profile` if selecting plugins with `SGLANG_PLUGINS`. Set `engine_sampler.interval_sec` under `profiling` to sample scheduler decisions (zero disables sampling). Read queue and running batch by shard, PID and rank. Shards may overlap. Install `nvidia-ml-py` in each sampler environment. PID-filtered NVML samples integrate consecutive device timestamps at most two seconds apart. `resource_sampler.interval_sec` controls cadence (zero disables it).

Check `continuous.missing`, dropped events and clock calibration before comparing hosts. Without fresh calibration, use local monotonic order.

<a id="gpu-waits"></a>

## Locate GPU waits on the critical path

The trajectory stays active while it waits for tools, verification or the environment, and at that moment there may be no inference request in flight. An in-flight request only means the backend call has not completed; it can include queuing or transport, and does not mean a GPU kernel is executing. Only a device observation can attribute GPU activity.

1. Compare rollout wall time with environment setup, agent turns, verification, cleanup and training. Use overlapping worker spans to locate stragglers. Adding their durations gives worker time and can exceed the stage wall time.
2. During generation, align scheduler receipt, forward start, prefill completion and first/last token with sampled batch size and queue depth on the same engine. A waiting queue alongside a busy serving process warrants a different investigation from an empty queue during environment setup.
3. Compare `busy_process_sec` with `covered_process_sec` for one host, role and physical device. Overlapping PIDs accumulate process-seconds. Keep node-wide GPU load separate. A first sample, a long gap or an invisible PID gives no covered interval. Only an observed idle interval supports zero activity.

### Test one change

Hold task order, policy, token and turn budgets fixed. Change a single factor such as worker concurrency, then compare the same stage, admitted training tokens and sampling coverage. Keep rejected groups in the timeline. Confirmed generation rejections report the field and reason to the coordinator. Time that notification separately from replacement and cleanup. The notice identifies the attempt, response and reason code. A rejected output stays in diagnostic evidence and cannot become a training sample or transport retry, even if evidence writing fails. Partial groups remain ineligible for training.

## Detailed traces

Select rollout IDs in `profiling.trace.rollouts` and enable `trace.pytorch` or `trace.sglang` under `profiling`. Use `memory.snapshot_rollouts` for selected memory snapshots. Bounded writers can drop events under pressure. Capture and flush errors are diagnostic and preserve the original training exception.

<a id="logprob-consistency"></a>

## Check training and inference log probabilities

Compare the same response tokens at identical prefixes before the optimizer update. Compare observed behavior `q` with the frozen trainer `p0` for backend drift, and the current trainer with `p0` for optimization drift. These sampled-token measurements leave the native loss unchanged.

`consistency.mode` defaults to `off`. Use `--set consistency.mode=audit` on native runs to record numerical violations. `enforce` requires an explicit `max_abs_delta` and rejects out-of-bounds data before admission. Calibrate on the intended precision, model, kernels and parallel layout. Invalid or missing structural evidence rejects in both modes.

### Native Megatron / SGLang

Use dense models, synchronous full NCCL sync, PP=CP=1, TP/DP as needed, temperature and top-p of 1 and disabled top-k. Critic, old-actor queues, MoE, release-train and routing replay are unsupported. After every weight sync, including the last, each engine must pass the same fixed-token probe for that policy version. Real rollout batches additionally bind tokens, masks, policy, tokenizer, template and requested sampling digest.

The parser text must match the visible decoding of all generation IDs. Only the exact terminal stop declared by the request and reported matched by SGLang may be omitted. Inspect per-batch and sync reports in `consistency/`. The [math backend](math-distill.md) teacher-forces a frozen batch before backward and retains its own `training.behavior_tolerance` gate.
