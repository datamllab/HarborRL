# Diagnose GPU utilization in native training

[简体中文](zh/gpu-utilization.md) · [Guide index](README.md)

Start with one rollout and its [profiling journal](profiling-completeness.md). Identify the longest driver stage before tuning concurrency. The trajectory stays active while it waits for tools, verification or the environment, and at that moment there may be no inference request in flight. An in-flight request only means the backend call has not completed; it can include queuing or transport, and does not mean a GPU kernel is executing. Only a device observation can attribute GPU activity.

## Follow the wait

1. Compare rollout wall time with environment setup, agent turns, verification, cleanup and training. Use overlapping worker spans to locate stragglers. Adding their durations gives worker time and can exceed the stage wall time.
2. During generation, align scheduler receipt, forward start, prefill completion and first/last token with sampled batch size and queue depth on the same engine. A waiting queue alongside a busy serving process warrants a different investigation from an empty queue during environment setup.
3. Compare `busy_process_sec` with `covered_process_sec` for one host, role and physical device. Overlapping PIDs accumulate process-seconds. Keep node-wide GPU load separate. A first sample, a long gap or an invisible PID gives no covered interval. Only an observed idle interval supports zero activity.

## Test one change

Hold task order, policy, token and turn budgets fixed. Change a single factor such as worker concurrency, then compare the same stage, admitted training tokens and sampling coverage. Keep rejected groups in the timeline. Confirmed generation rejections report the field and reason to the coordinator. Time that notification separately from replacement and cleanup. The notice identifies the attempt, response and reason code. A rejected output stays in diagnostic evidence and cannot become a training sample or transport retry, even if evidence writing fails. Partial groups remain ineligible for training.
