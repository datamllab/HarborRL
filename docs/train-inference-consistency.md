# Check train and inference log probabilities

[简体中文](zh/train-inference-consistency.md) · [Guide index](README.md)

Compare the same response tokens at identical prefixes before the optimizer update. Compare observed behavior `q` with the frozen trainer `p0` for backend drift, and the current trainer with `p0` for optimization drift. These sampled-token measurements leave the native loss unchanged.

## Configuration

`consistency.mode` defaults to `off`. Use `--set consistency.mode=audit` on native runs to record numerical violations. `enforce` requires an explicit `max_abs_delta` and rejects out-of-bounds data before admission. Calibrate on the intended precision, model, kernels and parallel layout. Invalid or missing structural evidence rejects in both modes.

## Native Megatron / SGLang

Use dense models, synchronous full NCCL sync, PP=CP=1, TP/DP as needed, temperature and top-p of 1 and disabled top-k. Critic, old-actor queues, MoE, release-train and routing replay are unsupported. Every engine must pass the same fixed-token probe at each sync, including the final one. Real rollout batches additionally bind tokens, masks, policy, tokenizer, template and requested sampling digest.

The parser text must match the visible decoding of all generation IDs. Only the exact terminal stop declared by the request and reported matched by SGLang may be omitted. Inspect per-batch and sync reports in `consistency/`. The [math backend](math-distill.md) teacher-forces a frozen batch before backward and retains its own `training.behavior_tolerance` gate.
