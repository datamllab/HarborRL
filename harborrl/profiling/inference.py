"""Allowlisted serving measurements; unobserved device timings remain absent."""
import math

from .events import emit_event

PERF_FIELDS = ("e2e_latency", "queue_time", "decode_throughput", "cached_tokens", "prompt_tokens",
               "completion_tokens", "pd_prefill_bootstrap_queue_duration", "pd_prefill_bootstrap_duration",
               "pd_prefill_alloc_wait_duration", "pd_prefill_forward_duration", "pd_prefill_transfer_queue_duration",
               "pd_transfer_speed_gb_s", "pd_transfer_total_mb", "pd_prefill_retry_count",
               "pd_decode_prealloc_duration", "pd_decode_bootstrap_duration", "pd_decode_alloc_wait_duration",
               "pd_decode_transfer_duration", "pd_decode_forward_duration")


def request_metrics(meta, elapsed, prompt_tokens, response_tokens):
    result = {key: meta[key] for key in PERF_FIELDS if type(meta.get(key)) in (int, float)
              and math.isfinite(meta[key]) and meta[key] >= 0}
    result.update(client_e2e_sec=elapsed, input_token_count=prompt_tokens, output_token_count=response_tokens)
    emit_event("inference.metrics", attributes=result)
    missing = [key for key in ("queue_time", "decode_throughput") if key not in result]
    if missing:
        emit_event("inference.capability", attributes={"missing_reason": "backend_missing_" + "_".join(missing)})
    return result


def attach_sample(sample, metrics):
    if metrics:
        sample.trace = {"events": [{"type": "span_end", "name": "sglang_generate", "attrs": metrics}]}
        cache = getattr(sample, "prefix_cache_info", None)
        if cache is not None and "cached_tokens" in metrics:
            cache.cached_tokens = int(metrics["cached_tokens"])
            cache.total_prompt_tokens = int(metrics["input_token_count"])
