"""Allowlisted serving measurements; unobserved device timings remain absent."""
import hashlib
import math
import struct

from .events import current, emit_event

PERF_FIELDS = ("e2e_latency", "queue_time", "decode_throughput", "cached_tokens", "prompt_tokens",
               "completion_tokens", "pd_prefill_bootstrap_queue_duration", "pd_prefill_bootstrap_duration",
               "pd_prefill_alloc_wait_duration", "pd_prefill_forward_duration", "pd_prefill_transfer_queue_duration",
               "pd_transfer_speed_gb_s", "pd_transfer_total_mb", "pd_prefill_retry_count",
               "pd_decode_prealloc_duration", "pd_decode_bootstrap_duration", "pd_decode_alloc_wait_duration",
               "pd_decode_transfer_duration", "pd_decode_forward_duration")


def turn_tokens(inputs, outputs):
    if current()["settings"]["mode"] == "off":
        return
    attrs = {}
    for name, ids in (("input", inputs), ("output", outputs)):
        attrs[name + "_token_count"] = len(ids)
        try:
            encoded = struct.pack(f"<{len(ids)}Q", *ids)
        except (OverflowError, struct.error):
            attrs["missing_reason"] = "token_id_outside_uint64"
            continue
        attrs[name + "_sha256_16"] = hashlib.sha256(encoded).hexdigest()[:16]
        if ids:
            attrs[name + "_last_id"] = ids[-1]
    emit_event("inference.turn_tokens", attributes=attrs)


def request_metrics(meta, elapsed, prompt_tokens, response_tokens):
    result = {key: meta[key] for key in PERF_FIELDS if type(meta.get(key)) in (int, float)
              and math.isfinite(meta[key]) and meta[key] >= 0}
    result.update(client_e2e_sec=elapsed, input_token_count=prompt_tokens, output_token_count=response_tokens)
    if current()["settings"]["mode"] == "off":
        return result
    result.setdefault("completion_tokens", response_tokens)
    if elapsed > 0:
        result["wall_tokens_per_sec"] = result["completion_tokens"] / elapsed
    timing = meta.get("harborrl_scheduler_timing")
    stamps = {key: timing[key] for key in ("request_start", "forward_start", "prefill_done", "first_token", "last_token")
              if isinstance(timing, dict) and type(timing.get(key)) in (float, int)
              and math.isfinite(timing[key]) and timing[key] > 0}
    result.update({key + "_unix_sec": value for key, value in stamps.items()})
    if stamps:
        result["clock"] = "scheduler_realtime"
    received = meta.get("request_received_ts")
    if type(received) in (int, float) and math.isfinite(received) and received > 0:
        result["server_request_start_unix_sec"] = received
    if "prefill_done" not in stamps and type(meta.get("prefill_finished_time")) in (float, int):
        value = meta["prefill_finished_time"]
        if math.isfinite(value) and value > 0:
            result["prefill_done_unix_sec"] = value
    for key, start, stop in (("ttft_sec", "request_start", "first_token"),
                             ("prefill_sec", "forward_start", "prefill_done"),
                             ("decode_sec", "first_token", "last_token")):
        if start in stamps and stop in stamps and stamps[stop] >= stamps[start]:
            result[key] = stamps[stop] - stamps[start]
    if result.get("decode_sec", 0) > 0 and result["completion_tokens"] > 1:
        result["measured_decode_tokens_per_sec"] = (result["completion_tokens"] - 1) / result["decode_sec"]
    if "decode_throughput" in meta:
        raw = result.get("decode_throughput")
        measured = result.get("measured_decode_tokens_per_sec")
        result["decode_throughput_suspect"] = (raw is None or raw > 1e6 or result["completion_tokens"] <= 1
            or (measured is not None and not 0.5 * measured <= raw <= 2 * measured))
        result["unit"] = "tokens_per_second"
    emit_event("inference.metrics", attributes=result)
    for field in ("ttft_sec", "prefill_sec", "decode_sec", "queue_time", "decode_throughput"):
        if field not in result:
            emit_event("inference.capability", attributes={"capability": field, "missing_reason": "engine_field_absent_or_invalid"})
    if not isinstance(timing, dict):
        emit_event("engine.capability", attributes={"capability": "queue_snapshot", "missing_reason": "scheduler_plugin_not_confirmed"})
    return result


def attach_sample(sample, metrics):
    if metrics:
        sample.trace = {"events": [{"type": "span_end", "name": "sglang_generate", "attrs": metrics}]}
        cache = getattr(sample, "prefix_cache_info", None)
        if cache is not None and "cached_tokens" in metrics:
            cache.cached_tokens = int(metrics["cached_tokens"])
            cache.total_prompt_tokens = int(metrics["input_token_count"])
