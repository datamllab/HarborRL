"""SGLang 0.5.15 scheduler hooks. Imported through its general-plugin entry point."""
import os
import time

from .config import environment
from .events import emit_event, scope
from .resources import start_process_sampler


def token_ready(result, req, *args, **kwargs):
    # Called after the scheduler has appended real output IDs and checked its stop condition.
    if not req.output_ids:
        return
    stats = req.time_stats
    if len(req.output_ids) == 1 and not getattr(stats, "harborrl_first", None):
        stats.harborrl_first = time.perf_counter()
    if req.finished():
        stats.harborrl_last = getattr(stats, "harborrl_first", None) if len(req.output_ids) == 1 else time.perf_counter()


def pack_timing(state, stats):
    # Non-streaming output travels via the existing time_stats pickle. The epoch
    # conversion is made on the producing scheduler, before cross-process transport.
    if not state or "diff_realtime_monotonic" not in state:
        return
    if getattr(stats, "harborrl_timing", None):
        state["harborrl_timing"] = stats.harborrl_timing
        return
    values = {"request_start": stats.scheduler_recv_time, "prefill_done": stats.prefill_finished_time,
              "first_token": getattr(stats, "harborrl_first", None), "last_token": getattr(stats, "harborrl_last", None),
              "forward_start": stats.forward_entry_time}
    state["harborrl_timing"] = {key: value + state["diff_realtime_monotonic"] for key, value in values.items() if value and value > 0}


def unpack_timing(meta, stats):
    values = getattr(stats, "harborrl_timing", None)
    if values:
        meta["harborrl_scheduler_timing"] = values


def scheduler_ready(result, scheduler, *args, **kwargs):
    rank = getattr(scheduler.ps, "tp_rank", None)
    scheduler._harborrl_interval = environment()["engine_sampler"]["interval_sec"]
    scheduler._harborrl_next = 0.0
    with scope(role="serving", rank=rank):
        start_process_sampler()
        if not scheduler._harborrl_interval:
            emit_event("engine.capability", attributes={"capability": "queue_snapshot", "missing_reason": "sampling_disabled"})


def scheduled(batch, scheduler):
    interval = scheduler._harborrl_interval
    if not interval:
        return
    now = time.perf_counter()
    if now < scheduler._harborrl_next:
        return
    scheduler._harborrl_next = now + interval
    # These are this scheduler's normal waiting queue and decode running batch.
    # A None batch is an observed idle scheduling decision.
    with scope(role="serving", rank=getattr(scheduler.ps, "tp_rank", None)):
        attrs = {"scheduled_batch_size": len(batch.reqs) if batch is not None else 0}
        running = getattr(scheduler, "running_batch", None)
        waiting = getattr(scheduler, "waiting_queue", None)
        if running is not None:
            attrs["running_sequences"] = len(running.reqs)
        if waiting is not None:
            attrs["waiting_sequences"] = attrs["queue_depth"] = len(waiting)
        if len(attrs) < 4:
            attrs["missing_reason"] = "scheduler_queue_field_not_exposed"
        emit_event("engine.scheduler", attributes=attrs)


def register():
    if not os.environ.get("RUN_DIR") or environment()["mode"] == "off":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    scheduler = "sglang.srt.managers.scheduler.Scheduler."
    stats = "sglang.srt.observability.req_time_stats.SchedulerReqTimeStats."
    for name, callback in ((scheduler + "__init__", scheduler_ready), (scheduler + "get_next_batch_to_run", scheduled),
                           ("sglang.srt.managers.schedule_batch.Req.update_finish_state", token_ready),
                           (stats + "__getstate__", pack_timing), (stats + "convert_to_output_meta_info", unpack_timing)):
        HookRegistry.register(name, callback, HookType.AFTER)
