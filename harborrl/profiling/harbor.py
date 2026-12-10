"""Harbor 0.23 lifecycle normalization without relying on nonexistent hooks."""
import hashlib
import math
import time

from .events import current, emit_event, scope


class TrialTimings:
    def __init__(self):
        self.started = {}
        self.published = set()
        self.tools = {}

    def tool_hook(self, event):
        name = event.event.value.lower().replace("-", "_")
        if name not in ("tool_call_start", "tool_call_end"):
            return
        call_id = getattr(event, "tool_call_id", None)
        if not isinstance(call_id, str) or not call_id:
            emit_event("harbor.capability", attributes={"capability": "tool_call", "missing_reason": "tool_call_id_not_exposed"})
            return
        span = hashlib.sha256(call_id.encode()).hexdigest()[:32]
        stamp = event.timestamp.timestamp()
        if name == "tool_call_start":
            self.tools[span] = stamp
            emit_event("harbor.tool_call", "begin", span_id=span, attributes={"start_unix_sec": stamp})
        else:
            start = self.tools.pop(span, None)
            attrs = {"end_unix_sec": stamp}
            duration = None
            if start is not None and stamp >= start:
                duration = stamp - start
                attrs["start_unix_sec"] = start
            else:
                attrs["missing_reason"] = "tool_start_missing_or_clock_reversed"
            emit_event("harbor.tool_call", "end", span_id=span, duration_sec=duration, attributes=attrs)

    def event(self, name):
        name = name.lower().replace('-', '_')
        now = time.perf_counter()
        transitions = {'agent_start': 'environment_and_setup', 'agent_end': 'agent',
                       'end': 'verification_and_cleanup', 'cancel': 'verification_and_cleanup'}
        stage = transitions.get(name)
        if stage in self.started:
            self._end(stage, now, 'error' if name == 'cancel' else 'end')
        stages = {'environment_start': 'environment_and_setup', 'agent_start': 'agent',
                  'verification_start': 'verification_and_cleanup'}
        if name in stages:
            self.started[stages[name]] = now
        emit_event('harbor.lifecycle', attributes={'event': name})

    def result(self, result):
        for name in ('environment_setup', 'agent_setup', 'agent_execution', 'verifier'):
            timing = getattr(result, name, None)
            start, stop = getattr(timing, 'started_at', None), getattr(timing, 'finished_at', None)
            if start is not None and stop is not None and name not in self.published:
                self.published.add(name)
                emit_event('harbor.result.' + name, 'end', duration_sec=(stop - start).total_seconds(),
                           attributes={'clock': 'harbor_wall_clock'})

    def _end(self, stage, now, state):
        emit_event('harbor.' + stage, state, duration_sec=now - self.started.pop(stage),
                   attributes={'status': 'complete' if state == 'end' else 'incomplete'})

    def close(self):
        for stage in list(self.started):
            self._end(stage, time.perf_counter(), 'error')


def native_tool_result(event, blocks, attempt_id):
    """Claude session audit already decoded this line. Only trust tool-reported duration."""
    if current()["settings"]["mode"] == "off":
        return
    results = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
    metadata = event.get("toolUseResult")
    duration = metadata.get("durationMs") if isinstance(metadata, dict) and len(results) == 1 else None
    for block in results:
        call_id = block.get("tool_use_id")
        if not isinstance(call_id, str):
            continue
        span = hashlib.sha256(call_id.encode()).hexdigest()[:32]
        with scope(attempt_id=attempt_id):
            if type(duration) in (int, float) and math.isfinite(duration) and duration >= 0:
                emit_event("harbor.tool_result", span_id=span, duration_sec=duration / 1000,
                           attributes={"clock": "harness_duration_ms", "missing_reason": "tool_boundaries_not_exposed"})
            else:
                emit_event("harbor.tool_result", span_id=span, attributes={"missing_reason": "tool_execution_duration_not_exposed"})
