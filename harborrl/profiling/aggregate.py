"""Incrementally materialize live summaries from independent process journals."""
import json
import logging
import math
import os
import tempfile
import threading
from collections import defaultdict
from pathlib import Path

from .activity import RolloutActivity
from .continuous import ContinuousSummary
from .events import READABLE_SCHEMAS
from .metrics import Distribution


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".profile-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def union_seconds(intervals):
    total, end = 0.0, None
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


class RolloutSummary:
    def __init__(self, rollout_id):
        self.rollout_id = rollout_id
        self.activity = RolloutActivity()
        self.stages = defaultdict(Distribution)
        self.metrics = defaultdict(Distribution)
        self.ranks = defaultdict(Distribution)
        self.failed = 0
        self.open_spans = {}
        self.iteration = None
        self.intervals = []
        self.receipts = set()
        self.capabilities = {}
        self.turns = []
        self.checkpoint = None
        self.tools = {}
        self.throughput_flags = 0

    def add(self, event):
        if not self.activity.add(event):
            return
        state, stage = event["state"], event["stage"]
        span_id = event.get("span_id")
        if state == "begin" and 'finish' not in self.activity.spans.get(stage, {}).get(span_id, {}):
            self.open_spans[span_id] = stage
        if state in ("end", "error"):
            self.open_spans.pop(span_id, None)
        duration = event.get("duration_sec")
        if duration is not None:
            self.stages[stage].add(duration)
            rank = event["process"].get("rank")
            if rank is not None:
                self.ranks[f"{stage}/rank-{rank}"].add(duration)
        self.failed += state == "error"
        for name, value in event.get("attributes", {}).items():
            if type(value) in (int, float):
                self.metrics[f"{stage}/{name}"].add(value)
        attributes = event.get('attributes', {})
        if stage == "inference.turn_tokens":
            self.turns.append({**event["context"], **attributes})
        if stage == "inference.metrics" and attributes.get("decode_throughput_suspect"):
            self.throughput_flags += 1
        if stage == "iteration.checkpoint":
            self.checkpoint = {**attributes, "status": {"end": "completed", "error": "failed"}.get(state, attributes.get("status", state))}
        if stage in ("harbor.tool_call", "harbor.tool_result") and span_id:
            tool = self.tools.setdefault(span_id, {})
            if stage == "harbor.tool_call" or "start_unix_sec" not in tool:
                tool.update({**attributes, "state": state, "duration_sec": duration})
            elif duration is not None:
                tool["reported_duration_sec"] = duration
        if 'missing_reason' in attributes or attributes.get('status') == 'unavailable':
            self.capabilities[stage + '/' + attributes.get('capability', 'coverage')] = attributes
        if stage == "iteration" and state in ("end", "error"):
            self.iteration = event
        if stage.startswith("iteration.") and state in ("end", "error"):
            self.intervals.append((event["process"]["session"], event.get("parent_span_id"),
                                   event["start_monotonic"], event["monotonic_time"]))
        if stage == "rollout.attempt" and state in ("end", "error"):
            self.receipts.add(event["context"].get("attempt_id"))

    def summary(self, references=None, loss=()):
        wall = self.iteration["duration_sec"] if self.iteration else None
        accounted = None
        if self.iteration:
            root = self.iteration
            intervals = [(max(start, root["start_monotonic"]), min(stop, root["monotonic_time"]))
                         for session, parent, start, stop in self.intervals
                         if session == root["process"]["session"] and parent == root["span_id"]]
            accounted = union_seconds(intervals)
        required = ("rollout.total", "rollout.data_fetch", "rollout.generation", "training.total",
                    "iteration.weight_sync", "iteration.checkpoint", "inference.request")
        tokens = self.metrics.get('inference.metrics/output_token_count')
        accepted = self.metrics.get('rollout.metrics/native_response_tokens') or self.metrics.get('rollout.metrics/math_response_tokens')
        return {"schema_version": "harborrl-profile-rollout-v2", "rollout_id": self.rollout_id,
                "status": ("failed" if self.iteration["state"] == "error" else "completed") if self.iteration else "running",
                "inference_activity": self.activity.summary(references or {}, loss, self.metrics),
                "wall_sec": wall, "accounted_wall_sec": accounted,
                "unattributed_sec": max(0, wall - accounted) if wall is not None else None,
                "failed_spans": self.failed, "attempt_count": len(self.receipts),
                "open_spans": list(self.open_spans.values()),
                "stages": {key: value.summary() for key, value in self.stages.items()},
                "metrics": {key: value.summary() for key, value in self.metrics.items()},
                "ranks": {key: value.summary() for key, value in self.ranks.items()},
                "capabilities": self.capabilities, "turn_tokens": self.turns, "tool_calls": self.tools,
                "suspect_decode_throughput_count": self.throughput_flags, "checkpoint": self.checkpoint,
                "generated_tokens_per_sec": tokens.total / wall if tokens and wall else None,
                "accepted_tokens_per_sec": accepted.total / wall if accepted and wall else None,
                "missing": {key: "not_observed_or_not_scheduled" for key in required if key not in self.stages
                            and not (key == "iteration.checkpoint" and self.checkpoint)},
                "duration_semantics": "stage sums are worker time; only driver child interval union accounts wall time"}


class Aggregator:
    def __init__(self, root, *, full_timeline=True):
        self.continuous = ContinuousSummary(full_timeline)
        self.full_timeline = full_timeline
        self.root = Path(root)
        self.profile_dir = self.root if (self.root / "events").is_dir() and not (self.root / "profile").is_dir() else self.root / "profile"
        self.offsets = {}
        self.rollouts = {}
        self.invalid = 0
        self.events = 0
        self.dropped = {}
        self.loss = set()
        self.unscoped_requests = False
        self.general = defaultdict(Distribution)
        self.resources = defaultdict(Distribution)
        self.dirty = set()
        self.lock = threading.RLock()

    def scan(self):
        partial = False
        for path in sorted((self.profile_dir / "events").glob("*.jsonl")):
            offset = self.offsets.get(path, 0)
            if path.stat().st_size < offset:
                self.invalid += 1
                continue
            with path.open("rb") as stream:
                stream.seek(offset)
                while True:
                    line = stream.readline()
                    if not line or not line.endswith(b"\n"):
                        partial |= bool(line)
                        break
                    self.offsets[path] = stream.tell()
                    try:
                        event = json.loads(line)
                        if (event["schema_version"] not in READABLE_SCHEMAS or not isinstance(event["context"], dict)
                                or event["state"] not in ("begin", "end", "sample", "error")
                                or not isinstance(event["process"]["session"], str)):
                            raise ValueError("invalid event")
                        duration = event.get("duration_sec")
                        if duration is not None and (type(duration) not in (float, int)
                                                    or not math.isfinite(duration) or duration < 0):
                            raise ValueError("invalid duration")
                        dropped = event.get('writer_dropped_events', 0)
                        if (type(dropped) is not int or dropped < 0 or not isinstance(event['stage'], str)
                                or not isinstance(event.get('attributes', {}), dict)
                                or not isinstance(event['process'].get('worker', ''), str)):
                            raise ValueError('invalid event metadata')
                        self.continuous.add(event)
                        if event['stage'] == 'clock.reference':
                            self.dirty.update(self.rollouts)
                        self.events += 1
                        session = event['process']['session']
                        self.dropped[session] = max(self.dropped.get(session, 0), dropped)
                        rollout_id = event["context"].get("rollout_id")
                        if rollout_id is not None:
                            if type(rollout_id) is not int or rollout_id < 0:
                                raise ValueError("invalid rollout ID")
                            if rollout_id not in self.rollouts:
                                self.rollouts[rollout_id] = RolloutSummary(rollout_id)
                            self.rollouts[rollout_id].add(event)
                            self.dirty.add(rollout_id)
                        else:
                            if event['stage'] == 'inference.request':
                                self.unscoped_requests = True
                            if duration is not None:
                                self.general[event["stage"]].add(duration)
                        if event['stage'].startswith('resource.'):
                            for name, value in event.get('attributes', {}).items():
                                if type(value) in (int, float):
                                    self.resources[event['stage'] + '/' + name].add(value)
                    except (ValueError, TypeError, KeyError, OverflowError):
                        self.invalid += 1
        loss = {name for name, found in (('partial_record', partial), ('invalid_events', self.invalid),
                ('dropped_events', any(self.dropped.values())), ('unscoped_requests', self.unscoped_requests)) if found}
        if loss != self.loss:
            self.loss = loss
            self.dirty.update(self.rollouts)
        return self.summary()

    def summary(self):
        references = self.continuous.references()
        return {"schema_version": "harborrl-profile-summary-v2", "continuous": self.continuous.summary(self.full_timeline, references),
                "event_count": self.events,
                "invalid_events": self.invalid, "dropped_events": sum(self.dropped.values()),
                "rollouts": [self.rollouts[key].summary(references, self.loss) for key in sorted(self.rollouts)],
                "startup": {key: value.summary() for key, value in self.general.items()},
                "resources": {key: value.summary() for key, value in self.resources.items()}}

    def publish(self):
        result = self.scan()
        for rollout in result["rollouts"]:
            if rollout['rollout_id'] in self.dirty:
                atomic_json(self.profile_dir / "rollouts" / f"{rollout['rollout_id']:06d}.json", rollout)
        self.dirty.clear()
        atomic_json(self.profile_dir / "summary.json", result)
        atomic_json(self.profile_dir / "index.json", {
            **{key: value for key, value in result.items() if key != "rollouts"},
            "rollouts": [{key: row[key] for key in ("rollout_id", "status", "wall_sec", "failed_spans")}
                         for row in result["rollouts"]]})
        return result


class LiveAggregator:
    def __init__(self, root, interval=2):
        self.aggregator = Aggregator(root, full_timeline=False)
        self.interval = interval
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="harborrl-profile-summary")

    def _publish(self):
        try:
            with self.aggregator.lock:
                self.aggregator.publish()
        except Exception as exc:
            logging.getLogger(__name__).warning("Profile summary unavailable (%s)", type(exc).__name__)

    def _run(self):
        while not self.stopped.wait(self.interval):
            self._publish()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exception):
        from .events import flush
        self.stopped.set()
        self.thread.join(timeout=5)
        flush()
        self._publish()
