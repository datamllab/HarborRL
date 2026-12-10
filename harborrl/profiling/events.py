"""Bounded asynchronous diagnostic writes, isolated from training evidence."""
import atexit
import contextvars
import functools
import inspect
import json
import logging
import math
import os
import queue
import re
import socket
import threading
import time
import sys
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .config import environment, validate

SCHEMA = "harborrl-profile-event-v2"
READABLE_SCHEMAS = {SCHEMA, "harborrl-profile-event-v1"}
_CONTEXT = contextvars.ContextVar("harborrl_profile_context", default={})
_WRITERS = {}
_LOCK = threading.RLock()
_IDENTITY_KEYS = {"run_id", "rollout_id", "generation", "batch_id", "group_id", "slot_id",
                  "attempt_id", "trajectory_id", "request_id", "response_id", "policy_version", "step_id"}
_TEXT_KEYS = {"status", "error_type", "missing_reason", "event", "capability", "artifact", "clock", "reason", "unit"}


def safe_attributes(values):
    result = {}
    for key, value in (values or {}).items():
        if not isinstance(key, str):
            continue
        if key in ("input_sha256_16", "output_sha256_16") and isinstance(value, str) and re.fullmatch(r"[a-f0-9]{16}", value):
            result[key] = value
            continue
        if any(word in key.lower() for word in ("credential", "password", "secret", "prompt", "response_text", "url")):
            continue
        if type(value) is bool or (type(value) in (float, int) and math.isfinite(value)):
            result[key] = value
        elif key in _TEXT_KEYS and isinstance(value, str):
            result[key] = value[:256]
    return result


class EventWriter:
    def __init__(self, root, role="worker", rank=None, capacity=8192):
        self.root = Path(root)
        self.pid = os.getpid()
        self.session = uuid4().hex
        self.process = {"role": role, "rank": rank, "pid": self.pid,
                        "worker": socket.gethostname(), "session": self.session}
        label = re.sub(r"[^a-zA-Z0-9_-]", "_", role)
        self.path = self.root / "profile/events" / f"{label}-{rank}-{self.pid}-{self.session}.jsonl"
        self.queue = queue.Queue(capacity)
        self.dropped = 0
        self.failed = False
        self.closed = False
        self.thread = threading.Thread(target=self._write, name="harborrl-profile-writer", daemon=True)
        before = time.perf_counter()
        utc = time.time()
        after = time.perf_counter()
        self.clock_mapping = {"anchor_monotonic_sec": (before + after) / 2, "local_unix_sec": utc,
                              "read_uncertainty_sec": (after - before) / 2, "clock": "host_realtime"}
        self.thread.start()

    def submit(self, event):
        if self.closed or self.failed:
            self.dropped += 1
            return
        try:
            self.queue.put_nowait({**event, "process": self.process})
        except queue.Full:
            self.dropped += 1

    def _write(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                while True:
                    try:
                        item = self.queue.get(timeout=0.5)
                    except queue.Empty:
                        stream.flush()
                        continue
                    if item is None:
                        stream.flush()
                        return
                    if isinstance(item, threading.Event):
                        stream.flush()
                        item.set()
                    else:
                        if self.clock_mapping:
                            item["clock_mapping"] = self.clock_mapping
                            self.clock_mapping = None
                        item["writer_dropped_events"] = self.dropped
                        stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
        except Exception as exc:
            self.failed = True
            logging.getLogger(__name__).warning("Profiling writer unavailable (%s)", type(exc).__name__)

    def flush(self, timeout=2):
        if self.failed or self.closed:
            return False
        barrier = threading.Event()
        try:
            self.queue.put(barrier, timeout=timeout)
        except queue.Full:
            return False
        return barrier.wait(timeout)

    def close(self):
        if self.closed or self.pid != os.getpid():
            return
        self.flush()
        self.closed = True
        try:
            self.queue.put(None, timeout=1)
            self.thread.join(timeout=2)
        except queue.Full:
            pass


def current():
    value = dict(_CONTEXT.get())
    value.setdefault("root", os.environ.get("RUN_DIR"))
    value.setdefault("role", os.environ.get("HARBORRL_PROFILE_ROLE", "worker"))
    value.setdefault("rank", int(os.environ.get("RANK", "0")) if "RANK" in os.environ else None)
    if "settings" not in value:
        value["settings"] = environment()
    return value


def writer():
    try:
        context = current()
        if not context["root"] or context["settings"]["mode"] == "off" or context.get("disabled"):
            return None
        key = (str(context["root"]), context["role"], context["rank"], os.getpid())
        with _LOCK:
            if key not in _WRITERS:
                _WRITERS[key] = EventWriter(*key[:3])
            return _WRITERS[key]
    except Exception as exc:
        logging.getLogger(__name__).warning("Profiling unavailable (%s)", type(exc).__name__)
        return None


@contextmanager
def scope(root=None, settings=None, role=None, identity=None, **context):
    value = {**_CONTEXT.get(), **context}
    if identity is not None:
        if hasattr(identity, "to_dict"):
            identity = identity.to_dict()
        elif not isinstance(identity, dict) and hasattr(identity, "__dict__"):
            identity = vars(identity)
        value.update({key: item for key, item in identity.items() if key in _IDENTITY_KEYS})
        match = re.match(r"rollout-(\d+)", str(identity.get("batch_id", "")))
        if match:
            value["rollout_id"] = int(match[1])
    if root is not None:
        value["root"] = str(root)
    if settings is not None:
        value["settings"] = validate(settings)
    if role is not None:
        value["role"] = role
    token = _CONTEXT.set(value)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def emit_event(stage, state="sample", *, duration_sec=None, attributes=None, **fields):
    target = writer()
    if target is None:
        return
    if duration_sec is not None and (type(duration_sec) not in (int, float)
                                    or not math.isfinite(duration_sec) or duration_sec < 0):
        return
    context = _CONTEXT.get()
    target.submit({"schema_version": SCHEMA, "event_id": uuid4().hex,
                   "time_utc": datetime.now(timezone.utc).isoformat(),
                   "monotonic_time": time.perf_counter(),
                   "context": {key: value for key, value in context.items() if key in _IDENTITY_KEYS},
                   "stage": stage, "state": state, "duration_sec": duration_sec,
                   "attributes": safe_attributes(attributes), **fields})


class Span:
    def __init__(self, stage, **attributes):
        self.stage, self.attributes = stage, attributes
        self.span_id = uuid4().hex

    def __enter__(self):
        self.start = time.perf_counter()
        self.parent = _CONTEXT.get().get("span_id")
        emit_event(self.stage, "begin", span_id=self.span_id, parent_span_id=self.parent,
                   attributes=self.attributes)
        self.token = _CONTEXT.set({**_CONTEXT.get(), "span_id": self.span_id})
        self.record_function = None
        if _CONTEXT.get().get('record_functions'):
            try:
                self.record_function = sys.modules['torch'].profiler.record_function(self.stage)
                self.record_function.__enter__()
            except Exception:
                self.record_function = None
        return self

    def __exit__(self, kind, error, traceback):
        if self.record_function is not None:
            try:
                self.record_function.__exit__(kind, error, traceback)
            except Exception:
                pass
        self.duration = time.perf_counter() - self.start
        emit_event(self.stage, "error" if kind else "end", duration_sec=self.duration,
                   span_id=self.span_id, parent_span_id=self.parent, start_monotonic=self.start,
                   attributes={**self.attributes, **({"error_type": kind.__name__} if kind else {})})
        _CONTEXT.reset(self.token)
        if self.stage in ('iteration', 'rollout.total', 'rollout.runner', 'rollout.attempt',
                          'training.total', 'training.weight_sync', 'training.checkpoint'):
            target = writer()
            if target is not None:
                target.flush()
        return False


def profiled(stage):
    def decorate(function):
        signature = inspect.signature(function)

        @contextmanager
        def context(args, kwargs):
            bound = signature.bind(*args, **kwargs).arguments
            ids = {key: bound[key] for key in ("rollout_id", "step_id", "identity") if key in bound}
            config = bound.get("config")
            if hasattr(config, "run_root"):
                ids.update(root=config.run_root, settings=getattr(config, "profiling", None), role="rollout")
            if "plan" in bound and "root" in bound:
                ids.update(root=bound['root'], settings=bound['plan']['config'].get('profiling'), role='controller')
            with scope(**ids), Span(stage):
                yield

        if inspect.iscoroutinefunction(function):
            @functools.wraps(function)
            async def asynchronous(*args, **kwargs):
                with context(args, kwargs):
                    return await function(*args, **kwargs)
            return asynchronous

        @functools.wraps(function)
        def synchronous(*args, **kwargs):
            with context(args, kwargs):
                return function(*args, **kwargs)
        return synchronous
    return decorate


@asynccontextmanager
async def admission(*managers):
    async with AsyncExitStack() as stack:
        with Span('rollout.queue'):
            for manager in managers:
                await stack.enter_async_context(manager)
        yield


def flush():
    for target in list(_WRITERS.values()):
        if target.pid == os.getpid():
            target.flush()


def bind_rollout(rollout_id):
    _CONTEXT.set({**_CONTEXT.get(), 'rollout_id': rollout_id, 'role': 'rollout', 'span_id': None})


@atexit.register
def shutdown():
    for target in list(_WRITERS.values()):
        target.close()
