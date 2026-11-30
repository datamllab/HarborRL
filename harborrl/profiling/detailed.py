"""Scheduled device traces; diagnostic failures never mask training errors."""
import logging
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .events import current, emit_event


def unavailable(kind, exc):
    emit_event("profiling.capability", attributes={"capability": kind, "status": "unavailable",
                                                 "error_type": type(exc).__name__})
    logging.getLogger(__name__).warning("Profiling %s unavailable (%s)", kind, type(exc).__name__)


@contextmanager
def sglang_capture(manager, rollout_id):
    context = current()
    trace = context['settings']['trace']
    started = []
    if trace['sglang'] and rollout_id in trace['rollouts']:
        try:
            import ray
            engines = ray.get(manager.get_updatable_engines_and_lock.remote())[0]
            for index, engine in enumerate(engines):
                directory = Path(context['root']) / 'profile/sglang' / f'rollout-{rollout_id}-engine-{index}-{uuid4().hex[:8]}'
                directory.mkdir(parents=True, exist_ok=True)
                ray.get(engine.start_profile.remote(output_dir=str(directory)))
                started.append(engine)
        except Exception as exc:
            unavailable('sglang_start', exc)
    try:
        yield
    finally:
        for engine in started:
            try:
                ray.get(engine.stop_profile.remote())
            except Exception as exc:
                unavailable('sglang_stop', exc)


@contextmanager
def device_capture(rollout_id):
    context = current()
    settings = context["settings"]
    profiler = memory = None
    memory_module = None
    trace_dir = None
    if settings["mode"] == "detailed" and not context.get("disabled"):
        try:
            import torch
            root = Path(context["root"]) / "profile"
            suffix = f"rollout-{rollout_id}-rank-{context['rank']}-{uuid4().hex[:8]}"
            trace_dir = root / "torch" / suffix
            if settings["trace"]["pytorch"] and rollout_id in settings["trace"]["rollouts"]:
                trace_dir.mkdir(parents=True, exist_ok=True)
                activities = [torch.profiler.ProfilerActivity.CPU]
                if torch.cuda.is_available():
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                profiler = torch.profiler.profile(activities=activities, record_shapes=True,
                                                  profile_memory=True, with_stack=True)
                profiler.start()
            if rollout_id in settings["memory"]["snapshot_rollouts"]:
                directory = root / "memory"
                directory.mkdir(parents=True, exist_ok=True)
                name = directory / suffix
                if settings["memory"]["recorder"] == "memray":
                    import memray
                    memory = memray.Tracker(str(name.with_suffix(".bin")), native_traces=True)
                    memory.__enter__()
                else:
                    memory_module = torch.cuda.memory
                    memory_module._record_memory_history(max_entries=100000)
                    memory = name.with_suffix(".pickle")
        except Exception as exc:
            unavailable("device_capture", exc)
    try:
        yield
    finally:
        if profiler is not None:
            try:
                profiler.stop()
                target = trace_dir / "trace.json"
                profiler.export_chrome_trace(str(target))
                emit_event("profiling.artifact", attributes={"artifact": str(target.relative_to(context["root"]))})
            except Exception as exc:
                unavailable("pytorch", exc)
        if memory is not None:
            try:
                if memory_module is not None:
                    try:
                        memory_module._dump_snapshot(str(memory))
                    finally:
                        memory_module._record_memory_history(enabled=None)
                else:
                    memory.__exit__(None, None, None)
            except Exception as exc:
                unavailable("memory", exc)
