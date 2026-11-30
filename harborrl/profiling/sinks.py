"""Mirror backend metrics without creating another W&B run."""
import functools

from .events import emit_event, scope


def install_slime_logging():
    from slime.observability import logging_utils

    original = logging_utils.log
    if getattr(original, "_harborrl_profile", False):
        return

    @functools.wraps(original)
    def log(args, metrics, step_key):
        emit_event("backend.metrics", attributes=metrics)
        return original(args, metrics, step_key)

    log._harborrl_profile = True
    logging_utils.log = log


def install_slime_timers():
    from slime.observability import train_metric_utils
    from slime.observability.timer import Timer

    original = train_metric_utils.log_perf_data
    if getattr(original, '_harborrl_profile', False):
        return

    @functools.wraps(original)
    def log(*args, **kwargs):
        for name, seconds in dict(Timer().log_dict()).items():
            emit_event('backend.timer.' + name, 'sample', duration_sec=seconds,
                       attributes={'clock': 'upstream_wall_clock'})
        return original(*args, **kwargs)
    log._harborrl_profile = True
    train_metric_utils.log_perf_data = log


def rollout_log(rollout_id, args, samples, extra_metrics, rollout_time):
    from .events import bind_rollout
    bind_rollout(rollout_id)
    with scope(rollout_id=rollout_id):
        emit_event("backend.rollout_metrics", attributes={**(extra_metrics or {}), "wall_sec": rollout_time})
    return False


def eval_log(rollout_id, args, data, extra_metrics=None):
    with scope(rollout_id=rollout_id):
        emit_event("evaluation.metrics", attributes=extra_metrics)
    return False
