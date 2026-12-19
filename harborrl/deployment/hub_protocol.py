"""Limits shared by the Hub and its HTTP clients."""
import math

# Leave headroom for the existing 30 second worker HTTP timeout.
MAX_WAIT_S = 20
MAX_BATCH_SIZE = 64
ROLLOUT_CANCELLED = 'rollout cancelled by Hub'


class RolloutCancelled(Exception):
    """The worker observed a Hub cancellation and finished unwinding the attempt."""


def wait_seconds(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        seconds = -1
    if isinstance(value, bool) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('wait_s must be a finite nonnegative number')
    return min(seconds, MAX_WAIT_S)
