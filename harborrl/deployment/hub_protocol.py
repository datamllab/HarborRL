"""Limits shared by the Hub and its HTTP clients."""
import math
import re
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

HUB_SCHEMA = 'harborrl-hub-service-v1'
RUN_ID = re.compile(r'run_[0-9a-f]{24}')
GPU_TASK_ID = re.compile(r'gpu_[0-9a-f]{16}')

# Leave headroom for the existing 30 second worker HTTP timeout.
MAX_WAIT_S = 20
MAX_BATCH_SIZE = 64
ROLLOUT_CANCELLED = 'rollout cancelled by Hub'


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def hub_opener():
    """Keep credentials and non-idempotent requests on the configured Hub origin."""
    return build_opener(ProxyHandler({}), _NoRedirect())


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
