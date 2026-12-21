"""Limits shared by the Hub and its HTTP clients."""
import math
import re
from typing import NamedTuple
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

HUB_SCHEMA = 'harborrl-hub-service-v1'
RUN_ID = re.compile(r'run_[0-9a-f]{24}')
GPU_TASK_ID = re.compile(r'gpu_[0-9a-f]{16}')

# Leave headroom for the existing 30 second worker HTTP timeout.
MAX_WAIT_S = 20
MAX_BATCH_SIZE = 64
AUTO_WAIT_S = 3.0
AUTO_BATCH_SIZE = 8
ROLLOUT_CAPABILITIES = '/hub/rollout_tasks/capabilities'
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


class RolloutLimits(NamedTuple):
    max_batch_size: int
    wait_s: float


class RolloutCapabilities:
    """Cache one authenticated read per client, including a legacy Hub's lack of support."""

    def __init__(self):
        self._cached = None

    def resolve(self, identity, fetch, error):
        cached = self._cached
        if cached and cached[0] == identity:
            return cached[1]
        try:
            payload = fetch()
        except error as exc:
            if exc.status not in (404, 405, 501):
                raise
            payload = {}
        if not isinstance(payload, dict) or 'error' in payload:
            raise error('invalid Hub capabilities')
        size = payload.get('max_batch_size', 1)
        if type(size) is not int or size < 1:
            raise error('invalid Hub batch capability')
        # A batch-only Hub has never promised to understand either wait_s field.
        wait = payload.get('max_wait_s', 0)
        if type(wait) not in (int, float) or not 0 <= wait < math.inf:
            raise error('invalid Hub wait capability')
        limits = RolloutLimits(min(size, MAX_BATCH_SIZE), min(AUTO_WAIT_S, MAX_WAIT_S, wait))
        self._cached = identity, limits
        return limits
