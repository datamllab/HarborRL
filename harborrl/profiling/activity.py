"""Half-open inference and attempt intervals in the actual sampling window."""
import math
from collections import Counter, defaultdict, namedtuple

from .continuous import reference_time

WINDOWS = ('rollout.generation', 'rollout.total', 'iteration.rollout')
REQUEST = 'inference.request'
ATTEMPT = 'rollout.attempt'
_Identity = namedtuple('_Identity', 'run_id attempt_id request_id batch_id policy_version group_id slot_id trajectory_id')


def _merge(intervals):
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(right, merged[-1][1])
        else:
            merged.append((left, right))
    return merged


def _measure(windows, intervals, reasons, expected):
    seconds = sum(b - a for a, b in windows)
    changes = Counter()
    count = 0
    for start, stop in intervals:
        intersects = False
        for left, right in windows:
            a, b = max(left, start), min(right, stop)
            if b > a:
                changes[a] += 1
                changes[b] -= 1
                intersects = True
        count += intersects
    active = 0
    histogram = Counter()
    previous = None
    for stamp, change in sorted(changes.items()):
        if active:
            histogram[active] += stamp - previous
        active += change
        previous = stamp
    if expected > count:
        reasons.add('fewer_spans_than_accepted')
    if not seconds:
        reasons.add('missing_window')
    if not count:
        reasons.add('no_observed_intervals')
    busy = min(seconds, sum(histogram.values())) if count else None
    if count and not reasons:
        histogram[0] = max(0, seconds - busy)
    return {'status': 'unavailable' if not count else 'partial' if reasons else 'observed',
            'reasons': sorted(reasons), 'window_sec': seconds or None, 'count': count,
            'union_sec': busy, 'coverage': busy / seconds if count else None,
            'idle_sec': histogram.get(0), 'peak_concurrency': max(histogram, default=None),
            'mean_concurrency': sum(n * t for n, t in histogram.items()) / seconds if count else None,
            'concurrency_sec': {str(n): t for n, t in histogram.items()}}


def _mixed_runs(rows):
    return len({identity.run_id for _, _, _, identity in rows if identity.run_id is not None}) > 1


def _local_attempt_window(bounds, attempts, requests, reasons, minimum):
    # Different writer sessions on one worker share perf_counter. A session
    # fallback, UTC timestamp or driver clock cannot establish that domain.
    rows = attempts + requests
    hosts = {row[0] for row in rows}
    if len(hosts) != 1 or not all(isinstance(h, str) and h.strip() for h in hosts):
        reasons.add('missing_or_mixed_workers')
    if not attempts:
        reasons.add('missing_attempts')
    if _mixed_runs(bounds + rows):
        reasons.add('mixed_runs')
    if len({(i.batch_id, i.policy_version) for _, _, _, i in rows}) > 1:
        reasons.add('conflicting_identity')
    if any(not all(isinstance(v, str) and v.strip() for v in (identity.run_id, identity.attempt_id)) or stop <= start
           for _, start, stop, identity in rows):
        reasons.add('invalid_attempt_identity_or_interval')

    windows = []
    if not reasons:
        owners = {identity.attempt_id: (start, stop, identity) for _, start, stop, identity in attempts}
        seen = set()
        for _, start, stop, identity in requests:
            attempt, request = identity.attempt_id, identity.request_id
            if attempt not in owners or not isinstance(request, str) or not request.strip():
                reasons.add('unbound_request')
                break
            left, right, expected = owners[attempt]
            if request in seen or identity._replace(request_id=None) != expected:
                reasons.add('conflicting_identity')
            seen.add(request)
            if not left <= start < stop <= right:
                reasons.add('request_outside_attempt')
        if not reasons:
            windows = [(min(r[1] for r in attempts), max(r[2] for r in attempts))]

    def measure(stage, spans):
        result = _measure(windows, ((a, b) for _, a, b, _ in spans), reasons, minimum[stage])
        if reasons:
            result['coverage'] = None
        return result

    # Missing attempts also make the request denominator uncertain.
    active = measure(ATTEMPT, attempts)
    return {'window_stage': ATTEMPT, 'clock': 'monotonic', **measure(REQUEST, requests), 'active_attempts': active}


class RolloutActivity:
    def __init__(self):
        self.spans = defaultdict(dict)
        self.errors = defaultdict(set)

    def add(self, event):
        stage = event['stage']
        if stage not in (*WINDOWS, REQUEST, ATTEMPT):
            return True
        key = event.get('span_id')
        state = event['state']
        if not isinstance(key, str) or not key or state == 'sample':
            self.errors[stage].add('missing_span')
            return True
        context, process = event['context'], event['process']
        host = process.get('worker') or ('session', process['session'])
        identity = _Identity(*(context.get(k) for k in _Identity._fields))
        side = 'begin' if state == 'begin' else 'finish'
        span = self.spans[stage].setdefault(key, {})
        row = (host, process['session'], identity, state, event.get('start_monotonic'), event.get('monotonic_time'))
        if side in span:
            if span[side] != row:
                self.errors[stage].add('conflicting_span')
            return False
        span[side] = row
        return True

    def _rows(self, stage, reasons):
        rows = {}
        reasons.update(self.errors[stage])
        for key, pair in self.spans[stage].items():
            if len(pair) != 2:
                reasons.add('unpaired_' + stage)
            if 'finish' not in pair:
                continue
            host, session, identity, state, start, stop = pair['finish']
            if 'begin' in pair and pair['begin'][:3] != (host, session, identity):
                reasons.add('mismatched_span')
                continue
            if (not all(type(t) in (float, int) and math.isfinite(t) for t in (start, stop))
                    or stop < start or any(v is not None and not isinstance(v, (str, int)) for v in identity)):
                reasons.add('invalid_interval')
                continue
            if stage in WINDOWS and state == 'error':
                reasons.add('failed_window')
            if stage == REQUEST and identity.request_id:
                key = (identity.run_id, identity.attempt_id, identity.request_id)
            elif stage == ATTEMPT and identity.attempt_id:
                key = (identity.run_id, identity.attempt_id)
            row = (host, start, stop, identity)
            if rows.setdefault(key, row) != row:
                reasons.add('conflicting_identity')
        return list(rows.values())

    def summary(self, references, loss, metrics):
        window = next((s for s in WINDOWS if self.spans[s]), WINDOWS[0])
        issues = set(loss)
        bounds = self._rows(window, issues)

        errors = {REQUEST: set(), ATTEMPT: set()}
        observed = {stage: self._rows(stage, errors[stage]) for stage in errors}
        minimum = {}
        for stage, metric in ((REQUEST, 'native_turn_count'), (ATTEMPT, 'native_trajectory_count')):
            expected = metrics.get('rollout.metrics/' + metric)
            minimum[stage] = expected.maximum if expected else 0
        if tokens := metrics.get('inference.metrics/output_token_count'):
            minimum[REQUEST] = max(minimum[REQUEST], tokens.count)

        def measure(stage):
            reasons = issues | errors[stage]
            spans = observed[stage]
            rows = bounds + spans
            cross_host = len({r[0] for r in rows}) > 1
            if _mixed_runs(rows):
                reasons.add('mixed_runs')
                spans = []

            def times(items):
                for host, start, stop, _ in items:
                    if cross_host:
                        start = reference_time(references, host, start)
                        stop = reference_time(references, host, stop)
                        if start is None or stop is None or not start <= stop:
                            reasons.add('missing_clock_reference')
                            continue
                    yield start, stop

            windows = _merge(times(bounds))
            intervals = list(times(spans))
            result = _measure(windows, intervals, reasons, minimum[stage])
            if 'missing_clock_reference' in reasons:
                result['coverage'] = None
            result['clock'] = 'reference_estimate' if cross_host else 'monotonic'
            return result

        local_issues = set(loss) | errors[REQUEST] | errors[ATTEMPT]
        local = _local_attempt_window(bounds, observed[ATTEMPT], observed[REQUEST], local_issues, minimum)
        return {'window_stage': window if bounds else None, **measure(REQUEST),
                'active_attempts': measure(ATTEMPT), 'local_attempt_window': local}
