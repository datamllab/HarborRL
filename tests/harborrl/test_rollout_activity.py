"""Reproducible journals for the live and offline aggregation paths."""
import json

import pytest

from harborrl.profiling.aggregate import Aggregator
from harborrl.profiling.events import SCHEMA


def span(key, start, stop, stage='inference.request', host='local', **identity):
    base = dict(schema_version=SCHEMA, process=dict(session=host + '-session', worker=host, role='test'),
                stage=stage, context=dict(rollout_id=7, **identity), span_id=key, attributes={})
    return [dict(base, state='begin', monotonic_time=start),
            dict(base, state='end', monotonic_time=stop, start_monotonic=start, duration_sec=stop - start)]


def journal(tmp_path):
    path = tmp_path / 'profile/events/cpu.jsonl'
    path.parent.mkdir(parents=True)
    agg = Aggregator(tmp_path)

    def append(*rows):
        with path.open('a', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')
        row = agg.publish()['rollouts'][0]
        saved = json.loads((tmp_path / 'profile/rollouts/000007.json').read_text())
        assert saved == row
        return row['inference_activity']
    return append


def test_same_round_multiple_windows_clipping_duplicates_and_half_open_intervals(tmp_path):
    write = journal(tmp_path)
    one = span('a', 9, 13, request_id='request-a')
    failing = span('c', 15, 23)
    failing[-1]['state'] = 'error'
    result = write(*span('total', 0, 99, 'rollout.total'), *span('w1', 10, 16, 'rollout.generation'),
                   *span('w2', 20, 24, 'rollout.generation'), *one, *one,
                   *span('alias', 9, 13, request_id='request-a'), *span('b', 12, 15), *failing,
                   *span('outside', 17, 19), *span('x', 0, 23, 'rollout.attempt', attempt_id='x'),
                   *span('y', 12, 30, 'rollout.attempt', attempt_id='y'))
    assert result['status'] == 'observed' and result['window_stage'] == 'rollout.generation'
    assert result['window_sec'] == 10 and result['count'] == 3
    assert result['union_sec'] == 9 and result['idle_sec'] == 1 and result['coverage'] == .9
    assert result['peak_concurrency'] == 2 and result['concurrency_sec'] == {'0': 1, '1': 8, '2': 1}
    attempts = result['active_attempts']
    assert attempts['mean_concurrency'] == pytest.approx(1.7)
    assert attempts['concurrency_sec'] == {'0': 0, '1': 3, '2': 7}
    assert result == write()


def test_late_events_dropped_events_and_bad_journal(tmp_path):
    write = journal(tmp_path)
    first, last = span('late', 2, 5)
    assert write(*span('s', 1, 11, 'rollout.total'))['idle_sec'] is None
    row = write(*span('a', 5, 8), last)
    assert row['status'] == 'partial' and row['idle_sec'] is None
    row = write(first)
    assert row['status'] == 'observed' and row['idle_sec'] == 4 and row['peak_concurrency'] == 1
    row = write(dict(first, writer_dropped_events=1), last)
    assert 'dropped_events' in row['reasons'] and row['idle_sec'] is None
    row = write({'bad': True})
    assert 'invalid_events' in row['reasons']


def test_missing_entire_pair_and_conflicting_identity(tmp_path):
    write = journal(tmp_path)
    metric = dict(span('metrics', 1, 2, 'rollout.metrics')[0], state='sample', attributes={'native_turn_count': 2})
    row = write(*span('w', 1, 4, 'iteration.rollout'), *span('s', 2, 3, request_id='r'), metric)
    assert row['status'] == 'partial' and 'fewer_spans_than_accepted' in row['reasons']
    row = write(*span('other', 2, 4, request_id='r'))
    assert 'conflicting_identity' in row['reasons'] and row['idle_sec'] is None


def test_cross_host_clock_evidence_is_required_at_both_ends(tmp_path):
    write = journal(tmp_path)
    row = write(*span('driver', 10, 20, 'rollout.generation'), *span('gateway', 101, 105, host='peer'))
    assert row['status'] == 'unavailable' and 'missing_clock_reference' in row['reasons']
    assert row['idle_sec'] is None and row['coverage'] is None

    def reference(host, anchor, unix):
        event = span(host, anchor, anchor, 'clock.reference', host)[0]
        return dict(event, state='sample', context={}, attributes=dict(clock='chrony_ntp',
                    anchor_monotonic_sec=anchor, local_unix_sec=unix, reference_minus_local_sec=1))

    assert write(reference('local', 10, 200), reference('peer', 0, 100))['union_sec'] is None
    row = write(reference('peer', 100, 200))
    assert row['clock'] == 'reference_estimate' and row['union_sec'] == 4 and row['idle_sec'] == 6
    row = write(*span('unknown', 12, 13, host='unmapped'))
    assert row['status'] == 'partial' and row['coverage'] is row['idle_sec'] is None


def local_span(key, start, stop, attempt, *, request=False, host='runner-private', run='run', **binding):
    stage = 'inference.request' if request else 'rollout.attempt'
    rows = span(key, start, stop, stage, host, run_id=run, attempt_id=attempt,
                request_id=key if request else None, **binding)
    for row in rows:
        row['process']['session'] = 'gateway-session' if request else 'coordinator-session'
    return rows


def test_runner_window_is_independent_of_unsynchronized_driver(tmp_path):
    write = journal(tmp_path)
    a = local_span('a', 101, 105, 'x', request=True)
    row = write(*span('window', 0, 90, 'rollout.generation', 'driver-private'),
                *local_span('x', 100, 106, 'x'), *local_span('y', 103, 108, 'y'),
                *local_span('z', 110, 112, 'z'), *a, *a, *local_span('b', 103, 106, 'y', request=True),
                *local_span('c', 110, 111, 'z', request=True))
    assert row['status'] == 'unavailable' and 'missing_clock_reference' in row['reasons']
    assert row['coverage'] is row['idle_sec'] is None and row['count'] == 0
    local = row['local_attempt_window']
    assert local['clock'] == 'monotonic' and local['window_stage'] == 'rollout.attempt'
    assert local['status'] == 'observed' and local['reasons'] == []
    assert local['window_sec'] == 12 and local['count'] == 3 and local['union_sec'] == 6
    assert local['idle_sec'] == 6 and local['coverage'] == .5 and local['peak_concurrency'] == 2
    assert local['concurrency_sec'] == {'0': 6, '1': 4, '2': 2}
    active = local['active_attempts']
    assert active['count'] == 3 and active['union_sec'] == 10 and active['peak_concurrency'] == 2
    assert active['concurrency_sec'] == {'0': 2, '1': 7, '2': 3}
    assert 'private' not in json.dumps(row) and 'session' not in json.dumps(local)
    assert write() == row


@pytest.mark.parametrize('change,reason', [
    ({'host': 'peer'}, 'missing_or_mixed_workers'), ({'host': ''}, 'missing_or_mixed_workers'),
    ({'run': 'other'}, 'mixed_runs'), ({'run': None}, 'invalid_attempt_identity_or_interval'),
    ({'attempt': 'other'}, 'unbound_request'), ({'policy_version': 'other'}, 'conflicting_identity'),
    ({'slot_id': 'wrong'}, 'conflicting_identity'),
    ({'start': 1}, 'request_outside_attempt'), ({'stop': 9}, 'request_outside_attempt'),
    ({'start': 8, 'stop': 9}, 'request_outside_attempt'),
])
def test_local_rejects_untrusted_or_clipped_request(tmp_path, change, reason):
    write = journal(tmp_path)
    request = dict(start=3, stop=5, attempt='x', request=True)
    local = write(*local_span('x', 2, 6, 'x'), *local_span('a', **{**request, **change}))['local_attempt_window']
    assert local['status'] == 'unavailable' and reason in local['reasons']
    assert local['idle_sec'] is local['coverage'] is None


def test_local_checks_the_owning_attempt_even_inside_the_window(tmp_path):
    write = journal(tmp_path)
    local = write(*local_span('x', 1, 10, 'x'), *local_span('y', 4, 7, 'y'),
                  *local_span('q', 3, 5, 'y', request=True))['local_attempt_window']
    assert local['status'] == 'unavailable' and 'request_outside_attempt' in local['reasons']


def test_local_late_pair_loss_conflict_and_missing_attempts(tmp_path):
    write = journal(tmp_path)
    request = local_span('r', 3, 5, 'x', request=True)
    start, stop = local_span('x', 2, 7, 'x')
    assert 'missing_attempts' in write(*request)['local_attempt_window']['reasons']
    assert 'unpaired_rollout.attempt' in write(stop)['local_attempt_window']['reasons']
    assert write(start)['local_attempt_window']['status'] == 'observed'
    metric = dict(span('m', 1, 2, 'rollout.metrics')[0], state='sample', attributes={'native_trajectory_count': 2})
    local = write(metric)['local_attempt_window']
    assert local['status'] == 'partial' and local['idle_sec'] is local['coverage'] is None
    assert 'fewer_spans_than_accepted' in local['reasons']
    local = write(dict(request[1], writer_dropped_events=1, monotonic_time=6))['local_attempt_window']
    assert local['status'] != 'observed' and {'dropped_events', 'conflicting_span'} <= set(local['reasons'])
