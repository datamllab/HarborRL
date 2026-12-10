"""CPU contracts for the SGLang/Harbor producer boundaries and heldout replay."""
import hashlib
import json
import os
import shutil
import struct
import tarfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from harborrl.profiling import emit_event, flush, scope
from harborrl.profiling import engine, resources
from harborrl.profiling.cli import main as inspect_cli
from harborrl.profiling.config import validate
from harborrl.profiling.harbor import TrialTimings, native_tool_result
from harborrl.profiling.inference import request_metrics, turn_tokens


def inspect(root, output):
    flush()
    assert inspect_cli(['inspect', str(root), '--output', str(output)]) == 0
    return json.loads(output.read_text())


def test_nonstreaming_engine_metadata_and_turns(tmp_path, monkeypatch):
    stats = NS(scheduler_recv_time=10, forward_entry_time=11, prefill_finished_time=12)
    req = NS(output_ids=[42], time_stats=stats, finished=lambda: False)
    ticks = iter([12.5, 14.5])
    monkeypatch.setattr(engine, 'time', NS(perf_counter=lambda: next(ticks)))
    engine.token_ready(None, req)
    req.output_ids.extend([43, 44])
    req.finished = lambda: True
    engine.token_ready(None, req)
    state = {'diff_realtime_monotonic': 1000}
    engine.pack_timing(state, stats)
    meta = {'decode_throughput': 2e6, 'queue_time': 1.0}
    engine.unpack_timing(meta, NS(**state))
    with scope(root=tmp_path, settings=validate(), role='gateway', rollout_id=2, request_id='turn-a'):
        result = request_metrics(meta, 10.0, 2, 3)
        turn_tokens([1, 2], req.output_ids)
        with scope(request_id='turn-b'):
            absent = request_metrics({'decode_throughput': -1}, 100, 2, 0)
            turn_tokens([1, 2], [])
    assert 'ttft_sec' not in absent and 'decode_sec' not in absent
    assert [result[k + '_unix_sec'] for k in ('request_start', 'forward_start', 'prefill_done', 'first_token', 'last_token')] == [1010, 1011, 1012, 1012.5, 1014.5]
    assert (result['ttft_sec'], result['prefill_sec'], result['decode_sec']) == (2.5, 1, 2)
    assert (result['completion_tokens'], result['measured_decode_tokens_per_sec'], result['wall_tokens_per_sec']) == (3, 1, .3)
    row = inspect(tmp_path, tmp_path / 'out.json')['rollouts'][0]
    assert row['suspect_decode_throughput_count'] == 2
    assert row['metrics']['inference.metrics/ttft_sec']['count'] == 1
    assert row['capabilities']['inference.capability/ttft_sec']['missing_reason']
    a, b = row['turn_tokens']
    assert a['input_sha256_16'] == hashlib.sha256(struct.pack('<QQ', 1, 2)).hexdigest()[:16] == b['input_sha256_16']
    assert a['input_last_id'] == 2 and a['output_last_id'] == 44 and a['output_token_count'] == 3
    assert a['request_id'] != b['request_id'] and a['output_sha256_16'] != b['output_sha256_16']
    assert b['output_token_count'] == 0 and 'output_last_id' not in b and 'output_ids' not in a


def test_harness_and_clocks(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    def hook(name, stamp):
        return NS(event=NS(value=name), timestamp=stamp, tool_call_id='call-1')
    tracking = 'System time : 0.125 seconds slow of NTP time\nRoot delay : 0.016 seconds\nRoot dispersion : 0.002 seconds\nLeap status : Normal\n'
    monkeypatch.setattr(resources.subprocess, 'run', lambda *args, **kwargs: NS(stdout=tracking))
    with scope(root=tmp_path, settings=validate(), role='runner', rollout_id=1):
        timings = TrialTimings()
        timings.tool_hook(hook('tool-call-start', now))
        timings.tool_hook(hook('tool-call-end', now + timedelta(seconds=2)))
        native_tool_result({'toolUseResult': {'durationMs': 100}}, [{'type': 'tool_result', 'tool_use_id': 'call-2'}], 'attempt')
        native_tool_result({}, [{'type': 'tool_result', 'tool_use_id': 'call-3'}], 'attempt')
        resources.clock_reference()
        emit_event('engine.scheduler', attributes={'scheduled_batch_size': 2, 'queue_depth': 3})
    output = inspect(tmp_path, tmp_path / 'out.json')
    row = output['rollouts'][0]
    assert row['stages']['harbor.tool_call']['sum'] == 2 and not row['open_spans']
    assert row['stages']['harbor.tool_result']['sum'] == .1
    assert len(row['tool_calls']) == 3
    assert any(t.get('missing_reason') == 'tool_execution_duration_not_exposed' for t in row['tool_calls'].values())
    continuous = output['continuous']
    ref, = continuous['clock_references']
    mapping, = continuous['clock_mappings']
    assert mapping['read_uncertainty_sec'] >= 0 and mapping['local_unix_sec'] > 0
    assert (ref['reference_minus_local_sec'], ref['root_delay_sec'], ref['root_dispersion_sec']) == (.125, .016, .002)
    sample, = continuous['queue_timeline']
    assert sample['reference_unix_sec'] == pytest.approx(ref['local_unix_sec'] + .125 + sample['monotonic_sec'] - ref['anchor_monotonic_sec'], abs=1e-5, rel=0)


def test_driver_checkpoint_status(tmp_path, monkeypatch):
    from test_profiling import fake_backend, train_args
    from harborrl.platform.profile_train import train
    fake_backend(monkeypatch, [], start=0)
    from slime.utils import misc
    monkeypatch.setattr(misc, 'should_run_periodic_action', lambda rollout_id, interval, *args: interval and rollout_id == 1)
    args = train_args()
    args.num_rollout = 2
    monkeypatch.setenv('RUN_DIR', str(tmp_path))
    monkeypatch.setenv('HARBORRL_PROFILING', json.dumps(validate({'resource_sampler': {'interval_sec': 0}})))
    train(args, actor_cls=object)
    skipped, saved = inspect(tmp_path, tmp_path / 'out.json')['rollouts']
    assert skipped['checkpoint'] == {'status': 'not_scheduled', 'reason': 'interval_not_due'}
    assert 'iteration.checkpoint' not in skipped['missing'] and 'iteration.checkpoint' not in skipped['stages']
    assert saved['checkpoint'] == {'status': 'completed', 'reason': 'periodic_action'}
    assert saved['stages']['iteration.checkpoint']['count'] == 1


def journal_bytes(root):
    return sum(p.stat().st_size for p in (root / 'profile/events').glob('*.jsonl'))


def simulate(root, monkeypatch):
    """One actor and one serving PID on GPU 0, one queue decision/sec, 1000 seconds."""
    report = []
    secs = 1000
    tick = [0]
    fake_time = NS(perf_counter=lambda: float(tick[0]))
    monkeypatch.setattr(engine, 'time', fake_time)
    for role, utilization in [('actor', 25), ('serving', 75), ('scheduler', None)]:
        profiled_role = 'serving' if role == 'scheduler' else role
        with scope(root=root, settings=validate(), role=profiled_role, rank=0):
            sampler = resources.ResourceSampler()
            start_us = sampler.start_us
            def read_samples(handle, cursor):
                return [NS(pid=os.getpid(), timeStamp=start_us + tick[0] * 1000000, smUtil=utilization),
                        NS(pid=-1, timeStamp=start_us + tick[0] * 1000000, smUtil=100)]
            device = NS(nvmlDeviceGetProcessUtilization=read_samples)
            scheduler = NS(_harborrl_next=0, _harborrl_interval=1, ps=NS(tp_rank=0),
                           running_batch=NS(reqs=[1, 2]), waiting_queue=[1, 2, 3])
            batch = NS(reqs=[1, 2])
            tick[0] = 1
            if utilization is not None:
                sampler.process_gpu(device, None, 0)  # first point establishes the integration interval
            flush()
            size = journal_bytes(root)
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            for tick[0] in range(2, secs + 2):
                if utilization is None:
                    engine.scheduled(batch, scheduler)
                    engine.scheduled(None, scheduler)  # same second is downsampled
                else:
                    sampler.process_gpu(device, None, 0)
            enqueued = time.perf_counter() - start_wall
            flush()
            report.append({'source': role, 'events': secs, 'bytes_per_1000s': journal_bytes(root) - size,
                           'producer_wall_ms': round(enqueued * 1000, 3),
                           'cpu_ms_including_writer': round((time.process_time() - start_cpu) * 1000, 3),
                           'drained_wall_ms': round((time.perf_counter() - start_wall) * 1000, 3)})
    return report


def test_replay_and_metrics_budget(tmp_path, monkeypatch):
    archive = os.getenv('HARBORRL_HELDOUT_PROFILE')
    output = Path(os.getenv('HARBORRL_PROFILE_CHECK_DIR', str(tmp_path)))
    output.mkdir(exist_ok=True, parents=True)
    profile = tmp_path / 'profile'
    events = profile / 'events'
    events.mkdir(parents=True)
    if archive:
        with tarfile.open(archive, 'r:gz') as source:
            for member in source:
                path = Path(member.name)
                if member.isfile() and path.parent.name == 'events' and path.suffix == '.jsonl':
                    with source.extractfile(member) as reader, (events / path.name).open('wb') as writer:
                        shutil.copyfileobj(reader, writer)
    else:
        row = {'schema_version': 'harborrl-profile-event-v1', 'stage': 'resource.gpu', 'state': 'sample',
               'context': {}, 'process': {'session': 'old', 'role': 'driver'}, 'attributes': {'utilization_percent': 80}}
        (events / 'driver.jsonl').write_text(json.dumps(row) + '\n')
    old = inspect(profile, output / 'heldout-inspect.json')
    assert old['event_count'] > 0 and old['continuous']['gpu_missing_reason'] and old['continuous']['queue_missing_reason']
    if archive:
        assert len(old['rollouts']) == 8
    budget = simulate(tmp_path, monkeypatch)
    combined = inspect(profile, output / 'mixed-inspect.json')
    c = combined['continuous']
    assert combined['event_count'] == old['event_count'] + 3002 and combined['dropped_events'] == old['dropped_events']
    assert {r['role']: (r['gpu_index'], r['covered_process_sec'], r['busy_process_sec']) for r in c['gpu_busy_by_role']} == {
        'actor': (0, 1000, 250), 'serving': (0, 1000, 750)}
    assert c['queue_sample_count'] == len(c['queue_timeline']) == 1000
    assert all([q[k] for k in ('scheduled_batch_size', 'running_sequences', 'waiting_sequences', 'queue_depth')] == [2, 2, 3, 3]
               and q['reference_unix_sec'] is None for q in c['queue_timeline'])
    assert not c['gpu_missing_reason'] and not c['queue_missing_reason']
    receipt = {'archive': Path(archive).name if archive else 'v1 fixture', 'old_events': old['event_count'],
               'old_rollouts': len(old['rollouts']), 'old_invalid': old['invalid_events'],
               'old_missing': [old['continuous']['gpu_missing_reason'], old['continuous']['queue_missing_reason']],
               'mixed_invalid': combined['invalid_events'], 'additional_dropped': combined['dropped_events'] - old['dropped_events'],
               'simulated_queue_samples': c['queue_sample_count'], 'simulated_gpu': c['gpu_busy_by_role'], 'metrics_budget': budget}
    (output / 'replay-budget.json').write_text(json.dumps(receipt, indent=2) + '\n')


def test_sparse_pid_samples_and_partial_scheduler(tmp_path, monkeypatch):
    points = [(1, 100), (10, 50), (11, 0)]
    scheduler = NS(_harborrl_interval=0, _harborrl_next=0, ps=NS(tp_rank=0))
    with scope(root=tmp_path, settings=validate(), role='actor'):
        sampler = resources.ResourceSampler()
        def read(handle, cursor):
            return [NS(pid=sampler.pid, timeStamp=sampler.start_us + ts * 1000000, smUtil=util) for ts, util in points]
        device = NS(nvmlDeviceGetProcessUtilization=read)
        sampler.process_gpu(device, None, 3)
        sampler.process_gpu(device, None, 3)
        engine.scheduled(None, scheduler)
        scheduler._harborrl_interval = 1
        engine.scheduled(None, scheduler)
        monkeypatch.setattr(resources.subprocess, 'run', lambda *a, **kw: NS(stdout='Leap status : Not synchronised'))
        resources.clock_reference()
    summary = inspect(tmp_path, tmp_path / 'out.json')['continuous']
    gpu, = summary['gpu_busy_by_role']
    assert (gpu['busy_process_sec'], gpu['covered_process_sec'], gpu['sample_count']) == (0.0, 1.0, 3)
    point, = summary['queue_timeline']
    assert point['scheduled_batch_size'] == 0 and 'queue_depth' not in point and point['missing_reason']
    assert point['reference_unix_sec'] is None and summary['clock_references'][0]['missing_reason']
    assert any(m.get('gpu_index') == 3 and m['missing_reason'] == 'pid_sample_not_exposed' for m in summary['missing'])


def test_single_token_and_disabled_collection(tmp_path, monkeypatch):
    stats = NS()
    monkeypatch.setattr(engine, 'time', NS(perf_counter=lambda: 12.25))
    engine.token_ready(None, NS(time_stats=stats, output_ids=[17], finished=lambda: True))
    assert stats.harborrl_first == stats.harborrl_last == 12.25
    with scope(root=tmp_path, settings={'mode': 'off'}):
        turn_tokens([1], [2])
        result = request_metrics({}, .5, 1, 1)
        assert resources.start_process_sampler() is None
    assert 'ttft_sec' not in result and not (tmp_path / 'profile').exists()
