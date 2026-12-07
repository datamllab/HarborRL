"""Profiling contracts across async tasks, processes and training boundaries."""
import asyncio
import json
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from harborrl.profiling import Span, emit_event, flush, scope
from harborrl.profiling.aggregate import Aggregator
from harborrl.profiling.config import validate


def journal(root):
    flush()
    return [json.loads(line) for path in (root / 'profile/events').glob('*.jsonl')
            for line in path.read_text(encoding='utf-8').splitlines()]


@pytest.mark.parametrize('value', [
    {'mode': 'typo'}, {'rank_scope': 'typo'}, {'emit': {'jsonl': False}},
    {'emit': {'wandb': 1}}, {'trace': {'pytorch': True}},
    {'mode': 'detailed', 'trace': {'pytorch': True}},
    {'trace': {'rollouts': [True]}}, {'trace': {'rollouts': [1, 1]}},
    {'memory': {'recorder': 'typo'}}, {'resource_sampler': {'interval_sec': float('nan')}},
])
def test_invalid_settings(value):
    with pytest.raises(ValueError, match='profiling'):
        validate(value)


def test_scope_accepts_plain_identity_objects(tmp_path):
    identity = SimpleNamespace(batch_id='rollout-9', request_id='request-9', prompt='ignored')
    with scope(root=tmp_path, settings=validate(), identity=identity):
        emit_event('inference.metrics')
    rows = journal(tmp_path)
    assert rows[-1]['context'] == {'batch_id': 'rollout-9', 'rollout_id': 9,
                                   'request_id': 'request-9'}
    assert 'prompt' not in json.dumps(rows)


def test_config_and_nested_overrides(tmp_path):
    from harborrl.config import ROOT, launch_plan, load_config
    from test_native_training import native_config

    native, _ = native_config(tmp_path)
    for path in (native, ROOT / 'examples/math/train.yaml'):
        settings = load_config(path, ['profiling.mode=detailed', 'profiling.trace.rollouts=[3, 7]',
                                     'profiling.trace.pytorch=true'])['profiling']
        assert settings['trace']['rollouts'] == [3, 7]
        assert settings['trace']['pytorch'] is True
        assert load_config(path)['profiling']['mode'] == 'metrics'
        with pytest.raises(ValueError):
            load_config(path, ['profiling.emit.password=true'])
    plan = launch_plan(load_config(ROOT / 'examples/math/train.yaml'))
    assert json.loads(plan['environment']['HARBORRL_PROFILING'])['mode'] == 'metrics'


def test_async_contexts_and_cancellation(tmp_path):
    async def task(index):
        with scope(root=tmp_path, settings=validate(), role='rollout', rollout_id=index):
            with Span('rollout.total'):
                await asyncio.sleep(0)
                with Span('inference.request'):
                    if index == 2:
                        raise asyncio.CancelledError
                    emit_event('inference.metrics', attributes={'output_token_count': 4,
                               'password': 'do-not-write', 'prompt': 'do-not-write', 'url': 'do-not-write'})

    async def run():
        return await asyncio.gather(*(task(index) for index in range(3)), return_exceptions=True)

    results = asyncio.run(run())
    assert isinstance(results[2], asyncio.CancelledError)
    events = journal(tmp_path)
    for index in range(3):
        rows = [row for row in events if row['context']['rollout_id'] == index]
        outer = next(row for row in rows if row['stage'] == 'rollout.total' and row['state'] == 'begin')
        assert all(row['parent_span_id'] == outer['span_id'] for row in rows
                   if row['stage'] == 'inference.request')
    assert 'do-not-write' not in json.dumps(events)
    assert any(row['state'] == 'error' and row['attributes']['error_type'] == 'CancelledError' for row in events)


def test_incremental_aggregation_and_parallel_accounting(tmp_path):
    with scope(root=tmp_path, settings=validate(), role='driver', rollout_id=4):
        with Span('iteration'):
            with Span('iteration.train'):
                with Span('training.nested'):
                    emit_event('backend.metrics', attributes={'tokens': 9})
    events = journal(tmp_path)
    aggregate = Aggregator(tmp_path)
    first = aggregate.publish()
    second = aggregate.publish()
    assert first == second
    row = first['rollouts'][0]
    assert row['status'] == 'completed'
    assert row['wall_sec'] == pytest.approx(row['accounted_wall_sec'] + row['unattributed_sec'])
    assert row['accounted_wall_sec'] <= row['wall_sec']
    assert row['metrics']['backend.metrics/tokens']['sum'] == 9
    assert len(events) == first['event_count']
    path = next((tmp_path / 'profile/events').glob('*.jsonl'))
    with path.open('ab') as stream:
        stream.write(b'{"partial":')
    assert aggregate.scan()['invalid_events'] == 0
    with path.open('ab') as stream:
        stream.write(b'true}\n')
    assert aggregate.scan()['invalid_events'] == 1
    assert (tmp_path / 'profile/rollouts/000004.json').is_file()


def test_process_flush_on_exit(tmp_path):
    code = ('from harborrl.profiling import Span; '
            'with_scope = __import__("harborrl.profiling", fromlist=["scope"]).scope(rollout_id=6); '
            'with_scope.__enter__(); span=Span("child.work"); span.__enter__(); span.__exit__(None,None,None)')
    env = {**os.environ, 'RUN_DIR': str(tmp_path), 'HARBORRL_PROFILING': json.dumps(validate())}
    subprocess.run([sys.executable, '-c', code], env=env, check=True, timeout=20)
    rows = Aggregator(tmp_path).scan()['rollouts']
    assert rows[0]['stages']['child.work']['count'] == 1


def test_writer_failure_does_not_change_result(tmp_path):
    root = tmp_path / 'file'
    root.write_text('not a directory')
    with scope(root=root, settings=validate()), Span('work'):
        result = 42
    flush()
    assert result == 42


def test_cli_inspect_export_and_off_mode(tmp_path, capsys):
    from harborrl.cli import main
    with scope(root=tmp_path, settings={'mode': 'off'}), Span('ignored'):
        pass
    assert not (tmp_path / 'profile').exists()
    with scope(root=tmp_path, settings=validate(), rollout_id=0), Span('rollout.total'):
        pass
    assert main(['profile', 'inspect', str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)['rollouts'][0]['rollout_id'] == 0
    output = tmp_path / 'metrics.csv'
    assert main(['profile', 'export', str(tmp_path), '--format', 'csv', '--output', str(output)]) == 0
    assert 'rollout.total' in output.read_text()


def test_sglang_metadata_absence_is_not_zero():
    from harborrl.profiling.inference import request_metrics
    result = request_metrics({'queue_time': float('nan'), 'cached_tokens': 2}, .1, 5, 3)
    assert 'queue_time' not in result
    assert 'decode_throughput' not in result
    assert result['client_e2e_sec'] == .1


def install_module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    if '.' in name:
        parent, child = name.rsplit('.', 1)
        if parent in sys.modules:
            monkeypatch.setattr(sys.modules[parent], child, module, raising=False)
    return module


def fake_backend(monkeypatch, calls, start=2, fail=False):
    class Remote:
        def __init__(self, name):
            self.name = name

        def remote(self, *args, **kwargs):
            calls.append((self.name, args, kwargs))
            return (self.name, args)

    class Manager:
        def __getattr__(self, name):
            return Remote(name)

    class Actor:
        def __getattr__(self, name):
            def call(*args, **kwargs):
                calls.append((name, args, kwargs))
                if name == 'async_train' and fail:
                    raise RuntimeError('training failed')
                return (name, args)
            return call

    def factory(args, pgs, manager, actor_cls):
        args.start_rollout_id = start
        return Actor(), None

    for name in ('slime', 'slime.ray', 'slime.utils', 'slime.observability'):
        install_module(monkeypatch, name)
    install_module(monkeypatch, 'ray', get=lambda value: value)
    install_module(monkeypatch, 'slime.ray.placement_group', create_placement_groups=lambda args: {'rollout': 1},
                   create_rollout_manager=lambda args, pg: (Manager(), None), create_training_models=factory)
    install_module(monkeypatch, 'slime.observability.logging_utils', configure_logger=lambda: None,
                   init_tracking=lambda args: None, finish_tracking=lambda args: None,
                   log=lambda *args, **kwargs: None)
    install_module(monkeypatch, 'slime.utils.misc', should_run_periodic_action=lambda *args: True)


def train_args():
    return SimpleNamespace(train_env_vars={}, offload_rollout=True, release_train=False,
                           check_weight_update_equal=False, num_rollout=4, eval_interval=None,
                           start_rollout_id=None, use_critic=False, num_critic_only_steps=0,
                           save_interval=1, rollout_global_dataset=True, offload_train=False)


@pytest.mark.parametrize('fail', [False, True])
def test_driver_iteration_completion_and_resume(tmp_path, monkeypatch, fail):
    from harborrl.platform.profile_train import train
    calls = []
    fake_backend(monkeypatch, calls, fail=fail)
    monkeypatch.setenv('RUN_DIR', str(tmp_path))
    monkeypatch.setenv('HARBORRL_PROFILING', json.dumps(validate({'resource_sampler': {'interval_sec': 0}})))
    if fail:
        with pytest.raises(RuntimeError, match='training failed'):
            train(train_args(), actor_cls=object)
    else:
        train(train_args(), actor_cls=object)
    summary = json.loads((tmp_path / 'profile/summary.json').read_text())
    assert summary['rollouts'][0]['rollout_id'] == 2
    assert summary['rollouts'][0]['status'] == ('failed' if fail else 'completed')
    assert summary['rollouts'][0]['wall_sec'] > 0
    assert sum(call[0] == 'dispose' for call in calls) == 1
    if not fail:
        assert [row['rollout_id'] for row in summary['rollouts']] == [2, 3]
        assert sum(call[0] == 'update_weights' for call in calls) == 3
        assert all('iteration.weight_sync' in row['stages'] for row in summary['rollouts'])
        assert all(row['unattributed_sec'] >= 0 for row in summary['rollouts'])


def test_harbor_real_event_names_and_result_phases(tmp_path):
    from datetime import datetime, timedelta, timezone
    from harborrl.profiling.harbor import TrialTimings

    start = datetime.now(timezone.utc)
    result = SimpleNamespace(agent_setup=SimpleNamespace(started_at=start, finished_at=start + timedelta(seconds=3)))
    with scope(root=tmp_path, settings=validate(), rollout_id=0):
        timings = TrialTimings()
        for event in ('start', 'environment-start', 'agent-start', 'agent-end', 'verification-start', 'end'):
            timings.event(event)
        timings.result(result)
        timings.result(result)
        timings.close()
    events = journal(tmp_path)
    stages = {event['stage'] for event in events if event['duration_sec'] is not None}
    assert {'harbor.environment_and_setup', 'harbor.agent', 'harbor.verification_and_cleanup',
            'harbor.result.agent_setup'} <= stages
    assert sum(event['stage'] == 'harbor.result.agent_setup' for event in events) == 1
    assert not any(event['state'] == 'error' for event in events)


def test_actor_installation_runs_in_worker_and_keeps_last_sync(tmp_path, monkeypatch):
    import importlib
    from harborrl.profiling import sinks

    class BaseActor:
        def init(self, args, role):
            self.args = args
            self.optimizer = SimpleNamespace(step=lambda: 5)
            return 2

        def train(self, rollout_id, data):
            assert self.optimizer.step() == 5
            return data

        def update_weights(self):
            return 'synced'

        def save_model(self, rollout_id):
            return 'saved'

    for name in ('slime', 'slime.backends', 'slime.backends.megatron_utils'):
        install_module(monkeypatch, name)
    install_module(monkeypatch, 'slime.backends.megatron_utils.actor', MegatronTrainRayActor=BaseActor)
    monkeypatch.delitem(sys.modules, 'harborrl.backends.slime_v032.profile_actor', raising=False)
    module = importlib.import_module('harborrl.backends.slime_v032.profile_actor')
    monkeypatch.setattr(module, 'install_slime_logging', lambda: None)
    monkeypatch.setattr(module, 'install_slime_timers', lambda: None)
    installs = []
    monkeypatch.setattr(module, 'install_training_boundaries', installs.append)
    monkeypatch.setattr(sinks, 'install_slime_logging', lambda: None)
    monkeypatch.setenv('RUN_DIR', str(tmp_path))
    monkeypatch.setenv('HARBORRL_PROFILING', json.dumps(validate()))
    install_module(monkeypatch, 'torch', cuda=SimpleNamespace(is_available=lambda: False))
    actor = module.ProfiledActor()
    actor._rank = 0
    assert actor.init(SimpleNamespace(), 'actor') == 2
    assert installs == [actor.optimizer]
    assert actor.train(2, {'data': True}) == {'data': True}
    assert actor.update_weights() == 'synced'
    assert actor.save_model(2) == 'saved'
    events = journal(tmp_path)
    sync = next(event for event in events if event['stage'] == 'training.weight_sync' and event['state'] == 'end')
    assert sync['context']['rollout_id'] == 2
    assert sync['process']['role'] == 'actor'
    actor._rank = 1
    actor.init(SimpleNamespace(), 'actor')
    actor.train(3, {})
    assert not any(event['context'].get('rollout_id') == 3 for event in journal(tmp_path))
    sys.modules.pop('harborrl.backends.slime_v032.profile_actor', None)


def test_scheduled_trace_teardown_preserves_training_error(tmp_path, monkeypatch):
    from harborrl.profiling.detailed import device_capture
    calls = []

    class Profiler:
        def start(self):
            calls.append('start')

        def stop(self):
            calls.append('stop')

        def export_chrome_trace(self, path):
            calls.append('export')
            raise OSError('diagnostic sink unavailable')

    install_module(monkeypatch, 'torch', cuda=SimpleNamespace(is_available=lambda: False),
                   profiler=SimpleNamespace(profile=lambda **kwargs: Profiler(),
                                            ProfilerActivity=SimpleNamespace(CPU='CPU')))
    settings = validate({'mode': 'detailed', 'trace': {'pytorch': True, 'rollouts': [4]}})
    with scope(root=tmp_path, settings=settings, role='actor', rank=0):
        with device_capture(3):
            assert not calls
        with pytest.raises(RuntimeError, match='original'):
            with device_capture(4):
                raise RuntimeError('original')
    assert calls == ['start', 'stop', 'export']
    assert any(event['attributes'].get('capability') == 'pytorch' for event in journal(tmp_path))


def test_sglang_trace_stops_after_failed_rollout(tmp_path, monkeypatch):
    from harborrl.profiling.detailed import sglang_capture
    calls = []
    engine = SimpleNamespace(start_profile=SimpleNamespace(remote=lambda **kwargs: calls.append('start')),
                             stop_profile=SimpleNamespace(remote=lambda: calls.append('stop')))
    manager = SimpleNamespace(get_updatable_engines_and_lock=SimpleNamespace(remote=lambda: ([engine],)))
    install_module(monkeypatch, 'ray', get=lambda value: value)
    with scope(root=tmp_path, settings=validate({'mode': 'detailed', 'trace': {'sglang': True, 'rollouts': [8]}})):
        with pytest.raises(RuntimeError):
            with sglang_capture(manager, 8):
                raise RuntimeError('rollout failed')
    assert calls == ['start', 'stop']


def test_request_metrics_propagate_to_slime_sample():
    from harborrl.profiling.inference import attach_sample
    sample = SimpleNamespace(prefix_cache_info=SimpleNamespace(cached_tokens=0, total_prompt_tokens=0))
    attach_sample(sample, {'queue_time': .25, 'cached_tokens': 7, 'input_token_count': 12})
    assert sample.trace['events'][0]['attrs']['queue_time'] == .25
    assert sample.prefix_cache_info.cached_tokens == 7
    assert sample.prefix_cache_info.total_prompt_tokens == 12


def test_service_runtime_and_spawned_shard_propagate_settings(tmp_path):
    from harborrl.rollout.runtime import RolloutRuntimeConfig, _shard_service_environment
    from test_gateway_auto_shards import shard_environment as make_environment

    env = make_environment(tmp_path)
    env['HARBORRL_PROFILING'] = json.dumps(validate({'rank_scope': 'all'}))
    config = RolloutRuntimeConfig.from_environment(env, endpoint='http://serving:30000', concurrency_limit=2, group_size=2)
    assert config.profiling['rank_scope'] == 'all'
    assert json.loads(config.environment()['HARBORRL_PROFILING']) == config.profiling
    assert json.loads(_shard_service_environment(config, 'gw2')['HARBORRL_PROFILING']) == config.profiling
