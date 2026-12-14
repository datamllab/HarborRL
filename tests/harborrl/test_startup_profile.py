"""CPU-only driver startup and Hub pre-attempt profiling contracts."""
import json
import statistics
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from harborrl.deployment import hub_rollout_executor as hub
from harborrl.platform import profile_train as driver
from harborrl.profiling import Span, events, profiled
from harborrl.profiling.aggregate import Aggregator
from harborrl.rollout.harbor_job import coordinator
from harborrl.rollout.runtime import tokenizer_fingerprint
from harborrl.trajectories.native import RewardProfile
from test_profiling import fake_backend, journal, train_args


@pytest.fixture(autouse=True)
def local_writers(monkeypatch):
    monkeypatch.setattr(events, '_WRITERS', {})
    monkeypatch.setattr(events.socket, 'gethostname', lambda: 'worker')
    yield
    events.shutdown()


@pytest.fixture
def startup(tmp_path, monkeypatch):
    calls = []
    fake_backend(monkeypatch, calls, start=0)
    monkeypatch.setenv('RUN_DIR', str(tmp_path))
    monkeypatch.setenv('HARBORRL_PROFILING', json.dumps({'mode': 'metrics', 'resource_sampler': {'interval_sec': 0}}))
    monkeypatch.setenv('TENSORBOARD_DIR', '')
    args = train_args()
    args.num_rollout = 0
    args.check_weight_update_equal = True
    return args, calls


def children(rows, parent):
    outer, = [e for e in rows if e['stage'] == parent and e['state'] == 'end']
    nested = [e for e in rows if e.get('parent_span_id') == outer['span_id']]
    assert [e['state'] for e in nested] == ['begin', 'end'] * (len(nested) // 2)
    for begin, end in zip(nested[::2], nested[1::2]):
        assert begin['span_id'] == end['span_id']
        assert outer['start_monotonic'] <= end['start_monotonic'] <= end['monotonic_time'] <= outer['monotonic_time']
    return [e['stage'] for e in nested[::2]]


@pytest.mark.parametrize('offload,release,compare', [(True, False, True), (True, True, False), (False, False, False)])
def test_model_startup(tmp_path, startup, offload, release, compare):
    args, calls = startup
    args.offload_rollout, args.release_train, args.check_weight_update_equal = offload, release, compare
    driver.train(args, actor_cls=object)
    expected = ['placement', 'tracking', 'rollout_manager', 'training_models']
    if offload and not release:
        expected.append('onload_weights')
    expected.append('initial_weight_sync')
    if compare:
        expected.append('compare_weights')
        assert ('check_weights', (), {'action': 'compare'}) in calls
    if offload:
        expected.append('onload_kv')
    rows = journal(tmp_path)
    assert children(rows, 'startup.models') == ['startup.models.' + name for name in expected]
    assert not any(e['stage'] in ('iteration.weight_sync', 'training.weight_sync') for e in rows)
    assert [name for name, _, _ in calls].count('update_weights') == 1
    summary = Aggregator(tmp_path).scan()
    assert summary['startup']['startup.models']['count'] == 1 and not summary['rollouts']


def test_checked_sync_keeps_actor_and_iteration_events(tmp_path, startup, monkeypatch):
    args, calls = startup
    args.num_rollout = 1

    class Checked:
        def __init__(self, actor, manager, args):
            self.actor = actor

        def __getattr__(self, name):
            return getattr(self.actor, name)

        def update_weights(self):
            with events.scope(role='actor'), Span('training.weight_sync'):
                return self.actor.update_weights()

    monkeypatch.setitem(sys.modules, 'harborrl.consistency.train', SimpleNamespace(CheckedActorGroup=Checked))
    driver.train(args, actor_cls=object, checked=True)
    summary = Aggregator(tmp_path).scan()
    rollout, = summary['rollouts']
    assert summary['startup']['training.weight_sync']['count'] == 1
    assert rollout['stages']['training.weight_sync']['count'] == 1
    assert rollout['stages']['iteration.weight_sync']['count'] == 1
    assert 'startup.models.initial_weight_sync' not in rollout['stages']
    assert sum(name == 'update_weights' for name, _, _ in calls) == 2


def test_model_startup_failure(tmp_path, startup, monkeypatch):
    args, calls = startup
    failure = RuntimeError('private-error')

    def fail_compare(value):
        if value[0] == 'check_weights':
            raise failure
        return value

    monkeypatch.setattr(sys.modules['ray'], 'get', fail_compare)
    with pytest.raises(RuntimeError) as caught:
        driver.train(args, actor_cls=object)
    assert caught.value is failure
    assert [name for name, _, _ in calls] == ['onload_weights', 'update_weights', 'check_weights', 'dispose']
    rows = journal(tmp_path)
    assert [e['stage'] for e in rows if e['state'] == 'error'] == ['startup.models.compare_weights', 'startup.models']
    assert 'private-error' not in json.dumps(rows)


class Tokenizer:
    def get_vocab(self):
        return {'private-token': 1}

    def apply_chat_template(self, messages, **kwargs):
        return [1]


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, '_entry_pid', None)
    monkeypatch.setenv('HARBORRL_HUB_INVALID_TOOL_JSON', 'strict')
    calls = []

    def load(checkpoint, *, trust_remote_code):
        assert checkpoint == 'private-checkpoint' and trust_remote_code
        calls.append('load')
        return Tokenizer()

    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load)))

    def server(gateway, **kwargs):
        calls.append(gateway)
        return SimpleNamespace(server_address=('private-host', 1234), serve_forever=lambda: None,
                               shutdown=lambda: calls.append('shutdown'), server_close=lambda: calls.append('close'))

    monkeypatch.setattr(hub, 'make_server', server)

    @profiled('rollout.attempt')
    async def attempt(identity, *, root, reward_profile, **kwargs):
        calls.append((identity, reward_profile))
        root.mkdir(parents=True, exist_ok=False)
        ir = {'evaluation': {'training_reward': 1.0}}
        (root / 'trajectory.v2.json').write_text(json.dumps(ir), encoding='utf-8')
        return ir

    monkeypatch.setattr(coordinator, 'run_attempt', attempt)
    tok, tpl = tokenizer_fingerprint(Tokenizer())

    def execute(index=0, mode='metrics', root=tmp_path, **overrides):
        monkeypatch.setenv('HARBORRL_HUB_ATTEMPT_MIRROR', str(root / 'mirror'))
        executor = hub.RolloutExecutor(run_root=root / 'local', task_path='private-task',
                                       profile={'model': 'private-model'}, runner_python='python',
                                       source_dir='.', gateway_host='private-host', log=lambda _: None)
        request = dict(task_id=f'task-{index}', rollout_id=7, batch_id='rollout-7', task_digest='digest',
                       policy_version='v1', serving_endpoint='http://private-endpoint', hf_ckpt='private-checkpoint',
                       tokenizer_digest=tok, template_digest=tpl, profiling={'root': str(root), 'settings': {'mode': mode}})
        return executor.execute({**request, **overrides})

    return execute, calls


def test_hub_first_and_next(tmp_path, worker):
    execute, calls = worker
    assert execute()['reward'] == 1.0
    assert execute(1, reward_profile={'scale': 2.0})['success']
    assert calls[::5] == ['load', 'load']
    assert calls[1].backend.tokenizer is not calls[6].backend.tokenizer
    assert calls[1].registry is not calls[6].registry
    assert calls[2][1] == RewardProfile() and calls[7][1] == RewardProfile(scale=2.0)
    assert calls[3:5] == calls[8:10] == ['shutdown', 'close']
    rows = journal(tmp_path)
    assert 'private-' not in json.dumps(rows) and tmp_path.name not in json.dumps(rows)
    parents = [e for e in rows if e['stage'] == 'rollout.hub_attempt' and e['state'] == 'begin']
    assert [e['attributes']['first_in_process'] for e in parents] == [True, False]
    for index, parent in enumerate(parents):
        group = [e for e in rows if parent['span_id'] in (e['span_id'], e['parent_span_id'])]
        assert all(e['context']['rollout_id'] == 7 and e['process']['role'] == 'hub_worker' for e in group)
        assert group[-2]['context']['attempt_id'] == f'task-{index}-0'
        expected = ['import_asyncio', 'prepare', 'import_registry', 'select_model', 'endpoint',
                    'import_transformers', 'tokenizer_load', 'import_runtime', 'tokenizer_fingerprint',
                    'import_sglang_backend', 'backend', 'gateway', 'import_coordinator', 'prepare_attempt']
        assert children(group, 'rollout.hub_attempt') == ['rollout.hub.' + name for name in expected] + ['rollout.attempt']
    rollout, = Aggregator(tmp_path).scan()['rollouts']
    assert rollout['attempt_count'] == 2 and not rollout['open_spans']


@pytest.mark.parametrize('key,stage', [('tokenizer_digest', 'tokenizer_fingerprint'),
                                       ('template_digest', 'tokenizer_fingerprint'),
                                       ('audited_raw_logprobs', 'backend'), ('policy_version', 'prepare_attempt')])
def test_hub_rejects_before_attempt(tmp_path, worker, key, stage):
    execute, calls = worker
    with pytest.raises(ValueError):
        execute(**{key: '' if key == 'policy_version' else 'private-mismatch'})
    rows = journal(tmp_path)
    assert [e['stage'] for e in rows if e['state'] == 'error'] == ['rollout.hub.' + stage, 'rollout.hub_attempt']
    assert 'private-' not in json.dumps(rows)
    if key == 'policy_version':
        assert calls[-2:] == ['shutdown', 'close']
    else:
        assert calls == ['load']


@pytest.mark.parametrize('backend', [{'synthetic': True}, {'backend': object()}])
def test_hub_without_live_tokenizer(tmp_path, worker, backend):
    execute, calls = worker
    assert execute(**backend)['success'] and 'load' not in calls
    stages = children(journal(tmp_path), 'rollout.hub_attempt')
    assert 'rollout.hub.tokenizer_load' not in stages and 'rollout.hub.import_transformers' not in stages
    assert ('rollout.hub.import_synthetic' in stages) == ('synthetic' in backend)
    assert stages[-1] == 'rollout.attempt'


def test_off_mode(tmp_path, startup, worker, monkeypatch):
    args, calls = startup
    monkeypatch.setenv('HARBORRL_PROFILING', '{"mode":"off"}')
    driver.train(args, actor_cls=object)
    execute, worker_calls = worker
    assert execute(mode='off')['success']
    assert calls and worker_calls[0] == 'load' and not journal(tmp_path)


def test_cpu_span_cost(tmp_path, startup, worker, monkeypatch):
    """Alternate identical CPU workloads with and without the new child spans."""
    args, _ = startup
    execute, _ = worker
    monkeypatch.setattr(driver, 'LiveAggregator', nullcontext)
    monkeypatch.setattr(driver, 'atomic_json', lambda *args: None)
    variants = ('parent_only', 'segmented')
    samples = 20

    def measure(stage, **attributes):
        if stage.startswith(('startup.models.', 'rollout.hub.')) and variant == 'parent_only':
            return nullcontext()
        return Span(stage, **attributes)

    monkeypatch.setattr(driver, 'Span', measure)
    monkeypatch.setattr(hub, 'Span', measure)
    for index in range(samples + 1):  # Discard the first pair (imports and writer creation).
        for variant in variants if index % 2 == 0 else reversed(variants):
            root = tmp_path / variant
            monkeypatch.setenv('RUN_DIR', str(root))
            driver.train(args, actor_cls=object)
            assert execute(index, root=root)['success']

    report = {}
    for variant in variants:
        rows = journal(tmp_path / variant)
        assert not any(e['writer_dropped_events'] for e in rows)
        models = [e['duration_sec'] for e in rows if e['stage'] == 'startup.models' and e['state'] == 'end']
        starts = {e['span_id']: e['monotonic_time'] for e in rows
                  if e['stage'] == 'rollout.hub_attempt' and e['state'] == 'begin'}
        gaps = [e['monotonic_time'] - starts[e['parent_span_id']] for e in rows
                if e['stage'] == 'rollout.attempt' and e['state'] == 'begin']
        assert len(models) == len(gaps) == samples + 1
        assert any(e['stage'].startswith('rollout.hub.') for e in rows) == (variant == 'segmented')
        report[variant] = {'samples': samples, 'events_per_pair': len(rows) // (samples + 1),
                           'startup_models_ms': round(statistics.median(models[1:]) * 1000, 4),
                           'hub_to_attempt_ms': round(statistics.median(gaps[1:]) * 1000, 4)}
    print(json.dumps(report, sort_keys=True))
