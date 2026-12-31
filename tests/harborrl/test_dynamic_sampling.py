"""CPU contracts for native whole-group sampling. No serving process or Slime required."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_native_contracts import make_ir
from test_native_training import native_config
from test_slime_v032_exporter import real_evidence, reidentify

from harborrl.backends.slime_v032 import hub_rollout_client, rollout, rollout_service_client
from harborrl.backends.slime_v032.converter import convert_samples_to_train_data
from harborrl.backends.slime_v032.dynamic_sampling import BUDGET_ENV
from harborrl.backends.slime_v032.loss import clipped_pg_loss_pure
from harborrl.config import launch_plan, load_config
from harborrl.export.validate import token_weight
from harborrl.platform.hub_train import rollout_environment
from harborrl.rollout.generations import (
    ACTIVE_GENERATION, GenerationJournal, generation_batch_id, generation_group_id,
)
from harborrl.rollout.harbor_job.reliability import RetryableRolloutFailure
from harborrl.trajectories.native import RewardProfile, digest, publish, read_json


class Source:
    def __init__(self, indexes=(7, 3, 12, 1)):
        self.calls = []
        self.indexes = indexes

    def get_samples(self, count):
        self.calls.append(count)
        return [[SimpleNamespace(group_index=i, index=2 * i + slot, Status=SimpleNamespace(COMPLETED='done'),
                                 metadata={'native_task': {'id': f'task-{i}', 'revision': '1', 'path': 'task',
                                           'task_digest': f'digest-{i}', 'reward_profile': {'key': 'reward'}}})
                 for slot in range(2)] for i in self.indexes[:count]]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    for key in ('HARBORRL_HUB_ENV_FILE', 'HARBORRL_ROLLOUT_SERVICE_URL', 'HARBORRL_HUB_TASK_PATH_MAP',
                'HARBORRL_NATIVE_GENERATION_POLICY', 'HARBORRL_MATH_ALGORITHM', 'HARBORRL_EXECUTION_BACKEND',
                'HARBORRL_CONSISTENCY', 'HARBORRL_PROFILING'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('RUN_DIR', str(tmp_path))
    monkeypatch.setenv('RUN_ID', 'run')
    monkeypatch.setenv('HARBORRL_CONSISTENCY_MODE', 'off')
    monkeypatch.setenv(BUDGET_ENV, '2')
    monkeypatch.setenv('HARBORRL_NATIVE_SANDBOX', '{"runtime":"sandbox"}')
    monkeypatch.setenv('HARBORRL_HUB_URL', 'http://hub.invalid')
    monkeypatch.setenv('HARBORRL_HUB_SERVING_ENDPOINT', 'http://engine.invalid')
    monkeypatch.setenv('HARBORRL_HUB_HF_CKPT', 'checkpoint')
    monkeypatch.setenv('HARBORRL_HUB_MAX_OUTPUT_TOKENS', '64')
    args = SimpleNamespace(rollout_batch_size=2, n_samples_per_prompt=2, global_batch_size=4,
                           advantage_estimator='grpo', rollout_max_response_len=64,
                           sglang_router_ip='router.invalid', sglang_router_port=80)
    (tmp_path / 'policy-pool.json').write_text(json.dumps({'weight_version': '1'}))
    yield SimpleNamespace(args=args, source=Source(), root=tmp_path,
                          journal=tmp_path / 'rollout-generations' / 'rollout-3')
    rollout.close_runtime()


def generate(case, runner=None, factory=SimpleNamespace):
    return rollout.generate_rollout(case.args, 3, case.source, runner=runner,
                                    output_factory=factory, sample_factory=SimpleNamespace)


def trajectory(root, index, slot, reward, *, version='1', generation=0, attempt=None):
    name = f'{index}-{slot}-{generation}'
    ir = real_evidence(make_ir(root, name, reward, nturns=slot + 1))
    group = generation_group_id(3, generation, index)
    return reidentify(ir, batch_id=generation_batch_id(3, generation), group_id=group,
                      slot_id=str(slot), task_digest=f'digest-{index}', policy_version=version,
                      trajectory_id=f'{group}-s{slot}', attempt_id=attempt or name)


class Hub:
    """Exercise real Hub request, status, shared IR load and generation validation."""
    run_id = 'run'
    poll_interval = 0

    def __init__(self, case, monkeypatch):
        self.root = case.root
        self.version = '9'
        self.requests = {}
        self.waves = []
        self.rewards = {7: (1, 1), 3: (0, 1), 12: (0, 0), 1: (0.25, 0.75)}
        monkeypatch.setattr(hub_rollout_client, 'client_from_environment', lambda: self)
        monkeypatch.setattr(rollout_service_client, 'fetch_pool_states', self.states)

    def states(self, router):
        return [{'endpoint': 'engine', 'healthy': True, 'weight_version': self.version}]

    def submit_attempt(self, request):
        task = f'job-{len(self.requests)}'
        self.requests[task] = request
        return task

    def task_status(self, tasks):
        self.waves.append(len(tasks))
        results = {}
        for task in sorted(tasks, reverse=True):
            req = self.requests[task]
            index, slot = req['group_index'], int(req['slot_id'])
            generation = int(req['batch_id'].split('-')[-1])
            ir = trajectory(self.root, index, slot, self.rewards[index][slot], version=req['policy_version'],
                            generation=generation, attempt=f'{task}-{slot}')
            path = publish(self.root / f'{task}.json', ir)
            results[task] = {'status': 'completed', 'result': {'success': True, 'result': {
                'ir_path': str(path), 'ir_sha256': digest(ir), 'reward': 1}}}
        return {'tasks': results}


def test_hub_sandbox_replacements_export_and_loss(setup, monkeypatch):
    hub = Hub(setup, monkeypatch)
    setup.args.rollout_max_response_len = 128  # Hub retains its own existing limit of 64.
    output = generate(setup)
    assert setup.args.rollout_max_response_len == 128
    assert all(req['max_output_tokens'] == 64 for req in hub.requests.values())
    assert setup.source.calls == [4] and hub.waves == [4, 2, 2]
    assert all(req['sandbox'] == {'runtime': 'sandbox'} and req['policy_version'] == '9'
               for req in hub.requests.values())
    assert [req['group_index'] for req in hub.requests.values()] == [7, 7, 3, 3, 12, 12, 1, 1]
    assert output.metrics['native_policy_version'] == '9'
    assert output.metrics['native_group_count'] == 2 and output.metrics['native_trajectory_count'] == 4
    assert [len(group) for group in output.samples] == [3, 3]
    assert setup.args.global_batch_size == 4
    samples = [sample for group in output.samples for sample in group]
    assert all(sample.weight_versions == ['9'] for sample in samples)
    assert [s.index for s in samples] == list(range(6))
    data = convert_samples_to_train_data(setup.args, output.samples)
    assert data['rollout_ids'] == [12, 13, 13, 14, 15, 15]
    assert data['raw_reward'] == [0, 1, 1, 0.25, 0.75, 0.75]
    assert data['rewards'] == [-0.5, 0.5, 0.5, -0.25, 0.25, 0.25]
    assert data['rollout_log_probs'] == [[-0.2, -0.3]] * 6
    assert data['rollout_mask_sums'] == [2, 4, 4, 2, 4, 4]
    assert data['truncated'] == [0] * 6
    loss = 0
    for old, adv, total in zip(data['rollout_log_probs'], data['rewards'], data['rollout_mask_sums'], strict=True):
        new = [p + math.log(1.1) if adv > 0 else p for p in old]
        loss += clipped_pg_loss_pure(new, old, [adv] * len(old), [token_weight(2, total)] * len(old))
    assert loss / 2 == pytest.approx(-0.01875)
    fixed = read_json(setup.journal / 'inputs.json')
    assert fixed['policy_version'] == '9'
    assert fixed['inputs']['sampling']['max_new_tokens'] == 64
    assert [g['group_index'] for g in fixed['inputs']['candidates']] == [7, 3, 12, 1]
    selected = read_json(setup.journal / 'selected.json')
    assert selected['input_sha256'] == digest(fixed)
    assert [g[0]['group_id'] for g in selected['identities']] == [generation_group_id(3, 0, i) for i in (3, 1)]
    record = read_json(setup.journal / 'generation-0/dynamic-sampling.json')
    assert [d['kept'] for d in record['decisions']] == [False, True, False, True]
    assert record['metrics'] == {'dynamic_sampling_attempted': 4, 'dynamic_sampling_filtered': 2,
                                 'dynamic_sampling_kept': 2, 'dynamic_sampling_exhausted': 0}
    assert record['metrics'].items() <= output.metrics.items()
    with pytest.raises(ValueError, match='already exists'):
        generate(setup)
    assert setup.source.calls == [4]


@pytest.mark.parametrize('budget', [None, '0'])
def test_disabled_preserves_uniform_groups_and_old_runner(setup, monkeypatch, budget):
    if budget is None:
        monkeypatch.delenv(BUDGET_ENV)
    else:
        monkeypatch.setenv(BUDGET_ENV, budget)

    async def runner(args, groups, version):
        assert version is None
        return [[trajectory(setup.root, g[0].group_index, s, 0) for s in range(2)] for g in groups]

    output = generate(setup, runner)
    assert setup.source.calls == [2] and not setup.journal.exists()
    assert output.metrics['native_reward_std'] == 0
    assert not any(k.startswith('dynamic_sampling') for k in output.metrics)


@pytest.mark.parametrize('fault', [None, 'before', 'after', 'lock'])
def test_zero_budget_hub_sandbox_locks_before_dispatch_and_selection(setup, monkeypatch, fault):
    monkeypatch.delenv(BUDGET_ENV)
    hub = Hub(setup, monkeypatch)
    setup.args.rollout_max_response_len = 128
    monkeypatch.setattr(rollout, 'runtime_config_from_args', lambda _: pytest.fail('embedded runtime'))
    probes = []

    def states(router):
        probes.append(len(hub.requests))
        if (fault == 'before' and len(probes) == 2) or (fault == 'after' and hub.requests):
            hub.version = '10'
        if fault == 'lock' and hub.requests:
            (setup.root / 'policy-pool.json').write_text('{"weight_version":"10"}')
        return hub.states(router)

    monkeypatch.setattr(rollout_service_client, 'fetch_pool_states', states)
    if fault:
        with pytest.raises((RuntimeError, ValueError), match='version mismatch|lock changed'):
            generate(setup)
        assert (setup.journal / 'generation-0/failed.json').is_file()
        assert not (setup.journal / 'selected.json').exists()
    else:
        output = generate(setup)
        assert output.metrics['native_policy_version'] == '9'
        assert not any(name.startswith('dynamic_sampling') for name in output.metrics)
        selected = read_json(setup.journal / 'selected.json')
        assert [g[0]['task_digest'] for g in selected['identities']] == ['digest-7', 'digest-3']
    assert probes == ([0, 0] if fault == 'before' else [0, 0, 4])
    assert setup.source.calls == [2]
    assert len((setup.root / 'policy-pool-history.jsonl').read_text().splitlines()) == 1
    assert read_json(setup.journal / 'inputs.json')['inputs']['sampling']['max_new_tokens'] == 64


@pytest.mark.parametrize('uniform', [True, False])
def test_exhaustion_never_selects_partial_or_uniform_batch(setup, monkeypatch, uniform):
    hub = Hub(setup, monkeypatch)
    monkeypatch.setenv(BUDGET_ENV, '1')
    if uniform:
        hub.rewards[3] = (0, 0)
    with pytest.raises(RuntimeError, match='budget exhausted after 3'):
        generate(setup)
    assert setup.source.calls == [3] and hub.waves == [4, 2]
    metrics = read_json(setup.journal / 'generation-0/dynamic-sampling.json')['metrics']
    assert metrics['dynamic_sampling_exhausted'] == 1 and metrics['dynamic_sampling_kept'] == int(not uniform)
    assert not (setup.journal / 'selected.json').exists()
    assert (setup.journal / 'generation-0/failed.json').exists()


@pytest.mark.parametrize('fault', ['uniform-corrupt', 'nan', 'duplicate', 'attempt', 'wrong-group', 'old',
                                   'stale', 'missing', 'swapped', 'mixed-run', 'export', 'lock'])
def test_bad_candidates_and_finalization_never_select(setup, fault):
    async def runner(args, groups, version):
        result = [[trajectory(setup.root, g[0].group_index, s, 0 if g[0].group_index == 7 else s)
                   for s in range(2)] for g in groups]
        ir = result[0][0]
        if fault == 'uniform-corrupt':
            ir['turns'][0]['logprobs'][0] = 1.0
        elif fault == 'nan':
            ir['evaluation']['training_reward'] = float('nan')
        elif fault == 'duplicate' and len(groups) == 1:
            reidentify(ir, trajectory_id=f'{generation_group_id(3, 0, 7)}-s0')
        elif fault == 'attempt':
            reidentify(ir, attempt_id='3-0-0')
        elif fault == 'wrong-group':
            return list(reversed(result))
        elif fault == 'old':
            reidentify(ir, batch_id='rollout-3-generation-1')
        elif fault == 'stale':
            reidentify(ir, policy_version='8')
        elif fault == 'missing':
            result[0].pop()
        elif fault == 'swapped':
            result[0].reverse()
        elif fault == 'mixed-run':
            reidentify(ir, run_id='different')
        return result

    def finalize(**fields):
        if fault == 'export':
            raise ValueError('output construction failed')
        if fault == 'lock':
            (setup.root / 'policy-pool.json').write_text('{"weight_version":"8"}')
        return SimpleNamespace(**fields)

    with pytest.raises(ValueError):
        generate(setup, runner, finalize)
    assert not (setup.journal / 'selected.json').exists()
    assert (setup.journal / 'generation-0/failed.json').exists()


@pytest.mark.parametrize('after', [1, 3])
def test_live_pool_drift_rejected_before_refill_or_selection(setup, monkeypatch, after):
    hub = Hub(setup, monkeypatch)
    status = hub.task_status

    def drift(tasks):
        results = status(tasks)
        if len(hub.waves) == after:
            hub.version = '10'
        return results

    monkeypatch.setattr(hub, 'task_status', drift)
    with pytest.raises(RuntimeError, match='version mismatch'):
        generate(setup)
    assert len(hub.waves) == after
    assert not (setup.journal / 'selected.json').exists()


def test_retry_replays_frozen_candidates_with_new_hub_ids(setup, monkeypatch):
    hub = Hub(setup, monkeypatch)
    status = hub.task_status
    retries = []
    # Windows has no fcntl. Substitute only the POSIX seed-budget reservation.
    monkeypatch.setattr(GenerationJournal, 'reserve_rerun', lambda self, rid, gen: retries.append((rid, gen)))

    def retry(tasks):
        result = status(tasks)
        if len(hub.waves) == 2:
            raise RetryableRolloutFailure('settled infrastructure failure')
        return result

    monkeypatch.setattr(hub, 'task_status', retry)
    output = generate(setup)
    assert retries == [(3, 1)] and setup.source.calls == [4]
    assert hub.waves == [4, 2, 4, 2, 2]
    assert len({r['trajectory_id'] for r in hub.requests.values()}) == 14
    assert ACTIVE_GENERATION.get() is None
    old, new = [setup.journal / f'generation-{i}' for i in range(2)]
    assert read_json(old / 'reserved.json')['input_sha256'] == read_json(new / 'reserved.json')['input_sha256']
    assert not read_json(old / 'superseded.json')['export_allowed']
    selected = read_json(setup.journal / 'selected.json')
    assert selected['generation'] == 1
    assert all(s.metadata['native_ir']['identity']['batch_id'] == generation_batch_id(3, 1)
               for group in output.samples for s in group)


def test_training_reward_only_and_reproducible_order(setup, monkeypatch):
    profile = RewardProfile(scale=0.0)
    # The receipt contains artifact paths. Replay identical evidence in two journals.
    evidence = {i: [trajectory(setup.root, i, slot, slot) for slot in range(2)]
                for i in setup.source.indexes}
    for ir in evidence[7]:
        ir['evaluation'].update(profile.resolve(ir['evaluation']['raw_rewards']))
        reidentify(ir, reward_digest=profile.digest)
    outputs = []
    for replay in ('first', 'second'):
        root = setup.root / replay
        root.mkdir()
        (root / 'policy-pool.json').write_text('{"weight_version":"1"}')
        monkeypatch.setenv('RUN_DIR', str(root))
        source = Source()
        candidates = source.get_samples(4)
        for sample in candidates[0]:
            sample.metadata['native_task']['reward_profile'] = {'scale': 0.0}
        setup.source = SimpleNamespace(get_samples=lambda n: candidates[:n])

        async def runner(args, groups, version):
            return [deepcopy(evidence[group[0].group_index]) for group in groups]

        output = generate(setup, runner)
        assert output.metrics['dynamic_sampling_attempted'] == 3
        outputs.append(read_json(root / 'rollout-generations/rollout-3/selected.json'))
    assert outputs[0] == outputs[1]
    assert [g[0]['task_digest'] for g in outputs[0]['identities']] == ['digest-3', 'digest-12']


@pytest.mark.parametrize('value', ['-1', 'true', '1.5', '', '01', ' 2'])
def test_strict_environment_before_fetch(setup, monkeypatch, value):
    monkeypatch.setenv(BUDGET_ENV, value)
    with pytest.raises(ValueError, match=BUDGET_ENV):
        generate(setup)
    assert not setup.source.calls


def test_schema_and_ray_environment(tmp_path):
    from harborrl.data.harbor.native_inspector import inspect_native

    path, task = native_config(tmp_path)
    catalog = tmp_path / 'catalog.json'
    entries = read_json(catalog)
    entries[0]['task_digest'] = inspect_native(task)['task_digest']
    catalog.write_text(json.dumps(entries))
    assert BUDGET_ENV not in launch_plan(load_config(path))['environment']
    key = 'sampling.dynamic_sampling_max_extra_groups'
    plan = launch_plan(load_config(path, [f'{key}=5']))
    assert rollout_environment(plan['environment'])[BUDGET_ENV] == '5'
    assert plan['environment']['ROLLOUT_BATCH_SIZE'] == '1'
    for bad in ('true', '-1', '1.5', 'null'):
        with pytest.raises(ValueError, match='dynamic_sampling'):
            load_config(path, [f'{key}={bad}'])


def test_refuse_unsupported_dispatch_or_duplicate_pool_before_generation(setup, monkeypatch):
    monkeypatch.delenv('HARBORRL_HUB_URL')
    with pytest.raises(ValueError, match='Hub dispatch'):
        generate(setup)
    setup.args.advantage_estimator = 'ppo'
    with pytest.raises(ValueError, match='GRPO'):
        generate(setup)
    assert not setup.source.calls
    setup.args.advantage_estimator = 'grpo'
    setup.source = Source((7, 3, 7, 1))

    async def unexpected(*args):
        pytest.fail('invalid pool dispatched')

    with pytest.raises(ValueError, match='duplicate candidate'):
        generate(setup, unexpected)


def test_generation_attempt_limit_also_bounds_complete_waves(setup, monkeypatch):
    hub = Hub(setup, monkeypatch)
    monkeypatch.setenv('HARBORRL_NATIVE_GENERATION_POLICY', '{"max_attempts_per_rollout":7}')
    with pytest.raises(RuntimeError, match='budget exhausted after 3'):
        generate(setup)
    assert setup.source.calls == [3] and hub.waves == [4, 2]
    assert not (setup.journal / 'selected.json').exists()


@pytest.mark.parametrize('fault', ['wrong-slot', 'failed-worker', 'duplicate-task'])
def test_hub_transport_failures_never_select(setup, monkeypatch, fault):
    hub = Hub(setup, monkeypatch)
    status = hub.task_status

    def invalid(tasks):
        response = status(tasks)
        if fault == 'wrong-slot':
            response['tasks']['job-0'] = response['tasks']['job-1']
        else:
            response['tasks']['job-0'] = {'status': 'failed'}
        return response

    if fault == 'duplicate-task':
        monkeypatch.setattr(hub, 'submit_attempt', lambda request: 'same')
    else:
        monkeypatch.setattr(hub, 'task_status', invalid)
    with pytest.raises(hub_rollout_client.HubRolloutError):
        generate(setup)
    assert (setup.journal / 'generation-0/failed.json').exists()
    assert not (setup.journal / 'selected.json').exists()


@pytest.mark.parametrize('fault', ['prompt', 'sample-index', 'task', 'size'])
def test_validate_even_unused_prefetched_inputs(setup, monkeypatch, fault):
    hub = Hub(setup, monkeypatch)
    candidates = setup.source.get_samples(4)
    if fault == 'prompt':
        candidates[-1][0].prompt = 'different'
    elif fault == 'sample-index':
        candidates[-1][0].index = candidates[0][0].index
    elif fault == 'task':
        candidates[-1][0].metadata['native_task']['revision'] = 'changed'
    else:
        candidates[-1].pop()
    setup.source = SimpleNamespace(get_samples=lambda count: candidates)
    with pytest.raises(ValueError):
        generate(setup)
    assert hub.requests == {} and not (setup.journal / 'selected.json').exists()


def test_hub_rejects_unrepresentable_reward_lock_without_dispatch(setup, monkeypatch):
    hub = Hub(setup, monkeypatch)
    candidates = setup.source.get_samples(4)
    for sample in candidates[1]:
        sample.metadata['native_task']['reward_profile'] = {'scale': 0.5}
    setup.source = SimpleNamespace(get_samples=lambda count: candidates)
    with pytest.raises(ValueError, match='default reward profile'):
        generate(setup)
    assert not hub.requests and not (setup.journal / 'selected.json').exists()
