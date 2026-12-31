"""CPU-only Slime driver, real loss, sharded model and managed-engine fakes."""
import importlib
import json
import sys
from types import SimpleNamespace as NS

import pytest
from test_profiling import fake_backend, install_module, train_args

from harborrl.backends.slime_v032 import update_observer
from harborrl.backends.slime_v032.launcher import hook_arguments
from harborrl.backends.slime_v032.loss import loss_function
from harborrl.platform import final_pool, policy_pool, profile_train
from harborrl.platform.update_report import UpdateReport
from harborrl.trajectories.native import read_json


HOSTS = tuple(f'10.1.0.{i}' for i in range(1, 5))
URLS = [f'http://{host}:{port}' for host in HOSTS for port in (30000, 30001)]


def remote(fn):
    return NS(remote=fn)


def pool(version):
    return [dict(endpoint=url, healthy=True, weight_version=str(version)) for url in URLS]


def manager_for(version, events):
    engines = [NS(get_url=remote(lambda url=url: url), health_generate=remote(lambda timeout: True),
                  get_weight_version=remote(lambda: version)) for url in reversed(URLS)]

    def snapshot():
        events.append('read')
        return engines, None, 0, [4] * 8, list(range(0, 32, 4)), [None] * 8
    return NS(get_updatable_engines_and_lock=remote(snapshot)), engines


def placement_args():
    args = train_args()
    hooks = hook_arguments()
    vars(args).update({flag[2:].replace('-', '_'): value for flag, value in zip(hooks[::2], hooks[1::2])})
    vars(args).update(num_rollout=3, start_rollout_id=0, actor_num_nodes=4, actor_num_gpus_per_node=8,
                      tensor_model_parallel_size=4, context_parallel_size=1, pipeline_model_parallel_size=1,
                      use_distributed_optimizer=True, update_weights_interval=1, advantage_estimator='grpo',
                      num_steps_per_rollout=1, n_samples_per_prompt=2, rollout_batch_size=4,
                      eps_clip=0.2, rollout_num_gpus=32, rollout_num_gpus_per_engine=4, harborrl_ray_hosts=HOSTS)
    return args


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'mixed', 'unhealthy', 'stale', 'wrong_update', 'late', 'foreign'])
def test_final_engine_failure_preserves_history(tmp_path, monkeypatch, fault):
    monkeypatch.setenv('RUN_DIR', str(tmp_path))
    policy_pool.publish_pool(pool(3))
    manager, engines = manager_for(4, [])
    if fault == 'missing':
        engines.pop()
    elif fault == 'duplicate':
        engines[-1] = engines[0]
    elif fault == 'mixed':
        engines[-1].get_weight_version = remote(lambda: '3')
    elif fault == 'unhealthy':
        engines[-1].health_generate = remote(lambda timeout: 1)
    elif fault == 'stale':
        for engine in engines:
            engine.get_weight_version = remote(lambda: 3)
    elif fault == 'foreign':
        engines[-1].get_url = remote(lambda: 'http://outside.invalid:31000')
    now, waits = [0], []
    monkeypatch.setattr(final_pool, 'time', NS(monotonic=lambda: now[0]))

    def get(ref, timeout):
        waits.append(timeout)
        now[0] += 8 if fault == 'late' else 1
        return ref

    with pytest.raises(RuntimeError, match='final pool'):
        final_pool.publish_final_pool(placement_args(), manager, tmp_path, get,
                                      expected=5 if fault == 'wrong_update' else None)
    if fault == 'late':
        assert waits == [30, 22, 14, 6]
    assert read_json(tmp_path / 'policy-pool.json')['weight_version'] == '3'
    assert len((tmp_path / 'policy-pool-history.jsonl').read_text().splitlines()) == 1


def test_rank_and_tp_dp_coverage(tmp_path, monkeypatch):
    monkeypatch.setenv('HARBORRL_STRICT_UPDATE_CHECK', '1')
    args = placement_args()
    args.num_steps_per_rollout = 2
    with pytest.raises(ValueError, match='one step'):
        UpdateReport(args, tmp_path, False)
    args.num_steps_per_rollout = 1
    report = UpdateReport(args, tmp_path, False)
    with pytest.raises(RuntimeError, match='no completed'):
        report.require_verified()
    from harborrl.platform.update_report import _placement
    grid = [dict(world=32, tp=4, dp=8, tp_rank=i % 4, dp_rank=i // 4, node=i // 8) for i in range(32)]
    assert _placement(grid, 32, 4, 8, True)
    assert not _placement(grid[:-1], 32, 4, 8, True)
    for mutation in (dict(node=1), dict(tp_rank=0), dict(dp_rank=4)):
        assert not _placement([*grid[:-1], {**grid[-1], **mutation}], 32, 4, 8, True)


@pytest.mark.parametrize('case', ['normal', 'zero', 'masked', 'no_intersection', 'no_ownership', 'no_loss',
                                  'default', 'readback_only', 'mixed_final', 'train_error'])
def test_real_actor_loss_step_and_last_sync(tmp_path, monkeypatch, case):
    torch = pytest.importorskip('torch')
    args, events = placement_args(), []
    strict = case not in ('default', 'readback_only')
    readback = strict or case == 'readback_only'
    if case not in ('normal', 'zero'):
        args.num_rollout = 1
    monkeypatch.setenv('RUN_DIR', str(tmp_path))
    monkeypatch.setenv('HARBORRL_PROFILING', '{"mode":"off"}')
    monkeypatch.setenv('HARBORRL_STRICT_UPDATE_CHECK', '1' if strict else '0')
    monkeypatch.setenv('HARBORRL_FINAL_POOL_READBACK', '1' if case == 'readback_only' else '0')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    fake_backend(monkeypatch, [], start=0)
    # The generic timeline fixture schedules every action. This loop has no evaluation.
    sys.modules['slime.utils.misc'].should_run_periodic_action = lambda _, interval, *a: interval is not None
    ray = sys.modules['ray']
    ray.get = lambda ref, timeout=None: ref
    current = NS(rank=0)
    ray.util = NS(get_node_ip_address=lambda: HOSTS[current.rank // 8])
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: current.rank)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 32)
    install_module(monkeypatch, 'megatron')
    install_module(monkeypatch, 'megatron.core', mpu=NS(
        get_tensor_model_parallel_world_size=lambda: 4, get_data_parallel_world_size=lambda: 8,
        get_tensor_model_parallel_rank=lambda: current.rank % 4, get_data_parallel_rank=lambda: current.rank // 4))
    install_module(monkeypatch, 'slime.backends')
    install_module(monkeypatch, 'slime.backends.megatron_utils')
    install_module(monkeypatch, 'slime.backends.megatron_utils.loss',
                   get_log_probs_and_entropy=lambda logits, **kw: (None, {'log_probs': [logits]}))

    class Actor:
        def init(self, args, rank):
            self.args = args
            self.weight_updater = NS(weight_version=0)
            p = self.param = torch.nn.Parameter(torch.zeros(4, device='cpu'))
            self.model = [NS(named_parameters=lambda: [('weight', p)])]
            self.optimizer = NS(step=self.step, model_param_gbuf_map={} if case == 'no_ownership' else {p: True},
                                _get_model_param_range_map=lambda _: {'param': NS(start=2, end=4)})

        def step(self):
            events.append('step')
            if case == 'train_error':
                raise RuntimeError('original optimizer error')
            p = self.param
            with torch.no_grad():
                p[0] += 1  # Always changes outside the owned slice.
                if case == 'no_intersection':
                    p[3] += 1  # Masked out, so this change is insufficient.
                else:
                    p[2:] -= 0.01 * p.grad[2:]
            norm = p.grad.norm().item()
            p.grad = None  # The observer must have taken a real pre-step snapshot.
            return True, norm, 0

        def train(self, rollout, data):
            current.rank = self._rank
            active = 0. if case in ('zero', 'masked') else .5
            data = dict(unconcat_tokens=[], total_lengths=[2], response_lengths=[2], rollout_mask_sums=[1],
                        rollout_log_probs=[torch.zeros(2)], advantages=[torch.tensor([active, 1.])],
                        loss_masks=[torch.tensor([1, 0])])
            if case != 'no_loss':
                loss, metrics = loss_function(args, data, self.param[2:], None)
                assert metrics['native_token_count'].item() == 1
                loss.backward()
            else:
                self.param.grad = torch.ones_like(self.param)
            result = self.optimizer.step()
            assert result[0] is True and result[2] == 0
            return result

        def update_weights(self):
            self.weight_updater.weight_version += 1

    install_module(monkeypatch, 'slime.backends.megatron_utils.actor', MegatronTrainRayActor=Actor)
    name = 'harborrl.backends.slime_v032.profile_actor'
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    for key in ('install_slime_timers', 'install_training_boundaries', 'start_process_sampler'):
        monkeypatch.setattr(module, key, lambda *a: None)
    if not strict:
        monkeypatch.setattr(update_observer, '_snapshot', lambda *a: pytest.fail('default read model weights'))
    manager, engines = manager_for(args.num_rollout + 1, events)
    if case == 'mixed_final':
        engines[-1].get_weight_version = remote(lambda: 1)

    def generate(rollout):
        policy_pool.publish_pool(pool(rollout + 1))
        units = [NS(token_count=1, reward=0), NS(token_count=1, reward=0 if case == 'zero' else 1)]
        batch = NS(groups=[NS(trajectories=units)] * 4, policy_versions={str(rollout + 1)})
        update_observer.record_batch(args, rollout, batch)

    manager.generate = remote(generate)
    for method in ('dispose', 'onload_kv', 'onload_weights', 'offload', 'save'):
        setattr(manager, method, remote(lambda *a, method=method: events.append(method)))

    class Group:
        def __init__(self, actor_cls):
            self.actors = [actor_cls() for _ in range(32)]
            for rank, actor in enumerate(self.actors):
                actor._rank = rank
                actor.init(args, rank)

        def update_weights(self):
            events.append('sync')
            for actor in self.actors:
                actor.update_weights()

        def async_train(self, rollout, data):
            return [actor.train(rollout, data) for actor in self.actors]

        def save_model(self, *a, **kw):
            events.append('checkpoint')

        def clear_memory(self):
            pass

    factories = sys.modules['slime.ray.placement_group']
    factories.create_rollout_manager = lambda *a: (manager, None)
    factories.create_training_models = lambda *a, actor_cls: (Group(actor_cls), None)
    try:
        if case == 'train_error':
            with pytest.raises(RuntimeError, match='original optimizer error'):
                profile_train.train(args)
            assert events.count('step') == 1 and 'read' not in events and events[-1] == 'dispose'
            return
        if case == 'mixed_final':
            with pytest.raises(RuntimeError, match='mixed'):
                profile_train.train(args)
            assert events[-2:] == ['read', 'dispose']
            report = read_json(tmp_path / 'updates/000000/summary.json')
            assert report['final_pool'] == 'failed' and not report['verified_update']
            assert read_json(tmp_path / 'policy-pool.json')['weight_version'] == '1'
            return
        if case in ('normal', 'default', 'readback_only'):
            profile_train.train(args)
        else:
            with pytest.raises(RuntimeError, match='strict update verification failed'):
                profile_train.train(args)
    finally:
        sys.modules.pop(name, None)
    assert events.count('step') == 32 * args.num_rollout
    assert events.count('sync') == args.num_rollout + 1 and events.count('checkpoint') == args.num_rollout
    assert events.count('read') == int(readback)
    if readback:
        assert events[-4:] == ['sync', 'onload_kv', 'read', 'dispose']
    root = tmp_path / 'updates' / f'{args.num_rollout - 1:06d}'
    report = read_json(root / 'summary.json')
    step, = report['steps']
    assert report['optimizer_successes'] == report['optimizer_calls'] == 32 * args.num_rollout
    assert report['coverage']['complete'] and report['coverage']['dp'] == 8
    assert report['verified_update'] == (case == 'normal')
    assert report['final_pool'] == ('observed' if readback else 'disabled')
    history = (tmp_path / 'policy-pool-history.jsonl').read_text().splitlines()
    assert [int(json.loads(row)['weight_version']) for row in history] == list(range(1, args.num_rollout + 1 + int(readback)))
    if case in ('zero', 'masked'):
        assert step['nonzero_advantage_tokens'] == step['grad_norm_max'] == 0
        assert step['status'] == 'no_signal' and step['no_signal_streak'] == args.num_rollout
        assert step['changed_ranks'] == 0 and report['varying_groups'] == (0 if case == 'zero' else 4)
    elif case == 'no_loss':
        assert step['nonzero_advantage_tokens'] is None and step['status'] == 'incomplete'
    elif case in ('no_intersection', 'no_ownership'):
        assert step['active_changed_ranks'] == 0 and step['status'] == 'incomplete'
        assert step['changed_ranks'] == (32 if case == 'no_intersection' else 0)
    else:
        assert step['nonzero_advantage_tokens'] == step['tokens'] == 8
        assert step['active_changed_ranks'] == (32 if strict else 0)
        if strict:
            sample = read_json(root / 'rank-31.json')['steps'][0]['sample']
            assert sample == dict(elements=2, nonzero_gradients=1, active_changed=1, changed=1)
            assert report['final_version'] == '4'
