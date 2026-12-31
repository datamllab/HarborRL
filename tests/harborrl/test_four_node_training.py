"""Offline four-node contracts. No Ray process, shell, address lookup or GPU."""
import asyncio
import json
import os
import shlex
import sys
from io import BytesIO
from string import Template
from types import SimpleNamespace as NS

import pytest
import yaml
from test_native_training import native_config
from test_slime_v032_exporter import fake_samples, native_groups

from harborrl.backends.slime_v032 import placement, rollout, rollout_service_client
from harborrl.backends.slime_v032.converter import convert_samples_to_train_data
from harborrl.backends.slime_v032.launcher import runtime_hook_arguments
from harborrl.backends.slime_v032.postprocess import rollout_data_postprocess
from harborrl.cli import main
from harborrl.config import ROOT, load_config
from harborrl.data.harbor.native_inspector import inspect_native
from harborrl.deployment import hub_dispatch
from harborrl.deployment.training_target import local_target
from harborrl.export.native import export_training_batch
from harborrl.platform import hub_train, native_train, preflight, profile_train, ray_cluster


HOSTS = tuple(f'10.0.0.{i}' for i in range(1, 5))
JOB = dict(RAY_ADDRESS=f'{HOSTS[0]}:6379', RAY_TMPDIR='/job/tmp', SLIME_HOST_IP=HOSTS[0],
           RAY_AUTH_MODE='token', HOME='/job/home', NCCL_SOCKET_IFNAME='=device',
           NCCL_SOCKET_FAMILY='AF_INET', NCCL_NET='Socket', NCCL_IB_DISABLE='1')
EXAMPLE = ROOT / 'examples/native/train-4x8.yaml'


def nodes():
    live = [dict(Alive=True, NodeID=str(i), NodeManagerAddress=host,
                 Resources={'GPU': 8, 'accelerator_type:uniform': 1}) for i, host in enumerate(HOSTS)]
    live[0]['Resources']['node:__internal_head__'] = 1
    return live


def test_four_node_cli_and_doctor(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, 'environ', JOB.copy())
    _, task = native_config(tmp_path)
    catalog = tmp_path / 'catalog.json'
    entries = json.loads(catalog.read_text())
    entries[0]['task_digest'] = inspect_native(task)['task_digest']
    catalog.write_text(json.dumps(entries))
    options = [str(EXAMPLE), '--set', f'tasks.catalog={catalog}', '--set', 'training.strict_update_check=true']
    assert main(['train', *options, '--dry-run']) == 0
    raw = capsys.readouterr().out
    assert not any(value in raw for value in (HOSTS[0], 'RAY_AUTH_MODE', '/job/home'))
    plan = json.loads(raw)
    assert plan['deployment']['config']['gpu_target']['expected_gpus'] == 8
    env = plan['environment']
    assert env['HARBORRL_STRICT_UPDATE_CHECK'] == env['HARBORRL_FINAL_POOL_READBACK'] == '1'
    assert env['NUM_NODES'] == '4' and env['GPUS_PER_NODE'] == '8'
    assert [env[key] for key in ('NUM_GPUS', 'ACTOR_GPUS', 'ROLLOUT_GPUS')] == ['32'] * 3
    target = local_target(plan, environment=env)
    assert all(target.env[key] == value for key, value in JOB.items())
    for key in (*JOB, 'RAY_AUTH_TOKEN', 'HARBORRL_JOB_NODE_INDEX'):
        with pytest.raises(ValueError):
            local_target(plan, environment={**env, key: 'injected'})
    probe = []
    monkeypatch.setattr(native_train, 'doctor', lambda _: [])
    monkeypatch.setattr(preflight.subprocess, 'run', lambda argv, **kw: probe.append((argv, kw)))
    assert main(['doctor', *options]) == 0
    (argv, kwargs), = probe
    assert argv[-1] == 'harborrl.platform.ray_cluster' and kwargs['capture_output']
    assert all(kwargs['env'][key] == value for key, value in JOB.items())
    assert HOSTS[0] not in capsys.readouterr().out

    shell = (ROOT / 'harborrl/platform/slime_train.sh').read_text(encoding='utf8')
    block = shell.split('PARALLEL_ARGS=(\n')[1].split('\n)', 1)[0]
    block = block.replace('$(( ACTOR_GPUS / NUM_NODES ))', str(int(env['ACTOR_GPUS']) // int(env['NUM_NODES'])))
    argv = shlex.split(Template(block).substitute(env)) + ['--colocate', '--rollout-batch-size', '4',
             '--n-samples-per-prompt', '2', '--num-steps-per-rollout', '1', *runtime_hook_arguments(env)]
    assert placement.validate(argv, env) == 4
    for flag in ('--context-parallel-size', '--pipeline-model-parallel-size'):
        with pytest.raises(SystemExit):
            placement.validate([flag + '=2', *argv], env)
        changed = argv.copy()
        changed[changed.index(flag) + 1] = '2'
        with pytest.raises(SystemExit):
            placement.validate(changed, env)
    for bad in ('deployment.layout=split', 'deployment.actor_tensor_parallel_size=2',
                'deployment.rollout_gpus_per_engine=8', 'deployment.num_nodes=3', 'deployment.num_gpus=16',
                'training.strict_update_check=1', 'training.final_pool_readback=false'):
        with pytest.raises(ValueError):
            load_config(EXAMPLE, ['training.strict_update_check=true', bad])


def test_math_placement_and_explicit_readback(tmp_path):
    config = yaml.safe_load((ROOT / 'examples/math/train-2x8.yaml').read_text(encoding='utf8'))
    tasks = tmp_path / 'tasks.jsonl'
    tasks.write_text(json.dumps(dict(task_id='a', problem_id='a', prompt='1+2', reference='3',
                                     verifier='exact_rational_v1', split='train', source='fixture', license='fixture')))
    config['tasks']['path'] = str(tasks)
    path = tmp_path / 'math.yaml'
    path.write_text(yaml.safe_dump(config))
    from harborrl.config import launch_plan
    two = launch_plan(load_config(path))['environment']
    assert two['NUM_NODES'] == '2' and 'HARBORRL_FINAL_POOL_READBACK' not in two
    options = [f'deployment.{key}=32' for key in ('num_gpus', 'actor_gpus', 'rollout_gpus')]
    options += ['deployment.num_nodes=4', 'training.final_pool_readback=true']
    env = launch_plan(load_config(path, options))['environment']
    assert env['NUM_NODES'] == '4' and env['HARBORRL_FINAL_POOL_READBACK'] == '1'
    with pytest.raises(ValueError, match='native Harbor GRPO'):
        load_config(path, [*options, 'training.strict_update_check=true'])


def test_four_node_driver_and_hub(monkeypatch, tmp_path):
    local = dict(HARBORRL_JOB_NODE_IP=HOSTS[0], HARBORRL_JOB_NODE_INDEX='0', HARBORRL_RAY_LOCAL_ROOT='local')
    env = dict(JOB, **local, NUM_NODES='4', GPUS_PER_NODE='8', RUN_DIR=str(tmp_path), HF_CKPT='model',
               SLIME_RAY_PLACEMENT_GPU_PROBE='1', HARBORRL_PROFILING='{"mode":"metrics"}')
    monkeypatch.setattr(os, 'environ', env)
    attached, trained = [], []
    ray = NS(init=lambda **kw: attached.append(kw), is_initialized=lambda: False, nodes=nodes,
             get_runtime_context=lambda: NS(get_node_id=lambda: '0'))
    monkeypatch.setitem(sys.modules, 'ray', ray)
    monkeypatch.setitem(sys.modules, 'torch', NS(cuda=NS(device_count=lambda: 8)))
    args = NS(train_env_vars={}, actor_num_nodes=4, actor_num_gpus_per_node=8, num_gpus_per_node=8,
              tensor_model_parallel_size=4, pipeline_model_parallel_size=1, context_parallel_size=1,
              rollout_num_gpus=32, rollout_num_gpus_per_engine=4, colocate=True, update_weights_interval=1,
              sglang_router_ip=HOSTS[-1], sglang_router_port=31000)
    monkeypatch.setitem(sys.modules, 'slime.utils.arguments', NS(parse_args=lambda: args))
    monkeypatch.setattr(profile_train, 'train', lambda args, **kw: trained.append(args))
    hub_train.main()
    init, = attached
    assert init['address'] == JOB['RAY_ADDRESS'] and init['_node_ip_address'] == HOSTS[0]
    assert trained == [args] and args.harborrl_ray_hosts == HOSTS
    for workers in (init['runtime_env']['env_vars'], args.train_env_vars):
        assert not (JOB.keys() | local.keys()).intersection(workers)
        assert workers['HF_CKPT'] == 'model' and workers['SLIME_RAY_PLACEMENT_GPU_PROBE'] == '1'
    args.context_parallel_size = 2
    with pytest.raises(ValueError, match='context_parallel_size'):
        placement.validate_four_node_args(args)
    for key, value in [('RAY_AUTH_MODE', ''), ('RAY_AUTH_TOKEN', 'hidden'), ('SLIME_HOST_IP', HOSTS[1]),
                       ('RAY_TMPDIR', ''), ('RAY_ADDRESS', 'auto'), ('GPUS_PER_NODE', '4')]:
        with monkeypatch.context() as patch:
            patch.setenv(key, value)
            with pytest.raises(ValueError):
                ray_cluster.initialize_ray({})
    assert len(attached) == 1

    config = load_config(EXAMPLE)
    site = dict(manager=dict(hub_url='http://hub.invalid', run_token_file='unused'),
                gpu_target=dict(train_python=sys.executable))
    with monkeypatch.context() as patch:
        patch.delenv('RUN_DIR')  # No local run directory before the Hub assignment.
        managed = hub_dispatch.rollout_environment({'config': config}, site)
    assert 'HARBORRL_HUB_SERVING_ENDPOINT' not in managed
    env.update(managed, HARBORRL_HUB_SERVING_ENDPOINT='http://stale.invalid')
    router = f'http://{HOSTS[-1]}:31000'
    assert rollout.hub_dispatch_config(args).options['serving_endpoint'] == router
    urls = [f'http://{host}:{port}' for host in HOSTS for port in (30000, 30001)]
    calls = []

    def open_url(request, timeout):
        calls.append(request.full_url)
        payload = {'workers': [{'url': url} for url in urls]} if request.full_url == router + '/workers' else {'weight_version': '1'}
        return BytesIO(json.dumps(payload).encode())

    from urllib import request
    monkeypatch.setattr(request, 'build_opener', lambda *a: NS(open=open_url))
    assert asyncio.run(rollout.hub_policy_version(args)) == '1'
    assert calls == [router + '/workers', *(url + '/get_weight_version' for url in urls)]
    urls[-1] = 'http://outside.invalid:30001'
    with pytest.raises(rollout_service_client.ServiceRolloutError):
        asyncio.run(rollout.hub_policy_version(args))
    assert calls[-1] == router + '/workers'
    args.sglang_router_ip = '10.0.0.99'
    with pytest.raises(ValueError, match='allocation'):
        asyncio.run(rollout.hub_policy_version(args))


def test_reject_wrong_membership():
    for changes in [dict(NodeID='2'), dict(NodeManagerAddress=HOSTS[1]), dict(Alive=False),
                    dict(Resources={'GPU': 8}), dict(Resources={'GPU': 8, 'accelerator_type:other': 1}),
                    dict(Resources={'GPU': 7, 'accelerator_type:uniform': 1})]:
        live = nodes()
        live[-1].update(changes)
        with pytest.raises(ValueError):
            ray_cluster.check_nodes(live, '0', 4, 8)
    for live, driver in [(nodes()[:-1], '0'), (nodes(), '2'), (nodes() + [dict(Alive=True, Resources={})], '0')]:
        with pytest.raises(ValueError):
            ray_cluster.check_nodes(live, driver, 4, 8)


def test_partition_preserves_global_raw_and_local_advantage(tmp_path):
    groups = native_groups(tmp_path)
    args = NS(n_samples_per_prompt=2)
    data = convert_samples_to_train_data(args, fake_samples(export_training_batch(groups, rollout_ids=[3, 4]), groups))
    rollout_data_postprocess(args, 0, data)
    positions = [2, 6]
    shard = {key: [values[i] for i in positions] for key, values in data.items()}
    shard.update(partition=positions, local_raw_reward=shard['raw_reward'], raw_reward=data['raw_reward'])
    rollout_data_postprocess(args, 0, shard)
    assert shard['local_raw_reward'] == [1, 0] and shard['rewards'] == [.5, 0]
    assert shard['raw_reward'] is data['raw_reward'] and len(shard['raw_reward']) == 7
    for bad in [dict(partition=p) for p in ([6, 2], [2, 2], [-1, 6], [2, 7], [True, 6], [2.0, 6], [2], None)] + [
        dict(local_raw_reward=[0, 1]), dict(local_raw_reward=[1, float('inf')]), dict(local_raw_reward=None),
        dict(raw_reward=[float('nan'), *data['raw_reward'][1:]]), dict(rewards=[float('nan'), 0]),
    ]:
        with pytest.raises(ValueError):
            rollout_data_postprocess(args, 0, {**shard, **bad})
    for key in ('partition', 'local_raw_reward'):
        with pytest.raises(ValueError):
            rollout_data_postprocess(args, 0, {k: v for k, v in shard.items() if k != key})
