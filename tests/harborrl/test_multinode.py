"""Two-host training contracts, with no hardware, Ray installation or services."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_native_training import native_config

from harborrl.backends.slime_v032 import placement
from harborrl.backends.slime_v032.config import replay_catalog
from harborrl.cli import main
from harborrl.config import ROOT, launch_plan, load_config
from harborrl.consistency import train as consistency_train
from harborrl.data.harbor.native_inspector import inspect_native
from harborrl.deployment import preflight as deployment_preflight, schema
from harborrl.deployment.training_target import LocalTrainingTarget, SshTrainingTarget, local_target
from harborrl.platform import evidence, hub_train, native_train, preflight, profile_train, ray_cluster

MATH = ROOT / 'examples/math/train-2x8.yaml'
ADDRESS = 'head.invalid:6379'
TOPOLOGY = ['deployment.num_nodes=2', 'deployment.gpus_per_node=8', 'deployment.layout=colocate',
            'deployment.num_gpus=16', 'deployment.actor_gpus=16', 'deployment.rollout_gpus=16',
            'deployment.actor_tensor_parallel_size=4', 'deployment.rollout_gpus_per_engine=4',
            'sampling.groups_per_batch=8']


@pytest.fixture(params=['harbor_job', 'text_math'])
def training(request, tmp_path):
    if request.param == 'text_math':
        return MATH.with_name('train.yaml')
    path, task = native_config(tmp_path)
    catalog = tmp_path / 'catalog.json'
    entries = json.loads(catalog.read_text())
    entries[0]['task_digest'] = inspect_native(task)['task_digest']
    catalog.write_text(json.dumps(entries))
    return path


def test_cli_plan_and_driver_boundary(training, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('RAY_ADDRESS', ADDRESS)
    monkeypatch.setenv('NUM_NODES', '9')
    monkeypatch.setenv('GPUS_PER_NODE', '99')
    legacy = launch_plan(load_config(training))
    assert not {'num_nodes', 'gpus_per_node'}.intersection(legacy['config']['deployment'])
    legacy_child = local_target(legacy, environment=legacy['environment'])
    assert not {'NUM_NODES', 'GPUS_PER_NODE', 'RAY_ADDRESS'}.intersection(legacy_child.env)
    frozen = evidence.effective_config(legacy, legacy['environment'], legacy_child.env, {}, [])
    assert 'deployment.num_nodes' not in frozen['field_usage']
    assert 'deployment.gpus_per_node' not in frozen['field_usage']

    args = [part for item in TOPOLOGY for part in ('--set', item)]
    assert main(['train', str(training), '--dry-run', *args]) == 0
    text = capsys.readouterr().out
    assert ADDRESS not in text and 'RAY_ADDRESS' not in text
    plan = json.loads(text)
    assert plan['deployment']['config']['gpu_target']['expected_gpus'] == 8
    env = plan['environment']
    assert (env['NUM_NODES'], env['GPUS_PER_NODE']) == ('2', '8')
    assert [env[k] for k in ('NUM_GPUS', 'ACTOR_GPUS', 'ROLLOUT_GPUS')] == ['16'] * 3
    target = local_target(plan, environment=env)
    assert target.env['RAY_ADDRESS'] == ADDRESS
    assert 'RAY_ADDRESS' not in hub_train.rollout_environment(target.env)
    assert ADDRESS not in json.dumps(evidence.effective_config(plan, env, target.env, {}, []))
    with pytest.raises(ValueError, match='RAY_ADDRESS'):
        local_target(plan, environment={**env, 'RAY_ADDRESS': 'other.invalid:1'})
    for name, value in (('NUM_NODES', '1'), ('GPUS_PER_NODE', '16')):
        with pytest.raises(ValueError, match=name):
            local_target(plan, environment={**env, name: value})
    if 'native_tasks' in plan:
        assert replay_catalog(plan)
        env['GPUS_PER_NODE'] = '16'
        with pytest.raises(ValueError, match='environment changed'):
            replay_catalog(plan)


def test_both_schemas_reject_bad_topology(training):
    for field in ('num_nodes=2', 'gpus_per_node=8', 'ray_address=other.invalid:1234'):
        with pytest.raises(ValueError, match='together|override'):
            load_config(training, ['deployment.' + field])
    for field in ('num_nodes=true', 'num_nodes=3', 'gpus_per_node=0', 'gpus_per_node=8.0',
                  'gpus_per_node=[8,8]', 'layout=split', 'num_gpus=8', 'actor_gpus=15',
                  'rollout_gpus=8', 'actor_tensor_parallel_size=16', 'rollout_gpus_per_engine=16'):
        with pytest.raises(ValueError, match='deployment|colocate'):
            load_config(training, [*TOPOLOGY, 'deployment.' + field])
    count = load_config(training)['deployment']['num_gpus']
    plan = launch_plan(load_config(training, ['deployment.num_nodes=1', f'deployment.gpus_per_node={count}']))
    env = local_target(plan, environment=plan['environment']).env
    assert (env['NUM_NODES'], env['GPUS_PER_NODE']) == ('1', str(count))
    assert 'RAY_ADDRESS' not in env


def test_topology_in_preset_and_model_preparation(tmp_path, monkeypatch):
    from harborrl.options.fingerprints import prepare_model
    from harborrl.options.presets import build_configs

    path, _ = native_config(tmp_path)
    config = load_config(path)
    training = {key: config[key] for key in ('tasks', 'model', 'harness', 'gateway')}
    training['deployment'] = {'num_gpus': 16, 'num_nodes': 2, 'gpus_per_node': 8}
    answers = {'answers_version': 1, 'preset': 'embedded-local', 'training': training}
    resolved, site = build_configs(answers, tmp_path)
    assert site['gpu_target']['expected_gpus'] == 8
    assert resolved['deployment']['actor_gpus'] == resolved['deployment']['rollout_gpus'] == 16
    assert resolved['deployment']['num_nodes'] == 2
    digests = {key: training['gateway'][key] for key in ('tokenizer_digest', 'template_digest')}
    result = subprocess.CompletedProcess([], 0, 'HARBORRL_FINGERPRINT=' + json.dumps(digests))
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: result)
    assert prepare_model(answers, tmp_path)['checkpoint'] == training['model']['checkpoint']
    with pytest.raises(ValueError, match='unknown field'):
        build_configs({**answers, 'deployment': {'num_nodes': 2}}, tmp_path)


def test_single_head_deployment(training, monkeypatch):
    config = load_config(training, TOPOLOGY)
    site = schema.embedded_for_training(config)
    assert not list(schema.training_conflicts(config, site))
    site['gpu_target']['expected_gpus'] = 16
    assert 'gpu_target.expected_gpus' in dict(schema.training_conflicts(config, site))
    site['gpu_target']['expected_gpus'] = 8
    for mode, transport, provider in [('service', 'ssh', 'ssh_docker'), ('service', 'local', 'embedded'),
                                      ('embedded', 'ssh', 'embedded'), ('embedded', 'local', 'hub_pull')]:
        site['manager']['mode'] = mode
        site['gpu_target']['transport'] = transport
        site['rollout']['provider'] = provider
        assert list(schema.training_conflicts(config, site))
    site['manager']['mode'] = 'hub'
    site['gpu_target']['transport'] = 'http_pull'
    site['rollout'] = {'provider': 'hub_pull', 'workers': []}
    if config['execution']['backend'] == 'text_math':
        assert 'manager.mode' in dict(schema.training_conflicts(config, site))
        return
    assert not list(schema.training_conflicts(config, site))

    # The Hub submitter does not own the GPU job's address or authentication.
    plan = {'config': config, 'deployment': {'config': site, 'source': 'site.yaml'}}
    monkeypatch.setattr(os, 'environ', {'RAY_AUTH_MODE': 'invalid'})
    monkeypatch.setattr(deployment_preflight, '_local_runner', lambda: pytest.fail('unexpected probe'))
    assert all(check['ok'] for check in preflight.doctor(plan))
    assert 'RAY_AUTH_MODE' in preflight.doctor(plan, hub_worker=True)[0]['detail']
    monkeypatch.delenv('RAY_AUTH_MODE')
    assert 'RAY_ADDRESS' in preflight.doctor(plan, hub_worker=True)[0]['detail']
    site['rollout']['workers'] = [{'id': 'unassigned'}]
    assert 'manager.mode' in dict(schema.training_conflicts(config, site))


@pytest.mark.parametrize('source', ['embedded-local', 'site.yaml'])
def test_conflicting_inventory_stops_before_probes(monkeypatch, source):
    plan = launch_plan(load_config(MATH))
    site = schema.embedded_for_training(plan['config'])
    site['gpu_target']['expected_gpus'] = 16
    plan['deployment'] = schema.summary(site, source)
    monkeypatch.setenv('RAY_ADDRESS', ADDRESS)
    monkeypatch.setattr(deployment_preflight, '_manager_checks', lambda _: pytest.fail('unexpected probe'))
    monkeypatch.setattr(preflight, '_math_doctor', lambda _: pytest.fail('unexpected task checks'))
    check, = preflight.doctor(plan)
    assert not check['ok'] and 'expected_gpus' in check['detail']


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('path, required', [(MATH.with_name('train.yaml'), 4), (MATH, 8)], ids=['single', 'two'])
def test_explicit_and_local_inventory(monkeypatch, tmp_path, explicit, path, required):
    plan = launch_plan(load_config(path, [f'model.checkpoint={tmp_path.as_posix()}',
                                          f'model.reference={tmp_path.as_posix()}']))
    if explicit:
        site = schema.embedded_for_training(plan['config'])
        site['storage']['run_root'] = str(tmp_path)
        plan['deployment'] = schema.summary(site, 'site.yaml')
    probes = []

    def inventory(command, **kwargs):
        assert (command if isinstance(command, str) else command[0]).startswith('nvidia-smi')
        probes.append(command)
        return subprocess.CompletedProcess(command, 0, ''.join(f'{i}\n' for i in range(8)), '')

    monkeypatch.setattr(deployment_preflight, '_local_runner', lambda: (inventory, lambda *_: (True, None)))
    monkeypatch.setenv('RAY_ADDRESS', ADDRESS)
    monkeypatch.delenv('SLIME_DIR', raising=False)
    monkeypatch.setattr(preflight.shutil, 'which', lambda _: 'nvidia-smi')
    monkeypatch.setattr(subprocess, 'run', inventory)
    for visible, ok in [('0,1,2,3,4,5,6,7', True), ('0,1,2,3', required == 4), ('0,1,1,2', False), ('', False)]:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
        probes.clear()
        checks = preflight.doctor(plan)
        assert len(probes) == 1
        budget, = [c for c in checks if c.get('resource') == 'visible GPU budget']
        assert budget['required'] == required and budget['ok'] == ok
        if explicit:
            inventory_check, = [c for c in checks if c.get('check') == 'gpu_target.expected_gpus']
            field = 'gpus_per_node' if path == MATH else 'num_gpus'
            assert inventory_check['ok'] and f'{field}={required}' in inventory_check['detail']
            assert inventory_check['machine'] == site['gpu_target']['id']
            assert inventory_check['gpu_indices'] == list(map(str, range(8)))


@pytest.mark.parametrize('value', [None, '', 'auto', 'LOCAL', ' ', 'host', 'host:0', 'ray://head.invalid:1'])
def test_train_requires_explicit_address(value, monkeypatch, capsys):
    if value is None:
        monkeypatch.delenv('RAY_ADDRESS', raising=False)
    else:
        monkeypatch.setenv('RAY_ADDRESS', value)
    monkeypatch.setattr(native_train, '_run_root', lambda *_: pytest.fail('unexpected launch'))
    assert main(['train', str(MATH)]) == 1
    assert 'RAY_ADDRESS' in capsys.readouterr().err


def test_doctor_checks_the_explicit_job_without_exposing_address(monkeypatch, capsys):
    monkeypatch.setenv('RAY_ADDRESS', ADDRESS)
    monkeypatch.setattr(native_train, 'doctor', lambda _: [])

    def probe(command, **kwargs):
        assert command[-1] == 'harborrl.platform.ray_cluster'
        assert kwargs['env']['RAY_ADDRESS'] == ADDRESS
        assert (kwargs['env']['NUM_NODES'], kwargs['env']['GPUS_PER_NODE']) == ('2', '8')
        assert kwargs['timeout'] and kwargs['capture_output'] and kwargs['check']
        raise subprocess.CalledProcessError(1, command, stderr=ADDRESS)

    monkeypatch.setattr(subprocess, 'run', probe)
    assert main(['doctor', str(MATH)]) == 1
    result = capsys.readouterr()
    assert ADDRESS not in result.out + result.err
    assert json.loads(result.out)['checks'][0]['ok'] is False


@pytest.mark.parametrize('config', [MATH.with_name('train.yaml'), MATH], ids=['single', 'two'])
@pytest.mark.parametrize('mode', [None, 'token'])
def test_ray_auth_reaches_only_the_gpu_process(tmp_path, monkeypatch, config, mode):
    home = tmp_path / 'job-home'
    home.mkdir()
    job = {'HOME': str(home), 'RAY_ADDRESS': ADDRESS, 'CUDA_VISIBLE_DEVICES': '-1'}
    if mode:
        job['RAY_AUTH_MODE'] = mode
    monkeypatch.setattr(os, 'environ', job)
    monkeypatch.setattr(native_train, 'doctor', lambda _: [])
    monkeypatch.setattr(native_train, '_materialize', lambda *a: ('unused', 'unused'))
    monkeypatch.setattr(native_train, '_source_audit', lambda _: {})
    monkeypatch.setattr(native_train, '_run_root', lambda _: tmp_path / 'run')
    launched = []

    def capture(command, **kwargs):
        launched.append((command, kwargs['env']))
        return SimpleNamespace(pid=1)

    monkeypatch.setattr(subprocess, 'Popen', capture)
    monkeypatch.setattr(LocalTrainingTarget, 'wait', lambda _: 0)
    plan = launch_plan(load_config(config, ['profiling.mode="off"']))
    assert native_train.dispatch(plan) == 0
    (command, driver), = launched
    assert command == plan['training_command']
    assert driver['HOME'] == str(home)
    assert driver.get('RAY_AUTH_MODE') == mode
    assert ('RAY_AUTH_MODE' in driver) == bool(mode)
    assert ('RAY_ADDRESS' in driver) == (config == MATH)
    assert not {'HOME', 'RAY_AUTH_MODE', 'RAY_ADDRESS'}.intersection(hub_train.rollout_environment(driver))
    for name in ('launch.json', 'effective-config.json'):
        text = (tmp_path / 'run' / name).read_text(encoding='utf-8')
        assert 'RAY_AUTH' not in text and 'job-home' not in text and ADDRESS not in text
    if config == MATH:
        monkeypatch.setattr(subprocess, 'run', capture)
        assert preflight.ray_doctor(plan['config']['deployment'])['ok']
        probe = launched[-1][1]
        for key in ('HOME', 'RAY_AUTH_MODE', 'RAY_ADDRESS'):
            assert probe.get(key) == driver.get(key)
    assert not list(home.iterdir())


@pytest.mark.parametrize('invalid', [
    {'RAY_AUTH_MODE': 'unsupported-marker'}, {'RAY_AUTH_MODE': ''},
    {'RAY_AUTH_MODE': 'token', 'HOME': ''}, {'RAY_AUTH_MODE': 'token', 'HOME': 'relative'},
    {'RAY_AUTH_TOKEN': 'unsupported-marker'}, {'RAY_AUTH_TOKEN_PATH': 'unsupported-marker'},
    {'RAY_AUTH_MODE': 'token', 'RAY_AUTH_TOKEN_FILE': 'unsupported-marker'},
])
def test_unsupported_ray_auth_fails_before_probes(tmp_path, monkeypatch, invalid):
    job = {'HOME': str(tmp_path), 'RAY_ADDRESS': ADDRESS, **invalid}
    monkeypatch.setattr(os, 'environ', job)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('unexpected probe'))
    for config in (MATH.with_name('train.yaml'), MATH):
        plan = launch_plan(load_config(config))
        with pytest.raises(ValueError) as error:
            local_target(plan, environment=plan['environment'])
        check, = preflight.doctor(plan)
        assert not check['ok'] and 'unsupported-marker' not in str(error.value) + str(check)
    assert not preflight.ray_doctor(plan['config']['deployment'])['ok']


@pytest.mark.parametrize('key', ['RAY_AUTH_MODE', 'RAY_AUTH_TOKEN', 'RAY_AUTH_TOKEN_PATH', 'HOME'])
def test_plan_cannot_select_ray_auth(tmp_path, monkeypatch, key):
    monkeypatch.setattr(os, 'environ', {'HOME': str(tmp_path), 'RAY_ADDRESS': ADDRESS})
    plan = launch_plan(load_config(MATH))
    supplied = {key: 'token' if key == 'RAY_AUTH_MODE' else 'injected-marker'}
    with pytest.raises(ValueError, match='GPU job settings'):
        local_target(plan, environment={**plan['environment'], **supplied})
    monkeypatch.setattr(preflight, '_math_doctor', lambda _: pytest.fail('unexpected probe'))
    plan['environment'].update(supplied)
    monkeypatch.setattr(native_train, '_run_root', lambda _: pytest.fail('unexpected evidence'))
    assert native_train.dispatch(plan) == 1
    with pytest.raises(ValueError, match='GPU job settings'):
        SshTrainingTarget({}, source_dir=ROOT, run_dir=tmp_path).write_launcher(['false'], supplied)


def test_managed_environment_rejects_auth_before_export(tmp_path):
    # Run only the generated local JSON decoder, without starting a target.
    settings = tmp_path / 'settings.json'
    target = SshTrainingTarget({}, source_dir=ROOT, run_dir=tmp_path, environment_file=settings)
    script = target.write_launcher(['false'], {}).read_text()
    decoder = script.split("<<'HARBORRL_ENV_JSON'\n", 1)[1].split('\nHARBORRL_ENV_JSON', 1)[0]
    env = {key: os.environ[key] for key in ('PATH', 'SystemRoot') if key in os.environ}
    env['HARBORRL_ENV_FILE'] = str(settings)
    for extra in ({}, {'RAY_AUTH_MODE': 'token'}, {'RAY_AUTH_TOKEN_FILE': 'private-marker'}):
        settings.write_text(json.dumps({'SLIME_DIR': 'fixture', **extra}))
        result = subprocess.run([sys.executable, '-B', '-c', decoder], cwd=ROOT, env=env,
                                capture_output=True, text=True, timeout=15)
        if not extra:
            assert result.returncode == 0 and result.stdout.strip() == 'export SLIME_DIR=fixture'
        else:
            assert result.returncode and not result.stdout and 'private-marker' not in result.stderr


def gpu_node(index, count):
    resources = {'GPU': count}
    if index == 0:
        resources['node:__internal_head__'] = 1.0
    return {'Alive': True, 'NodeID': str(index), 'NodeManagerAddress': f'host-{index}', 'Resources': resources}


@pytest.mark.parametrize('shape', [(16,), (7, 9), (8, 8, 8), (4, 4, 4, 4), (8, 7.5), (8, 0), ()])
def test_ray_exact_live_shape(shape):
    nodes = [gpu_node(i, count) for i, count in enumerate(shape)]
    with pytest.raises(ValueError):
        ray_cluster.check_nodes(nodes, '0', 2, 8)


@pytest.mark.parametrize('driver', [hub_train, profile_train, consistency_train])
def test_driver_attaches_once_before_slime(monkeypatch, driver):
    nodes = [gpu_node(0, 8.0), gpu_node(1, 8), {'Alive': False}, gpu_node(2, 0)]
    events = []
    ray = SimpleNamespace(is_initialized=lambda: False, nodes=lambda: nodes,
                          init=lambda **kw: events.append(kw),
                          get_runtime_context=lambda: SimpleNamespace(get_node_id=lambda: '0'))
    cuda = SimpleNamespace(device_count=lambda: 8)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, 'ray', ray)
    args = SimpleNamespace(train_env_vars=None, pipeline_model_parallel_size=1, context_parallel_size=1,
                           update_weights_interval=1, update_weight_mode='full', update_weight_transport='nccl')
    monkeypatch.setitem(sys.modules, 'slime.utils.arguments', SimpleNamespace(parse_args=lambda: args))
    monkeypatch.setitem(sys.modules, 'slime.ray.placement_group', SimpleNamespace(create_training_models=None))
    monkeypatch.setitem(sys.modules, 'harborrl.consistency.actor', SimpleNamespace(ConsistencyActor=object))
    monkeypatch.setitem(sys.modules, 'harborrl.backends.slime_v032.profile_actor',
                        SimpleNamespace(ProfileActorMixin=type('Mixin', (), {})))

    def train(args, **kwargs):
        assert kwargs.get('checked', False) == (driver is consistency_train)
        assert args.train_env_vars['TENSORBOARD_DIR'] == str(Path('run/profile/tensorboard'))
        events.append('train')

    monkeypatch.setattr(profile_train, 'train', train)
    monkeypatch.setattr(sys, 'argv', ['driver'])
    monkeypatch.setattr(hub_train.runpy, 'run_path', lambda *a, **kw: events.append('train'))
    monkeypatch.setattr(os, 'environ', dict(NUM_NODES='2', GPUS_PER_NODE='8', RAY_ADDRESS=ADDRESS,
                                            SLIME_DIR='fixture', RUN_DIR='run', RUN_ID='one', HF_CKPT='checkpoint',
                                            HARBORRL_PROFILING='{"mode":"metrics"}', TENSORBOARD_DIR='ambient',
                                            HARBORRL_NATIVE_TOKENIZER_DIGEST='tokenizer',
                                            HARBORRL_NATIVE_TEMPLATE_DIGEST='template'))
    driver.main()
    init, launch = events
    assert init['address'] == ADDRESS and launch == 'train'
    workers = init['runtime_env']['env_vars']
    assert workers['RUN_ID'] == 'one' and workers['HF_CKPT'] == 'checkpoint'
    assert 'RAY_ADDRESS' not in workers
    assert ('TENSORBOARD_DIR' in workers) == (driver is not hub_train)
    cuda.device_count = lambda: 4
    with pytest.raises(ValueError, match='local CUDA'):
        driver.main()
    assert len(events) == 2
    cuda.device_count = lambda: 8
    with pytest.raises(ValueError, match='head'):
        ray_cluster.check_nodes(nodes, '1', 2, 8)
    nodes[1]['Resources']['accelerator_type:different'] = 1
    with pytest.raises(ValueError, match='homogeneous'):
        driver.main()
    nodes[1] = gpu_node(0, 8)
    with pytest.raises(ValueError, match='distinct'):
        driver.main()
    ray.is_initialized = lambda: True
    with pytest.raises(RuntimeError, match='unverified'):
        driver.main()

    def unavailable(**kwargs):
        raise ConnectionError(ADDRESS)

    ray.is_initialized = lambda: False
    ray.init = unavailable
    with pytest.raises(RuntimeError, match='RAY_ADDRESS') as error:
        driver.main()
    assert ADDRESS not in str(error.value) and events.count('train') == 1


@pytest.mark.parametrize('overrides,entry', [
    ([], 'harborrl.platform.profile_train'),
    (TOPOLOGY, 'harborrl.platform.profile_train'),
    ([*TOPOLOGY, 'profiling.mode="off"'], 'harborrl.platform.hub_train'),
], ids=['legacy', 'metrics', 'off'])
def test_final_shell_argv_and_preset_conflicts(training, tmp_path, overrides, entry):
    bash = shutil.which('bash')
    if not bash or (os.name == 'nt' and 'git' not in {p.lower() for p in Path(bash).parts}):
        pytest.skip('Requires Bash on Linux or Git Bash on Windows')
    plan = launch_plan(load_config(training, overrides))
    model = tmp_path / 'scripts/models/qwen3-8B.sh'
    model.parent.mkdir(parents=True)
    model.write_bytes(b'MODEL_ARGS=(--hidden-size 4096)\n')
    (tmp_path / 'train.py').write_text('raise AssertionError("unexpected training")\n')
    env = {key: os.environ[key] for key in ('PATH', 'SystemRoot') if key in os.environ}
    env.update(plan['environment'], SLIME_DIR=tmp_path.as_posix(), RUN_DIR=tmp_path.as_posix(),
               ROLLOUT_PROMPT_DATA='unused', TRAIN_PYTHON=Path(sys.executable).as_posix(),
               DRY_RUN='1', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    if overrides:
        env.update(RAY_AUTH_MODE='token', HOME=tmp_path.as_posix())

    def shell(values):
        return subprocess.run([bash, Path(plan['training_command'][1]).as_posix()], env=values,
                              cwd=tmp_path, capture_output=True, text=True, timeout=30)

    if not overrides:
        for invalid in ({'NUM_NODES': '1'}, {'GPUS_PER_NODE': '8'}, {'TP_SIZE': ''}, {'ACTOR_GPUS': '2+2'}):
            assert shell({**env, **invalid}).returncode != 0
        assert not (tmp_path / 'dry-run-commands').exists()
    result = shell(env)
    assert result.returncode == 0, result.stderr
    record, = (tmp_path / 'dry-run-commands').glob('*.json')
    assert b'RAY_AUTH' not in record.read_bytes()
    command = json.loads(record.read_bytes())['command']
    args = command[command.index(entry) + 1:]
    if not overrides:
        assert '--colocate' not in args
        assert args[args.index('--actor-num-nodes') + 1] == '1'
        assert args[args.index('--num-gpus-per-node') + 1] == env['NUM_GPUS']
        assert args[args.index('--actor-num-gpus-per-node') + 1] == env['ACTOR_GPUS']
        return
    assert args.count('--colocate') == 1
    placement.validate(args, env)
    for flag, value in (('--actor-num-nodes', '2'), ('--num-gpus-per-node', '8'),
                        ('--actor-num-gpus-per-node', '8'), ('--rollout-num-gpus', '16'),
                        ('--tensor-model-parallel-size', '4'), ('--rollout-num-gpus-per-engine', '4')):
        assert args.count(flag) == 1 and args[args.index(flag) + 1] == value
        with pytest.raises(SystemExit):
            placement.validate([f'{flag}=1', *args], env)
    for option in ('--debug-train-only', '--colocate', '--rollout-external-engine-addrs=external',
                   '--update-weights-interval=2', '--loss-type=custom_loss'):
        with pytest.raises(SystemExit):
            placement.validate([option, *args], env)
