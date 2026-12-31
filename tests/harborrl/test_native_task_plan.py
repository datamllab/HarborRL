"""Offline contracts for inspecting, locking and replaying native Harbor tasks."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from test_deployment_config import deployment_mapping
from test_native_training import native_config

from harborrl.backends.slime_v032.config import POLICY_ENV, replay_catalog
from harborrl.cli import main
from harborrl.config import ROOT, launch_plan, load_config
from harborrl.config.native import catalog
from harborrl.platform import evidence, native_train
from harborrl.portable import lock_task
from harborrl.tasks import write_catalog
from harborrl.tasks.content import tree_digest
from harborrl.tasks.jsonl_provider import JsonlTaskProvider
from harborrl.tasks.provider import NativeTaskProvider
from harborrl.trajectories.native import read_json


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    monkeypatch.delenv(POLICY_ENV, raising=False)
    monkeypatch.delenv('HARBORRL_NATIVE_TASK_WORKER_OVERRIDES', raising=False)


def make_task(path, extra=''):
    (path / 'tests').mkdir(parents=True)
    (path / 'task.toml').write_text('[environment]\ndocker_image = "example:1"\n' + extra)
    (path / 'instruction.md').write_text(f'Instruction for {path.name}\n')
    (path / 'tests/test.sh').write_text('exit 17\n')
    return {'id': path.name, 'revision': 'v1', 'path': str(path),
            'task_digest': tree_digest(path), 'reward_profile': {'key': 'reward'}}


def inspect_args(root):
    return ['hub', 'inspect', '--tasks-dir', str(root / 'tasks'), '--run-dir', str(root / 'reports'),
            '--dataset', 'sample', '--revision', 'v1']


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


@pytest.mark.parametrize('suffix', ['.json', '.jsonl'])
def test_current_inspection_only_and_legacy_summary(tmp_path, capsys, suffix):
    tasks, reports = tmp_path / 'tasks', tmp_path / 'reports'
    make_task(tasks / 'old')
    args = inspect_args(tmp_path)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)['attempts'] == 1
    (tasks / 'old').rename(tmp_path / 'archived')
    make_task(tasks / 'A')
    make_task(tasks / 'B')
    make_task(tasks / 'unsupported', 'gpus = 1\n')
    make_task(tasks / 'invalid')
    (tasks / 'invalid' / 'tests/test.sh').unlink()
    target = reports / ('catalog' + suffix)
    assert main([*args, '--write-catalog', str(target)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['locked_tasks'] == ['A', 'B']
    assert summary['status_counts'] == {'NEEDS_PROBE': 2, 'INVALID': 1, 'UNSUPPORTED': 1}
    entries = read_json(target) if suffix == '.json' else read_lines(target)
    assert entries[0] == {'id': 'A', 'path': '../tasks/A', 'revision': 'v1',
                          'task_digest': tree_digest(tasks / 'A'),
                          'reward_profile': {'key': 'reward', 'scale': 1.0, 'offset': 0.0, 'raw_range': [0, 1]}}
    rows = {row['task']: row for path in reports.glob('*.jsonl') if path != target for row in read_lines(path)}
    assert rows['invalid']['reasons'] == ['missing tests/test.sh']
    assert rows['unsupported']['reasons'] == ['accelerator_task_requires_resources']
    assert all(not row['trainable'] and not row['evaluable'] and row['later_stages'] == 'not_attempted'
               for row in rows.values())
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)['attempts'] == 9


def test_inspection_explicit_selection_profile_and_no_overwrite(tmp_path):
    for name in 'ABC':
        make_task(tmp_path / 'tasks' / name)
    target = tmp_path / 'locks' / 'chosen.jsonl'
    profile = tmp_path / 'reward.json'
    profile.write_text('{"key":"score","raw_range":null}')
    args = [*inspect_args(tmp_path), '--task', 'B', '--task', 'A', '--reward-profile', str(profile),
            '--write-catalog', str(target)]
    assert main(args) == 0
    locks = read_lines(target)
    assert [row['id'] for row in locks] == ['B', 'A']
    assert all(row['reward_profile'] == read_json(profile) for row in locks)
    before = target.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and target.read_bytes() == before


@pytest.mark.parametrize('selectors, error', [
    (['A', 'A'], 'duplicate'), ([''], 'nonempty'), (['unknown'], 'unknown task ID'),
    (['unavailable'], 'UNSUPPORTED'), (['broken'], 'INVALID'),
])
def test_inspection_rejects_selection(tmp_path, capsys, selectors, error):
    make_task(tmp_path / 'tasks' / 'A')
    make_task(tmp_path / 'tasks' / 'unavailable', 'gpus = 1\n')
    make_task(tmp_path / 'tasks' / 'broken', 'invalid')
    target = tmp_path / 'catalog.json'
    args = [*inspect_args(tmp_path), '--write-catalog', str(target)]
    with pytest.raises(SystemExit) as failure:
        main([*args, *(part for name in selectors for part in ('--task', name))])
    assert failure.value.code == 2 and error in capsys.readouterr().err
    assert not target.exists()
    assert len(read_lines(next((tmp_path / 'reports').glob('*.jsonl')))) == 3


def test_inspection_ambiguous_empty_or_unsafe_output(tmp_path):
    tasks = tmp_path / 'tasks'
    make_task(tasks / 'bad', 'gpus = 1\n')
    args = [*inspect_args(tmp_path), '--write-catalog']
    target = tmp_path / 'empty.json'
    with pytest.raises(SystemExit):
        main([*args, str(target)])
    assert not target.exists()
    make_task(tasks / 'A')
    before = tree_digest(tasks / 'A')
    for output in (tasks / 'A' / 'nested' / 'tasks.json', tmp_path / 'catalog.yaml'):
        with pytest.raises(SystemExit):
            main([*args, str(output)])
        assert not output.exists()
    assert tree_digest(tasks / 'A') == before
    make_task(tasks / 'another' / 'A')
    with pytest.raises(SystemExit):
        main([*args, str(target), '--task', 'A'])
    assert not target.exists()


@pytest.mark.parametrize('suffix, provider', [('.json', NativeTaskProvider()), ('.jsonl', JsonlTaskProvider())])
@pytest.mark.parametrize('fault', ['duplicate id', 'duplicate key', 'duplicate field', 'bad profile',
                                   'blank key', 'bad range', 'NaN', '1e999', 'malformed row', 'blank id',
                                   'missing revision', 'bad digest', 'unexpected field', 'task change'])
def test_strict_native_locks(tmp_path, suffix, provider, fault):
    first = make_task(tmp_path / 'A')
    second = make_task(tmp_path / 'B')
    if fault == 'duplicate id':
        second['id'] = 'A'
    elif fault == 'unexpected field':
        second['provider'] = 'example:unknown'
    elif fault == 'bad profile':
        second['reward_profile']['scale'] = True
    elif fault == 'blank key':
        second['reward_profile']['key'] = ' '
    elif fault == 'bad range':
        second['reward_profile']['raw_range'] = [1, 0]
    elif fault == 'blank id':
        second['id'] = ' '
    elif fault == 'missing revision':
        del second['revision']
    elif fault == 'bad digest':
        second['task_digest'] = 'z' * 64
    elif fault == 'task change':
        (tmp_path / 'B' / 'instruction.md').write_text('changed')
    row = json.dumps(second)
    if fault == 'malformed row':
        row = row[:-1]
    if fault == 'duplicate field':
        row = row.replace('"id":', '"id":"other", "id":')
    if fault == 'duplicate key':
        row = row.replace('"key":', '"key":"other", "key":')
    if fault in ('NaN', '1e999'):
        row = row.replace('"key":', f'"scale":{fault}, "key":')
    path = tmp_path / ('catalog' + suffix)
    rows = [json.dumps(first), row]
    path.write_text('\n'.join(rows) if suffix == '.jsonl' else '[' + ','.join(rows) + ']')
    error = 'line 2' if suffix == '.jsonl' else None
    with pytest.raises(ValueError, match=error):
        provider.catalog({'tasks': {'catalog': str(path)}})
    if fault == 'task change':
        assert lock_task('A', catalog=path).task_digest == first['task_digest']
        with pytest.raises(ValueError, match='content changed'):
            lock_task('B', catalog=path)
    else:
        # A match on the first line must not hide invalid metadata later in the catalog.
        with pytest.raises(ValueError, match=error):
            lock_task('A', catalog=path)
        with pytest.raises(ValueError, match=error):
            lock_task('B', catalog=path)


def test_jsonl_blank_line_and_invalid_reward_binding(tmp_path):
    row = make_task(tmp_path / 'tasks' / 'A')
    target = tmp_path / 'catalog.jsonl'
    profile = tmp_path / 'profile.json'
    profile.write_text('{"raw_range":[1,0]}')
    with pytest.raises(SystemExit):
        main([*inspect_args(tmp_path), '--reward-profile', str(profile), '--write-catalog', str(target)])
    assert not target.exists()
    target.write_text(json.dumps(row) + '\n\n')
    with pytest.raises(ValueError, match='blank JSONL catalog line: 2'):
        JsonlTaskProvider().catalog({'tasks': {'catalog': str(target)}})
    with pytest.raises(ValueError, match='blank JSONL catalog line: 2'):
        lock_task('A', catalog=target)


def run_python(*args):
    completed = subprocess.run([sys.executable, '-B', *args], text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    return completed.stdout


def test_external_adapter_writes_rechecked_native_locks(tmp_path, monkeypatch):
    external = tmp_path / 'producer'
    external.mkdir()
    make_task(external / 'source')
    (external / 'adapter.py').write_text('''from harborrl.tasks.content import tree_digest

def catalog(path):
    yield {"id": "external", "revision": "v1", "path": str(path),
           "task_digest": tree_digest(path), "reward_profile": {"key": "score"}}
''')
    script = external / 'produce.py'
    script.write_text('''from pathlib import Path
import sys
import adapter
from harborrl.tasks import write_catalog

base = Path(__file__).parent
write_catalog(base / "result.json", adapter.catalog(base / "source"))
assert not {"ray", "torch", "harbor", "harborrl.math_registry"}.intersection(sys.modules)
''')
    monkeypatch.setenv('PYTHONPATH', str(ROOT))
    run_python(str(script))
    target = external / 'result.json'
    assert read_json(target)[0]['path'] == 'source'
    entries = NativeTaskProvider().catalog({'tasks': {'catalog': str(target)}})
    assert entries[0]['id'] == 'external'
    entries[0]['task_digest'] = '0' * 64
    with pytest.raises(ValueError, match='content changed'):
        write_catalog(external / 'bad.jsonl', entries)
    assert not (external / 'bad.jsonl').exists()


def training_file(root, suffix='.json'):
    path, _ = native_config(root)
    target = root / ('locked' + suffix)
    write_catalog(target, [make_task(root / 'A'), make_task(root / 'B')])
    config = yaml.safe_load(path.read_text())
    config['tasks']['catalog'] = target.name
    config['profiling'] = {'mode': 'off'}
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize('suffix', ['.json', '.jsonl'])
def test_train_json_replay_in_new_process(tmp_path, monkeypatch, suffix):
    path = training_file(tmp_path, suffix)
    monkeypatch.setenv(POLICY_ENV, '{"max_attempts_per_rollout":7}')
    text = run_python('-m', 'harborrl.cli', 'train', str(path), '-task', 'A', '--dry-run')
    plan = json.loads(text)
    assert plan['config']['tasks']['ids'] == ['A']
    assert [row['id'] for row in plan['native_tasks']['entries']] == ['A']
    assert plan['native_tasks']['generation_policy']['max_attempts_per_rollout'] == 7
    plan_file = tmp_path / 'plan.json'
    plan_file.write_text(text, encoding='utf-8')
    monkeypatch.setenv(POLICY_ENV, 'invalid ambient value')
    root = tmp_path / 'prepared'
    result = json.loads(run_python(*plan['command'][1:], str(plan_file), '--materialize-only', str(root)))
    locked = read_json(result['materialized_catalog'])
    assert [row['id'] for row in locked] == ['A']
    prompts = read_lines(Path(result['prompt_data']))
    assert len(prompts) == 1 and prompts[0]['metadata']['native_task'] == locked[0]
    assert prompts[0]['task'] == 'Instruction for A\n'
    assert ('task_provider' in prompts[0]['metadata']) == (suffix == '.jsonl')


def test_inspected_orders_materialize_with_training_template(tmp_path, capsys, monkeypatch):
    template = ROOT / 'examples/native/train_qwen_native.yaml'
    task = shutil.copytree(template.parent / 'tasks/orders', tmp_path / 'tasks/orders')
    monkeypatch.chdir(tmp_path)
    target = tmp_path / 'tasks.jsonl'
    assert main([*inspect_args(tmp_path), '--task', 'orders', '--write-catalog', str(target)]) == 0
    assert json.loads(capsys.readouterr().out)['locked_tasks'] == ['orders']
    assert main(['train', str(template), '--set', f'tasks.catalog={target.as_posix()}',
                 '-task', 'orders', '--dry-run']) == 0
    plan = tmp_path / 'plan.json'
    plan.write_text(capsys.readouterr().out, encoding='utf-8')
    assert native_train.main([str(plan), '--materialize-only', str(tmp_path / 'inputs')]) == 0
    paths = json.loads(capsys.readouterr().out)
    entry, = read_json(paths['materialized_catalog'])
    row, = read_lines(Path(paths['prompt_data']))
    assert entry['id'] == 'orders' and entry['task_digest'] == tree_digest(task)
    assert row['metadata']['native_task'] == entry
    assert row['task'] == (task / 'instruction.md').read_text(encoding='utf-8')


def test_selection_and_legacy_plans(tmp_path):
    path = training_file(tmp_path)
    for invalid in ([], [''], ['A', 'A'], 'A'):
        with pytest.raises(ValueError, match='selector'):
            load_config(path, task_ids=invalid)
    with pytest.raises(ValueError, match='not found'):
        launch_plan(load_config(path, task_ids=['missing']))
    selected = load_config(path, task_ids=['B'])
    assert selected.task_ids == ('B',)
    assert [row['id'] for row in catalog(json.loads(json.dumps(selected)))] == ['B']
    assert [row['id'] for row in catalog(load_config(path, ['tasks.ids=[B]']))] == ['B']
    legacy = launch_plan(load_config(path))
    assert legacy['native_tasks']['generation_policy'] == {
        'max_attempts_per_rollout': 32, 'max_failed_groups_per_rollout': 8, 'max_reruns_per_seed': 2}
    del legacy['native_tasks']
    del legacy['environment'][POLICY_ENV]
    materialized, _ = evidence._materialize(legacy, tmp_path / 'legacy')
    assert [row['id'] for row in read_json(materialized)] == ['A', 'B']


def test_only_selected_entries_contribute_to_identity(tmp_path):
    config = load_config(training_file(tmp_path))
    full = launch_plan(config)
    config['tasks']['ids'] = ['A']
    selected = launch_plan(config)
    path = Path(config['tasks']['catalog'])
    rows = read_json(path)
    rows[1]['revision'] = 'updated'
    path.write_text(json.dumps(rows))
    assert [row['id'] for row in replay_catalog(selected)] == ['A']
    with pytest.raises(ValueError, match='identity'):
        replay_catalog(full)


def test_identity_separates_site_and_behavior(tmp_path, monkeypatch):
    path = training_file(tmp_path / 'original')
    config = load_config(path, task_ids=['A'])
    initial = launch_plan(config)['native_tasks']
    moved = training_file(tmp_path / 'moved', '.jsonl')
    other = launch_plan(load_config(moved, ['model.checkpoint=another'], task_ids=['A']))['native_tasks']
    assert initial['logical_digest'] == other['logical_digest']
    assert initial['site_digest'] != other['site_digest']
    assert str(tmp_path) not in json.dumps(initial)
    for change in ('sampling.max_tokens=64', 'training.seed=7', 'training.learning_rate=0.01'):
        changed = launch_plan(load_config(path, [change], task_ids=['A']))['native_tasks']
        assert initial['logical_digest'] != changed['logical_digest']
        assert initial['site_digest'] == changed['site_digest']
    assert initial['logical_digest'] != launch_plan(load_config(path, task_ids=['B']))['native_tasks']['logical_digest']
    monkeypatch.setenv(POLICY_ENV, '{"max_failed_groups_per_rollout":1}')
    assert initial['logical_digest'] != launch_plan(config)['native_tasks']['logical_digest']


@pytest.mark.parametrize('change', ['revision', 'reward', 'content', 'relocked', 'path', 'profile',
                                    'selector', 'budget', 'extra env', 'sampling', 'deployment', 'identity'])
def test_refuse_drift_before_preflight_or_materialization(tmp_path, capsys, change, monkeypatch):
    from harborrl.platform import preflight

    path = training_file(tmp_path)
    assert main(['train', str(path), '-task', 'A', '--dry-run']) == 0
    plan = json.loads(capsys.readouterr().out)
    config = plan['config']
    source = Path(config['tasks']['catalog'])
    entries = read_json(source)
    if change == 'revision':
        entries[0]['revision'] = 'v2'
    elif change == 'reward':
        entries[0]['reward_profile']['scale'] = 2.0
    elif change in ('content', 'relocked'):
        (tmp_path / 'A' / 'instruction.md').write_text('replacement')
        if change == 'relocked':
            entries[0]['task_digest'] = tree_digest(tmp_path / 'A')
    elif change == 'path':
        shutil.copytree(tmp_path / 'A', tmp_path / 'copy')
        entries[0]['path'] = 'copy'
    elif change == 'profile':
        profile = Path(config['harness']['profile'])
        profile.write_text(json.dumps({**read_json(profile), 'max_turns': 12}))
    elif change == 'selector':
        del config['tasks']['ids']
    elif change == 'budget':
        plan['environment'][POLICY_ENV] = '{"max_attempts_per_rollout":77}'
    elif change == 'extra env':
        plan['environment']['HARBORRL_UNDECLARED'] = 'unexpected'
    elif change == 'sampling':
        config['sampling']['max_attempts'] += 1
    elif change == 'deployment':
        plan['deployment']['config']['gpu_target']['expected_gpus'] += 1
    elif change == 'identity':
        plan['native_tasks']['entries'][0]['id'] = 'B'
    source.write_text(json.dumps(entries))
    monkeypatch.setattr(preflight, 'doctor', lambda _: pytest.fail('unexpected live checks'))
    assert native_train.doctor(plan)[0]['ok'] is False
    with pytest.raises(ValueError):
        evidence._materialize(plan, tmp_path / 'refused')
    assert not (tmp_path / 'refused').exists()


@pytest.mark.parametrize('raw', ['null', '[]', 'broken', '{"unknown":1}', '{"max_reruns_per_seed":false}',
                                 '{"max_attempts_per_rollout":0}', '{"max_failed_groups_per_rollout":1.5}',
                                 '{"max_reruns_per_seed":2,"max_reruns_per_seed":3}',
                                 '{"max_attempts_per_rollout":1}'])
def test_reject_invalid_or_insufficient_dynamic_budget(tmp_path, monkeypatch, raw):
    config = load_config(training_file(tmp_path), ['sampling.dynamic_sampling_max_extra_groups=1'])
    monkeypatch.setenv(POLICY_ENV, raw)
    with pytest.raises(ValueError, match=POLICY_ENV):
        launch_plan(config)


def test_service_and_local_inputs_use_frozen_selection_and_policy(tmp_path, monkeypatch, capsys):
    from harborrl.deployment import controller
    from harborrl.deployment.training_target import local_target
    from harborrl.platform import preflight
    from harborrl.platform.hub_train import rollout_environment

    path = training_file(tmp_path)
    deployment = tmp_path / 'site.yaml'
    deployment.write_text(yaml.safe_dump(deployment_mapping(tmp_path)))
    monkeypatch.setenv(POLICY_ENV, '{"max_reruns_per_seed":0,"max_attempts_per_rollout":9}')
    monkeypatch.setenv('HARBORRL_UNDECLARED', 'unused-marker')
    assert main(['train', str(path), '-task', 'A', '--deployment', str(deployment), '--dry-run']) == 0
    text = capsys.readouterr().out
    assert 'unused-marker' not in text
    plan = json.loads(text)
    monkeypatch.setenv(POLICY_ENV, '{}')
    expected = {'max_attempts_per_rollout': 9, 'max_reruns_per_seed': 0, 'max_failed_groups_per_rollout': 8}

    def offline_checks(plan):
        return [{'task': entry['id'], 'ok': True} for entry in catalog(plan['config'])]

    def prepare_only(plan, deployment, *, checks):
        assert checks == [{'task': 'A', 'ok': True}]
        root = tmp_path / 'prepared'
        locked, prompts = controller._materialize(plan, root)
        assert read_json(locked) == replay_catalog(plan)
        assert [row['id'] for row in read_json(locked)] == ['A']
        environment = evidence.run_environment(plan, root, locked, prompts)
        child = local_target(plan, environment=environment)
        service = controller._rollout_environment(plan, deployment, environment)
        for values in (child.env, service, rollout_environment(environment)):
            assert json.loads(values[POLICY_ENV]) == expected
            assert values['HARBORRL_NATIVE_CATALOG'] == str(locked)
            assert 'HARBORRL_UNDECLARED' not in values
        effective = evidence.effective_config(plan, environment, {}, {}, checks)
        assert effective['native_tasks'] == plan['native_tasks']
        return 0

    monkeypatch.setattr(preflight, 'doctor', offline_checks)
    monkeypatch.setattr(controller, 'dispatch_service', prepare_only)
    assert native_train.dispatch(plan) == 0
