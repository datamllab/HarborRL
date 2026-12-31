"""Loopback-only contracts for native Hub submission and GPU assignment."""
import json
import os
import socket
import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from test_deployment_config import deployment_mapping
from test_native_task_plan import training_file

from harborrl.backends.slime_v032 import hub_rollout_client, rollout
from harborrl.backends.slime_v032.versions import SLIME_COMMIT
from harborrl.cli import main
from harborrl.config import ROOT
from harborrl.deployment import controller, hub_client, remote
from harborrl.deployment import preflight as topology
from harborrl.deployment.hub_server import HubManager, make_hub_server
from harborrl.deployment.training_target import LocalTrainingTarget
from harborrl.platform import native_train, preflight
from harborrl.platform.hub_train import rollout_environment
from harborrl.trajectories.native import read_json


def forbidden(*args, **kwargs):
    pytest.fail('unexpected process, live probe or training launch')


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(os, 'environ', {})
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    monkeypatch.setattr(subprocess, 'run', forbidden)
    monkeypatch.setattr(remote, 'run_ssh', forbidden)
    monkeypatch.setattr(topology, '_local_runner', forbidden)
    monkeypatch.setattr(preflight, '_gpu_budget', forbidden)
    monkeypatch.setattr(native_train, '_source_audit', forbidden)
    monkeypatch.setattr(native_train, '_run_root', forbidden)
    monkeypatch.setattr(LocalTrainingTarget, 'launch', forbidden)
    monkeypatch.setattr(socket, 'getfqdn', lambda host: 'hub.invalid')
    config = training_file(tmp_path)
    training = yaml.safe_load(config.read_text())
    runner = tmp_path / 'runner'
    runner.touch()
    training['harbor'].update(runner_transport='local', workers=[], python=str(runner))
    for key in ('checkpoint', 'reference'):
        (tmp_path / key).mkdir()
        training['model'][key] = str(tmp_path / key)
    config.write_text(yaml.safe_dump(training))
    token_file = tmp_path / 'hub-token'
    token_file.write_text('synthetic-test-value\n')
    token_file.chmod(0o600)
    env_file = tmp_path / 'settings.json'
    env_file.write_text(json.dumps({'HARBORRL_HUB_SERVING_ENDPOINT': 'http://pool.invalid:30000'}))
    raw = deployment_mapping(tmp_path, manager={'mode': 'hub', 'run_token_file': str(token_file)},
                             gpu_target={'id': 'node', 'transport': 'http_pull', 'ssh': None,
                                         'source_dir': str(ROOT), 'train_python': sys.executable,
                                         'environment_file': str(env_file)},
                             rollout={'provider': 'hub_pull', 'workers': []})
    manager = raw['manager']
    manager['gpu_pool'] = [dict(raw['gpu_target'], id='other'), dict(raw['gpu_target'])]
    deployment = tmp_path / 'shared.yaml'
    requests = []
    with closing(HubManager(hub_config=manager, run_root=raw['storage']['run_root'], token_file=token_file)) as hub:
        with make_hub_server(hub, host='127.0.0.1', port=0) as server:
            port = server.server_port
            url = f'http://hub.invalid:{port}'
            # A synthetic DNS entry keeps the deployment schema and HTTP handlers intact.
            def address(host, requested_port, *args, **kwargs):
                assert (host, int(requested_port)) == ('hub.invalid', port)
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('127.0.0.1', port))]

            monkeypatch.setattr(socket, 'getaddrinfo', address)
            manager.update(hub_port=port, hub_url=url)
            for gpu in manager['gpu_pool']:
                gpu['pull_url'] = url
            deployment.write_text(yaml.safe_dump(raw))
            handler = server.RequestHandlerClass
            monkeypatch.setattr(handler, 'log_request', lambda self, *args: requests.append((self.command, self.path)))
            puller = hub_client.GpuPuller(hub_client.PullerConfig(
                url, 'node', 'gpu', hub.hub_token, working_dir=str(tmp_path / 'puller'),
                deployment_file=str(deployment)))
            thread = threading.Thread(target=server.serve_forever, args=(.01,))
            thread.start()
            try:
                yield SimpleNamespace(hub=hub, puller=puller, url=url, handler=handler, requests=requests,
                                      raw=raw, deployment=deployment, token_file=token_file, env_file=env_file,
                                      args=['train', str(config), '--deployment', str(deployment)])
            finally:
                server.shutdown()
                thread.join(2)


def plan_for(site, capsys):
    assert main([*site.args, '--submit-hub', '--dry-run']) == 0
    return json.loads(capsys.readouterr().out)


def pull(site, capsys):
    assert main([*site.args, '--submit-hub']) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['status'] == 'submitted' and receipt['status_url'] == site.url + '/hub/runs/' + receipt['run_id']
    site.hub._schedule_pending_runs()
    assert site.hub.gpu_pool['other'].status == 'idle'
    task = site.puller._pull_task()
    assert task['run_id'] == receipt['run_id']
    assert site.puller._pull_task() is None
    return task


def test_managed_rollout_preserves_omissions_and_explicit_overrides(site, capsys, monkeypatch):
    from harborrl.deployment.hub_dispatch import rollout_environment as managed_environment

    plan = plan_for(site, capsys)
    wait, size = 'HARBORRL_HUB_STATUS_WAIT_S', 'HARBORRL_HUB_SUBMIT_BATCH_SIZE'
    values = managed_environment(plan, site.raw)
    assert wait not in values and size not in values
    site.env_file.write_text(json.dumps({**read_json(site.env_file), wait: 0, size: 1}))
    values = managed_environment(plan, site.raw)
    assert values[wait] == '0' and values[size] == '1'
    monkeypatch.setenv(size, '4')
    values = rollout_environment(managed_environment(plan, site.raw))
    assert values[wait] == '0' and values[size] == '4' and not values['HARBORRL_HUB_ENV_FILE']
    assert site.requests == []


def test_offline_actions_and_missing_consent(site, capsys, tmp_path):
    site.token_file.unlink()
    plan = plan_for(site, capsys)
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    assert native_train.main([str(path), '--materialize-only', str(tmp_path / 'offline')]) == 0
    assert main(['doctor', *site.args[1:]]) == 0
    os.environ['HARBORRL_SUBMIT_HUB'] = '1'
    os.environ['RUN_ID'] = 'run_' + '0' * 24
    assert main(site.args) == 1
    assert '--submit-hub' in capsys.readouterr().err
    assert native_train.dispatch(dict(plan, hub_worker=True, submit_hub=True)) == 1
    with pytest.raises(ValueError, match='--submit-hub'):
        controller.dispatch_service(plan, plan['deployment']['config'], checks=[])
    for args in (['doctor', *site.args[1:]], site.args[:2]):
        with pytest.raises(SystemExit) as error:
            main([*args, '--submit-hub'])
        assert error.value.code == 2
    assert not topology.gpu_checks(plan, plan['deployment']['config'])[0]['ok']
    assert site.requests == [] and not site.hub.runs


def cpu_probes(tmp_path, monkeypatch, events, failure):
    slime = tmp_path / 'slime'
    presets = slime / 'scripts/models'
    presets.mkdir(parents=True)
    (presets / 'qwen3-8B.sh').touch()
    (slime / 'train.py').touch()
    os.environ['SLIME_DIR'] = str(slime)

    def run_probe(command, **kwargs):
        if command[0] == 'git':
            output = SLIME_COMMIT
        elif command[-1] == '--probe':
            assert command[1:3] == ['-m', 'harborrl.rollout.harbor_job.runner']
            events.append('runner')
            output = json.dumps({'python': '3.12', 'harbor_version': 'wrong' if failure == 'runner' else '0.23.0'})
        else:
            assert command[1] == '-c' and command[2].startswith('import slime.')
            output = ''
        return subprocess.CompletedProcess(command, 0, output, '')

    def gpu_list(command, **kwargs):
        assert command.startswith('nvidia-smi')
        events.append('devices')
        return subprocess.CompletedProcess(command, 0, '\n'.join(map(str, range(8))), '')

    def budget(required, *, devices, exact):
        assert required == 8 and not exact
        assert devices == list(map(str, range(8)))
        events.append('budget')
        return {'resource': 'visible GPU budget', 'ok': failure != 'budget'}

    monkeypatch.setattr(topology, '_local_runner', lambda: (gpu_list, lambda expression: (True, None)))
    monkeypatch.setattr(preflight, '_gpu_budget', budget)
    monkeypatch.setattr(preflight.importlib.metadata, 'version', lambda package: 'test')
    monkeypatch.setattr(subprocess, 'run', run_probe)
    monkeypatch.setattr(native_train, '_source_audit', lambda root: {'commit': 'test'})


@pytest.mark.parametrize('outcome', ['completed', 'cancelled', 'runner', 'budget', 'cancel-before-start'])
def test_real_http_handoff(site, tmp_path, monkeypatch, capsys, outcome):
    task = pull(site, capsys)
    run_id = task['run_id']
    root = tmp_path / 'runs/training' / run_id
    events = []
    cpu_probes(tmp_path, monkeypatch, events, outcome)

    def execute(cmd, *, env, cwd, task_id, label):
        assert cwd == str(ROOT) and task_id == task['task_id'] and label == 'GPU'
        assert cmd[:3] == [sys.executable, '-m', 'harborrl.platform.native_train']
        assert cmd[4:] == ['--hub-worker', run_id, task_id, str(site.deployment.resolve())]
        assert env['RUN_ID'] == run_id and site.hub.hub_token not in Path(cmd[3]).read_text(encoding='utf-8')
        events.append('native')
        with monkeypatch.context() as patch:
            patch.setattr(os, 'environ', env)
            return native_train.main(cmd[3:])

    def launch(target):
        events.append('launch')
        assert target.command == ['bash', str(ROOT / 'harborrl/platform/slime_train.sh')]
        assert target.env['TRAIN_PYTHON'] == sys.executable
        assert target.env['RUN_NAME'] == run_id and target.env['RUN_DIR'] == str(root)
        assert target.env['HARBORRL_SKIP_GLOBAL_CLEANUP'] == '1'
        with monkeypatch.context() as patch:
            patch.setattr(os, 'environ', rollout_environment(target.env))
            assert rollout.hub_rollout_enabled()
            client = hub_rollout_client.client_from_environment()
            assert client.run_id == os.environ['RUN_ID'] == run_id
            assert client.base_url == site.url and client.token == site.hub.hub_token
            assert client.prepare_dispatch(None) == 8
            options = rollout.hub_dispatch_config().options
            assert options['serving_endpoint'] == 'http://pool.invalid:30000'
            assert options['hf_ckpt'] == str(tmp_path / 'checkpoint')
            assert options['max_context'] == 1024 and options['max_output_tokens'] == 128
            assert options['audited_raw_logprobs'] and options['tokenizer_digest'] == '1' * 64
            attempt = client.submit_attempt({'group_id': 'group', 'slot_id': '0'})
            assert site.hub.runs[run_id].rollout_tasks == [attempt]
            worker = hub_client.RolloutPuller(hub_client.PullerConfig(site.url, 'worker', 'rollout', client.token))
            claimed = worker._pull_task()
            assert claimed['run_id'] == run_id and claimed['task_id'] == attempt
            if outcome == 'cancelled':
                receipt = hub_client._http_request(site.url + '/hub/runs/' + run_id, token=client.token, method='DELETE')
                assert set(receipt['unconfirmed_tasks']) == {attempt, task['task_id']}
                assert client.task_status([attempt])['tasks'][attempt]['status'] == 'cancelled'
                with pytest.raises(hub_rollout_client.HubRolloutError):
                    client.submit_attempt({'group_id': 'second'})
            worker._post_result(attempt, success=outcome == 'completed', result={})

    monkeypatch.setattr(site.puller, '_stream_process', execute)
    monkeypatch.setattr(LocalTrainingTarget, 'launch', launch)
    monkeypatch.setattr(LocalTrainingTarget, 'wait', lambda target: int(outcome != 'completed'))
    if outcome == 'cancel-before-start':
        site.hub.cancel_run(run_id, token=site.hub.hub_token)
    site.puller._execute_task(task)
    expected = ['native']
    if outcome != 'cancel-before-start':
        expected.extend(['devices', 'runner', 'budget'])
    if outcome in ('completed', 'cancelled'):
        expected.append('launch')
        assert read_json(root / 'effective-config.json')['environment']['RUN_ID'] == run_id
    else:
        assert not root.exists()
    assert events == expected
    assert site.requests.count(('POST', '/hub/runs')) == site.requests.count(('POST', '/report/gpu_status')) == 1
    assert list(site.hub.runs) == [run_id] and site.hub.gpu_pool['node'].status == 'idle'
    assert site.hub.runs[run_id].status == ('completed' if outcome == 'completed' else 'failed')
    output = capsys.readouterr()
    assert site.hub.hub_token not in output.out + output.err
    for path in (tmp_path / 'runs').rglob('*'):
        if path.is_file():
            assert site.hub.hub_token.encode() not in path.read_bytes()


@pytest.mark.parametrize('fault', ['missing', 'empty', 'wrong', 'unprotected', 'manager', 'endpoint', 'service',
                                   'remap', 'url', 'identity', 'checkpoint', 'token-path'])
def test_missing_or_conflicting_settings_never_submit(site, fault, capsys):
    if fault == 'missing':
        site.token_file.unlink()
    elif fault == 'empty':
        site.token_file.write_text('  \n')
    elif fault == 'wrong':
        site.token_file.write_text('wrong-value')
    elif fault == 'unprotected':
        site.hub.hub_token = None
    elif fault == 'manager':
        site.hub.hub_config['id'] = 'different'
    elif fault == 'endpoint':
        site.env_file.write_text('{}')
    else:
        name = {'service': 'HARBORRL_ROLLOUT_SERVICE_URL', 'remap': 'HARBORRL_HUB_TASK_PATH_MAP',
                'url': 'HARBORRL_HUB_URL', 'identity': 'RUN_ID', 'checkpoint': 'HARBORRL_HUB_HF_CKPT',
                'token-path': 'HARBORRL_HUB_TOKEN_FILE'}[fault]
        site.env_file.write_text(json.dumps({**read_json(site.env_file), name: 'conflict'}))
    assert main([*site.args, '--submit-hub']) == 1
    output = capsys.readouterr()
    assert 'synthetic-test-value' not in output.err and 'wrong-value' not in output.err and not output.out
    assert ('POST', '/hub/runs') not in site.requests and not site.hub.runs


@pytest.mark.parametrize('fault', ['command', 'deployment-lock', 'legacy', 'task', 'source', 'policy', 'summary'])
def test_frozen_plan_must_replay_before_http(site, tmp_path, fault, capsys):
    plan = plan_for(site, capsys)
    if fault == 'command':
        plan['training_command'] = ['other']
    elif fault == 'deployment-lock':
        del plan['native_tasks']['deployment_digest']
    elif fault == 'legacy':
        del plan['native_tasks'], plan['environment']['HARBORRL_NATIVE_GENERATION_POLICY']
    elif fault == 'task':
        (tmp_path / 'A/instruction.md').write_text('changed')
    elif fault == 'source':
        site.raw['manager']['id'] = 'changed'
        site.deployment.write_text(yaml.safe_dump(site.raw))
    elif fault == 'policy':
        plan['environment']['HARBORRL_NATIVE_GENERATION_POLICY'] = '{}'
    else:
        plan['deployment']['gpu']['transport'] = 'ssh'
    assert native_train.dispatch(plan, submit_hub=True) == 1
    assert not site.requests


@pytest.mark.parametrize('fault', ['transport', 'provider', 'pool', 'storage', 'pull-url', 'output', 'service'])
def test_incompatible_deployment(site, fault):
    if fault == 'transport':
        site.raw['gpu_target']['transport'] = 'local'
    elif fault == 'provider':
        site.raw['rollout']['provider'] = 'embedded'
    elif fault == 'pool':
        site.raw['manager']['gpu_pool'][1]['expected_gpus'] = 1
    elif fault == 'storage':
        site.raw['storage']['gpu_writable'] = False
    elif fault == 'pull-url':
        site.raw['manager']['gpu_pool'][1]['pull_url'] = 'http://different.invalid'
    elif fault == 'output':
        site.raw['storage']['run_root'] += '-different'
    else:
        site.raw['manager']['mode'] = 'service'
    site.deployment.write_text(yaml.safe_dump(site.raw))
    args = [*site.args, '--submit-hub']
    if fault == 'service':
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2
    else:
        assert main(args) == 1
    assert site.requests == []


@pytest.mark.parametrize('fault', ['deployment', 'worker', 'module', 'environment', 'command', 'content',
                                   'legacy', 'identity', 'path', 'token'])
def test_puller_refuses_conflicting_task(site, tmp_path, monkeypatch, capsys, fault):
    task = pull(site, capsys)
    monkeypatch.setattr(site.puller, '_stream_process', forbidden)
    if fault == 'deployment':
        task['deployment']['gpu_target']['train_python'] = 'other'
    elif fault == 'worker':
        site.puller.config.source_dir = 'other'
    elif fault == 'module':
        task['train_module'] = 'other'
    elif fault == 'environment':
        task['environment'] = {'RUN_ID': 'other'}
    elif fault == 'command':
        task['plan']['training_command'] = ['other']
    elif fault == 'content':
        (tmp_path / 'B/instruction.md').write_text('changed')
    elif fault == 'legacy':
        del task['plan']['native_tasks']
    elif fault == 'identity':
        os.environ['RUN_ID'] = 'other'
    elif fault == 'path':
        task['run_id'] = '../other'
    else:
        site.token_file.unlink()
    with pytest.raises(hub_client.TaskExecutionError):
        site.puller._execute_task(task)
    assert site.hub.gpu_pool['node'].status == 'idle'
    assert site.requests.count(('POST', '/hub/runs')) == 1 and not (tmp_path / 'puller').exists()


@pytest.mark.parametrize('fault', ['wrong-task', 'missing-run', 'changed-plan', 'wrong-role'])
def test_native_worker_requires_live_assignment(site, tmp_path, fault, capsys):
    task = pull(site, capsys)
    if fault == 'changed-plan':
        site.hub.runs[task['run_id']].plan['config']['sampling']['max_tokens'] += 1
    if fault == 'wrong-role':
        task['plan']['deployment']['config']['manager']['mode'] = 'embedded'
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(task['plan']))
    args = [str(path), '--hub-worker', 'run_' + '0' * 24 if fault == 'missing-run' else task['run_id'],
            'gpu_' + '0' * 16 if fault == 'wrong-task' else task['task_id'], str(site.deployment)]
    assert native_train.main(args) == 1
    assert site.requests.count(('POST', '/hub/runs')) == 1


@pytest.mark.parametrize('fault', ['http', 'status', 'schema', 'run-id', 'missing', 'redirect', 'timeout', 'body'])
def test_uncertain_submission_is_never_repeated(site, fault, monkeypatch, capsys):
    reply = site.handler.reply
    original_open = hub_client.urlopen

    def uncertain(handler, status, body):
        if handler.path == '/hub/runs':
            assert status == 201
            if fault == 'http':
                status = 200
            elif fault == 'status':
                body['status'] = 'failed'
            elif fault == 'schema':
                body['schema_version'] = 'other'
            elif fault == 'run-id':
                body['run_id'] = '../invalid'
            elif fault == 'missing':
                del body['run_id']
            elif fault == 'body':
                body = [handler.headers.get('X-Api-Key')]
            elif fault == 'redirect':
                handler.send_response(302)
                handler.send_header('Location', site.url + '/redirected')
                handler.end_headers()
                return
        return reply(handler, status, body)

    def lose_response(request, *, timeout):
        assert timeout == site.raw['connectivity']['http_timeout_s']
        response = original_open(request, timeout=timeout)
        if fault == 'timeout' and request.get_method() == 'POST':
            response.close()
            raise TimeoutError
        return response

    monkeypatch.setattr(site.handler, 'reply', uncertain)
    monkeypatch.setattr(hub_client, 'urlopen', lose_response)
    assert main([*site.args, '--submit-hub']) == 1
    output = capsys.readouterr()
    assert 'outcome unknown' in output.err and site.hub.hub_token not in output.err and not output.out
    assert site.requests == [('GET', '/hub/status'), ('POST', '/hub/runs')]
    assert len(site.hub.runs) == 1


def test_protected_routes_authenticate_before_read_or_mutation(site):
    paths = {
        'GET': ('/hub/status', '/hub/runs/unknown', '/pull/gpu_task', '/pull/rollout_task',
                '/hub/rollout_tasks/capabilities'),
        'POST': ('/hub/runs', '/report/gpu_status', '/report/rollout_result', '/hub/rollout_tasks',
                 '/hub/rollout_tasks/batch', '/hub/rollout_tasks/status'),
        'DELETE': ('/hub/runs/unknown',),
    }
    for token in ('', 'wrong'):
        for method, endpoints in paths.items():
            for endpoint in endpoints:
                with pytest.raises(hub_client.HubClientError, match='401'):
                    hub_client._http_request(site.url + endpoint, token=token, method=method)
    assert not site.hub.runs and not site.hub.rollout_tasks
    site.hub.hub_token = None
    client = hub_rollout_client.HubRolloutClient(site.url, 'outside', '')
    task = client.submit_attempt({'slot_id': '1'})
    worker = hub_client.RolloutPuller(hub_client.PullerConfig(site.url, 'worker', 'rollout', ''))
    assert worker._pull_task()['task_id'] == task
    worker._post_result(task, success=True, result={})
    assert client.task_status([task])['tasks'][task]['status'] == 'completed'


def test_puller_rejects_other_hub_before_sending_credentials(site):
    with pytest.raises(ValueError, match='conflicts'):
        hub_client.GpuPuller(hub_client.PullerConfig(
            'http://other.invalid', 'node', 'gpu', site.hub.hub_token, deployment_file=str(site.deployment)))
    assert not site.requests


def test_credentials_do_not_follow_rollout_or_pull_redirects(site, monkeypatch):
    def redirect(handler, status, payload):
        handler.send_response(302)
        handler.send_header('Location', site.url + '/redirected')
        handler.end_headers()

    monkeypatch.setattr(site.handler, 'reply', redirect)
    client = hub_rollout_client.HubRolloutClient(site.url, 'external', site.hub.hub_token)
    with pytest.raises(hub_rollout_client.HubRolloutError, match='302'):
        client.task_status([])
    with pytest.raises(hub_client.HubClientError, match='302'):
        site.puller._pull_task()
    assert site.requests == [('POST', '/hub/rollout_tasks/status'), ('GET', '/pull/gpu_task')]
