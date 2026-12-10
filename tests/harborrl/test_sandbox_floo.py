"""Floo adapter CPU contract: config validation and SDK call mapping.

No live Floo resources: a fake sandbox stands in for floo-sandbox.
"""
import asyncio
import io

import pytest

pytest.importorskip('harbor.environments.opensandbox')

from harborrl.rollout.harbor_job.environments.floo import FlooEnvironment


def settings():
    return {'domain': 'https://api.getfloo.com', 'credential_file': 'key',
            'options': {'app_name': 'harborrl'},
            'bindings': [{'image': 'registry.example/task:locked',
                          'max_live_instances': 1, 'options': {}}]}


@pytest.mark.parametrize('change', ['app_name', 'domain', 'option', 'binding'])
def test_floo_config_rejects_invalid_platform_configuration(change):
    cfg = settings()
    if change == 'app_name':
        cfg['options'] = {}
    elif change == 'domain':
        cfg['domain'] = 'https://sandbox.example'
    elif change == 'option':
        cfg['options']['region'] = 'us-east'
    else:
        cfg['bindings'][0]['options'] = {'size': 'large'}
    with pytest.raises(ValueError):
        FlooEnvironment.validate_config(cfg)


def test_floo_config_accepts_app_and_org():
    cfg = settings()
    cfg['options']['org_id'] = 'org-test'
    FlooEnvironment.validate_config(cfg)


class FakeProcess:
    def __init__(self):
        self.stdout = io.StringIO('out\n')
        self.stderr = io.StringIO('')

    def wait(self):
        return 0


class FakeFilesystem:
    def __init__(self):
        self.files = {}

    def write_bytes(self, data, path):
        self.files[path] = data

    def read_bytes(self, path):
        return self.files[path]


class FakeSandbox:
    object_id = 'sbx-floo-test'

    def __init__(self):
        self.filesystem = FakeFilesystem()
        self.commands = []
        self.terminated = False

    def exec(self, *argv):
        self.commands.append(argv)
        return FakeProcess()

    def terminate(self):
        self.terminated = True


def make_env(tmp_path):
    env = object.__new__(FlooEnvironment)
    env.cfg = {**settings(), 'cleanup_timeout_s': 5}
    env.binding = env.cfg['bindings'][0]
    env.evidence = tmp_path
    env.record = {'sandbox_id': 'sbx-floo-test', 'runtime_digest': 'test', 'events': []}
    env._persistent_env = {}
    env._startup_reservation = None
    env._floo_sandbox = FakeSandbox()
    env._sandbox = env._floo_sandbox
    return env


def test_floo_exec_upload_download_and_stop(tmp_path):
    env = make_env(tmp_path)
    result = asyncio.run(env.exec('echo hi', cwd='/app', env={'A': 'b c'}))
    assert (result.stdout, result.return_code) == ('out\n', 0)
    argv = env._floo_sandbox.commands[-1]
    assert argv[:2] == ('bash', '-lc')
    assert "export A='b c';" in argv[2] and 'cd /app && echo hi' in argv[2]

    source = tmp_path / 'input.txt'
    source.write_bytes(b'payload')
    asyncio.run(env.upload_file(source, '/app/input.txt'))
    assert env._floo_sandbox.filesystem.files['/app/input.txt'] == b'payload'
    target = tmp_path / 'nested' / 'output.txt'
    asyncio.run(env.download_file('/app/input.txt', target))
    assert target.read_bytes() == b'payload'

    sandbox = env._floo_sandbox
    asyncio.run(env.stop(delete=True))
    assert sandbox.terminated is True
    assert env.record['state'] == 'deleted'
    assert env._floo_sandbox is None
