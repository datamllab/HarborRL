"""Installer and Harbor extension boundaries, with no live SDK or shell."""
import asyncio
import hashlib
import importlib.util
import json
import os
import shlex
import stat
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from harborrl.harnesses import agent_install
from harborrl.rollout.harbor_job import runner
from harborrl.rollout.harbor_job.sandbox_config import validate_sandbox

DATA = b'unchanged\x00\xff\r\n'
SHA = hashlib.sha256(DATA).hexdigest()
IMAGE = dict(mode='image_binary', version='1.2.3', binary='/opt/agents/claude', sha256=SHA)
PLATFORM = dict(system='Linux', machine='x86_64', libc='glibc 2.31', home='/tmp/harbor-test-home')


def config(root, lock, **extra):
    return validate_sandbox(dict(domain='https://sandbox.invalid', credential_file='unused',
                            bindings=[dict(image='fixture', max_live_instances=1)], installation=lock, **extra), base=root)


def test_image_path_is_remote_and_locked(tmp_path):
    for path in ('../agent', '/opt/../agent', '/opt//agent', '/opt/a/./b', '/tmp/tool', '/opt/a\\b', '/opt/a;id'):
        with pytest.raises(ValueError):
            config(tmp_path, dict(IMAGE, binary=path))
    for options in ({'overlap_binary_checksum': True}, {'batch_log_types': 1}):
        with pytest.raises(ValueError):
            config(tmp_path, IMAGE, **options)
    with pytest.raises(ValueError):
        config(tmp_path, dict(IMAGE, sha256='0' * 63))
    cfg = config(tmp_path, IMAGE)
    request = dict(profile=dict(cli_version='1.2.3', model='policy', max_turns=1, setup_timeout_sec=1,
                   agent_timeout_sec=1, verifier_timeout_sec=1), credential='fixture', max_output_tokens=64)
    agent = runner.runner_agent(request, 'http://gateway.invalid', cfg)
    assert agent['import_path'].endswith(':OfflineClaudeCode') and agent['kwargs']['installation'] == IMAGE


def load_with_boundary(monkeypatch, module, dependency, **api):
    # Only optional SDK symbols are substituted. Load a private product class.
    monkeypatch.setitem(sys.modules, dependency, NS(**api))
    spec = importlib.util.spec_from_file_location(module, Path(*module.split('.')).with_suffix('.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.mark.parametrize('mode,calls', [('offline_binary', 5), ('batched', 3), ('image_binary', 1)])
def test_real_installer_round_trips_and_receipts(tmp_path, monkeypatch, mode, calls):
    module = load_with_boundary(monkeypatch, 'harborrl.harnesses.offline_claude',
                                'harbor.agents.installed.claude_code', ClaudeCode=object)
    instance = object.__new__(module.OfflineClaudeCode)
    lock = dict(IMAGE)
    if mode != 'image_binary':
        (tmp_path / 'source').write_bytes(DATA)
        lock.update(mode='offline_binary', binary='source')
        if mode == 'batched':
            lock['batch_install'] = True
    instance.installation, instance.logs_dir = config(tmp_path, lock)['installation'], tmp_path / 'logs'
    receipt = dict(mode=lock['mode'], version='1.2.3', target='/tmp/harbor-test-home/.local/bin/claude', sha256=SHA, platform=PLATFORM)
    records = []

    async def execute(command):
        records.append(command)
        if mode == 'offline_binary':
            out = json.dumps(PLATFORM) if command.startswith('python3') else '1.2.3' if command.endswith('--version') else ''
        else:
            args = shlex.split(command)
            assert args[:4] == ['python3', '-I', '-S', '-c'] and args[-2:] == [SHA, '1.2.3']
            compile(args[4], '<sandbox installer>', 'exec')
            if mode == 'image_binary':
                assert args[-3] == IMAGE['binary']
            out = json.dumps(receipt if args[-4] != 'prepare' else {'platform': PLATFORM})
        return NS(return_code=0, stdout=out)

    async def upload(source, target):
        assert source.read_bytes() == DATA and target.startswith('/tmp/harbor-test-home/.local/bin/')
        records.append('upload')

    env = NS(exec=execute, upload_file=upload)
    asyncio.run(instance.install(env))
    assert len(records) == calls and records.count('upload') == int(mode != 'image_binary')
    assert json.loads((instance.logs_dir / 'offline-installation.json').read_text()) == receipt
    instance.logs_dir = tmp_path / 'bad'
    if mode == 'image_binary':
        receipt['sha256'] = '0' * 64
    else:
        (tmp_path / 'source').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='receipt|checksum'):
        asyncio.run(instance.install(env))
    assert not instance.logs_dir.exists()


@pytest.mark.skipif(sys.platform != 'linux', reason='dir_fd, O_NOFOLLOW and mount flags require Linux')
def test_linux_copy_rejects_bad_digest_links_and_writable_mount(tmp_path):
    src, dst = tmp_path / 'payload', tmp_path / 'bin'
    src.write_bytes(DATA)
    with pytest.raises(ValueError, match='read-only'):
        agent_install.install(src, dst, SHA, True)
    with pytest.raises(ValueError, match='checksum'):
        agent_install.install(src, dst, '0' * 64, False)
    link = tmp_path / 'link'
    link.symlink_to(src)
    with pytest.raises(OSError):
        agent_install.install(link, dst, SHA, False)
    link_dir = tmp_path / 'link-dir'
    link_dir.symlink_to(dst, target_is_directory=True)
    with pytest.raises(OSError):
        agent_install.install(src, link_dir, SHA, False)
    assert not list(dst.iterdir()) and src.read_bytes() == DATA
    agent_install.install(src, dst, SHA, False)
    assert (dst / 'claude').read_bytes() == DATA
    assert stat.S_IMODE(os.stat(dst / 'claude').st_mode) == 0o755


def test_managed_download_scoped_probe_and_per_item_error(monkeypatch):
    root = '/logs/verifier'
    paths = [root + '/' + n for n in ('reward.txt', 'test-stdout.txt', 'extra')]
    entries = [NS(path=p) for p in paths]
    calls = []

    class Native:
        os = 'linux'
        capabilities = NS(mounted=False)

        def _load_opensandbox(self):
            return {'SearchEntry': NS}

        async def is_file(self, path, user=None):
            calls.append(('file', user))
            return True

        async def is_dir(self, path, user=None):
            calls.append(('dir', user))
            return False

        async def download_dir(self, source_dir, target_dir):
            for entry in await self._sandbox.files.search(NS(path=source_dir, pattern='**')):
                if not await self.is_dir(entry.path) and await self.is_file(entry.path):
                    target_dir[entry.path] = await self._sandbox.files.read_bytes(entry.path)

    monkeypatch.setitem(sys.modules, 'fcntl', NS())
    mod = load_with_boundary(monkeypatch, 'harborrl.rollout.harbor_job.environments.opensandbox',
                             'harbor.environments.opensandbox', OpenSandboxEnvironment=Native)
    env = object.__new__(mod.ManagedOpenSandboxEnvironment)
    files = NS(search=AsyncMock(return_value=entries), read_bytes=AsyncMock(return_value=DATA))
    env._sandbox, env.cfg = NS(files=files), {}
    env.exec = AsyncMock(return_value=NS(return_code=0, stdout='FFF', stderr=''))
    baseline, batched = {}, {}
    asyncio.run(env.download_dir(root, baseline))
    assert len(calls) == 6 and not env.exec.await_count
    env.cfg['batch_log_types'] = True
    calls.clear()
    asyncio.run(env.download_dir(root, batched))
    assert baseline == batched == dict.fromkeys(paths, DATA)
    assert not calls and env.exec.await_count == 1 and files.read_bytes.await_count == 6
    assert shlex.split(env.exec.await_args.kwargs['command'])[-3:] == ['reward.txt', 'test-stdout.txt', 'extra']
    env.exec.return_value.stdout = 'FEF'
    with pytest.raises(RuntimeError, match='entry 1'):
        asyncio.run(env.download_dir(root, {}))
    env.exec.return_value.stdout = 'F'
    with pytest.raises(RuntimeError, match='invalid'):
        asyncio.run(env.download_dir(root, {}))
    env.exec.return_value.stdout = 'FFF'
    files.read_bytes.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(env.download_dir(root, {}))
    assert asyncio.run(env.is_file(paths[0])) and calls == [('file', None)]
    entries[1].path = root + '/../agent/escape'
    with pytest.raises(ValueError, match='unsafe'):
        asyncio.run(env.download_dir(root, {}))
