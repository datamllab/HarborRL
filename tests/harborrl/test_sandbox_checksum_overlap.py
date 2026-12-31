"""CPU-only comparison through the managed lifecycle and offline installer."""
import asyncio
import hashlib
import importlib.util
import json
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from types import SimpleNamespace

import pytest
import yaml

from harborrl.rollout.harbor_job.bindings import claude_config
from harborrl.rollout.harbor_job.sandbox_config import SandboxAdmission, load_sandbox, task_binding
from harborrl.trajectories.native import digest, publish, read_json

pytestmark = pytest.mark.skipif(sys.version_info < (3, 11), reason='Runner uses hashlib.file_digest')
SWITCH = 'overlap_binary_checksum'


@pytest.fixture
def modules(monkeypatch):
    # Load private copies so installed Harbor classes and other tests stay untouched.
    def load(name):
        path = Path(__file__).resolve().parents[2].joinpath(*name.split('.')).with_suffix('.py')
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    locks = {}

    def flock(handle, flags):
        if handle.name in locks and not locks[handle.name].closed:
            raise BlockingIOError
        locks[handle.name] = handle

    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(flock=flock, LOCK_EX=1, LOCK_NB=2))
    monkeypatch.setattr(signal, 'SIGKILL', 9, raising=False)  # Synthetic observer receipt on Windows.
    monkeypatch.setitem(sys.modules, 'harbor.environments.opensandbox', SimpleNamespace(OpenSandboxEnvironment=object))
    monkeypatch.setitem(sys.modules, 'harbor.agents.installed.claude_code', SimpleNamespace(ClaudeCode=object))
    return SimpleNamespace(agent=load('harborrl.harnesses.offline_claude'),
                           env=load('harborrl.rollout.harbor_job.environments.opensandbox'))


def config(root, enabled=None, slots=2):
    root.mkdir(exist_ok=True)
    (root / 'task.toml').write_text('[environment]\ndocker_image = "fixture"\n')
    (root / 'binary').write_bytes(b'fixed payload')
    cfg = {'domain': 'https://sandbox.invalid', 'credential_file': 'unused',
           'max_live_instances': 2, 'startup_concurrency': slots, 'create_timeout_s': 3,
           'bindings': [{'image': 'fixture', 'max_live_instances': 2}],
           'installation': {'mode': 'offline_binary', 'binary': 'binary', 'version': '1.2.3',
                            'sha256': hashlib.sha256(b'fixed payload').hexdigest()}}
    if enabled is not None:
        cfg[SWITCH] = enabled
    path = root / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return load_sandbox(path)


def test_deployment_only(tmp_path):
    assert SWITCH not in config(tmp_path)
    assert config(tmp_path, False)[SWITCH] is False
    for invalid in ('true', 1):
        with pytest.raises(ValueError, match=SWITCH):
            config(tmp_path, invalid)
    cfg = config(tmp_path, True)
    cfg.pop('installation')
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=SWITCH):
        load_sandbox(path)
    profile = dict(cli_version='1.2.3', model='policy', max_turns=1, setup_timeout_sec=1,
                   agent_timeout_sec=1, verifier_timeout_sec=1, overlap_binary_checksum=True)
    with pytest.raises(ValueError, match='profile'):
        claude_config(profile, 'https://gateway.invalid', 'unused')


def attempt(modules, cfg, root, sid):
    env = object.__new__(modules.env.ManagedOpenSandboxEnvironment)
    env.cfg, env.binding = cfg, task_binding(cfg, root.parent)
    env.startup_dir, env.evidence = root.parent / 'locks', root / 'runner'
    env.record = dict(sandbox_id=None, events=[], runtime_digest=digest(cfg), image=env.binding['image'])
    env._sandbox = env._startup_reservation = env._pending_checksum = None
    env._persistent_env = {'TASK': 'fixed'}
    env._build_connection_config = lambda _: SimpleNamespace(model_copy=lambda update: update)
    env._build_resource = lambda: {'cpu': '1'}
    env._build_network_policy = lambda _: {'default': 'deny'}
    calls = []

    async def close():
        calls.append('close')

    async def kill():
        calls.append('kill')

    env.startup_transport = lambda allocated: SimpleNamespace(allocated=allocated, aclose=close)

    async def create(image, **kwargs):
        assert env._startup_reservation is not None
        assert (image, kwargs['env'], kwargs['network_policy']) == ('fixture', {'TASK': 'fixed'}, {'default': 'deny'})
        assert kwargs['ready_timeout'].total_seconds() == cfg['create_timeout_s']
        kwargs['connection_config']['transport'].allocated(sid)
        calls.append('create')
        return SimpleNamespace(id=sid, kill=kill, close=close)

    async def execute(command):
        assert env.record['state'] == 'ready'
        calls.append('exec')
        if command.startswith('python3'):
            output = json.dumps(dict(system='Linux', machine='x86_64', libc='glibc 2', home='/agent'))
        elif command.endswith('--version'):
            output = '1.2.3'
        else:
            if 'sha256sum' in command:
                assert cfg['installation']['sha256'] in command
                calls.append('verify')
            output = ''
        return SimpleNamespace(return_code=0, stdout=output)

    async def upload(binary, target):
        assert binary == Path(cfg['installation']['binary']) and target.endswith('.harborrl-upload')
        calls.append('upload')

    env.exec, env.upload_file = execute, upload
    agent = object.__new__(modules.agent.OfflineClaudeCode)
    agent.installation, agent.logs_dir = dict(cfg['installation']), root / 'logs'
    return env, {'Sandbox': SimpleNamespace(create=create)}, agent, calls


def confirm(root, sid):
    # Feed synthetic observations through the real cleanup_debt receipt validator.
    lifecycle = read_json(root / 'runner/sandbox-lifecycle.json')
    assert lifecycle['state'] == 'deleted' and lifecycle['sandbox_id'] == sid
    owner = {'attempt_id': root.name}
    publish(root / 'runner-process.json', owner)
    publish(root / 'cleanup-reconciliation.json', {
        'schema': 'harborrl-cleanup-v1', 'runtime_digest': lifecycle['runtime_digest'],
        'sandbox_id': sid, 'owner_sha256': digest(owner), 'lifecycle_sha256': digest(lifecycle),
        'status': 'verified_absent', 'reconciled_lifecycle': 'deleted', 'elapsed_sec': 0,
        'get404': True, 'inventory_ids': [], 'inventory_complete': True,
        'process_proof': {'verified_absent': True, 'observations': [{'signal': None, 'processes': []}]},
        'observations': [{'operation': 'get', 'http_status': 404}, {'operation': 'inventory',
                          'http_status': 200, 'ids': [], 'page': 1, 'total_items': 0, 'has_next_page': False}]})


def test_two_waves(tmp_path, modules, monkeypatch):
    checksum = modules.agent.binary_checksum
    reader = local()
    monkeypatch.setattr(modules.agent, 'binary_checksum', lambda *args: reader.read(*args))

    # The fixture's check and assignment must be atomic across Runner threads.
    flock = modules.env.fcntl.flock
    lock = threading.Lock()
    handles = {}

    def acquire(handle, flags):
        with lock:
            flock(handle, flags)
            handles[Path(handle.name).name] = handle

    monkeypatch.setattr(modules.env.fcntl, 'flock', acquire)

    async def run(enabled, runners):
        cfg = config(tmp_path, enabled)
        admission = SandboxAdmission(cfg)
        binding = task_binding(cfg, tmp_path)
        live, deleted = set(), set()
        peak = [0, 0]

        def check_slots():
            held = {name for name, handle in handles.items() if not handle.closed}
            assert held == {'0.lock', '1.lock'}
            peak[1] = max(peak[1], len(held))

        # Only the two dedicated Runner threads rendezvous, before the SDK timer.
        reserved = threading.Barrier(2, action=check_slots, timeout=60)

        async def trial(root, sid):
            env, sdk, agent, calls = attempt(modules, cfg, root, sid)
            assert env.binding == binding
            probing = threading.Event()
            waits = []

            def read(*args):
                if enabled:
                    assert probing.wait(timeout=5)
                calls.append('read')
                return checksum(*args)

            # Each loop owns and shuts down its checksum worker. Both to_thread
            # and run_in_executor report to this attempt, even with a shared binary.
            loop = asyncio.get_running_loop()
            loop.set_default_executor(ThreadPoolExecutor(
                max_workers=1, initializer=setattr, initargs=(reader, 'read', read)))

            async def ready(sandbox):
                assert sandbox.id == sid and env._startup_reservation is not None
                assert (env._pending_checksum is not None) == enabled
                start = time.perf_counter()
                calls.append(403)
                probing.set()
                # Deliver the second simulated response on a later loop turn,
                # after observing the in-flight read when overlap is enabled.
                response = asyncio.Event()
                if enabled:
                    env._pending_checksum.future.add_done_callback(lambda _: response.set())
                else:
                    loop.call_soon(response.set)
                await response.wait()
                assert env.record['state'] == 'created' and 'exec' not in calls
                calls.append(200)
                waits.append(time.perf_counter() - start)

            env._wait_until_ready = ready
            await env.reserve_startup()
            try:
                reserved.wait()
                await env._create_sandbox(sdk)
                assert env._startup_reservation is None
            except BaseException:
                probing.set()
                await env.release_startup()
                raise
            start = time.perf_counter()
            try:
                await agent.install(env)
                install = time.perf_counter() - start
                assert env._pending_checksum is None
            finally:
                await env.stop()
            order = [403, 'read', 200] if enabled else [403, 200, 'read']
            assert calls == ['create', *order, 'exec', 'exec', 'upload', 'exec', 'verify', 'exec',
                             'kill', 'close', 'close']
            confirm(root, sid)
            return waits[0], install, calls.count('read')

        def runner(root, sid):
            try:
                return asyncio.run(trial(root, sid))
            except BaseException:
                reserved.abort()
                raise

        async def run_one(i):
            root, sid = tmp_path / f'{int(enabled)}-{i}', f'fresh-{i}'
            async with admission.lease(binding, root):
                assert sid not in live | deleted and len(live) < 2
                live.add(sid)
                peak[0] = max(peak[0], len(live))
                result = await asyncio.get_running_loop().run_in_executor(runners, runner, root, sid)
                live.remove(sid)
                deleted.add(sid)
                return result

        start = time.perf_counter()
        try:
            results = await asyncio.gather(*(run_one(i) for i in range(4)))
        finally:
            reserved.abort()
        elapsed = time.perf_counter() - start
        waits, after_ready, reads = zip(*results)
        assert peak == [2, 2] and len(deleted) == 4 and not admission.blocked
        assert reads == (1, 1, 1, 1) and all(handle.closed for handle in handles.values())
        print(f'overlap={enabled} two_waves={elapsed:.3f}s mean_install={sum(after_ready)/4:.3f}s '
              f'mean_ready={sum(waits)/4:.3f}s peak={peak} reads={sum(reads)}')

    with ThreadPoolExecutor(max_workers=2) as runners:
        asyncio.run(run(False, runners))
        asyncio.run(run(True, runners))


@pytest.mark.parametrize('mode', ['denied', 'timeout', 'cancel'])
@pytest.mark.parametrize('enabled', [False, True])
def test_failed_wait(tmp_path, modules, monkeypatch, mode, enabled):
    cfg = config(tmp_path, enabled, slots=1)
    if mode == 'timeout':
        cfg['create_timeout_s'] = .05
    root = tmp_path / 'attempt'
    env, sdk, _, calls = attempt(modules, cfg, root, 'owned')
    pending = []

    def stalled_read(binary, stop):
        assert stop.wait(2)

    monkeypatch.setattr(modules.agent, 'binary_checksum', stalled_read)

    async def ready(sandbox):
        if enabled:
            pending.append(env._pending_checksum)
        if mode == 'denied':
            error = RuntimeError('sensitive message')
            error.status_code = 403
            raise error
        if mode == 'cancel':
            asyncio.current_task().cancel()
        await asyncio.Event().wait()

    async def run():
        env._wait_until_ready = ready
        running = asyncio.create_task(env._create_sandbox(sdk))
        with pytest.raises(RuntimeError, match='readiness failed'):
            await running
        assert env._startup_reservation is None and env._pending_checksum is None
        assert calls == ['create', 'kill', 'close', 'close']
        assert 'ready' not in [row['state'] for row in env.record['events']]
        if enabled:
            assert pending[0].cancelled.is_set() and pending[0].future.done()
        failure = read_json(env.evidence / 'sandbox-startup-failed.json')
        assert failure['sandbox_id'] == 'owned' and 'sensitive message' not in str(failure)
        if mode == 'denied':
            assert failure['causes'][0]['http_status'] == 403
        else:
            assert failure['causes'][0]['error_type'] == ('TimeoutError' if mode == 'timeout' else 'CancelledError')
        confirm(root, 'owned')

    asyncio.run(run())


def test_stop_during_install_read(tmp_path, modules, monkeypatch):
    cfg = config(tmp_path, True)
    env, sdk, agent, calls = attempt(modules, cfg, tmp_path / 'attempt', 'owned')
    env._wait_until_ready = lambda sandbox: asyncio.sleep(0)

    def stalled_read(binary, stop):
        assert stop.wait(2)

    monkeypatch.setattr(modules.agent, 'binary_checksum', stalled_read)

    async def run():
        await env._create_sandbox(sdk)
        pending = env._pending_checksum
        installing = asyncio.create_task(agent.install(env))
        await asyncio.sleep(0)
        await env.stop()
        with pytest.raises(asyncio.CancelledError):
            await installing
        assert pending.cancelled.is_set() and env._pending_checksum is None
        assert calls == ['create', 'kill', 'close', 'close']

    asyncio.run(run())


@pytest.mark.parametrize('fault', ['changed', 'checksum', 'version', 'owner'])
def test_fail_closed_before_install(tmp_path, modules, fault):
    cfg = config(tmp_path, True)
    if fault == 'checksum':
        cfg['installation']['sha256'] = '0' * 64
    env, sdk, agent, calls = attempt(modules, cfg, tmp_path / 'attempt', 'original')
    env._wait_until_ready = lambda sandbox: asyncio.sleep(0)

    async def run():
        sandbox = await env._create_sandbox(sdk)
        await env._pending_checksum.future
        if fault == 'changed':
            Path(agent.installation['binary']).write_bytes(b'replaced')
        elif fault == 'version':
            agent.installation['version'] = '1.2.4'
        elif fault == 'owner':
            env._sandbox = SimpleNamespace(id=sandbox.id)
        with pytest.raises(ValueError, match='changed|mismatch'):
            await agent.install(env)
        assert calls == ['create'] and env._pending_checksum is None
        env._sandbox = sandbox
        await env.stop()

    asyncio.run(run())


@pytest.mark.parametrize('enabled', [False, True])
def test_no_handoff_on_kill_ack_alone(tmp_path, modules, enabled):
    cfg = config(tmp_path, enabled, slots=1)
    cfg['max_live_instances'] = cfg['bindings'][0]['max_live_instances'] = 1
    admission = SandboxAdmission(cfg)
    root = tmp_path / 'first'
    env, sdk, _, calls = attempt(modules, cfg, root, 'first')
    env._wait_until_ready = lambda sandbox: asyncio.sleep(0)

    async def run():
        async with admission.lease(env.binding, root):
            await env._create_sandbox(sdk)
            await env.stop()
        assert calls.count('kill') == 1 and env._pending_checksum is None
        assert admission.blocked and admission.total.locked() and admission.bindings['fixture'].locked()
        with pytest.raises(RuntimeError, match='unresolved cleanup'):
            async with admission.lease(env.binding, tmp_path / 'second'):
                pytest.fail('unconfirmed handoff')
        with pytest.raises(RuntimeError, match='verified receipt'):
            admission.reconcile(root)
        confirm(root, 'first')
        admission.reconcile(root)
        assert not admission.blocked and not admission.total.locked()

    asyncio.run(run())
