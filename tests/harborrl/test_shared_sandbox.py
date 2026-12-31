"""CPU contracts for Hub admission. No SDK, service or deployment credentials."""
import asyncio
import json
import multiprocessing
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from harborrl.rollout.harbor_job import coordinator
from harborrl.rollout.harbor_job.reliability import CleanupUnresolved
from harborrl.rollout.harbor_job.sandbox_config import validate_sandbox
from harborrl.rollout.harbor_job.shared_sandbox import DIRECTORY, worker_sandbox
from harborrl.trajectories.native import digest, publish, read_json

linux = pytest.mark.skipif(sys.platform != 'linux', reason='Linux local directory flock and /proc')


def _config(base, **changes):
    return validate_sandbox({
        'domain': 'https://sandbox.example', 'credential_file': str(base / 'unused-credential'),
        'bindings': [{'image': 'alpha', 'max_live_instances': 1},
                     {'image': 'beta', 'max_live_instances': 4}],
        'max_live_instances': 2, 'startup_concurrency': 1, 'create_timeout_s': 20, **changes})


def _deploy(monkeypatch, base, **changes):
    cfg = _config(base, **changes)
    monkeypatch.setenv(DIRECTORY, str(base / 'pool'))
    monkeypatch.setenv('HARBORRL_NATIVE_SANDBOX', json.dumps(cfg))
    return cfg


def _task(base, image='alpha'):
    base.mkdir(parents=True, exist_ok=True)
    (base / 'task.toml').write_text(f'[environment]\ndocker_image = "{image}"\n')
    return base


def test_worker_only_switch_and_private_settings(tmp_path, monkeypatch):
    cfg = _deploy(monkeypatch, tmp_path)
    forged = {**cfg, DIRECTORY: str(tmp_path / 'other'), 'startup_dir': str(tmp_path)}
    monkeypatch.delenv(DIRECTORY)
    assert worker_sandbox(forged) == (forged, None)
    assert worker_sandbox(None) == (None, None)
    monkeypatch.setenv(DIRECTORY, 'relative')
    with pytest.raises(ValueError, match='absolute'):
        worker_sandbox(cfg)
    monkeypatch.setenv(DIRECTORY, str(tmp_path / 'pool'))
    for request in (forged, {**cfg, 'max_live_instances': 8}, {**cfg, 'startup_concurrency': 4},
                    {**cfg, 'bindings': [{'image': 'alpha', 'max_live_instances': 8}]},
                    {**cfg, 'credential_file': str(tmp_path / 'other')}):
        with pytest.raises(ValueError, match='differs from worker'):
            worker_sandbox(request)
    monkeypatch.delenv('HARBORRL_NATIVE_SANDBOX')
    with pytest.raises(ValueError, match='worker HARBORRL_NATIVE_SANDBOX'):
        worker_sandbox(cfg)
    monkeypatch.setenv('HARBORRL_NATIVE_SANDBOX', json.dumps({**cfg, 'api_key': 'never-echo'}))
    with pytest.raises(ValueError) as error:
        worker_sandbox(None)
    assert 'never-echo' not in str(error.value)
    assert not (tmp_path / 'pool').exists()


def test_executor_rejects_task_override_before_gateway(tmp_path, monkeypatch):
    from harborrl.deployment.hub_rollout_executor import RolloutExecutor

    cfg = _deploy(monkeypatch, tmp_path)
    monkeypatch.setenv('HARBORRL_HUB_ATTEMPT_MIRROR', str(tmp_path / 'mirror'))
    executor = RolloutExecutor(run_root=tmp_path / 'work', task_path=tmp_path, profile={},
                               runner_python='', source_dir=tmp_path, gateway_host='127.0.0.1')
    with pytest.raises(ValueError, match='differs from worker'):
        executor.execute({'sandbox': {**cfg, 'startup_concurrency': 8},
                          DIRECTORY: str(tmp_path / 'forged')})
    assert not (tmp_path / 'forged').exists() and not (tmp_path / 'work').exists()


@pytest.mark.parametrize('limit', [2, 4, 8, 7, 0, -1, True, 1.5])
def test_worker_limits_are_positive_integers(tmp_path, limit):
    if type(limit) is int and limit > 0:
        cfg = _config(tmp_path, max_live_instances=limit, startup_concurrency=3)
        assert cfg['max_live_instances'] == limit and cfg['startup_concurrency'] == 3
    else:
        with pytest.raises(ValueError, match='positive integer'):
            _config(tmp_path, startup_concurrency=limit)


@pytest.mark.skipif(sys.platform == 'linux', reason='unsupported worker test')
def test_unsupported_platform_fails_closed(tmp_path, monkeypatch):
    _deploy(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match='Linux'):
        worker_sandbox(None)


def _attempt(root, cfg, pool):
    return coordinator.run_attempt(SimpleNamespace(attempt_id=root.parent.name), task_path=root.parent,
                                   profile={}, gateway_url='', runner_python='', root=root, registry=None,
                                   reward_profile=None, sandbox=cfg, admission=pool)


def test_coordinator_holds_before_launch_and_on_cancellation(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    sequence = []

    @asynccontextmanager
    async def lease(task, root, attempt_id):
        assert root.is_dir() and task == tmp_path
        sequence.append('reserved')
        try:
            yield {'id': 'one', 'image': 'alpha'}
        finally:
            sequence.append('settled')

    async def launch(*args, **kwargs):
        sequence.append('launch')
        assert json.loads(kwargs['env']['HARBORRL_SANDBOX_RESERVATION']) == {'id': 'one', 'image': 'alpha'}
        assert DIRECTORY not in kwargs['env'] and 'HARBORRL_NATIVE_SANDBOX' not in kwargs['env']
        raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', launch)
    pool = SimpleNamespace(lease=lease, runtime_digest=digest(cfg))
    identity = SimpleNamespace(attempt_id='one', to_dict=lambda: {})
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(coordinator.run_attempt(identity, task_path=tmp_path, profile={}, gateway_url='',
                    runner_python='', root=tmp_path / 'attempt', registry=None, reward_profile=None,
                    sandbox=cfg, admission=pool))
    assert sequence == ['reserved', 'launch', 'settled']


def _deleted(root, record):
    publish(root / 'runner-process.json', {'attempt_id': record['attempt_id']})
    publish(root / 'runner/sandbox-lifecycle.json', {
        'admission_id': record['id'], 'image': record['image'], 'state': 'deleted',
        'sandbox_id': 'owned', 'runtime_digest': record['runtime_digest']})


def _confirm(root):
    lifecycle = read_json(root / 'runner/sandbox-lifecycle.json')
    publish(root / 'cleanup-reconciliation.json', {
        'schema': 'harborrl-cleanup-v1', 'runtime_digest': lifecycle['runtime_digest'],
        'sandbox_id': 'owned', 'status': 'verified_absent', 'get404': True,
        'inventory_complete': True, 'inventory_ids': [], 'reconciled_lifecycle': 'deleted',
        'elapsed_sec': .1, 'lifecycle_sha256': digest(lifecycle),
        'owner_sha256': digest(read_json(root / 'runner-process.json')),
        'process_proof': {'verified_absent': True, 'observations': [{'signal': None, 'processes': []}]},
        'observations': [{'operation': 'get', 'http_status': 404},
                         {'operation': 'inventory', 'page': 1, 'ids': [], 'total_items': 0,
                          'has_next_page': False, 'http_status': 200}]})


def _puller(workdir, pipe):
    os.chdir(workdir)
    cfg, pool = worker_sandbox(None)

    async def run(identity, *, root, reservation, **kwargs):
        pipe.send('starting')
        while True:
            command = pipe.recv()
            if command == 'ready':
                publish(root / 'runner/sandbox-ready.json', {'admission_id': reservation['id']})
            elif command == 'delete':
                _deleted(root, {**reservation, 'attempt_id': identity.attempt_id, 'runtime_digest': digest(cfg)})
            elif command == 'confirm':
                _confirm(root)
                return
            elif command == 'crash':
                os._exit(17)
            else:
                raise AssertionError(command)
            pipe.send(command)

    coordinator._run_attempt = run
    pipe.send('waiting')
    asyncio.run(_attempt(workdir / 'attempt', cfg, pool))
    pipe.send('released')


@pytest.fixture
def puller(tmp_path, monkeypatch):
    _deploy(monkeypatch, tmp_path)
    context = multiprocessing.get_context('spawn')
    workers = []

    def start(name, image):
        workdir = _task(tmp_path / name, image)
        parent, child = context.Pipe()
        process = context.Process(target=_puller, args=(workdir, child))
        process.start()
        child.close()
        workers.append((process, parent))
        _expect(parent, 'waiting')
        return parent, process

    try:
        yield start
    finally:
        for process, pipe in workers:
            pipe.close()
            if process.is_alive():
                process.terminate()
            process.join(5)


def _expect(pipe, result, command=None):
    if command:
        pipe.send(command)
    assert pipe.poll(10) and pipe.recv() == result


def _finish(pipe):
    _expect(pipe, 'delete', 'delete')
    _expect(pipe, 'released', 'confirm')


@linux
def test_independent_pullers_share_startup_image_and_live_across_roots(puller, tmp_path):
    first, _ = puller('first', 'alpha')
    _expect(first, 'starting')
    second, _ = puller('second', 'beta')
    assert not second.poll(.2)  # A different image still waits for ready.
    _expect(first, 'ready', 'ready')
    _expect(second, 'starting')
    _expect(second, 'ready', 'ready')
    same_image, _ = puller('third', 'alpha')
    other, _ = puller('fourth', 'beta')
    _expect(second, 'delete', 'delete')
    assert not other.poll(.2) and not same_image.poll(.2)  # SDK deletion alone is insufficient.
    _expect(second, 'released', 'confirm')
    _expect(other, 'starting')
    _expect(other, 'ready', 'ready')
    _finish(other)
    assert not same_image.poll(.2)  # Total capacity is free, alpha is still full.
    _finish(first)
    _expect(same_image, 'starting')
    _finish(same_image)
    assert not list((tmp_path / 'pool').glob('*.lease'))


@linux
def test_crash_blocks_even_with_spare_capacity_until_bound_proof(puller, tmp_path):
    pipe, process = puller('lost', 'alpha')
    _expect(pipe, 'starting')
    _expect(pipe, 'ready', 'ready')
    pipe.send('crash')
    process.join(10)
    assert process.exitcode == 17
    cfg, pool = worker_sandbox(None)
    task = _task(tmp_path / 'next', 'beta')
    record = read_json(next(pool.directory.glob('*.lease')))
    root = Path(record['root'])
    assert 'unused-credential' not in json.dumps(record)

    async def exercise():
        with pytest.raises(CleanupUnresolved):
            async with pool.lease(task, task / 'attempt', 'next'):
                pytest.fail('admitted past a dead owner')
        _deleted(root, record)
        _confirm(root)
        async with pool.lease(task, task / 'attempt', 'next') as lease:
            _deleted(task / 'attempt', {**lease, 'runtime_digest': digest(cfg), 'attempt_id': 'next'})
            _confirm(task / 'attempt')

    asyncio.run(exercise())
    assert not list(pool.directory.glob('*.lease'))


@linux
@pytest.mark.parametrize('failure', ['missing', 'exception', 'cancel', 'unknown', 'stale'])
def test_owner_failure_retains_debt(tmp_path, monkeypatch, failure):
    cfg = _deploy(monkeypatch, tmp_path)
    _, pool = worker_sandbox(cfg)
    task = _task(tmp_path / 'task')
    root = task / 'attempt'

    async def exercise():
        expected = {'exception': LookupError, 'cancel': asyncio.CancelledError}.get(failure, CleanupUnresolved)
        with pytest.raises(expected):
            async with pool.lease(task, root, 'attempt') as lease:
                if failure == 'exception':
                    raise LookupError
                if failure == 'cancel':
                    raise asyncio.CancelledError
                if failure == 'unknown':
                    publish(root / 'runner/sandbox-lifecycle.json', {
                        'state': 'creation_unknown', 'sandbox_id': None, 'admission_id': lease['id']})
                if failure == 'stale':
                    _deleted(root, {**lease, 'id': 'another-lease', 'attempt_id': 'attempt',
                                    'runtime_digest': digest(cfg)})
                    _confirm(root)
        with pytest.raises(CleanupUnresolved):
            async with pool.lease(task, task / 'next', 'next'):
                pytest.fail('cleanup debt was ignored')

    asyncio.run(exercise())
    assert len(list(pool.directory.glob('*.lease'))) == 1
    assert read_json(root / 'cleanup-required.json')['admission_id'] == read_json(
        next(pool.directory.glob('*.lease')))['id']


@linux
def test_waiter_cancel_deadline_and_runtime_drift(tmp_path, monkeypatch):
    cfg = _deploy(monkeypatch, tmp_path, create_timeout_s=1, startup_concurrency=2)
    _, pool = worker_sandbox(cfg)
    task = _task(tmp_path / 'task', 'beta')

    async def wait():
        async with pool.lease(task, task / 'blocked', 'blocked'):
            pytest.fail('waiter bypassed shared limit')

    async def exercise():
        async with pool.lease(task, task / 'one', 'one') as one, pool.lease(task, task / 'two', 'two') as two:
            waiter = asyncio.create_task(wait())
            await asyncio.sleep(.01)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            with pytest.raises(TimeoutError, match='admission deadline'):
                await asyncio.wait_for(wait(), 3)
            assert len(list(pool.directory.glob('*.lease'))) == 2
            for label, lease in [('one', one), ('two', two)]:
                _deleted(task / label, {**lease, 'runtime_digest': digest(cfg), 'attempt_id': label})
                _confirm(task / label)
        for changes in [{'max_live_instances': 4}, {'startup_concurrency': 3},
                        {'bindings': [{'image': 'beta', 'max_live_instances': 8}]}]:
            monkeypatch.setenv('HARBORRL_NATIVE_SANDBOX', json.dumps({**cfg, **changes}))
            _, changed = worker_sandbox(None)
            with pytest.raises(ValueError, match='deployment drift'):
                async with changed.lease(task, task / 'changed', 'changed'):
                    pytest.fail('new runtime reused a pinned pool')

    asyncio.run(exercise())
    assert not list(pool.directory.glob('*.lease'))
