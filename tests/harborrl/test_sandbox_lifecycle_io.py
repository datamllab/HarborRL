"""Exercise local lifecycle persistence without a Harbor installation or a live sandbox."""
import asyncio
import importlib.util
import math
import os
import stat
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from harborrl.profiling import events
from harborrl.rollout.harbor_job.reconcile import cleanup_debt, cleanup_resolved
from harborrl.rollout.harbor_job.sandbox_config import SandboxAdmission, load_sandbox
from harborrl.trajectories.native import digest, encode, publish, read_json

SWITCH = 'overlap_lifecycle_fsync'
SNAPSHOT = 'sandbox-lifecycle.json'


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'harbor.environments.opensandbox', SimpleNamespace(OpenSandboxEnvironment=object))
    name = 'harborrl.rollout.harbor_job.environments.opensandbox'
    path = Path(__file__).resolve().parents[2].joinpath(*name.split('.')).with_suffix('.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.time = SimpleNamespace(time=lambda: 123.5, perf_counter=time.perf_counter)
    with events.scope(settings={'mode': 'off'}):
        yield module


def environment(adapter, root, enabled):
    env = object.__new__(adapter.ManagedOpenSandboxEnvironment)
    env.evidence = root / 'runner'
    env.cfg = {} if enabled is None else {SWITCH: enabled}
    env.binding = {'image': 'fixture', 'max_live_instances': 1}
    env.record = dict(runtime_digest='fixed', image='fixture', sandbox_id='local-id', state='pending', events=[])
    return env


def test_deployment_switch(tmp_path):
    path = tmp_path / 'sandbox.yaml'
    base = dict(domain='https://sandbox.invalid', credential_file='unused',
                bindings=[dict(image='fixture', max_live_instances=1)])

    def load(**options):
        path.write_text(yaml.safe_dump({**base, **options}))
        return load_sandbox(path)

    original = load()
    assert SWITCH not in original
    for enabled in (True, False):
        cfg = load(**{SWITCH: enabled})
        assert cfg[SWITCH] is enabled
        assert digest(cfg) == digest({**original, SWITCH: enabled})
        assert digest(cfg) != digest(original)
    for invalid in (0, 1, 'true', 'false', None, [], {}):
        with pytest.raises(ValueError, match=SWITCH):
            load(**{SWITCH: invalid})
    install = dict(mode='offline_binary', version='1.2.3', binary='unused', sha256='a' * 64)
    both = load(installation=install, overlap_binary_checksum=True, overlap_lifecycle_fsync=True)
    assert both[SWITCH] and both['overlap_binary_checksum']
    with pytest.raises(ValueError, match='overlap_binary_checksum'):
        load(overlap_binary_checksum=True, overlap_lifecycle_fsync=True)
    with pytest.raises(ValueError, match='binding'):
        load(bindings=[{**base['bindings'][0], SWITCH: True}])


def test_same_history_independent_files_and_syncs(adapter, tmp_path, monkeypatch):
    fsync = os.fsync
    calls = []
    caller = threading.current_thread()

    def sync(fd):
        calls.append((stat.S_ISDIR(os.fstat(fd).st_mode), threading.current_thread()))
        fsync(fd)

    monkeypatch.setattr(os, 'fsync', sync)
    histories = []
    for enabled in (None, False, True):
        env = environment(adapter, tmp_path / str(enabled), enabled)
        history = []
        snapshot = env.evidence / SNAPSHOT
        for index, state in enumerate(('waiting', 'reserved', 'creating', 'allocated', 'created', 'ready',
                                       'deleting', 'deleted'), 1):
            calls.clear()
            assert env.record_state(state) is None
            event = env.evidence / 'sandbox-events' / f'{index:04d}.json'
            assert event.read_bytes() == encode(env.record) + b'\n'
            assert read_json(snapshot) == env.record
            assert env.record['events'][-1] == {'state': state, 'time': 123.5}
            assert not event.samefile(snapshot)
            history.append((event.read_bytes(), snapshot.read_bytes()))
            assert [thread for directory, thread in calls if directory] == ([caller] if os.name == 'posix' else [])
            files = [thread for directory, thread in calls if not directory]
            assert len(files) == 2 and files.count(caller) == (1 if enabled else 2)
            assert all(thread is caller or not thread.is_alive() for thread in files)
        histories.append(history)
    assert histories[0] == histories[1] == histories[2]


@pytest.mark.parametrize('enabled', [False, True])
def test_exact_replay_and_conflict(adapter, tmp_path, enabled):
    env = environment(adapter, tmp_path, enabled)
    env.record_state('ready')
    event = env.evidence / 'sandbox-events' / '0001.json'
    original = event.read_bytes()
    snapshot = env.evidence / SNAPSHOT
    snapshot.write_bytes(b'old')
    assert event.read_bytes() == original
    environment(adapter, tmp_path, enabled).record_state('ready')
    assert read_json(snapshot) == env.record
    previous = snapshot.read_bytes()
    with pytest.raises(ValueError, match='conflicting immutable record'):
        environment(adapter, tmp_path, enabled).record_state('deleted')
    assert snapshot.read_bytes() == previous and event.read_bytes() == original
    assert {p.name for p in env.evidence.iterdir()} == {SNAPSHOT, 'sandbox-events'}


def test_publish_while_snapshot_sync_is_blocked(adapter, tmp_path):
    env = environment(adapter, tmp_path, True)
    env.record_state('waiting')
    snapshot = env.evidence / SNAPSHOT
    previous = snapshot.read_bytes()
    syncing, published, release = threading.Event(), threading.Event(), threading.Event()
    threads = {}

    def sync(fd):
        threads['worker'] = threading.current_thread()
        syncing.set()
        assert release.wait(10)
        os.fsync(fd)

    def publishing(path, record):
        threads['publish'] = threading.current_thread()
        assert syncing.wait(10)
        assert record is not env.record and record['events'][0] is not env.record['events'][0]
        publish(path, record)
        published.set()

    def replace(source, target):
        assert not threads['worker'].is_alive()
        threads['replace'] = threading.current_thread()
        os.replace(source, target)

    def call():
        threads['caller'] = threading.current_thread()
        env.record_state('reserved')

    adapter.publish = publishing
    adapter.os = SimpleNamespace(fsync=sync, replace=replace, unlink=os.unlink)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(call)
        try:
            assert published.wait(10)
            assert read_json(env.evidence / 'sandbox-events' / '0002.json') == env.record
            assert snapshot.read_bytes() == previous and not result.done()
            assert 'replace' not in threads
        finally:
            release.set()
        result.result(timeout=10)
    assert threads['worker'] is not threads['caller']
    assert threads['publish'] is threads['replace'] is threads['caller']
    assert read_json(snapshot) == env.record


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('fault', ['create', 'write', 'flush', 'fsync', 'replace', 'publish', 'cancel', 'both'])
def test_failed_write_keeps_previous_snapshot(adapter, tmp_path, enabled, fault):
    env = environment(adapter, tmp_path, enabled)
    env.record_state('ready')
    snapshot = env.evidence / SNAPSHOT
    previous = snapshot.read_bytes()
    unrelated = env.evidence / 'unrelated'
    unrelated.write_bytes(b'keep')
    workers, streams = [], []
    primary = asyncio.CancelledError() if fault == 'cancel' else OSError('publish')
    secondary = OSError('snapshot')
    failed = threading.Event()

    def fail(*args):
        failed.set()
        raise secondary

    def create(**kwargs):
        workers.append(threading.current_thread())
        if fault == 'create':
            fail()
        stream = tempfile.NamedTemporaryFile(**kwargs)
        streams.append(stream)
        if fault in ('write', 'flush'):
            setattr(stream, fault, fail)
        return stream

    def publishing(path, record):
        if fault == 'both' and enabled:
            assert failed.wait(10)
        if fault in ('publish', 'cancel', 'both'):
            raise primary
        publish(path, record)

    adapter.publish = publishing
    adapter.tempfile = SimpleNamespace(NamedTemporaryFile=create)
    adapter.os = SimpleNamespace(fsync=fail if fault in ('fsync', 'both') else os.fsync,
                                 replace=fail if fault == 'replace' else os.replace, unlink=os.unlink)
    publication_failed = fault in ('publish', 'cancel', 'both')
    expected = primary if publication_failed else secondary
    with pytest.raises(type(expected)) as caught:
        env.record_state('deleted')
    assert caught.value is expected
    assert snapshot.read_bytes() == previous and unrelated.read_bytes() == b'keep'
    assert {p.name for p in env.evidence.iterdir()} == {SNAPSHOT, 'sandbox-events', 'unrelated'}
    assert (env.evidence / 'sandbox-events' / '0002.json').exists() != publication_failed
    assert all(stream.closed for stream in streams)
    if enabled:
        assert len(workers) == 1 and not workers[0].is_alive()
    elif publication_failed:
        assert not workers


@pytest.mark.parametrize('fault', ['kill_cancelled', 'snapshot_failed'])
def test_failed_deletion_blocks_admission(adapter, tmp_path, fault):
    env = environment(adapter, tmp_path, True)
    env.cfg.update(cleanup_timeout_s=1, max_live_instances=1, bindings=[env.binding])
    admission = SandboxAdmission(env.cfg)
    calls = []

    async def kill():
        calls.append('kill')
        if fault == 'kill_cancelled':
            raise asyncio.CancelledError

    async def close():
        calls.append('close')

    def replace(source, target):
        if read_json(source)['state'] == 'deleted':
            assert fault == 'snapshot_failed'
            raise OSError('replace')
        os.replace(source, target)

    env._sandbox = SimpleNamespace(kill=kill, close=close)
    env._startup_transport = None
    adapter.os = SimpleNamespace(fsync=os.fsync, replace=replace, unlink=os.unlink)

    async def exercise():
        async with admission.lease(env.binding, tmp_path):
            env.record_state('ready')
            with pytest.raises(RuntimeError, match='Sandbox deletion failed'):
                await env.stop()
        assert calls == ['kill', 'close'] and env._sandbox is not None
        assert read_json(env.evidence / SNAPSHOT)['state'] == 'delete_failed'
        assert read_json(env.evidence / 'cleanup-required.json')['sandbox_id'] == 'local-id'
        assert cleanup_debt(tmp_path) and not cleanup_resolved(tmp_path)
        assert admission.blocked and admission.total.locked() and admission.bindings['fixture'].locked()
        with pytest.raises(RuntimeError, match='unresolved cleanup'):
            async with admission.lease(env.binding, tmp_path / 'next'):
                pytest.fail('admitted without proof')

    asyncio.run(exercise())


@pytest.mark.parametrize('enabled', [False, True])
def test_metrics_boundaries_and_filtering(adapter, tmp_path, monkeypatch, enabled):
    rows = []
    monkeypatch.setattr(events, '_WRITERS', {})
    monkeypatch.setattr(events, 'EventWriter', lambda *args: SimpleNamespace(submit=rows.append))
    env = environment(adapter, tmp_path, enabled)
    env.record_state('waiting')
    assert not rows

    def fail_publish(path, record):
        raise OSError('private detail')

    with events.scope(root=tmp_path, settings={'mode': 'metrics'}):
        env.record_state('reserved')
        adapter.publish = fail_publish
        with pytest.raises(OSError, match='private detail'):
            env.record_state('creating')
    assert [row['stage'] for row in rows] == ['sandbox.waiting', 'sandbox.lifecycle', 'sandbox.lifecycle_io',
                                              'sandbox.reserved', 'sandbox.lifecycle', 'sandbox.lifecycle_io']
    success, failure = rows[2], rows[5]
    assert success['state'] == 'end' and failure['state'] == 'error'
    for row, state in ((success, 'reserved'), (failure, 'creating')):
        attrs = row['attributes']
        assert attrs['status'] == state and attrs[SWITCH] is enabled
        stages = {'publish_sec'}
        if enabled or row is success:
            stages.update({'snapshot_sec', 'overlap_sec'})
        if row is success:
            stages.add('replace_sec')
        assert set(attrs) == stages | {'status', SWITCH}
        assert math.isfinite(row['duration_sec'])
        assert all(0 <= attrs[key] <= row['duration_sec'] for key in stages)
        if 'overlap_sec' in attrs:
            assert attrs['overlap_sec'] <= min(attrs['publish_sec'], attrs['snapshot_sec'])
            if not enabled:
                assert attrs['overlap_sec'] == 0
    assert adapter._lifecycle_metrics({'publish': (1, 5), 'snapshot': (3, 7)}, 'ready', True)['overlap_sec'] == 2
