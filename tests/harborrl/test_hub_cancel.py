"""Loopback contracts for cooperative rollout cancellation and report recovery."""
import asyncio
import json
import multiprocessing as mp
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from urllib.request import ProxyHandler, build_opener

import pytest

from harborrl.deployment import hub_client as client, hub_pipeline as pipeline
from harborrl.deployment.hub_protocol import ROLLOUT_CANCELLED, RolloutCancelled
from harborrl.deployment.hub_server import HubManager, make_hub_server
from harborrl.rollout.harbor_job import coordinator
from harborrl.trajectories.native import digest


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(client, 'urlopen', build_opener(ProxyHandler({})).open)
    monkeypatch.delenv('HARBORRL_SANDBOX_ADMISSION_DIR', raising=False)
    monkeypatch.delenv('HARBORRL_NATIVE_SANDBOX', raising=False)
    monkeypatch.setenv('HARBORRL_HUB_ATTEMPT_MIRROR', str(tmp_path / 'mirror'))
    monkeypatch.setenv('HARBORRL_PROFILING', '{"mode":"off"}')
    profile = tmp_path / 'profile'
    profile.write_text('{}')
    with closing(HubManager(hub_config={}, run_root=tmp_path / 'hub')) as hub:
        hub.hub_token = 'example'
        with make_hub_server(hub, host='127.0.0.1', port=0) as server:
            thread = threading.Thread(target=server.serve_forever, args=(.02,))
            thread.start()
            url = f'http://127.0.0.1:{server.server_port}'
            config = client.PullerConfig(url, 'worker', 'rollout', hub.hub_token, watch_cancel=True,
                                         working_dir=str(tmp_path / 'work'), profile_path=str(profile),
                                         task_path='fixture', gateway_host='127.0.0.1')
            try:
                yield hub, config
            finally:
                hub.close()
                server.shutdown()
                thread.join(2)


def _submit(hub, slot):
    run = hub.submit_run({}, {}, token=hub.hub_token)['run_id']
    request = dict(slot_id=slot, task_digest='fixture', synthetic=True, max_output_tokens=64)
    return run, hub.submit_rollout_task(run, request)['task_id']


async def _until(event):
    deadline = time.monotonic() + 20
    while not event.is_set():
        if time.monotonic() >= deadline:
            raise TimeoutError('synchronization deadline exceeded')
        await asyncio.sleep(.01)


async def _trial(sync, identity, *, root, max_output_tokens, sandbox, reservation, **kwargs):
    assert max_output_tokens == 64 and sandbox is None and reservation is None
    if identity.slot_id == 'target':
        sync.started.set()
        try:
            await _until(sync.release)
        except asyncio.CancelledError:
            sync.interrupted.set()
            raise
        finally:
            await _until(sync.allow_cleanup)
            sync.cleaned.set()
    elif identity.slot_id == 'peer':
        sync.peer.set()
        await _until(sync.release)
    ir = {'identity': identity.to_dict()}
    (root / 'trajectory.v2.json').write_text(json.dumps(ir))
    return ir


def _synthetic_worker(sync, config, *args):
    # Spawn imports this module afresh. Keep the actual channel and executor.
    assert config.watch_cancel and not config.token
    coordinator._run_attempt = partial(_trial, sync)
    pipeline._worker(config, *args)


def _wait_report(hub, task_id):
    with hub._changed:
        assert hub._changed.wait_for(lambda: hub.rollout_tasks[task_id].report_digest, timeout=5)


@pytest.mark.parametrize('slots', [1, 2])
def test_cancel_one_running_attempt_and_reconcile_lost_ack(service, monkeypatch, slots):
    hub, config = service
    run, target = _submit(hub, 'target')
    peer_run, peer = _submit(hub, 'peer')
    ctx = mp.get_context('spawn')
    sync = SimpleNamespace(**{name: ctx.Event() for name in
                           ('started', 'peer', 'interrupted', 'allow_cleanup', 'cleaned', 'release')})
    original = hub.report_rollout_result

    def report(worker_id, task_id, result):
        ack = original(worker_id, task_id, result)
        return {} if task_id == target else ack

    monkeypatch.setattr(hub, 'report_rollout_result', report)
    with ThreadPoolExecutor(max_workers=2) as pool:
        if slots == 1:
            monkeypatch.setattr(coordinator, '_run_attempt', partial(_trial, sync))
            pullers = [client.RolloutPuller(replace(config, node_id=name)) for name in ('a', 'b')]
            jobs = [pool.submit(p._execute_task, p._pull_task()) for p in pullers]
        else:
            _, refill = _submit(hub, 'refill')
            monkeypatch.setattr(pipeline, '_worker', partial(_synthetic_worker, sync))
            # Only normal EOF shutdown is allowed in this contract.
            monkeypatch.setattr(pipeline, 'os', SimpleNamespace(name=os.name))
            if os.name == 'nt':
                from harborrl.deployment import hub_pipeline_windows
                monkeypatch.setattr(hub_pipeline_windows, 'ProcessJob', lambda handle: None)

            def exited(slot):
                assert not slot.process.is_alive()

            monkeypatch.setattr(pipeline._Slot, 'kill_tree', exited)
            supervisor = pipeline.RolloutPipeline(config, slots=2, max_inference=1, prewarm=False)
            jobs = [pool.submit(supervisor.start)]
        try:
            assert sync.started.wait(15) and sync.peer.wait(15)
            receipt = client._http_request(config.hub_url + '/hub/runs/' + run, token=config.token, method='DELETE')
            assert receipt['unconfirmed_tasks'] == [target]
            assert sync.interrupted.wait(3) and not sync.cleaned.is_set()
            state = hub.rollout_task_status([target])['tasks'][target]
            assert state['status'] == 'cancelled' and not state['worker_reported']
            assert state['external_cleanup'] == 'unknown' and state['cleanup_required']
            assert hub.cancel_run(run, token=config.token) == receipt
            sync.allow_cleanup.set()
            assert sync.cleaned.wait(3)
            _wait_report(hub, target)
            if slots == 2:
                _wait_report(hub, refill)
                assert hub.rollout_tasks[refill].worker_id == state['worker_id']
                assert hub.rollout_tasks[refill].status == 'completed'
            assert hub.rollout_tasks[peer].status == 'assigned'
            sync.release.set()
            _wait_report(hub, peer)
        finally:
            sync.allow_cleanup.set()
            sync.release.set()
            if slots == 2:
                supervisor.running = False
        for job in jobs:
            job.result(timeout=5)
    if slots == 2:
        assert not supervisor.failed and len(supervisor.workers) == 2
        assert all(not slot.thread.is_alive() and not slot.cancel_event.is_set() for slot in supervisor.workers)
        pullers = [slot.puller for slot in supervisor.workers]
    assert all(p.current_task is None for p in pullers)
    assert not any(t.name.startswith(('hub-cancel-', 'hub-gateway-')) for t in threading.enumerate())
    assert not hub.cancel_run(peer_run, token=config.token)['unconfirmed_tasks']
    assert hub.rollout_tasks[peer].status == 'completed'
    hub.close()
    with closing(HubManager(hub_config={}, run_root=hub.run_root)) as restored:
        state = restored.rollout_task_status([target])['tasks'][target]
        assert state['status'] == 'cancelled' and state['result'] is None
        assert state['worker_reported']
        assert state['report_digest'] == digest({'success': False, 'error': ROLLOUT_CANCELLED})
        assert state['external_cleanup'] == 'unknown' and state['cleanup_required']
        assert not restored.query_run(run, token='')['unconfirmed_tasks']
        assert len(restored.reports_path.read_bytes().splitlines()) == slots + 1
        assert restored.pull_rollout_task('idle') is None


def test_bound_status_auth_timeout_and_recovered_owner(service):
    hub, config = service
    run, task = _submit(hub, 'target')
    url = config.hub_url + '/hub/rollout_tasks/status'
    body = dict(worker_id=config.node_id, task_ids=[task], wait_s=.04)
    for token in ('', 'wrong'):
        with pytest.raises(client.HubClientError, match='401'):
            client._http_request(url, body, token=token)
    with pytest.raises(client.HubClientError, match='404'):
        client._http_request(url, body, token=config.token)
    assert hub.pull_rollout_task(config.node_id)['task_id'] == task
    for change in (dict(worker_id='other'), dict(task_ids=['absent'])):
        with pytest.raises(client.HubClientError, match='404'):
            client._http_request(url, {**body, **change}, token=config.token)
    for change in (dict(task_ids=[]), dict(task_ids=[task, task]), dict(wait_s=-1), dict(worker_id='')):
        with pytest.raises(client.HubClientError, match='400'):
            client._http_request(url, {**body, **change}, token=config.token)
    started = time.monotonic()
    state = client._http_request(url, body, token=config.token)
    assert .025 <= time.monotonic() - started < 2
    assert state == dict(worker_id=config.node_id, tasks={task: dict(status='assigned', report_digest=None)})
    hub.close()
    with closing(HubManager(hub_config={}, run_root=hub.run_root)) as restored:
        assert restored.watch_rollout_task([task], config.node_id, token='')['tasks'][task]['status'] == 'unknown'
        assert restored.pull_rollout_task('idle') is None
        restored.cancel_run(run, token='')
        assert restored.watch_rollout_task([task], config.node_id, token='')['tasks'][task]['status'] == 'cancelled'


@pytest.mark.parametrize('reply', [
    {}, {'tasks': {'task': {'status': 'cancelled', 'worker_id': 'worker', 'report_digest': None}}},
    dict(worker_id='other'), dict(task_id='other'), dict(report_digest='reported'),
    dict(status='completed'), dict(status='unknown'), dict(status='assigned'),
    TimeoutError(), client.HubClientError('disconnected'),
])
def test_no_false_cancellation_or_busy_retry(monkeypatch, reply):
    puller = client.RolloutPuller(client.PullerConfig('http://127.0.0.1', 'worker', 'rollout', '', watch_cancel=True))
    cancelled, done = threading.Event(), threading.Event()
    calls = []

    def request(url, body, **options):
        calls.append(url)
        assert len(calls) == 1 and url.endswith('/status')
        assert 0 < body['wait_s'] < options['timeout']
        if isinstance(reply, Exception):
            raise reply
        if not reply or 'tasks' in reply:
            return reply
        state = {'status': 'cancelled', 'report_digest': None, **reply}
        return {'worker_id': state.pop('worker_id', 'worker'), 'tasks': {state.pop('task_id', 'task'): state}}

    def stop(delay):
        assert delay > 0
        done.set()

    monkeypatch.setattr(client, '_http_request', request)
    monkeypatch.setattr(done, 'wait', stop)
    puller._wait_for_cancel('task', cancelled, done)
    assert calls and not cancelled.is_set()


def test_idle_and_disabled_watch_keep_the_old_call_and_request_count(monkeypatch):
    calls = []

    def request(url, data=None, **options):
        calls.append(options['method'])
        return {}

    monkeypatch.setattr(client, '_http_request', request)
    config = client.PullerConfig('http://127.0.0.1', 'worker', 'rollout', '', pull_wait_s=0)
    assert client.RolloutPuller(replace(config, watch_cancel=True))._pull_task() is None
    worker = client.RolloutPuller(config)
    monkeypatch.setattr(worker, '_run_task', lambda task: {'success': True})
    worker._execute_task({'task_id': 'task', 'request': {'watch_cancel': True}})
    assert calls == ['GET', 'POST']


def test_disconnect_interrupts_backoff_and_stops_new_claims(monkeypatch):
    entered = threading.Event()
    config = client.PullerConfig('http://127.0.0.1', 'worker', 'rollout', '', watch_cancel=True)
    worker = client.RolloutPuller(config)
    calls = []

    def request(url, body, **options):
        calls.append(url)
        if 'wait_s' in body:
            entered.set()
        raise client.HubClientError('disconnected')

    def run(task, *, cancel_event):
        assert entered.wait(2) and not cancel_event.is_set()
        return {'success': True}

    monkeypatch.setattr(client, '_http_request', request)
    monkeypatch.setattr(client, 'INITIAL_BACKOFF', 30)
    monkeypatch.setattr(worker, '_run_task', run)
    worker.running = True
    worker._execute_task({'task_id': 'task'})
    assert not worker.running and worker.current_task is None
    assert [url.rsplit('/', 1)[1] for url in calls] == ['status', 'rollout_result', 'status']
    assert not any(t.name == 'hub-cancel-task' for t in threading.enumerate())


def test_cancel_already_set_before_child_starts():
    event = threading.Event()
    event.set()
    worker = client.RolloutPuller(client.PullerConfig('http://127.0.0.1', 'worker', 'rollout', '', watch_cancel=True))
    with pytest.raises(RolloutCancelled):
        worker._run_task({'task_id': 'task'}, cancel_event=event)


@pytest.mark.parametrize('slots,enabled', [(1, False), (1, True), (2, True)])
def test_cli_opt_in(tmp_path, monkeypatch, slots, enabled):
    token = tmp_path / 'token'
    token.write_text('example')
    args = ['worker', '--node-type', 'rollout', '--node-id', 'node', '--profile', 'fixture',
            '--hub-url', 'http://127.0.0.1', '--token-file', str(token), '--rollout-slots', str(slots)]
    if enabled:
        args.append('--watch-cancel')
    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.setattr(client, 'signal', SimpleNamespace(SIGINT=2, SIGTERM=15, signal=lambda *args: None))
    started = []
    worker = client.RolloutPuller if slots == 1 else pipeline.RolloutPipeline
    monkeypatch.setattr(worker, 'start', lambda instance: started.append(instance.config.watch_cancel))
    client.main()
    assert started == [enabled]
