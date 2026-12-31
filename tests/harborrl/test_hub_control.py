"""CPU contracts for the Hub queue, HTTP clients and durable reconciliation."""
import asyncio
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace
from urllib.request import ProxyHandler, build_opener

import pytest

from harborrl.backends.slime_v032 import hub_rollout_client as training
from harborrl.backends.slime_v032 import rollout
from harborrl.deployment import hub_client, hub_journal, hub_pipeline
from harborrl.deployment.hub_protocol import MAX_BATCH_SIZE, MAX_WAIT_S
from harborrl.deployment.hub_server import HubError, HubManager, make_hub_server
from harborrl.trajectories.native import RewardProfile, digest, publish


def manager(root):
    config = {'gpu_pool': [dict(id='node', source_dir='src', train_python='python')]}
    return HubManager(hub_config=config, run_root=root)


@pytest.fixture
def hub(tmp_path):
    with closing(manager(tmp_path)) as instance:
        yield instance


@pytest.fixture
def server(hub, monkeypatch):
    monkeypatch.setattr(hub_client, 'urlopen', build_opener(ProxyHandler({})).open)
    with make_hub_server(hub, host='127.0.0.1', port=0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.02,))
        thread.start()
        try:
            yield server
        finally:
            hub.close()
            server.shutdown()
            thread.join(2)


@pytest.fixture
def url(server):
    return f'http://127.0.0.1:{server.server_port}'


@pytest.fixture
def wire(server, monkeypatch):
    """Observe real HTTP exchanges and optionally emulate an older capability endpoint."""
    handler = server.RequestHandlerClass
    read, reply = handler._read_json_body, handler.reply
    trace = SimpleNamespace(capabilities=None, responses=[], statuses=[])

    def read_body(self):
        body = read(self)
        if self.path.endswith('/status'):
            trace.statuses.append(body)
        return body

    def respond(self, status, payload):
        if self.path == '/hub/rollout_tasks/capabilities' and trace.capabilities is not None:
            status, payload = trace.capabilities
        trace.responses.append((self.path, status))
        return reply(self, status, payload)

    monkeypatch.setattr(handler, '_read_json_body', read_body)
    monkeypatch.setattr(handler, 'reply', respond)
    return trace


def observe_wait(monkeypatch, condition):
    entered = threading.Event()
    wait = condition.wait

    def observe(timeout):
        assert 0 < timeout <= MAX_WAIT_S
        entered.set()
        return wait(timeout)

    monkeypatch.setattr(condition, 'wait', observe)
    return entered


def test_fifo_competing_claims_and_atomic_conflicts(hub):
    class IndexedOnly(dict):
        def items(self):
            pytest.fail('claim scanned the task history')
        values = __iter__ = items

    first = {'group_id': 'a:b', 'slot_id': '0', 'input': [1]}
    with ThreadPoolExecutor(max_workers=8) as pool:
        barrier = threading.Barrier(8)

        def submit(_):
            barrier.wait(5)
            return hub.submit_rollout_task('external', first)

        replies = list(pool.map(submit, range(8)))
        assert len({reply['task_id'] for reply in replies}) == 1
        assert sum('deduplicated' not in reply for reply in replies) == 1
        first['input'].append(2)
        with pytest.raises(HubError, match='different request'):
            hub.submit_rollout_tasks('external', [{'slot_id': 'new'}, first])
        assert len(hub.rollout_tasks) == 1
        with pytest.raises(HubError):
            hub.submit_rollout_tasks('external', [{}] * (MAX_BATCH_SIZE + 1))
        requests = [dict(group_id='a', slot_id=f'b:{i}') for i in range(8)]
        rows = hub.submit_rollout_tasks('external', [*requests, requests[0]])
        assert rows[-1]['deduplicated'] and rows[-1]['task_id'] == rows[0]['task_id']
        hub.rollout_tasks = IndexedOnly(hub.rollout_tasks)
        assert hub.pull_rollout_task('first')['request']['input'] == [1]
        assert hub.pull_rollout_task('second')['task_id'] == rows[0]['task_id']

        def claim(index):
            barrier.wait(5)
            return hub.pull_rollout_task(str(index))

        results = list(pool.map(claim, range(8)))
    assert results.count(None) == 1
    assert {lease['task_id'] for lease in results if lease} == {r['task_id'] for r in rows[1:-1]}
    assert hub.pull_rollout_task('idle') is None


def test_default_first_pull_and_direct_status_wake_over_http(hub, url, wire, tmp_path, monkeypatch):
    # Capture the real CLI-built puller before starting its first request.
    token = tmp_path / 'token'
    hub.hub_token = 'example'
    token.write_text(hub.hub_token)
    monkeypatch.setattr(sys, 'argv', ['worker', '--node-type', 'rollout', '--node-id', 'worker',
                                      '--hub-url', url, '--token-file', str(token)])
    monkeypatch.setattr(hub_client.signal, 'signal', lambda *args: None)
    workers = []
    monkeypatch.setattr(hub_client.RolloutPuller, 'start', lambda worker: workers.append(worker))
    hub_client.main()
    worker, = workers
    client = training.HubRolloutClient(url, 'outside', hub.hub_token)
    assert not wire.responses
    available = observe_wait(monkeypatch, hub._available)
    changed = observe_wait(monkeypatch, hub._changed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pull = pool.submit(worker._pull_task)
        assert available.wait(2)
        task = client.submit_attempt({'slot_id': '0'})
        assert pull.result(2)['task_id'] == task
        status = pool.submit(client.task_status, [task])
        assert changed.wait(2)
        worker._post_result(task, success=True, result={'reward': 1})
        reply = status.result(2)
    assert reply['long_poll'] and reply['tasks'][task]['status'] == 'completed'
    assert wire.statuses == [{'task_ids': [task], 'wait_s': 3}]
    assert [(path, code) for path, code in wire.responses if path.startswith('/pull/')] == [
        ('/pull/rollout_task?wait_s=3.0', 200)]
    assert wire.responses.count(('/hub/rollout_tasks/capabilities', 200)) == 2


def test_http_idle_wakeup_and_any_terminal_batch(hub, url, monkeypatch):
    worker = hub_client.RolloutPuller(hub_client.PullerConfig(url, 'worker', 'rollout', '', pull_wait_s=5))
    client = training.HubRolloutClient(url, 'outside', '', wait_s=5, submit_batch_size=2)
    available = observe_wait(monkeypatch, hub._available)
    changed = observe_wait(monkeypatch, hub._changed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pull = pool.submit(worker._pull_task)
        assert available.wait(2)
        ids = client.submit_batch([{'slot_id': '0'}, {'slot_id': '1'}])
        assert pull.result(2)['task_id'] == ids[0]
        status = pool.submit(client.task_status, ids)
        assert changed.wait(2)
        with hub.lock:
            changed.clear()
            hub._changed.notify_all()
        assert changed.wait(2) and not status.done()
        outcome = {'ir_sha256': 'fixture'}
        worker._post_result(ids[0], success=True, result=outcome)
        reply = status.result(2)
    assert reply['long_poll'] and reply['tasks'][ids[0]]['result']['result'] == outcome
    assert reply['tasks'][ids[1]]['status'] == 'queued'
    assert client.task_status(ids) == reply  # completion before wait
    assert client.task_status(['absent'])['tasks']['absent']['status'] == 'unknown'
    assert client.task_status([])['tasks'] == {}
    assert hub.pull_rollout_task('other')['task_id'] == ids[1]
    before = time.monotonic()
    assert hub.rollout_task_status([ids[1]], wait_s=.04)['tasks'][ids[1]]['status'] == 'assigned'
    assert .025 <= time.monotonic() - before < 2


@pytest.mark.parametrize('code,limits,width,wait', [
    (404, {}, 1, None), (405, {}, 1, None), (501, {}, 1, None), (200, {}, 1, None),
    (200, {'max_batch_size': 4}, 4, None), (200, {'max_wait_s': 1.5}, 1, 1.5),
    (200, {'max_batch_size': 2, 'max_wait_s': 0}, 2, None),
])
def test_independent_http_capabilities_and_legacy_requests(url, wire, code, limits, width, wait):
    wire.capabilities = (code, limits)
    client = training.HubRolloutClient(url, 'run', '')
    worker = hub_client.RolloutPuller(hub_client.PullerConfig(url, 'worker', 'rollout', ''))
    assert client.prepare_dispatch(time.monotonic() + 10) == width
    attempts = [{'slot_id': i} for i in range(2)]
    if width == 1:
        ids = [client.submit_attempt(a) for a in attempts]
    else:
        ids = client.submit_batch(attempts)
    for task in ids:
        assert worker._pull_task()['task_id'] == task
        worker._post_result(task, success=True, result={})
        assert client.task_status([task])['tasks'][task]['status'] == 'completed'
    assert wire.responses.count(('/hub/rollout_tasks/capabilities', code)) == 2
    assert wire.responses.count(('/hub/rollout_tasks/batch', 201)) == int(width > 1)
    pull = '/pull/rollout_task' + (f'?wait_s={wait}' if wait else '')
    assert wire.responses.count((pull, 200)) == 2
    assert wire.statuses == [dict(task_ids=[task], **({'wait_s': wait} if wait else {})) for task in ids]


@pytest.mark.parametrize('response', [
    (401, {}), (403, {}), (503, {}), (204, {}), (200, []), (200, {'max_batch_size': True}),
    (200, {'max_wait_s': '3'}), (200, {'max_wait_s': -1}), (200, {'max_wait_s': float('nan')}),
])
def test_failed_probe_never_authorizes_a_pull_or_dispatch(url, wire, response):
    wire.capabilities = response
    worker = hub_client.RolloutPuller(hub_client.PullerConfig(url, 'worker', 'rollout', 'example'))
    client = training.HubRolloutClient(url, 'run', 'example')
    with pytest.raises(hub_client.HubClientError):
        worker._pull_task()
    with pytest.raises(training.HubRolloutError):
        client.prepare_dispatch(time.monotonic() + 10)
    assert wire.responses == [('/hub/rollout_tasks/capabilities', response[0])] * 2


def test_probe_cache_tracks_identity_and_does_not_cache_timeouts(url, wire, monkeypatch):
    config = hub_client.PullerConfig(url, 'worker', 'rollout', 'first')
    worker = hub_client.RolloutPuller(config)
    client = training.HubRolloutClient(url, 'run', 'first', timeout=2)
    clock = SimpleNamespace(now=1)
    monkeypatch.setattr(training, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    timeouts = []

    def timeout(request, *, timeout):
        timeouts.append(timeout)
        raise TimeoutError('disconnected')

    with monkeypatch.context() as patch:
        patch.setattr(hub_client, 'urlopen', timeout)
        patch.setattr(client.opener, 'open', timeout)
        with pytest.raises(hub_client.HubClientError):
            worker._pull_task()
        with pytest.raises(training.HubRolloutError, match='disconnected'):
            client.prepare_dispatch(2)
    assert timeouts == [hub_client.TASK_PULL_TIMEOUT, 1]
    wire.capabilities = (200, {})
    assert client.prepare_dispatch(10) == 1
    assert worker._pull_task() is None
    wire.capabilities = None
    config.token = client.token = 'second'
    assert client.prepare_dispatch(10) == 8
    task = client.submit_attempt({'slot_id': '0'})
    assert worker._pull_task()['task_id'] == task
    assert ('/pull/rollout_task?wait_s=3.0', 200) in wire.responses
    worker._post_result(task, success=True, result={})
    client.task_status([task])
    clock.now = 9
    client.task_status([task])
    assert [body['wait_s'] for body in wire.statuses] == [1.6, .8]
    clock.now = 10
    with pytest.raises(training.HubRolloutError, match='deadline'):
        client.task_status([task])
    assert wire.responses.count(('/hub/rollout_tasks/capabilities', 200)) == 4


def test_wait_limits_and_shutdown(hub, monkeypatch):
    for invalid in (-1, True, None, 'NaN', float('inf')):
        with pytest.raises(HubError, match='finite'):
            hub.pull_rollout_task('worker', wait_s=invalid)
        with pytest.raises(HubError, match='finite'):
            hub.rollout_task_status([], wait_s=invalid)
    task = hub.submit_rollout_task('external', {})['task_id']
    hub.pull_rollout_task('worker')
    ready = observe_wait(monkeypatch, hub._available)
    changed = observe_wait(monkeypatch, hub._changed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pull = pool.submit(hub.pull_rollout_task, 'idle', wait_s=1000)
        status = pool.submit(hub.rollout_task_status, [task], wait_s=1000)
        try:
            assert ready.wait(2) and changed.wait(2)
        finally:
            hub.close()
        assert pull.result(1) is None
        assert status.result(1)['tasks'][task]['status'] == 'assigned'
    assert not hub.scheduler_thread.is_alive()


@pytest.mark.parametrize('success', [True, False])
def test_durable_idempotence_and_unknown_recovery(tmp_path, success):
    requests = [dict(group_id='group', rollout_id=1, slot_id=i, private='request-only') for i in range(3)]
    outcome = {'success': success, 'result': {'reward': 0.5}} if success else {'success': False, 'error': 'failed'}
    with closing(manager(tmp_path)) as hub:
        ids = [t['task_id'] for t in hub.submit_rollout_tasks('external', requests)]
        for i in range(2):
            assert hub.pull_rollout_task('worker')['task_id'] == ids[i]
        with ThreadPoolExecutor(max_workers=4) as pool:
            acks = list(pool.map(lambda _: hub.report_rollout_result('worker', ids[0], outcome), range(4)))
        assert all(ack['acknowledged'] for ack in acks)
        expected = hub.rollout_task_status([ids[0]])
        assert expected['tasks'][ids[0]]['status'] == ('completed' if success else 'failed')
    with closing(manager(tmp_path)) as restored:
        assert restored.rollout_task_status([ids[0]]) == expected
        assert restored.submit_rollout_task('external', requests[0])['task_id'] == ids[0]
        restored.report_rollout_result('worker', ids[0], outcome)
        with pytest.raises(HubError, match='conflicting'):
            restored.report_rollout_result('worker', ids[0], {'success': not success})
        with pytest.raises(HubError, match='different request'):
            restored.submit_rollout_task('external', dict(requests[0], private='changed'))
        assert restored.rollout_task_status([ids[0]]) == expected
        assert len(restored.reports_path.read_bytes().splitlines()) == 1
        for i in (1, 2):
            state = restored.rollout_task_status([ids[i]])['tasks'][ids[i]]
            assert state['status'] == 'unknown' and 'replay blocked' in state['error']
            with pytest.raises(HubError, match='unknown'):
                restored.submit_rollout_task('external', requests[i])
        assert restored.pull_rollout_task('idle') is None
        with pytest.raises(HubError, match='mismatched'):
            restored.report_rollout_result('other', ids[1], outcome)
        restored.report_rollout_result('worker', ids[1], outcome)
        assert restored.submit_rollout_task('external', requests[1])['deduplicated']
        assert all(b'request-only' not in path.read_bytes() for path in tmp_path.glob('*.jsonl'))


def test_failed_sync_never_publishes_success(hub, monkeypatch):
    task = hub.submit_rollout_task('external', {})['task_id']
    hub.pull_rollout_task('worker')
    outcome = {'success': True, 'result': {'reward': 0.5}}
    sync = hub_journal.os.fsync
    calls = []

    def fail_once(fd):
        calls.append(fd)
        if len(calls) == 1:
            raise OSError('sync failure')
        sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(hub_journal.os, 'fsync', fail_once)
        with pytest.raises(OSError, match='sync failure'):
            hub.report_rollout_result('worker', task, outcome)
    state = hub.rollout_task_status([task])['tasks'][task]
    assert state['status'] == 'assigned' and state['result'] is None
    assert not hub.reports_path.read_bytes()
    with pytest.raises(HubError, match='credential'):
        hub.report_rollout_result('worker', task, dict(outcome, result={'token': 'private'}))
    assert hub.report_rollout_result('worker', task, outcome)['acknowledged']
    assert len(hub.reports_path.read_bytes().splitlines()) == 1


def test_cancel_fences_rollouts_and_gpu_across_restart(tmp_path, monkeypatch):
    with closing(manager(tmp_path)) as hub:
        reserved = hub.submit_run({}, {}, token='')['run_id']
        hub._schedule_pending_runs()
        hub.cancel_run(reserved, token='')
        assert hub.pull_gpu_task('node') is None and hub.gpu_pool['node'].status == 'idle'
        run = hub.submit_run({'plan': 'private-plan'}, {'token': 'private-key'}, token='')['run_id']
        hub._schedule_pending_runs()
        gpu_id = hub.pull_gpu_task('node')['task_id']
        ids = [row['task_id'] for row in hub.submit_rollout_tasks(run, [{'slot_id': i} for i in range(3)])]
        done, active, queued = ids
        hub.pull_rollout_task('worker')
        hub.report_rollout_result('worker', done, {'success': True})
        hub.pull_rollout_task('worker')
        entered = observe_wait(monkeypatch, hub._changed)
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(hub.rollout_task_status, [active, queued], wait_s=5)
            assert entered.wait(2)
            receipt = hub.cancel_run(run, token='')
            assert set(receipt['unconfirmed_tasks']) == {gpu_id, active}
            assert all(task['status'] == 'cancelled' for task in waiting.result(2)['tasks'].values())
        assert hub.pull_rollout_task('other') is None
        assert hub.gpu_pool['node'].status == 'busy'
        with pytest.raises(HubError, match='cancelled'):
            hub.submit_rollout_task(run, {'slot_id': 99})
    with closing(manager(tmp_path)) as restored:
        assert restored.cancel_run(run, token='') == receipt
        with pytest.raises(HubError, match='cancelled'):
            restored.submit_rollout_task(run, {'slot_id': 99})
        assert restored.pull_rollout_task('other') is None
        assert restored.gpu_pool['node'].status == 'busy'
        restored.report_rollout_result('worker', active, {'success': True})
        restored.report_gpu_status('node', gpu_id, {'success': True})
        next_run = restored.submit_run({}, {}, token='')['run_id']
        restored._schedule_pending_runs()
        restored.report_gpu_status('node', gpu_id, {'success': True})
        assert restored.pull_gpu_task('node')['run_id'] == next_run
        with pytest.raises(HubError, match='conflicting'):
            restored.report_gpu_status('node', gpu_id, {'success': False})
    with closing(manager(tmp_path)) as settled:
        info = settled.query_run(run, token='')
        assert info['cancelled'] and info['status'] == 'failed' and not info['unconfirmed_tasks']
        assert settled.query_run(next_run, token='')['status'] == 'unknown'
        states = settled.rollout_task_status(ids)['tasks']
        assert states[done]['status'] == 'completed'
        assert states[active]['status'] == states[queued]['status'] == 'cancelled'
        assert states[active]['result'] is None and states[active]['cleanup_required']
        assert states[active]['report_digest'] == digest({'success': True})
        assert len(settled.reports_path.read_bytes().splitlines()) == 2
        assert all(b'private-' not in p.read_bytes() for p in tmp_path.glob('*.jsonl'))


def test_legacy_report_and_damaged_journal(tmp_path):
    path = tmp_path / 'hub-rollout-reports.jsonl'
    record = dict(run_id='run', task_id='old', group_id='group', worker_id='owner', status='completed',
                  error=None, result={'success': True}, reported_at=1.0)
    path.write_text(json.dumps(record) + '\n', encoding='utf-8')
    with closing(manager(tmp_path)) as hub:
        assert hub.rollout_task_status(['old'])['tasks']['old']['result'] == record['result']
        with pytest.raises(HubError, match='unknown'):
            hub.submit_rollout_task('run', {'group_id': 'group'})
    with path.open('ab') as stream:
        stream.write(b'{')
    with pytest.raises(ValueError, match='incomplete'):
        manager(tmp_path)


@pytest.mark.parametrize('batch_size', [None, 4])
def test_no_replay_after_lost_batch_reply(hub, url, monkeypatch, batch_size):
    client = training.HubRolloutClient(url, 'run', '', submit_batch_size=batch_size)
    assert client.prepare_dispatch(time.monotonic() + 5) == (8 if batch_size is None else 4)
    calls = []
    submit = hub.submit_rollout_tasks

    def lose_reply(run_id, requests):
        calls.append(len(requests))
        submit(run_id, requests)
        raise OSError('lost acknowledgement')

    monkeypatch.setattr(hub, 'submit_rollout_tasks', lose_reply)
    with pytest.raises(training.HubRolloutError, match='lost acknowledgement'):
        client.submit_batch([{'slot_id': 0}, {'slot_id': 1}])
    assert calls == [2] and len(hub.rollout_tasks) == 2


@pytest.mark.parametrize('status,body', [(404, {}), (201, {'tasks': []})])
def test_ambiguous_batch_http_response_never_falls_back(hub, url, server, monkeypatch, status, body):
    handler = server.RequestHandlerClass
    reply = handler.reply
    posts = []

    def ambiguous(self, code, payload):
        if self.command == 'POST':
            posts.append(self.path)
            return reply(self, status, body)
        return reply(self, code, payload)

    monkeypatch.setattr(handler, 'reply', ambiguous)
    client = training.HubRolloutClient(url, 'run', 'example')
    with pytest.raises(training.HubRolloutError, match='404|outcome unknown'):
        client.submit_batch([{'slot_id': i} for i in range(8)])
    assert posts == ['/hub/rollout_tasks/batch'] and len(hub.rollout_tasks) == 8


def test_pipeline_reconciles_cancelled_ack_by_digest(hub, url, monkeypatch):
    worker = hub_client.RolloutPuller(hub_client.PullerConfig(url, 'worker', 'rollout', ''))
    run = hub.submit_run({}, {}, token='')['run_id']
    task_id = hub.submit_rollout_task(run, {})['task_id']
    worker._pull_task()
    hub.cancel_run(run, token='')
    post = worker._post_result

    def lose_ack(*args, **kwargs):
        post(*args, **kwargs)
        return {}

    monkeypatch.setattr(worker, '_post_result', lose_ack)
    hub_pipeline._report(worker, task_id, {'reward': 1}, None)
    with pytest.raises(hub_client.HubClientError, match='conflicting'):
        hub_pipeline._report(worker, task_id, {'reward': 2}, None)
    assert len(hub.reports_path.read_bytes().splitlines()) == 1


@pytest.mark.parametrize('mode,expected_chunks,expected_wait', [
    ('disabled', [1] * 4, None), ('batch', [3, 1], 3), ('legacy', [1] * 4, 3),
    ('default', [8], 3), ('limited', [3, 3, 2], 3),
])
def test_dispatch_same_load(hub, url, wire, tmp_path, monkeypatch, mode, expected_chunks, expected_wait):
    """Complete two groups in reverse order under each protocol."""
    for key in ('TOKEN_FILE', 'ENV_FILE', 'TASK_PATH_MAP', 'STATUS_WAIT_S', 'SUBMIT_BATCH_SIZE'):
        monkeypatch.delenv('HARBORRL_HUB_' + key, raising=False)
    monkeypatch.setenv('HARBORRL_HUB_URL', url)
    monkeypatch.setenv('RUN_ID', 'external')
    monkeypatch.setenv('RUN_DIR', str(tmp_path))
    monkeypatch.setenv('HARBORRL_PROFILING', '{"mode":"off"}')
    if mode == 'disabled':
        monkeypatch.setenv('HARBORRL_HUB_SUBMIT_BATCH_SIZE', '1')
        monkeypatch.setenv('HARBORRL_HUB_STATUS_WAIT_S', '0')
    elif mode in ('batch', 'legacy'):
        monkeypatch.setenv('HARBORRL_HUB_SUBMIT_BATCH_SIZE', '3')
        monkeypatch.setenv('HARBORRL_HUB_STATUS_WAIT_S', '3')
    elif mode == 'limited':
        wire.capabilities = (200, {'max_batch_size': 3, 'max_wait_s': 5})
    if mode == 'legacy':
        wire.capabilities = (404, {})
    count = 8 if mode in ('default', 'limited') else 4
    polling = mode in ('disabled', 'legacy')
    chunks, waits, polls = [], [], []
    submitted = threading.Event() if polling else observe_wait(monkeypatch, hub._changed)
    finished = threading.Event()
    request = training.HubRolloutClient._request

    def observe(client, method, path, body=None):
        if path.endswith('/status'):
            waits.append(body.get('wait_s'))
            if mode == 'legacy':
                body = {'task_ids': body['task_ids']}
            if polling:
                reply = request(client, method, path, body)
                submitted.set()
                return reply
        elif method == 'POST':
            chunks.append(len(body.get('requests', [None])))
        return request(client, method, path, body)

    async def policy(*args):
        return '3'

    async def record_poll(delay):
        polls.append(delay)
        assert await asyncio.to_thread(finished.wait, 4)

    monkeypatch.setattr(training.HubRolloutClient, '_request', observe)
    monkeypatch.setattr(rollout, 'hub_policy_version', policy)
    monkeypatch.setattr(rollout.asyncio, 'sleep', record_poll)
    options = dict(serving_endpoint='test', hf_ckpt='test', tokenizer_digest='t', template_digest='p',
                   model_tag='test', max_output_tokens=64, max_context=128)
    config = rollout.HubDispatchConfig(options, None, 8)
    args = SimpleNamespace(rollout_max_response_len=64)
    reward = RewardProfile(key='score', scale=.5, raw_range=None)
    task = dict(id='task', path='task', revision='1', task_digest='fixed',
                reward_profile={'key': 'score', 'scale': .5, 'raw_range': None})
    groups = [[SimpleNamespace(group_index=index, metadata={'native_task': task},
                              Status=SimpleNamespace(COMPLETED='done')) for _ in range(count // 2)] for index in (8, 2)]
    worker = hub_client.RolloutPuller(hub_client.PullerConfig(url, 'worker', 'rollout', '',
                                                              pull_wait_s=0 if mode == 'disabled' else None))

    def complete():
        assert submitted.wait(4)
        leases = [worker._pull_task() for _ in range(count)]
        for i, lease in reversed(list(enumerate(leases))):
            req = lease['request']
            assert RewardProfile(**req['reward_profile']) == reward
            ir = {'identity': dict(task_digest='fixed', policy_version='3', reward_digest=reward.digest),
                  'readiness': 'RL_READY', 'integrity_errors': [], 'evaluation': reward.resolve({'score': i})}
            path = publish(tmp_path / f'{i}.json', ir)
            worker._post_result(lease['task_id'], success=True, result={'ir_path': str(path), 'ir_sha256': digest(ir)})
        finished.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(complete)
        asyncio.run(rollout.run_hub_groups(args, groups, 1, config=config))
        future.result(2)
    assert [s.reward['score'] for group in groups for s in group] == [i * .5 for i in range(count)]
    assert chunks == expected_chunks and waits[0] == expected_wait
    assert polls == ([2] if polling else [])
    assert len(hub.reports_path.read_bytes().splitlines()) == count
    probes = [code for path, code in wire.responses if path.endswith('/capabilities')]
    assert probes == ([] if mode == 'disabled' else [404 if mode == 'legacy' else 200] * 2)


@pytest.mark.parametrize('legacy', [False, True])
def test_probe_shares_pull_timeout_but_does_not_count_as_idle(monkeypatch, legacy):
    clock = SimpleNamespace(now=100.0)
    base = 'http://127.0.0.1'
    calls = []

    def request(url, *, timeout, **kwargs):
        calls.append((url.removeprefix(base), timeout))
        if url.endswith('/capabilities'):
            clock.now += 29
            if legacy:
                raise hub_client.HubClientError('old Hub', status=404)
            return {'max_wait_s': 20}
        return {}

    monkeypatch.setattr(hub_client, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(hub_client, '_http_request', request)
    worker = hub_client.RolloutPuller(hub_client.PullerConfig(base, 'worker', 'rollout', ''))
    assert worker._pull_task() is None
    pull = '/pull/rollout_task'
    assert calls == [('/hub/rollout_tasks/capabilities', 30), (pull if legacy else pull + '?wait_s=0.8', 1)]
    assert not worker.last_pull_waited
    # The next pull reuses the capability result but gets a fresh budget.
    assert worker._pull_task() is None
    assert calls[2:] == [(pull if legacy else pull + '?wait_s=3.0', 30)]


@pytest.mark.parametrize('elapsed', [30, 31])
def test_exhausted_probe_budget_prevents_claim(monkeypatch, elapsed):
    clock = SimpleNamespace(now=100.0)
    calls = []

    def request(url, *, timeout, **kwargs):
        calls.append((url, timeout))
        clock.now += elapsed
        return {'max_wait_s': 20}

    monkeypatch.setattr(hub_client, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(hub_client, '_http_request', request)
    worker = hub_client.RolloutPuller(hub_client.PullerConfig('http://127.0.0.1', 'worker', 'rollout', ''))
    with pytest.raises(hub_client.HubClientError, match='pull deadline'):
        worker._pull_task()
    assert calls == [('http://127.0.0.1/hub/rollout_tasks/capabilities', 30)]
    assert not worker.last_pull_waited


def test_old_worker_backoff_and_no_extra_sleep_after_long_poll(monkeypatch):
    delays, queries = [], []
    clock = SimpleNamespace(now=0.0)
    worker = hub_client.RolloutPuller(hub_client.PullerConfig('http://127.0.0.1', 'w', 'rollout', '', pull_wait_s=4))

    def empty(url, **kwargs):
        queries.append(url)
        assert kwargs['timeout'] == 30
        if len(queries) == 3:
            clock.now += 4
        if len(queries) == 4:
            worker.running = False
        return {}

    monkeypatch.setattr(hub_client, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=delays.append))
    monkeypatch.setattr(hub_client, '_http_request', empty)
    worker.start()
    assert delays == [1, 2] and len(queries) == 4
    assert all(url.endswith('/pull/rollout_task?wait_s=4.0') for url in queries)


def test_no_partial_submission_on_journal_failure(hub, monkeypatch):
    def fail(*args):
        raise OSError('storage unavailable')

    with monkeypatch.context() as patch:
        patch.setattr(hub._journal, 'append', fail)
        with pytest.raises(OSError, match='unavailable'):
            hub.submit_rollout_tasks('outside', [{'slot_id': 0}, {'slot_id': 1}])
    assert not hub.rollout_tasks and not hub.rollout_index and hub.pull_rollout_task('idle') is None
    task = hub.submit_rollout_task('outside', {})
    with monkeypatch.context() as patch:
        patch.setattr(hub._journal, 'append', fail)
        with pytest.raises(OSError, match='unavailable'):
            hub.pull_rollout_task('first')
    assert hub.pull_rollout_task('second')['task_id'] == task['task_id']
