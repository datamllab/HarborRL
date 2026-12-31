"""Offline Hub A/B. No socket, subprocess, model or external allocation."""
import asyncio
import json
import multiprocessing as mp
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace as NS
from urllib.parse import urlsplit

import pytest

from harborrl.deployment import hub_client as client
from harborrl.deployment import hub_pipeline as pipeline
from harborrl.deployment import hub_rollout_executor as executor
from harborrl.deployment import hub_server as server
from harborrl.deployment.hub_supply import AgentGate, MeasuredPermits, SamplingWindow
from harborrl.rollout.harbor_job import coordinator


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv('HARBORRL_PROFILING', '{"mode":"off"}')
    monkeypatch.delenv('HARBORRL_SANDBOX_ADMISSION_DIR', raising=False)
    monkeypatch.delenv('HARBORRL_NATIVE_SANDBOX', raising=False)
    monkeypatch.delenv('HARBORRL_HUB_INVALID_TOOL_JSON', raising=False)


def seed(hub, index, **changes):
    request = dict(rollout_id=7, batch_id='rollout-7', group_id='g', slot_id=str(index),
                   task_digest='locked', policy_version='v1', synthetic=True, max_output_tokens=64)
    request.update(changes)
    key = f'fixture_{index}'
    task = server.RolloutTask(key, 'fixture', 'g', request)
    with hub.lock:
        hub.rollout_tasks[key] = hub._ready[key] = task
    return task


def test_locked_pool_claims_late_report_and_durable_failure(tmp_path, monkeypatch):
    hub = server.HubManager(hub_config={}, run_root=tmp_path)
    try:
        first = seed(hub, 0)
        future = seed(hub, 1, policy_version='v2')
        retry = seed(hub, 2, batch_id='rollout-7-generation-2')
        other = seed(hub, 3, rollout_id=8)
        last = seed(hub, 4)
        pool = 'a' * 32
        assert hub.pull_rollout_task('a', pool=pool)['task_id'] == first.task_id
        assert hub.pull_rollout_task('b', pool=pool)['task_id'] == last.task_id
        assert hub.pull_rollout_task('idle', pool=pool) is None
        assert hub.pull_rollout_task('idle', pool='b' * 32) is None
        assert hub.pull_rollout_task('legacy') is None
        assert all(task.worker_id is None for task in (future, retry, other))
        ack = dict(success=True)
        hub.report_rollout_result('a', first.task_id, ack)
        assert hub.pull_rollout_task('a', pool=pool) is None
        with monkeypatch.context() as patch:
            def fail(*args):
                raise OSError('journal unavailable')
            patch.setattr(hub._journal, 'append', fail)
            with pytest.raises(OSError):
                hub.report_rollout_result('b', last.task_id, ack)
        assert hub.pull_rollout_task('a', pool=pool) is None
        hub.report_rollout_result('b', last.task_id, ack)
        hub.report_rollout_result('b', last.task_id, ack)
        assert hub.pull_rollout_task('a', pool=pool)['task_id'] == future.task_id
        assert hub.pull_rollout_task('a', pool=pool) is None
    finally:
        hub.close()


def test_adaptive_idle_pressure_slow_and_failure(monkeypatch):
    ctx = mp.get_context('spawn')
    permits = MeasuredPermits(ctx, ctx.BoundedSemaphore(2))
    window = SamplingWindow(4, 2, 1, True, permits)
    a, b = AgentGate(ctx), AgentGate(ctx)
    stop = threading.Event()
    now = time.monotonic()
    window.tick(now + 10)
    assert window.limit == 1
    for g in (a, b):
        assert window.reserve(g, stop)
    a.ready.value, b.ready.value = now, now + .1
    window.tick(now + .2)
    assert a.granted.value and not b.granted.value
    window.tick(now + 2)
    assert b.granted.value and window.limit == 2
    with permits, permits:
        assert permits.busy.value == 2
        window.tick(now + 4)
        assert window.limit == 1 and a.granted.value and b.granted.value
    a.release()
    window.tick(now + 6)
    assert window.limit == 2
    with permits:
        window.tick(now + 40)
        assert window.limit == 1
    window.tick(now + 42)
    assert window.limit == 2
    with monkeypatch.context() as patch:
        from harborrl.deployment import hub_supply
        patch.setattr(hub_supply, 'time', NS(monotonic=lambda: now + 43))
        with pytest.raises(RuntimeError), permits:
            raise RuntimeError('fixture backend failed')
    window.tick(now + 44)
    assert permits.busy.value == 0 and window.limit == 1
    b.release()
    window.retire(a)
    window.retire(b)
    stop.set()
    assert not window.reserve(a, stop) and not window.claims


def test_idle_backoff_and_late_shutdown(monkeypatch):
    config = client.PullerConfig('http://fixture.invalid', 'cpu', 'rollout', 'unused', pull_wait_s=0)
    supervisor = pipeline.RolloutPipeline(config, slots=2, max_inference=1, prewarm=False)
    supervisor.window = SamplingWindow(2, 1, 1, False, None)
    puller = client.RolloutPuller(config)
    puller.sync_pool = 'b' * 32
    waits, reports = [], []

    class Channel:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def recv(self):
            return 'ready'

        def send(self, task):
            pytest.fail('shutdown must not start a late assignment')

    def request(url, data=None, **options):
        if data:
            reports.append(data)
            return dict(acknowledged=True, task_id='late')
        if len(waits) < 2:
            return {}
        supervisor.running = False
        return {'task_id': 'late'}

    monkeypatch.setattr(client, '_http_request', request)
    monkeypatch.setattr(supervisor.stop, 'wait', waits.append)
    supervisor._serve(NS(channel=Channel(), puller=puller, cancel_event=None, gate=AgentGate(mp.get_context('spawn'))))
    assert waits == [1, 2] and not supervisor.window.claims
    assert len(reports) == 1 and not reports[0]['result']['success']
    assert puller.current_task is None


def _same_load(root, patch, ahead, *, leader=None):
    if os.name == 'nt' and root.drive.endswith(':'):
        root = Path('\\\\?\\' + str(root))  # Nested trace names can exceed MAX_PATH.
    root.mkdir()
    profile, token = root / 'profile', root / 'token'
    profile.write_text('{}')
    token.write_text('fixture')
    patch.setenv('HARBORRL_HUB_ATTEMPT_MIRROR', str(root / 'mirror'))
    patch.setattr(sys, 'argv', ['puller', '--node-type', 'rollout', '--node-id', 'fixture', '--hub-url',
                  'http://fixture.invalid', '--token-file', str(token), '--profile', str(profile),
                  '--working-dir', str(root), '--task-path', 'fixture', '--gateway-host', 'fixture.invalid',
                  '--rollout-slots', '4', '--max-inflight-inference', '1', '--adaptive-rollout',
                  '--prepare-ahead', str(ahead), '--pull-wait-s', '0'])
    signals = {}
    patch.setattr(client, 'signal', NS(signal=signals.__setitem__, SIGINT=1, SIGTERM=2))
    hub = server.HubManager(hub_config={}, run_root=root / 'journal')
    tasks = [seed(hub, i) for i in range(6)]
    executed, grants, reports, intervals = [], [], [], []
    gateways, failures = {}, []
    # The in-process slots live until drain. Only lack of progress should trip
    # the supervisor heartbeat, even if the whole run takes many seconds.
    pulse = NS(value=time.monotonic())
    pairs = {}
    if leader is not None:
        # Only the overlap tests synchronize peers. Neither timed run waits on a peer.
        for stage, peer in [('tool', 1 - leader), ('verify', 2)]:
            barrier = threading.Barrier(2, timeout=client.TASK_PULL_TIMEOUT)
            pairs[leader, stage] = pairs[peer, 'prepare'] = barrier

    class NoSocket:
        def __init__(self, address, handler):
            self.handler = handler

    patch.setattr(server, 'ThreadingHTTPServer', NoSocket)
    handler = server.make_hub_server(hub).handler

    def wire(url, data=None, *, headers=None, token=None, **opts):
        if url.endswith('/status'):
            return hub.watch_rollout_task(token=token, **data)
        if url.endswith('/report/rollout_result'):
            ack = hub.report_rollout_result(**data)
            with hub.lock:
                reports.append(data['task_id'])
                pulse.value = time.monotonic()
                if len(reports) == len(tasks):
                    signals[1](1, None)
            return ack
        assert url.endswith('/pull/rollout_task/sync')
        request = handler.__new__(handler)
        request.path, request.headers = urlsplit(url).path, {**headers, 'X-Api-Key': token}
        response = []
        request.reply = lambda status, body: response.append((status, body))
        request.do_GET()
        assert response[0][0] in (200, 204)
        return response[0][1]

    patch.setattr(client, '_http_request', wire)

    def gateway_server(gateway, **kwargs):
        gateways[gateway.registry] = gateway
        return NS(server_address=('fixture', 1234), serve_forever=lambda: None, shutdown=lambda: None,
                  server_close=lambda: gateways.pop(gateway.registry))

    patch.setattr(executor, 'make_server', gateway_server)

    async def trial(identity, *, root, registry, agent_gate, **kwargs):
        executed.append(identity.attempt_id)
        index = int(identity.slot_id)
        gateway = gateways[registry]
        assert gateway.rollout_id == 7 and gateway.backend.gate is agent_gate

        async def phase(name, seconds):
            barrier = pairs.get((index, name))
            start = time.perf_counter()
            if barrier:
                # Both trials have entered. Neither can finish the phase until
                # both have checked the live gate and done the simulated work.
                await asyncio.to_thread(barrier.wait)
                assert bool(agent_gate.granted.value) == (name != 'prepare')
                assert bool(agent_gate.finished.value) == (name == 'verify')
                if name == 'tool':  # Verification has already yielded to the next agent.
                    assert not gateway.backend.permits.busy.value
            await asyncio.sleep(seconds)
            if barrier:
                await asyncio.to_thread(barrier.wait)
            pulse.value = time.monotonic()
            intervals.append((name, start, time.perf_counter()))

        await phase('prepare', .035)
        await asyncio.wait_for(agent_gate.acquire(), timeout=client.TASK_PULL_TIMEOUT)
        grants.append(index)
        assert agent_gate.granted.value and not agent_gate.finished.value
        auth = registry.register(identity, 'fixture')
        aid, message = gateway.generate(auth, dict(model='policy', max_tokens=64,
                                      messages=[dict(role='user', content='fixture')]))
        registry.delivery(aid, message['id'], 'sent')
        await phase('tool', .08)
        agent_gate.release()
        await phase('verify', .07)
        ir = dict(identity=identity.to_dict(), evidence_kind='synthetic')
        (root / 'trajectory.v2.json').write_text(json.dumps(ir))
        return ir

    patch.setattr(coordinator, '_run_attempt', trial)

    class Channel:
        task = None

        def __enter__(self):
            return self

        def __exit__(self, kind, error, tb):
            if error is not None:
                self.record(error)

        def record(self, error):
            # _dispatch and the CLI deliberately redact failures. Keep the
            # original traceback in the test process, outside the Hub report.
            failures.append((self.worker.config.node_id, (self.task or {}).get('task_id'), error))

        def send(self, task):
            self.task = task

        def recv(self):
            if self.task is None:
                return 'ready'
            try:
                return self.worker._run_task(self.task, cancel_event=self.cancel), None
            except BaseException as exc:
                self.record(exc)
                if isinstance(exc, Exception):
                    raise
                raise RuntimeError('fixture slot interrupted') from exc

    def slot(ctx, config, permits, prewarm):
        assert config.watch_cancel and isinstance(permits, MeasuredPermits)
        channel = Channel()
        channel.worker = client.RolloutPuller(config, inference_permits=permits)
        channel.worker.agent_gate = gate = AgentGate(ctx)
        channel.cancel = threading.Event()
        alive = threading.Event()
        alive.set()
        return NS(channel=channel, gate=gate, cancel_event=channel.cancel, puller=client.RolloutPuller(config),
                  process=NS(name=config.node_id, is_alive=alive.is_set, close=alive.clear), pulse=pulse, thread=None)

    def drain(supervisor):
        if supervisor.failed:
            for barrier in set(pairs.values()):
                barrier.abort()
            for slot in supervisor.workers:
                slot.cancel_event.set()
        for slot in supervisor.workers:
            if slot.thread is not None:
                slot.thread.join(5)
                assert not slot.thread.is_alive() and slot.puller.current_task is None
            slot.process.close()
        assert len(supervisor.workers) == 4 and supervisor.window.ceiling == 1
        assert all(s.channel.worker.inference_permits is supervisor.window.permits for s in supervisor.workers)
        assert not supervisor.window.claims and not supervisor.window.permits.busy.value
        assert not gateways

    patch.setattr(pipeline, '_Slot', slot)
    patch.setattr(pipeline.RolloutPipeline, '_drain', drain)
    started = time.perf_counter()
    try:
        client.main()
    except SystemExit as exit_error:
        if failures:
            worker, task_id, error = failures[0]
            frame = traceback.extract_tb(error.__traceback__)[-1]
            print(f'{worker} {task_id}: {type(error).__name__} at {Path(frame.filename).name}:{frame.lineno}',
                  file=sys.stderr)
            raise error from exit_error
        raise
    finally:
        hub.close()
    assert not failures and not gateways and all(t.status == 'completed' for t in tasks)
    assert not hub._outstanding and not hub._ready
    assert sorted(grants) == list(range(6))
    if leader is not None:
        assert grants[0] == leader
    assert sorted(reports) == sorted(t.task_id for t in tasks)
    assert sorted(executed) == sorted(f'{t.task_id}-{i}' for i, t in enumerate(tasks))

    def overlap(stage):
        return sum(max(0, min(b, d) - max(a, c)) for name, a, b in intervals if name == 'prepare'
                   for label, c, d in intervals if label == stage)

    return dict(ahead=ahead, attempts=len(executed), wall_sec=time.perf_counter() - started,
                prep_tool_sec=overlap('tool'), prep_verify_sec=overlap('verify'))


def test_same_load_cli_pipeline(tmp_path, monkeypatch):
    rows = []
    for ahead in (0, 1):
        with monkeypatch.context() as patch:
            rows.append(_same_load(tmp_path / str(ahead), patch, ahead))
    print(json.dumps(rows))
    assert rows[0]['prep_tool_sec'] == 0
    assert [row['attempts'] for row in rows] == [6, 6]


@pytest.mark.parametrize('leader', [0, 1], ids=['fifo', 'out-of-order'])
def test_same_load_phase_overlap(tmp_path, monkeypatch, leader):
    # A later lease can become ready first. Keep synchronization out of A/B timings.
    row = _same_load(tmp_path / 'overlap', monkeypatch, 1, leader=leader)
    assert row['prep_tool_sec'] > 0 and row['prep_verify_sec'] > 0


def test_same_load_slot_failure_keeps_origin(tmp_path, monkeypatch, capsys):
    from harborrl.deployment.hub_synthetic_backend import SyntheticServingBackend

    def fail_generation(self, converted, identity, response_id):
        raise LookupError('fixture generation failed')

    monkeypatch.setattr(SyntheticServingBackend, 'generate', fail_generation)
    with pytest.raises(LookupError, match='fixture generation failed') as caught:
        _same_load(tmp_path / 'fault', monkeypatch, 1, leader=1)
    assert caught.traceback[-1].name == 'fail_generation'
    assert isinstance(caught.value.__cause__, SystemExit) and caught.value.__cause__.code == 1
    assert 'fixture_1: LookupError at test_rollout_supply.py:' in capsys.readouterr().err
