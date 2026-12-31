"""CPU only. Keep the CLI, Hub, spawned processes, executor and HTTP gateways real."""
import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from harborrl.deployment import hub_client as client
from harborrl.deployment import hub_pipeline as pipeline
from harborrl.deployment.hub_pipeline import _worker as run_worker
from harborrl.deployment.hub_server import HubManager, make_hub_server
from harborrl.gateway.messages import ProtocolError, convert


def _gateway_turn(gateway_url, credential):
    payload = {'model': 'policy', 'max_tokens': 64,
               'messages': [{'role': 'user', 'content': 'test'}]}
    req = Request(gateway_url + '/v1/messages', data=json.dumps(payload).encode(),
                  headers={'X-Api-Key': credential, 'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({})).open(req, timeout=25) as response:
        assert json.load(response)['role'] == 'assistant'


def _instrumented_worker(sync, config, *args):
    """Install only CPU doubles in the spawned interpreter, before prewarm."""
    from harborrl.deployment.hub_synthetic_backend import SyntheticServingBackend
    from harborrl.rollout.harbor_job import coordinator

    assert not config.token and 'example-secret' not in sys.argv
    assert config.gateway_url == 'http://127.0.0.1' and config.source_dir == 'source'
    sys.modules['transformers'] = SimpleNamespace(AutoTokenizer=object)
    generate = SyntheticServingBackend.generate

    def measured(self, converted, identity, response_id):
        with sync.active.get_lock():
            sync.active.value += 1
            sync.peak.value = max(sync.peak.value, sync.active.value)
            if sync.active.value >= sync.cap:
                sync.full.set()
            if sync.active.value > sync.cap:
                sync.excess.set()
        try:
            assert sync.full.wait(15)
            # All first-wave requests have entered their respective gateways.
            # Keep permits occupied so an unbounded backend cannot pass by luck.
            if int(identity.slot_id) < sync.slots:
                sync.excess.wait(0.25)
            if sync.mode == 'backend_error' and identity.slot_id == '0':
                raise ValueError('synthetic rejection')
            return generate(self, converted, identity, response_id)
        finally:
            with sync.active.get_lock():
                sync.active.value -= 1

    async def attempt(identity, *, registry, root, gateway_url, runner_python, task_path, **kwargs):
        assert task_path == 'example-task' and runner_python == 'example-python'
        assert 'HARBORRL_SANDBOX_ADMISSION_DIR' not in os.environ
        assert kwargs['sandbox'] is None and 'admission' not in kwargs
        assert identity.policy_version == 'locked' and identity.batch_id == 'batch-a'
        slot = int(identity.slot_id)
        if sync.mode == 'tree':
            child = subprocess.Popen([sys.executable, '-c',
                'import fcntl, signal, sys\nf = open(sys.argv[1], "w")\n'
                'fcntl.flock(f, fcntl.LOCK_EX)\nprint("ready", flush=True)\nsignal.pause()',
                str(Path(sync.shared) / 'runner')], stdout=subprocess.PIPE)
            assert child.stdout.readline() == b'ready\n'
            os._exit(17)
        if sync.mode in ('exception', 'death', 'cancel', 'backend_error'):
            sync.barrier.wait(15)
            if sync.mode == 'cancel':
                sync.cancel.set()
                assert sync.draining.wait(15)
            elif slot == 0:
                if sync.mode == 'death':
                    os._exit(17)
                if sync.mode == 'exception':
                    raise ValueError('do not forward this exception')
            else:
                assert sync.draining.wait(15)
        root.mkdir(parents=True)
        credential = registry.register(identity, 'trial')
        if sync.mode == 'overlap' and slot < sync.slots:
            begin = registry.begin

            def enter(token):
                state = begin(token)
                sync.barrier.wait(15)
                return state

            registry.begin = enter
        _gateway_turn(gateway_url, credential)
        if sync.mode == 'overlap':
            if slot == sync.slots:
                # Only slot 1 can finish and refill. All other attempts hold
                # their tool/verifier phase until this NEW generation succeeds.
                sync.refilled.set()
            elif slot != 1:
                assert sync.refilled.wait(15)
        ir = {'identity': identity.to_dict(), 'pid': os.getpid(), 'gateway': gateway_url}
        (root / 'trajectory.v2.json').write_text(json.dumps(ir))
        return ir

    coordinator.run_attempt = attempt
    SyntheticServingBackend.generate = measured
    run_worker(config, *args)


@pytest.fixture
def cli(monkeypatch, tmp_path_factory):
    root = tmp_path_factory.mktemp('p')
    if os.name == 'nt' and root.drive.endswith(':'):
        # Nested trace digests and request IDs can exceed MAX_PATH on Windows.
        root = Path('\\\\?\\' + str(root))
    token, profile = root / 'token', root / 'profile'
    token.write_text('example-secret')
    profile.write_text('{}')
    monkeypatch.setenv('HARBORRL_HUB_ATTEMPT_MIRROR', str(root / 'm'))
    monkeypatch.setenv('HARBORRL_PROFILING', '{"mode":"off"}')
    monkeypatch.setattr(client, 'urlopen', build_opener(ProxyHandler({})).open)
    handlers = {}
    monkeypatch.setattr(client, 'signal', SimpleNamespace(signal=handlers.__setitem__,
                        SIGINT=signal.SIGINT, SIGTERM=signal.SIGTERM))
    argv = ['hub-client', '--hub-url', 'http://127.0.0.1', '--node-id', 'worker',
            '--node-type', 'rollout', '--token-file', str(token), '--profile', str(profile),
            '--working-dir', str(root / 'w'), '--log-dir', str(root / 'l'),
            '--gateway-host', '127.0.0.1', '--gateway-url', 'http://127.0.0.1',
            '--source-dir', 'source', '--runner-python', 'example-python', '--task-path', 'example-task']
    monkeypatch.setattr(sys, 'argv', argv)
    return SimpleNamespace(root=root, argv=argv, stop=lambda: handlers[signal.SIGINT](signal.SIGINT, None))


@pytest.fixture
def loopback_hub(cli):
    hub = HubManager(hub_config={}, run_root=cli.root / 'hub')
    server = make_hub_server(hub, host='127.0.0.1')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    cli.argv[2] += f':{server.server_port}'
    try:
        yield hub
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)
        hub.close()


@pytest.fixture
def launch(cli, loopback_hub, monkeypatch):
    hub = loopback_hub
    shared = cli.root / 'shared'
    shared.mkdir()
    # This fixture exercises transport only. A configured directory opts the
    # worker into shared admission even for requests without a sandbox.
    monkeypatch.delenv('HARBORRL_SANDBOX_ADMISSION_DIR', raising=False)
    monkeypatch.delenv('HARBORRL_NATIVE_SANDBOX', raising=False)
    ctx = mp.get_context('spawn')

    def run(mode, slots=2, cap=1):
        sync = SimpleNamespace(mode=mode, shared=str(shared), slots=slots, cap=cap,
            active=ctx.Value('i'), peak=ctx.Value('i'), barrier=ctx.Barrier(slots),
            excess=ctx.Event(), full=ctx.Event(), refilled=ctx.Event(),
            cancel=ctx.Event(), draining=ctx.Event())
        cli.argv.extend(['--rollout-slots', str(slots), '--max-inflight-inference', str(cap),
                         '--prewarm-transformers'])
        monkeypatch.setattr(pipeline, '_worker', partial(_instrumented_worker, sync))
        count = 1 if mode in ('tree', 'admission', 'late') else slots + 1
        tasks = []
        for index in range(count):
            request = dict(slot_id=str(index), rollout_id='r', group_id='g', policy_version='locked',
                           batch_id='batch-a', task_digest='test-digest', synthetic=True,
                           max_output_tokens=64,
                           rollout_slots=8, max_inflight_inference=99, inference_permits=99,
                           sandbox_admission_dir=str(shared), inference_dir=str(cli.root / 'untrusted'))
            if mode == 'admission':
                request['sandbox'] = {'test': True}
            task_id = hub.submit_rollout_task('run', request)['task_id']
            task = hub.rollout_tasks[task_id]
            task.created_at = index
            tasks.append(task)

        if mode == 'late':
            pull = hub.pull_rollout_task

            def cancel_during_pull(worker_id, **options):
                lease = pull(worker_id, **options)
                if lease:
                    cli.stop()
                return lease

            monkeypatch.setattr(hub, 'pull_rollout_task', cancel_during_pull)
        original = hub.report_rollout_result
        reported = []

        def report(worker_id, task_id, result):
            ack = original(worker_id, task_id, result)
            with hub.lock:
                reported.append(task_id)
                if len(reported) == count:
                    cli.stop()
                if mode == 'overlap' and len(reported) == 1:
                    # The real Hub has committed. Losing this ACK must not
                    # cause a second submission to the non-idempotent journal.
                    return {}
            return ack

        monkeypatch.setattr(hub, 'report_rollout_result', report)
        drain = pipeline.RolloutPipeline._drain

        def draining(self):
            sync.draining.set()
            drain(self)
            assert all(slot.puller.current_task is None and not slot.thread.is_alive()
                       for slot in self.workers if slot.thread)

        monkeypatch.setattr(pipeline.RolloutPipeline, '_drain', draining)
        if mode == 'cancel':
            def interrupt():
                if sync.cancel.wait(25):
                    cli.stop()
            threading.Thread(target=interrupt, daemon=True).start()
        before = set(mp.active_children())
        if mode in ('overlap', 'cancel', 'late'):
            client.main()
        else:
            with pytest.raises(SystemExit) as exc:
                client.main()
            assert exc.value.code == 1
        assert not set(mp.active_children()) - before
        assert len(set(reported)) == len(reported)
        assert not (cli.root / 'untrusted').exists()
        return sync, tasks

    return run


@pytest.mark.parametrize('slots,cap', [(2, 1), (4, 2), (8, 2)])
def test_real_gateway_cap_and_immediate_refill(cli, launch, slots, cap):
    sync, tasks = launch('overlap', slots, cap)
    assert sync.refilled.is_set() and not sync.excess.is_set()
    assert sync.active.value == 0 and sync.peak.value == cap
    assert all(task.status == 'completed' for task in tasks)
    assert {t.worker_id for t in tasks[:-1]} == {f'worker-slot-{i}' for i in range(slots)}
    assert tasks[-1].worker_id == tasks[1].worker_id
    results = [t.result['result'] for t in tasks]
    irs = [json.loads(Path(r['ir_path']).read_text()) for r in results]
    assert len({Path(r['attempt_root']).parents[1] for r in results}) == slots
    assert len({ir['gateway'] for ir in irs[:-1]}) == slots
    assert len({ir['pid'] for ir in irs}) == slots and irs[-1]['pid'] == irs[1]['pid']
    assert [ir['identity']['slot_id'] for ir in irs] == list(map(str, range(slots + 1)))
    logs = list((cli.root / 'l').rglob('rollout.log'))
    assert len(logs) == slots
    for log in logs:
        text = log.read_text(encoding='utf-8')
        assert text.count('prewarm_transformers') == 1 and 'status=ok' in text
        assert 'example-secret' not in text


def test_cancel_during_pull_reports_late_assignment(launch, cli):
    _, tasks = launch('late')
    assert tasks[0].status == 'failed' and 'cancelled' in tasks[0].error
    assert not (cli.root / 'w').exists()


@pytest.mark.parametrize('mode', ['exception', 'death', 'cancel', 'backend_error'])
def test_stop_refill_and_settle_leases(launch, mode):
    _, tasks = launch(mode)
    assert tasks[-1].status == 'queued' and tasks[-1].worker_id is None
    assert tasks[1].status == 'completed'
    assert tasks[0].status == ('completed' if mode == 'cancel' else 'failed')
    assert 'do not forward' not in str(tasks[0].error)


@pytest.mark.parametrize('value', [None, '', 'relative'])
def test_native_sandbox_needs_trusted_shared_directory(launch, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv('HARBORRL_SANDBOX_ADMISSION_DIR', value)
    _, tasks = launch('admission')
    assert tasks[0].status == 'failed' and 'HARBORRL_SANDBOX_ADMISSION_DIR' in tasks[0].error


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux process group teardown')
def test_orphaned_runner_releases_lock(launch):
    import fcntl
    sync, tasks = launch('tree')
    assert tasks[0].status == 'failed'
    with (Path(sync.shared) / 'runner').open() as runner:
        fcntl.flock(runner, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize('stuck', [False, True])
def test_drain_confirms_orphan_exit_after_leader_join(monkeypatch, tmp_path, capsys, stuck):
    # Simulate a reaped leader (41), its runner (42), and an unrelated process
    # that has already reused the other slot's PID (51). Never signal real PIDs.
    signals, closed = [], []
    clock = SimpleNamespace(now=0.0)
    runner = tmp_path / '42'
    runner.mkdir()
    (tmp_path / '51').mkdir()

    def state(status):
        (runner / 'stat').write_bytes(b'42 (runner ) x) ' + status + b' 1 41 41 ' + b'0 ' * 13 + b'1')

    def advance(seconds):
        clock.now += seconds
        if not stuck:
            state(b'Z')  # init has not reaped it, so signal zero still succeeds

    def group(pid):
        if pid == 41:
            raise ProcessLookupError
        return 41 if pid == 42 else 51

    state(b'S')
    monkeypatch.setattr(pipeline, 'os', SimpleNamespace(name='posix', getpgid=group,
                        killpg=lambda pid, sig: signals.append((pid, sig))))
    monkeypatch.setattr(pipeline, 'signal', SimpleNamespace(SIGKILL=9))
    monkeypatch.setattr(pipeline, 'sys', SimpleNamespace(platform='linux', stderr=sys.stderr))
    monkeypatch.setattr(pipeline, 'Path', lambda _: tmp_path)
    monkeypatch.setattr(pipeline, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=advance))
    supervisor = pipeline.RolloutPipeline(None, slots=2, max_inference=1, prewarm=False)
    for pid in (41, 51):
        slot = pipeline._Slot.__new__(pipeline._Slot)
        slot.process = SimpleNamespace(pid=pid, name=str(pid), join=lambda timeout: None,
                                       is_alive=lambda: False, close=partial(closed.append, pid))
        slot.job = slot.thread = None
        slot.channel = SimpleNamespace(close=lambda: None)
        supervisor.workers.append(slot)
    supervisor._drain()
    assert closed == [41, 51]
    assert [(pid, sig) for pid, sig in signals if sig] == [(41, 9)]
    assert signals.count((41, 0)) >= 2
    assert supervisor.failed is stuck
    if stuck:
        assert clock.now == pytest.approx(pipeline.CLEANUP_SECONDS)
        assert 'process group 41 exit unconfirmed' in capsys.readouterr().err
    else:
        assert 0 < clock.now < pipeline.CLEANUP_SECONDS


def test_legacy_cli_is_in_process(cli, monkeypatch):
    def start(puller):
        assert puller.config.node_id == 'worker' and puller.inference_permits is None
        assert puller.config.working_dir == str(cli.root / 'w') and not puller.prewarm_transformers
    monkeypatch.setattr(client.RolloutPuller, 'start', start)
    monkeypatch.setattr(pipeline.RolloutPipeline, 'start', lambda _: pytest.fail('unexpected pipeline'))
    client.main()


@pytest.mark.parametrize('option,value', [('--rollout-slots', '0'), ('--rollout-slots', '3'),
    ('--max-inflight-inference', '0'), ('--max-inflight-inference', '-1'),
    ('--max-inflight-inference', '1.5'), ('--max-inflight-inference', '32768')])
def test_bad_options(cli, option, value):
    cli.argv.extend([option, value])
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2


@pytest.mark.parametrize('invalid', ['gpu', 'profile'])
def test_pipeline_needs_rollout_profile(cli, invalid):
    if invalid == 'gpu':
        cli.argv[cli.argv.index('rollout')] = 'gpu'
    else:
        index = cli.argv.index('--profile')
        del cli.argv[index:index + 2]
    cli.argv.extend(['--rollout-slots', '2'])
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2


@pytest.mark.parametrize('field', ['rollout_slots', 'max_inflight_inference', 'inference_dir'])
def test_model_cannot_set_pipeline_options(field):
    with pytest.raises(ProtocolError, match='unsupported fields'):
        convert({'model': 'policy', 'max_tokens': 1, 'messages': [{'role': 'user', 'content': 'test'}],
                 field: 'untrusted'}, model='policy')
