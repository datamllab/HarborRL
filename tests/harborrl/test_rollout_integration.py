"""Linux CPU contract. Model, pool, remote trial, cleanup receipts and IR are fixtures."""
import json
import multiprocessing as mp
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_dynamic_sampling import generate, setup as setup
from test_hub_pipeline import _gateway_turn, cli as cli, loopback_hub as loopback_hub
from test_native_contracts import SAMPLING, make_ir
from test_shared_sandbox import _confirm, _deleted, _deploy, _task
from test_slime_v032_exporter import real_evidence, reidentify

from harborrl.backends.slime_v032 import hub_rollout_client, rollout_service_client
from harborrl.backends.slime_v032.dynamic_sampling import BUDGET_ENV
from harborrl.deployment import hub_client, hub_pipeline
from harborrl.deployment.hub_pipeline import _worker as run_worker
from harborrl.rollout.generations import generation_batch_id, generation_group_id
from harborrl.rollout.harbor_job.reconcile import cleanup_resolved
from harborrl.rollout.harbor_job.shared_sandbox import DIRECTORY
from harborrl.trajectories.native import RewardProfile, digest, publish, read_json

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux local sandbox leases')


def _cpu_worker(contended, fail, config, *args):
    """Keep the production executor, gateway, coordinator and admission decisions."""
    from harborrl.deployment.hub_synthetic_backend import SyntheticServingBackend
    from harborrl.gateway.sglang_backend import SGLangBackend
    from harborrl.rollout.harbor_job import coordinator
    from harborrl.rollout.harbor_job.shared_sandbox import SharedSandboxAdmission

    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1], get_vocab=lambda: {'x': 1})
    loader = SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
    sys.modules['transformers'] = SimpleNamespace(AutoTokenizer=loader)
    SGLangBackend.generate = SyntheticServingBackend.generate
    available = SharedSandboxAdmission._available

    def observe(self, binding, fd):
        admitted = available(self, binding, fd)
        if not admitted:
            contended.set()
        return admitted

    async def trial(identity, *, reservation, root, sandbox, registry, gateway_url, max_output_tokens, **kwargs):
        pool = Path(os.environ[DIRECTORY])
        lease = pool / (reservation['id'] + '.lease')
        record = read_json(lease)
        assert record == {**reservation, 'attempt_id': identity.attempt_id, 'root': str(root),
                          'runtime_digest': digest(sandbox)}
        assert sandbox == json.loads(os.environ['HARBORRL_NATIVE_SANDBOX'])
        assert reservation['image'] == 'alpha' and max_output_tokens == 64
        publish(root / 'runner/sandbox-ready.json', {'admission_id': reservation['id']})
        # With two live slots and startup complete, only the per-image limit
        # prevents the second worker from starting. Observe a real denial.
        assert contended.wait(15) and list(pool.glob('*.lease')) == [lease]
        try:
            _gateway_turn(gateway_url, registry.register(identity, 'trial'))
            registry.wait_delivered(identity.attempt_id, timeout=5)
            # Fail the last dispatched slot so no later pull can race shutdown.
            if fail and identity.task_digest == 'digest-12' and identity.slot_id == '1':
                raise ValueError('private trial details')
            slot = int(identity.slot_id)
            reward = 1 if identity.task_digest == 'digest-7' else slot
            # Use the exporter fixture for the IR shape, preserving every field
            # of the identity supplied by the actual worker, including sampling.
            ir = real_evidence(make_ir(root, identity.attempt_id, reward, nturns=slot + 1))
            reidentify(ir, **identity.to_dict())
            publish(root / 'trajectory.v2.json', ir)
            return ir
        finally:
            _deleted(root, record)
            _confirm(root)

    SharedSandboxAdmission._available = observe
    coordinator._run_attempt = trial
    run_worker(config, *args)


@pytest.mark.parametrize('mode', ['dynamic', 'default', 'worker-error'])
def test_hub_rollout_with_shared_sandbox(setup, cli, loopback_hub, monkeypatch, mode):
    cfg = _deploy(monkeypatch, cli.root, startup_concurrency=2)
    task = _task(cli.root / 'task')
    cli.argv.extend(['--rollout-slots', '2', '--max-inflight-inference', '1', '--prewarm-transformers'])
    monkeypatch.setenv('HARBORRL_HUB_URL', cli.argv[2])
    for name in ('TOKEN_FILE', 'TOKENIZER_DIGEST', 'TEMPLATE_DIGEST', 'MODEL_TAG', 'MAX_CONTEXT', 'INVALID_TOOL_JSON'):
        monkeypatch.delenv('HARBORRL_HUB_' + name, raising=False)
    monkeypatch.setenv('HARBORRL_HUB_TASK_PATH_MAP', f'task={task}')
    monkeypatch.setenv('HARBORRL_HUB_ROLLOUT_TIMEOUT_S', '45')
    monkeypatch.setenv('RUN_ID', 'cpu-run')
    monkeypatch.setenv('HARBORRL_NATIVE_GENERATION_POLICY', '{"max_attempts_per_rollout":9}')
    monkeypatch.setenv(BUDGET_ENV, '0' if mode == 'default' else '3')
    setup.args.rollout_max_response_len = 128
    probes = []

    def states(router):
        probes.append(len(loopback_hub.rollout_tasks))
        return [{'endpoint': 'engine', 'healthy': True, 'weight_version': '9'}]

    monkeypatch.setattr(rollout_service_client, 'fetch_pool_states', states)
    # Observe the actual parent-side HTTP response before it crosses the pipe.
    pulled = {}
    polling = threading.Event()
    pull = hub_client.RolloutPuller._pull_task

    def observe(puller):
        polling.set()
        envelope = pull(puller)
        if envelope:
            pulled[envelope['task_id']] = envelope
        return envelope

    monkeypatch.setattr(hub_client.RolloutPuller, '_pull_task', observe)
    monkeypatch.setattr(hub_pipeline, 'MAX_BACKOFF', .1)
    monkeypatch.setattr(hub_pipeline, 'INITIAL_BACKOFF', .05)
    contended = mp.get_context('spawn').Event()
    failure = mode == 'worker-error'
    monkeypatch.setattr(hub_pipeline, '_worker', partial(_cpu_worker, contended, failure))
    with ThreadPoolExecutor(max_workers=1) as executor:
        launcher = executor.submit(hub_client.main)
        try:
            assert polling.wait(20)
            if failure:
                with pytest.raises(hub_rollout_client.HubRolloutError, match=r'failed: rollout execution failed \(ValueError\)'):
                    generate(setup)
            else:
                output = generate(setup)
        finally:
            cli.stop()
        if failure:
            with pytest.raises(SystemExit) as error:
                launcher.result(timeout=30)
            assert error.value.code == 1
        else:
            launcher.result(timeout=30)

    pool = cli.root / 'pool'
    assert contended.is_set() and not list(pool.glob('*.lease'))
    assert read_json(pool / 'runtime.json') == {'runtime_digest': digest(cfg)}
    assert not list((cli.root / 'w').rglob('cleanup-required.json'))
    tasks = loopback_hub.rollout_tasks
    assert {t.worker_id for t in tasks.values()} == {'worker-slot-0', 'worker-slot-1'}
    assert tasks.keys() == pulled.keys()
    fixed = read_json(setup.journal / 'inputs.json')
    assert fixed['policy_version'] == '9' and fixed['inputs']['sampling'] == SAMPLING
    assert fixed['policy']['max_attempts_per_rollout'] == 9
    reports = [json.loads(line) for line in loopback_hub.reports_path.read_text().splitlines()]
    assert len(reports) == len(pulled) and {r['task_id'] for r in reports} == pulled.keys()
    for report in reports:
        envelope = pulled[report['task_id']]
        req = envelope['request']
        assert envelope['run_id'] == report['run_id'] == 'cpu-run'
        assert envelope['group_id'] == req['group_id'] == report['group_id']
        assert 'task_id' not in req and 'run_id' not in req and 'synthetic' not in req
        assert req['sandbox'] == cfg and req['task_path'] == str(task)
        assert req['sampling'] == SAMPLING and req['max_output_tokens'] == 64
        attempt_id = f"{report['task_id']}-{req['slot_id']}"
        attempt_root, = (cli.root / 'w').rglob(attempt_id)
        assert cleanup_resolved(attempt_root)
        generated, = (attempt_root / 'traces').glob('*/generated/*.json')
        turn = read_json(generated)['turn']
        assert turn['identity']['sampling_digest'] == digest(turn['sampling']) == digest(SAMPLING)
        assert turn['identity']['attempt_id'] == attempt_id
        if report['status'] == 'failed':
            assert failure and req['group_index'] == 12 and req['slot_id'] == '1'
            assert report['error'] == 'rollout execution failed (ValueError)'
            continue
        result = report['result']['result']
        assert Path(result['attempt_root']) == attempt_root
        ir = read_json(result['ir_path'])
        assert digest(ir) == result['ir_sha256']
        slot, index = req['slot_id'], req['group_index']
        group_id = generation_group_id(3, 0, index)
        assert turn['identity'] == ir['identity'] == {
            'run_id': envelope['run_id'], 'batch_id': generation_batch_id(3, 0), 'group_id': group_id,
            'slot_id': slot, 'attempt_id': attempt_id, 'trajectory_id': f'{group_id}-s{slot}',
            'task_digest': f'digest-{index}', 'policy_version': '9', 'sampling_digest': digest(SAMPLING),
            'reward_digest': RewardProfile().digest, 'harness_digest': digest({})}

    selected = setup.journal / 'selected.json'
    decisions = setup.journal / 'generation-0/dynamic-sampling.json'
    if mode == 'default':
        assert setup.source.calls == [2] and probes == [0, 0, 4]
        assert not decisions.exists() and 'dynamic_sampling_kept' not in output.metrics
        kept = [7, 3]
    else:
        # 2 + 3 candidates capped at floor(9 / 2). Only the deficit is dispatched.
        assert setup.source.calls == [4]
        assert [c['group_index'] for c in fixed['inputs']['candidates']] == [7, 3, 12, 1]
        assert [t.request['group_index'] for t in tasks.values()] == [7, 7, 3, 3, 12, 12]
        if failure:
            assert not selected.exists() and (setup.journal / 'generation-0/failed.json').exists()
            assert any(t.status == 'failed' for t in tasks.values())
            return
        assert probes == [0, 0, 4, 6]
        record = read_json(decisions)
        assert [d['kept'] for d in record['decisions']] == [False, True, True]
        assert record['metrics'].items() <= output.metrics.items()
        kept = [3, 12]
    assert all(t.status == 'completed' for t in tasks.values())
    receipt = read_json(selected)
    assert receipt['input_sha256'] == digest(fixed) and receipt['generation'] == 0
    assert [g[0]['group_id'] for g in receipt['identities']] == [generation_group_id(3, 0, i) for i in kept]
    groups = [[s.metadata['native_ir'] for s in group if s.metadata['native_turn'] == 0] for group in output.samples]
    assert receipt['result_sha256'] == digest(groups)
    assert receipt['identities'] == [[ir['identity'] for ir in group] for group in groups]
    assert [len(g) for g in output.samples] == [3, 3]
    assert all(s.weight_versions == ['9'] for g in output.samples for s in g)
