"""CPU checks for pinned Harbor wait boundaries and v1 journal replay."""
import asyncio
import io
import json
import os
import tarfile
from types import SimpleNamespace

import pytest

from harborrl.profiling import flush, scope
from harborrl.profiling.aggregate import Aggregator
from harborrl.profiling.events import READABLE_SCHEMAS
from harborrl.rollout.harbor_job.runner import HandoffTiming, observe_trial


def journal(root):
    flush()
    return [json.loads(line) for path in (root / 'profile/events').glob('*.jsonl')
            for line in path.read_text(encoding='utf-8').splitlines()]


@pytest.mark.parametrize('cancel', [False, True])
def test_verifier_and_trial_awaits_are_paired(tmp_path, cancel):
    pytest.importorskip('harbor.verifier.verifier')
    from harbor.models.task.config import TaskOS
    from harbor.models.task.paths import TaskPaths
    from harbor.models.trial.paths import TrialPaths
    from harborrl.rollout.harbor_job.runner_verifier import ObservedVerifier

    calls = []
    paths = TrialPaths(tmp_path / 'trial')
    paths.verifier_dir.mkdir(parents=True)
    task = SimpleNamespace(paths=TaskPaths(tmp_path / 'task'),
                           config=SimpleNamespace(verifier=SimpleNamespace(env={})))
    task.paths.tests_dir.mkdir(parents=True)
    (task.paths.tests_dir / 'test.sh').write_text('exit 0')

    class Environment:
        os = TaskOS.LINUX
        capabilities = SimpleNamespace(mounted=False)

        async def exec(self, **kwargs):
            if 'env' in kwargs:
                calls.append('execute')
                if cancel:
                    raise asyncio.CancelledError

        async def upload_dir(self, **kwargs):
            calls.append('upload')

        async def download_dir(self, **kwargs):
            calls.append('download')
            paths.reward_text_path.write_text('0.5')

        async def stop(self, delete):
            calls.append(('stop', delete))

    async def operation():
        return 17

    env = Environment()
    trial = SimpleNamespace(agent_environment=env, _setup_agent_environment=operation,
                            _sync_agent_output=operation, _upload_role_logs=operation,
                            _collect_artifacts_phased=operation)
    observe_trial(trial)
    verifier = ObservedVerifier(task=task, trial_paths=paths, environment=env)

    async def run():
        assert await trial._setup_agent_environment() == 17
        with HandoffTiming() as handoff:
            handoff.event('agent-end')
            await trial._sync_agent_output()
            await trial._upload_role_logs()
            await trial._collect_artifacts_phased()
            handoff.event('verification-start')
        try:
            assert (await verifier.verify()).rewards == {'reward': .5}
        finally:
            await env.stop(delete=True)

    with scope(root=tmp_path, settings={'mode': 'metrics'}, role='runner', identity={'attempt_id': 'a', 'batch_id': 'rollout-1'}):
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(run())
        else:
            asyncio.run(run())
    assert verifier.environment is env
    assert calls == ['upload', 'execute', *([] if cancel else ['download']), ('stop', True)]
    rows = journal(tmp_path)
    assert all(e['context']['attempt_id'] == 'a' and e['process']['role'] == 'runner' for e in rows)
    begins = {e['span_id']: e for e in rows if e['state'] == 'begin'}
    ends = [e for e in rows if e['state'] in ('end', 'error')]
    assert len(rows) == len(begins) * 2 and {e['span_id'] for e in ends} == begins.keys()
    verifier_events = [(e['stage'].split('.')[-1], e['state']) for e in rows
                       if e['stage'].startswith('harbor.verifier.')]
    assert verifier_events == [('prepare', 'begin'), ('prepare', 'end'), ('test_execution', 'begin'),
                               ('test_execution', 'error' if cancel else 'end'),
                               *([] if cancel else [('result_collection', 'begin'), ('result_collection', 'end')])]
    stages = Aggregator(tmp_path).scan()['rollouts'][0]['stages']
    for e in ends:
        assert stages[e['stage']]['count'] == 1
    handoff_id, = [key for key, e in begins.items() if e['stage'] == 'harbor.agent_to_verification']
    assert {e['stage'] for e in ends if e['parent_span_id'] == handoff_id} == {
        'harbor.agent_output.sync', 'harbor.agent_logs.upload', 'harbor.cleanup.artifact_recovery'}


@pytest.fixture(params=['synthetic', 'archived'])
def runner_archive(request, tmp_path):
    if request.param == 'archived':
        path = os.environ.get('HARBORRL_HELDOUT_PROFILE')
        if not path:
            pytest.skip('set HARBORRL_HELDOUT_PROFILE for the optional archive replay')
        return path

    path = tmp_path / 'legacy-profile.tar.gz'
    with tarfile.open(path, 'w:gz') as archive:
        for index in range(2):
            rows = [{'schema_version': 'harborrl-profile-event-v1', 'stage': 'harbor.lifecycle',
                     'context': {'rollout_id': 0, 'attempt_id': str(index)},
                     'attributes': {'event': event}, 'monotonic_time': stamp}
                    for event, stamp in [('agent_end', 10), ('verification_start', 12 + index)]]
            data = ''.join(json.dumps(row) + '\n' for row in rows).encode()
            member = tarfile.TarInfo(f'profile/events/runner-{index}.jsonl')
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return path


def test_replay_heldout_runner_hooks(tmp_path, monkeypatch, runner_archive):
    from harborrl.profiling import events

    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(events, 'time', SimpleNamespace(perf_counter=lambda: clock.now,
                                                       time=lambda: 1_700_000_000 + clock.now))
    expected = []
    with tarfile.open(runner_archive, 'r:gz') as profile:
        for member in profile:
            if '/events/runner-' not in member.name or not member.name.endswith('.jsonl'):
                continue
            started = None
            with HandoffTiming() as handoff:
                for row in map(json.loads, profile.extractfile(member)):
                    if row['stage'] != 'harbor.lifecycle':
                        continue
                    assert row['schema_version'] in READABLE_SCHEMAS
                    clock.now = row['monotonic_time']
                    name = row['attributes']['event']
                    if name == 'agent_end':
                        started = clock.now
                    elif name == 'verification_start' and started is not None:
                        expected.append(clock.now - started)
                    # Keep the attempt's scope open across its hook pair (as in the runner).
                    if name == 'agent_end':
                        handoff.enter_context(scope(root=tmp_path, settings={'mode': 'metrics'}, role='runner', identity=row['context']))
                    handoff.event(name.replace('_', '-'))
    rows = journal(tmp_path)
    ended = [row for row in rows if row['state'] == 'end']
    assert expected and len(expected) == len(ended)
    assert len({row['context']['attempt_id'] for row in ended}) == len(ended)
    summary = Aggregator(tmp_path).scan()
    assert summary['invalid_events'] == summary['dropped_events'] == 0
    durations = [rollout['stages']['harbor.agent_to_verification'] for rollout in summary['rollouts']]
    total = sum(d['sum'] for d in durations)
    assert sum(d['count'] for d in durations) == len(expected)
    assert total == pytest.approx(sum(expected))
    print(f'runner handoff: {len(expected)} attempts, {total:.3f} worker-s')
