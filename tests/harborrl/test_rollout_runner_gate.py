"""Exercise the actual coordinator and Runner protocol against an in-memory Trial."""
import asyncio
import json
import sys
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from harborrl.gateway.trace import TraceRegistry
from harborrl.rollout.harbor_job import coordinator, runner
from harborrl.trajectories.native import Identity, RewardProfile, digest, publish


class Event(Enum):
    ENVIRONMENT_START = 'environment-start'
    AGENT_START = 'agent-start'
    AGENT_END = 'agent-end'
    VERIFICATION_START = 'verification-start'


@pytest.mark.parametrize('cancel', [True, False])
def test_runner_waits_after_preparation_and_drains_on_cancel(tmp_path, monkeypatch, cancel):
    monkeypatch.setenv('HARBORRL_PROFILING', '{"mode":"off"}')
    monkeypatch.delenv('HARBORRL_SANDBOX_RESERVATION', raising=False)
    monkeypatch.setattr(runner, 'probe', lambda: None)
    monkeypatch.setattr(runner, 'NATIVE_TASK_PROVIDER', NS(adapter=NS(inspect=lambda path, **kw:
                        dict(status='NEEDS_PROBE', path=path, resources={}))))
    phases = []

    class Trial:
        id = 'trial'
        result = NS(exception_info=NS(exception_type='FixtureFailure'))

        @classmethod
        async def create(cls, cfg):
            assert cfg['verifier']['disable'] is False and cfg['environment']['delete'] is True
            trial = cls()
            path = Path(cfg['trials_dir']) / 'trial'
            trial.paths = NS(trial_dir=path, result_path=path / 'result.json')
            return trial

        def add_hook(self, event, hook):
            self.hook = hook

        async def run(self):
            try:
                for event in Event:
                    await self.hook(NS(event=event, timestamp=datetime.now(timezone.utc), trial_id=self.id))
                    phases.append(event.value)
                publish(self.paths.result_path, {'exception_info': {'exception_type': 'FixtureFailure'}})
                return self.result
            finally:
                phases.append('cleanup')

    monkeypatch.setitem(sys.modules, 'harbor.models.trial.config', NS(TrialConfig=NS(model_validate=lambda v: v)))
    monkeypatch.setitem(sys.modules, 'harbor.trial.trial', NS(Trial=Trial))
    monkeypatch.setitem(sys.modules, 'harbor.trial.hooks', NS(TrialEvent=Event))

    async def exercise():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, 'add_signal_handler', lambda *_: None)
        monkeypatch.setattr(loop, 'remove_signal_handler', lambda *_: None)
        channel = asyncio.Queue()
        stdout = asyncio.StreamReader()
        waiting, grant = asyncio.Event(), asyncio.Event()
        commands = []

        class Gate:
            async def acquire(self):
                waiting.set()
                await grant.wait()

            def release(self):
                phases.append('released')

        async def process(*args, **kwargs):
            def write(data):
                value = json.loads(data)
                commands.append(value.get('command', 'request'))
                channel.put_nowait(value)

            def emit(value):
                stdout.feed_data(json.dumps(value).encode() + b'\n')

            async def main():
                try:
                    await runner.execute(await channel.get(), emit, channel.get)
                finally:
                    stdout.feed_eof()
                    proc.returncode = 0

            async def wait():
                await child
                return proc.returncode

            proc = NS(stdin=NS(write=write, drain=lambda: asyncio.sleep(0)), stdout=stdout,
                      returncode=None, wait=wait)
            child = asyncio.create_task(main())
            return proc

        monkeypatch.setattr(coordinator.asyncio, 'create_subprocess_exec', process)
        profile = dict(cli_version='1.2.3', model='policy', max_turns=1, setup_timeout_sec=1,
                       agent_timeout_sec=1, verifier_timeout_sec=1)
        rewards = RewardProfile()
        identity = Identity('run', 'rollout-7', 'group', '0', 'attempt', 'trajectory', 'task',
                            'v1', digest(profile), rewards.digest, 'sampling')
        attempt = asyncio.create_task(coordinator.run_attempt(identity, task_path=tmp_path, profile=profile,
            gateway_url='http://fixture.invalid', runner_python='unused', root=tmp_path / 'out',
            registry=TraceRegistry(tmp_path / 'trace'), reward_profile=rewards, agent_gate=Gate(), timeout=5))
        await asyncio.wait_for(waiting.wait(), 3)
        assert phases == ['environment-start'] and commands == ['request', 'run']
        if cancel:
            attempt.cancel()
            with pytest.raises(asyncio.CancelledError):
                await attempt
            assert commands[-1] == 'cancel' and phases == ['environment-start', 'cleanup']
        else:
            grant.set()
            with pytest.raises(RuntimeError, match='FixtureFailure'):
                await attempt
            assert commands == ['request', 'run', 'agent']
            assert phases.count('agent-start') == phases.count('released') == phases.count('cleanup') == 1
            assert 'verification-start' in phases

    asyncio.run(exercise())
