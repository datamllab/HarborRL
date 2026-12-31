"""Isolated Python >=3.12 worker using pinned Harbor public Trial API.

stdin: submit request, then {"command":"run"}, optionally {"command":"cancel"}.
stdout: JSON prepared/events/terminal only. No credentials in emitted records.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import json
import os
import signal
import sys
from pathlib import Path

from harborrl.math_registry import CLAUDE_CODE_HARNESS, NATIVE_TASK_PROVIDER
from harborrl.rollout.harbor_job.bindings import environment_timeouts
from harborrl.trajectories.native import Identity, digest, publish
from harborrl.profiling import Span, emit_event, flush, scope
from harborrl.profiling.events import writer
from harborrl.profiling.harbor import TrialTimings


class HandoffTiming(contextlib.ExitStack):
    def event(self, name):
        if name == 'agent-end':
            self.enter_context(Span('harbor.agent_to_verification'))
        elif name == 'verification-start':
            self.close()
        elif name in ('cancel', 'end'):
            self.__exit__(RuntimeError, RuntimeError('verification did not start'), None)


def observe_trial(trial):
    """Time the pinned single-step Trial's actual awaits, including recovery calls."""
    from harborrl.profiling import profiled

    for owner, method, stage in (
        (trial, '_setup_agent_environment', 'harbor.environment.prepare'),
        (trial, '_sync_agent_output', 'harbor.agent_output.sync'),
        (trial, '_upload_role_logs', 'harbor.agent_logs.upload'),
        (trial, '_collect_artifacts_phased', 'harbor.cleanup.artifact_recovery'),
        (trial.agent_environment, 'stop', 'harbor.cleanup.environment_stop'),
    ):
        setattr(owner, method, profiled(stage)(getattr(owner, method)))


def probe():
    if sys.version_info < (3, 12):
        raise RuntimeError("native Harbor Runner requires Python >=3.12")
    version = importlib.metadata.version("harbor")
    if version != "0.23.0":
        raise RuntimeError("native Runner requires Harbor 0.23.0")
    from harbor.agents.installed.claude_code import ClaudeCodeOptions
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial
    return {"harbor_version": version, "python": sys.version.split()[0],
            "claude_options": sorted(ClaudeCodeOptions.model_fields),
            "trial_factory": callable(Trial.create), "trial_config_fields": sorted(TrialConfig.model_fields)}


async def execute(request, emit, read_command):
    profiling = request.get('profiling', {})
    with scope(root=profiling.get('root'), settings=profiling.get('settings'), role='runner',
               identity=request['identity'], rollout_id=profiling.get('rollout_id')), Span('rollout.runner'):
        try:
            return await _execute(request, emit, read_command)
        finally:
            flush()


def runner_agent(request, agent_gateway, sandbox):
    agent = CLAUDE_CODE_HARNESS.adapter.agent_config(
        request['profile'], agent_gateway, request['credential'], request['max_output_tokens'])
    if sandbox is not None and sandbox['installation']:
        agent['import_path'] = 'harborrl.harnesses.offline_claude:OfflineClaudeCode'
        agent['kwargs']['installation'] = sandbox['installation']
    return agent


async def _execute(request, emit, read_command):
    probe()
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.hooks import TrialEvent
    from harbor.trial.trial import Trial

    identity = Identity(**request["identity"])
    if digest(request["profile"]) != identity.harness_digest:
        raise ValueError("harness profile differs from attempt manifest")
    inspection = NATIVE_TASK_PROVIDER.adapter.inspect(
        request["task_path"], expected_digest=identity.task_digest
    )
    if inspection["status"] != "NEEDS_PROBE":
        raise ValueError("native task preflight failed: " + ",".join(inspection["reasons"]))
    root = Path(request["output"]).resolve()
    # Never let a restarted process overwrite another attempt's Harbor result.
    root.mkdir(parents=True, exist_ok=False)
    publish(root / "manifest.json", {"identity": identity.to_dict(), "task": inspection,
                                     "profile": request["profile"], "gateway_url": request["gateway_url"]})
    sandbox = request.get('sandbox')
    reservation = json.loads(os.environ.pop('HARBORRL_SANDBOX_RESERVATION', 'null'))
    admission = {} if reservation is None else {'admission_id': reservation['id']}
    if sandbox is not None:
        publish(root / 'sandbox-lifecycle.json', {
            'state': 'pending', 'sandbox_id': None, 'runtime_digest': digest(sandbox), **admission})
    agent_gateway = request['gateway_url']
    if sandbox is not None:
        from harborrl.rollout.harbor_job.sandbox_config import environment_class
        agent_gateway = environment_class(sandbox).agent_gateway(sandbox, agent_gateway)
    environment = {'type': 'docker', 'delete': True}
    if sandbox is not None:
        from harborrl.rollout.harbor_job.sandbox_config import task_binding
        if digest(sandbox) != request.get('runtime_digest'):
            raise ValueError('sandbox runtime lock mismatch')
        if sandbox['installation'] and sandbox['installation']['version'] != request['profile']['cli_version']:
            raise ValueError('offline harness version mismatch')
        publish(root / 'runtime.json', {'config': sandbox, 'digest': digest(sandbox)})
        binding = task_binding(sandbox, request['task_path'])
        if reservation is not None and binding['image'] != reservation['image']:
            raise ValueError('task binding changed after sandbox admission')
        environment = {'type': 'opensandbox', 'delete': True,
                       'import_path': sandbox['adapter'],
                       'kwargs': {'sandbox_config': sandbox, 'binding': binding, **admission,
                                  'evidence_dir': str(root),
                                  'gateway_url': request['gateway_url'],
                                  'startup_dir': None if admission else str(root.parents[2] / '.sandbox-startup')}}
    observing = writer() is not None
    verifier = {"disable": False, "override_timeout_sec": request["profile"]["verifier_timeout_sec"]}
    if observing:
        verifier['import_path'] = 'harborrl.rollout.harbor_job.runner_verifier:ObservedVerifier'
    config = TrialConfig.model_validate({
        "task": {"path": inspection["path"]},
        "trial_name": digest(identity.to_dict()), "trials_dir": str(root / "harbor"),
        "agent": runner_agent(request, agent_gateway, sandbox),
        "environment": environment,
        **environment_timeouts(request['profile'], inspection['resources']),
        "verifier": verifier})
    trial = await Trial.create(config)
    trial_id = str(trial.id)
    publish(root / "binding.json", {"identity": identity.to_dict(), "harbor_trial_id": trial_id})
    gate = asyncio.Event() if request.get('agent_gate') is True else None
    if gate is not None and not {'agent-start', 'agent-end'} <= {e.value for e in TrialEvent}:
        raise ValueError('gated sampling requires Harbor agent hooks')
    emit({"type": "prepared", "trial_id": trial_id, **({'agent_gate': True} if gate else {})})
    if (await read_command()).get("command") != "run":
        raise ValueError("expected run handshake before starting trial")

    timings = TrialTimings()
    handoff = HandoffTiming()
    if observing:
        observe_trial(trial)

    async def event_hook(event):
        if observing:
            handoff.event(event.event.value)
        timings.tool_hook(event)
        timings.event(event.event.value)
        timings.result(getattr(event, 'result', None))
        if sandbox is not None and event.event == TrialEvent.ENVIRONMENT_START:
            # Harbor awaits this public hook before starting its environment timer.
            await trial.agent_environment.reserve_startup()
        record = {"type": "event", "event": event.event.value, "trial_id": str(event.trial_id),
                  "timestamp": event.timestamp.isoformat()}
        # Each event is an independent atomic record; never serialize config credentials.
        publish(root / "events" / (event.event.value + ".json"), record)
        emit(record)
        if gate is not None and record['event'] == 'agent-start':
            # The monitor remains the sole stdin reader, including while parked.
            await gate.wait()

    hook_names = {event.value.lower().replace('-', '_') for event in TrialEvent}
    if not {'tool_call_start', 'tool_call_end'} <= hook_names:
        emit_event('harbor.capability', attributes={'capability': 'tool_call',
                   'missing_reason': 'tool_execution_duration_not_exposed_by_harbor_hooks'})
    for event in TrialEvent:
        trial.add_hook(event, event_hook)

    async def run():
        try:
            with handoff:
                return await trial.run()
        finally:
            if sandbox is not None:
                await trial.agent_environment.release_startup()

    running = asyncio.create_task(run())
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, running.cancel)

    async def monitor():
        while not running.done():
            command = await read_command()
            if gate is not None and not gate.is_set() and command.get('command') == 'agent':
                gate.set()
                continue
            running.cancel()
            return

    monitoring = asyncio.create_task(monitor())
    try:
        try:
            result = await running
            state = "terminal"
        except asyncio.CancelledError:
            result = trial.result
            state = "cancelled"
        record = {"type": state, "trial_id": trial_id,
                  "result_path": str(trial.paths.result_path), "trial_dir": str(trial.paths.trial_dir),
                  "exception": result.exception_info.exception_type if result.exception_info else None}
        timings.result(result)
        publish(root / "terminal.json", record)
        emit(record)
    finally:
        monitoring.cancel()
        timings.close()
        with contextlib.suppress(asyncio.CancelledError):
            await monitoring
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)


async def worker():
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: protocol, sys.stdin)
    async def read():
        line = await reader.readline()
        return json.loads(line) if line else {"command": "eof"}
    def emit(value):
        sys.__stdout__.write(json.dumps(value) + "\n")
        sys.__stdout__.flush()
    first = await read()
    if first.get('sandbox') is not None:
        from harborrl.rollout.harbor_job.reconcile import register_runner
        register_runner(Path(first['output']).parent, first['identity'])
    with contextlib.redirect_stdout(sys.stderr):
        await execute(first, emit, read)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe()))
    else:
        asyncio.run(worker())


if __name__ == "__main__":
    main()
