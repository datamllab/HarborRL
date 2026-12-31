"""Bounded rollout groups and an isolated Runner client.

No low-reward retry, no incomplete group export, no automatic weight updates.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shlex
import threading
import weakref
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

from harborrl.math_registry import CLAUDE_CODE_HARNESS
from harborrl.trajectories.native import Identity, assemble, digest, publish, read_json, validate_v2
from harborrl.profiling import Span, emit_event, profiled
from harborrl.profiling.events import current

from .collector import collect
from .reliability import GatewayTransportFailure


# Local gateway workers deliver synchronously. Remote shards use the same
# run directory as trace and reconciliation evidence, with one file per response.
_active_groups = weakref.WeakValueDictionary()
_group_lock = threading.RLock()


def rejection_inbox(run_root, identity):
    return Path(run_root) / 'group-rejections' / identity.group_key / digest(identity.to_dict())


def notify_rejection(identity, response_id, reason_code, run_root):
    notice = {'identity': identity.to_dict(), 'response_id': response_id, 'reason_code': reason_code}
    with _group_lock:
        group = _active_groups.get(identity)
        if group is not None:
            group.receive_rejection(identity, notice)
    if run_root:
        publish(rejection_inbox(run_root, identity) / (digest(response_id) + '.json'), notice)


async def observe_remote_rejection(run_root, identity, group):
    # Delivery is independent of the Runner's stdout and terminal deadline.
    inbox = rejection_inbox(run_root, identity)
    while True:
        for path in inbox.glob('*.json'):
            notice = read_json(path)
            if notice.get('identity') == identity.to_dict():
                group.receive_rejection(identity, notice)
                return
        await asyncio.sleep(0.25)


class GroupSlots:
    def __init__(self, identities, *, max_attempts=2):
        if len(identities) < 2 or len({i.group_key for i in identities}) != 1:
            raise ValueError("one group with at least two slots required")
        if any(len({getattr(i, key) for i in identities}) != len(identities)
               for key in ("slot_id", "attempt_id", "trajectory_id")) or type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("invalid slots or retry limit")
        self.identities = {i.slot_id: i for i in identities}
        self.max_attempts = max_attempts
        self.history = {i.slot_id: [] for i in identities}
        self.completed = {}

    def start(self, slot):
        if slot in self.completed or len(self.history[slot]) >= self.max_attempts:
            raise ValueError("slot complete or retry budget exhausted")
        previous = self.history[slot]
        if previous and previous[-1]["status"] == "running":
            raise ValueError("slot already running")
        original = self.identities[slot]
        current = original if not previous else replace(original, attempt_id=secrets.token_hex(16), trajectory_id=secrets.token_hex(16))
        previous.append({"identity": current.to_dict(), "status": "running",
                         "parent_attempt_id": previous[-1]["identity"]["attempt_id"] if previous else None})
        with _group_lock:
            _active_groups[current] = self
        return current

    def receive_rejection(self, identity, notice):
        with _group_lock:
            history = self.history[identity.slot_id]
            if (_active_groups.get(identity) is self and history[-1]['identity'] == notice['identity']
                    and 'rejection' not in history[-1]):
                history[-1]['rejection'] = notice
                emit_event('rollout.group.rejection_received', attributes={'error_type': notice['reason_code']})

    def rejection_reason(self, identity):
        with _group_lock:
            if _active_groups.get(identity) is self:
                return self.history[identity.slot_id][-1].get('rejection', {}).get('reason_code')
        return None

    def finish(self, slot, ir=None, *, error=None):
        from harborrl.trajectories.native import require_ready
        history = self.history[slot]
        if not history or history[-1]["status"] != "running":
            raise ValueError("no active attempt")
        if ir is not None:
            if 'rejection' in history[-1]:
                raise ValueError('Gateway rejected generation: ' + history[-1]['rejection']['reason_code'])
            require_ready(ir)
            if ir["identity"] != history[-1]["identity"]:
                raise ValueError("result is not from the active attempt")
            self.completed[slot] = ir
            history[-1]["status"] = "valid"  # zero rewards are complete, never retried
        else:
            if not error:
                raise ValueError("failed attempt requires a reason")
            history[-1].update(status="invalid", error=error)
        with _group_lock:
            _active_groups.pop(Identity(**history[-1]['identity']), None)

    def export(self):
        from harborrl.rollout.exporters.native import export_group
        if set(self.completed) != set(self.identities):
            raise ValueError("incomplete group cannot enter training")
        return export_group([self.completed[slot] for slot in self.identities], len(self.identities))


def runner_command(runner_python, project, runner_host=None, *,
                   module="harborrl.rollout.harbor_job.runner", extra_args=()):
    if runner_host is None:
        return [runner_python, "-m", module, *extra_args]
    remote = (f"cd {shlex.quote(str(project))} && exec "
              + shlex.join([runner_python, '-m', module, *extra_args]))
    return ["ssh", "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes",
            "-o", "StrictHostKeyChecking=accept-new", runner_host, remote]


@profiled("harbor.cleanup.deletion_confirmation")
async def reconcile_runner(sandbox, root, runner_python, project, runner_host, env):
    """A fresh host-side observer, outside the terminated runner and its SDK."""
    from .reconcile import cleanup_resolved
    command = runner_command(runner_python, project, runner_host,
        module='harborrl.rollout.harbor_job.reconcile', extra_args=(str(root),))
    with (root / 'reconciliation.stderr').open('wb') as stderr:
        process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
            stderr=stderr, env=env)
        try:
            await asyncio.wait_for(process.communicate(json.dumps(sandbox).encode() + b'\n'),
                                   sandbox['cleanup_timeout_s'] * 2 + 30)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
    return process.returncode == 0 and cleanup_resolved(root)


@profiled("rollout.cleanup_reconcile")
async def settle_reconciliation(*args, propagate_cancel=True):
    task = asyncio.create_task(reconcile_runner(*args))
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            cancelled = True
            if task.cancelled():
                raise
    if cancelled and propagate_cancel:
        raise asyncio.CancelledError
    return result


@profiled("rollout.attempt")
async def run_attempt(identity, *, task_path, profile, gateway_url, runner_python,
                      root, registry, reward_profile, timeout=1800, cleanup_timeout=120,
                      max_output_tokens=8192, runner_host=None, sandbox=None, admission=None, agent_gate=None):
    """One real trial. CPU-only tests use a separate fake worker, never this path."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    lease = nullcontext()
    if admission is not None:
        if runner_host is not None or digest(sandbox) != admission.runtime_digest:
            raise ValueError('shared sandbox requires local runner and locked deployment')
        lease = admission.lease(task_path, root, identity.attempt_id)
    async with lease as reservation:
        return await _run_attempt(identity, task_path=task_path, profile=profile, gateway_url=gateway_url,
                                  runner_python=runner_python, root=root, registry=registry,
                                  reward_profile=reward_profile, timeout=timeout, cleanup_timeout=cleanup_timeout,
                                  max_output_tokens=max_output_tokens, runner_host=runner_host, sandbox=sandbox,
                                  reservation=reservation, agent_gate=agent_gate)


async def _run_attempt(identity, *, task_path, profile, gateway_url, runner_python, root, registry,
                       reward_profile, timeout, cleanup_timeout, max_output_tokens, runner_host,
                       sandbox, reservation, agent_gate=None):
    credential = secrets.token_urlsafe(32)
    project = str(Path(__file__).resolve().parents[3])
    env = CLAUDE_CODE_HARNESS.adapter.runner_environment(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (project, env.get('PYTHONPATH'))))
    stderr = (root / "runner.stderr").open("wb")
    try:
        command = runner_command(runner_python, project, runner_host)
        runner_env = env if reservation is None else {
            **env, 'HARBORRL_SANDBOX_RESERVATION': json.dumps(reservation)}
        process = await asyncio.create_subprocess_exec(*command,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=stderr, env=runner_env)
    except BaseException as exc:
        stderr.close()
        # A cancelled group kills sibling attempts while their runner process
        # is still starting; that is not a launch failure and must not read
        # as one in the shared evidence.
        reason = "Runner launch cancelled" if isinstance(exc, asyncio.CancelledError) \
            else "Runner process did not start"
        publish(root / "launch-failed.json", {"identity": identity.to_dict(), "reason": reason})
        raise
    with _group_lock:
        group = _active_groups.get(identity)
    registered, trial_id, lifecycle_timeout = False, None, False
    reconciliation_started = False
    messages = []
    remote_notice = None
    try:
        req = {"identity": identity.to_dict(), "task_path": str(Path(task_path).resolve()), "profile": profile,
               "gateway_url": gateway_url, "credential": credential, "output": str(root / "runner"),
               "max_output_tokens": max_output_tokens}
        if agent_gate is not None:
            req['agent_gate'] = True
        profile_context = current()
        if profile_context['root'] and profile_context['settings']['mode'] != 'off':
            req['profiling'] = {'root': str(profile_context['root']), 'settings': profile_context['settings']}
            if 'rollout_id' in profile_context:
                req['profiling']['rollout_id'] = profile_context['rollout_id']
        if sandbox is not None:
            req.update(sandbox=sandbox, runtime_digest=digest(sandbox))
            timeout = (max(sandbox['create_timeout_s'], profile.get('environment_timeout_sec', 0))
                       + sandbox['cleanup_timeout_s'] * 2
                       + sum(profile[k] for k in ('setup_timeout_sec', 'agent_timeout_sec', 'verifier_timeout_sec')))
            cleanup_timeout = sandbox['cleanup_timeout_s'] + 15
        elif 'environment_timeout_sec' in profile:
            timeout = max(timeout, profile['environment_timeout_sec'] + cleanup_timeout * 2
                          + sum(profile[k] for k in ('setup_timeout_sec', 'agent_timeout_sec', 'verifier_timeout_sec')))
        process.stdin.write(json.dumps(req).encode() + b"\n")
        await process.stdin.drain()

        async def lifecycle():
            nonlocal registered, trial_id, remote_notice
            while line := await process.stdout.readline():
                event = json.loads(line)
                messages.append(event)
                if event["type"] == "prepared":
                    if registered:
                        raise ValueError("duplicate prepared event")
                    if agent_gate is not None and event.get('agent_gate') is not True:
                        raise ValueError('Runner does not support gated agent start')
                    trial_id = event["trial_id"]
                    registry.register(identity, trial_id, credential=credential)
                    registered = True
                    from harborrl.rollout.remote_shard import RemoteRegistry
                    if group is not None and isinstance(registry, RemoteRegistry):
                        remote_notice = asyncio.create_task(observe_remote_rejection(
                            root.parents[2], identity, group))
                    process.stdin.write(b'{"command":"run"}\n')
                    await process.stdin.drain()
                elif event["type"] == "event":
                    if not registered or event.get("trial_id") != trial_id:
                        raise ValueError("event trial identity mismatch")
                    if agent_gate is not None:
                        if event['event'] == 'agent-start':
                            with Span('rollout.wait_agent'):
                                await agent_gate.acquire()
                            process.stdin.write(b'{"command":"agent"}\n')
                            await process.stdin.drain()
                        elif event['event'] == 'agent-end':
                            agent_gate.release()
                elif event["type"] in ("terminal", "cancelled"):
                    if not registered or event["trial_id"] != trial_id:
                        raise ValueError("terminal trial identity mismatch")
                    return event
                else:
                    raise ValueError("unknown Runner message")
            raise RuntimeError("Runner exited before terminal result")

        with Span("rollout.runner_lifecycle"):
            terminal = await asyncio.wait_for(lifecycle(), timeout)
        registry.close(identity.attempt_id)
        # Do not kill a serving thread: drain safely or leave a blocking cleanup record.
        await asyncio.wait_for(process.wait(), cleanup_timeout)
        if sandbox is not None:
            reconciliation_started = True
            if not await settle_reconciliation(sandbox, root, runner_python, project, runner_host, env):
                publish(root / 'cleanup-required.json', {'identity': identity.to_dict(), 'reason': 'Sandbox deletion unconfirmed'})
                raise RuntimeError('independent sandbox deletion unconfirmed')
        reason = group.rejection_reason(identity) if group is not None else None
        if reason:
            raise ValueError('Gateway rejected generation: ' + reason)
        if registry.has_nontransport_failure(identity.attempt_id):
            raise ValueError('Gateway recorded a non-transport generation failure; retry forbidden')
        if process.returncode != 0 or terminal["type"] != "terminal":
            raise RuntimeError("native trial did not finish normally")
        trial_dir = Path(terminal["trial_dir"]).resolve()
        result_path = Path(terminal["result_path"]).resolve()
        if not trial_dir.is_relative_to(root / "runner" / "harbor") or result_path != trial_dir / "result.json":
            raise ValueError("Runner result path is outside this attempt")
        sessions = list((trial_dir / "agent" / "sessions" / "projects").rglob("*.jsonl"))
        if len(sessions) != 1:
            from harborrl.trajectories.native import read_json
            exception = read_json(result_path).get('exception_info')
            if not sessions and exception:
                error_type = exception.get('exception_type', 'unknown')
                raise RuntimeError(f'native trial failed before session audit: {error_type}; inspect Harbor result and Sandbox lifecycle')
            raise ValueError(f"expected exactly one native Claude session, found {len(sessions)}; auxiliary sessions require review")
        registry.wait_delivered(identity.attempt_id, 30.0)
        with Span("rollout.session_audit"):
            audit = CLAUDE_CODE_HARNESS.adapter.audit_session(
                sessions[0], registry, identity.attempt_id, cli_version=profile['cli_version'])
        CLAUDE_CODE_HARNESS.adapter.audit_empty_final(
            trial_dir / "agent" / "claude-code.txt", registry, identity.attempt_id, audit)
        turns, seal = registry.seal(identity.attempt_id)
        termination_evidence = CLAUDE_CODE_HARNESS.adapter.audit_termination(
            trial_dir / 'agent/claude-code.txt', result_path, profile, audit, turns=turns)
        receipt = collect(identity, trial_id, result_path, trial_dir / "verifier", reward_profile,
                          termination_evidence=termination_evidence)
        publish(root / "evaluation.json", receipt)
        ir = assemble(identity, trial_id, turns, seal, receipt,
                      termination='budget_truncated' if termination_evidence else 'completed',
                      termination_evidence=termination_evidence)
        publish(root / "trajectory.v2.json", ir)
        if (registry.transport_failure_only(identity.attempt_id)
                and validate_v2(ir) == ['trace_not_sealed']):
            # Keep the rejected trace immutable. Only a fresh attempt can recover.
            raise GatewayTransportFailure('upstream transport failed; retained trace is ineligible')
        return ir
    except BaseException as exc:
        lifecycle_timeout = isinstance(exc, (asyncio.TimeoutError, asyncio.CancelledError))
        reason = group.rejection_reason(identity) if group is not None else None
        details = {'reason_code': reason} if reason else {}
        if (registered and not isinstance(exc, (ValueError, asyncio.CancelledError))
                and (reason or registry.has_nontransport_failure(identity.attempt_id))):
            publish(root / "failure.json", {"identity": identity.to_dict(),
                    "error_type": "ValueError", "cause_type": type(exc).__name__, **details})
            raise ValueError('Gateway recorded a non-transport generation failure; retry forbidden') from exc
        publish(root / "failure.json", {"identity": identity.to_dict(), "error_type": type(exc).__name__, **details})
        raise
    finally:
        if registered:
            registry.close(identity.attempt_id)
        if ((root / 'runner/cleanup-required.json').exists()
                and not (root / 'cleanup-required.json').exists()):
            publish(root / 'cleanup-required.json', {
                'identity': identity.to_dict(), 'reason': 'Inspect runner/cleanup-required.json'})
        if process.returncode is None:
            try:
                process.stdin.write(b'{"command":"cancel"}\n')
                await process.stdin.drain()
                await asyncio.wait_for(process.wait(), cleanup_timeout)
            except (BrokenPipeError, ConnectionResetError, asyncio.TimeoutError):
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
                if not (root / "cleanup-required.json").exists():
                    publish(root / "cleanup-required.json", {"identity": identity.to_dict(), "trial_id": trial_id,
                        "reason": "Runner cleanup deadline exceeded; inspect Harbor resources before retry"})
        if (process.returncode != 0 or lifecycle_timeout) and not (root / "cleanup-required.json").exists():
            publish(root / "cleanup-required.json", {"identity": identity.to_dict(), "trial_id": trial_id,
                "reason": "Runner exited abnormally; inspect Harbor resources before retry"})
        if sandbox is not None and not reconciliation_started:
            async def finish_cleanup():
                try:
                    return await reconcile_runner(sandbox, root, runner_python, project, runner_host, env)
                except Exception:  # noqa: BLE001 - cleanup failure must retain admission debt
                    return False
            cleanup = asyncio.create_task(finish_cleanup())
            while True:
                try:
                    resolved = await asyncio.shield(cleanup)
                    break
                except asyncio.CancelledError:
                    if cleanup.cancelled():
                        raise
                    continue
            if not resolved and not (root / 'cleanup-required.json').exists():
                publish(root / 'cleanup-required.json', {
                    'identity': identity.to_dict(), 'reason': 'Independent reconciliation unresolved'})
        if sandbox is not None:
            from .reconcile import cleanup_resolved
            if not cleanup_resolved(root) and not (root / 'cleanup-required.json').exists():
                publish(root / 'cleanup-required.json', {
                    'identity': identity.to_dict(), 'reason': 'Independent reconciliation unresolved'})
        if registered:
            try:
                registry.seal(identity.attempt_id)
            except ValueError:
                publish(root / "trace-unsealed.json", {"identity": identity.to_dict(), "reason": "in-flight response or conflicting seal"})
        if remote_notice is not None:
            remote_notice.cancel()
            await asyncio.gather(remote_notice, return_exceptions=True)
        stderr.close()
        publish(root / "runner-events.json", messages)
