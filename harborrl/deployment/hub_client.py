"""Hub client pullers for GPU training nodes and rollout worker nodes.

GPU Puller: runs on GPU nodes, pulls training tasks from hub manager.
Rollout Puller: runs on worker nodes, pulls rollout tasks from hub manager.

Both implement exponential backoff retry. The contract below mirrors
harborrl/deployment/hub_server.py exactly:

    GET  /pull/gpu_task        header X-GPU-ID      -> 200 {task_id, run_id, plan, deployment} | 204
    GET  /pull/rollout_task    header X-Worker-ID   -> 200 {task_id, run_id, group_id, request} | 204
    POST /report/gpu_status    {gpu_id, task_id, status: {success, result|error}}
    POST /report/rollout_result {worker_id, task_id, result}
    POST /hub/rollout_tasks/status {worker_id, task_ids: [task_id], wait_s} -> lease state

Authentication is a single header: X-Api-Key (never combined with Authorization).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request
from urllib.error import HTTPError, URLError

from harborrl.deployment.hub_protocol import (
    AUTO_WAIT_S, MAX_WAIT_S, ROLLOUT_CANCELLED, ROLLOUT_CAPABILITIES, RolloutCancelled,
    RolloutCapabilities, hub_opener, wait_seconds,
)
from harborrl.tasks.locks import strict_json

urlopen = hub_opener().open

# Exponential backoff parameters
INITIAL_BACKOFF = 1.0
MAX_BACKOFF = 60.0
BACKOFF_MULTIPLIER = 2.0
POLL_INTERVAL = 5.0

# Timeout settings
TASK_PULL_TIMEOUT = 30
STATUS_REPORT_TIMEOUT = 15
CANCEL_WAIT_S = 10


@dataclass
class PullerConfig:
    """Common configuration for hub pullers."""
    hub_url: str
    node_id: str
    node_type: str  # 'gpu' or 'rollout'
    token: str = field(repr=False)
    working_dir: str = None
    log_dir: str = None
    # rollout pullers need somewhere to send model traffic; the hub holds no
    # gateway of its own (see hub_server docstring), so the worker brings it.
    gateway_url: str = None
    runner_python: str = None
    source_dir: str = None
    profile_path: str = None
    task_path: str = None
    gateway_host: str = None
    pull_wait_s: float | None = None
    watch_cancel: bool = False
    deployment_file: str | None = None
    prepare_ahead: int = 0
    adaptive_rollout: bool = False

    def __post_init__(self):
        if self.pull_wait_s is not None:
            self.pull_wait_s = wait_seconds(self.pull_wait_s)
        elif self.node_type == 'gpu':
            self.pull_wait_s = 0


class HubClientError(RuntimeError):
    """Base exception for hub client errors."""

    def __init__(self, message, *, status=None):
        super().__init__(message)
        self.status = status


class TaskExecutionError(HubClientError):
    """Raised when task execution fails."""


def _http_request(url, data=None, *, token=None, timeout=30, method=None, headers=None,
                  expected_status=200):
    """Make an HTTP request carrying exactly one authentication header."""
    hdrs = {'Content-Type': 'application/json'}
    if headers:
        hdrs.update(headers)
    if token:
        # Server rejects requests presenting both x-api-key and Authorization.
        hdrs['X-Api-Key'] = token

    body = json.dumps(data).encode('utf-8') if data is not None else None
    req = Request(url, data=body, headers=hdrs, method=method)

    try:
        with urlopen(req, timeout=timeout) as response:
            if response.status == 204 and req.get_method() == 'GET' and req.selector.startswith('/pull/'):
                return {}
            if response.status != expected_status:
                raise HubClientError(f'unexpected Hub HTTP {response.status}')
            result = strict_json(response.read().decode('utf-8'))
            if not isinstance(result, dict):
                raise HubClientError('invalid Hub response')
            return result
    except HTTPError as exc:
        exc.close()
        raise HubClientError(f'Hub HTTP {exc.code}', status=exc.code) from exc
    except (URLError, HTTPException, OSError, ValueError) as exc:
        raise HubClientError('incomplete Hub response') from exc


class BasePuller:
    """Base class for hub client pullers with common retry logic."""

    def __init__(self, config: PullerConfig):
        self.config = config
        self.running = False
        self.current_task = None
        self.task_lock = threading.RLock()
        self.last_pull_waited = False
        self._backoff = INITIAL_BACKOFF

    def start(self):
        """Run the task polling loop until stopped."""
        self.running = True
        label = self.config.node_type.upper()
        print(f"[{label}] Puller started: {self.config.node_id}")
        print(f"[{label}] Hub URL: {self.config.hub_url}")

        try:
            self._main_loop()
        except KeyboardInterrupt:
            print(f"\n[{label}] Shutting down...")
        finally:
            self.running = False

    def _main_loop(self):
        """Main task polling loop with exponential backoff."""
        label = self.config.node_type.upper()
        while self.running:
            try:
                task = self._pull_task()
                if not self.running:
                    if task:
                        self._report(task['task_id'], success=False, error='task cancelled before execution')
                    break
                if task:
                    self._backoff = INITIAL_BACKOFF  # Reset backoff on success
                    self._execute_task(task)
                elif self.last_pull_waited:
                    self._backoff = INITIAL_BACKOFF
                else:
                    # Old servers may ignore the optional wait. Keep their idle backoff.
                    time.sleep(self._backoff)
                    self._backoff = min(self._backoff * BACKOFF_MULTIPLIER, MAX_BACKOFF)
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001 - loop must survive task errors
                print(f"[{label}] Error in main loop: {exc}", flush=True)
                time.sleep(self._backoff)
                self._backoff = min(self._backoff * BACKOFF_MULTIPLIER, MAX_BACKOFF)

    def _pull_task(self):
        """Pull next available task from the hub. Implemented per node type."""
        raise NotImplementedError

    def _execute_task(self, task):
        """Execute a task. Implemented per node type."""
        raise NotImplementedError

    def _stream_process(self, cmd, *, cwd, env, task_id, label):
        """Run cmd, stream its output, and return the exit code."""
        log_file = None
        if self.config.log_dir:
            log_path = Path(self.config.log_dir) / f'{task_id}.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open('w')

        process = subprocess.Popen(
            cmd, cwd=cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(f"[{label}:{task_id}] {line}", end='', flush=True)
                if log_file:
                    log_file.write(line)
                    log_file.flush()
            return process.wait()
        finally:
            if log_file:
                log_file.close()


class GpuPuller(BasePuller):
    """GPU training node puller for executing training jobs."""

    def __init__(self, config: PullerConfig):
        super().__init__(config)
        if config.node_type != 'gpu':
            raise ValueError("GpuPuller requires node_type='gpu'")
        if config.deployment_file:
            from harborrl.deployment.schema import load_deployment

            self._check_identity(load_deployment(config.deployment_file)[0])

    def _check_identity(self, deployment):
        from harborrl.deployment.hub_dispatch import read_hub_token

        manager, gpu = deployment['manager'], deployment['gpu_target']
        if (manager['mode'] != 'hub' or gpu['transport'] != 'http_pull'
                or gpu['id'] != self.config.node_id or manager['hub_url'] != self.config.hub_url.rstrip('/')
                or (self.config.source_dir and self.config.source_dir != gpu['source_dir'])
                or read_hub_token(manager) != self.config.token):
            raise ValueError('Hub deployment conflicts with this GPU puller')

    def _pull_task(self):
        """GET /pull/gpu_task with the X-GPU-ID header."""
        url = urljoin(self.config.hub_url, '/pull/gpu_task')
        try:
            response = _http_request(
                url, token=self.config.token, timeout=TASK_PULL_TIMEOUT,
                method='GET', headers={'X-GPU-ID': self.config.node_id})
        except HubClientError as exc:
            if '404' in str(exc) or '503' in str(exc):
                return None
            raise
        if response and response.get('task_id'):
            return response
        return None

    def _report(self, task_id, *, success, result=None, error=None):
        """POST /report/gpu_status."""
        status = {'success': bool(success)}
        if success:
            status['result'] = result
        else:
            status['error'] = error or 'unknown error'
        url = urljoin(self.config.hub_url, '/report/gpu_status')
        payload = {
            'gpu_id': self.config.node_id,
            'task_id': task_id,
            'status': status,
        }
        try:
            ack = _http_request(url, payload, token=self.config.token,
                                timeout=STATUS_REPORT_TIMEOUT, method='POST')
            if ack.get('task_id') != task_id or ack.get('acknowledged') is not True:
                raise HubClientError('GPU report not acknowledged')
        except HubClientError as exc:
            print(f"[GPU] Status report failed: {exc}", flush=True)

    def _execute_task(self, task):
        """Launch only the native dispatcher from this puller's trusted deployment."""
        from harborrl.deployment.hub_dispatch import HubAssignment, checked_plan
        from harborrl.deployment.hub_protocol import GPU_TASK_ID
        from harborrl.platform.ray_cluster import validate_job_auth
        from harborrl.trajectories.native import encode, publish

        task_id = task.get('task_id')
        if not isinstance(task_id, str) or not GPU_TASK_ID.fullmatch(task_id):
            raise TaskExecutionError('invalid Hub GPU task_id')

        with self.task_lock:
            self.current_task = task_id

        try:
            if set(task) != {'run_id', 'task_id', 'plan', 'deployment'} or not self.config.deployment_file:
                raise ValueError('expected a Hub GPU assignment and a local --deployment FILE')
            assignment = HubAssignment(task['run_id'], task_id, Path(self.config.deployment_file).resolve())
            plan, deployment = checked_plan(task['plan'], assignment.deployment_file)
            if encode(task['deployment']) != encode(deployment):
                raise ValueError('task deployment differs from the worker deployment')
            self._check_identity(deployment)
            gpu = deployment['gpu_target']
            if os.environ.get('RUN_ID', assignment.run_id) != assignment.run_id:
                raise ValueError('RUN_ID conflicts with this Hub assignment')

            validate_job_auth()
            working_dir = Path(self.config.working_dir or '/tmp').resolve() / f'task-{task_id}'
            working_dir.mkdir(mode=0o700, parents=True)
            plan_file = working_dir / 'plan.json'
            publish(plan_file, plan)
            env = dict(os.environ, RUN_ID=assignment.run_id)
            cmd = [gpu['train_python'], '-m', 'harborrl.platform.native_train', str(plan_file),
                   '--hub-worker', assignment.run_id, task_id, str(assignment.deployment_file)]
            print(f'[GPU] Starting training task: {task_id} (run: {assignment.run_id})', flush=True)

            returncode = self._stream_process(
                cmd, cwd=gpu['source_dir'], env=env, task_id=task_id, label='GPU')

            if returncode == 0:
                print(f"[GPU] Task completed successfully: {task_id}", flush=True)
                self._report(task_id, success=True, result={'exit_code': 0})
            else:
                print(f"[GPU] Task failed with exit code {returncode}: {task_id}", flush=True)
                self._report(task_id, success=False,
                             error=f'Training exited with code {returncode}')
        except Exception as exc:  # noqa: BLE001 - report every failure to the hub
            message = f'GPU task rejected or failed ({type(exc).__name__})'
            self._report(task_id, success=False, error=message)
            raise TaskExecutionError(message) from exc
        finally:
            with self.task_lock:
                self.current_task = None


def _prewarm_transformers():
    """Resolve the same lazy export as the live executor, without loading a checkpoint."""
    started = time.monotonic()
    try:
        from transformers import AutoTokenizer  # noqa: F401
    except Exception as exc:
        # Live requests still import normally and report their own errors.
        status = f'failed error={type(exc).__name__}'
    else:
        status = 'ok'
    elapsed = time.monotonic() - started
    print(f'[ROLLOUT] prewarm_transformers pid={os.getpid()} status={status} '
          f'duration_sec={elapsed:.6f}', flush=True)


class RolloutPuller(BasePuller):
    """Run each task's RolloutExecutor in this puller process."""

    def __init__(self, config: PullerConfig, *, prewarm_transformers=False, inference_permits=None):
        self.inference_permits = inference_permits
        self.agent_gate = None
        self.sync_pool = None
        super().__init__(config)
        if config.node_type != 'rollout':
            raise ValueError("RolloutPuller requires node_type='rollout'")
        self.prewarm_transformers = prewarm_transformers
        self._capabilities = RolloutCapabilities()

    def _main_loop(self):
        # Warm once before taking any lease. The base loop checks running
        # before its first pull, including after a signal during the import.
        if self.running and self.prewarm_transformers:
            _prewarm_transformers()
        super()._main_loop()

    def _pull_task(self):
        """GET /pull/rollout_task with the X-Worker-ID header."""
        url = urljoin(self.config.hub_url, '/pull/rollout_task')
        headers = {'X-Worker-ID': self.config.node_id}
        if self.sync_pool:
            # A distinct route makes a legacy Hub fail before claiming a lease.
            url += '/sync'
            headers['X-Rollout-Pool'] = self.sync_pool
        self.last_pull_waited = False
        timeout = TASK_PULL_TIMEOUT
        wait_s = self.config.pull_wait_s
        if wait_s is None:
            # Pipeline shutdown budgets one pull, including capability discovery.
            deadline = time.monotonic() + timeout
            identity = (self.config.hub_url, self.config.node_id, self.config.token)

            def fetch():
                return _http_request(urljoin(self.config.hub_url, ROLLOUT_CAPABILITIES),
                                     token=self.config.token, timeout=TASK_PULL_TIMEOUT, method='GET')

            wait_s = self._capabilities.resolve(identity, fetch, HubClientError).wait_s
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                raise HubClientError('Hub rollout pull deadline reached during capability discovery')
        if wait_s:
            wait_s = min(wait_s, timeout * .8)
            url += f'?wait_s={wait_s}'
        started = time.monotonic()
        try:
            response = _http_request(
                url, token=self.config.token, timeout=timeout,
                method='GET', headers=headers)
        except HubClientError as exc:
            if exc.status == 503 or (exc.status == 404 and not self.sync_pool):
                return None
            raise
        if response and response.get('task_id'):
            return response
        # Only skip exponential backoff after a full idle wait, never after
        # a quick response from a legacy, saturated or stopping server.
        self.last_pull_waited = bool(wait_s and time.monotonic() - started >= max(wait_s, .05))
        return None

    def _lease_status(self, task_id, *, wait_s=0):
        body = {'task_ids': [task_id]}
        if self.config.watch_cancel:
            body['worker_id'] = self.config.node_id
        if wait_s:
            body['wait_s'] = wait_s
        reply = _http_request(urljoin(self.config.hub_url, '/hub/rollout_tasks/status'), body,
                              token=self.config.token, timeout=wait_s + 2 if wait_s else STATUS_REPORT_TIMEOUT,
                              method='POST')
        if not isinstance(reply, dict) or not isinstance(reply.get('tasks'), dict):
            return {}
        # Legacy batch responses do not confirm a worker binding. They can
        # still reconcile an ordinary report but must never cancel an attempt.
        owner = self.config.node_id
        if (wait_s or 'worker_id' in reply) and reply.get('worker_id') != owner:
            return {}
        state = reply['tasks'].get(task_id)
        if not isinstance(state, dict) or state.get('worker_id', owner) != owner:
            return {}
        return state

    def _wait_for_cancel(self, task_id, cancel_event, done):
        """Only a matched, unreported cancellation can interrupt this attempt."""
        backoff = INITIAL_BACKOFF
        while not done.is_set():
            started = time.monotonic()
            try:
                state = self._lease_status(task_id, wait_s=CANCEL_WAIT_S)
            except (HubClientError, OSError, ValueError) as exc:
                if getattr(exc.__cause__, 'code', None) in (400, 401, 403, 404, 405):
                    return
                done.wait(backoff)
                backoff = min(MAX_BACKOFF, backoff * BACKOFF_MULTIPLIER)
                continue
            if state.get('report_digest', '') is not None:
                return
            if state.get('status') == 'cancelled' and not done.is_set():
                cancel_event.set()
                return
            if state.get('status') not in ('assigned', 'unknown'):
                return
            # A saturated or stopping Hub can return before the wait expires.
            backoff = INITIAL_BACKOFF
            done.wait(max(0, CANCEL_WAIT_S - (time.monotonic() - started)))

    @contextmanager
    def _watch_cancel(self, task_id, cancel_event=None):
        if not self.config.watch_cancel:
            yield None
            return
        if cancel_event is None:
            cancel_event = threading.Event()
        else:
            # Only the supervisor resets a slot, before dispatch and after
            # joining the preceding lease's watcher. The child must never clear it.
            cancel_event.clear()
        done = threading.Event()
        watcher = threading.Thread(target=self._wait_for_cancel, args=(task_id, cancel_event, done),
                                   name=f'hub-cancel-{task_id}')
        watcher.start()
        try:
            yield cancel_event
        finally:
            # Reporting inside this scope wakes the Hub's outstanding wait.
            done.set()
            watcher.join()

    @staticmethod
    def _outcome(success, result, error):
        if success:
            return {'success': True, 'result': result}
        return {'success': False, 'error': error or 'unknown error'}

    def _post_result(self, task_id, *, success, result=None, error=None):
        """POST /report/rollout_result. Supervised slots require an acknowledgement."""
        url = urljoin(self.config.hub_url, '/report/rollout_result')
        payload = {
            'worker_id': self.config.node_id,
            'task_id': task_id,
            'result': self._outcome(success, result, error),
        }
        return _http_request(url, payload, token=self.config.token,
                             timeout=STATUS_REPORT_TIMEOUT, method='POST')

    def _report_confirmed(self, task_id, *, success, result=None, error=None):
        """Reconcile a lost acknowledgement before retrying an idempotent report."""
        def post():
            ack = self._post_result(task_id, success=success, result=result, error=error)
            return isinstance(ack, dict) and ack.get('task_id') == task_id and ack.get('acknowledged') is True

        try:
            if post():
                return
        except (OSError, ValueError, HubClientError):
            pass
        state = self._lease_status(task_id)
        status = state.get('status')
        envelope = self._outcome(success, result, error)
        if state.get('report_digest'):
            from harborrl.trajectories.native import digest
            if status not in ('completed', 'failed', 'cancelled') or state['report_digest'] != digest(envelope):
                raise HubClientError('conflicting rollout report')
            return
        if status == ('completed' if success else 'failed'):
            if (success and state.get('result') == envelope) or (not success and state.get('error') == error):
                return
        # Only a digest-aware Hub guarantees idempotence while a POST is in flight.
        retry = status == 'assigned' or (self.config.watch_cancel and status == 'cancelled')
        if retry and state.get('report_digest', '') is None and post():
            return
        raise HubClientError('rollout report not acknowledged')

    def _report(self, task_id, **outcome):
        try:
            if self.config.watch_cancel:
                self._report_confirmed(task_id, **outcome)
            else:
                self._post_result(task_id, **outcome)
        except (OSError, ValueError, HubClientError) as exc:
            if self.config.watch_cancel:
                self.running = False
            print(f"[ROLLOUT] Result report failed: {exc}", flush=True)

    def _run_task(self, task, *, cancel_event=None):
        """The same attempt path runs locally or inside a supervised slot."""
        from harborrl.deployment.hub_rollout_executor import RolloutExecutor

        task_id = task['task_id']
        group_request = dict(task.get('request') or {})
        if cancel_event is not None:
            if cancel_event.is_set():
                raise RolloutCancelled
            if group_request.get('task_id', task_id) != task_id:
                raise TaskExecutionError('conflicting rollout task_id')
        group_request.setdefault('task_id', task_id)
        group_request.setdefault('run_id', task.get('run_id'))
        group_request.setdefault('group_id', task.get('group_id'))
        print(f"[ROLLOUT] Starting rollout task: {task_id}", flush=True)

        task_root = Path(self.config.working_dir or '/tmp') / f'task-{task_id}'
        task_root.mkdir(parents=True, exist_ok=True)

        profile_path = self.config.profile_path
        if not profile_path:
            raise TaskExecutionError('rollout puller requires --profile')
        profile = json.loads(Path(profile_path).read_text())

        task_path = group_request.get('task_path') or self.config.task_path
        if not task_path:
            raise TaskExecutionError('rollout task carries no task_path')

        executor = RolloutExecutor(
            run_root=task_root,
            task_path=task_path,
            profile=profile,
            runner_python=self.config.runner_python or sys.executable,
            source_dir=self.config.source_dir or os.getcwd(),
            gateway_host=self.config.gateway_host,
            inference_permits=self.inference_permits,
            **({'agent_gate': self.agent_gate} if self.agent_gate is not None else {}),
            log=lambda m: print(m, flush=True))
        if cancel_event is not None:
            return executor.execute(group_request, cancel_event=cancel_event)
        return executor.execute(group_request)

    def _execute_task(self, task):
        task_id = task['task_id']
        with self.task_lock:
            self.current_task = task_id

        try:
            with self._watch_cancel(task_id) as cancel_event:
                try:
                    if cancel_event is None:
                        result = self._run_task(task)
                    else:
                        result = self._run_task(task, cancel_event=cancel_event)
                    success = bool(result.get('success'))
                except RolloutCancelled:
                    self._report(task_id, success=False, error=ROLLOUT_CANCELLED)
                except Exception as exc:  # noqa: BLE001 - report every failure to the hub
                    print(f"[ROLLOUT] Task execution error: {exc}", flush=True)
                    self._report(task_id, success=False, error=str(exc))
                    raise TaskExecutionError(f"Rollout task failed: {exc}") from exc
                else:
                    self._report(task_id, success=success, result=result,
                                 error=None if success else 'runner reported a failed terminal')
        finally:
            with self.task_lock:
                self.current_task = None


def main():
    """CLI entry point for pullers."""
    import argparse

    parser = argparse.ArgumentParser(description='HarborRL Hub Client Puller')
    parser.add_argument('--hub-url', required=True,
                        help='Hub manager URL (e.g., http://manager:49300)')
    parser.add_argument('--node-id', required=True,
                        help='Unique node identifier')
    parser.add_argument('--node-type', required=True, choices=['gpu', 'rollout'],
                        help='Node type: gpu or rollout')
    parser.add_argument('--token-file', required=True,
                        help='Path to hub authentication token file')
    parser.add_argument('--deployment', help='Trusted shared deployment YAML for the GPU puller')
    parser.add_argument('--working-dir',
                        help='Working directory for task execution')
    parser.add_argument('--log-dir',
                        help='Directory for task execution logs')
    parser.add_argument('--gateway-url',
                        help='Gateway origin for rollout tasks (required for rollout node)')
    parser.add_argument('--runner-python',
                        help='Interpreter that runs harborrl.rollout.harbor_job.runner')
    parser.add_argument('--source-dir',
                        help='Checkout that contains the harborrl package')
    parser.add_argument('--profile',
                        help='Claude-code profile JSON (required for rollout node)')
    parser.add_argument('--task-path',
                        help='Default Harbor task path used when the task omits one')
    parser.add_argument('--gateway-host',
                        help='Address the sandbox uses to reach this worker gateway')
    parser.add_argument('--prewarm-transformers', action='store_true',
                        help='Import AutoTokenizer before the first rollout pull')

    parser.add_argument('--pull-wait-s', type=wait_seconds,
                        help=f'Rollout long poll in seconds (auto: up to {AUTO_WAIT_S:g} on supported Hubs, '
                             f'0 disables, capped at {MAX_WAIT_S})')
    parser.add_argument('--watch-cancel', action='store_true',
                        help='Watch for Hub cancellation of the current rollout and interrupt its attempt')
    parser.add_argument('--rollout-slots', type=int, choices=(1, 2, 4, 8),
                        help='Independent rollout processes per worker (default: 1)')
    parser.add_argument('--max-inflight-inference', type=int,
                        help='Generation calls across all slots (default: slot count for multi-slot)')
    parser.add_argument('--prepare-ahead', type=int, default=0,
                        help='Extra same-round preparations inside --rollout-slots (default: 0)')
    parser.add_argument('--adaptive-rollout', action='store_true',
                        help='Adjust active agents to observed inference demand within this launch')
    args = parser.parse_args()
    if args.prepare_ahead or args.adaptive_rollout:
        if (args.node_type != 'rollout' or not args.profile or (args.rollout_slots or 1) < 2
                or not 0 <= args.prepare_ahead < args.rollout_slots):
            parser.error('synchronous supply requires a multi-slot rollout profile and 0 <= prepare-ahead < slots')
    if args.node_type == 'gpu' and not args.deployment:
        parser.error('--node-type gpu requires --deployment FILE')
    if args.pull_wait_s and args.node_type != 'rollout':
        parser.error('--pull-wait-s requires --node-type rollout')
    if args.watch_cancel and (args.node_type != 'rollout' or not args.profile):
        parser.error('--watch-cancel requires --node-type rollout and --profile')
    if args.rollout_slots is not None or args.max_inflight_inference is not None:
        if args.node_type != 'rollout' or not args.profile:
            parser.error('pipeline options require --node-type rollout and --profile')
        if args.max_inflight_inference is not None and not 1 <= args.max_inflight_inference <= 32767:
            parser.error('--max-inflight-inference must be in 1..32767')
    if args.prewarm_transformers and (args.node_type != 'rollout' or not args.profile):
        parser.error('--prewarm-transformers requires --node-type rollout and --profile')

    token_path = Path(args.token_file)
    if not token_path.is_file():
        print(f"Error: Token file not found: {args.token_file}", file=sys.stderr)
        sys.exit(1)

    token = token_path.read_text().strip()
    if not token:
        print(f"Error: Token file is empty: {args.token_file}", file=sys.stderr)
        sys.exit(1)

    config = PullerConfig(
        hub_url=args.hub_url,
        node_id=args.node_id,
        node_type=args.node_type,
        token=token,
        working_dir=args.working_dir,
        log_dir=args.log_dir,
        gateway_url=args.gateway_url,
        runner_python=args.runner_python,
        source_dir=args.source_dir,
        profile_path=args.profile,
        task_path=args.task_path,
        gateway_host=args.gateway_host,
        pull_wait_s=args.pull_wait_s,
        watch_cancel=args.watch_cancel or bool(args.prepare_ahead) or args.adaptive_rollout,
        deployment_file=args.deployment,
        prepare_ahead=args.prepare_ahead,
        adaptive_rollout=args.adaptive_rollout,
    )

    if args.node_type == 'gpu':
        puller = GpuPuller(config)
    elif (args.rollout_slots or 1) > 1:
        from harborrl.deployment.hub_pipeline import RolloutPipeline
        puller = RolloutPipeline(config, slots=args.rollout_slots,
                                 max_inference=args.max_inflight_inference or args.rollout_slots,
                                 prewarm=args.prewarm_transformers)
    else:
        puller = RolloutPuller(config, prewarm_transformers=args.prewarm_transformers)
        if args.max_inflight_inference:
            puller.inference_permits = threading.BoundedSemaphore(args.max_inflight_inference)

    def signal_handler(signum, frame):
        puller.running = False
        print(f"\nReceived signal {signum}, shutting down...")

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        puller.start()
    except Exception as exc:  # noqa: BLE001 - surface fatal startup errors
        print(f"Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
