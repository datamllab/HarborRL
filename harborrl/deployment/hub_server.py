"""Hub Server: Centralized manager for multi-run GPU and rollout task scheduling.

This implements the hub mode control plane, where a single long-running manager
service accepts and queues multiple training runs, managing shared GPU resources
and rollout workers. Unlike service mode (1 manager → 1 run), hub mode supports
multi-tenancy (1 manager → N runs).

Architecture:
- Pull-based task distribution for GPU training and rollout workers
- Shared GPU pool with FIFO/priority scheduling
- Run queue with configurable concurrency limits
- HTTP API for task submission, status queries, and worker pulls
"""
from __future__ import annotations

import json
import secrets
import threading
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlsplit

from harborrl.deployment.hub_journal import HubJournal, records
from harborrl.deployment.hub_protocol import HUB_SCHEMA, MAX_BATCH_SIZE, MAX_WAIT_S, ROLLOUT_CAPABILITIES, wait_seconds
from harborrl.trajectories.native import digest

MAX_WAITERS = 128
UNKNOWN_OUTCOME = 'outcome unknown after Hub restart, replay blocked pending reconciliation'


class HubError(Exception):
    """Maps to HTTP status codes with machine-readable error codes."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


def _check_evidence(value):
    """Keep request bodies and credential fields out of worker evidence."""
    if isinstance(value, dict):
        for key, item in value.items():
            name = key.lower().replace('-', '_')
            if name in ('token', 'api_key', 'authorization', 'credential', 'credentials', 'password',
                        'credential_file', 'token_file', 'secret', 'request', 'sandbox') or name.endswith(
                        ('_token', '_api_key', '_request')):
                raise HubError(400, 'invalid_result', 'report contains request or credential fields')
            _check_evidence(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_evidence(item)


@dataclass
class GpuResource:
    """Represents a single GPU node in the resource pool."""
    id: str
    ssh: dict
    source_dir: str
    train_python: str
    expected_gpus: int
    status: str = "idle"  # idle | busy | reserved
    current_run: Optional[str] = None
    current_task: Optional[str] = None
    assigned_at: Optional[float] = None


@dataclass
class RolloutTask:
    """A rollout task ready to be pulled by workers."""
    task_id: str
    run_id: str
    group_id: str
    request: dict
    request_digest: str = ''
    report_digest: str = ''
    status: str = "queued"  # queued | assigned | completed | failed | cancelled | unknown
    worker_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    assigned_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[dict] = None
    error: Optional[str] = None


@dataclass
class GpuTask:
    """A GPU training task ready to be pulled by GPU workers."""
    task_id: str
    run_id: str
    plan: dict
    deployment: dict
    status: str = "queued"  # queued | assigned | running | completed | failed
    gpu_id: Optional[str] = None
    report_digest: str = ''
    created_at: float = field(default_factory=time.time)
    assigned_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[dict] = None
    error: Optional[str] = None


@dataclass
class RunInfo:
    """Tracking information for a submitted training run."""
    run_id: str
    plan: dict
    deployment: dict
    status: str = "pending"  # pending | scheduled | running | completed | failed
    cancelled: bool = False
    gpu_task_id: Optional[str] = None
    target_id: Optional[str] = None
    rollout_tasks: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    scheduled_at: Optional[float] = None
    completed_at: Optional[float] = None
    error: Optional[str] = None


class HubManager:
    """Core hub manager coordinating GPU pool and task queues."""

    def __init__(self, *, hub_config: dict, run_root: str, max_concurrent_runs: int = 4,
                 run_queue_size: int = 20, token_file: Optional[str] = None):
        self.hub_config = hub_config
        self.run_root = Path(run_root).resolve()
        self.max_concurrent_runs = max_concurrent_runs
        self.run_queue_size = run_queue_size

        # Authentication
        self.hub_token = None
        if token_file is not None:
            token = Path(token_file).read_text().strip()
            if not token:
                raise HubError(500, "invalid_token", "hub token file is empty")
            self.hub_token = token

        # State tracking
        self.runs: Dict[str, RunInfo] = {}
        self.gpu_pool: Dict[str, GpuResource] = {}
        self.gpu_tasks: Dict[str, GpuTask] = {}
        self.rollout_tasks: Dict[str, RolloutTask] = {}
        # Idempotency index for rollout submissions: (run_id, rollout_id,
        # group_id, slot_id) -> task_id. Retried submits of the same logical
        # slot must not enqueue a second worker execution.
        self.rollout_index: Dict[str, str] = {}
        self._ready = OrderedDict()
        self._legacy_groups = set()
        self.reports_path = self.run_root / "hub-rollout-reports.jsonl"
        self._events_path = self.run_root / 'hub-events.jsonl'
        self._journal = HubJournal()
        self.lock = threading.RLock()
        self._available = threading.Condition(self.lock)
        self._changed = threading.Condition(self.lock)
        self._waiters = 0
        self._sync_waiters = 0
        self._sync_leases = 0
        self._stopped = threading.Event()

        # Initialize GPU pool from config
        if "gpu_pool" in hub_config:
            for gpu_spec in hub_config["gpu_pool"]:
                gpu = GpuResource(
                    id=gpu_spec["id"],
                    ssh=gpu_spec.get("ssh", {}),
                    source_dir=gpu_spec["source_dir"],
                    train_python=gpu_spec["train_python"],
                    expected_gpus=gpu_spec.get("expected_gpus", 1)
                )
                self.gpu_pool[gpu.id] = gpu

        self._recover()
        # Unreported assignments (including cancellation and restart) still own
        # their leases. Recovered requests have no provable round, so fail closed.
        self._outstanding = {t.task_id: None for t in self.rollout_tasks.values()
                             if t.worker_id is not None and not t.report_digest}
        # Start scheduler thread
        self.scheduler_running = True
        self.scheduler_thread = threading.Thread(
            target=self._scheduler_loop, name="hub-scheduler", daemon=True
        )
        self.scheduler_thread.start()

    def close(self):
        """Shutdown the hub manager."""
        with self.lock:
            self.scheduler_running = False
            self._stopped.set()
            self._available.notify_all()
            self._changed.notify_all()
        self.scheduler_thread.join(timeout=5)

    def _event(self, kind, **fields):
        self._journal.append(self._events_path, {'event': kind, **fields})

    def _recover(self):
        """Restore identities and evidence only. Never reconstruct executable work."""
        for event in records(self._events_path):
            kind, run_id = event['event'], event['run_id']
            run = self.runs.get(run_id)
            if kind == 'run':
                self.runs[run_id] = RunInfo(run_id, {}, {}, status='unknown', error=UNKNOWN_OUTCOME,
                                            created_at=event['created_at'])
            elif kind == 'submit':
                for item in event['tasks']:
                    task_id = item['task_id']
                    key = item['key']
                    if key in self.rollout_index or task_id in self.rollout_tasks:
                        raise ValueError('conflicting Hub submission journal')
                    self.rollout_index[key] = task_id
                    self.rollout_tasks[task_id] = RolloutTask(
                        task_id, run_id, item['group_id'], {}, request_digest=item['request_digest'],
                        status='unknown', error=UNKNOWN_OUTCOME)
                    if run:
                        run.rollout_tasks.append(task_id)
            elif kind == 'assign':
                task = self.rollout_tasks[event['task_id']]
                task.worker_id = event['worker_id']
            elif kind == 'gpu_assign':
                task_id, gpu_id = event['task_id'], event['gpu_id']
                run.gpu_task_id = task_id
                self.gpu_tasks[task_id] = GpuTask(task_id, run_id, {}, {}, status='unknown',
                                                  gpu_id=gpu_id, error=UNKNOWN_OUTCOME)
                gpu = self.gpu_pool.get(gpu_id)
                if gpu:
                    gpu.status, gpu.current_task, gpu.current_run = 'busy', task_id, run_id
            elif kind == 'gpu_report':
                self._finish_gpu(self.gpu_tasks[event['task_id']], event, {})
            elif kind == 'cancel':
                self._cancel(run, event['cancelled_at'])
            else:
                raise ValueError('unknown Hub journal event')

        # The existing report stream stays one record per reported attempt.
        # Its recorded status distinguishes completion before cancel from a late report.
        for record in records(self.reports_path):
            task_id = record['task_id']
            task = self.rollout_tasks.get(task_id)
            if task is None:
                if 'report_digest' in record:
                    raise ValueError('missing Hub submission journal for reported task')
                # Legacy reports had no slot key. Do not guess which slot ran.
                task = RolloutTask(task_id, record['run_id'], record['group_id'], {},
                                   worker_id=record['worker_id'])
                self._legacy_groups.add((task.run_id, str(task.group_id)))
                if task.group_id == task_id:
                    self._legacy_groups.add((task.run_id, ''))
                self.rollout_tasks[task_id] = task
            signature = digest(record['result'])
            if (task.worker_id != record['worker_id'] or task.run_id != record['run_id']
                    or task.group_id != record['group_id'] or record.get('report_digest', signature) != signature
                    or (task.report_digest and task.report_digest != signature)):
                raise ValueError('conflicting Hub rollout report journal')
            self._finish_rollout(task, record, signature)

    def _authenticate(self, token: str):
        """Validate hub access token."""
        if self.hub_token is not None and token != self.hub_token:
            raise HubError(401, "unauthorized", "invalid hub token")

    def _scheduler_loop(self):
        """Background scheduler for GPU resource allocation."""
        while self.scheduler_running:
            try:
                self._schedule_pending_runs()
            except Exception as e:
                # Log but don't crash the scheduler
                print(f"Scheduler error: {e}")
            self._stopped.wait(1.0)

    def _schedule_pending_runs(self):
        """Allocate GPU resources to pending runs if available."""
        with self.lock:
            # Include reservations and cancelled leases awaiting a worker report.
            running = sum(g.status != 'idle' for g in self.gpu_pool.values())
            if running >= self.max_concurrent_runs:
                return

            # Find pending runs (FIFO order)
            pending = [
                (r.created_at, run_id, r)
                for run_id, r in self.runs.items()
                if r.status == "pending"
            ]
            pending.sort()

            # Try to schedule each pending run
            for _, run_id, run_info in pending:
                if running >= self.max_concurrent_runs:
                    break

                # A managed plan names the only node allowed to claim it.
                idle_gpu = next((gpu for gpu in self.gpu_pool.values()
                                 if gpu.status == 'idle' and run_info.target_id in (None, gpu.id)), None)
                if idle_gpu is None:
                    continue

                # Create GPU task
                task_id = f"gpu_{secrets.token_hex(8)}"
                gpu_task = GpuTask(
                    task_id=task_id,
                    run_id=run_id,
                    plan=run_info.plan,
                    deployment=run_info.deployment
                )
                self.gpu_tasks[task_id] = gpu_task

                # Reserve GPU and update run
                gpu_task.gpu_id = idle_gpu.id
                idle_gpu.status = "reserved"
                idle_gpu.current_run = run_id
                idle_gpu.current_task = task_id
                run_info.status = "scheduled"
                run_info.gpu_task_id = task_id
                run_info.scheduled_at = time.time()
                running += 1

    def submit_run(self, plan: dict, deployment: dict, *, token: str) -> dict:
        """Submit a new training run to the hub."""
        self._authenticate(token)
        target_id = None
        if not isinstance(plan, dict) or not isinstance(deployment, dict):
            raise HubError(400, 'invalid_request', 'expected a plan and deployment')
        manager = deployment.get('manager', {})
        if manager.get('mode') == 'hub' or plan.get('deployment', {}).get('mode') == 'hub':
            target = deployment.get('gpu_target', {})
            target_id = target.get('id')
            gpu = self.gpu_pool.get(target_id)
            if (self.hub_token is None or not gpu or manager.get('mode') != 'hub'
                    or deployment.get('storage', {}).get('run_root') != str(self.run_root)
                    or manager.get('id') != self.hub_config.get('id')
                    or manager.get('hub_url') != self.hub_config.get('hub_url', '').rstrip('/')
                    or target.get('transport') != 'http_pull' or target.get('source_dir') != gpu.source_dir
                    or target.get('train_python') != gpu.train_python or target.get('expected_gpus') != gpu.expected_gpus
                    or plan.get('deployment', {}).get('config') != deployment
                    or plan.get('native_tasks', {}).get('deployment_digest') != digest(deployment)):
                raise HubError(400, 'invalid_request', 'Hub deployment or GPU target mismatch')

        with self.lock:
            if not self.scheduler_running:
                raise HubError(503, 'hub_stopped', 'Hub is stopping')
            # Check queue capacity
            if sum(r.status not in ('completed', 'failed') for r in self.runs.values()) >= self.run_queue_size:
                raise HubError(503, "queue_full", "hub run queue is at capacity")

            # Generate run ID
            run_id = f"run_{secrets.token_hex(12)}"

            # Create run info
            run_info = RunInfo(
                run_id=run_id, plan=deepcopy(plan), deployment=deepcopy(deployment), target_id=target_id
            )
            self._event('run', run_id=run_id, created_at=run_info.created_at)
            self.runs[run_id] = run_info

            return {
                "schema_version": HUB_SCHEMA,
                "run_id": run_id,
                "status": "submitted",
                "queue_position": sum(
                    1 for r in self.runs.values() if r.status == "pending"
                )
            }

    def query_run(self, run_id: str, *, token: str) -> dict:
        """Query the status of a submitted run."""
        self._authenticate(token)

        with self.lock:
            run_info = self.runs.get(run_id)
            if run_info is None:
                raise HubError(404, "not_found", f"unknown run: {run_id}")

            result = {
                "schema_version": HUB_SCHEMA,
                "run_id": run_id,
                "status": run_info.status,
                "created_at": run_info.created_at
            }

            if run_info.cancelled:
                result['cancelled'] = True
            if run_info.cancelled or run_info.status == 'unknown':
                result['unconfirmed_tasks'] = self._unconfirmed(run_info)
            if run_info.scheduled_at:
                result["scheduled_at"] = run_info.scheduled_at
            if run_info.completed_at:
                result["completed_at"] = run_info.completed_at
            if run_info.error:
                result["error"] = run_info.error
            if run_info.gpu_task_id:
                result["gpu_task_id"] = run_info.gpu_task_id
                if run_info.status == 'running':
                    result['gpu_id'] = self.gpu_tasks[run_info.gpu_task_id].gpu_id
                    result['plan_digest'] = digest(run_info.plan)

            return result

    def cancel_run(self, run_id: str, *, token: str) -> dict:
        """Cancel a pending or running run."""
        self._authenticate(token)

        with self.lock:
            run_info = self.runs.get(run_id)
            if run_info is None:
                raise HubError(404, "not_found", f"unknown run: {run_id}")

            if not run_info.cancelled:
                if run_info.status in ('completed', 'failed'):
                    raise HubError(400, 'invalid_state', 'cannot cancel completed run')
                now = time.time()
                self._event('cancel', run_id=run_id, cancelled_at=now)
                self._cancel(run_info, now)
                self._changed.notify_all()
            return {'run_id': run_id, 'status': 'cancelled',
                    'unconfirmed_tasks': self._unconfirmed(run_info)}

    def _unconfirmed(self, run):
        pending = [key for key in run.rollout_tasks
                   if self.rollout_tasks[key].worker_id is not None and not self.rollout_tasks[key].report_digest]
        gpu_task = self.gpu_tasks.get(run.gpu_task_id)
        if gpu_task and gpu_task.gpu_id is not None and not gpu_task.report_digest and gpu_task.status != 'queued':
            pending.append(gpu_task.task_id)
        return pending

    def _cancel(self, run, now):
        run.cancelled = True
        run.status, run.error, run.completed_at = 'failed', 'cancelled by user', now
        task = self.gpu_tasks.get(run.gpu_task_id)
        if task:
            if task.status == 'queued':
                self._release_gpu(task)
                # There is no worker to reconcile an unclaimed reservation.
                task.gpu_id = None
            task.status, task.error, task.completed_at = 'cancelled', 'cancelled', now
        for task_id in run.rollout_tasks:
            task = self.rollout_tasks[task_id]
            if not task.report_digest:
                self._ready.pop(task_id, None)
                task.status, task.error, task.completed_at = 'cancelled', 'cancelled', now
                task.request = {}

    def hub_status(self, *, token: str) -> dict:
        """Query overall hub status and resource utilization."""
        self._authenticate(token)

        with self.lock:
            gpu_status = {
                "total": len(self.gpu_pool),
                "idle": sum(1 for g in self.gpu_pool.values() if g.status == "idle"),
                "reserved": sum(1 for g in self.gpu_pool.values() if g.status == "reserved"),
                "busy": sum(1 for g in self.gpu_pool.values() if g.status == "busy")
            }

            run_status = {
                "total": len(self.runs),
                "pending": sum(1 for r in self.runs.values() if r.status == "pending"),
                "scheduled": sum(1 for r in self.runs.values() if r.status == "scheduled"),
                "running": sum(1 for r in self.runs.values() if r.status == "running"),
                "completed": sum(1 for r in self.runs.values() if r.status == "completed"),
                "unknown": sum(1 for r in self.runs.values() if r.status == 'unknown'),
                "failed": sum(1 for r in self.runs.values() if r.status == "failed")
            }

            return {
                "schema_version": HUB_SCHEMA,
                "manager_id": self.hub_config.get('id'),
                "token_required": self.hub_token is not None,
                "gpu_ids": list(self.gpu_pool),
                "gpu_pool": gpu_status,
                "runs": run_status,
                "max_concurrent_runs": self.max_concurrent_runs,
                "queue_capacity": self.run_queue_size
            }

    def pull_gpu_task(self, gpu_id: str) -> Optional[dict]:
        """GPU worker pulls next available task."""
        with self.lock:
            gpu = self.gpu_pool.get(gpu_id)
            task = self.gpu_tasks.get(gpu.current_task) if gpu else None
            if not self.scheduler_running or not task or task.status != 'queued':
                return None
            self._event('gpu_assign', run_id=task.run_id, task_id=task.task_id, gpu_id=gpu_id)
            task.status = 'assigned'
            task.assigned_at = time.time()
            gpu.status = 'busy'
            self.runs[task.run_id].status = 'running'
            return {'task_id': task.task_id, 'run_id': task.run_id,
                    'plan': deepcopy(task.plan), 'deployment': deepcopy(task.deployment)}

    def report_gpu_status(self, gpu_id: str, task_id: str, status: dict) -> dict:
        """GPU worker reports task completion or failure."""
        with self.lock:
            task = self.gpu_tasks.get(task_id)
            if not task or task.status == 'queued' or task.gpu_id is None or task.gpu_id != gpu_id:
                raise HubError(404, 'not_found', 'unknown or mismatched task')
            signature = digest(status)
            if task.report_digest and signature != task.report_digest:
                raise HubError(409, 'report_conflict', 'conflicting GPU report')
            if not task.report_digest:
                metadata = dict(task_id=task_id, run_id=task.run_id, success=bool(status.get('success')),
                                reported_at=time.time(), report_digest=signature)
                self._event('gpu_report', **metadata)
                self._finish_gpu(task, metadata, status)
            return {'task_id': task_id, 'acknowledged': True}

    def _release_gpu(self, task):
        gpu = self.gpu_pool.get(task.gpu_id)
        if gpu and gpu.current_task == task.task_id:
            gpu.status = 'idle'
            gpu.current_run = gpu.current_task = gpu.assigned_at = None

    def _finish_gpu(self, task, metadata, status):
        task.report_digest = metadata['report_digest']
        self._release_gpu(task)
        run = self.runs[task.run_id]
        if not run.cancelled:
            task.status = run.status = 'completed' if metadata['success'] else 'failed'
            task.error = run.error = None if metadata['success'] else status.get('error', 'unknown error')
            task.result = status.get('result')
            task.completed_at = run.completed_at = metadata['reported_at']

    def submit_rollout_task(self, run_id: str, group_request: dict) -> dict:
        return self.submit_rollout_tasks(run_id, [group_request])[0]

    def submit_rollout_tasks(self, run_id: str, requests: list[dict]) -> list[dict]:
        """Validate a whole chunk before committing any of its slots."""
        if (not isinstance(run_id, str) or not isinstance(requests, list)
                or not 1 <= len(requests) <= MAX_BATCH_SIZE):
            raise HubError(400, 'invalid_request', f'expected 1..{MAX_BATCH_SIZE} rollout requests')
        prepared = []
        for request in deepcopy(requests):
            if not isinstance(request, dict) or not isinstance(request.get('group_id', ''), (str, int)):
                raise HubError(400, 'invalid_request', 'invalid rollout request or group_id')
            if request.get('run_id', run_id) != run_id:
                raise HubError(400, 'invalid_request', 'conflicting rollout run_id')
            key = digest([run_id, *(str(request.get(k, '')) for k in ('rollout_id', 'group_id', 'slot_id'))])
            prepared.append((key, digest(request), request))

        with self.lock:
            if not self.scheduler_running:
                raise HubError(503, 'hub_stopped', 'Hub is stopping')
            run = self.runs.get(run_id)
            if run and run.cancelled:
                raise HubError(409, 'run_cancelled', 'run is cancelled')
            new, replies = {}, []
            for key, signature, request in prepared:
                task = new.get(key) or self.rollout_tasks.get(self.rollout_index.get(key))
                if task:
                    if task.request_digest != signature:
                        raise HubError(409, 'submit_conflict', 'different request for the same rollout slot')
                    if task.status == 'unknown':
                        raise HubError(409, 'outcome_unknown', UNKNOWN_OUTCOME)
                    replies.append({'task_id': task.task_id, 'status': task.status, 'deduplicated': True})
                    continue
                if (run and run.status == 'unknown') or (run_id, str(request.get('group_id', ''))) in self._legacy_groups:
                    raise HubError(409, 'outcome_unknown', UNKNOWN_OUTCOME)
                task_id = f'rollout_{secrets.token_hex(8)}'
                new[key] = RolloutTask(task_id, run_id, request.get('group_id', task_id), request,
                                       request_digest=signature)
                replies.append({'task_id': task_id, 'status': 'queued'})
            if new:
                self._event('submit', run_id=run_id, tasks=[
                    dict(key=key, task_id=task.task_id, group_id=task.group_id, request_digest=task.request_digest)
                    for key, task in new.items()])
                for key, task in new.items():
                    self.rollout_index[key] = task.task_id
                    self.rollout_tasks[task.task_id] = task
                    self._ready[task.task_id] = task
                    if run:
                        run.rollout_tasks.append(task.task_id)
                if self._sync_waiters:
                    self._available.notify_all()
                else:
                    self._available.notify(len(new))
            return replies

    def _wait(self, condition, predicate, wait_s):
        """Called with the condition's shared state lock held. Excess callers poll normally."""
        try:
            timeout = wait_seconds(wait_s)
        except ValueError as exc:
            raise HubError(400, 'invalid_wait', str(exc)) from exc
        if not timeout or self._waiters >= MAX_WAITERS:
            return False
        self._waiters += 1
        try:
            condition.wait_for(lambda: not self.scheduler_running or predicate(), timeout)
            return self.scheduler_running
        finally:
            self._waiters -= 1

    @staticmethod
    def _round(task):
        request = task.request
        key = (task.run_id, request.get('rollout_id'), request.get('batch_id'), request.get('policy_version'))
        if any(type(part) not in (int, str) or not str(part).strip() for part in key):
            return None
        return key

    def _ready_task(self, pool):
        if not self._ready:
            return None
        if pool is None and not self._sync_leases:
            return next(iter(self._ready.values()))
        # Match before the durable assignment, under the same lock as report.
        # A pool stays in one batch. Other pools may serve unrelated runs.
        active = [self.rollout_tasks[key] for key, owner in self._outstanding.items()
                  if pool or owner]
        for task in self._ready.values():
            batch = self._round(task)
            if pool and batch is None:
                raise HubError(400, 'invalid_request', 'synchronous pull requires a locked round')
            if all(self._round(other) == batch for other in active
                   if task.run_id == other.run_id or self._outstanding[other.task_id] == pool):
                return task
        return None

    def pull_rollout_task(self, worker_id: str, *, wait_s=0, pool=None) -> Optional[dict]:
        """Claim the oldest eligible ready slot exactly once, without scanning history."""
        if not isinstance(worker_id, str):
            raise HubError(400, 'invalid_request', 'invalid rollout worker_id')
        if pool is not None and (not isinstance(pool, str) or len(pool) != 32 or not pool.isalnum()):
            raise HubError(400, 'invalid_request', 'invalid synchronous rollout pool')
        with self._available:
            self._sync_waiters += pool is not None
            try:
                self._wait(self._available, lambda: self._ready_task(pool) is not None, wait_s)
            finally:
                self._sync_waiters -= pool is not None
            task = self._ready_task(pool)
            if not self.scheduler_running or task is None:
                return None
            try:
                self._event('assign', run_id=task.run_id, task_id=task.task_id, worker_id=worker_id)
            except OSError:
                self._available.notify()
                raise
            self._ready.pop(task.task_id)
            self._outstanding[task.task_id] = pool
            self._sync_leases += pool is not None
            task.status = 'assigned'
            task.worker_id = worker_id
            task.assigned_at = time.time()
            request = task.request
        return {'task_id': task.task_id, 'run_id': task.run_id, 'group_id': task.group_id,
                'request': deepcopy(request)}

    def report_rollout_result(self, worker_id: str, task_id: str, result: dict) -> dict:
        """Commit evidence before exposing a terminal state or acknowledging it."""
        if not isinstance(result, dict) or type(result.get('success')) is not bool:
            raise HubError(400, 'invalid_result', 'report requires a boolean success field')
        result = deepcopy(result)
        _check_evidence(result)
        signature = digest(result)
        with self._changed:
            task = self.rollout_tasks.get(task_id)
            if task is None or task.worker_id is None or task.worker_id != worker_id:
                raise HubError(404, 'not_found', 'unknown or mismatched task')
            if task.report_digest and task.report_digest != signature:
                raise HubError(409, 'report_conflict', 'conflicting rollout report')
            if not task.report_digest:
                status = 'completed' if result.get('success') else 'failed'
                error = None if result.get('success') else result.get('error', 'unknown error')
                if task.status == 'cancelled':
                    status, error = task.status, task.error
                record = dict(task_id=task_id, run_id=task.run_id, group_id=task.group_id,
                              worker_id=worker_id, status=status, error=error, result=result,
                              report_digest=signature, reported_at=time.time())
                self._journal.append(self.reports_path, record)
                self._finish_rollout(task, record, signature)
                sync = self._outstanding.pop(task_id, None) is not None
                self._sync_leases -= sync
                if sync or self._sync_waiters:
                    self._available.notify_all()
                self._changed.notify_all()
            return {'task_id': task_id, 'acknowledged': True}

    @staticmethod
    def _finish_rollout(task, record, signature):
        task.status = record['status']
        task.error = record['error']
        task.result = record['result'] if task.status == 'completed' else None
        task.report_digest = signature
        task.completed_at = record['reported_at']

    def watch_rollout_task(self, task_ids: list, worker_id: str, *, wait_s=0, token: str) -> dict:
        """Return only the original worker's lease state, never the request or result."""
        self._authenticate(token)
        if (not isinstance(worker_id, str) or not worker_id.strip() or not isinstance(task_ids, list)
                or len(task_ids) != 1 or not isinstance(task_ids[0], str)):
            raise HubError(400, 'invalid_request', 'expected one task ID and a worker ID')
        with self._changed:
            task = self.rollout_tasks.get(task_ids[0])
            if task is None or task.worker_id != worker_id:
                raise HubError(404, 'not_found', 'unknown or mismatched task')
            # A recovered assignment can still be cancelled. Unknown alone is
            # neither a cancellation nor permission to execute the task again.
            self._wait(self._changed, lambda: task.status == 'cancelled' or bool(task.report_digest), wait_s)
            state = {'status': task.status, 'report_digest': task.report_digest or None}
            return {'worker_id': task.worker_id, 'tasks': {task.task_id: state}}

    def rollout_task_status(self, task_ids: list, *, wait_s=0) -> dict:
        """Wait for any requested terminal state, then snapshot the whole batch."""
        if not isinstance(task_ids, (list, tuple, set)) or not all(isinstance(k, str) for k in task_ids):
            raise HubError(400, 'invalid_request', 'expected a list of task IDs')
        with self._changed:
            tasks = {key: self.rollout_tasks.get(key) for key in task_ids}

            def settled():
                return not tasks or any(t is None or t.status not in ('queued', 'assigned', 'running')
                                        for t in tasks.values())

            waited = self._wait(self._changed, settled, wait_s)
            statuses = {}
            for key, task in tasks.items():
                if task is None:
                    statuses[key] = {'status': 'unknown'}
                    continue
                state = dict(status=task.status, run_id=task.run_id, group_id=task.group_id,
                             result=task.result, error=task.error)
                if task.worker_id is not None:
                    state['report_digest'] = task.report_digest or None
                if task.status in ('unknown', 'cancelled') and task.worker_id is not None:
                    # A durable report proves a worker response, not external cleanup.
                    state.update(worker_id=task.worker_id, worker_reported=bool(task.report_digest),
                                 cleanup_required=True, external_cleanup='unknown')
                statuses[key] = state
        response = {'tasks': deepcopy(statuses)}
        if waited:
            response['long_poll'] = True
        return response


def make_hub_server(hub_manager: HubManager, host: str = "0.0.0.0", port: int = 0,
                    *, max_body_bytes: int = 16 * 1024 * 1024):
    """Create HTTP server for hub control plane."""

    class HubHandler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(120)

        def log_message(self, fmt, *args):
            # Keep one line per request: without it the hub log carried only
            # the startup banner and scheduling was untraceable.
            print("HUB %s %s %s" % (self.command, self.path, fmt % args if args else ""),
                  flush=True)

        def _authenticated_token(self):
            """Authenticate before parsing request data, waiting or changing leases."""
            # Accept either spelling; the clients only ever send one, but a
            # proxy that adds Authorization must not turn a good request into
            # a 401. X-Api-Key wins when both appear.
            token = self.headers.get("x-api-key", "") or self.headers.get("X-Api-Key", "")
            if not token:
                auth = self.headers.get("Authorization", "")
                if auth.startswith("Bearer "):
                    token = auth[7:]
            hub_manager._authenticate(token)
            return token

        def _read_json_body(self):
            """Read and parse JSON request body."""
            if self.headers.get("Transfer-Encoding"):
                raise HubError(400, "invalid_request", "chunked bodies not supported")
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > max_body_bytes:
                raise HubError(400, "invalid_request", "invalid body size")
            return json.loads(self.rfile.read(size))

        def reply(self, status: int, payload: dict):
            """Send JSON response."""
            body = b'' if status == 204 else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                token = self._authenticated_token()
                path = urlsplit(self.path).path

                if path == "/hub/status":
                    result = hub_manager.hub_status(token=token)
                    return self.reply(200, result)

                elif path.startswith("/hub/runs/"):
                    run_id = path.split("/")[-1]
                    result = hub_manager.query_run(run_id, token=token)
                    return self.reply(200, result)

                elif path == "/pull/gpu_task":
                    gpu_id = self.headers.get("X-GPU-ID", "")
                    task = hub_manager.pull_gpu_task(gpu_id)
                    if task is None:
                        return self.reply(204, {})  # No content
                    return self.reply(200, task)

                elif path == ROLLOUT_CAPABILITIES:
                    return self.reply(200, {'max_batch_size': MAX_BATCH_SIZE, 'max_wait_s': MAX_WAIT_S})

                elif path in ('/pull/rollout_task', '/pull/rollout_task/sync'):
                    worker_id = self.headers.get("X-Worker-ID", "")
                    query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                    options = {'wait_s': query['wait_s'][0]} if 'wait_s' in query else {}
                    if path.endswith('/sync'):
                        options['pool'] = self.headers.get('X-Rollout-Pool', '')
                    task = hub_manager.pull_rollout_task(worker_id, **options)
                    if task is None:
                        return self.reply(204, {})
                    return self.reply(200, task)

                else:
                    return self.reply(404, {
                        "error": {"type": "not_found", "message": "endpoint not found"}
                    })

            except HubError as e:
                return self.reply(e.status, {
                    "error": {"type": e.code, "message": str(e)}
                })
            except Exception as e:
                return self.reply(500, {
                    "error": {"type": "internal_error", "message": str(e)}
                })

        def do_POST(self):
            try:
                token = self._authenticated_token()
                path = urlsplit(self.path).path

                if path == "/hub/runs":
                    body = self._read_json_body()
                    result = hub_manager.submit_run(
                        body.get("plan", {}),
                        body.get("deployment", {}),
                        token=token
                    )
                    return self.reply(201, result)

                elif path == "/report/gpu_status":
                    body = self._read_json_body()
                    result = hub_manager.report_gpu_status(
                        body["gpu_id"],
                        body["task_id"],
                        body["status"]
                    )
                    return self.reply(200, result)

                elif path == "/report/rollout_result":
                    body = self._read_json_body()
                    result = hub_manager.report_rollout_result(
                        body["worker_id"],
                        body["task_id"],
                        body["result"]
                    )
                    return self.reply(200, result)

                elif path == "/hub/rollout_tasks/status":
                    body = self._read_json_body()
                    if not isinstance(body, dict):
                        raise HubError(400, 'invalid_request', 'expected a status request')
                    if 'worker_id' in body:
                        result = hub_manager.watch_rollout_task(body.get('task_ids'), body['worker_id'],
                                                                wait_s=body.get('wait_s', 0), token=token)
                    else:
                        result = hub_manager.rollout_task_status(body.get('task_ids', []), wait_s=body.get('wait_s', 0))
                    return self.reply(200, result)

                elif path == '/hub/rollout_tasks/batch':
                    body = self._read_json_body()
                    tasks = hub_manager.submit_rollout_tasks(body.get('run_id'), body.get('requests'))
                    return self.reply(201, {'tasks': tasks})

                elif path == "/hub/rollout_tasks":
                    body = self._read_json_body()
                    result = hub_manager.submit_rollout_task(
                        body["run_id"],
                        body["request"]
                    )
                    return self.reply(201, result)

                else:
                    return self.reply(404, {
                        "error": {"type": "not_found", "message": "endpoint not found"}
                    })

            except HubError as e:
                return self.reply(e.status, {
                    "error": {"type": e.code, "message": str(e)}
                })
            except Exception as e:
                return self.reply(500, {
                    "error": {"type": "internal_error", "message": str(e)}
                })

        def do_DELETE(self):
            try:
                token = self._authenticated_token()
                path = urlsplit(self.path).path

                if path.startswith("/hub/runs/"):
                    run_id = path.split("/")[-1]
                    result = hub_manager.cancel_run(run_id, token=token)
                    return self.reply(200, result)

                else:
                    return self.reply(404, {
                        "error": {"type": "not_found", "message": "endpoint not found"}
                    })

            except HubError as e:
                return self.reply(e.status, {
                    "error": {"type": e.code, "message": str(e)}
                })
            except Exception as e:
                return self.reply(500, {
                    "error": {"type": "internal_error", "message": str(e)}
                })

    class HubServer(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 128

    server = HubServer((host, port), HubHandler)
    return server


if __name__ == "__main__":
    import sys
    import signal

    # Simple CLI for testing
    if len(sys.argv) < 2:
        print("Usage: python -m harborrl.deployment.hub_server <hub_config.yaml>")
        sys.exit(1)

    import yaml
    config_path = Path(sys.argv[1])
    with config_path.open() as f:
        config = yaml.safe_load(f)

    manager_config = config.get("manager", {})

    hub = HubManager(
        hub_config=manager_config,
        run_root=config.get("storage", {}).get("run_root", "/tmp/harborrl"),
        max_concurrent_runs=manager_config.get("max_concurrent_runs", 4),
        run_queue_size=manager_config.get("run_queue_size", 20),
        token_file=manager_config.get("run_token_file")
    )

    server = make_hub_server(
        hub,
        host=manager_config.get("bind", "0.0.0.0"),
        port=manager_config.get("hub_port", 49300)
    )

    print(f"Hub server listening on {server.server_address}")

    def shutdown_handler(signum, frame):
        print("\nShutting down hub server...")
        # shutdown() cannot be called by the serve_forever thread.
        raise SystemExit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    try:
        server.serve_forever()
    finally:
        hub.close()
        server.server_close()

