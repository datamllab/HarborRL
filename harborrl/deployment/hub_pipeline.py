"""One Hub lease per isolated rollout process, with a launch-wide generation cap.

Only the supervisor talks to the Hub. Its I/O threads retain the worker/task
pair across child death, never execute attempts and never prefetch a second
lease. Each spawned interpreter owns its executor, gateway and process tree.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
import tempfile
import threading
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from .hub_client import (INITIAL_BACKOFF, MAX_BACKOFF, STATUS_REPORT_TIMEOUT, TASK_PULL_TIMEOUT,
                         RolloutPuller, _prewarm_transformers)
from .hub_protocol import ROLLOUT_CANCELLED, RolloutCancelled

DRAIN_SECONDS = 5
CLEANUP_SECONDS = 10
HEARTBEAT_TIMEOUT = 60


def _heartbeat(pulse):
    parent = mp.parent_process()
    while parent.is_alive():
        pulse.value = time.monotonic()
        time.sleep(1)
    # No supervisor remains to drain the process group.
    if os.name == 'posix':
        os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(1)


def _worker(config, channel, pulse, permits, prewarm, cancel_event=None, agent_gate=None):
    if config.watch_cancel and cancel_event is None:
        raise ValueError('cancellation monitoring requires a shared slot event')
    if os.name == 'posix':
        os.setsid()
    else:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_heartbeat, args=(pulse,), daemon=True).start()
    log = Path(config.log_dir) / 'rollout.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with channel, log.open('a', encoding='utf-8', buffering=1) as stream, \
            redirect_stdout(stream), redirect_stderr(stream):
        print(f'[ROLLOUT] {config.node_id} pid={os.getpid()}')
        puller = RolloutPuller(config, inference_permits=permits)
        puller.agent_gate = agent_gate
        if prewarm:
            _prewarm_transformers()
        channel.send('ready')
        while True:
            try:
                task = channel.recv()
            except EOFError:
                return
            try:
                if cancel_event is None:
                    result = puller._run_task(task)
                else:
                    result = puller._run_task(task, cancel_event=cancel_event)
            except RolloutCancelled:
                channel.send((None, ROLLOUT_CANCELLED))
                continue
            except (Exception, KeyboardInterrupt) as exc:
                # Keep the location for diagnostics without logging request contents.
                frame = traceback.extract_tb(exc.__traceback__)[-1]
                print(f'[ROLLOUT] {type(exc).__name__} at {Path(frame.filename).name}:{frame.lineno}')
                channel.send((None, f'rollout execution failed ({type(exc).__name__})'))
                return
            channel.send((result, None))


def _validate_task(task):
    request = task.get('request') or {}
    if request.get('sandbox') is not None:
        shared = Path(os.environ.get('HARBORRL_SANDBOX_ADMISSION_DIR', ''))
        if not shared.is_absolute() or (shared.exists() and not shared.is_dir()):
            raise ValueError('multi-slot sandbox requires absolute HARBORRL_SANDBOX_ADMISSION_DIR')
    # These components form local and mirrored attempt names. Only the Hub
    # supplies task IDs. The logical training slot is separate from our process.
    if request.get('task_id', task['task_id']) != task['task_id']:
        raise ValueError('conflicting rollout task_id')
    for part in (task['task_id'], str(request.get('slot_id', '0'))):
        if not part or part in ('.', '..') or any(c in part for c in '/\\:\0'):
            raise ValueError('invalid rollout path component')


def _report(puller, task_id, result, error):
    puller._report_confirmed(task_id, success=error is None, result=result, error=error)


def _group_exited(pgid):
    """A signal-zero probe can still find orphans waiting for init to reap them."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    if sys.platform != 'linux':
        return False

    # Only inspect the residual group after SIGKILL. Linux drops file references
    # before publishing zombie state. An empty or unreadable scan proves nothing.
    seen = False
    try:
        for entry in Path('/proc').iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                if os.getpgid(int(entry.name)) != pgid:
                    continue
                # comm may contain spaces, parentheses and non-UTF-8 bytes.
                fields = (entry / 'stat').read_bytes().rsplit(b')', 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            # Fields 3, 5, 6 and 20: state, process group, session and thread count.
            if (fields[0] not in (b'Z', b'X') or int(fields[2]) != pgid
                    or int(fields[3]) != pgid or int(fields[17]) != 1):
                return False
            seen = True
    except (OSError, IndexError, ValueError):
        return False
    return seen


class _Slot:
    def __init__(self, ctx, config, permits, prewarm):
        self.puller = RolloutPuller(config)
        self.pulse = ctx.RawValue('d', time.monotonic())
        self.channel, child = ctx.Pipe()
        # The Hub credential stays in the parent, off the child argv and env.
        args = (replace(config, token=''), child, self.pulse, permits, prewarm)
        # A process event must be shared at spawn, never pickled into a task message.
        self.cancel_event = ctx.Event() if config.watch_cancel else None
        self.gate = None
        if config.prepare_ahead or config.adaptive_rollout:
            from .hub_supply import AgentGate
            self.gate = AgentGate(ctx)
            args += (self.cancel_event, self.gate)
        elif self.cancel_event is not None:
            args += (self.cancel_event,)
        self.process = ctx.Process(target=_worker, name=config.node_id, args=args)
        self.thread = None
        self.job = None
        try:
            self.process.start()
            if os.name == 'nt':
                from .hub_pipeline_windows import ProcessJob
                self.job = ProcessJob(self.process.sentinel)
        except BaseException:
            self.channel.close()
            if self.process.pid is not None:
                self.process.kill()
                self.process.join(2)
            raise
        finally:
            child.close()

    def kill_tree(self):
        if self.job is not None:
            self.job.close()
            return
        pgid = self.process.pid
        if not self.process.is_alive():
            # After join, a process occupying the leader PID belongs to a new
            # owner. An orphaned group can persist without that PID existing.
            try:
                os.getpgid(pgid)
            except ProcessLookupError:
                pass
            else:
                return
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            if self.process.is_alive():  # startup before setsid()
                self.process.kill()
        else:
            return pgid


class RolloutPipeline:
    def __init__(self, config, *, slots, max_inference, prewarm):
        self.config = config
        self.slots = slots
        self.max_inference = max_inference
        self.prewarm = prewarm
        self.running = True
        self.failed = False
        self.stop = threading.Event()
        self.workers = []
        self.window = None

    def _fail(self, slot, reason):
        self.running = False
        self.failed = True
        self.stop.set()
        print(f'[ROLLOUT] {slot.process.name}: {reason}', file=sys.stderr, flush=True)

    def _serve(self, slot):
        puller = slot.puller
        try:
            with slot.channel:
                if slot.channel.recv() != 'ready':
                    raise RuntimeError('slot startup failed')
                backoff = INITIAL_BACKOFF
                while self.running:
                    if self.window and not self.window.reserve(slot.gate, self.stop):
                        break
                    try:
                        task = puller._pull_task() if self.running else None
                        if task:
                            self._execute_lease(slot, task)
                    finally:
                        if self.window:
                            self.window.retire(slot.gate)
                    if not task:
                        if puller.last_pull_waited:
                            backoff = INITIAL_BACKOFF
                            continue
                        self.stop.wait(backoff)
                        backoff = min(MAX_BACKOFF, backoff * 2)
                        continue
                    backoff = INITIAL_BACKOFF
        except Exception as exc:
            self._fail(slot, f'Hub or slot communication failed ({type(exc).__name__})')

    def _execute_lease(self, slot, task):
        puller = slot.puller
        puller.current_task = task['task_id']
        try:
            with puller._watch_cancel(task['task_id'], slot.cancel_event):
                result, error = self._dispatch(slot, task)
                _report(puller, task['task_id'], result, error)
        finally:
            puller.current_task = None

    def _dispatch(self, slot, task):
        if not self.running:
            return None, 'rollout cancelled before execution'
        result = None
        try:
            _validate_task(task)
            slot.channel.send(task)
            result, error = slot.channel.recv()
            if not error and result.get('success') is not True:
                error = 'runner reported a failed terminal'
        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            error = f'rollout slot failed ({type(exc).__name__})'
        # A cooperative cancellation leaves the slot healthy and independent.
        if error and not (error == ROLLOUT_CANCELLED and slot.cancel_event is not None
                          and slot.cancel_event.is_set()):
            self._fail(slot, error)
        return result, error

    def start(self):
        ctx = mp.get_context('spawn')
        permits = ctx.BoundedSemaphore(self.max_inference)
        root = Path(self.config.working_dir or tempfile.gettempdir())
        logs = Path(self.config.log_dir or root)
        pool = uuid4().hex
        launch = 'rollout-' + pool[:12]
        if self.config.prepare_ahead or self.config.adaptive_rollout:
            from .hub_supply import MeasuredPermits, SamplingWindow
            if self.config.adaptive_rollout:
                permits = MeasuredPermits(ctx, permits)
            self.window = SamplingWindow(self.slots, self.max_inference, self.config.prepare_ahead,
                                         self.config.adaptive_rollout, permits)
        print(f'[ROLLOUT] {self.slots} slots, inference cap {self.max_inference}, logs {logs / launch}',
              flush=True)
        try:
            for index in range(self.slots):
                if not self.running:
                    break
                suffix = f'slot-{index}'
                config = replace(self.config, node_id=f'{self.config.node_id}-{suffix}',
                                 working_dir=str(root / launch / suffix), log_dir=str(logs / launch / suffix))
                self.workers.append(_Slot(ctx, config, permits, self.prewarm))
            for slot in self.workers:
                if not self.running:
                    break
                if self.window:
                    slot.puller.sync_pool = pool
                slot.thread = threading.Thread(target=self._serve, args=(slot,), daemon=True,
                                               name=slot.process.name)
                slot.thread.start()
            while self.running:
                for slot in self.workers:
                    if not slot.process.is_alive() or time.monotonic() - slot.pulse.value > HEARTBEAT_TIMEOUT:
                        self._fail(slot, 'process exited or heartbeat expired')
                        break
                if self.window and self.running:
                    self.window.tick(time.monotonic())
                self.stop.wait(0.05)
        finally:
            self.running = False
            self.stop.set()
            if self.window:
                self.window.wake()
            self._drain()
        if self.failed:
            raise RuntimeError('rollout pipeline stopped after a slot failure')

    def _drain(self):
        for slot in self.workers:
            if slot.thread is None:
                slot.channel.close()
        deadline = time.monotonic() + DRAIN_SECONDS
        for slot in self.workers:
            slot.process.join(max(0, deadline - time.monotonic()))
        if os.name == 'posix':
            # Interrupt asyncio.run in the leader first so the existing runner
            # cancellation and sandbox reconciliation finally blocks can run.
            for slot in self.workers:
                if slot.process.is_alive():
                    try:
                        os.kill(slot.process.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
            deadline = time.monotonic() + CLEANUP_SECONDS
            for slot in self.workers:
                slot.process.join(max(0, deadline - time.monotonic()))
        pending = {}
        for slot in self.workers:
            pgid = slot.kill_tree()
            if pgid is not None:
                pending[pgid] = slot
        # join() only covers direct children. Signal all groups first, then
        # share a single deadline without sending further destructive signals.
        deadline = time.monotonic() + CLEANUP_SECONDS
        delay = .001
        while pending:
            pending = {pgid: slot for pgid, slot in pending.items() if not _group_exited(pgid)}
            if not pending:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                for pgid, slot in pending.items():
                    self._fail(slot, f'process group {pgid} exit unconfirmed at cleanup deadline')
                break
            time.sleep(min(delay, remaining))
            delay = min(.1, delay * 2)
        # A GET already on the wire may still assign a lease. Let its owner
        # report cancellation, including the bounded acknowledgement recovery.
        deadline = time.monotonic() + TASK_PULL_TIMEOUT + 3 * STATUS_REPORT_TIMEOUT + 1
        for slot in self.workers:
            slot.process.join(2)
            if slot.thread is not None:
                slot.thread.join(max(0, deadline - time.monotonic()))
                if slot.thread.is_alive():
                    self._fail(slot, 'Hub drain deadline exceeded')
            if slot.process.is_alive():
                self._fail(slot, 'process did not exit')
            else:
                slot.process.close()
