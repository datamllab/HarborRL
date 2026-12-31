"""Optional admission within one Hub pipeline. The supervisor owns all grants."""
import asyncio
import threading
import time


class AgentGate:
    """One handshake per isolated Trial. Reset only after its worker has replied."""

    def __init__(self, ctx):
        self.ready = ctx.RawValue('d')
        self.granted = ctx.RawValue('b')
        self.finished = ctx.RawValue('b')

    def reset(self):
        self.ready.value = self.granted.value = self.finished.value = 0

    async def acquire(self):
        if self.ready.value:
            raise ValueError('duplicate agent start')
        self.ready.value = time.monotonic()
        while not self.granted.value:
            # Cancellable without leaving a blocking thread for the next Trial.
            await asyncio.sleep(.05)

    def release(self):
        if not self.granted.value or self.finished.value:
            raise ValueError('unmatched agent end')
        self.finished.value = 1


class MeasuredPermits:
    """Observe the actual backend critical section, including permit contention."""

    def __init__(self, ctx, permits):
        self.permits = permits
        self.busy = ctx.Value('i')
        self.changed = ctx.RawValue('d')
        self.pressure = ctx.RawValue('d')

    def __enter__(self):
        if not self.permits.acquire(False):
            self.pressure.value = time.monotonic()
            self.permits.acquire()
        with self.busy.get_lock():
            self.busy.value += 1
            self.changed.value = time.monotonic()

    def __exit__(self, kind, *_):
        try:
            with self.busy.get_lock():
                self.busy.value -= 1
                self.changed.value = time.monotonic()
                if kind:
                    self.pressure.value = self.changed.value
        finally:
            self.permits.release()


class SamplingWindow:
    """Limit claims and agent starts separately, inside the existing slot pool."""

    def __init__(self, slots, max_inference, ahead, adaptive, permits):
        if not 0 <= ahead < slots or max_inference < 1:
            raise ValueError('invalid synchronous rollout limits')
        self.slots = slots
        self.ceiling = min(slots, max_inference)
        self.limit = 1 if adaptive else min(slots - ahead, max_inference)
        self.ahead = ahead
        self.adaptive = adaptive
        self.permits = permits
        self.claims = set()
        self.condition = threading.Condition()
        self.updated = time.monotonic()
        self.finished = 0

    def reserve(self, gate, stop):
        with self.condition:
            self.condition.wait_for(lambda: stop.is_set() or (len(self.claims) < self.slots and sum(
                not g.finished.value for g in self.claims) < self.limit + self.ahead))
            if stop.is_set():
                return False
            gate.reset()
            self.claims.add(gate)
            return True

    def retire(self, gate):
        with self.condition:
            self.claims.remove(gate)
            self.finished = sum(g.finished.value for g in self.claims)
            self.condition.notify_all()

    def wake(self):
        with self.condition:
            self.condition.notify_all()

    def tick(self, now):
        # Called by the existing supervisor heartbeat. No timers or extra pulls.
        with self.condition:
            if not self.claims:
                return
            active = sum(g.granted.value and not g.finished.value for g in self.claims)
            previous = self.limit
            if self.adaptive and now - self.updated >= 1:
                # Advisory snapshot only. A dead worker must not strand the
                # supervisor on a process lock. The semaphore remains authoritative.
                demand = self.permits.busy.get_obj().value
                stalled = demand and now - self.permits.changed.value >= 30
                if stalled or self.permits.pressure.value > self.updated or demand >= self.ceiling:
                    self.limit = max(1, self.limit // 2)
                elif active >= self.limit and (not demand or now - self.permits.changed.value < 5):
                    self.limit = min(self.ceiling, self.limit + 1)
                self.updated = now
            ready = sorted((g for g in self.claims if g.ready.value and not g.granted.value),
                           key=lambda g: g.ready.value)
            for gate in ready[:max(0, self.limit - active)]:
                gate.granted.value = 1
            finished = sum(g.finished.value for g in self.claims)
            if self.limit > previous or finished > self.finished:
                self.condition.notify_all()
            self.finished = finished
