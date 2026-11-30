"""Harbor 0.23 lifecycle normalization without relying on nonexistent hooks."""
import time

from .events import emit_event


class TrialTimings:
    def __init__(self):
        self.started = {}
        self.published = set()

    def event(self, name):
        name = name.lower().replace('-', '_')
        now = time.perf_counter()
        transitions = {'agent_start': 'environment_and_setup', 'agent_end': 'agent',
                       'end': 'verification_and_cleanup', 'cancel': 'verification_and_cleanup'}
        stage = transitions.get(name)
        if stage in self.started:
            self._end(stage, now, 'error' if name == 'cancel' else 'end')
        stages = {'environment_start': 'environment_and_setup', 'agent_start': 'agent',
                  'verification_start': 'verification_and_cleanup'}
        if name in stages:
            self.started[stages[name]] = now
        emit_event('harbor.lifecycle', attributes={'event': name})

    def result(self, result):
        for name in ('environment_setup', 'agent_setup', 'agent_execution', 'verifier'):
            timing = getattr(result, name, None)
            start, stop = getattr(timing, 'started_at', None), getattr(timing, 'finished_at', None)
            if start is not None and stop is not None and name not in self.published:
                self.published.add(name)
                emit_event('harbor.result.' + name, 'end', duration_sec=(stop - start).total_seconds(),
                           attributes={'clock': 'harbor_wall_clock'})

    def _end(self, stage, now, state):
        emit_event('harbor.' + stage, state, duration_sec=now - self.started.pop(stage),
                   attributes={'status': 'complete' if state == 'end' else 'incomplete'})

    def close(self):
        for stage in list(self.started):
            self._end(stage, time.perf_counter(), 'error')
