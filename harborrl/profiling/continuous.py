"""Run-wide device, scheduler and clock observations, including unscoped workers."""
from bisect import bisect_left
from collections import defaultdict


class ContinuousSummary:
    def __init__(self, full_timeline=True):
        self.full_timeline = full_timeline
        self.queue_count = 0
        self.gpu = {}
        self.queue = []
        self.clocks = defaultdict(list)
        self.anchors = {}
        self.missing = {}

    def add(self, event):
        stage = event['stage']
        proc = event['process']
        attrs = event.get('attributes', {})
        host = proc.get('worker')
        if 'clock_mapping' in event:
            self.anchors[proc['session']] = {'worker': host, 'session': proc['session'], **event['clock_mapping']}
        if stage == 'clock.reference':
            self.clocks[host].append({'worker': host, 'session': proc['session'], **attrs})
        if stage == 'resource.gpu_process':
            key = (host, proc['role'], attrs['gpu_index'])
            row = self.gpu.setdefault(key, {'worker': host, 'role': key[1], 'gpu_index': key[2],
                                      'busy_process_sec': None, 'covered_process_sec': 0.0, 'sample_count': 0})
            row['sample_count'] += attrs['sample_count']
            if attrs['covered_sec'] > 0 and 'busy_sec' in attrs:
                row['covered_process_sec'] += attrs['covered_sec']
                row['busy_process_sec'] = (row['busy_process_sec'] or 0) + attrs['busy_sec']
        if stage == 'engine.scheduler':
            self.queue_count += 1
            if not self.full_timeline:
                self.queue.clear()
            self.queue.append({'worker': host, 'session': proc['session'], 'pid': proc['pid'], 'rank': proc['rank'],
                               'monotonic_sec': event['monotonic_time'], 'time_utc': event['time_utc'], **attrs})
        if stage in ('resource.capability', 'engine.capability', 'clock.reference') and 'missing_reason' in attrs:
            key = (host, proc['role'], attrs.get('gpu_index'), attrs.get('capability', stage), attrs['missing_reason'])
            self.missing[key] = {'worker': host, 'role': proc['role'], **attrs}

    def summary(self, full=True):
        # Repeated live publication keeps the full raw timeline in the journals.
        references = {}
        for host, points in self.clocks.items():
            ordered = sorted(points, key=lambda p: p['anchor_monotonic_sec'])
            references[host] = ([p['anchor_monotonic_sec'] for p in ordered], ordered)
        queue = []
        for row in self.queue if full else self.queue[-1:]:
            stamps, points = references.get(row['worker'], ([], []))
            t = row['monotonic_sec']
            i = bisect_left(stamps, t)
            near = points[max(0, i - 1):i + 1]
            point = min(near, key=lambda p: abs(p['anchor_monotonic_sec'] - t)) if near else None
            unified = None
            if point and abs(t - point['anchor_monotonic_sec']) <= 90 and 'reference_minus_local_sec' in point:
                unified = point['local_unix_sec'] + point['reference_minus_local_sec'] + (t - point['anchor_monotonic_sec'])
            queue.append({**row, 'reference_unix_sec': unified})
        return {'gpu_busy_by_role': list(self.gpu.values()),
                'gpu_missing_reason': None if any(r['covered_process_sec'] for r in self.gpu.values()) else 'no_covered_pid_samples',
                'queue_timeline': sorted(queue, key=lambda row: row['time_utc']), 'queue_sample_count': self.queue_count,
                'queue_missing_reason': None if self.queue else 'no_scheduler_snapshots',
                'clock_mappings': list(self.anchors.values()),
                'clock_references': [p for _, points in references.values() for p in (points if full else points[-1:])],
                'missing': list(self.missing.values())}
