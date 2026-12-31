"""Run-wide device, scheduler and clock observations, including unscoped workers."""
import math
from bisect import bisect_left
from collections import defaultdict


def reference_time(references, host, timestamp):
    stamps, points = references.get(host, ([], []))
    i = bisect_left(stamps, timestamp)
    near = points[max(0, i - 1):i + 1]
    if near:
        point = min(near, key=lambda p: abs(p['anchor_monotonic_sec'] - timestamp))
        delta = timestamp - point['anchor_monotonic_sec']
        if (abs(delta) <= 90 and 'reference_minus_local_sec' in point and 'missing_reason' not in point
                and point.get('clock') == 'chrony_ntp'):
            corrected = point['local_unix_sec'] + point['reference_minus_local_sec'] + delta
            return corrected if math.isfinite(corrected) else None
    return None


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
            for key in ('anchor_monotonic_sec', 'local_unix_sec', 'reference_minus_local_sec'):
                if (key in attrs or key == 'anchor_monotonic_sec') and (
                        type(attrs.get(key)) not in (int, float) or not math.isfinite(attrs[key])):
                    raise ValueError('invalid clock reference')
            if 'reference_minus_local_sec' in attrs and 'local_unix_sec' not in attrs:
                raise ValueError('missing local clock reference')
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

    def references(self):
        references = {}
        for host, points in self.clocks.items():
            ordered = sorted(points, key=lambda p: p['anchor_monotonic_sec'])
            references[host] = ([p['anchor_monotonic_sec'] for p in ordered], ordered)
        return references

    def summary(self, full=True, references=None):
        # Repeated live publication keeps the full raw timeline in the journals.
        if references is None:
            references = self.references()
        queue = []
        for row in self.queue if full else self.queue[-1:]:
            unified = reference_time(references, row['worker'], row['monotonic_sec'])
            queue.append({**row, 'reference_unix_sec': unified})
        return {'gpu_busy_by_role': list(self.gpu.values()),
                'gpu_missing_reason': None if any(r['covered_process_sec'] for r in self.gpu.values()) else 'no_covered_pid_samples',
                'queue_timeline': sorted(queue, key=lambda row: row['time_utc']), 'queue_sample_count': self.queue_count,
                'queue_missing_reason': None if self.queue else 'no_scheduler_snapshots',
                'clock_mappings': list(self.anchors.values()),
                'clock_references': [p for _, points in references.values() for p in (points if full else points[-1:])],
                'missing': list(self.missing.values())}
