"""Bounded histograms with explicit approximate quantiles."""
import bisect
import math
from collections import Counter

BOUNDS = [0.0] + [2 ** (index / 8) for index in range(-160, 161)]


class Distribution:
    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.minimum = None
        self.maximum = None
        self.buckets = Counter()

    def add(self, value):
        if type(value) not in (int, float) or not math.isfinite(value):
            return
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(value, self.minimum)
        self.maximum = value if self.maximum is None else max(value, self.maximum)
        self.buckets[bisect.bisect_left(BOUNDS, value)] += 1

    def summary(self):
        result = {"count": self.count, "sum": self.total, "min": self.minimum, "max": self.maximum,
                  "mean": self.total / self.count if self.count else None,
                  "quantiles": "log_histogram_upper_bound"}
        for label, fraction in (("p50", .5), ("p90", .9), ("p95", .95), ("p99", .99)):
            result[label] = None
            accumulated = 0
            for index, count in sorted(self.buckets.items()):
                accumulated += count
                if self.count and accumulated >= math.ceil(self.count * fraction):
                    result[label] = min(BOUNDS[index], self.maximum) if index < len(BOUNDS) else self.maximum
                    break
        return result
