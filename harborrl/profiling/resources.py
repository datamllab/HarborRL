"""Background device sampling. Device-wide load and per-PID SM samples stay separate."""
import atexit
import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .events import current, emit_event, scope


def clock_reference():
    """chronyd's signed estimate to add to this host's CLOCK_REALTIME."""
    attrs = {"missing_reason": "synchronized_chrony_reference_not_exposed"}
    try:
        text = subprocess.run(["chronyc", "-n", "tracking"], capture_output=True, text=True,
                              timeout=1, check=True, env={**os.environ, "LC_ALL": "C"}).stdout
        match = re.search(r"System time\s*:\s*([\d.eE+-]+) seconds (slow|fast) of NTP time", text)
        if match and re.search(r"Leap status\s*:\s*Normal", text):
            attrs = {"reference_minus_local_sec": float(match[1]) * (1 if match[2] == "slow" else -1),
                     "clock": "chrony_ntp"}
            for key, label in (("root_delay_sec", "Root delay"), ("root_dispersion_sec", "Root dispersion")):
                field = re.search(label + r"\s*:\s*([\d.eE+-]+) seconds", text)
                if field:
                    attrs[key] = float(field[1])
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    before = time.perf_counter()
    attrs["local_unix_sec"] = time.time()
    after = time.perf_counter()
    attrs.update(anchor_monotonic_sec=(before + after) / 2, read_uncertainty_sec=(after - before) / 2)
    emit_event("clock.reference", attributes=attrs)


class ResourceSampler:
    def __init__(self):
        self.context = current()
        self.interval = self.context["settings"]["resource_sampler"]["interval_sec"]
        self.stop = threading.Event()
        self.thread = None
        self.reported = set()
        self.previous = {}
        self.cursor = {}
        self.start_us = time.time_ns() // 1000
        self.pid = os.getpid()

    def missing(self, reason, index=None):
        if (reason, index) not in self.reported:
            self.reported.add((reason, index))
            emit_event("resource.capability", attributes={"capability": "gpu_utilization", "gpu_index": index,
                        "missing_reason": reason})

    def process_gpu(self, nvml, handle, index):
        cursor = self.cursor.get(index, self.start_us)
        samples = nvml.nvmlDeviceGetProcessUtilization(handle, cursor)
        busy = covered = 0.0
        count = 0
        for sample in sorted(samples, key=lambda item: item.timeStamp):
            stamp = sample.timeStamp
            self.cursor[index] = max(stamp, self.cursor.get(index, cursor))
            if sample.pid != self.pid or stamp <= cursor or not 0 <= sample.smUtil <= 100:
                continue
            previous = self.previous.get(index)
            if previous is not None and stamp > previous:
                # NVML reports recent utilization. Do not bridge a device idle/reset gap.
                seconds = (stamp - previous) / 1e6
                if seconds <= 2:
                    covered += seconds
                    busy += seconds * sample.smUtil / 100
            self.previous[index] = stamp
            cursor = stamp
            count += 1
        if count:
            attrs = {"gpu_index": index, "sample_count": count, "covered_sec": covered}
            if covered:
                attrs["busy_sec"] = busy
            emit_event("resource.gpu_process", attributes=attrs)
        else:
            self.missing("pid_sample_not_exposed", index)

    def host(self):
        metrics = {"process_cpu_sec": time.process_time()}
        try:
            fields = Path("/proc/self/status").read_text().splitlines()
            metrics["rss_bytes"] = int(next(line.split()[1] for line in fields if line.startswith("VmRSS:"))) * 1024
        except (OSError, StopIteration, ValueError):
            pass
        if self.context["root"]:
            metrics["disk_free_bytes"] = shutil.disk_usage(self.context["root"]).free
        emit_event("resource.host", attributes=metrics)

    def node_fallback(self):
        if shutil.which("nvidia-smi"):
            result = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
            for line in result.stdout.splitlines():
                index, util, used, total = map(float, line.split(","))
                emit_event("resource.gpu", attributes={"gpu_index": int(index), "utilization_percent": util,
                                                      "used_mib": used, "total_mib": total})

    def _run(self):
        with scope(**self.context):
            nvml = None
            try:
                import pynvml
                pynvml.nvmlInit()
                nvml = pynvml
            except Exception as exc:  # NVML-specific initialization errors
                self.missing(type(exc).__name__)
            driver = self.context["role"] == "driver"
            next_clock = 0.0
            try:
                while not self.stop.is_set():
                    start = time.monotonic()
                    try:
                        if start >= next_clock:
                            clock_reference()
                            next_clock = start + 60
                        if driver:
                            self.host()
                            if nvml is None:
                                self.node_fallback()
                        if nvml:
                            devices = nvml.nvmlDeviceGetCount()
                            if not devices:
                                self.missing("no_visible_gpu")
                            for index in range(devices):
                                try:
                                    handle = nvml.nvmlDeviceGetHandleByIndex(index)
                                    if driver:
                                        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                                        emit_event("resource.gpu", attributes={"gpu_index": index,
                                            "utilization_percent": nvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                                            "used_mib": memory.used / 2**20, "total_mib": memory.total / 2**20})
                                    else:
                                        self.process_gpu(nvml, handle, index)
                                except nvml.NVMLError as exc:
                                    self.missing(type(exc).__name__, index)
                    except Exception as exc:
                        self.missing(type(exc).__name__)
                    self.stop.wait(max(0, start + self.interval - time.monotonic()))
            finally:
                if nvml:
                    nvml.nvmlShutdown()

    def __enter__(self):
        if self.interval and self.context["settings"]["mode"] != "off" and not self.context.get("disabled"):
            self.thread = threading.Thread(target=self._run, daemon=True, name="harborrl-profile-resources")
            self.thread.start()
        return self

    def __exit__(self, *exception):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=4)


_samplers = {}
_lock = threading.Lock()


def start_process_sampler():
    ctx = current()
    if not ctx["root"] or ctx["settings"]["mode"] == "off" or ctx.get("disabled"):
        return None
    key = (os.getpid(), ctx["root"], ctx["role"], ctx["rank"])
    with _lock:
        if key not in _samplers:
            _samplers[key] = [ResourceSampler().__enter__(), 0]
        _samplers[key][1] += 1
    return key


@contextmanager
def process_sampling():
    key = start_process_sampler()
    try:
        yield
    finally:
        if key:
            with _lock:
                entry = _samplers[key]
                entry[1] -= 1
                if not entry[1]:
                    _samplers.pop(key)[0].__exit__()


@atexit.register
def _stop_samplers():
    for key, (sampler, _) in list(_samplers.items()):
        if key[0] == os.getpid():
            sampler.__exit__()
