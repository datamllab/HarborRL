"""Optional host sampling with no CUDA context creation."""
import shutil
import subprocess
import threading
import time
from pathlib import Path

from .events import current, emit_event, scope


class ResourceSampler:
    def __init__(self):
        self.context = current()
        self.interval = self.context["settings"]["resource_sampler"]["interval_sec"]
        self.stop = threading.Event()
        self.thread = None

    def sample(self):
        metrics = {"process_cpu_sec": time.process_time()}
        try:
            fields = Path("/proc/self/status").read_text().splitlines()
            metrics["rss_bytes"] = int(next(line.split()[1] for line in fields if line.startswith("VmRSS:"))) * 1024
        except (OSError, StopIteration, ValueError):
            pass
        if self.context["root"]:
            metrics["disk_free_bytes"] = shutil.disk_usage(self.context["root"]).free
        emit_event("resource.host", attributes=metrics)
        executable = shutil.which("nvidia-smi")
        if executable:
            try:
                result = subprocess.run([executable, "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                                         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
                for line in result.stdout.splitlines():
                    values = [float(value.strip()) for value in line.split(",")]
                    if len(values) == 4:
                        emit_event("resource.gpu", attributes=dict(zip(
                            ("gpu_index", "utilization_percent", "used_mib", "total_mib"), values)))
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass

    def _run(self):
        with scope(**self.context):
            while not self.stop.is_set():
                try:
                    self.sample()
                except Exception:
                    pass
                self.stop.wait(self.interval)

    def __enter__(self):
        if self.interval and self.context["settings"]["mode"] != "off":
            self.thread = threading.Thread(target=self._run, daemon=True, name="harborrl-profile-resources")
            self.thread.start()
        return self

    def __exit__(self, *exception):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=4)
