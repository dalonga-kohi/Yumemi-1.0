import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

import psutil

_PROCESS = psutil.Process(os.getpid())


def rss_mb() -> float:
    return _PROCESS.memory_info().rss / 2**20


def snapshot() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    return {
        "rss_mb": round(rss_mb(), 1),
        "cpu_percent": _PROCESS.cpu_percent(interval=None),
        "system_ram_used_pct": vm.percent,
        "threads": _PROCESS.num_threads(),
    }


def gpu_info() -> list[dict[str, str]]:
    if shutil.which("nvidia-smi") is None:
        return []
    query = "name,memory.total,memory.used,driver_version"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    keys = query.split(",")
    return [dict(zip(keys, (v.strip() for v in line.split(",")), strict=False)) for line in out.splitlines() if line]


class ResourceMonitor:
    def __init__(self, emit: Callable[[dict[str, Any]], None], interval_s: float):
        self._emit = emit
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="yumemi-resources", daemon=True)

    def start(self) -> "ResourceMonitor":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self._interval * 2)

    def _loop(self) -> None:
        start = time.perf_counter()
        while not self._stop.wait(self._interval):
            self._emit({"t_s": round(time.perf_counter() - start, 2), **snapshot()})
