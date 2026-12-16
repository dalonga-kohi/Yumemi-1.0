import importlib.metadata
import os
import platform
import subprocess
import sys
from typing import Any

import psutil

from yumemi.paths import project_root
from yumemi.tracing.resources import gpu_info

_TRACKED_PACKAGES = ("yumemi", "numpy", "pyarrow", "tokenizers", "huggingface-hub", "datasketch", "torch")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=project_root(), capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def git_state() -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {"commit": _git("rev-parse", "HEAD"), "branch": _git("branch", "--show-current"), "dirty": bool(status)}


def package_versions() -> dict[str, str]:
    versions = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def capture() -> dict[str, Any]:
    return {
        "argv": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpus": gpu_info(),
        "git": git_state(),
        "packages": package_versions(),
    }
