"""AI Agent Healthcheck — NVIDIA GPU diagnostics via nvidia-smi.

Read-only inspection only. Does not modify GPU settings or restart drivers.
Handles missing NVIDIA drivers/utilities gracefully.
"""

from __future__ import annotations

import os
import shutil
import math
import subprocess
from typing import Any, Optional


def nvidia_smi_available() -> bool:
    """Return True if nvidia-smi is installed and executable."""
    return shutil.which("nvidia-smi") is not None


def inspect_gpus() -> list[dict[str, Any]]:
    """Inspect all NVIDIA GPUs using nvidia-smi.

    Returns a list of per-GPU dicts. Returns an empty list when nvidia-smi
    is not available or produces no parseable output.
    """
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []

    query = (
        "index,name,utilization.gpu,memory.total,memory.used,memory.free,"
        "temperature.gpu,driver_version"
    )
    cmd = [
        os.path.abspath(executable),
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            env={key: value for key, value in os.environ.items()
                 if key.upper() in {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "PATHEXT", "PROGRAMFILES",
                                    "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE"}},
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []

    if result.returncode != 0:
        return []

    gpus: list[dict[str, Any]] = []
    for line in result.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "utilization_percent": _to_float(parts[2]),
                "vram_total_mb": _to_float(parts[3]),
                "vram_used_mb": _to_float(parts[4]),
                "vram_free_mb": _to_float(parts[5]),
                "temperature_celsius": _to_float(parts[6]),
                "driver_version": parts[7],
                "observed": True,
            })
        except (ValueError, IndexError):
            continue
    return gpus


def _to_float(value: str) -> Optional[float]:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def gpu_summary() -> dict[str, Any]:
    """Return a top-level GPU diagnostic summary dict."""
    gpus = inspect_gpus()
    return {
        "nvidia_smi_available": nvidia_smi_available(),
        "gpu_count": len(gpus),
        "gpus": gpus,
    }
