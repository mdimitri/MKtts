from __future__ import annotations

import shutil
import subprocess
import time
from typing import Any

import psutil


def _query_nvidia_smi() -> dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        return {
            "gpu_available": False,
            "gpu_name": "Unavailable",
            "gpu_util": 0.0,
            "gpu_mem_used_mb": 0.0,
            "gpu_mem_total_mb": 0.0,
            "gpu_temp_c": 0.0,
            "gpu_power_w": 0.0,
        }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        return {
            "gpu_available": True,
            "gpu_name": parts[0],
            "gpu_util": _safe_float(parts[1]),
            "gpu_mem_used_mb": _safe_float(parts[2]),
            "gpu_mem_total_mb": _safe_float(parts[3]),
            "gpu_temp_c": _safe_float(parts[4]),
            "gpu_power_w": _safe_float(parts[5]),
        }
    except Exception:
        return {
            "gpu_available": False,
            "gpu_name": "Query Error",
            "gpu_util": 0.0,
            "gpu_mem_used_mb": 0.0,
            "gpu_mem_total_mb": 0.0,
            "gpu_temp_c": 0.0,
            "gpu_power_w": 0.0,
        }


def _safe_float(val: str) -> float:
    try:
        return float(val)
    except ValueError:
        return 0.0


def sample_system_telemetry() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    gpu = _query_nvidia_smi()
    return {
        "ts": time.time(),
        "cpu_util": round(psutil.cpu_percent(interval=None), 1),
        "cpu_cores": psutil.cpu_count(logical=True),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_percent": round(vm.percent, 1),
        **gpu,
    }
