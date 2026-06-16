"""System information capture for reproducible CPU benchmarking."""

from __future__ import annotations

import platform
import subprocess
import sys
from typing import Dict

import psutil
import torch


def get_cpu_model() -> str:
    try:
        if platform.system().lower() == "windows":
            out = subprocess.check_output(["wmic", "cpu", "get", "name"], text=True, stderr=subprocess.DEVNULL)
            lines = [line.strip() for line in out.splitlines() if line.strip() and line.strip() != "Name"]
            return lines[0] if lines else platform.processor()
        if platform.system().lower() == "linux":
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


def collect_system_info() -> Dict[str, object]:
    return {
        "platform": platform.platform(),
        "platform_details": platform.uname()._asdict(),
        "python_version": sys.version.replace("\n", " "),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "cpu_model": get_cpu_model(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_available_but_not_used": torch.cuda.is_available(),
    }

