"""Hardware telemetry and VRAM-aware device selection."""

from __future__ import annotations

import os
import subprocess
from typing import Optional

import psutil

from apexsearch.models import HardwareStatus


def _query_nvidia_smi() -> Optional[dict]:
    """Read GPU metrics from nvidia-smi without requiring pynvml."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 6:
            return None
        return {
            "name": parts[0],
            "vram_total_mb": float(parts[1]),
            "vram_used_mb": float(parts[2]),
            "vram_free_mb": float(parts[3]),
            "gpu_util_percent": float(parts[4]),
            "gpu_temp_c": float(parts[5]),
        }
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return None


def check_torch_cuda() -> tuple[bool, Optional[str]]:
    """Return (cuda_available, device_name) safely even if torch is absent."""
    try:
        import torch

        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
        return False, None
    except Exception:
        return False, None


def resolve_compute_device(requested: str, min_free_vram_mb: int = 900) -> str:
    """Choose 'cuda' or 'cpu' while preventing OOM on 4GB VRAM GPUs."""
    req = requested.lower().strip()
    if req == "cpu":
        return "cpu"

    cuda_ok, _ = check_torch_cuda()
    if not cuda_ok:
        return "cpu"

    if req == "cuda":
        return "cuda"

    # Auto mode: verify enough free VRAM exists before placing another model on GPU
    gpu_info = _query_nvidia_smi()
    if gpu_info and gpu_info["vram_free_mb"] < min_free_vram_mb:
        return "cpu"
    return "cuda"


def free_cuda_cache() -> None:
    """Release unused cached CUDA memory back to the allocator."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_hardware_status(active_llm: str = "", embedding_device: str = "unknown", reranker_device: str = "unknown") -> HardwareStatus:
    """Collect current CPU, RAM, and GPU telemetry."""
    vm = psutil.virtual_memory()
    gpu_info = _query_nvidia_smi()
    cuda_ok, torch_gpu_name = check_torch_cuda()

    return HardwareStatus(
        cpu_cores=os.cpu_count() or 1,
        cpu_percent=psutil.cpu_percent(interval=None),
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_used_gb=round(vm.used / (1024**3), 2),
        ram_percent=vm.percent,
        cuda_available=cuda_ok,
        gpu_name=(gpu_info["name"] if gpu_info else torch_gpu_name),
        vram_total_mb=(gpu_info["vram_total_mb"] if gpu_info else None),
        vram_used_mb=(gpu_info["vram_used_mb"] if gpu_info else None),
        gpu_util_percent=(gpu_info["gpu_util_percent"] if gpu_info else None),
        gpu_temp_c=(gpu_info["gpu_temp_c"] if gpu_info else None),
        embedding_device=embedding_device,
        reranker_device=reranker_device,
        active_llm=active_llm,
    )
