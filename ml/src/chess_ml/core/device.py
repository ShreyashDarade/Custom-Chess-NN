"""Device selection: Apple Silicon MPS -> CUDA -> Intel XPU -> CPU, with safe fallbacks."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch


def mps_available() -> bool:
    return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()


def xpu_available() -> bool:
    """Intel GPUs (Arc, Core Ultra / Iris Xe graphics) through PyTorch's XPU backend (needs an XPU build of torch)."""
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def resolve_device(preferred: str | None = "auto") -> torch.device:
    """Return the best available device honouring an explicit preference when it is usable."""
    pref = (preferred or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "mps" and mps_available():
        return torch.device("mps")
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "xpu" and xpu_available():
        return torch.device("xpu")
    if mps_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if xpu_available():
        return torch.device("xpu")
    return torch.device("cpu")


def configure_torch_threads(num_threads: int = 0) -> int:
    """Pin intra-op threads (0 = keep torch default). Returns the active thread count."""
    if num_threads > 0:
        torch.set_num_threads(num_threads)
    return torch.get_num_threads()


def accelerator_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device) / 2**20
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory() / 2**20
    if device.type == "xpu" and xpu_available():
        return torch.xpu.memory_allocated(device) / 2**20
    return 0.0
