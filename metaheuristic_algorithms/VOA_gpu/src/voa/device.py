"""Device and precision selection, synchronisation and environment reporting.

Everything in this package runs on any PyTorch device: ``cuda`` (the target of the study),
``cpu`` (the same batched code without a GPU: separates the gain of restructuring the algorithm
from the gain of the hardware) and ``mps`` (Apple GPUs, float32 only; used for local smoke tests).
"""
from __future__ import annotations

import platform
import sys
import time
from typing import Dict, Optional

import torch

DTYPES = {"float64": torch.float64, "float32": torch.float32}


def resolve_device(name: str = "auto") -> torch.device:
    """``auto`` picks cuda, then mps, then cpu. ``cuda:1`` etc. are accepted."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False. Check the "
                           "driver and that the installed torch wheel was built with CUDA "
                           f"(torch.version.cuda = {torch.version.cuda!r}).")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available on this machine.")
    return dev


def supports_float64(device: torch.device) -> bool:
    """Whether the device computes in float64 (Apple MPS does not)."""
    return device.type != "mps"


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    """The torch dtype named ``name`` (float64 | float32), checked against the device."""
    try:
        dtype = DTYPES[name]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}; choose from {sorted(DTYPES)}") from None
    if dtype == torch.float64 and not supports_float64(device):
        raise ValueError(f"{device.type} does not support float64; use --dtype float32")
    return dtype


def synchronize(device: torch.device) -> None:
    """Wait for the device's queued work (CUDA, MPS) so that wall-clock timings are complete."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class Timer:
    """Wall-clock timer that waits for queued device work before reading the clock."""

    def __init__(self, device: torch.device):
        self.device = device
        self.seconds = 0.0

    def __enter__(self) -> "Timer":
        synchronize(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        synchronize(self.device)
        self.seconds = time.perf_counter() - self._t0


def free_memory_bytes(device: torch.device) -> Optional[int]:
    """Free device memory, counting what PyTorch's caching allocator holds but no tensor uses.

    Without ``empty_cache()`` the blocks cached by an earlier, larger run count as used: on a 16 GB
    T4 this cut the float32 1000D batches from 30 runs to 5 after the float64 ones."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info(device)
        return int(free)
    return None


def environment_info(device: Optional[torch.device] = None) -> Dict[str, object]:
    """Hardware and software description stored in every ``metadata.json``."""
    import numpy as np

    info: Dict[str, object] = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(), "mps_available": torch.backends.mps.is_available(),
        "cpu_threads": torch.get_num_threads(),
    }
    if torch.cuda.is_available():
        idx = device.index if (device is not None and device.type == "cuda" and device.index is not None) else 0
        props = torch.cuda.get_device_properties(idx)
        info.update({
            "cuda_device": props.name, "cuda_capability": f"{props.major}.{props.minor}",
            "cuda_memory_gb": round(props.total_memory / 2**30, 2),
            "cuda_multiprocessors": props.multi_processor_count,
            "cudnn": torch.backends.cudnn.version(), "cuda_device_count": torch.cuda.device_count(),
        })
        try:
            import subprocess
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            info["nvidia_driver"] = out.stdout.strip().splitlines()[0] if out.returncode == 0 else None
        except Exception:  # nvidia-smi missing is not an error
            info["nvidia_driver"] = None
    if device is not None:
        info["device"] = str(device)
    return info
