"""Memory guard: protects the host from runaway allocations.

Caps the PyTorch CUDA allocator and monitors Linux system memory when available. The watchdog exits the process if free memory drops below the configured floor. RV_GPU_MEM_FRAC and RV_MIN_FREE_GB override the defaults.
"""

from __future__ import annotations

import os
import sys
import threading
import time

_installed = False


def _mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return 1e9


def install(frac: float | None = None, min_free_gb: float | None = None) -> None:
    global _installed
    if _installed:
        return
    _installed = True
    env_frac = os.environ.get("RV_GPU_MEM_FRAC")
    min_free_gb = (
        float(os.environ.get("RV_MIN_FREE_GB", 14)) if min_free_gb is None else min_free_gb
    )
    try:
        import torch

        if torch.cuda.is_available():
            if frac is None:
                if env_frac is not None:
                    frac = float(env_frac)
                else:
                    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    # Preserve different memory headroom policies for smaller and larger devices.
                    frac = 0.90 if total_gb < 32.0 else 0.55
            if frac < 1.0:
                torch.cuda.set_per_process_memory_fraction(frac)
    except Exception as e:  # noqa: BLE001
        print(f"[memguard] could not cap the CUDA allocator: {e}", file=sys.stderr)
    if not os.path.exists("/proc/meminfo") or min_free_gb <= 0:
        return

    def watch() -> None:
        while True:
            avail = _mem_available_gb()
            if avail < min_free_gb:
                sys.stderr.write(
                    f"\n[memguard] system memory nearly exhausted ({avail:.1f} GB free < {min_free_gb} GB): "
                    f"killing pid {os.getpid()} to protect the machine\n"
                )
                sys.stderr.flush()
                os._exit(137)
            time.sleep(0.25)

    threading.Thread(target=watch, name="memguard", daemon=True).start()
