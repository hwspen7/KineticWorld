"""Device selection shared by all command-line tools: CUDA (NVIDIA GPU) > MPS (Apple Silicon) > CPU."""

from __future__ import annotations

import torch


def pick_device() -> torch.device:
    import os as _os

    _os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.75"
    )
    from kineticworld.runtime.system.memguard import install

    install()  # runaway allocations kill this process, not the (unified-memory) machine
    from kineticworld.runtime.system.thermal import start as thermal_start

    thermal_start()  # pause when hot, stop before the thermal power-off

    torch.set_num_threads(
        int(_os.environ.get("RV_CPU_THREADS", 6))
    )  # less CPU heat (board sensors run hot)
    forced = _os.environ.get("RV_DEVICE")  # cpu | mps | cuda: override the automatic choice
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        # NO TF32 for matmuls: geometry is in city coordinates (~km from the origin) and TF32's 10-bit mantissa
        # gives ~0.8 m projection error at 4 km (scrambled map, vertical-strip renders). Networks get speed from
        # bf16/fp16 autocast instead. TF32 convolutions (cuDNN) are only used by networks, so they stay on.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = True
        # Exhaustive cuDNN algorithm search adds ~18s cold-start per model shape (~35s total) on Windows
        # for negligible steady-state difference on Ada Lovelace; cuDNN 9 heuristics already pick fast kernels.
        torch.backends.cudnn.benchmark = False
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()
