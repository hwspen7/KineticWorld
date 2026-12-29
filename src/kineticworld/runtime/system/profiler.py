"""Per-stage latency profiler.

CPU stages use perf_counter. GPU stages should pass a `sync` callable (torch.cuda.synchronize or
torch.mps.synchronize) until CUDA-event timing lands with the first GPU stage in Phase 1.
"""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Callable

import numpy as np


class Profiler:
    def __init__(self, sync: Callable[[], None] | None = None, window: int = 60):
        self.sync = sync
        self.window = window
        self.samples: dict[str, list[float]] = defaultdict(list)
        self._warmup_idx: dict[str, int] = {}

    @contextmanager
    def stage(self, name: str):
        if self.sync:
            self.sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                self.sync()
            self.samples[name].append((time.perf_counter() - t0) * 1e3)

    def add(self, name: str, ms: float) -> None:
        self.samples[name].append(float(ms))

    def mark_warmup_end(self, force: bool = False) -> None:
        """Mark sample indices separating cold warmup from steady-state measurements."""
        for k, v in self.samples.items():
            if force or k not in self._warmup_idx:
                self._warmup_idx[k] = len(v)

    def recent(self, name: str) -> float:
        """Mean over the last `window` samples, for the HUD."""
        v = self.samples.get(name)
        return float(np.mean(v[-self.window :])) if v else 0.0

    @staticmethod
    def _dist(v: list[float]) -> dict[str, float]:
        return {
            "n": len(v),
            "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)),
            "max": float(np.max(v)),
            "mean": float(np.mean(v)),
        }

    def summary(self) -> dict[str, dict[str, float]]:
        return {k: self._dist(v) for k, v in self.samples.items() if v}

    def steady_state_summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for k, v in self.samples.items():
            s0 = self._warmup_idx.get(k, 0)
            tail = v[s0:]
            if tail:
                out[k] = self._dist(tail)
        return out
