"""Cooperative priority GPU execution arbiter for single-GPU runtime reliability runtime.

Prevents destructive SM/L2/WDDM contention when heavy background geometry
(e.g. Depth-Anything-V2-Large) and foreground rendering (compose + Difix)
share one GPU. Foreground render acquires priority access; background geometry
executes in bounded microbatches/stages and cleanly yields whenever a render
frame is waiting, overlapping CPU work with GPU execution without stalling.
"""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Iterator

import torch


class GPUArbiter:
    """Thread-safe cooperative GPU slot arbiter giving strict priority to render."""

    def __init__(
        self,
        enabled: bool = True,
        sync_before_yield: bool = False,
        max_yields_per_geo: int = 0,
        wait_timeout_s: float = 1.5,
        min_slice_s: float = 0.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.sync_before_yield = bool(sync_before_yield)
        self.max_yields_per_geo = max(0, int(max_yields_per_geo))
        self.wait_timeout_s = max(0.01, float(wait_timeout_s))
        self.min_slice_s = max(0.0, float(min_slice_s))
        self._slice_entered_at: float = 0.0
        self._cv = threading.Condition()
        self._active: str | None = None
        self._geo_owner: int | None = None
        self._geo_timed_out_owner: int | None = None
        self._geo_depth: int = 0
        self._slice_yields: int = 0
        self._render_waiting: int = 0
        self.geo_yields: int = 0
        self.geo_yield_wait_ms: float = 0.0
        self.render_wait_ms: float = 0.0

    def render_waiting(self) -> bool:
        return self._render_waiting > 0

    @contextlib.contextmanager
    def render_guard(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        deadline = t0 + self.wait_timeout_s
        acquired = False
        with self._cv:
            self._render_waiting += 1
            try:
                while self._active is not None:
                    if (
                        self._active == "geo"
                        and self._geo_owner is not None
                        and self._geo_owner == self._geo_timed_out_owner
                    ):
                        break
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        if self._active == "geo":
                            self._geo_timed_out_owner = self._geo_owner
                        break
                    self._cv.wait(timeout=rem)
                if self._active is None:
                    self._active = "render"
                    acquired = True
            finally:
                self._render_waiting -= 1
        self.render_wait_ms += (time.perf_counter() - t0) * 1e3
        try:
            yield
        finally:
            if acquired:
                with self._cv:
                    if self._active == "render":
                        self._active = None
                    self._cv.notify_all()

    @contextlib.contextmanager
    def geo_slice(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        tid = threading.get_ident()
        with self._cv:
            if self._active == "geo" and self._geo_owner == tid:
                self._geo_depth += 1
                reentrant = True
            else:
                reentrant = False
                if self._active is not None or self._render_waiting > 0:
                    t_w0 = time.perf_counter()
                    while self._active is not None or self._render_waiting > 0:
                        self._cv.wait()
                    self.geo_yield_wait_ms += (time.perf_counter() - t_w0) * 1e3
                self._active = "geo"
                self._geo_owner = tid
                self._geo_depth = 1
                self._slice_yields = 0
                self._slice_entered_at = time.perf_counter()
        try:
            yield
        finally:
            with self._cv:
                if reentrant:
                    self._geo_depth -= 1
                else:
                    self._geo_depth = 0
                    if self._geo_timed_out_owner == tid:
                        self._geo_timed_out_owner = None
                    self._geo_owner = None
                    if self._active == "geo":
                        self._active = None
                    self._cv.notify_all()

    def checkpoint(self, dev: torch.device | None = None) -> None:
        """Yield GPU slot cleanly between microbatches/stages if render is waiting."""
        if not self.enabled or self._render_waiting <= 0:
            return
        if (
            self.min_slice_s > 0.0
            and (time.perf_counter() - self._slice_entered_at) < self.min_slice_s
        ):
            return
        tid = threading.get_ident()
        with self._cv:
            if (
                self._active != "geo"
                or self._geo_owner != tid
                or self._render_waiting <= 0
                or self._slice_yields >= self.max_yields_per_geo
            ):
                return
        if self.sync_before_yield and dev is not None and dev.type == "cuda":
            torch.cuda.current_stream(dev).synchronize()
        t0 = time.perf_counter()
        with self._cv:
            if (
                self._active != "geo"
                or self._geo_owner != tid
                or self._slice_yields >= self.max_yields_per_geo
            ):
                return
            saved_depth = self._geo_depth
            self._slice_yields += 1
            self._geo_depth = 0
            self._geo_owner = None
            self._active = None
            self.geo_yields += 1
            self._cv.notify_all()
            while self._active is not None or self._render_waiting > 0:
                self._cv.wait()
            self._active = "geo"
            self._geo_owner = tid
            self._geo_depth = saved_depth
            self._slice_entered_at = time.perf_counter()
        self.geo_yield_wait_ms += (time.perf_counter() - t0) * 1e3
