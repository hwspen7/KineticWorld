"""Lightweight context dataclasses for the live KineticWorld pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any

import numpy as np
import torch

from kineticworld.mapping.stream_map import Gaussians


@dataclass
class SceneAddons:
    """Optional scene layers, ego-car geometry, and appearance/texture helpers."""

    app_cache: Any = None
    mosaic: Any = None
    sky_pano: Any = None
    completion: Any = None
    ego_pbr: Any = None
    car_xyz: torch.Tensor | None = None
    car_rgb: torch.Tensor | None = None
    car_rad: torch.Tensor | None = None
    tex_memory: Any = None
    streamer: Any = None


@dataclass
class FrameGeometry:
    """Per-frame gathered Gaussians and dynamic/completion slices."""

    g: Gaussians
    n_static: int
    n_dyn: int
    dyn_xyz: torch.Tensor
    mov_xyz_d: torch.Tensor
    mov_rgb_d: torch.Tensor
    mov_rad_d: torch.Tensor
    n_compl: int


@dataclass
class FrameContext:
    """Per-tick camera pose, intrinsics, timestamps, and held-out view metadata."""

    fs: Any
    fs_full: Any
    t: float
    t_ref: float | None
    T_we: np.ndarray
    T_ego_cam: np.ndarray
    K_t: torch.Tensor
    T_cw: torch.Tensor
    W: int
    H: int
    view_ok: bool = False
    T_ego_cam_real: np.ndarray | None = None
    view_scale: float | None = None
    view_y0: int | None = None
    scene: Any = None
    causal_input: Any = None
    prediction_ts_ns: int | None = None
    prediction_age_ms: float = 0.0
    extrapolation_clamped: bool = False
    runtime_state: str = "RUNNING"


@dataclass
class AsyncGeoBuffer:
    """Thread-safe double buffer for `(snap, tex_views, t_ref, ground_rgb)` and async telemetry."""

    snap: Any
    tex_views: Any = None
    t_ref: float | None = None
    ground_rgb: Any = None
    consumed: int = 0
    skipped: int = 0
    age_max_ms: float = 0.0
    _last_skip_t: float = -1e9
    lock: threading.Lock = field(default_factory=threading.Lock)

    def read(self) -> tuple[Any, Any, float | None, Any]:
        """Atomically read the latest published `(snap, tex_views, t_ref, ground_rgb)`."""
        with self.lock:
            return self.snap, self.tex_views, self.t_ref, self.ground_rgb

    def publish(self, result, tick_t: float | None = None) -> tuple[bool, float, float | None]:
        """Publish a completed `GeometryUpdater.run` result and return `(updated, geo_ms, t_ref)`."""
        new_snap, gc, new_t_ref, new_tex, geo_ms = result
        with self.lock:
            if new_snap is not None:
                self.snap = new_snap
                self.tex_views = new_tex
                self.t_ref = new_t_ref
                if gc is not None:
                    self.ground_rgb = (
                        gc if self.ground_rgb is None else 0.9 * self.ground_rgb + 0.1 * gc
                    )
                self.consumed += 1
                if tick_t is not None and new_t_ref is not None:
                    self.age_max_ms = max(self.age_max_ms, float((tick_t - new_t_ref) * 1e3))
            return new_snap is not None, float(geo_ms), new_t_ref

    def record_skip(self, t: float | None = None, min_interval_s: float = 0.0) -> bool:
        """Record a skipped geometry trigger, optionally throttled by `min_interval_s`."""
        with self.lock:
            if t is not None and min_interval_s > 0.0 and (t - self._last_skip_t) < min_interval_s:
                return False
            self.skipped += 1
            if t is not None:
                self._last_skip_t = float(t)
            return True

    def stats(self, enabled: bool) -> dict[str, Any]:
        with self.lock:
            return {
                "enabled": bool(enabled),
                "consumed": int(self.consumed),
                "skipped": int(self.skipped),
                "age_max_ms": round(float(self.age_max_ms), 2),
            }
