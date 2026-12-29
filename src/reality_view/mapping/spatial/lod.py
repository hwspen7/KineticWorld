"""spatial mapping-03: Deterministic multi-resolution Gaussian LOD generation and distance-hysteresis selection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

LOD_HIGH = 0
LOD_MEDIUM = 1
LOD_COARSE = 2


@dataclass(frozen=True)
class ChunkLODTier:
    """Single resolution tier stored in chunk-local coordinates (float32 offsets relative to chunk origin)."""

    level: int
    local_xyz: np.ndarray  # (M, 3) float32
    rgb: np.ndarray  # (M, 3) uint8
    radius: np.ndarray  # (M,) float16
    confidence: np.ndarray  # (M,) float32


@dataclass(frozen=True)
class ChunkLODMetadata:
    """Compact summary of point counts per LOD level for budget & streaming planning."""

    n_lod0: int
    n_lod1: int
    n_lod2: int

    def count_for(self, level: int) -> int:
        if level <= 0:
            return int(self.n_lod0)
        if level == 1:
            return int(self.n_lod1)
        return int(self.n_lod2)

    def to_dict(self) -> dict[str, int]:
        return {"lod0": int(self.n_lod0), "lod1": int(self.n_lod1), "lod2": int(self.n_lod2)}

    @classmethod
    def from_dict(cls, d: dict) -> "ChunkLODMetadata":
        return cls(
            n_lod0=int(d.get("lod0", 0)),
            n_lod1=int(d.get("lod1", 0)),
            n_lod2=int(d.get("lod2", 0)),
        )


def aggregate_lod_np(
    local_xyz: np.ndarray,
    rgb_u8: np.ndarray,
    radius: np.ndarray,
    confidence: np.ndarray | None,
    voxel_m: float,
    scale_factor: float,
    level: int,
) -> ChunkLODTier:
    """Deterministically downsample Gaussians inside a chunk without touching source LOD0 arrays."""
    n = int(len(local_xyz))
    if n == 0:
        return ChunkLODTier(
            level=level,
            local_xyz=np.zeros((0, 3), dtype=np.float32),
            rgb=np.zeros((0, 3), dtype=np.uint8),
            radius=np.zeros((0,), dtype=np.float16),
            confidence=np.zeros((0,), dtype=np.float32),
        )
    cell = float(voxel_m) * float(scale_factor)
    ijk = np.floor(local_xyz.astype(np.float64) / cell).astype(np.int64)
    # Signed 20-bit per axis fits > +/- 500k voxels (far beyond any chunk dimension)
    sh = np.clip(ijk + (1 << 19), 0, (1 << 20) - 1)
    keys = (sh[:, 0] << 40) | (sh[:, 1] << 20) | sh[:, 2]
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    uniq_mask = np.empty(n, dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = ks[1:] != ks[:-1]
    starts = np.nonzero(uniq_mask)[0]
    m = int(len(starts))
    inv = np.cumsum(uniq_mask) - 1

    conf_f = (
        np.ones((n,), dtype=np.float64)
        if confidence is None
        else np.maximum(np.asarray(confidence, dtype=np.float64), 0.05)
    )
    w_ord = conf_f[order]
    w_sum = np.bincount(inv, weights=w_ord, minlength=m)
    w_safe = np.maximum(w_sum, 1e-6)

    xyz_ord = local_xyz[order].astype(np.float64)
    out_xyz = np.empty((m, 3), dtype=np.float32)
    for ax in range(3):
        out_xyz[:, ax] = (
            np.bincount(inv, weights=xyz_ord[:, ax] * w_ord, minlength=m) / w_safe
        ).astype(np.float32)

    rgb_ord = rgb_u8[order].astype(np.float64)
    out_rgb = np.empty((m, 3), dtype=np.uint8)
    for ch in range(3):
        vals = np.bincount(inv, weights=rgb_ord[:, ch] * w_ord, minlength=m) / w_safe
        out_rgb[:, ch] = np.clip(np.round(vals), 0, 255).astype(np.uint8)

    # Conservative radius aggregation: cover merged footprint so neighboring chunks show zero cracks.
    rad_ord = radius[order].astype(np.float64)
    rad_max = np.maximum.reduceat(rad_ord, starts)
    counts = np.bincount(inv, minlength=m).astype(np.float64)
    min_cov_r = cell * 0.55 * np.minimum(1.25, np.sqrt(np.maximum(counts, 1.0)) * 0.5)
    out_rad = np.maximum(rad_max, min_cov_r).astype(np.float16)

    out_conf = (np.maximum.reduceat(w_ord, starts)).astype(np.float32)
    return ChunkLODTier(
        level=level, local_xyz=out_xyz, rgb=out_rgb, radius=out_rad, confidence=out_conf
    )


def build_chunk_lods(
    local_xyz: np.ndarray,
    rgb_u8: np.ndarray,
    radius: np.ndarray,
    confidence: np.ndarray | None,
    voxel_m: float,
    lod1_scale: float = 2.5,
    lod2_scale: float = 7.0,
) -> dict[int, ChunkLODTier]:
    """Generate LOD 1 (medium) and LOD 2 (coarse) while keeping LOD 0 source untouched."""
    t1 = aggregate_lod_np(local_xyz, rgb_u8, radius, confidence, voxel_m, lod1_scale, LOD_MEDIUM)
    t2 = aggregate_lod_np(
        t1.local_xyz,
        t1.rgb,
        t1.radius,
        t1.confidence,
        voxel_m * lod1_scale,
        lod2_scale / lod1_scale,
        LOD_COARSE,
    )
    return {LOD_MEDIUM: t1, LOD_COARSE: t2}


class LODSelector:
    """Distance + screen-projection + GPU budget LOD selector with anti-thrash hysteresis."""

    def __init__(
        self,
        lod1_dist_m: float = 55.0,
        lod2_dist_m: float = 120.0,
        hysteresis_m: float = 10.0,
        min_proj_px_lod0: float = 1.6,
        min_proj_px_lod1: float = 0.65,
    ) -> None:
        self.lod1_dist_m = float(lod1_dist_m)
        self.lod2_dist_m = float(lod2_dist_m)
        self.hysteresis_m = float(hysteresis_m)
        self.min_proj_px_lod0 = float(min_proj_px_lod0)
        self.min_proj_px_lod1 = float(min_proj_px_lod1)
        self._prev_level: dict[object, int] = {}

    def select(
        self,
        key: object,
        dist_m: float,
        focal_px: float = 900.0,
        voxel_m: float = 0.025,
        mode: str = "quality_preserving",
        gpu_budget_pressure: float = 0.0,
    ) -> int:
        """Select LOD tier. Strictly returns LOD 0 (full fidelity) when mode == 'quality_preserving'."""
        if mode == "quality_preserving":
            self._prev_level[key] = LOD_HIGH
            return LOD_HIGH

        # Adaptive LOD mode: factor distance, projected voxel pixel footprint, and residency pressure
        eff_dist = float(dist_m) * (1.0 + 0.5 * max(0.0, min(1.0, float(gpu_budget_pressure))))
        proj_px = (float(voxel_m) * float(focal_px)) / max(1.0, float(dist_m))
        prev = self._prev_level.get(key, LOD_HIGH)
        h = self.hysteresis_m * 0.5

        if prev == LOD_HIGH:
            if eff_dist >= self.lod2_dist_m + h:
                lvl = LOD_COARSE
            elif eff_dist >= self.lod1_dist_m + h or proj_px < self.min_proj_px_lod0 * 0.85:
                lvl = LOD_MEDIUM
            else:
                lvl = LOD_HIGH
        elif prev == LOD_MEDIUM:
            if eff_dist <= self.lod1_dist_m - h and proj_px >= self.min_proj_px_lod0 * 1.15:
                lvl = LOD_HIGH
            elif eff_dist >= self.lod2_dist_m + h or proj_px < self.min_proj_px_lod1 * 0.85:
                lvl = LOD_COARSE
            else:
                lvl = LOD_MEDIUM
        else:  # prev == LOD_COARSE
            if eff_dist <= self.lod1_dist_m - h and proj_px >= self.min_proj_px_lod0 * 1.15:
                lvl = LOD_HIGH
            elif eff_dist <= self.lod2_dist_m - h and proj_px >= self.min_proj_px_lod1 * 1.15:
                lvl = LOD_MEDIUM
            else:
                lvl = LOD_COARSE

        self._prev_level[key] = lvl
        return lvl

    def reset(self) -> None:
        self._prev_level.clear()
