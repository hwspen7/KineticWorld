"""spatial mapping-06: Explicit per-Gaussian provenance tiers, chunk quality summaries, and quality-aware fusion."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import torch


class ObservationQuality(IntEnum):
    """Observation provenance hierarchy (higher value = higher physical measurement reliability)."""

    UNKNOWN = 0
    STALE = 1
    COMPLETED = 2  # Heuristic / geometric completion (never marked as real observation)
    NEURAL_ENHANCED = 3  # Generative refinement output (never marked as real observation)
    INFERRED_FILL = 4  # Road/sky geometric fill (never marked as real observation)
    AI_DEPTH = 5  # Monocular AI depth without direct LiDAR/stereo confirmation
    REAL_SINGLE = 6  # Single direct physical / triangulated measurement
    REAL_CONFIRMED = 7  # Multi-observation confirmed measurement


def is_real_measurement(kind: int | ObservationQuality) -> bool:
    return int(kind) in (ObservationQuality.REAL_SINGLE, ObservationQuality.REAL_CONFIRMED)


@dataclass(frozen=True)
class ChunkQualityStats:
    """Per-chunk point quality summary broken down by observation provenance."""

    total: int = 0
    real_confirmed: int = 0
    real_single: int = 0
    ai_depth: int = 0
    completed: int = 0
    neural_enhanced: int = 0
    inferred_fill: int = 0
    stale: int = 0
    unknown: int = 0
    mean_confidence: float = 0.0
    min_t_seen: float = 0.0
    max_t_seen: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": int(self.total),
            "real_confirmed": int(self.real_confirmed),
            "real_single": int(self.real_single),
            "ai_depth": int(self.ai_depth),
            "completed": int(self.completed),
            "neural_enhanced": int(self.neural_enhanced),
            "inferred_fill": int(self.inferred_fill),
            "stale": int(self.stale),
            "unknown": int(self.unknown),
            "mean_confidence": round(float(self.mean_confidence), 4),
            "min_t_seen": float(self.min_t_seen),
            "max_t_seen": float(self.max_t_seen),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ChunkQualityStats":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def classify_observations_np(
    n_obs: np.ndarray,
    farflag: np.ndarray | None = None,
    t_seen: np.ndarray | None = None,
    t_now: float | None = None,
    min_obs_confirm: float = 2.0,
    stale_age_s: float = 60.0,
    quality_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify points into explicit ObservationQuality codes (uint8) and confidence scores [0, 1]."""
    n = int(len(n_obs))
    if n == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0,), dtype=np.float32)

    n_f = np.asarray(n_obs, dtype=np.float32)
    far_b = (
        np.zeros(n, dtype=bool)
        if farflag is None or len(farflag) != n
        else np.asarray(farflag, dtype=bool)
    )

    kind = np.full((n,), int(ObservationQuality.REAL_SINGLE), dtype=np.uint8)
    kind[n_f <= 0.0] = int(ObservationQuality.UNKNOWN)
    kind[far_b] = int(ObservationQuality.AI_DEPTH)
    confirmed = (~far_b) & (n_f >= float(min_obs_confirm))
    kind[confirmed] = int(ObservationQuality.REAL_CONFIRMED)

    # Confidence scores derived monotonically from provenance & confirmation count
    conf = np.zeros((n,), dtype=np.float32)
    conf[kind == ObservationQuality.UNKNOWN] = 0.05
    conf[kind == ObservationQuality.AI_DEPTH] = np.clip(
        0.35 + 0.05 * n_f[kind == ObservationQuality.AI_DEPTH], 0.35, 0.55
    )
    conf[kind == ObservationQuality.REAL_SINGLE] = 0.65
    conf[confirmed] = np.clip(0.75 + 0.05 * np.minimum(n_f[confirmed], 5.0), 0.75, 1.0)

    if quality_override is not None and len(quality_override) == n:
        ov = np.asarray(quality_override, dtype=np.uint8)
        # Never elevate non-real generated/completed points to REAL_* unless explicitly absent
        non_real = np.isin(
            ov,
            [
                int(ObservationQuality.COMPLETED),
                int(ObservationQuality.NEURAL_ENHANCED),
                int(ObservationQuality.INFERRED_FILL),
            ],
        )
        kind = np.where(non_real, ov, np.where(ov > 0, ov, kind))
        conf[ov == int(ObservationQuality.COMPLETED)] = 0.30
        conf[ov == int(ObservationQuality.NEURAL_ENHANCED)] = 0.28
        conf[ov == int(ObservationQuality.INFERRED_FILL)] = 0.25

    if t_seen is not None and t_now is not None and stale_age_s > 0.0 and len(t_seen) == n:
        age = float(t_now) - np.asarray(t_seen, dtype=np.float64)
        stale_m = (age > float(stale_age_s)) & (kind != int(ObservationQuality.REAL_CONFIRMED))
        kind[stale_m] = int(ObservationQuality.STALE)
        conf[stale_m] = np.minimum(conf[stale_m], 0.20)
        old_conf_m = (age > float(stale_age_s) * 2.0) & (
            kind == int(ObservationQuality.REAL_CONFIRMED)
        )
        conf[old_conf_m] = np.maximum(0.45, conf[old_conf_m] * 0.75)

    return kind, np.clip(conf, 0.0, 1.0).astype(np.float32)


def classify_observations_torch(
    n_obs: torch.Tensor,
    farflag: torch.Tensor | None = None,
    min_obs_confirm: float = 2.0,
    quality_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch GPU/CPU equivalent classifying observations into quality uint8 + confidence float32."""
    n = int(n_obs.shape[0])
    dev = n_obs.device
    if n == 0:
        return torch.zeros((0,), dtype=torch.uint8, device=dev), torch.zeros(
            (0,), dtype=torch.float32, device=dev
        )
    far_b = (
        torch.zeros((n,), dtype=torch.bool, device=dev)
        if farflag is None or len(farflag) != n
        else farflag.bool()
    )
    nf = n_obs.float()
    kind = torch.full((n,), int(ObservationQuality.REAL_SINGLE), dtype=torch.uint8, device=dev)
    kind[nf <= 0.0] = int(ObservationQuality.UNKNOWN)
    kind[far_b] = int(ObservationQuality.AI_DEPTH)
    conf_m = (~far_b) & (nf >= float(min_obs_confirm))
    kind[conf_m] = int(ObservationQuality.REAL_CONFIRMED)

    conf = torch.full((n,), 0.65, dtype=torch.float32, device=dev)
    conf[kind == int(ObservationQuality.UNKNOWN)] = 0.05
    conf[kind == int(ObservationQuality.AI_DEPTH)] = torch.clamp(
        0.35 + 0.05 * nf[kind == int(ObservationQuality.AI_DEPTH)], 0.35, 0.55
    )
    conf[conf_m] = torch.clamp(0.75 + 0.05 * nf[conf_m].clamp(max=5.0), 0.75, 1.0)
    if quality_override is not None and len(quality_override) == n:
        ov = quality_override.to(torch.uint8)
        comp_m = ov == int(ObservationQuality.COMPLETED)
        neur_m = ov == int(ObservationQuality.NEURAL_ENHANCED)
        fill_m = ov == int(ObservationQuality.INFERRED_FILL)
        non_real = comp_m | neur_m | fill_m
        kind = torch.where(non_real, ov, torch.where(ov > 0, ov, kind))
        conf = torch.where(comp_m, torch.full_like(conf, 0.30), conf)
        conf = torch.where(neur_m, torch.full_like(conf, 0.28), conf)
        conf = torch.where(fill_m, torch.full_like(conf, 0.25), conf)
    return kind, conf.clamp(0.0, 1.0)


def compute_chunk_quality_stats(
    kind: np.ndarray,
    conf: np.ndarray,
    t_seen: np.ndarray | None = None,
) -> ChunkQualityStats:
    n = int(len(kind))
    if n == 0:
        return ChunkQualityStats()
    cnts = np.bincount(np.asarray(kind, dtype=np.int64), minlength=8)
    tmin = float(np.min(t_seen)) if t_seen is not None and len(t_seen) else 0.0
    tmax = float(np.max(t_seen)) if t_seen is not None and len(t_seen) else 0.0
    return ChunkQualityStats(
        total=n,
        real_confirmed=int(cnts[ObservationQuality.REAL_CONFIRMED]),
        real_single=int(cnts[ObservationQuality.REAL_SINGLE]),
        ai_depth=int(cnts[ObservationQuality.AI_DEPTH]),
        completed=int(cnts[ObservationQuality.COMPLETED]),
        neural_enhanced=int(cnts[ObservationQuality.NEURAL_ENHANCED]),
        inferred_fill=int(cnts[ObservationQuality.INFERRED_FILL]),
        stale=int(cnts[ObservationQuality.STALE]),
        unknown=int(cnts[ObservationQuality.UNKNOWN]),
        mean_confidence=float(np.mean(conf)) if len(conf) else 0.0,
        min_t_seen=tmin,
        max_t_seen=tmax,
    )
