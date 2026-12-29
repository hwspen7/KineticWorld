"""render quality Explicit Operating Profiles & Pareto Frontier Configuration Helpers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

PROFILES: dict[str, dict[str, Any]] = {
    "maximum_quality": {
        "refine_every": 1,
        "refine_wh": [1024, 576],
        "depth_fusion_long_side": 756,
        "geometry_hz": 6,
        "async_geo_max_lag_s": 0.35,
        "voxel_m": 0.035,
        "object_voxel_m": 0.025,
        "lod_mode": "quality_preserving",
        "spatial_streaming": True,
        "spatial_world": True,
        "stab_feedback": 0.15,
        "stab_soft_alpha": 0.45,
        "stab_static_gamma": 0.0,
    },
    "balanced": {
        "refine_every": 3,
        "refine_wh": [768, 432],
        "depth_fusion_long_side": 560,
        "geometry_hz": 6,
        "async_geo_max_lag_s": 0.45,
        "voxel_m": 0.04,
        "object_voxel_m": 0.025,
        "lod_mode": "adaptive",
        "spatial_streaming": True,
        "spatial_world": True,
        "stab_feedback": 0.15,
        "stab_soft_alpha": 0.45,
        "stab_static_gamma": 0.0,
    },
    "maximum_performance": {
        "refine_every": 4,
        "refine_wh": [768, 432],
        "depth_fusion_long_side": 476,
        "geometry_hz": 6,
        "async_geo_max_lag_s": 0.60,
        "voxel_m": 0.045,
        "object_voxel_m": 0.03,
        "lod_mode": "adaptive",
        "spatial_streaming": True,
        "spatial_world": True,
        "stab_feedback": 0.15,
        "stab_soft_alpha": 0.45,
        "stab_static_gamma": 0.0,
    },
}


def normalize_profile_name(name: str | None) -> str | None:
    if not name:
        return None
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "max_quality": "maximum_quality",
        "quality": "maximum_quality",
        "default": "balanced",
        "fast": "maximum_performance",
        "max_performance": "maximum_performance",
        "performance": "maximum_performance",
    }
    key = aliases.get(key, key)
    if key not in PROFILES:
        raise ValueError(
            f"Unknown P11 operating profile: {name!r}; expected one of {tuple(PROFILES)}"
        )
    return key


def apply_operating_profile(cfg: dict[str, Any], profile: str | None = None) -> dict[str, Any]:
    """Return a copy of cfg with an explicit render quality operating profile applied (without mutating matched YAML)."""
    out = deepcopy(cfg)
    pname = normalize_profile_name(cfg.get("operating_profile") if profile is None else profile)
    if pname is None:
        return out
    out["operating_profile"] = pname
    out.update(deepcopy(PROFILES[pname]))
    return out
