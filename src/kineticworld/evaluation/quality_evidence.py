"""Pure-Python render quality evidence checks; no CUDA import, no fabricated defaults."""

from __future__ import annotations

import math
from typing import Any


def finite(value: Any) -> float | None:
    if type(value) not in (float, int):
        return None
    n = float(value)
    return n if math.isfinite(n) else None


def _number(value: Any, low: float, high: float = math.inf) -> bool:
    n = finite(value)
    return n is not None and low <= n <= high


def soak_checks(data: Any) -> dict[str, bool]:
    """Reject stale/incomplete summaries; independently recompute segment drift."""
    s = data if isinstance(data, dict) else {}
    rows = s.get("segments")
    rows_ok = isinstance(rows, list) and len(rows) >= 2 and all(isinstance(r, dict) for r in rows)
    rows = rows if rows_ok else []
    values = [finite(r.get("post_alloc_mib")) for r in rows]
    observed = rows_ok and all(v is not None and v >= 0 for v in values)
    valid_rows = rows_ok and all(
        type(r.get("seg")) is int
        and r["seg"] == i
        and type(r.get("ticks")) is int
        and r["ticks"] > 0
        and _number(r.get("elapsed_s"), 0.0)
        and _number(r.get("reserved_peak_mib"), 0.0001, 12800.0)
        and r.get("residency_errors") == 0
        and type(r.get("residency_errors")) is int
        and r.get("identity_conflicts") == 0
        and type(r.get("identity_conflicts")) is int
        and r.get("causal_violations") == 0
        and type(r.get("causal_violations")) is int
        and r.get("conservation_ok") is True
        for i, r in enumerate(rows)
    )
    elapsed_ok = valid_rows and all(
        rows[i]["elapsed_s"] > rows[i - 1]["elapsed_s"] for i in range(1, len(rows))
    )
    sp = s.get("spatial_verify") or {}
    dy = s.get("dynamic_verify") or {}
    return {
        "minutes": s.get("profile") == "balanced"
        and s.get("mode") == "full"
        and _number(s.get("actual_minutes"), 30.0)
        and elapsed_ok
        and rows[-1]["elapsed_s"] >= 1800.0,
        "post_alloc_drift": bool(
            observed
            and max(values) - min(values) <= 16.0
            and _number(s.get("post_alloc_drift_mib"), 0.0, 16.0)
            and finite(s.get("first_post_alloc_mib")) == values[0]
            and finite(s.get("last_post_alloc_mib")) == values[-1]
            and finite(s.get("max_post_alloc_mib")) == max(values)
            and finite(s.get("post_alloc_drift_mib")) == round(max(values) - min(values), 3)
        ),
        "vram": bool(valid_rows and _number(s.get("max_reserved_mib"), 0.0001, 12800.0)),
        "integrity": bool(
            valid_rows
            and type(s.get("segments_completed")) is int
            and s["segments_completed"] == len(rows)
            and type(s.get("total_ticks")) is int
            and s["total_ticks"] == sum(r["ticks"] for r in rows)
            and all(
                s.get(k) is True
                for k in (
                    "zero_residency_errors",
                    "zero_identity_conflicts",
                    "zero_causal_violations",
                    "world_integrity_verified",
                    "all_conservation_ok",
                )
            )
            and isinstance(sp, dict)
            and all(
                sp.get(k) is True
                for k in ("all_checksums_verified", "manifest_complete", "conservation_ok")
            )
            and type(sp.get("verified_points")) is int
            and sp["verified_points"] > 0
            and isinstance(dy, dict)
            and dy.get("has_dynamic") is True
        ),
    }


def heldout_nonregression(visual: Any) -> bool:
    """Use existing frozen thresholds, not mere presence of visual JSON."""
    if not isinstance(visual, dict):
        return False
    base, balanced = visual.get("p9_baseline_heldout"), visual.get("balanced")
    if not all(isinstance(r, dict) for r in (base, balanced)):
        return False
    if not (base.get("held_out_cam") and base["held_out_cam"] == balanced.get("held_out_cam")):
        return False
    for row in (base, balanced):
        if not (type(row.get("n_frames")) is int and row["n_frames"] > 0):
            return False
        if not all(
            _number(row.get(k), 0.000001)
            for k in ("full_psnr_db", "static_psnr_db", "dynamic_psnr_db", "depth_l1_m")
        ):
            return False
        if not all(
            _number(row.get(k), -1.0, 1.0) for k in ("full_ssim", "static_ssim", "dynamic_ssim")
        ):
            return False
    return (
        balanced["full_psnr_db"] >= base["full_psnr_db"]
        and balanced["full_ssim"] >= base["full_ssim"]
        and balanced["depth_l1_m"] <= base["depth_l1_m"]
    )
