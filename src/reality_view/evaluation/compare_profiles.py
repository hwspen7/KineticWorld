#!/usr/bin/env python
"""render quality-09 Pareto Frontier Sweep Across Operating Profiles & Intermediate Configurations."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.runtime.pipeline.profiles import PROFILES  # noqa: E402
from reality_view.evaluation import visual_quality, qualify_runtime  # noqa: E402

DEFAULT_LOG = Path(
    os.environ.get(
        "RV_TEST_LOG", "E:/Development/Datasets/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"
    )
)
RUNS_DIR = ROOT / "runs"

CANDIDATES: list[tuple[str, dict[str, Any]]] = [
    (
        "matched_default",
        {"spatial_world": True, "spatial_streaming": True, "lod_mode": "quality_preserving"},
    ),
    ("maximum_quality", dict(PROFILES["maximum_quality"])),
    (
        "pareto_mid_hq",
        {
            "refine_every": 1,
            "refine_wh": [896, 512],
            "depth_fusion_long_side": 616,
            "geometry_hz": 6,
            "async_geo_max_lag_s": 0.40,
            "voxel_m": 0.04,
            "object_voxel_m": 0.025,
            "lod_mode": "quality_preserving",
            "spatial_streaming": True,
            "spatial_world": True,
            "stab_feedback": 0.15,
            "stab_soft_alpha": 0.45,
            "stab_static_gamma": 0.0,
        },
    ),
    ("balanced", dict(PROFILES["balanced"])),
    (
        "pareto_mid_r2",
        {
            "refine_every": 2,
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
    ),
    ("maximum_performance", dict(PROFILES["maximum_performance"])),
]


def _video_check(run_dir: Path) -> dict[str, Any]:
    vc = subprocess.run(
        [sys.executable, str(ROOT / "src/reality_view/evaluation/video_check.py"), str(run_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    txt = vc.stdout.strip()
    out: dict[str, Any] = {"raw": txt}
    import re

    m_mean = re.search(r"mean\s+([0-9.]+)", txt)
    m_far = re.search(r"far half\s+([0-9.]+)%", txt)
    m_near = re.search(r"near half\s+([0-9.]+)%", txt)
    m_p20 = re.search(r"popping>20:\s+([0-9.]+)%", txt)
    if m_mean:
        out["flicker_mean"] = float(m_mean.group(1))
    if m_far:
        out["pop10_far_pct"] = float(m_far.group(1))
    if m_near:
        out["pop10_near_pct"] = float(m_near.group(1))
    if m_p20:
        out["pop20_pct"] = float(m_p20.group(1))
    return out


def _is_pareto_dominated(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True if b strictly dominates or matches a on both throughput (valid_rendered_fps) and held-out SSIM."""
    fps_a, fps_b = float(a["valid_rendered_fps"]), float(b["valid_rendered_fps"])
    ssim_a, ssim_b = float(a["heldout"]["full_ssim"]), float(b["heldout"]["full_ssim"])
    return (fps_b >= fps_a and ssim_b >= ssim_a) and (fps_b > fps_a or ssim_b > ssim_a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--ticks", type=int, default=100)
    ap.add_argument("--eval_ticks", type=int, default=80)
    ap.add_argument("--out", default=str(RUNS_DIR / "p11_pareto_summary.json"))
    args = ap.parse_args()

    os.environ["RV_THERMAL"] = "0"
    log_path = Path(args.log).expanduser().resolve()
    rows: list[dict[str, Any]] = []

    for name, ov in CANDIDATES:
        run_ov = dict(ov)
        run_ov["max_ticks"] = int(args.ticks)
        print(f"[pareto] running {name} ({args.ticks}t follow)...", flush=True)
        res = qualify_runtime._run_one(
            f"p11_pareto_{name}_{args.ticks}",
            log_path,
            cfg_overrides=run_ov,
            record=True,
            tour=False,
            fresh_subprocess=True,
        )
        rdir = Path(res["run_dir"])
        m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        vc = _video_check(rdir)
        shutil.rmtree(rdir, ignore_errors=True)

        print(f"[pareto] running {name} ({args.eval_ticks}t held-out)...", flush=True)
        vis = visual_quality.evaluate_pairs(
            ROOT,
            log_path,
            max_ticks=int(args.eval_ticks),
            hold_cam="ring_front_left",
            out_tag=f"pareto_{name}",
            cfg_overrides=ov,
        )
        # Clean up extra sample dirs created for non-official pareto tags
        shutil.rmtree(RUNS_DIR / f"p11_visual_pareto_{name}", ignore_errors=True)

        row = {
            "name": name,
            "official_profile": name in PROFILES,
            "config": ov,
            "ticks": int(args.ticks),
            "achieved_rate_hz": float(res["achieved_rate_hz"]),
            "steady_state_render_fps": float(res["steady_state_render_fps"]),
            "valid_rendered_fps": float(res["valid_rendered_fps"]),
            "render_p50_ms": float(res["render_p50_ms"]),
            "geometry_p50_ms": float(res["geometry_p50_ms"]),
            "cuda_reserved_mib": float(res["cuda_reserved_mib"]),
            "cuda_alloc_mib": float(res["cuda_alloc_mib"]),
            "static_gaussians": int(res["static_gaussians"]),
            "dynamic_gaussians": int(res["dynamic_gaussians"]),
            "geo_published": int(res["geo_published"]),
            "conservation_ok": bool(res["conservation_ok"]),
            "sensor_to_display_p50_ms": float(
                m.get("p6_runtime", {})
                .get("wall_latency_ms", {})
                .get("sensor_to_display", {})
                .get("p50", 0.0)
            ),
            "temporal": vc,
            "heldout": vis,
        }
        rows.append(row)
        print(
            f"[pareto] {name}: fps={row['valid_rendered_fps']:.2f} r_p50={row['render_p50_ms']:.1f}ms "
            f"g_p50={row['geometry_p50_ms']:.1f}ms vram={row['cuda_reserved_mib']:.0f}MiB "
            f"ssim={vis['full_ssim']:.4f} pop20={vc.get('pop20_pct', -1)}%",
            flush=True,
        )

    for r in rows:
        r["pareto_frontier"] = not any(
            _is_pareto_dominated(r, other) for other in rows if other["name"] != r["name"]
        )

    payload = {
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_log": str(log_path),
        "ticks": int(args.ticks),
        "eval_ticks": int(args.eval_ticks),
        "candidates": rows,
        "frontier_names": [r["name"] for r in rows if r["pareto_frontier"]],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Pareto summary -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
