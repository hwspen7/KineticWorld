#!/usr/bin/env python
"""render quality-01 Reproducible Baseline Profiler: GPU/CPU telemetry, stage breakdown, and kernel micro-profiles."""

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

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.cli import capture as run_live  # noqa: E402

DEFAULT_LOG = Path(
    os.environ.get(
        "RV_TEST_LOG", "E:/Development/Datasets/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"
    )
)
DEFAULT_P9_319 = ROOT / "runs" / "20261225_235625_p9_av2_dynamic_319" / "metrics.json"
RUNS_DIR = ROOT / "runs"


def _nvidia_smi_snapshot() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,pstate",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "memory_total_mib": float(parts[2]),
            "memory_free_mib": float(parts[3]),
            "temperature_c": float(parts[4]),
            "power_draw_w": float(parts[5]),
            "power_limit_w": float(parts[6]),
            "clock_sm_mhz": float(parts[7]),
            "clock_mem_mhz": float(parts[8]),
            "pstate": parts[9],
        }
    except Exception as exc:
        return {"error": str(exc)}


def _capability_inventory() -> dict[str, Any]:
    def _has_mod(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    return {
        "python_exe": sys.executable,
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        ),
        "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        "packages": {
            "numba": _has_mod("numba"),
            "scipy": _has_mod("scipy"),
            "tensorrt": _has_mod("tensorrt"),
            "onnxruntime": _has_mod("onnxruntime"),
            "triton": _has_mod("triton"),
            "flash_attn": _has_mod("flash_attn"),
            "xformers": _has_mod("xformers"),
        },
    }


def _microprofile_kernels(dev: torch.device) -> dict[str, Any]:
    if dev.type != "cuda":
        return {}
    out: dict[str, Any] = {}
    from reality_view.native.cuda_boxes_ops import cuda_boxes_aabb_mask, cuda_boxes_carve_mask
    from reality_view.rendering.gaussian.raster_metal import render

    # 1. Rasterize benchmark at ~4M Gaussians (matched typical static view)
    torch.manual_seed(0)
    n_pts = 4_000_000
    xyz = (torch.rand(n_pts, 3, device=dev) - 0.5) * torch.tensor([60.0, 60.0, 8.0], device=dev)
    xyz[:, 0] += 25.0
    rgb = torch.rand(n_pts, 3, device=dev)
    rad = torch.full((n_pts,), 0.04, device=dev)
    K = torch.tensor([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]], device=dev)
    T_cw = torch.tensor(
        [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.5], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        device=dev,
    )

    for _ in range(3):
        render(
            xyz,
            rgb,
            rad,
            K,
            T_cw,
            1280,
            720,
            max_radius_px=5,
            fill_holes=2,
            near=2.0,
            count_visible=False,
        )
    torch.cuda.synchronize(dev)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(15):
        ev0.record()
        render(
            xyz,
            rgb,
            rad,
            K,
            T_cw,
            1280,
            720,
            max_radius_px=5,
            fill_holes=2,
            near=2.0,
            count_visible=False,
        )
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1))
    out["raster_4m_1280x720_ms"] = {
        "p50": round(float(np.median(times)), 3),
        "p95": round(float(np.percentile(times, 95)), 3),
        "mean": round(float(np.mean(times)), 3),
    }

    # 2. Boxes carve mask kernel benchmark at 4M pts & 32 boxes
    c_b = torch.rand(32, 3, device=dev) * 40.0
    R_b = torch.eye(3, device=dev).expand(32, 3, 3).contiguous()
    h_b = torch.tensor([2.2, 1.0, 0.8], device=dev).expand(32, 3).contiguous()
    v_b = torch.zeros(32, 3, device=dev)
    t_seen = torch.ones(n_pts, device=dev, dtype=torch.float64)
    for _ in range(3):
        cuda_boxes_aabb_mask(xyz, c_b, R_b, h_b, pad=1.5)
        cuda_boxes_carve_mask(
            xyz,
            c_b,
            R_b,
            h_b,
            v_b,
            1.0,
            1.0,
            t_seen,
            body_margin=0.15,
            shadow_margin=0.7,
            recent_s=0.5,
        )
    torch.cuda.synchronize(dev)
    t_carve = []
    for _ in range(15):
        ev0.record()
        cuda_boxes_carve_mask(
            xyz,
            c_b,
            R_b,
            h_b,
            v_b,
            1.0,
            1.0,
            t_seen,
            body_margin=0.15,
            shadow_margin=0.7,
            recent_s=0.5,
        )
        ev1.record()
        ev1.synchronize()
        t_carve.append(ev0.elapsed_time(ev1))
    out["cuda_carve_mask_4m_32b_ms"] = {
        "p50": round(float(np.median(t_carve)), 3),
        "mean": round(float(np.mean(t_carve)), 3),
    }
    del xyz, rgb, rad, t_seen
    torch.cuda.empty_cache()
    return out


def run_profile(
    ticks: int = 100, log_path: Path = DEFAULT_LOG
) -> tuple[dict[str, Any], dict[str, Any]]:
    os.environ["RV_PROF_GEO"] = "1"
    os.environ["RV_THERMAL"] = "0"
    gpu_pre = _nvidia_smi_snapshot()
    caps = _capability_inventory()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args = run_live.parse_args(
        [
            "--config",
            "configs/reality_view_av2_16g.yaml",
            "--log_path",
            str(log_path),
            "--headless",
            "--no_record",
            "--tour",
            "--name",
            f"_p11_baseline_prof_{ticks}",
        ]
    )
    cfg = run_live.load_config(args.config, {"log_path": args.log_path, "speed": args.speed})
    cfg["max_ticks"] = int(ticks)
    t0 = time.perf_counter()
    res = run_live.run_session(args, cfg=cfg)
    wall_s = time.perf_counter() - t0
    rdir = Path(res["run"])
    try:
        m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(rdir, ignore_errors=True)
    gpu_post = _nvidia_smi_snapshot()
    micro = _microprofile_kernels(dev)

    lat = m.get("latency_ms", {})
    ranked_geo = sorted(
        [
            (k, v["p50"], v["p95"], v["mean"], v["n"])
            for k, v in lat.items()
            if k.startswith(("src_", "geo_"))
        ],
        key=lambda x: x[1],
        reverse=True,
    )
    ranked_render = sorted(
        [
            (k, v["p50"], v["p95"], v["mean"], v["n"])
            for k, v in lat.items()
            if k.startswith("r_") or k in ("refine", "compose")
        ],
        key=lambda x: x[1],
        reverse=True,
    )

    p9_319_ref = {}
    if DEFAULT_P9_319.exists():
        p9_319_ref = json.loads(DEFAULT_P9_319.read_text(encoding="utf-8"))

    baseline_summary = {
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "workstation": caps,
        "gpu_pre": gpu_pre,
        "gpu_post": gpu_post,
        "probe_ticks": int(ticks),
        "probe_wall_s": round(wall_s, 3),
        "probe_achieved_rate_hz": round(float(m.get("achieved_rate_hz", 0.0)), 4),
        "probe_steady_render_fps": m.get("p6_runtime", {})
        .get("rates_hz", {})
        .get("steady_state_render_fps"),
        "probe_render_p50_ms": lat.get("render", {}).get("p50"),
        "probe_render_p95_ms": lat.get("render", {}).get("p95"),
        "probe_geometry_p50_ms": lat.get("geometry", {}).get("p50"),
        "probe_geometry_p95_ms": lat.get("geometry", {}).get("p95"),
        "probe_tick_total_p50_ms": lat.get("tick_total", {}).get("p50"),
        "probe_tick_total_p95_ms": lat.get("tick_total", {}).get("p95"),
        "probe_cuda_memory_mib": m.get("cuda_memory_mib", {}),
        "probe_cpu_rss_peak_mib": m.get("p6_runtime", {})
        .get("resources", {})
        .get("cpu_rss_peak_mib"),
        "p9_319_reference": {
            "achieved_rate_hz": p9_319_ref.get("achieved_rate_hz"),
            "render_p50_ms": p9_319_ref.get("latency_ms", {}).get("render", {}).get("p50"),
            "render_p95_ms": p9_319_ref.get("latency_ms", {}).get("render", {}).get("p95"),
            "geometry_p50_ms": p9_319_ref.get("latency_ms", {}).get("geometry", {}).get("p50"),
            "geometry_p95_ms": p9_319_ref.get("latency_ms", {}).get("geometry", {}).get("p95"),
            "compose_p50_ms": p9_319_ref.get("latency_ms", {}).get("compose", {}).get("p50"),
            "cuda_memory_mib": p9_319_ref.get("cuda_memory_mib"),
            "cpu_rss_peak_mib": p9_319_ref.get("p6_runtime", {})
            .get("resources", {})
            .get("cpu_rss_peak_mib"),
        },
    }

    profiling_summary = {
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "probe_ticks": int(ticks),
        "stage_latency_ms": lat,
        "ranked_render_stages": [
            {
                "stage": k,
                "p50_ms": round(p50, 3),
                "p95_ms": round(p95, 3),
                "mean_ms": round(mean, 3),
                "n": n,
            }
            for k, p50, p95, mean, n in ranked_render
        ],
        "ranked_geometry_stages": [
            {
                "stage": k,
                "p50_ms": round(p50, 3),
                "p95_ms": round(p95, 3),
                "mean_ms": round(mean, 3),
                "n": n,
            }
            for k, p50, p95, mean, n in ranked_geo
        ],
        "kernel_microbenchmarks": micro,
        "async_geometry": m.get("async_geometry", {}),
        "p6_runtime": m.get("p6_runtime", {}),
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "p11_baseline_summary.json").write_text(
        json.dumps(baseline_summary, indent=2), encoding="utf-8"
    )
    (RUNS_DIR / "p11_profiling_summary.json").write_text(
        json.dumps(profiling_summary, indent=2), encoding="utf-8"
    )
    return baseline_summary, profiling_summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P11 Baseline Profiler")
    ap.add_argument("--ticks", type=int, default=100)
    ap.add_argument("--log_path", default=str(DEFAULT_LOG))
    args = ap.parse_args(argv)
    bsum, psum = run_profile(ticks=args.ticks, log_path=Path(args.log_path))
    print(
        json.dumps(
            {
                "baseline": bsum,
                "top_render": psum["ranked_render_stages"][:5],
                "top_geo": psum["ranked_geometry_stages"][:6],
                "micro": psum["kernel_microbenchmarks"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
