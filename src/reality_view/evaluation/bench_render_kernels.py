#!/usr/bin/env python
"""render quality-02 / render quality-04 CUDA Kernel & PyTorch Differential Micro-Benchmarks."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.native.cuda_boxes_ops import (
    cuda_boxes_aabb_mask,
    cuda_boxes_carve_mask,
    cuda_chunk_segment_sigs,
    cuda_completion_lookup,
)
from reality_view.rendering.gaussian.raster_metal import render, render_parts
from reality_view.rendering.gaussian.raster_scratch import raster_scratch_scope
from reality_view.mapping.stream_map import Gaussians
from reality_view.rendering.viewers.live_view import compose as lv_compose
from reality_view.data.harness import FrameSet

RUNS_DIR = ROOT / "runs"


def _bench_cuda(fn, iters: int = 20, warmup: int = 5) -> dict[str, float]:
    dev = torch.device("cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        ts.append(ev0.elapsed_time(ev1))
    return {
        "p50_ms": round(float(np.median(ts)), 4),
        "p95_ms": round(float(np.percentile(ts, 95)), 4),
        "mean_ms": round(float(np.mean(ts)), 4),
    }


@raster_scratch_scope()
def run_benchmarks() -> dict:
    if not torch.cuda.is_available():
        return {"error": "CUDA unavailable"}
    dev = torch.device("cuda")
    torch.manual_seed(0)
    results = {
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmarks": {},
    }

    # 1. VehicleCompletion lookup: PyTorch 27-offset expansion vs CUDA register search
    cell = 0.08
    B = 15
    pts_obs = (torch.rand(24000, 3, device=dev) * 2.0 - 1.0) * torch.tensor(
        [2.2, 1.0, 0.8], device=dev
    )
    bi_obs = torch.randint(0, B, (24000,), device=dev, dtype=torch.long)
    cols_obs = torch.rand(24000, 3, device=dev)
    ijk = (torch.floor(pts_obs / cell).long() + 512).clamp(1, 1022)
    ks_all, inv = torch.unique(
        (bi_obs << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2], return_inverse=True
    )
    c_sum = torch.zeros(ks_all.numel(), 3, device=dev).index_add_(0, inv, cols_obs)
    c_cnt = torch.zeros(ks_all.numel(), device=dev).index_add_(
        0, inv, torch.ones(inv.numel(), device=dev)
    )
    P = 120_000
    tpl_pts = (torch.rand(P, 3, device=dev) * 2.0 - 1.0) * torch.tensor([2.2, 1.0, 0.8], device=dev)
    bi_tpl = torch.randint(0, B, (P,), device=dev, dtype=torch.long)
    offs_27 = torch.tensor(
        [
            (int(dx) << 32) + (int(dy) << 16) + int(dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        ],
        dtype=torch.long,
        device=dev,
    ).view(1, 27)
    kmax = ks_all.numel() - 1

    def _pt_lookup():
        iq = (torch.floor(tpl_pts / cell).long() + 512).clamp(1, 1022)
        kt = ((bi_tpl << 48) | (iq[:, 0] << 32) | (iq[:, 1] << 16) | iq[:, 2])[:, None] + offs_27
        pos = torch.searchsorted(ks_all, kt).clamp(max=kmax)
        return (ks_all[pos] == kt).any(dim=1)

    def _cu_lookup():
        return cuda_completion_lookup(ks_all, tpl_pts, bi_tpl, c_sum, c_cnt, cell, need_local=False)

    b_pt = _bench_cuda(_pt_lookup)
    b_cu = _bench_cuda(_cu_lookup)
    results["benchmarks"]["completion_lookup_120k"] = {
        "pytorch": b_pt,
        "cuda": b_cu,
        "speedup_x": round(b_pt["p50_ms"] / max(b_cu["p50_ms"], 1e-4), 2),
    }

    # 2. Spatial chunk signature hashing vs CPU D2H copy of 4M points
    n_pts = 4_000_000
    xyz = (torch.rand(n_pts, 3, device=dev) - 0.5) * torch.tensor([80.0, 80.0, 8.0], device=dev)
    xyz[:, 0] += 30.0
    rgb_u8 = torch.randint(0, 256, (n_pts, 3), device=dev, dtype=torch.uint8)
    rad_h = torch.full((n_pts,), 0.04, device=dev, dtype=torch.float16)
    starts = torch.linspace(0, n_pts, 21, dtype=torch.long, device=dev)[:-1].contiguous()
    counts = torch.full((20,), n_pts // 20, dtype=torch.long, device=dev)

    def _cpu_copy_all():
        return xyz.cpu().numpy(), rgb_u8.cpu().numpy(), rad_h.cpu().numpy()

    def _cu_sigs_only():
        return cuda_chunk_segment_sigs(xyz, rgb_u8, rad_h, starts, counts).cpu().numpy()

    b_cp = _bench_cuda(_cpu_copy_all, iters=10, warmup=3)
    b_sg = _bench_cuda(_cu_sigs_only, iters=15, warmup=5)
    results["benchmarks"]["spatial_sync_unchanged_4m"] = {
        "cpu_full_d2h": b_cp,
        "cuda_chunk_sigs": b_sg,
        "speedup_x": round(b_cp["p50_ms"] / max(b_sg["p50_ms"], 1e-4), 2),
    }

    # 3. Glass-plane batched 3x3 solve: linalg.solve vs closed-form Cramer
    X = torch.randn(7 * 45 * 80, 3, 3, device=dev, dtype=torch.float64)
    A = X.transpose(1, 2) @ X + 1e-4 * torch.eye(3, device=dev, dtype=torch.float64)
    rhs = torch.randn(7 * 45 * 80, 3, device=dev, dtype=torch.float64)

    def _solve_linalg():
        return torch.linalg.solve(A, rhs[..., None])[..., 0].float()

    def _solve_cramer():
        a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
        a11, a12, a22 = A[..., 1, 1], A[..., 1, 2], A[..., 2, 2]
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        det = a00 * c00 + a01 * c01 + a02 * c02
        inv_det = torch.where(det.abs() > 1e-18, 1.0 / det, torch.zeros_like(det))
        b0, b1, b2 = rhs[..., 0], rhs[..., 1], rhs[..., 2]
        return torch.stack(
            [
                (c00 * b0 + c01 * b1 + c02 * b2) * inv_det,
                (c01 * b0 + c11 * b1 + c12 * b2) * inv_det,
                (c02 * b0 + c12 * b1 + c22 * b2) * inv_det,
            ],
            -1,
        ).float()

    b_la = _bench_cuda(_solve_linalg)
    b_cr = _bench_cuda(_solve_cramer)
    results["benchmarks"]["glass_solve_25k_3x3"] = {
        "linalg_solve": b_la,
        "cramer_3x3": b_cr,
        "speedup_x": round(b_la["p50_ms"] / max(b_cr["p50_ms"], 1e-4), 2),
    }

    # 4. CUDA 4M splat rasterize + carve baseline
    rgb_f = torch.rand(n_pts, 3, device=dev)
    rad_f = rad_h.float()
    K = torch.tensor([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]], device=dev)
    T_cw = torch.tensor(
        [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.5], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        device=dev,
    )
    results["benchmarks"]["raster_4m_1280x720"] = _bench_cuda(
        lambda: render(
            xyz,
            rgb_f,
            rad_f,
            K,
            T_cw,
            1280,
            720,
            max_radius_px=5,
            fill_holes=2,
            near=2.0,
            count_visible=False,
        )
    )
    # 4b. Multi-part zero-concat rasterize + in-kernel occlusion vs full concat + python mask
    n_s, n_d, n_c = 3_700_000, 150_000, 150_000
    g_s = Gaussians(xyz[:n_s], rgb_f[:n_s], rad_f[:n_s])
    g_d = Gaussians(xyz[n_s : n_s + n_d], rgb_f[n_s : n_s + n_d], rad_f[n_s : n_s + n_d])
    g_c = Gaussians(xyz[n_s + n_d :], rgb_f[n_s + n_d :], rad_f[n_s + n_d :])

    def _cat_occl_render():
        xa = torch.cat([g_s.xyz, g_d.xyz, g_c.xyz], 0)
        ca = torch.cat([g_s.rgb, g_d.rgb, g_c.rgb], 0)
        ra = torch.cat([g_s.radius, g_d.radius, g_c.radius], 0)
        keep = ((xa[:, 0] ** 2 + xa[:, 1] ** 2 + (xa[:, 2] - 1.5) ** 2) >= 42.25) | (
            xa[:, 2] <= 1.0
        )
        return render(
            xa[keep],
            ca[keep],
            ra[keep],
            K,
            T_cw,
            1280,
            720,
            max_radius_px=5,
            fill_holes=2,
            near=2.0,
            count_visible=False,
        )

    b_cat = _bench_cuda(_cat_occl_render)
    b_parts = _bench_cuda(
        lambda: render_parts(
            [g_s, g_d],
            K,
            T_cw,
            1280,
            720,
            max_radius_px=5,
            fill_holes=2,
            near=2.0,
            near_hide_sphere=(0.0, 0.0, 1.5, 1.0, 6.5),
            unfiltered_parts=[g_c],
            count_visible=False,
        )
    )
    results["benchmarks"]["render_parts_4m_occl"] = {
        "concat_mask_render": b_cat,
        "render_parts": b_parts,
        "speedup_x": round(b_cat["p50_ms"] / max(b_parts["p50_ms"], 1e-4), 2),
    }

    # 5. Oracle harmonize median GPU vs CPU numpy
    sub_h = torch.rand(4096, 6, 3, device=dev)
    b_cpu_med = _bench_cuda(
        lambda: torch.from_numpy(np.median(sub_h.cpu().numpy(), axis=0)).to(dev)
    )
    b_gpu_med = _bench_cuda(lambda: torch.median(sub_h, dim=0).values)
    results["benchmarks"]["harmonize_median_gpu"] = {
        "cpu_numpy": b_cpu_med,
        "cuda_median": b_gpu_med,
        "speedup_x": round(b_cpu_med["p50_ms"] / max(b_gpu_med["p50_ms"], 1e-4), 2),
    }

    # 6. LiveView mosaic compose (zero-copy double-buffered)
    main_bgr = np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)
    cams_u8 = {
        n: np.random.randint(0, 256, (1550, 2048, 3), dtype=np.uint8)
        for n in [
            "ring_front_left",
            "ring_front_center",
            "ring_front_right",
            "ring_side_left",
            "ring_side_right",
            "ring_rear_left",
            "ring_rear_right",
        ]
    }
    fs_dummy = FrameSet(
        tick_idx=0,
        tick_ts_ns=0,
        images=cams_u8,
        image_ts_ns={},
        K={},
        T_ego_cam={},
        T_world_ego_at_image={},
        T_world_ego_at_tick=np.eye(4),
    )
    hud = {
        "t": 1.0,
        "fps": 10.0,
        "target_hz": 20.0,
        "num_ticks": 319,
        "n_static": 1_000_000,
        "n_dynamic": 50_000,
        "geometry": "oracle",
        "dropped": 0,
        "stages": {"render": 5.0, "geometry": 20.0, "refine": 100.0},
    }
    canvas_buf = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ts_lv = []
    for _ in range(3):
        lv_compose(fs_dummy, main_bgr, hud, layout="demo", out_canvas=canvas_buf)
    for _ in range(20):
        t0 = time.perf_counter()
        lv_compose(fs_dummy, main_bgr, hud, layout="demo", out_canvas=canvas_buf)
        ts_lv.append((time.perf_counter() - t0) * 1000.0)
    results["benchmarks"]["live_view_compose_7cam"] = {
        "p50_ms": round(float(np.median(ts_lv)), 3),
        "p95_ms": round(float(np.percentile(ts_lv, 95)), 3),
        "mean_ms": round(float(np.mean(ts_lv)), 3),
    }
    c_b = torch.rand(32, 3, device=dev) * 40.0
    R_b = torch.eye(3, device=dev).expand(32, 3, 3).contiguous()
    h_b = torch.tensor([2.2, 1.0, 0.8], device=dev).expand(32, 3).contiguous()
    v_b = torch.zeros(32, 3, device=dev)
    t_seen = torch.ones(n_pts, device=dev, dtype=torch.float64)
    results["benchmarks"]["carve_mask_4m_32b"] = _bench_cuda(
        lambda: cuda_boxes_carve_mask(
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
    )
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "p11_kernel_benchmarks.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


def main():
    print(json.dumps(run_benchmarks(), indent=2))


if __name__ == "__main__":
    main()
