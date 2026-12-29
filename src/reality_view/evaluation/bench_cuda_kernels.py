"""runtime reliability-02 Native CUDA Kernel vs PyTorch Fallback Microbenchmark Suite.

Measures P50, P95, mean latency (CUDA events / synchronized wall), speedup,
and effective throughput across all runtime reliability custom CUDA kernels on real GPU hardware.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.rendering.composition.fill import contact_shadows
from reality_view.rendering.composition.projective_texture import (
    TextureViews,
    _retexture_torch,
    retexture,
)
from reality_view.native.cuda_boxes_ops import (
    cuda_behind_mover,
    cuda_boxes_aabb_mask,
    cuda_boxes_carve_mask,
    cuda_boxes_label_zones,
    cuda_carve_free_space,
    cuda_contact_shadows,
    cuda_densify_interp4,
    cuda_sky_vote,
)
from reality_view.rendering.gaussian.raster_metal import (
    depth_multi as cuda_depth_multi,
    render as cuda_render,
)
from reality_view.rendering.gaussian.raster_scratch import raster_scratch_scope
from reality_view.native.cuda_nhwc_gn import nhwc_group_norm
from reality_view.reconstruction.gaussian.oracle import LidarOracleSource
from reality_view.reconstruction.gaussian.oracle_boxes import Boxes
from reality_view.reconstruction.gaussian.oracle_ops import _behind_mover_impl
from reality_view.rendering.gaussian.raster_torch import render as torch_render
from reality_view.mapping.stream_map import Gaussians, StreamingGaussianMap


def _bench_cuda(fn, warmup: int = 5, iters: int = 25) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def _record(
    results: list[dict],
    name: str,
    scale: str,
    ref_fn,
    cu_fn,
    elems: float,
    unit: str,
    iters: int = 20,
):
    ref_s = _bench_cuda(ref_fn, warmup=3, iters=iters)
    cu_s = _bench_cuda(cu_fn, warmup=5, iters=iters)
    speedup = round(ref_s["p50_ms"] / max(cu_s["p50_ms"], 1e-6), 2)
    tp_ref = round(elems / max(ref_s["p50_ms"] / 1e3, 1e-9) / 1e6, 2)
    tp_cu = round(elems / max(cu_s["p50_ms"] / 1e3, 1e-9) / 1e6, 2)
    row = {
        "kernel": name,
        "scale": scale,
        "torch_p50_ms": ref_s["p50_ms"],
        "torch_p95_ms": ref_s["p95_ms"],
        "cuda_p50_ms": cu_s["p50_ms"],
        "cuda_p95_ms": cu_s["p95_ms"],
        "speedup": speedup,
        "throughput_unit": f"M {unit}/s",
        "torch_throughput": tp_ref,
        "cuda_throughput": tp_cu,
    }
    results.append(row)
    print(
        f"{name:32s} | {scale:20s} | torch p50={ref_s['p50_ms']:8.3f}ms | "
        f"cuda p50={cu_s['p50_ms']:7.3f}ms (p95={cu_s['p95_ms']:7.3f}ms) | "
        f"{speedup:6.2f}x | {tp_cu:8.2f} M {unit}/s"
    )


@raster_scratch_scope()
def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_cuda_kernels.py")
    dev = torch.device("cuda")
    torch.manual_seed(42)
    results: list[dict] = []

    K = torch.tensor([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], device=dev)
    T_cw = torch.eye(4, device=dev)

    # 1. Gaussian Splatting Rasterizer (1M and 4M Gaussians @ 1280x720)
    for n_pts, tag in ((1_000_000, "1M @ 1280x720"), (4_000_000, "4M @ 1280x720")):
        xyz = torch.randn(n_pts, 3, device=dev) * 25.0
        xyz[:, 2] = xyz[:, 2].abs() + 4.0
        rgb = torch.rand(n_pts, 3, device=dev)
        rad = torch.full((n_pts,), 0.05, device=dev)
        _record(
            results,
            f"splat_raster_{n_pts // 1_000_000}M",
            tag,
            lambda: torch_render(
                xyz, rgb, rad, K, T_cw, 1280, 720, max_radius_px=8, fill_holes=1, near=2.0
            ),
            lambda: cuda_render(
                xyz,
                rgb,
                rad,
                K,
                T_cw,
                1280,
                720,
                max_radius_px=8,
                fill_holes=1,
                near=2.0,
                count_visible=False,
            ),
            n_pts,
            "pts",
            iters=15,
        )

    # 2. depth_multi
    pts_dm = torch.randn(200_000, 3, device=dev) * 30.0
    pts_dm[:, 2] = pts_dm[:, 2].abs() + 3.0
    rad_dm = torch.full((200_000,), 0.05, device=dev)
    T7 = torch.eye(4, device=dev).unsqueeze(0).repeat(7, 1, 1)
    K7 = K.unsqueeze(0).repeat(7, 1, 1)
    sizes_dm = [(240, 320)] * 7
    zeros_dm = torch.zeros_like(pts_dm)
    _record(
        results,
        "depth_multi_cuda",
        "200k pts x 7 cams",
        lambda: [
            torch_render(
                pts_dm,
                zeros_dm,
                rad_dm,
                K7[c],
                T7[c],
                320,
                240,
                max_radius_px=4,
                fill_holes=0,
                near=0.5,
            ).depth
            for c in range(7)
        ],
        lambda: cuda_depth_multi(pts_dm, rad_dm, T7, K7, sizes_dm, max_radius_px=4.0, near=0.5),
        200_000 * 7,
        "proj",
        iters=15,
    )

    # 3. retexture
    out_rgb = torch.rand(720, 1280, 3, device=dev)
    out_d = torch.rand(720, 1280, device=dev) * 40.0 + 2.0
    out_a = torch.ones(720, 1280, device=dev)
    T_wc = torch.eye(4, device=dev)
    C_r, GH_r, GW_r = 7, 120, 160
    Hc_r, Wc_r = 960, 1280
    flat_sz = C_r * Hc_r * Wc_r * 3
    prm_r = torch.zeros((C_r, 24), dtype=torch.float32, device=dev)
    prm_r[:, 0:12] = T7[:, :3, :4].reshape(C_r, 12)
    prm_r[:, 12] = K7[:, 0, 0]
    prm_r[:, 13] = K7[:, 1, 1]
    prm_r[:, 14] = K7[:, 0, 2]
    prm_r[:, 15] = K7[:, 1, 2]
    prm_r[:, 19] = float(Wc_r)
    prm_r[:, 20] = float(Hc_r)
    prm_r[:, 22] = 1.0
    tv = TextureViews(
        depth=torch.rand(C_r, GH_r, GW_r, device=dev) * 40.0 + 2.0,
        stride=8,
        flat=torch.randint(0, 255, (flat_sz,), dtype=torch.uint8, device=dev),
        offsets=torch.arange(C_r, dtype=torch.int32, device=dev) * (Hc_r * Wc_r * 3),
        cam_prm=prm_r,
    )

    _record(
        results,
        "retexture_cuda",
        "1280x720 x 7 views",
        lambda: _retexture_torch(out_rgb, out_d, out_a, K, T_wc, tv, 0.0, 16.0),
        lambda: retexture(out_rgb, out_d, out_a, K, T_wc, tv, 0.0),
        720 * 1280,
        "px",
        iters=15,
    )

    # 4. nhwc_group_norm_f16 (+SiLU)
    for C_gn, H_gn, W_gn in ((128, 576, 1024), (256, 288, 512)):
        x_gn = torch.randn(1, C_gn, H_gn, W_gn, device=dev, dtype=torch.float16).contiguous(
            memory_format=torch.channels_last
        )
        w_gn = torch.ones(C_gn, device=dev, dtype=torch.float16)
        b_gn = torch.zeros(C_gn, device=dev, dtype=torch.float16)
        _record(
            results,
            f"nhwc_gn_silu_{C_gn}ch",
            f"1x{C_gn}x{H_gn}x{W_gn}",
            lambda: torch.nn.functional.silu(
                torch.nn.functional.group_norm(x_gn, 32, w_gn, b_gn, 1e-5)
            ),
            lambda: nhwc_group_norm(x_gn, 32, w_gn, b_gn, 1e-5, apply_silu=True),
            C_gn * H_gn * W_gn,
            "elem",
            iters=30,
        )

    # 5. Box kernels: carve_mask, aabb_mask, behind_mover, label_zones
    B = 30
    bx = Boxes(
        [f"b{i}" for i in range(B)],
        torch.zeros(B, dtype=torch.bool, device=dev),
        torch.randn(B, 3, device=dev) * 25.0,
        torch.eye(3, device=dev).unsqueeze(0).expand(B, 3, 3).contiguous(),
        torch.rand(B, 3, device=dev) * 2.0 + 0.5,
        torch.randn(B, 3, device=dev) * 4.0,
        10.0,
        torch.zeros(B, device=dev),
    )
    pts4 = torch.randn(4_000_000, 3, device=dev) * 40.0
    t_seen4 = torch.full((4_000_000,), 9.8, dtype=torch.float64, device=dev)

    def _carve_ref():
        os.environ["RV_NO_CUDA_KERNELS"] = "1"
        try:
            return bx.carve_mask(
                pts4, 10.1, t_seen=t_seen4, body_margin=0.15, shadow_margin=0.7, recent_s=1.0
            )
        finally:
            os.environ["RV_NO_CUDA_KERNELS"] = "0"

    _record(
        results,
        "boxes_carve_mask_cuda",
        "4M pts x 30 boxes",
        _carve_ref,
        lambda: cuda_boxes_carve_mask(
            pts4, bx.c, bx.R, bx.half, bx.v, bx.t_ref, 10.1, t_seen4, 0.15, 0.7, 1.0
        ),
        4_000_000,
        "pts",
        iters=15,
    )

    def _aabb_ref():
        aabb_h = bx.half + 1.5
        d = (pts4.unsqueeze(1) - bx.c.unsqueeze(0)).abs() <= aabb_h.unsqueeze(0)
        return d.all(-1).any(-1)

    pts_sub = pts4[:1_000_000]
    _record(
        results,
        "boxes_aabb_mask_cuda",
        "4M pts x 30 boxes",
        lambda: [
            (
                (pts4[i : i + 500_000].unsqueeze(1) - bx.c.unsqueeze(0)).abs()
                <= (bx.half + 1.5).unsqueeze(0)
            )
            .all(-1)
            .any(-1)
            for i in range(0, 4_000_000, 500_000)
        ][-1],
        lambda: cuda_boxes_aabb_mask(pts4, bx.c, bx.R, bx.half, pad=1.5),
        4_000_000,
        "pts",
        iters=15,
    )

    pts300 = pts4[:300_000]
    orig = torch.zeros_like(pts300)
    t_abs300 = torch.full((300_000,), 10.1, dtype=torch.float64, device=dev)

    class _SrcH:
        def __init__(self, boxes):
            self._boxes = boxes

    sh = _SrcH(bx)

    def _bm_ref():
        os.environ["RV_NO_CUDA_KERNELS"] = "1"
        try:
            return _behind_mover_impl(sh, orig, pts300, t_abs300, margin=0.2)
        finally:
            os.environ["RV_NO_CUDA_KERNELS"] = "0"

    _record(
        results,
        "boxes_behind_mover_cuda",
        "300k pts x 30 boxes",
        _bm_ref,
        lambda: cuda_behind_mover(orig, pts300, bx, t_abs300, margin=0.2),
        300_000,
        "rays",
        iters=15,
    )

    sh_m = torch.full((300_000,), 0.7, device=dev)
    so_m = torch.full((300_000,), 1.5, device=dev)

    def _lz_ref():
        os.environ["RV_NO_CUDA_KERNELS"] = "1"
        try:
            return bx.label_zones(
                pts300, t_abs300, body_margin=0.15, shadow_margin=sh_m, soft_margin=so_m
            )
        finally:
            os.environ["RV_NO_CUDA_KERNELS"] = "0"

    _record(
        results,
        "boxes_label_zones_cuda",
        "300k pts x 30 boxes",
        _lz_ref,
        lambda: cuda_boxes_label_zones(
            pts300, bx, t_abs300, body_margin=0.15, shadow_margin=sh_m, soft_margin=so_m
        ),
        300_000,
        "pts",
        iters=15,
    )

    # 6. carve_free_space_cuda, sky_vote_cuda, contact_shadows_cuda, densify_interp4_cuda
    m_test = StreamingGaussianMap(dev, voxel_m=0.1)
    m_test.insert_static(
        Gaussians(
            pts4[:2_000_000],
            torch.rand(2_000_000, 3, device=dev),
            torch.full((2_000_000,), 0.1, device=dev),
        ),
        1.0,
    )
    views_7 = {
        "D": torch.rand(7, 192, 256, device=dev) * 40 + 1,
        "T_cw": T7,
        "K": K7 / 4.0,
        "sky": torch.rand(7, 192, 256, device=dev) > 0.7,
    }

    def _cf_ref():
        os.environ["RV_NO_CUDA_KERNELS"] = "1"
        try:
            return m_test.carve_free_space(views_7, confirm=2)
        finally:
            os.environ["RV_NO_CUDA_KERNELS"] = "0"

    _record(
        results,
        "carve_free_space_cuda",
        "2M pts x 7 cams",
        _cf_ref,
        lambda: cuda_carve_free_space(
            m_test.static.xyz,
            torch.zeros(3, device=dev),
            T7,
            K7 / 4.0,
            views_7["D"],
            None,
            m_test.n_ghost,
            45.0,
            2.0,
            0.96,
        ),
        2_000_000,
        "pts",
        iters=15,
    )

    def _sv_ref():
        os.environ["RV_NO_CUDA_KERNELS"] = "1"
        try:
            return m_test.sky_vote(views_7, min_looks=4)
        finally:
            os.environ["RV_NO_CUDA_KERNELS"] = "0"

    _record(
        results,
        "sky_vote_cuda",
        "2M pts x 7 cams",
        _sv_ref,
        lambda: cuda_sky_vote(
            m_test.static.xyz,
            torch.zeros(3, device=dev),
            T7,
            K7 / 4.0,
            views_7["D"],
            views_7["sky"],
            m_test.n_look,
            m_test.n_skyv,
            80.0,
            4.0,
            0.6,
        ),
        2_000_000,
        "pts",
        iters=15,
    )

    boxes_cs = {"c": bx.c[:20], "R": bx.R[:20], "half": bx.half[:20]}
    ray_720 = torch.randn(720, 1280, 3, device=dev)

    def _cs_ref():
        os.environ["RV_NO_CUDA_KERNELS"] = "1"
        try:
            return contact_shadows(out_d, K, T_wc, 0.0, boxes_cs)
        finally:
            os.environ["RV_NO_CUDA_KERNELS"] = "0"

    _record(
        results,
        "contact_shadows_cuda",
        "1280x720 x 20 boxes",
        _cs_ref,
        lambda: cuda_contact_shadows(out_d, ray_720, T_wc, boxes_cs, 0.0, 0.15, 0.6),
        720 * 1280,
        "px",
        iters=20,
    )

    src_o = LidarOracleSource(None, dev, stride=2)
    D_dn = torch.where(
        torch.rand(7, 192, 256, device=dev) > 0.85,
        torch.rand(7, 192, 256, device=dev) * 30 + 1,
        torch.full((7, 192, 256), 1e6, device=dev),
    )
    rz_dn = torch.randn(7, 192, 256, device=dev) * 0.25
    rxy_dn = torch.ones(7, 192, 256, device=dev) * 0.9
    ch_dn = torch.full((7,), 1.6, device=dev)
    sky_dn = torch.zeros(7, 192, 256, dtype=torch.bool, device=dev)

    def _dn_ref():
        os.environ["RV_NO_CUDA_KERNELS"] = "1"
        try:
            return src_o._densify(D_dn.clone(), rz_dn, rxy_dn, ch_dn, sky_dn)
        finally:
            os.environ["RV_NO_CUDA_KERNELS"] = "0"

    _record(
        results,
        "densify_interp4_cuda",
        "7 x 192 x 256",
        _dn_ref,
        lambda: cuda_densify_interp4(D_dn, rz_dn, ch_dn, src_o.max_gap_v, src_o.max_gap_h, 6),
        7 * 192 * 256,
        "px",
        iters=20,
    )

    out_path = ROOT / "runs" / "p7_kernel_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": torch.cuda.get_device_name(dev),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "kernels": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved kernel benchmark to {out_path}")


if __name__ == "__main__":
    main()
