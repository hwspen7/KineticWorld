"""render quality differential tests for new CUDA geometry kernels & Cramer 3x3 parity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kineticworld.native.cuda_boxes_ops import cuda_chunk_segment_sigs
from kineticworld.native.cuda_boxes_ops import cuda_completion_lookup


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_p11_cuda_completion_lookup_matches_pytorch_reference():
    dev = torch.device("cuda")
    torch.manual_seed(42)
    cell = 0.08
    B = 8
    # Generate synthetic observed points across 8 vehicles
    pts_obs = (torch.rand(6000, 3, device=dev) * 2.0 - 1.0) * torch.tensor(
        [2.2, 1.0, 0.8], device=dev
    )
    bi_obs = torch.randint(0, B, (6000,), device=dev, dtype=torch.long)
    cols_obs = torch.rand(6000, 3, device=dev)

    ijk = (torch.floor(pts_obs / cell).long() + 512).clamp(1, 1022)
    keys_raw = (bi_obs << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]
    ks_all, inv = torch.unique(keys_raw, return_inverse=True)
    c_sum = torch.zeros(ks_all.numel(), 3, device=dev).index_add_(0, inv, cols_obs)
    c_cnt = torch.zeros(ks_all.numel(), device=dev).index_add_(
        0, inv, torch.ones(inv.numel(), device=dev)
    )

    P = 12000
    tpl_pts = (torch.rand(P, 3, device=dev) * 2.0 - 1.0) * torch.tensor([2.2, 1.0, 0.8], device=dev)
    bi_tpl = torch.randint(0, B, (P,), device=dev, dtype=torch.long)

    # PyTorch reference
    offs_27 = [
        (int(dx) << 32) + (int(dy) << 16) + int(dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    ]
    off27_64 = torch.tensor(offs_27, dtype=torch.long, device=dev).view(1, 27)
    ijk_q = (torch.floor(tpl_pts / cell).long() + 512).clamp(1, 1022)
    kt = ((bi_tpl << 48) | (ijk_q[:, 0] << 32) | (ijk_q[:, 1] << 16) | ijk_q[:, 2])[
        :, None
    ] + off27_64
    pos = torch.searchsorted(ks_all, kt).clamp(max=ks_all.numel() - 1)
    hit = ks_all[pos] == kt
    ref_seen = hit.any(dim=1)
    l_sum = (c_sum[pos] * hit[..., None]).sum(dim=1)
    l_cnt = (c_cnt[pos] * hit).sum(dim=1)
    ref_rgb = l_sum / l_cnt.clamp(min=1)[:, None]

    # CUDA kernel
    cu_res = cuda_completion_lookup(ks_all, tpl_pts, bi_tpl, c_sum, c_cnt, cell, need_local=True)
    assert cu_res is not None
    cu_seen, cu_rgb = cu_res
    assert torch.equal(cu_seen, ref_seen)
    assert torch.allclose(cu_rgb[ref_seen], ref_rgb[ref_seen], atol=1e-5, rtol=1e-5)

    # need_local=False fast path
    cu_res_fast = cuda_completion_lookup(
        ks_all, tpl_pts, bi_tpl, None, None, cell, need_local=False
    )
    assert cu_res_fast is not None and torch.equal(cu_res_fast[0], ref_seen)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_p11_cuda_chunk_segment_sigs_deterministic_and_mutation_sensitive():
    dev = torch.device("cuda")
    torch.manual_seed(7)
    pts = torch.randn(5000, 3, device=dev, dtype=torch.float32)
    rgb = torch.randint(0, 256, (5000, 3), device=dev, dtype=torch.uint8)
    rad = torch.rand(5000, device=dev, dtype=torch.float16)
    starts = torch.tensor([0, 1200, 3500], dtype=torch.long, device=dev)
    counts = torch.tensor([1200, 2300, 1500], dtype=torch.long, device=dev)

    s0 = cuda_chunk_segment_sigs(pts, rgb, rad, starts, counts)
    s1 = cuda_chunk_segment_sigs(pts, rgb, rad, starts, counts)
    assert s0 is not None and torch.equal(s0, s1)

    # Mutate single byte in segment 1 only -> segments 0 and 2 unchanged, segment 1 changed
    rgb2 = rgb.clone()
    rgb2[1500, 1] = (rgb2[1500, 1].int() ^ 1).to(torch.uint8)
    s2 = cuda_chunk_segment_sigs(pts, rgb2, rad, starts, counts)
    assert s2 is not None
    assert torch.equal(s2[0], s0[0])
    assert not torch.equal(s2[1], s0[1])
    assert torch.equal(s2[2], s0[2])


def test_p11_glass_cramer_3x3_matches_linalg_solve():
    torch.manual_seed(0)
    B = 128
    X = torch.randn(B, 10, 3, dtype=torch.float64)
    A = X.transpose(1, 2) @ X + 1e-6 * torch.eye(3, dtype=torch.float64)
    rhs = torch.randn(B, 3, dtype=torch.float64)
    ref = torch.linalg.solve(A, rhs[..., None])[..., 0].float()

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
    out = torch.stack(
        [
            (c00 * b0 + c01 * b1 + c02 * b2) * inv_det,
            (c01 * b0 + c11 * b1 + c12 * b2) * inv_det,
            (c02 * b0 + c12 * b1 + c22 * b2) * inv_det,
        ],
        -1,
    ).float()
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_p11_render_parts_with_occl_matches_single_tensor_render():
    from kineticworld.runtime.pipeline.camera_rig import apply_drone_occlusion
    from kineticworld.rendering.gaussian.raster_metal import render
    from kineticworld.rendering.gaussian.raster_metal import render_parts
    from kineticworld.mapping.stream_map import Gaussians

    dev = torch.device("cuda")
    torch.manual_seed(11)
    p1 = Gaussians(
        torch.randn(8000, 3, device=dev) * 10 + torch.tensor([15.0, 0.0, 1.0], device=dev),
        torch.rand(8000, 3, device=dev),
        torch.full((8000,), 0.06, device=dev),
    )
    p2 = Gaussians(
        torch.randn(6000, 3, device=dev) * 8 + torch.tensor([20.0, 2.0, 1.5], device=dev),
        torch.rand(6000, 3, device=dev),
        torch.full((6000,), 0.05, device=dev),
    )
    car = Gaussians(
        torch.randn(500, 3, device=dev) * 0.8 + torch.tensor([2.0, 0.0, 0.8], device=dev),
        torch.rand(500, 3, device=dev),
        torch.full((500,), 0.03, device=dev),
    )
    K = torch.tensor([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], device=dev)
    T_we = np.eye(4, dtype=np.float64)
    T_ec = np.array(
        [[0, -1, 0, -5.0], [0, 0, -1, 0.0], [1, 0, 0, 2.0], [0, 0, 0, 1.0]], dtype=np.float64
    )
    # T_cam_world matching standard OpenCV camera facing +x from (-5, 0, 2)
    T_ec_cam = np.array(
        [[0, 0, 1, -5.0], [-1, 0, 0, 0.0], [0, -1, 0, 2.0], [0, 0, 0, 1.0]], dtype=np.float64
    )
    T_cw = torch.tensor(np.linalg.inv(T_we @ T_ec_cam), dtype=torch.float32, device=dev)

    g_all = Gaussians(
        torch.cat([p1.xyz, p2.xyz]), torch.cat([p1.rgb, p2.rgb]), torch.cat([p1.radius, p2.radius])
    )
    g_ref = apply_drone_occlusion(
        g_all, T_we, T_ec_cam, {"near_hide_m": 6.5}, dev, corridor=False, append=car
    )
    out_ref = render(
        g_ref.xyz,
        g_ref.rgb,
        g_ref.radius,
        K,
        T_cw,
        640,
        480,
        max_radius_px=5,
        fill_holes=2,
        near=2.0,
        count_visible=False,
    )

    eye = (T_we @ T_ec_cam)[:3, 3]
    out_parts = render_parts(
        [p1, p2],
        K,
        T_cw,
        640,
        480,
        max_radius_px=5,
        fill_holes=2,
        near=2.0,
        count_visible=False,
        near_hide_sphere=(
            float(eye[0]),
            float(eye[1]),
            float(eye[2]),
            float(T_we[2, 3]) + 1.0,
            6.5,
        ),
        unfiltered_parts=(car,),
    )
    assert torch.allclose(out_parts.rgb, out_ref.rgb, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_parts.alpha, out_ref.alpha, atol=1e-5, rtol=1e-5)
    fin = torch.isfinite(out_ref.depth) & torch.isfinite(out_parts.depth)
    assert torch.equal(torch.isfinite(out_parts.depth), torch.isfinite(out_ref.depth))
    if bool(fin.any()):
        assert torch.allclose(out_parts.depth[fin], out_ref.depth[fin], atol=1e-5, rtol=1e-5)
