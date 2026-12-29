"""Metal splat rasterizer for MPS (same interface and output as raster_torch.render).

Two compute passes, one thread per Gaussian: (1) atomic-min depth over the Gaussian's screen disc,
(2) Gaussian-weighted atomic accumulation of colour for fragments within a depth tolerance of the front
surface. Projection, culling and hole filling stay in PyTorch. Falls back to raster_torch off MPS.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from reality_view.rendering.gaussian import raster_torch
from reality_view.rendering.gaussian.raster_scratch import get_raster_scratch
from reality_view.rendering.gaussian.raster_torch import RenderOut

_SRC = r"""
#include <metal_stdlib>
using namespace metal;

kernel void splat_depth(device atomic_uint* zbuf [[buffer(0)]],
                        device const float4* g [[buffer(1)]],
                        device const float* prm [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    int W = int(prm[0]), H = int(prm[1]);
    if (i >= uint(prm[2])) return;
    float4 q = g[i];
    int R = max(int(ceil(q.w)) - 1, 0);
    int cu = int(rint(q.x)), cv = int(rint(q.y));
    uint zb = as_type<uint>(q.z);
    for (int dy = -R; dy <= R; ++dy) {
        int py = cv + dy;
        if (py < 0 || py >= H) continue;
        for (int dx = -R; dx <= R; ++dx) {
            int px = cu + dx;
            if (px < 0 || px >= W || dx * dx + dy * dy > R * R + R) continue;
            atomic_fetch_min_explicit(&zbuf[py * W + px], zb, memory_order_relaxed);
        }
    }
}

kernel void splat_accum(device atomic_float* acc [[buffer(0)]],
                        device const uint* zbuf [[buffer(1)]],
                        device const float4* g [[buffer(2)]],
                        device const float4* col [[buffer(3)]],
                        device const float* prm [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    int W = int(prm[0]), H = int(prm[1]);
    if (i >= uint(prm[2])) return;
    float tol = prm[3];
    float4 q = g[i];
    float4 c = col[i];
    int R = max(int(ceil(q.w)) - 1, 0);
    int cu = int(rint(q.x)), cv = int(rint(q.y));
    float sigma = max(q.w * 0.6f, 0.5f);
    float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    for (int dy = -R; dy <= R; ++dy) {
        int py = cv + dy;
        if (py < 0 || py >= H) continue;
        for (int dx = -R; dx <= R; ++dx) {
            int px = cu + dx;
            if (px < 0 || px >= W || dx * dx + dy * dy > R * R + R) continue;
            int p = py * W + px;
            float zmin = as_type<float>(zbuf[p]);
            if (q.z > zmin * (1.0f + tol) + 0.05f) continue;
            float ddx = float(px) - q.x, ddy = float(py) - q.y;
            float w = c.w * exp(-(ddx * ddx + ddy * ddy) * inv2s2);
            atomic_fetch_add_explicit(&acc[p * 4 + 0], c.x * w, memory_order_relaxed);
            atomic_fetch_add_explicit(&acc[p * 4 + 1], c.y * w, memory_order_relaxed);
            atomic_fetch_add_explicit(&acc[p * 4 + 2], c.z * w, memory_order_relaxed);
            atomic_fetch_add_explicit(&acc[p * 4 + 3], w, memory_order_relaxed);
        }
    }
}

// depth-only splat of every Gaussian into C camera depth buffers in one pass (visibility maps)
// cam (16 floats): T_cw 3x4, fx, fy, cx, cy ; dims (per cam): W, H, offset
kernel void splat_depth_multi(device atomic_uint* zbuf [[buffer(0)]],
                              device const float* xyz [[buffer(1)]],
                              device const float* rad [[buffer(2)]],
                              device const float* cam [[buffer(3)]],
                              device const int* dims [[buffer(4)]],
                              device const float* prm [[buffer(5)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= uint(prm[0])) return;
    int C = int(prm[1]);
    float maxr = prm[2], near = prm[3];
    float3 p = float3(xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]);
    for (int c = 0; c < C; ++c) {
        device const float* k = cam + c * 16;
        float z = k[8] * p.x + k[9] * p.y + k[10] * p.z + k[11];
        if (z < near) continue;
        float x = k[0] * p.x + k[1] * p.y + k[2] * p.z + k[3];
        float y = k[4] * p.x + k[5] * p.y + k[6] * p.z + k[7];
        float u = k[12] * x / z + k[14], v = k[13] * y / z + k[15];
        int W = dims[c * 3], H = dims[c * 3 + 1], off = dims[c * 3 + 2];
        float r = clamp(k[12] * rad[i] / z, 0.5f, maxr);
        if (u < -r || v < -r || u > float(W) + r || v > float(H) + r) continue;
        int R = max(int(ceil(r)) - 1, 0);
        int cu = int(rint(u)), cv = int(rint(v));
        uint zb = as_type<uint>(z);
        for (int dy = -R; dy <= R; ++dy) {
            int py = cv + dy;
            if (py < 0 || py >= H) continue;
            for (int dx = -R; dx <= R; ++dx) {
                int px = cu + dx;
                if (px < 0 || px >= W || dx * dx + dy * dy > R * R + R) continue;
                atomic_fetch_min_explicit(&zbuf[off + py * W + px], zb, memory_order_relaxed);
            }
        }
    }
}
"""

_LIB = None
_INF_BITS = 0x7F800000


def _cuda_scratch(
    dev: torch.device, n_pix: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reuse scratch only inside the current session, thread and CUDA stream."""
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    key = (
        dev.index if dev.index is not None else torch.cuda.current_device(),
        stream_ptr,
        int(n_pix),
    )

    def allocate():
        return (
            torch.empty((n_pix,), dtype=torch.int32, device=dev),
            torch.empty((n_pix * 4,), dtype=torch.float32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
        )

    zbuf, acc, vis_count, empty_op = get_raster_scratch(key, allocate)
    zbuf.fill_(_INF_BITS)
    acc.zero_()
    vis_count.zero_()
    return zbuf, acc, vis_count, empty_op


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SRC)
    return _LIB


def finish(
    acc: torch.Tensor, wsum: torch.Tensor, zimg: torch.Tensor, fill_holes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """acc: 1x3xHxW weighted colour, wsum: 1x1xHxW, zimg: 1x1xHxW (inf = empty) -> rgb HxWx3, alpha, depth."""
    if fill_holes > 0:
        acc4 = torch.cat([acc, wsum], 1)
        for _ in range(fill_holes):  # normalised convolution into pixels with little weight
            w_cur = acc4[:, 3:4]
            hole = w_cur < 0.3
            acc4 = torch.where(hole, F.avg_pool2d(acc4, 3, 1, 1), acc4)
            zfill = -F.max_pool2d(
                -torch.where(torch.isinf(zimg), torch.full_like(zimg, 1e9), zimg), 3, 1, 1
            )
            zimg = torch.where(hole & torch.isinf(zimg) & (zfill < 1e9), zfill, zimg)
        acc, wsum = acc4[:, :3], acc4[:, 3:4]
    rgb = (acc / wsum.clamp(min=1e-6))[0].permute(1, 2, 0).clamp(0, 1)
    alpha = (wsum[0, 0] / 0.5).clamp(0, 1)
    return rgb, alpha, zimg[0, 0]


def render(
    xyz,
    rgb,
    radius,
    K,
    T_cam_world,
    width,
    height,
    opacity=None,
    max_radius_px=7,
    depth_tol=0.04,
    fill_holes=2,
    near=0.3,
    count_visible: bool = True,
) -> RenderOut:
    from reality_view.native import cuda_kernels

    cuda = cuda_kernels.available(xyz.device)
    if xyz.device.type != "mps" and not cuda:
        return raster_torch.render(
            xyz,
            rgb,
            radius,
            K,
            T_cam_world,
            width,
            height,
            opacity,
            max_radius_px,
            depth_tol,
            fill_holes,
            near,
        )
    dev = xyz.device
    n_pts = int(xyz.shape[0])
    n_pix = width * height
    if cuda:
        zbuf, acc, vis_count, empty_op = _cuda_scratch(dev, n_pix)
        n_vis = 0
        if n_pts > 0 and width > 0 and height > 0:
            cam = torch.cat(
                [
                    T_cam_world[:3, :4].reshape(12).float(),
                    K[0, 0:1].float(),
                    K[1, 1:2].float(),
                    K[0, 2:3].float(),
                    K[1, 2:3].float(),
                ]
            ).contiguous()
            k = cuda_kernels.lib()
            xyz_c = xyz.float().contiguous()
            rgb_c = rgb.float().contiguous()
            rad_c = radius.float().contiguous()
            op_c = opacity.float().contiguous() if opacity is not None else empty_op
            vc = vis_count if count_visible else empty_op.to(torch.int32)
            k.splat_project_depth(
                zbuf, vc, xyz_c, rad_c, cam, width, height, float(near), float(max_radius_px)
            )
            k.splat_project_accum(
                acc,
                zbuf,
                xyz_c,
                rgb_c,
                rad_c,
                op_c,
                cam,
                width,
                height,
                float(near),
                float(max_radius_px),
                float(depth_tol),
            )
            if count_visible:
                n_vis = int(vis_count.item())
        acc_v = acc.view(1, height, width, 4).permute(0, 3, 1, 2)
        zimg = zbuf.view(torch.float32).view(1, 1, height, width).clone()
        rgb_o, alpha, depth = finish(acc_v[:, :3], acc_v[:, 3:4], zimg, fill_holes)
        return RenderOut(rgb_o, alpha, depth, n_vis if count_visible else -1, -1)

    p = xyz @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    z = p[:, 2]
    zc = z.clamp(min=1e-3)
    u = K[0, 0] * p[:, 0] / zc + K[0, 2]
    v = K[1, 1] * p[:, 1] / zc + K[1, 2]
    r = (K[0, 0] * radius / zc).clamp(0.5, max_radius_px)
    vis = (z > near) & (u > -r) & (u < width + r) & (v > -r) & (v < height + r)
    g = torch.stack([u, v, z, r], 1)[vis].contiguous()
    op = opacity[vis] if opacity is not None else torch.ones(g.shape[0], device=dev)
    col = torch.cat([rgb[vis], op[:, None]], 1).contiguous()
    n = int(g.shape[0])
    zbuf = torch.full((n_pix,), _INF_BITS, dtype=torch.int32, device=dev)
    acc = torch.zeros(n_pix * 4, device=dev)
    if n:
        prm = torch.tensor([width, height, n, depth_tol], dtype=torch.float32, device=dev)
        lib = _lib()
        lib.splat_depth(zbuf, g, prm, threads=n)
        lib.splat_accum(acc, zbuf, g, col, prm, threads=n)
    acc = acc.view(height, width, 4)
    zimg = zbuf.view(torch.float32).view(1, 1, height, width)
    rgb_o, alpha, depth = finish(
        acc[..., :3].permute(2, 0, 1)[None], acc[..., 3][None, None], zimg, fill_holes
    )
    return RenderOut(rgb_o, alpha, depth, n, -1)


def render_parts(
    parts: list | tuple,
    K: torch.Tensor,
    T_cam_world: torch.Tensor,
    width: int,
    height: int,
    max_radius_px: int = 7,
    depth_tol: float = 0.04,
    fill_holes: int = 2,
    near: float = 0.3,
    count_visible: bool = False,
    near_hide_sphere: tuple[float, float, float, float, float] | None = None,
    unfiltered_parts: list | tuple = (),
) -> RenderOut:
    """Zero-concat multi-part CUDA Gaussian splat rasterizer with optional in-kernel near-eye culling."""
    from reality_view.native import cuda_kernels

    dev = K.device
    all_c = [(p.xyz, p.rgb, p.radius) for p in parts if p is not None and int(p.xyz.shape[0]) > 0]
    all_u = [
        (p.xyz, p.rgb, p.radius)
        for p in unfiltered_parts
        if p is not None and int(p.xyz.shape[0]) > 0
    ]
    if not (cuda_kernels.available(dev) and width > 0 and height > 0):
        xs = [t[0] for t in (all_c + all_u)]
        cs = [t[1] for t in (all_c + all_u)]
        rs = [t[2] for t in (all_c + all_u)]
        if not xs:
            z = torch.zeros((0, 3), dtype=torch.float32, device=dev)
            return render(
                z,
                z,
                torch.zeros((0,), dtype=torch.float32, device=dev),
                K,
                T_cam_world,
                width,
                height,
                max_radius_px=max_radius_px,
                depth_tol=depth_tol,
                fill_holes=fill_holes,
                near=near,
                count_visible=count_visible,
            )
        return render(
            torch.cat(xs),
            torch.cat(cs),
            torch.cat(rs),
            K,
            T_cam_world,
            width,
            height,
            max_radius_px=max_radius_px,
            depth_tol=depth_tol,
            fill_holes=fill_holes,
            near=near,
            count_visible=count_visible,
        )

    n_pix = width * height
    zbuf, acc, vis_count, empty_op = _cuda_scratch(dev, n_pix)
    n_vis = 0
    if all_c or all_u:
        cam = torch.cat(
            [
                T_cam_world[:3, :4].reshape(12).float(),
                K[0, 0:1].float(),
                K[1, 1:2].float(),
                K[0, 2:3].float(),
                K[1, 2:3].float(),
            ]
        ).contiguous()
        k = cuda_kernels.lib()
        vc = vis_count if count_visible else empty_op.to(torch.int32)
        prep_c = []
        for x, c, r in all_c:
            xc = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.float().contiguous()
            cc = c if (c.dtype == torch.float32 and c.is_contiguous()) else c.float().contiguous()
            rc = r if (r.dtype == torch.float32 and r.is_contiguous()) else r.float().contiguous()
            prep_c.append((xc, cc, rc))
            if near_hide_sphere is not None and near_hide_sphere[4] > 0.0:
                ex, ey, ez, zcut, nh = near_hide_sphere
                k.splat_project_depth_occl(
                    zbuf,
                    vc,
                    xc,
                    rc,
                    cam,
                    width,
                    height,
                    float(near),
                    float(max_radius_px),
                    float(ex),
                    float(ey),
                    float(ez),
                    float(zcut),
                    float(nh),
                )
            else:
                k.splat_project_depth(
                    zbuf, vc, xc, rc, cam, width, height, float(near), float(max_radius_px)
                )
        prep_u = []
        for x, c, r in all_u:
            xc = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.float().contiguous()
            cc = c if (c.dtype == torch.float32 and c.is_contiguous()) else c.float().contiguous()
            rc = r if (r.dtype == torch.float32 and r.is_contiguous()) else r.float().contiguous()
            prep_u.append((xc, cc, rc))
            k.splat_project_depth(
                zbuf, vc, xc, rc, cam, width, height, float(near), float(max_radius_px)
            )

        for xc, cc, rc in prep_c:
            if near_hide_sphere is not None and near_hide_sphere[4] > 0.0:
                ex, ey, ez, zcut, nh = near_hide_sphere
                k.splat_project_accum_occl(
                    acc,
                    zbuf,
                    xc,
                    cc,
                    rc,
                    empty_op,
                    cam,
                    width,
                    height,
                    float(near),
                    float(max_radius_px),
                    float(depth_tol),
                    float(ex),
                    float(ey),
                    float(ez),
                    float(zcut),
                    float(nh),
                )
            else:
                k.splat_project_accum(
                    acc,
                    zbuf,
                    xc,
                    cc,
                    rc,
                    empty_op,
                    cam,
                    width,
                    height,
                    float(near),
                    float(max_radius_px),
                    float(depth_tol),
                )
        for xc, cc, rc in prep_u:
            k.splat_project_accum(
                acc,
                zbuf,
                xc,
                cc,
                rc,
                empty_op,
                cam,
                width,
                height,
                float(near),
                float(max_radius_px),
                float(depth_tol),
            )
        if count_visible:
            n_vis = int(vis_count.item())
    acc_v = acc.view(1, height, width, 4).permute(0, 3, 1, 2)
    zimg = zbuf.view(torch.float32).view(1, 1, height, width).clone()
    rgb_o, alpha, depth = finish(acc_v[:, :3], acc_v[:, 3:4], zimg, fill_holes)
    return RenderOut(rgb_o, alpha, depth, n_vis if count_visible else -1, -1)


def depth_multi(
    xyz: torch.Tensor,
    radius: torch.Tensor,
    T_cw: torch.Tensor,
    K: torch.Tensor,
    sizes: list[tuple[int, int]],
    max_radius_px: float = 4.0,
    near: float = 0.5,
) -> list[torch.Tensor]:
    """Depth maps (inf = empty) of the Gaussians from C cameras in one GPU pass. T_cw C x 4 x 4, K C x 3 x 3,
    sizes [(H, W)] per camera."""
    dev = xyz.device
    C = len(sizes)
    from reality_view.native import cuda_kernels

    cuda = cuda_kernels.available(dev)
    if (
        dev.type != "mps" and not cuda
    ):  # CPU (or CUDA without kernels): per-camera PyTorch rasterizer
        out = []
        for c, (h, w) in enumerate(sizes):
            o = raster_torch.render(
                xyz,
                torch.zeros_like(xyz),
                radius,
                K[c],
                T_cw[c],
                w,
                h,
                max_radius_px=int(max_radius_px),
                fill_holes=0,
                near=near,
            )
            out.append(o.depth)
        return out
    cam = (
        torch.cat(
            [
                T_cw[:, :3, :4].reshape(C, 12),
                K[:, 0, 0:1],
                K[:, 1, 1:2],
                K[:, 0, 2:3],
                K[:, 1, 2:3],
            ],
            1,
        )
        .float()
        .contiguous()
    )
    offs = np.concatenate([[0], np.cumsum([h * w for h, w in sizes])[:-1]])
    dims = torch.tensor(
        [[w, h, int(o)] for (h, w), o in zip(sizes, offs)], dtype=torch.int32, device=dev
    )
    total = int(sum(h * w for h, w in sizes))
    zbuf = torch.full((total,), _INF_BITS, dtype=torch.int32, device=dev)
    n = int(xyz.shape[0])
    if n:
        if cuda:
            cuda_kernels.lib().splat_depth_multi(
                zbuf,
                xyz.float().contiguous(),
                radius.float().contiguous(),
                cam,
                dims,
                C,
                float(max_radius_px),
                float(near),
            )
            z = zbuf.view(torch.float32)
            return [z[int(o) : int(o) + h * w].view(h, w) for (h, w), o in zip(sizes, offs)]
        prm = torch.tensor([n, C, max_radius_px, near], dtype=torch.float32, device=dev)
        _lib().splat_depth_multi(
            zbuf, xyz.contiguous(), radius.contiguous(), cam, dims, prm, threads=n
        )
    z = zbuf.view(torch.float32)
    return [z[int(o) : int(o) + h * w].view(h, w) for (h, w), o in zip(sizes, offs)]
