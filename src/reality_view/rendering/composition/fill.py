"""Screen-space hole filling and contact shadows for the rendered world view.

push_pull: pyramid (push-pull) interpolation. Holes take the colour of the nearest surrounding surfaces at every
scale, so a patch of never-observed road under a car continues the road around it instead of a flat grey fallback.
contact_shadows: soft darkening of the ground under every vehicle box (ambient-occlusion style), the dark contact
zone real cars always have; the map itself carves the baked shadows of moving cars away.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from reality_view.geometry.camera import pixel_rays_torch


def push_pull(rgb: torch.Tensor, w: torch.Tensor, levels: int = 9) -> torch.Tensor:
    """rgb H x W x C, w H x W in [0, 1] (confidence) -> H x W x C with every pixel filled."""
    x = (rgb * w[..., None]).permute(2, 0, 1)[None]
    a = w[None, None]
    pyr = []
    for _ in range(levels):  # push: weighted averages down to coarse levels
        pyr.append((x, a))
        if min(x.shape[-2:]) < 4:
            break
        x = F.avg_pool2d(x, 2, ceil_mode=True)
        a = F.avg_pool2d(a, 2, ceil_mode=True)
    col = x / a.clamp(min=1e-6)
    for x_l, a_l in reversed(pyr[:-1]):  # pull: fill each level's gaps from the level below
        up = F.interpolate(col, size=x_l.shape[-2:], mode="bilinear", align_corners=False)
        c_l = x_l / a_l.clamp(min=1e-6)
        k = a_l.clamp(0, 1)
        col = c_l * k + up * (1 - k)
    return col[0].permute(1, 2, 0)


def _push_pull_two(
    rgb_a: torch.Tensor, w_a: torch.Tensor, rgb_b: torch.Tensor, w_b: torch.Tensor, levels: int = 9
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run two push-pull pyramids in one fused spatial pyramid pass (identical numerical result)."""
    ca = rgb_a.shape[-1]
    x = torch.cat(
        [(rgb_a * w_a[..., None]).permute(2, 0, 1), (rgb_b * w_b[..., None]).permute(2, 0, 1)],
        dim=0,
    )[None]
    a = torch.stack([w_a, w_b], dim=0)[None]
    pyr = []
    for _ in range(levels):
        pyr.append((x, a))
        if min(x.shape[-2:]) < 4:
            break
        x = F.avg_pool2d(x, 2, ceil_mode=True)
        a = F.avg_pool2d(a, 2, ceil_mode=True)
    a_exp = torch.cat(
        [a[:, :1].expand(-1, ca, -1, -1), a[:, 1:2].expand(-1, rgb_b.shape[-1], -1, -1)], dim=1
    )
    col = x / a_exp.clamp(min=1e-6)
    for x_l, a_l in reversed(pyr[:-1]):
        up = F.interpolate(col, size=x_l.shape[-2:], mode="bilinear", align_corners=False)
        a_le = torch.cat(
            [a_l[:, :1].expand(-1, ca, -1, -1), a_l[:, 1:2].expand(-1, rgb_b.shape[-1], -1, -1)],
            dim=1,
        )
        c_l = x_l / a_le.clamp(min=1e-6)
        k = a_le.clamp(0, 1)
        col = c_l * k + up * (1 - k)
    out = col[0].permute(1, 2, 0)
    return out[..., :ca], out[..., ca:]


def ground_fill(
    rgb: torch.Tensor,
    alpha: torch.Tensor,
    depth: torch.Tensor,
    K: torch.Tensor,
    T_wc: torch.Tensor,
    ground_z: float,
    fallback: torch.Tensor,
    fade_m: float = 70.0,
    far: torch.Tensor | None = None,
    fringe_px: int = 0,
    haze_m: float = 0.0,
    exclude: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fill below-horizon holes of the render from the surrounding ROAD only (pixels whose surface lies within 25 cm
    of the ground plane), so a never-observed patch continues the asphalt / lane colours around it. Holes above the
    horizon are left to the sky. Returns the composited H x W x 3 image.

    far (W34): far-field image (distant scenery / horizon haze per direction). A hole whose ground point lies far
    behind the road around it (the gap above a roof, between buildings) is not road: something occludes that ground,
    so it shows the far field instead of asphalt."""
    H, W = alpha.shape
    ray = pixel_rays_torch(H, W, K)
    rw = ray @ T_wc[:3, :3].T
    below = rw[..., 2] < 0
    z = T_wc[2, 3] + rw[..., 2] * torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
    valid_seed = torch.isfinite(depth)
    if exclude is not None:
        valid_seed = valid_seed & ~exclude
    road = valid_seed & ((z - ground_z).abs() < 0.25)
    if (
        fringe_px > 0
    ):  # dark fringes of mover holes (car underside / shadow leftovers): outliers -> refilled (W38)
        hole = (alpha < 0.5).float()[None, None]
        near_hole = F.max_pool2d(hole, 2 * fringe_px + 1, 1, fringe_px)[0, 0] > 0
        lum = rgb.mean(-1)
        rw_ = (alpha * road.float())[None, None]
        loc = F.avg_pool2d(
            (lum * alpha * road.float())[None, None], 31, 1, 15, count_include_pad=False
        )
        loc = (loc / F.avg_pool2d(rw_, 31, 1, 15, count_include_pad=False).clamp(min=1e-3))[0, 0]
        dark = road & near_hole & (lum < loc * 0.7)
        alpha = torch.where(dark, torch.zeros_like(alpha), alpha)
        road = road & ~dark
    w = alpha * road.float()
    if float(w.sum()) < 100:
        return rgb * alpha[..., None] + fallback * (1 - alpha[..., None])
    w_any = alpha * valid_seed.float()
    if far is not None:
        d_seed = torch.where(road, depth, torch.zeros_like(depth))
        road_and_d, any_fill = _push_pull_two(
            torch.cat([rgb, d_seed[..., None]], -1), w, rgb, w_any
        )
        road_fill, d_road = road_and_d[..., :3], road_and_d[..., 3]
    else:
        road_fill, any_fill = _push_pull_two(rgb, w, rgb, w_any)
        d_road = None
    # small holes (gaps in walls behind pedestrians, poles): continue whatever surrounds them; large ones: road only
    surf_m = ((alpha > 0.5) if exclude is None else ((alpha > 0.5) & ~exclude)).float()[None, None]
    near_surface = (
        F.max_pool2d(F.max_pool2d(surf_m, (41, 1), 1, (20, 0)), (1, 41), 1, (0, 20))[0, 0] > 0
    )
    small = (
        F.avg_pool2d(
            F.avg_pool2d(surf_m, (41, 1), 1, (20, 0), count_include_pad=False),
            (1, 41),
            1,
            (0, 20),
            count_include_pad=False,
        )[0, 0]
        > 0.35
    )
    filled = torch.where((near_surface & small)[..., None], any_fill, road_fill)
    # beyond the mapped range the ground fades into the old background (distance haze), not a grey wall
    cam_h = (T_wc[2, 3] - ground_z).clamp(min=0.5)
    dist = cam_h / (-rw[..., 2] / rw.norm(dim=-1)).clamp(min=1e-3)
    k = ((fade_m - dist) / 30.0).clamp(0, 1)[..., None]
    if (
        haze_m > 0
    ):  # r15: the road thins out into the haze with distance (no flat pale band where the map ends)
        k = torch.exp(-(dist - (fade_m - 30.0)).clamp(min=0) / haze_m)[..., None]
    k = torch.maximum(
        k, (near_surface & small)[..., None].float()
    )  # small gaps keep their surroundings at any range
    if far is not None:
        t_g = cam_h / (-rw[..., 2]).clamp(
            min=1e-4
        )  # camera-z depth of the ground plane along each ray
        behind = ((t_g - (d_road * 1.3 + 3.0)) / (d_road * 0.3 + 3.0)).clamp(0, 1)[
            ..., None
        ]  # soft
        behind = (
            behind * (~(near_surface & small))[..., None].float()
        )  # small gaps keep their surroundings
        bh_c = behind.permute(2, 0, 1)[None]
        bh_c = F.avg_pool2d(
            F.avg_pool2d(bh_c, (15, 1), 1, (7, 0), count_include_pad=False),
            (1, 15),
            1,
            (0, 7),
            count_include_pad=False,
        )
        behind = bh_c[0].permute(1, 2, 0)
        filled = filled * (1 - behind) + far * behind
        k = torch.maximum(k, behind)
        fallback = torch.where(below[..., None], far, fallback)
    bg = torch.where(below[..., None], filled * k + fallback * (1 - k), fallback)
    return rgb * alpha[..., None] + bg * (1 - alpha[..., None])


def contact_shadows(
    depth: torch.Tensor,
    K: torch.Tensor,
    T_wc: torch.Tensor,
    ground_z: float,
    boxes: dict | None,
    strength: float = 0.55,
    soft_m: float = 0.6,
) -> torch.Tensor:
    """Multiplier H x W (1 = unshadowed) for ground pixels under vehicle boxes. depth: H x W (inf = none, then the
    ground plane is used); boxes: dict c (B,3), R (B,3,3 box->world), half (B,3)."""
    H, W = depth.shape
    dev = depth.device
    out = torch.ones(H, W, device=dev)
    if boxes is None or len(boxes["c"]) == 0:
        return out
    import os

    ray = pixel_rays_torch(H, W, K)
    if depth.is_cuda and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
        from reality_view.native.cuda_boxes_ops import cuda_contact_shadows

        cu_cs = cuda_contact_shadows(depth, ray, T_wc, boxes, ground_z, strength, soft_m)
        if cu_cs is not None:
            return cu_cs
    rw = ray @ T_wc[:3, :3].T
    o = T_wc[:3, 3]
    t_g = (ground_z - o[2]) / rw[..., 2].clamp(
        max=-1e-4
    )  # depth (z) to the ground plane (cam z = ray z = 1)
    d = torch.where(
        torch.isfinite(depth), depth, torch.where(rw[..., 2] < 0, t_g, torch.full_like(t_g, 1e9))
    )
    p = o + rw * d[..., None]
    near_ground = (p[..., 2] - ground_z).abs() < 1.0
    sel = torch.nonzero(near_ground.reshape(-1)).squeeze(1)
    if sel.numel() == 0:
        return out
    q = p.reshape(-1, 3)[sel]
    B = len(boxes["c"])
    c_b = boxes["c"]  # B x 3
    R_b = boxes["R"]  # B x 3 x 3
    h_b = boxes["half"]  # B x 3
    occ = torch.zeros(q.shape[0], device=dev)
    # Process in bounded point chunks across all B boxes simultaneously to avoid per-box kernel loop.
    chunk_q = max(8192, min(q.shape[0], 4_000_000 // max(B, 1)))
    hx_95 = h_b[:, 0:1] * 0.95
    hy_90 = h_b[:, 1:2] * 0.9
    hx_in = h_b[:, 0:1] + 0.3
    hy_in = h_b[:, 1:2] + 0.2
    hz_b = h_b[:, 2:3]
    inv_soft2 = -1.0 / (soft_m * soft_m)
    for i0 in range(0, q.shape[0], chunk_q):
        qc = q[i0 : i0 + chunk_q]
        loc = torch.bmm(qc.unsqueeze(0).expand(B, -1, -1) - c_b.unsqueeze(1), R_b)  # B x Qc x 3
        dx = (loc[..., 0].abs() - hx_95).clamp(min=0)
        dy = (loc[..., 1].abs() - hy_90).clamp(min=0)
        dist2 = dx * dx + dy * dy
        on_ground = ((loc[..., 2] + hz_b).abs() < 0.3).float()
        inner = torch.exp(-((loc[..., 0] / hx_in) ** 2 + (loc[..., 1] / hy_in) ** 2))
        s = torch.exp(dist2 * inv_soft2) * (0.6 + 0.4 * inner) * on_ground
        occ[i0 : i0 + chunk_q] = s.max(dim=0).values
    out.view(-1)[sel] = 1 - strength * occ
    return out
