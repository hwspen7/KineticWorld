"""Screen-space clean-up of the rendered point map before hole filling (r10).

The raw map render has three kinds of loose dots that the fill / fixer then smear or flicker:
  * sprinkles: road that is only a scatter of points (edges of the holes cars leave, far-view road). The fill
    showed through between them as a dotted two-texture patch with a ragged outline;
  * dark fringe: car-underside / shadow leftovers at the rim of a hole, much darker than the road around them;
  * specks: a few isolated pixels with nothing around them (in the sky, off a tree, next to a wall).
All three are handed to the hole fill (alpha 0) instead of being drawn.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from kineticworld.geometry.camera import pixel_rays_torch


def _sep_avg(x: torch.Tensor, k: int, pad: int) -> torch.Tensor:
    return F.avg_pool2d(F.avg_pool2d(x, (k, 1), 1, (pad, 0)), (1, k), 1, (0, pad))


def _sep_max(x: torch.Tensor, k: int, pad: int) -> torch.Tensor:
    return F.max_pool2d(F.max_pool2d(x, (k, 1), 1, (pad, 0)), (1, k), 1, (0, pad))


def clean_render(
    rgb: torch.Tensor,
    alpha: torch.Tensor,
    depth: torch.Tensor,
    K: torch.Tensor,
    T_wc: torch.Tensor,
    ground_z: float,
    protect: torch.Tensor | None = None,
    sparse_cov: float = 0.8,
    speck_cov: float = 0.3,
    fringe_px: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """rgb H x W x 3, alpha / depth H x W. protect: H x W bool, pixels never removed (movers, our own car).
    Returns (alpha, depth) with the loose dots removed."""
    H, W = alpha.shape
    ray = pixel_rays_torch(H, W, K)
    rz = ray[..., 0] * T_wc[2, 0] + ray[..., 1] * T_wc[2, 1] + T_wc[2, 2]
    fin = torch.isfinite(depth)
    z = T_wc[2, 3] + rz * torch.where(fin, depth, torch.zeros_like(depth))
    solid = (alpha > 0.5) & fin
    road = solid & ((z - ground_z).abs() < 0.3)
    sf = solid.float()[None, None]
    cov9 = _sep_avg(sf, 9, 4)[0, 0]
    cov7 = _sep_avg(sf, 7, 3)[0, 0]
    # road sprinkles: grow the sparse zone a little so no dotted rim is left around it
    sparse = road & (cov9 < sparse_cov)
    sparse = (_sep_max(sparse.float()[None, None], 5, 2)[0, 0] > 0) & road & (cov9 < 0.97)
    drop = sparse | (solid & (cov7 < speck_cov))
    if fringe_px > 0:
        hole = (~solid).float()[None, None]
        kf = 2 * fringe_px + 1
        near_hole = _sep_max(hole, kf, fringe_px)[0, 0] > 0
        lum = rgb.mean(-1)
        rf = road.float()[None, None]
        # Pack lum*road and road mask into 2 channels for a single separable 41x41 box blur (~40x fewer taps)
        pair = _sep_avg(torch.cat([(lum * road.float())[None, None], rf], 1), 41, 20)
        loc = pair[0, 0] / pair[0, 1].clamp(min=1e-3)
        drop = drop | (road & near_hole & (lum < loc * 0.72))
    if protect is not None:
        drop = drop & ~protect
    return torch.where(drop, torch.zeros_like(alpha), alpha), torch.where(
        drop, torch.full_like(depth, float("inf")), depth
    )


def ground_offset(xyz: torch.Tensor, T_we, radius_m: float = 6.0) -> float | None:
    """Height of the ego frame origin above the road: median height of the map points in the low layer (1.2 m below
    to 0.05 m below the origin) within 6 m of the car, which is nearly all the lane it drives in. None if too few.
    """
    import numpy as np

    p = xyz[:: max(1, xyz.shape[0] // 4_000_000)]
    e = torch.tensor(np.asarray(T_we)[:3, 3], dtype=p.dtype, device=p.device)
    d = p - e
    m = (d[:, :2].norm(dim=1) < radius_m) & (d[:, 2] > -1.2) & (d[:, 2] < -0.05)
    if int(m.sum()) < 1000:
        return None
    return float(-d[m, 2].median())
