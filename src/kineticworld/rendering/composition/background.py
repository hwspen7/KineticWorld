"""Sky gradient + ground-plane fallback for pixels without geometry or real sky."""

from __future__ import annotations

import numpy as np
import torch

from kineticworld.geometry.camera import pixel_rays_torch


def background(
    K: torch.Tensor,
    T_world_cam: np.ndarray,
    ground_z: float,
    height: int,
    width: int,
    ground_rgb: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sky gradient above the horizon, asphalt ground plane (with distance haze) below it, per pixel ray."""
    dev = K.device
    rays = pixel_rays_torch(height, width, K, center_offset=0.0)
    R = torch.tensor(T_world_cam[:3, :3], dtype=torch.float32, device=dev)
    d = rays @ R.T
    d = d / d.norm(dim=-1, keepdim=True)
    elev = d[..., 2:3]
    sky_top, sky_hor = torch.tensor([0.55, 0.68, 0.85], device=dev), torch.tensor(
        [0.82, 0.85, 0.88], device=dev
    )
    sky = sky_hor + (sky_top - sky_hor) * elev.clamp(0, 0.5) / 0.5
    cam_h = float(T_world_cam[2, 3]) - ground_z
    dist = cam_h / (-elev).clamp(min=1e-3)
    haze = (dist / 120.0).clamp(0, 1)
    g = ground_rgb if ground_rgb is not None else torch.tensor([0.40, 0.40, 0.41], device=dev)
    ground = g * (1 - haze) + sky_hor * haze
    return torch.where(elev < 0, ground, sky)
