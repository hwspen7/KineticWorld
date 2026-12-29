"""Ego vehicle body ray-hit and camera-grid masking utilities (AV2 rig)."""

from __future__ import annotations

import numpy as np

# AV2 ego car (Ford Fusion Hybrid) side profile, metres above the ground, rear -> front. The roof is capped:
# the cameras sit on a rack that overhangs it, so it never appears in the images.
_BODY_TOP = np.array(
    [
        [-1.15, 0.50],
        [-1.15, 0.92],
        [-0.95, 1.00],
        [-0.45, 1.05],
        [0.20, 1.25],
        [2.45, 1.10],
        [2.70, 1.00],
        [3.60, 0.85],
        [3.85, 0.60],
    ]
)
_BODY_HALF_W = 0.95


def ego_body_hit(
    d: np.ndarray, o: np.ndarray, ground_z: float = -0.30, pad: float = 0.10
) -> np.ndarray:
    """Rays (unit directions d N x 3 from o, ego frame) that hit the car's own body (hood, trunk, fenders).

    Catches the glossy trunk/fender edges the ground-footprint test misses: rays that graze the body and
    meet the ground far outside the footprint (those pixels mirror the sky and were pasted onto the road
    behind the car as blue blobs). ground_z: ground height in the ego frame (AV2: origin at the rear axle
    centre, ~0.3 m above the ground).
    """
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    hit = np.zeros(len(d), bool)
    x0, x1 = _BODY_TOP[0, 0], _BODY_TOP[-1, 0]
    for s in np.arange(0.3, 6.0, 0.02):
        p = o + s * d
        zg = p[:, 2] - ground_z
        top = np.interp(p[:, 0], _BODY_TOP[:, 0], _BODY_TOP[:, 1], left=-1, right=-1) + 0.04
        hw = np.where(
            zg < 0.95, _BODY_HALF_W, _BODY_HALF_W - (zg - 0.95) / 0.52 * 0.40
        )  # tumblehome
        hw = hw * (
            0.55 + 0.45 * np.sqrt(np.clip(np.minimum(p[:, 0] - x0, x1 - p[:, 0]) / 0.9, 0, 1))
        )  # round ends
        hit |= (
            (zg < top)
            & (zg > 0.15)
            & (np.abs(p[:, 1]) < hw + pad)
            & (p[:, 0] > x0 - pad)
            & (p[:, 0] < x1 + pad)
        )
    return hit


def ego_mask_grid(
    K: np.ndarray, T_ego_cam: np.ndarray, h: int, w: int, body: bool = False
) -> np.ndarray:
    """Pixels looking at our own car: rays that would meet the ground inside the (padded) ego footprint;
    with body=True also rays that hit the body itself (trunk/fender edges, see ego_body_hit). body=True is
    for texture sources only: geometry sources drop masked cells, and there it hollowed out a nearby car.
    """
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack(
        [(jj + 0.5 - K[0, 2]) / K[0, 0], (ii + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(jj, float)],
        -1,
    )
    d = rays.reshape(-1, 3) @ T_ego_cam[:3, :3].T
    o = T_ego_cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[2] / d[:, 2]
    g = o[None, :2] + t[:, None] * d[:, :2]
    foot = (d[:, 2] < 0) & (g[:, 0] > -3.6) & (g[:, 0] < 5.5) & (np.abs(g[:, 1]) < 2.0)
    return (foot | ego_body_hit(d, o) if body else foot).reshape(h, w)
