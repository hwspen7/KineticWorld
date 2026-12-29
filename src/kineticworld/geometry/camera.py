"""Virtual camera: intrinsics from FOV, look-at, chase/top-down presets relative to the ego car.

Conventions: ego frame x forward, y left, z up (AV2). Camera frame OpenCV (x right, y down, z forward).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kineticworld.geometry.se3 import make_se3

if TYPE_CHECKING:
    import torch


_PIXEL_GRID_CACHE: dict[tuple[int, int, float, str], tuple["torch.Tensor", "torch.Tensor"]] = {}


def pixel_rays_torch(
    height: int, width: int, K: "torch.Tensor", center_offset: float = 0.5
) -> "torch.Tensor":
    """Return H x W x 3 unnormalized camera-frame rays [(u - cx)/fx, (v - cy)/fy, 1] on K's device."""
    import torch

    dev = K.device
    key = (int(height), int(width), float(center_offset), str(dev))
    grid = _PIXEL_GRID_CACHE.get(key)
    if grid is None:
        vv, uu = torch.meshgrid(
            torch.arange(height, device=dev, dtype=torch.float32) + center_offset,
            torch.arange(width, device=dev, dtype=torch.float32) + center_offset,
            indexing="ij",
        )
        if len(_PIXEL_GRID_CACHE) >= 32:
            _PIXEL_GRID_CACHE.clear()
        grid = (uu, vv)
        _PIXEL_GRID_CACHE[key] = grid
    uu, vv = grid
    return torch.stack(
        [(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1
    )


def closest_camera(
    images: dict[str, np.ndarray], T_ego_cam: dict[str, np.ndarray], axis_ego: np.ndarray
) -> str:
    """Pick the available camera whose forward (+z) axis in the ego frame aligns best with `axis_ego`."""
    return max(images, key=lambda c: float(T_ego_cam[c][:3, 2] @ axis_ego))


def crop_resize_image(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Aspect-preserving cover-resize and center-crop of an H x W x C image to (height, width)."""
    import cv2

    scale = max(width / img.shape[1], height / img.shape[0])
    resized = cv2.resize(
        img,
        (int(round(img.shape[1] * scale)), int(round(img.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    ry, rx = (resized.shape[0] - height) // 2, (resized.shape[1] - width) // 2
    return resized[ry : ry + height, rx : rx + width]


def intrinsics_from_fov(width: int, height: int, hfov_deg: float) -> np.ndarray:
    fx = 0.5 * width / np.tan(np.deg2rad(hfov_deg) / 2)
    return np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1]], dtype=np.float64)


def look_at(
    eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])
) -> np.ndarray:
    """4x4 camera -> parent transform for a camera at `eye` looking at `target`."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:  # looking straight along `up`
        x = np.cross(z, np.array([1.0, 0.0, 0.0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return make_se3(np.stack([x, y, z], axis=1), eye)


@dataclass
class OrbitCamera:
    """Chase cam orbiting the ego car. azimuth 0 = directly behind, positive = towards the left side."""

    distance: float = 12.0
    height: float = 5.5
    azimuth_deg: float = 0.0
    look_ahead: float = 10.0
    hfov_deg: float = 75.0
    top_down: bool = False

    def T_ego_cam(self) -> np.ndarray:
        if self.top_down:
            eye = np.array([2.0, 0.0, 35.0])
            return look_at(eye, np.array([2.0, 0.0, 0.0]), up=np.array([1.0, 0.0, 0.0]))
        a = np.deg2rad(self.azimuth_deg)
        eye = np.array([-self.distance * np.cos(a), -self.distance * np.sin(a), self.height])
        target = np.array([self.look_ahead * np.cos(a), self.look_ahead * np.sin(a), 0.5])
        return look_at(eye, target)

    def handle_key(self, key: int) -> bool:
        """OpenCV key codes. Returns True if the key was consumed."""
        k = chr(key) if 0 <= key < 256 else ""
        if k == "a":
            self.azimuth_deg -= 10
        elif k == "d":
            self.azimuth_deg += 10
        elif k == "w":
            self.height = min(self.height + 1.0, 40.0)
        elif k == "s":
            self.height = max(self.height - 1.0, 0.5)
        elif k == "z":
            self.distance = max(self.distance - 1.0, 3.0)
        elif k == "x":
            self.distance = min(self.distance + 1.0, 60.0)
        elif k == "t":
            self.top_down = not self.top_down
        elif k == "r":
            self.__init__(hfov_deg=self.hfov_deg)
        else:
            return False
        return True
