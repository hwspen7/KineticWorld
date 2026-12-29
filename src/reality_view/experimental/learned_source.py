"""Photos-only geometry source: our trained GeometryNet turns each camera frame into per-pixel Gaussians.

No LiDAR, no boxes: depth and the moving-object mask come from the network. Moving pixels become a
transient layer (replaced every update); static pixels go into the accumulated map.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from reality_view.data.depth_dataset import LONG_SIDE, SHORT_SIDE
from reality_view.data.harness import FrameSet
from reality_view.reconstruction.depth.geometry_net import GeometryNet
from reality_view.geometry.ego import ego_body_hit, ego_mask_grid
from reality_view.mapping.stream_map import Gaussians

_POOL = ThreadPoolExecutor(max_workers=8)


class LearnedGeometrySource:
    name = "photos-only geometry net [B] v1 (no LiDAR)"

    def __init__(
        self,
        device: torch.device,
        ckpt: str | Path,
        max_range_m: float = 80.0,
        edge_ratio: float = 1.10,
        dyn_thresh: float = 0.5,
    ):
        self.dev = device
        cfg_path = Path(ckpt).expanduser().parent / "model_cfg.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        self.net = GeometryNet(**cfg).to(device)
        missing = self.net.load_state_dict(
            torch.load(Path(ckpt).expanduser(), map_location=device), strict=False
        )
        assert not [k for k in missing.missing_keys if not k.startswith("backbone.")], missing
        self.net.backbone.half()
        self.net.eval()
        self.max_range = max_range_m
        self.stride = 1
        self.shadow_margin = 0.0
        self.last_views = None
        self.started_moving = []
        self.edge_ratio = edge_ratio
        self.dyn_thresh = dyn_thresh
        self._ego: dict[tuple, torch.Tensor] = {}

    @torch.inference_mode()
    def predict(
        self, images: list[np.ndarray], Ks: list[np.ndarray]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same-shape images (already at net resolution) -> depth B x H x W, moving prob, rgb B x H x W x 3."""
        x = torch.from_numpy(np.stack(images)).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        fx = torch.tensor([K[0, 0] for K in Ks], device=self.dev, dtype=torch.float32)
        depth, logit = self.net.head_forward(self.net.features(x.half()), x, fx)
        return depth, torch.sigmoid(logit), x.permute(0, 2, 3, 1)

    def update(self, fs: FrameSet):
        cams = list(fs.images)
        sizes = {
            c: (
                (SHORT_SIDE, LONG_SIDE)
                if fs.images[c].shape[0] > fs.images[c].shape[1]
                else (LONG_SIDE, SHORT_SIDE)
            )
            for c in cams
        }
        small = dict(
            zip(
                cams,
                _POOL.map(
                    lambda c: cv2.resize(fs.images[c], sizes[c], interpolation=cv2.INTER_AREA), cams
                ),
            )
        )
        st_parts, dy_parts = [], []
        for portrait in (False, True):
            group = [c for c in cams if (sizes[c][1] > sizes[c][0]) == portrait]
            if not group:
                continue
            w, h = sizes[group[0]]
            Ks = []
            for c in group:
                K = fs.K[c].copy()
                K[0] *= w / fs.images[c].shape[1]
                K[1] *= h / fs.images[c].shape[0]
                Ks.append(K)
            depth, pdyn, rgb = self.predict([small[c] for c in group], Ks)
            for i, c in enumerate(group):
                st, dy = self._to_gaussians(fs, c, Ks[i], depth[i], pdyn[i], rgb[i])
                st_parts.append(st)
                dy_parts.append(dy)
        cat = lambda gs, f: torch.cat([getattr(g, f) for g in gs])  # noqa: E731
        static = Gaussians(cat(st_parts, "xyz"), cat(st_parts, "rgb"), cat(st_parts, "radius"))
        dynamic = Gaussians(cat(dy_parts, "xyz"), cat(dy_parts, "rgb"), cat(dy_parts, "radius"))
        return static, dynamic, None, fs.tick_ts_ns / 1e9

    def _to_gaussians(
        self,
        fs: FrameSet,
        cam: str,
        K: np.ndarray,
        D: torch.Tensor,
        P: torch.Tensor,
        rgb: torch.Tensor,
    ):
        dev = self.dev
        H, W = D.shape
        key = (cam, H, W)
        if key not in self._ego:
            self._ego[key] = torch.from_numpy(ego_mask_grid(K, fs.T_ego_cam[cam], H, W)).to(dev)
        T_wc = torch.tensor(
            fs.T_world_ego_at_image[cam] @ fs.T_ego_cam[cam], dtype=torch.float32, device=dev
        )
        bright = rgb.mean(-1)
        sat = rgb.max(-1).values - rgb.min(-1).values
        sky = (bright > 0.5) & (
            (rgb[..., 2] > rgb[..., 0] + 0.04) | ((sat < 0.1) & (bright > 0.72))
        )
        # drop pixels straddling depth edges (the net blends foreground/background there -> flying pixels)
        D4 = D[None, None]
        dmax = F.max_pool2d(D4, 3, 1, 1)[0, 0]
        dmin = -F.max_pool2d(-D4, 3, 1, 1)[0, 0]
        valid = (D < self.max_range) & ~sky & ~self._ego[key] & (dmax <= dmin * self.edge_ratio)
        ii, jj = torch.nonzero(valid, as_tuple=True)
        z = D[ii, jj]
        x = (jj.float() + 0.5 - float(K[0, 2])) / float(K[0, 0]) * z
        y = (ii.float() + 0.5 - float(K[1, 2])) / float(K[1, 1]) * z
        pw = torch.stack([x, y, z], 1) @ T_wc[:3, :3].T + T_wc[:3, 3]
        col = rgb[ii, jj]
        radius = z / float(K[0, 0]) * 0.7
        ego_z = float(fs.T_world_ego_at_tick[2, 3])
        keep = pw[:, 2] - ego_z < 30.0
        moving = (P[ii, jj] > self.dyn_thresh) & keep
        st = keep & ~moving
        return Gaussians(pw[st], col[st], radius[st]), Gaussians(
            pw[moving], col[moving], radius[moving]
        )
