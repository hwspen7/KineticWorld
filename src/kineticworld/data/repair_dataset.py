"""Dataset and exposure-matching helpers for held-out-camera render-repair training pairs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CROP = 504  # multiple of 14 (perceptual net) and of 8


def match_exposure(target: np.ndarray, render: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The withheld camera has its own exposure; the map was coloured by the other cameras. Scale the photo to the
    render's brightness (one gain, from well-covered pixels) so the model learns repair, not an exposure change.
    """
    m = alpha > 0.9
    if m.sum() < 5000:
        return target
    g = np.median(render[m].mean(-1)) / max(np.median(target[m].mean(-1)), 1e-3)
    return np.clip(target * float(np.clip(g, 0.6, 1.6)), 0, 1)


class Pairs(Dataset):
    """Held-out-camera render/photo training pairs (`*_render.jpg`, `*_target.jpg`, `*_alpha.png`, `*_depth.npy`)."""

    def __init__(self, root: str, train: bool, crops_per_image: int = 1, crop: int = CROP):
        self.items = sorted(
            str(p)[: -len("_render.jpg")] for p in Path(root).expanduser().glob("*/*_render.jpg")
        )
        self.train = train
        self.k = crops_per_image
        self.crop = crop

    def __len__(self):
        return len(self.items) * self.k

    def __getitem__(self, i):
        b = self.items[i % len(self.items)]
        r = cv2.imread(b + "_render.jpg")[..., ::-1].astype(np.float32) / 255
        t = cv2.imread(b + "_target.jpg")[..., ::-1].astype(np.float32) / 255
        a = cv2.imread(b + "_alpha.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
        d = cv2.resize(
            np.load(b + "_depth.npy").astype(np.float32),
            (r.shape[1], r.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        t = match_exposure(t, r, a)
        H, W = r.shape[:2]
        crop = self.crop
        if self.train:
            y, x = np.random.randint(0, H - crop + 1), np.random.randint(0, W - crop + 1)
            r, t, a, d = (v[y : y + crop, x : x + crop] for v in (r, t, a, d))
            if np.random.rand() < 0.5:
                r, t, a, d = (v[:, ::-1] for v in (r, t, a, d))
        else:
            y, x = (H - crop) // 2, (W - 2 * crop) // 2
            r, t, a, d = (v[y : y + crop, x : x + 2 * crop] for v in (r, t, a, d))
        f = lambda v: torch.from_numpy(np.ascontiguousarray(v))  # noqa: E731
        return {
            "render": f(r).permute(2, 0, 1),
            "target": f(t).permute(2, 0, 1),
            "alpha": f(a)[None],
            "depth": f(d)[None],
            "exact": torch.tensor(float(Path(b).parent.name.endswith(("_shift", "_lift")))),
        }
