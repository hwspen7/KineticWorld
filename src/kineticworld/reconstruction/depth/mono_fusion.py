"""Dense pixel-level depth: fuse a high-detail monocular depth model with (multi-sweep) LiDAR.

The monocular model gives sharp relative depth at every pixel (edges, poles, signs, branches) but no
metric scale; LiDAR gives exact metric depth at sparse points. Per image:
  1. robust affine fit in inverse depth: 1/z_lidar ~ a * disp_mono + b   (IRLS with Huber weights)
  2. local correction: residuals at LiDAR pixels spread over the image by push-pull interpolation
  3. depth = 1 / (a * disp + b + residual_field)
Model: Depth Anything V2 (relative) from Hugging Face. Large = CC-BY-NC (non-commercial), Small = Apache-2.0.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def push_pull(val: torch.Tensor, w: torch.Tensor, levels: int = 8) -> torch.Tensor:
    """Fill a sparse field: val/w B x 1 x H x W (w = 0 where unknown) -> dense B x 1 x H x W."""
    pyr = [(val * w, w)]
    x, ww = val * w, w
    for _ in range(levels):
        x, ww = F.avg_pool2d(x, 2, ceil_mode=True), F.avg_pool2d(ww, 2, ceil_mode=True)
        pyr.append((x, ww))
    col = pyr[-1][0] / pyr[-1][1].clamp(min=1e-8)
    for x, ww in reversed(pyr[:-1]):
        up = F.interpolate(col, size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = (ww * 4).clamp(max=1)
        col = (x / ww.clamp(min=1e-8)) * a + up * (1 - a)
    return col


def _cache_path(model: str, long_side: int, x: torch.Tensor, size: tuple[int, int]):
    """Disk cache for the depth model (set RV_DEPTH_CACHE=<dir>): key = model + input pixels + output size."""
    import hashlib
    import os
    from pathlib import Path

    root = os.environ.get("RV_DEPTH_CACHE")
    if not root:
        return None
    h = hashlib.sha1(f"{model}|{long_side}|{tuple(x.shape)}|{size}".encode())
    h.update(
        x[:, :, ::4, ::4].contiguous().cpu().numpy().tobytes()
    )  # subsampled pixels: cheap, collision-safe enough
    d = Path(root).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h.hexdigest()}.npy"


class MonoDepthFusion:
    def __init__(
        self,
        device: torch.device,
        model: str = "depth-anything/Depth-Anything-V2-Large-hf",
        long_side: int = 1036,
    ):
        import os
        from transformers import AutoModelForDepthEstimation

        self.dev = device
        use_bf16 = (
            device.type == "cuda"
            and os.environ.get("RV_DEPTH_DTYPE", "fp16").lower() == "bf16"
            and torch.cuda.is_bf16_supported()
        )
        self._dtype = (
            torch.bfloat16
            if use_bf16
            else (torch.float16 if device.type == "cuda" else torch.float32)
        )
        try:
            self.net = (
                AutoModelForDepthEstimation.from_pretrained(
                    model, dtype=self._dtype, local_files_only=True
                )
                .to(device)
                .eval()
            )
        except OSError:
            if os.environ.get("HF_HUB_OFFLINE", "0") == "1":
                raise
            self.net = (
                AutoModelForDepthEstimation.from_pretrained(
                    model, dtype=self._dtype, local_files_only=False
                )
                .to(device)
                .eval()
            )
        self.long_side = long_side
        self.model_name = model
        self._mean = MEAN.to(
            device=device, dtype=self._dtype if device.type == "cuda" else torch.float32
        )
        self._std = STD.to(
            device=device, dtype=self._dtype if device.type == "cuda" else torch.float32
        )

    @torch.inference_mode()
    def relative_disparity(self, images: torch.Tensor) -> torch.Tensor:
        """images B x 3 x H x W (0..1, same size) -> relative disparity B x H x W (larger = nearer)."""
        import os

        B, _, H, W = images.shape
        s = self.long_side / max(H, W)
        h, w = int(round(H * s / 14)) * 14, int(round(W * s / 14)) * 14
        x = F.interpolate(images, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        x = (x.to(self._dtype) - self._mean) / self._std
        cache = _cache_path(self.model_name, self.long_side, x, (H, W))
        if (
            cache is not None and cache.exists()
        ):  # same frames, same model -> same output (fast iteration)
            return torch.from_numpy(np.load(cache)).to(images.device).float()
        arb = getattr(self, "_gpu_arbiter", None)
        use_arb = arb is not None and arb.enabled and self.dev.type == "cuda"
        if use_arb:
            mb = max(1, int(os.environ.get("RV_DEPTH_MICROBATCH", "3")))
        else:
            mb = max(1, int(os.environ.get("RV_DEPTH_BATCH", "3")))
        if self.dev.type == "cuda":
            from torch.nn.attention import SDPBackend, sdpa_kernel

            sdpa_ctx = sdpa_kernel(
                [
                    SDPBackend.CUDNN_ATTENTION,
                    SDPBackend.FLASH_ATTENTION,
                    SDPBackend.EFFICIENT_ATTENTION,
                ]
            )
        else:
            import contextlib

            sdpa_ctx = contextlib.nullcontext()
        with sdpa_ctx:
            if B <= mb or self.dev.type != "cuda":
                disp = self.net(pixel_values=x).predicted_depth.float()
            else:
                chunks = []
                for i in range(0, B, mb):
                    chunks.append(self.net(pixel_values=x[i : i + mb]).predicted_depth.float())
                    if use_arb and (i + mb) < B:
                        arb.checkpoint(self.dev)
                disp = torch.cat(chunks, 0)
        out = F.interpolate(disp[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        if cache is not None:
            np.save(cache, out.half().cpu().numpy())
        return out

    @staticmethod
    def fuse(
        disp: torch.Tensor,
        lidar: torch.Tensor,
        valid_region: torch.Tensor | None = None,
        iters: int = 5,
    ) -> torch.Tensor:
        """disp B x H x W relative disparity, lidar B x H x W metric depth (0 = none) -> dense metric depth."""
        if disp.numel() == 0:
            return torch.zeros_like(disp)
        m = lidar > 0.5  # B x H x W
        m_f = m.float()
        cnt = m_f.sum((1, 2))  # B
        ok_cam = cnt >= 200
        z_safe = torch.where(m, lidar, torch.ones_like(lidar))
        y = torch.where(m, 1.0 / z_safe, torch.zeros_like(lidar))
        x = torch.where(m, disp, torch.zeros_like(disp))

        # Vectorized batched 2x2 closed-form IRLS (zero per-camera lstsq / GPU-CPU syncs)
        wts = m_f.clone()
        a = torch.ones((disp.shape[0], 1, 1), device=disp.device, dtype=disp.dtype)
        b = torch.zeros_like(a)
        nan_t = torch.tensor(float("nan"), device=disp.device, dtype=disp.dtype)
        for _ in range(iters):
            w_f = wts
            w_x = w_f * x
            sxx = (w_x * x).sum((1, 2))
            sx = w_x.sum((1, 2))
            s1 = w_f.sum((1, 2))
            sxy = (w_x * y).sum((1, 2))
            sy = (w_f * y).sum((1, 2))
            det = (sxx * s1 - sx * sx).clamp(min=1e-12)
            a_new = (s1 * sxy - sx * sy) / det
            b_new = (sxx * sy - sx * sxy) / det
            # Fallback if degenerate / underconstrained camera
            good = det > 1e-10
            a = torch.where(good, a_new, torch.ones_like(a_new)).view(-1, 1, 1)
            b = torch.where(good, b_new, torch.zeros_like(b_new)).view(-1, 1, 1)
            r = (a * x + b - y).abs()
            r_masked = torch.where(m, r, nan_t).flatten(1)
            delta = torch.nanmedian(r_masked, dim=1).values
            delta = (
                torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta)).view(-1, 1, 1)
                * 1.5
                + 1e-6
            )
            wts = m_f * torch.where(r < delta, torch.ones_like(r), delta / r.clamp(min=1e-8))

        base = a * disp + b  # B x H x W
        res = torch.where(m, y - base, torch.zeros_like(disp))
        # Batched low-frequency 1/8 grid residual correction across all B cameras at once
        r8 = F.avg_pool2d(res[:, None], 8, ceil_mode=True)
        w8 = F.avg_pool2d(m_f[:, None], 8, ceil_mode=True)
        field = push_pull(r8 / w8.clamp(min=1e-8), (w8 > 0).float(), levels=6)
        field = F.avg_pool2d(field, 5, 1, 2, count_include_pad=False)
        field = F.interpolate(field, size=disp.shape[1:], mode="bilinear", align_corners=False)[
            :, 0
        ]
        inv = (base + field).clamp(min=1.0 / 300.0)
        depth = torch.where(ok_cam.view(-1, 1, 1), 1.0 / inv, torch.zeros_like(disp))
        if valid_region is not None:
            depth = torch.where(valid_region, depth, torch.zeros_like(depth))
        return depth
