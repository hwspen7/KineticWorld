"""Persistent sky: a direction-indexed panorama accumulated from all cameras over time (causal running average).

Sky lives at infinity, so it is indexed by world view direction only (azimuth, elevation). Each geometry update adds
camera pixels that are above the horizon, have no observed geometry (no depth) and are bright: wires / trees in
front of the sky are excluded by the depth test. Rendering looks up the panorama by the virtual camera's view
direction; directions never seen fall back to the procedural gradient. Stable by construction (no per-frame
re-pasting), and the real clouds stay where they are in the world.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


class SkyPanorama:
    def __init__(
        self,
        device: torch.device,
        w: int = 4096,
        h: int = 1024,
        max_weight: float = 30.0,
        el_min_deg: float = 0.0,
        far_m: float = 60.0,
        far_max_el_deg: float = 4.0,
    ):
        """el_min_deg < 0 turns this into a far-field panorama (W34): it also stores camera pixels whose geometry is
        farther than far_m (distant buildings / trees / the end of the street) in a band from el_min_deg up to
        far_max_el_deg, and fills map holes in those directions (beyond the map range) instead of flat grey.
        """
        self.dev, self.w, self.h, self.max_w = device, w, h, max_weight
        self.el0 = math.radians(el_min_deg)
        self.far_m, self.far_el = far_m, math.radians(far_max_el_deg)
        self.cover = None  # where the panorama has (dilated) real observations
        self.filled = None  # hole-free panorama (h x w x 3), rebuilt after every update
        self.acc = torch.zeros(h, w, 3, device=device)
        self.wt = torch.zeros(h, w, device=device)
        # far-field band: kept separate, so dark distant buildings never bleed into the sky fill
        self.acc_f = torch.zeros(h, w, 3, device=device)
        self.wt_f = torch.zeros(h, w, device=device)
        self.filled_f = None

    def _bins(self, d: torch.Tensor):
        az = torch.atan2(d[..., 1], d[..., 0])  # -pi..pi
        el = torch.asin(d[..., 2].clamp(-1, 1))  # el0..pi/2 used
        u = ((az + math.pi) / (2 * math.pi) * self.w).long().clamp(0, self.w - 1)
        v = ((1 - (el - self.el0) / (math.pi / 2 - self.el0)) * self.h).long().clamp(0, self.h - 1)
        return u, v

    def _grid(self, d: torch.Tensor) -> torch.Tensor:
        az = torch.atan2(d[..., 1], d[..., 0])
        el = torch.asin(d[..., 2].clamp(-1, 1)).clamp(min=self.el0)
        return torch.stack(
            [az / math.pi, (1 - (el - self.el0) / (math.pi / 2 - self.el0)) * 2 - 1], -1
        )

    def checkpoint(self) -> tuple:
        return (self.acc, self.wt, self.acc_f, self.wt_f, self.filled, self.filled_f, self.cover)

    def restore(self, ckpt: tuple) -> None:
        self.acc, self.wt, self.acc_f, self.wt_f, self.filled, self.filled_f, self.cover = ckpt

    @torch.no_grad()
    def update(
        self, fs, depth_views: dict | None, stride: int = 4, gains: dict | None = None
    ) -> None:
        """depth_views: the geometry source's last_views (D = per-camera depth grid, 0 = no geometry)."""
        D = depth_views["D"] if depth_views is not None else None
        acc = self.acc.clone()
        wt = self.wt.clone()
        acc_f = self.acc_f.clone()
        wt_f = self.wt_f.clone()
        s = stride
        cams = list(fs.images.keys())
        if not cams:
            self.acc, self.wt, self.acc_f, self.wt_f = acc, wt, acc_f, wt_f
            return

        # Group cameras by downsampled spatial size so each group transfers & computes in one vectorized batch.
        by_shape: dict[tuple[int, int], list[int]] = {}
        x_np_list = []
        T_list = []
        K_list = []
        gain_list = []
        for i, cam in enumerate(cams):
            img = fs.images[cam]
            H, W = img.shape[0] // s, img.shape[1] // s
            arr = np.ascontiguousarray(img[::s, ::s][:H, :W])
            x_np_list.append(arr)
            T_list.append(fs.T_world_ego_at_image[cam] @ fs.T_ego_cam[cam])
            K_list.append(fs.K[cam])
            gain_list.append(gains[cam] if (gains is not None and cam in gains) else None)
            by_shape.setdefault((H, W), []).append(i)

        sin_el0 = math.sin(self.el0) if self.el0 < 0 else 0.0
        sin_far = math.sin(self.far_el) if self.el0 < 0 else 0.0
        ones_scalar = getattr(self, "_ones_scalar", None)
        if ones_scalar is None or ones_scalar.device != self.dev:
            ones_scalar = torch.tensor(1.0, device=self.dev)
            self._ones_scalar = ones_scalar
        mesh_cache = getattr(self, "_mesh_cache", None)
        if mesh_cache is None:
            mesh_cache = {}
            self._mesh_cache = mesh_cache

        for (H, W), idx_list in by_shape.items():
            x_cpu = torch.from_numpy(np.stack([x_np_list[i] for i in idx_list]))
            x_b = x_cpu.to(self.dev).float() / 255.0  # B x H x W x 3
            for b_k, i in enumerate(idx_list):
                if gain_list[i] is not None:
                    x_b[b_k] = (x_b[b_k] * gain_list[i]).clamp(0, 1)
            K_b = torch.tensor(
                np.stack([K_list[i] for i in idx_list]), dtype=torch.float32, device=self.dev
            )
            R_b = torch.tensor(
                np.stack([T_list[i][:3, :3] for i in idx_list]),
                dtype=torch.float32,
                device=self.dev,
            )
            mkey = (H, W, str(self.dev))
            mv = mesh_cache.get(mkey)
            if mv is None:
                vv, uu = torch.meshgrid(
                    torch.arange(H, device=self.dev) + 0.5,
                    torch.arange(W, device=self.dev) + 0.5,
                    indexing="ij",
                )
                mv = (uu, vv)
                mesh_cache[mkey] = mv
            uu, vv = mv
            ray = torch.stack(
                [
                    (uu[None] * s - K_b[:, 0, 2:3, None]) / K_b[:, 0, 0:1, None],
                    (vv[None] * s - K_b[:, 1, 2:3, None]) / K_b[:, 1, 1:2, None],
                    torch.ones((len(idx_list), H, W), device=self.dev),
                ],
                -1,
            )  # B x H x W x 3
            d = F.normalize(torch.einsum("bhwc,bdc->bhwd", ray, R_b), dim=-1)
            br = x_b.mean(-1)
            sat = x_b.max(-1).values - x_b.min(-1).values
            blue = (br > 0.45) & (x_b[..., 2] > x_b[..., 0] + 0.04) & (x_b[..., 2] > x_b[..., 1])
            cloud = (sat < 0.12) & (br > 0.6) & (d[..., 2] > 0.17)
            ok = (d[..., 2] > 0.03) & (blue | cloud)
            if D is not None:
                valid_d_idx = [b_k for b_k, i in enumerate(idx_list) if i < D.shape[0]]
                if len(valid_d_idx) == len(idx_list):
                    Ds = D[[idx_list[b_k] for b_k in valid_d_idx]]
                    if Ds.shape[1:] != (H, W):
                        Ds = F.interpolate(Ds[:, None], size=(H, W), mode="nearest")[:, 0]
                    ok &= Ds <= 0
                    if self.el0 < 0:
                        fo = (Ds > self.far_m) & (d[..., 2] > sin_el0) & (d[..., 2] < sin_far) & ~ok
                        d_fo = d[fo]
                        u_f, v_f = self._bins(d_fo)
                        idx_f = v_f * self.w + u_f
                        acc_f.view(-1, 3).index_add_(0, idx_f, x_b[fo])
                        wt_f.view(-1).index_add_(0, idx_f, ones_scalar.expand(idx_f.numel()))
            d_ok = d[ok]
            u, v = self._bins(d_ok)
            idx = v * self.w + u
            acc.view(-1, 3).index_add_(0, idx, x_b[ok])
            wt.view(-1).index_add_(0, idx, ones_scalar.expand(idx.numel()))
        over = (
            wt > self.max_w
        )  # running average: old evidence fades so the sky follows lighting changes
        f = torch.where(over, self.max_w / wt.clamp(min=1e-6), torch.ones_like(wt))
        acc *= f[..., None]
        wt *= f
        over = wt_f > self.max_w
        f_f = torch.where(over, self.max_w / wt_f.clamp(min=1e-6), torch.ones_like(wt_f))
        acc_f *= f_f[..., None]
        wt_f *= f_f
        self.acc, self.wt, self.acc_f, self.wt_f = acc, wt, acc_f, wt_f
        self.filled = self._fill()

    def _fill(self):
        from kineticworld.rendering.composition.fill import push_pull

        if not bool((self.wt > 0).any()):
            return None
        col = self.acc / self.wt.clamp(min=1e-6)[..., None]
        # W51: the sky changes mostly with elevation, so an unobserved cell first takes the nearest observed cell
        # straight above / below in the same azimuth column (no grey bands, no hard seams); push-pull only for
        # columns that were never observed at all
        obs = self.wt > 0
        rows = torch.arange(self.h, device=self.dev)[:, None].expand(self.h, self.w)
        above = torch.where(obs, rows, torch.full_like(rows, -1)).cummax(0).values
        below = (
            torch.where(obs, rows, torch.full_like(rows, self.h)).flip(0).cummin(0).values.flip(0)
        )
        src = torch.where(above >= 0, above, below)
        has = (src >= 0) & (src < self.h)
        cols = torch.arange(self.w, device=self.dev)[None].expand(self.h, self.w)
        filled = col[src.clamp(0, self.h - 1), cols]
        # O(1) separable vertical avg_pool + horizontal prefix-sum box blur (~50x faster than 5x171 2D avg_pool2d)
        k = (self.w // 24) | 1
        hm = has.float()[None, None]
        fp = torch.cat([filled.permute(2, 0, 1)[None] * hm, hm], 1)  # colour * weight, weight
        fp = F.avg_pool2d(fp, (5, 1), 1, (2, 0))
        fp = torch.cat([fp[..., -k:], fp, fp[..., :k]], -1)
        cs = F.pad(fp.cumsum(-1), (1, 0))
        i0 = k // 2 + 1
        fp_h = (cs[..., i0 + k : i0 + k + self.w] - cs[..., i0 : i0 + self.w]) / float(k)
        fs = (fp_h[0, :3] / fp_h[0, 3:4].clamp(min=1e-6)).permute(1, 2, 0)
        has = has | (fp_h[0, 3] > 0)
        col = torch.where(obs[..., None], col, torch.where(has[..., None], fs, col))
        w = torch.where(has, torch.ones_like(self.wt), (self.wt / 3.0).clamp(0, 1))
        col = push_pull(col, w)  # never-observed azimuths from their neighbours
        if bool(obs.any()):  # anything the pyramid could not reach: the mean observed sky
            empty = (~has) & (col.sum(-1) <= 1e-6)
            col = torch.where(
                empty[..., None], (self.acc[obs] / self.wt[obs][:, None]).mean(0), col
            )
        if self.el0 < 0 and bool((self.wt_f > 0).any()):
            # far band: its own fill (sky directions in between are taken from the sky fill, not from buildings)
            sky_w = (self.wt / 3.0).clamp(0, 1)
            far_w = (self.wt_f / 3.0).clamp(0, 1)
            mix = self.acc_f / self.wt_f.clamp(min=1e-6)[..., None]
            self.filled_f = push_pull(
                mix * (far_w > 0)[..., None]
                + col * (sky_w > 0)[..., None] * (far_w <= 0)[..., None],
                torch.maximum(far_w, sky_w),
            )
            self.filled_f = F.avg_pool2d(
                self.filled_f.permute(2, 0, 1)[None], 3, 1, 1, count_include_pad=False
            )[0].permute(1, 2, 0)
            # coverage: far band observed (dilated ~1 deg, soft ~5 deg edge) -> only there may it fill map holes
            k = max(3, self.w // 360) | 1
            k2 = (self.w // 72) | 1
            cov = F.max_pool2d((self.wt_f > 0).float()[None, None], k, 1, k // 2)
            self.cover = F.avg_pool2d(
                F.avg_pool2d(cov, k, 1, k // 2), k2, 1, k2 // 2, count_include_pad=False
            )[0, 0]
        return F.avg_pool2d(col.permute(2, 0, 1)[None], 3, 1, 1, count_include_pad=False)[
            0
        ].permute(1, 2, 0)

    def lookup(self, d: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
        """Sky colour for world directions d (N x 3, unit); fallback (3,) where no panorama / below horizon."""
        pano = self.filled
        if pano is None:
            return fallback.expand(d.shape[0], 3)
        grid = self._grid(d)[
            None, None
        ]  # el clamped to el0 (0 = horizon for the plain sky panorama)
        out = F.grid_sample(
            pano.permute(2, 0, 1)[None],
            grid,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )
        return out[0, :, 0].T

    @torch.no_grad()
    def render(
        self,
        K: torch.Tensor,
        T_wc: np.ndarray,
        H: int,
        W: int,
        fallback: torch.Tensor,
        force: bool = False,
        return_both: bool = False,
    ):
        """Sky colour per pixel of the virtual camera (H x W x 3); fallback where the panorama has no data.
        When return_both=True, returns `(blended, forced)` sharing one ray-grid and panorama sample.
        """
        from kineticworld.geometry.camera import pixel_rays_torch

        col = self.filled
        if col is None:
            return (fallback, fallback) if return_both else fallback
        Rt = torch.tensor(T_wc[:3, :3], dtype=torch.float32, device=self.dev)
        ray = pixel_rays_torch(H, W, K)
        d = F.normalize(ray @ Rt.T, dim=-1)
        grid = self._grid(d)[None]
        sky = F.grid_sample(
            col.permute(2, 0, 1)[None],
            grid,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )[0].permute(1, 2, 0)
        cov = None
        if (
            self.el0 < 0 and self.filled_f is not None
        ):  # far band composited over the sky where observed
            far = F.grid_sample(
                self.filled_f.permute(2, 0, 1)[None],
                grid,
                mode="bilinear",
                align_corners=False,
                padding_mode="border",
            )[0].permute(1, 2, 0)
            cov = F.grid_sample(
                self.cover[None, None],
                grid,
                mode="bilinear",
                align_corners=False,
                padding_mode="border",
            )[0, 0]
            sky = far * cov[..., None] + sky * (1 - cov[..., None])
        if (
            force and not return_both
        ):  # every direction from the panorama (below the band: its lowest row = horizon haze)
            return sky
        if (
            self.el0 < 0 and self.cover is not None
        ):  # far field below / at the horizon: only where really observed
            if cov is None:
                cov = F.grid_sample(
                    self.cover[None, None],
                    grid,
                    mode="bilinear",
                    align_corners=False,
                    padding_mode="border",
                )[0, 0]
            el = torch.asin(d[..., 2].clamp(-1, 1))
            band = ((el - self.el0) / math.radians(1.5)).clamp(0, 1)  # soft lower edge of the band
            above = (d[..., 2] / 0.04).clamp(0, 1)
            a = torch.maximum(above, cov * band)
        else:
            a = (d[..., 2] > 0).float() * (d[..., 2] / 0.04).clamp(
                0, 1
            )  # fade into the horizon haze
        blended = sky * a[..., None] + fallback * (1 - a[..., None])
        return (blended, sky) if return_both else blended

    def snapshot(self):
        """Return an immutable `SkyPanoramaSnapshot` sharing current GPU textures safely."""
        from kineticworld.runtime.pipeline.snapshot import SkyPanoramaSnapshot

        return SkyPanoramaSnapshot(
            filled=None if self.filled is None else self.filled.detach(),
            filled_f=None if self.filled_f is None else self.filled_f.detach(),
            cover=None if self.cover is None else self.cover.detach(),
            el0=float(self.el0),
            far_el=float(self.far_el),
            w=int(self.w),
            h=int(self.h),
            dev=self.dev,
        )
