"""Post-render refinement, mover gating/colour preservation, and temporal stabilization."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from kineticworld.geometry.camera import closest_camera, crop_resize_image
from kineticworld.runtime.pipeline.types import FrameContext
from kineticworld.rendering.gaussian.raster_metal import render


def select_ref_tensor(fs, T_ego_cam: np.ndarray, W: int, H: int, dev: torch.device) -> torch.Tensor:
    """Pick the real camera looking closest to `T_ego_cam` and return an H x W x 3 float tensor in [0, 1]."""
    rc = closest_camera(fs.images, fs.T_ego_cam, T_ego_cam[:3, 2])
    cropped = crop_resize_image(fs.images[rc], W, H)
    return torch.from_numpy(np.ascontiguousarray(cropped)).to(dev).float() / 255


class PostRefiner:
    """Runs temporal history/stabilizer, one-step repair model, mover fixer, and trust blending."""

    def __init__(
        self,
        cfg: dict,
        dev: torch.device,
        source,
        prof,
        refiner=None,
        mover_fixer=None,
        temporal=None,
        stab=None,
        res_stab=None,
        refine_every: int = 1,
        app_cache=None,
        log: logging.Logger | None = None,
    ):
        self.cfg = cfg
        self.dev = dev
        self.source = source
        self.prof = prof
        self.refiner = refiner
        self.mover_fixer = mover_fixer
        self.temporal = temporal
        self.stab = stab
        self.res_stab = res_stab
        self.refine_every = refine_every
        self.app_cache = app_cache
        self.log = log or logging.getLogger("live")

    def _apply_mover_fixer(
        self,
        ctx: FrameContext,
        img: torch.Tensor,
        img_raw: torch.Tensor,
        state,
    ) -> torch.Tensor:
        cfg, dev = self.cfg, self.dev
        self.last_used_interpolation = False
        W, H, K_t, T_cw = ctx.W, ctx.H, ctx.K_t, ctx.T_cw
        mref = select_ref_tensor(ctx.fs, ctx.T_ego_cam, W, H, dev)
        mo = self.mover_fixer(img_raw, None, ref=mref)
        mov_xyz_d, mov_rad_d, n_compl = state.mov_xyz_d, state.mov_rad_d, state.n_compl
        if cfg.get("mover_fixer_unseen_only", False):
            mx, mr = (
                mov_xyz_d[mov_xyz_d.shape[0] - n_compl :],
                mov_rad_d[mov_rad_d.shape[0] - n_compl :],
            )
        else:
            mx, mr = mov_xyz_d, mov_rad_d
        if mx.shape[0] == 0:
            return img
        md = render(
            mx,
            torch.ones_like(mx),
            mr,
            K_t,
            T_cw,
            W,
            H,
            max_radius_px=cfg.get("max_radius_px", 5),
            fill_holes=1,
            near=0.5,
        ).depth
        mm = (torch.isfinite(md) & (md <= state.out.depth + 0.15)).float()[None, None]
        mu = float(cfg.get("mover_fixer_min_unseen", 0.0))
        if mu > 0 and n_compl > 0:
            cg = render(
                mov_xyz_d[mov_xyz_d.shape[0] - n_compl :],
                torch.ones(n_compl, 3, device=dev),
                mov_rad_d[mov_rad_d.shape[0] - n_compl :],
                K_t,
                T_cw,
                W,
                H,
                max_radius_px=cfg.get("max_radius_px", 5),
                fill_holes=1,
                near=0.5,
            ).depth
            un = (torch.isfinite(cg) & (cg <= state.out.depth + 0.15)).cpu().numpy()
            he = int(cfg.get("mover_fixer_hole_erode_px", 0))
            if he > 0:
                un = cv2.erode(un.astype(np.uint8), np.ones((2 * he + 1, 2 * he + 1), np.uint8)) > 0
            mn = (mm[0, 0] > 0).cpu().numpy().astype(np.uint8)
            nl, lab = cv2.connectedComponents(mn, connectivity=8)
            if nl > 1:
                tot = np.bincount(lab.ravel(), minlength=nl).astype(np.float64)
                uns = np.bincount(
                    lab.ravel(), weights=(un & (mn > 0)).ravel().astype(np.float64), minlength=nl
                )
                ok = (uns / np.maximum(tot, 1)) >= mu
                ok[0] = False
                if ctx.fs.tick_idx % 50 == 0:
                    big = [
                        (int(tot[i]), round(float(uns[i] / tot[i]), 2))
                        for i in range(1, nl)
                        if tot[i] > 1500
                    ]
                    self.log.info(
                        "mover gate tick %d (px, unseen share): %s",
                        ctx.fs.tick_idx,
                        sorted(big, reverse=True)[:14],
                    )
                mm = torch.from_numpy(ok[lab]).to(dev).float()[None, None]
        elif mu > 0:
            mm = torch.zeros_like(mm)
        r_ = int(cfg.get("mover_fixer_ring_px", 6))
        mm = F.max_pool2d(mm, 2 * r_ + 1, 1, r_)
        mm = F.avg_pool2d(mm, 2 * r_ + 1, 1, r_)[0, 0, ..., None]
        if cfg.get("mover_fixer_keep_colour", False) and not cfg.get(
            "mover_fixer_unseen_only", False
        ):
            ma = (torch.isfinite(md) & (md <= state.out.depth + 0.15)).float()
            ow = ma
            if n_compl > 0:
                cd = render(
                    mov_xyz_d[mov_xyz_d.shape[0] - n_compl :],
                    torch.ones(n_compl, 3, device=dev),
                    mov_rad_d[mov_rad_d.shape[0] - n_compl :],
                    K_t,
                    T_cw,
                    W,
                    H,
                    max_radius_px=cfg.get("max_radius_px", 5),
                    fill_holes=1,
                    near=0.5,
                ).depth
                ow = ow * (~(torch.isfinite(cd) & (cd <= state.out.depth + 0.15))).float()
            k_ = int(cfg.get("mover_fixer_colour_px", 31)) | 1
            bl = lambda x_: F.avg_pool2d(
                F.avg_pool2d(x_, k_, 1, k_ // 2), k_, 1, k_ // 2
            )  # noqa: E731
            im = lambda x_: x_.permute(2, 0, 1)[None]  # noqa: E731
            ch = lambda x_: im(x_ - x_.mean(-1, keepdim=True))  # noqa: E731
            wb, wa = bl(ow[None, None]), bl(ma[None, None])
            wg = (wb / 0.25).clamp(0, 1)
            cor = (bl(im(img_raw) * ow[None, None]) / wb.clamp_min(1e-3) - bl(im(mo))) * wg
            cor = (
                cor
                + (bl(ch(img_raw) * ma[None, None]) / wa.clamp_min(1e-3) - bl(ch(mo)))
                * (1 - wg)
                * (wa > 0.02).float()
            )
            mo = (mo + cor[0].permute(1, 2, 0)).clamp(0, 1)
        return img * (1 - mm) + mo * mm

    def process(
        self,
        ctx: FrameContext,
        state,
        rlap,
        dump_dir: Path | None = None,
        dump_cb=None,
        allow_refine: bool = True,
    ) -> torch.Tensor:
        cfg, dev = self.cfg, self.dev
        self.last_used_interpolation = False
        W, H, K_t, T_cw = ctx.W, ctx.H, ctx.K_t, ctx.T_cw
        fs, t, t_ref = ctx.fs, ctx.t, ctx.t_ref
        img = state.img
        keep = own_car = None
        car_d_cached = getattr(state, "car_depth", None)
        if state.observed is not None and (self.refiner is not None or self.temporal is not None):
            if car_d_cached is None:
                car_d_cached = render(
                    state.car_w,
                    state.car_rgb,
                    state.car_rad,
                    K_t,
                    T_cw,
                    W,
                    H,
                    max_radius_px=7,
                    fill_holes=0,
                    near=0.5,
                    count_visible=False,
                ).depth
            own_car = torch.isfinite(car_d_cached) & (car_d_cached <= state.out.depth + 0.05)
            keep = ((state.observed > 0) | (state.real_sky > 0) | own_car).float()

        hist = valid = None
        T_wc64 = None
        if self.temporal is not None and keep is not None:
            T_wc64 = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float64, device=dev)
            hist, valid = self.temporal.warp(state.out.depth, T_wc64, K_t)
            img = self.temporal.blend(img, hist, valid, 1 - keep)

        ego_mask = vb_now = None
        if self.stab is not None or dump_dir is not None or self.app_cache is not None:
            if T_wc64 is None:
                T_wc64 = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float64, device=dev)
            if own_car is not None:
                ego_mask = own_car
            else:
                if car_d_cached is None:
                    car_d_cached = render(
                        state.car_w,
                        state.car_rgb,
                        state.car_rad,
                        K_t,
                        T_cw,
                        W,
                        H,
                        max_radius_px=7,
                        fill_holes=0,
                        near=0.5,
                        count_visible=False,
                    ).depth
                ego_mask = torch.isfinite(car_d_cached) & (car_d_cached <= state.out.depth + 0.05)
            if ctx.scene is not None:
                vb_snap = getattr(ctx.scene, "vehicle_boxes", None)
                vb_now = (
                    vb_snap.at_time(t, max_extrap_s=cfg.get("max_extrapolation_s", 0.5))[0]
                    if vb_snap is not None
                    else None
                )
            else:
                vb = getattr(self.source, "vehicle_boxes", None)
                if vb is None:
                    vb_now = None
                else:
                    dt_vb = float(t - getattr(self.source, "vehicle_boxes_t", t_ref or t))
                    max_ex = float(cfg.get("max_extrapolation_s", 0.5))
                    if max_ex > 0.0 and dt_vb > max_ex:
                        dt_vb = max_ex
                    vb_now = dict(vb, c=vb["c"] + vb["v"] * dt_vb)
            if dump_dir is not None and dump_cb is not None:
                dump_cb(dump_dir, ctx, img, state, ego_mask, vb_now)

        s_hist = s_valid = s_mover = None
        if self.stab is not None:
            T_ec64 = torch.tensor(ctx.T_ego_cam, dtype=torch.float64, device=dev)
            s_hist, s_valid, s_mover = self.stab.warp(
                state.out.depth, T_wc64, K_t, t, T_ec64, ego_mask, vb_now
            )
            if s_mover is not None and state.geom.n_dyn > 0 and cfg.get("stab_all_movers", False):
                dxyz = state.dyn_xyz
                dd = render(
                    dxyz,
                    torch.ones_like(dxyz),
                    torch.full((dxyz.shape[0],), 0.05, device=dev),
                    K_t,
                    T_cw,
                    W,
                    H,
                    max_radius_px=6,
                    fill_holes=1,
                    near=0.5,
                ).depth
                mpx = torch.isfinite(dd) & (dd <= state.out.depth + 0.3)
                r_ = int(cfg.get("stab_mover_ring_px", 9))
                mpx = F.max_pool2d(mpx.float()[None, None], 2 * r_ + 1, 1, r_)[0, 0] > 0
                self.stab.fresh = mpx & ~s_mover
                if dump_dir is not None:
                    np.save(dump_dir / f"{fs.tick_idx:05d}_mpx.npy", np.packbits(mpx.cpu().numpy()))
            valid_guide = (
                (s_valid & ~s_mover) if (s_valid is not None and s_mover is not None) else s_valid
            )
            img = self.stab.guide(img, s_hist, valid_guide)

        rlap("r_stab_warp")

        if self.refiner is not None and allow_refine:
            if os.environ.get("RV_PROF_GEO") and dev.type == "cuda":
                torch.cuda.synchronize()
            t_rf = time.perf_counter()
            ref = (
                select_ref_tensor(fs, ctx.T_ego_cam, W, H, dev)
                if cfg.get("refine") == "rvfixer" and len(fs.images)
                else None
            )
            img_raw = img.clamp(0, 1)
            r_hist = r_valid = None
            if self.res_stab is not None:
                r_hist, r_valid, _ = self.res_stab.warp(
                    state.out.depth,
                    T_wc64,
                    K_t,
                    t,
                    torch.tensor(ctx.T_ego_cam, dtype=torch.float64, device=dev),
                    ego_mask,
                    vb_now,
                )
            if (
                self.res_stab is not None
                and r_hist is not None
                and fs.tick_idx % self.refine_every != 0
            ):
                self.last_used_interpolation = True
                r_ = torch.where(r_valid[..., None], r_hist, torch.full_like(r_hist, 0.5))
                img = (img_raw + (r_ - 0.5) * 2.0).clamp(0, 1)
                self.res_stab.push(r_.clamp(0, 1))
            else:
                if hasattr(self.refiner, "set_aux"):
                    self.refiner.set_aux(state.alpha_map, state.out.depth)
                img = self.refiner(
                    img.clamp(0, 1),
                    keep if cfg.get("refine_mode", "masked") == "masked" else None,
                    **({"ref": ref} if ref is not None else {}),
                )
                if self.res_stab is not None:
                    self.res_stab.push(((img - img_raw) * 0.5 + 0.5).clamp(0, 1))
            if self.mover_fixer is not None and state.mov_xyz_d.shape[0] > 0:
                img = self._apply_mover_fixer(ctx, img, img_raw, state)
            if cfg.get("refine") in ("rvfixer", "rvfix") and self.stab is not None:
                img = torch.where(ego_mask[..., None], state.img_map, img)
            if os.environ.get("RV_PROF_GEO") and dev.type == "cuda":
                torch.cuda.synchronize()
                self.prof.add("refine", (time.perf_counter() - t_rf) * 1e3)

        if self.app_cache is not None and self.refiner is not None and allow_refine:
            self.app_cache.update(
                state.scene_xyz,
                state.scene_rgb,
                img.clamp(0, 1),
                state.out.depth,
                K_t,
                T_cw,
                t,
                mask=None if ego_mask is None else ~ego_mask,
            )
        if self.stab is not None:
            img = self.stab.blend(img, s_hist, s_valid, s_mover)

        ft = cfg.get("fixer_trust_m", 0.0)
        if ft > 0 and (self.refiner is not None or self.stab is not None):
            solid = (state.alpha_map > 0.97) & torch.isfinite(state.depth_map)
            solid = -F.max_pool2d(-solid.float()[None, None], 9, 1, 4)[0, 0]
            w_t = solid * (
                (
                    ft * 1.5
                    - torch.where(
                        torch.isfinite(state.depth_map),
                        state.depth_map,
                        torch.full_like(state.depth_map, 1e6),
                    )
                )
                / (ft * 0.5)
            ).clamp(0, 1)
            w_t = F.avg_pool2d(F.pad(w_t[None, None], (6, 6, 6, 6), mode="replicate"), 13, 1)[0, 0][
                ..., None
            ]
            img = state.img_map * w_t + img * (1 - w_t)
        if self.stab is not None:
            self.stab.push(img.clamp(0, 1))
        if self.temporal is not None and keep is not None:
            img = self.temporal.blend(img, hist, valid, 1 - keep)
            self.temporal.push(img.clamp(0, 1), state.out.depth, T_wc64, K_t)
        rlap("r_refine_blend")
        return img
