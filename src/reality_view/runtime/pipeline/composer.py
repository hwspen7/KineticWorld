"""Scene rasterization, retexturing, background/sky, mosaic, far-field, and road fill."""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from reality_view.rendering.composition.background import background
from reality_view.rendering.composition.cleanup import clean_render, ground_offset
from reality_view.rendering.composition.fill import contact_shadows, ground_fill
from reality_view.rendering.composition.projective_texture import fill_sky, retexture
from reality_view.geometry.camera import pixel_rays_torch
from reality_view.geometry.se3 import se3_inv
from reality_view.runtime.pipeline.camera_rig import apply_drone_occlusion
from reality_view.runtime.pipeline.types import FrameContext, FrameGeometry, SceneAddons
from reality_view.mapping.spatial.streaming import StreamingConsistencyError
from reality_view.rendering.gaussian.raster_metal import render, render_parts
from reality_view.mapping.stream_map import Gaussians


@dataclass
class RenderState:
    img: torch.Tensor
    img_map: torch.Tensor
    out: object
    alpha_map: torch.Tensor
    depth_map: torch.Tensor
    real_sky: torch.Tensor
    observed: torch.Tensor | None
    scene_xyz: torch.Tensor
    scene_rgb: torch.Tensor
    car_w: torch.Tensor
    car_rgb: torch.Tensor
    car_rad: torch.Tensor
    geom: FrameGeometry
    car_depth: torch.Tensor | None = None

    @property
    def mov_xyz_d(self) -> torch.Tensor:
        return self.geom.mov_xyz_d

    @property
    def mov_rgb_d(self) -> torch.Tensor:
        return self.geom.mov_rgb_d

    @property
    def mov_rad_d(self) -> torch.Tensor:
        return self.geom.mov_rad_d

    @property
    def dyn_xyz(self) -> torch.Tensor:
        return self.geom.dyn_xyz

    @property
    def n_compl(self) -> int:
        return self.geom.n_compl


def _is_versioned_scene(snap) -> bool:
    return snap is not None and hasattr(snap, "scene_version")


class SceneComposer:
    """Renders Gaussians and composites background, sky, mosaic, far-field, and road fill."""

    def __init__(
        self,
        cfg: dict,
        dev: torch.device,
        source,
        addons: SceneAddons,
        painter=None,
    ):
        self.cfg = cfg
        self.dev = dev
        self.source = source
        self.car_xyz = addons.car_xyz
        self.car_rgb = addons.car_rgb
        self.car_rad = addons.car_rad
        self.ego_pbr = addons.ego_pbr
        self.app_cache = addons.app_cache
        self.painter = painter
        self.painter_mode = cfg.get("painter_mode", "fill")
        self.gen_cache = None
        self.sky_pano = addons.sky_pano
        self.mosaic = addons.mosaic
        self.streamer = getattr(addons, "streamer", None)
        self.gz_off: float | None = None

    def _update_ground_z(self, snap, T_we: np.ndarray, tick_idx: int) -> float:
        gz_r = float(T_we[2, 3])
        if self.cfg.get("ground_from_map", False):
            if self.gz_off is None or tick_idx % 10 == 0:
                o_ = ground_offset(snap.static.xyz, T_we)
                if o_ is not None:
                    self.gz_off = o_ if self.gz_off is None else 0.7 * self.gz_off + 0.3 * o_
            gz_r -= self.gz_off or 0.0
        return gz_r

    def _shade_ego_car(
        self,
        R_we: torch.Tensor,
        t_we: torch.Tensor,
        T_we: np.ndarray,
        T_ego_cam: np.ndarray,
        ground_rgb,
        view_ok: bool,
        sky_pano=None,
        allow_fallback: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sky_s = (self.sky_pano if allow_fallback else None) if sky_pano is None else sky_pano
        if self.ego_pbr is not None:
            eye = torch.tensor((T_we @ T_ego_cam)[:3, 3], dtype=torch.float32, device=self.dev)
            car_w, car_rgb, car_rad = self.ego_pbr.shade(R_we, t_we, eye, sky_s, ground_rgb)
        else:
            car_w = self.car_xyz @ R_we.T + t_we
            car_rgb, car_rad = self.car_rgb, self.car_rad
        if view_ok:
            car_w = car_w - torch.tensor([0.0, 0.0, 1000.0], device=self.dev)
        return car_w, car_rgb, car_rad

    def _apply_painter(
        self, out, real_sky: torch.Tensor, ctx: FrameContext, ground_rgb
    ) -> torch.Tensor:
        from reality_view.experimental.painter import Painter

        cfg, W, H = self.cfg, ctx.W, ctx.H
        pw, ph = cfg.get("painter_w", 640), cfg.get("painter_h", 360)
        rgb_c = out.rgb.permute(2, 0, 1)[None]
        a_c = out.alpha[None, None]
        d_c = torch.where(torch.isfinite(out.depth), out.depth, torch.zeros_like(out.depth))[
            None, None
        ]
        small = lambda t_, mode="area": F.interpolate(t_, size=(ph, pw), mode=mode)  # noqa: E731
        if self.gen_cache is None or ctx.fs.tick_idx % cfg.get("painter_every", 2) == 0:
            with torch.no_grad():
                gen = self.painter(
                    Painter.make_input(small(rgb_c), small(a_c), small(d_c, "nearest")).half()
                ).float()
            self.gen_cache = F.interpolate(gen, size=(H, W), mode="bilinear", align_corners=False)[
                0
            ].permute(1, 2, 0)
        gen = self.gen_cache
        if self.painter_mode == "full":
            return gen
        bg = background(ctx.K_t, ctx.T_we @ ctx.T_ego_cam, float(ctx.T_we[2, 3]), H, W, ground_rgb)
        sky = bg[..., 2:3] > bg[..., 0:1] + 0.05
        fill = torch.where(sky, bg, gen)
        fill = torch.where(real_sky[..., None] > 0, out.rgb, fill)
        a = out.alpha[..., None] ** 2
        return out.rgb * a + fill * (1 - a)

    def _compose_mosaic(self, out, ctx: FrameContext, mosaic=None, allow_fallback: bool = True):
        from pathlib import Path

        cfg, W, H = self.cfg, ctx.W, ctx.H
        mos = (self.mosaic if allow_fallback else None) if mosaic is None else mosaic
        if mos is None:
            return out
        m_col, m_val, m_t = mos.render(
            ctx.K_t, ctx.T_we @ ctx.T_ego_cam, H, W, float(ctx.T_we[2, 3])
        )
        ground_px = torch.isfinite(out.depth) & ((out.depth - m_t).abs() < 0.04 * m_t + 0.15)
        use = m_val & (out.alpha < 0.5)
        if cfg.get("mosaic_replace_road", False):
            use = use | (m_val & ground_px)
        if os.environ.get("RV_DBG_LAYERS") and ctx.fs.tick_idx % 10 == 0:
            dl = Path(os.environ["RV_DBG_LAYERS"])
            dl.mkdir(parents=True, exist_ok=True)
            a_ = (out.rgb * out.alpha[..., None]).clamp(0, 1)
            b_ = m_col * m_val[..., None]
            c_ = torch.stack([use.float(), ground_px.float(), (out.alpha < 0.5).float()], -1)
            tile = torch.cat([a_, b_, c_], 1).cpu().numpy()
            cv2.imwrite(
                str(dl / f"layers_{ctx.fs.tick_idx:05d}.jpg"),
                cv2.resize((tile[..., ::-1] * 255).astype(np.uint8), (2160, 405)),
            )
        if cfg.get("mosaic_sparse_road", False):
            cov_ = F.avg_pool2d((out.alpha > 0.5).float()[None, None], 11, 1, 5)[0, 0]
            sparse_ = F.max_pool2d((cov_ < 0.92).float()[None, None], 7, 1, 3)[0, 0] > 0
            use = use | (m_val & ground_px & sparse_)
        rgb_m = torch.where(use[..., None], m_col, out.rgb)
        if cfg.get("mosaic_feather", False):
            both = (m_val & ground_px & (out.alpha > 0.9)).float()[None, None]
            bl = lambda x_, k_: F.avg_pool2d(x_, k_, 1, k_ // 2)  # noqa: E731
            num = bl(out.rgb.permute(2, 0, 1)[None] * both, 81)
            den = bl(m_col.permute(2, 0, 1)[None] * both, 81)
            cnt = bl(both, 81)
            gain = torch.where(cnt > 0.02, num / den.clamp(min=1e-4), torch.ones_like(num)).clamp(
                0.75, 1.3
            )
            m_adj = (m_col * gain[0].permute(1, 2, 0)).clamp(0, 1)
            w_ = bl(bl(use.float()[None, None], 21), 21)[0, 0]
            w_ = torch.where(
                use, torch.ones_like(w_), torch.where(m_val & ground_px, w_, torch.zeros_like(w_))
            )
            rgb_m = out.rgb * (1 - w_[..., None]) + m_adj * w_[..., None]
        return type(out)(
            rgb_m,
            torch.where(use, torch.ones_like(out.alpha), out.alpha),
            torch.where(use & ~torch.isfinite(out.depth), m_t, out.depth),
            out.n_visible,
            out.n_fragments,
        )

    def _apply_live_far_field(self, ctx: FrameContext, out, bg: torch.Tensor, far, snap=None):
        from reality_view.rendering.composition.far_field import live_far_field
        from reality_view.reconstruction.gaussian.oracle_ops import _behind_mover_impl

        cfg, source, dev = self.cfg, self.source, self.dev
        W, H, K_t = ctx.W, ctx.H, ctx.K_t
        strict = _is_versioned_scene(snap)
        if strict:
            boxes = getattr(snap, "boxes", None)
            gains = getattr(snap, "cam_gains", None)
            last_views = getattr(snap, "last_views", None)
        else:
            boxes = getattr(snap, "boxes", None)
            if boxes is None and hasattr(source, "moving_boxes"):
                boxes = source.moving_boxes()
            gains = getattr(snap, "cam_gains", None)
            if gains is None:
                gains = getattr(source, "cam_gain_eff", None) or getattr(source, "cam_gain", None)
            last_views = getattr(snap, "last_views", None)
            if last_views is None:
                last_views = getattr(source, "last_views", None)

        class _BoxHolder:
            def __init__(self, b):
                self._boxes = b

        lf_col, lf_w, lf_d = live_far_field(
            ctx.fs,
            K_t,
            ctx.T_we @ ctx.T_ego_cam,
            H,
            W,
            float(ctx.T_we[2, 3]),
            far_m=cfg.get("far_field_m", 300.0),
            gains=gains,
            depth=out.depth if cfg.get("far_field_walls", False) else None,
            occl_fn=(
                (
                    lambda o_, p_: _behind_mover_impl(
                        _BoxHolder(boxes), o_, p_, ctx.t, margin=0.5, range_margin=0.004
                    )
                )
                if cfg.get("far_field_mask_movers", False)
                and boxes is not None
                and len(boxes)
                and not cfg.get("far_field_verify", False)
                else None
            ),
            views=last_views if cfg.get("far_field_verify", False) else None,
            view_stride=cfg.get("stride", 2),
            max_range=cfg.get("max_range_m", 200.0),
        )
        if cfg.get("far_field_max_el_deg") is not None:
            Tw_ = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float32, device=dev)
            ray = pixel_rays_torch(H, W, K_t)
            rz_ = F.normalize(ray @ Tw_[:3, :3].T, dim=-1)[..., 2]
            el_ = torch.rad2deg(torch.asin(rz_.clamp(-1, 1)))
            lf_w = lf_w * ((float(cfg["far_field_max_el_deg"]) - el_) / 1.5).clamp(0, 1)
        if cfg.get("far_field_min_below_m"):
            geo_ = torch.isfinite(out.depth)
            rows_ = torch.arange(H, device=dev)[:, None].expand(H, W)
            ix_ = torch.where(geo_, rows_, torch.full_like(rows_, -1)).flip(0)
            ix_ = torch.cummax(
                torch.where(ix_ >= 0, H - 1 - ix_, torch.full_like(ix_, -1)), 0
            ).values.flip(0)
            has_ = ix_ >= 0
            d_b_ = torch.gather(
                torch.where(geo_, out.depth, torch.zeros_like(out.depth)),
                0,
                torch.where(has_, H - 1 - ix_, torch.zeros_like(ix_)),
            )
            mb_ = float(cfg["far_field_min_below_m"])
            lf_w = lf_w * torch.where(
                has_, ((d_b_ - mb_) / (0.3 * mb_)).clamp(0, 1), torch.ones_like(lf_w)
            )
        if cfg.get("far_field_verify", False):
            ray = pixel_rays_torch(H, W, K_t)
            rn_ = torch.sqrt(1 + ray[..., 0] ** 2 + ray[..., 1] ** 2)
            live_g = (
                (out.alpha < 0.5) & (lf_w > 0.02) & (lf_d < cfg.get("far_field_m", 300.0) - 1e-3)
            )
            out = type(out)(
                torch.where(live_g[..., None], lf_col, out.rgb),
                torch.where(live_g, torch.ones_like(out.alpha), out.alpha),
                torch.where(live_g, lf_d / rn_, out.depth),
                out.n_visible,
                out.n_fragments,
            )
        beyond = (lf_d > cfg.get("map_range_m", 60.0) * 0.6)[..., None].float()
        wv = lf_w[..., None] * beyond
        bg = bg * (1 - wv) + lf_col * wv
        far = lf_col if far is None else far * (1 - lf_w[..., None]) + lf_col * lf_w[..., None]
        if cfg.get("far_field_verify", False):
            far = None
        return out, bg, far

    def _snapshot_vehicle_boxes(self, snap, t: float) -> dict | None:
        max_ex = float(self.cfg.get("max_extrapolation_s", 0.5))
        if _is_versioned_scene(snap):
            vb_snap = getattr(snap, "vehicle_boxes", None)
            return None if vb_snap is None else vb_snap.at_time(t, max_extrap_s=max_ex)[0]
        vb_snap = getattr(snap, "vehicle_boxes", None)
        if vb_snap is not None:
            return vb_snap.at_time(t, max_extrap_s=max_ex)[0]
        vb = getattr(self.source, "vehicle_boxes", None)
        if vb is None or len(vb["c"]) == 0:
            return None
        tb = float(getattr(self.source, "vehicle_boxes_t", t))
        dt = float(t - tb)
        if max_ex > 0.0 and dt > max_ex:
            dt = max_ex
        return dict(vb, c=vb["c"] + vb["v"] * dt)

    def _mask_car_silhouette(self, ctx: FrameContext, geom: FrameGeometry, out, snap=None):
        cfg, dev = self.cfg, self.dev
        W, H, K_t, T_cw = ctx.W, ctx.H, ctx.K_t, ctx.T_cw
        vb_now = self._snapshot_vehicle_boxes(snap, ctx.t)
        if not (
            cfg.get("car_silhouette", False)
            and geom.n_compl > 0
            and vb_now is not None
            and len(vb_now["c"])
        ):
            return out
        sil_ = render(
            geom.mov_xyz_d[geom.mov_xyz_d.shape[0] - geom.n_compl :],
            torch.ones(geom.n_compl, 3, device=dev),
            geom.mov_rad_d[geom.mov_rad_d.shape[0] - geom.n_compl :],
            K_t,
            T_cw,
            W,
            H,
            max_radius_px=cfg.get("max_radius_px", 5),
            fill_holes=1,
            near=cfg.get("near_m", 2.0),
        ).depth
        px_ = int(cfg.get("car_silhouette_px", 3))
        sil_ = F.max_pool2d(torch.isfinite(sil_).float()[None, None], 2 * px_ + 1, 1, px_)[0, 0] > 0
        Twc_ = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float32, device=dev)
        ray = pixel_rays_torch(H, W, K_t)
        fin_ = torch.isfinite(out.depth) & (out.alpha > 0.5)
        d_ = torch.where(fin_, out.depth, torch.zeros_like(out.depth))
        pc_ = ray * d_[..., None]
        pw_ = pc_ @ Twc_[:3, :3].T + Twc_[:3, 3]
        in_ = torch.zeros(H, W, dtype=torch.bool, device=dev)
        pad_ = float(cfg.get("car_silhouette_pad_m", 0.5))
        for cb_, Rb_, hb_ in zip(vb_now["c"], vb_now["R"], vb_now["half"]):
            if float(hb_[0]) > 3.25:
                continue
            lo_ = (pw_ - cb_) @ Rb_
            in_ |= (
                (lo_[..., :2].abs() <= hb_[:2] + pad_).all(-1)
                & (lo_[..., 2] > -hb_[2] + 0.2)
                & (lo_[..., 2] < hb_[2] + 0.3)
            )
        fz_ = fin_ & in_ & ~sil_
        return type(out)(
            out.rgb,
            torch.where(fz_, torch.zeros_like(out.alpha), out.alpha),
            torch.where(fz_, torch.full_like(out.depth, float("inf")), out.depth),
            out.n_visible,
            out.n_fragments,
        )

    def _compose_background_and_fill(
        self,
        ctx: FrameContext,
        geom: FrameGeometry,
        out,
        real_sky: torch.Tensor,
        gz_r: float,
        ground_rgb,
        car_w: torch.Tensor,
        car_rgb: torch.Tensor,
        car_rad: torch.Tensor,
        snap=None,
    ):
        cfg, dev = self.cfg, self.dev
        W, H, K_t, T_cw = ctx.W, ctx.H, ctx.K_t, ctx.T_cw
        strict = _is_versioned_scene(snap)
        sky_s = (
            getattr(snap, "sky_pano", None)
            if strict
            else (getattr(snap, "sky_pano", None) or self.sky_pano)
        )
        mosaic_s = (
            getattr(snap, "mosaic", None)
            if strict
            else (getattr(snap, "mosaic", None) or self.mosaic)
        )
        bg = background(K_t, ctx.T_we @ ctx.T_ego_cam, gz_r, H, W, ground_rgb)
        far = None
        if sky_s is not None:
            if (
                cfg.get("ground_fill", False)
                and cfg.get("behind_fill", False)
                and hasattr(sky_s, "render")
            ):
                try:
                    bg, far = sky_s.render(
                        K_t, ctx.T_we @ ctx.T_ego_cam, H, W, bg, return_both=True
                    )
                except TypeError:
                    bg = sky_s.render(K_t, ctx.T_we @ ctx.T_ego_cam, H, W, bg)
                    far = sky_s.render(K_t, ctx.T_we @ ctx.T_ego_cam, H, W, bg, force=True)
            else:
                bg = sky_s.render(K_t, ctx.T_we @ ctx.T_ego_cam, H, W, bg)
        bg = torch.where(real_sky[..., None] > 0, out.rgb, bg)
        if mosaic_s is not None:
            out = self._compose_mosaic(out, ctx, mosaic=mosaic_s, allow_fallback=not strict)
        car_depth_reuse = None
        if cfg.get("ground_fill", False):
            T_wc_f = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float32, device=dev)
            if far is not None:
                fb = far.permute(2, 0, 1)[None]
                # Separable 1D box blur (9x1 then 1x121) is exact vs 9x121 avg_pool2d with ~8.4x less work
                fb = F.pad(fb, (60, 60, 4, 4), mode="replicate")
                far = F.avg_pool2d(F.avg_pool2d(fb, (9, 1), 1), (1, 121), 1)[0].permute(1, 2, 0)
                lum = far.mean(-1, keepdim=True)
                far = (far * 0.35 + (lum * 0.85 + 0.12) * 0.65).clamp(0, 1)
            if cfg.get("live_far_field", False):
                out, bg, far = self._apply_live_far_field(ctx, out, bg, far, snap=snap)
            if cfg.get("clean_render", False):
                pm_ = render(
                    torch.cat([geom.mov_xyz_d, car_w]),
                    torch.cat([geom.mov_rgb_d, car_rgb]),
                    torch.cat([geom.mov_rad_d, car_rad]),
                    K_t,
                    T_cw,
                    W,
                    H,
                    max_radius_px=cfg.get("max_radius_px", 5),
                    fill_holes=1,
                    near=cfg.get("near_m", 2.0),
                    count_visible=False,
                ).depth
                exclude_mask = torch.isfinite(pm_) & (pm_ <= out.depth + 0.05)
                al_f, de_f = clean_render(
                    out.rgb,
                    out.alpha,
                    out.depth,
                    K_t,
                    T_wc_f,
                    gz_r,
                    protect=exclude_mask,
                )
                out = type(out)(out.rgb, al_f, de_f, out.n_visible, out.n_fragments)
            else:
                car_depth_reuse = render(
                    car_w,
                    car_rgb,
                    car_rad,
                    K_t,
                    T_cw,
                    W,
                    H,
                    max_radius_px=cfg.get("max_radius_px", 5),
                    fill_holes=1,
                    near=0.5,
                    count_visible=False,
                ).depth
                exclude_mask = torch.isfinite(car_depth_reuse) & (
                    car_depth_reuse <= out.depth + 0.05
                )
            out = self._mask_car_silhouette(ctx, geom, out, snap=snap)
            seed_exclude = F.max_pool2d(exclude_mask.float()[None, None], 5, 1, 2)[0, 0] > 0
            img = ground_fill(
                out.rgb,
                out.alpha,
                out.depth,
                K_t,
                T_wc_f,
                gz_r,
                bg,
                fade_m=(
                    1e6
                    if cfg.get("far_field_verify", False)
                    else cfg.get("map_range_m", 60.0) + 10.0
                ),
                far=far,
                fringe_px=cfg.get("road_fringe_px", 4),
                haze_m=float(cfg.get("ground_haze_m", 0.0)),
                exclude=seed_exclude,
            )
        else:
            T_wc_f = None
            img = out.rgb * out.alpha[..., None] + bg * (1 - out.alpha[..., None])
        vb_t = self._snapshot_vehicle_boxes(snap, ctx.t)
        if cfg.get("contact_shadows", False) and vb_t is not None and len(vb_t["c"]):
            if T_wc_f is None:
                T_wc_f = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float32, device=dev)
            img = (
                img
                * contact_shadows(
                    out.depth,
                    K_t,
                    T_wc_f,
                    gz_r,
                    vb_t,
                    strength=cfg.get("shadow_strength", 0.5),
                )[..., None]
            )
        return out, img, car_depth_reuse

    def render_and_compose(
        self,
        ctx: FrameContext,
        snap,
        geom: FrameGeometry,
        tex_views,
        ground_rgb,
        rlap,
        drone: bool = False,
        post_raster_cb=None,
    ) -> RenderState:
        cfg, dev = self.cfg, self.dev
        W, H, K_t, T_cw = ctx.W, ctx.H, ctx.K_t, ctx.T_cw
        R_we = torch.tensor(ctx.T_we[:3, :3], dtype=torch.float32, device=dev)
        t_we = torch.tensor(ctx.T_we[:3, 3], dtype=torch.float32, device=dev)
        gz_r = self._update_ground_z(snap, ctx.T_we, ctx.fs.tick_idx)
        strict = _is_versioned_scene(snap)
        sky_s = (
            getattr(snap, "sky_pano", None)
            if strict
            else (getattr(snap, "sky_pano", None) or self.sky_pano)
        )
        car_w, car_rgb, car_rad = self._shade_ego_car(
            R_we,
            t_we,
            ctx.T_we,
            ctx.T_ego_cam,
            ground_rgb,
            ctx.view_ok,
            sky_pano=sky_s,
            allow_fallback=not strict,
        )
        g = geom.g
        stream_sel = None
        defer_extra = None
        spatial_scene = getattr(snap, "spatial_scene", None)
        use_zero_concat = (
            self.app_cache is None
            and not drone
            and dev.type == "cuda"
            and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1"
        )
        stream_parts = None
        if self.streamer is not None and cfg.get("spatial_streaming", False):
            if (
                strict
                and spatial_scene is None
                and int(getattr(snap, "scene_version", 0)) > 0
                and len(getattr(geom, "g", ())) > 0
            ):
                raise StreamingConsistencyError(
                    "versioned spatial_streaming scene missing immutable spatial_scene"
                )
            has_committed_spatial = (
                spatial_scene is not None and len(getattr(spatial_scene, "chunks", {})) > 0
            )
            if has_committed_spatial:
                lod_mode = cfg.get("lod_mode", getattr(snap, "lod_mode", "quality_preserving"))
                if (
                    cfg.get("adaptive_lod", False)
                    and cfg.get("runtime_mode", "quality_preserving") == "realtime_adaptive"
                ):
                    lod_mode = "adaptive_lod"
                total_nonstatic = int(getattr(geom, "n_dyn", 0)) + int(getattr(geom, "n_compl", 0))
                nonstatic_start = (
                    0
                    if len(g) == total_nonstatic
                    else int(getattr(geom, "n_static", len(g) - int(geom.n_dyn)))
                )
                extra_g = None
                if 0 <= nonstatic_start < len(g):
                    extra_g = (
                        g
                        if nonstatic_start == 0
                        else Gaussians(
                            g.xyz[nonstatic_start:],
                            g.rgb[nonstatic_start:],
                            g.radius[nonstatic_start:],
                        )
                    )
                fuse_extra = self.app_cache is None
                ego_pos = np.asarray(ctx.T_we[:3, 3], dtype=np.float64)
                T_cw_np = se3_inv(ctx.T_we @ ctx.T_ego_cam).astype(np.float32)
                stream_sel = self.streamer.select_and_prepare(
                    K_t,
                    T_cw_np,
                    ego_pos,
                    W,
                    H,
                    near=float(cfg.get("near_m", 2.0)),
                    max_dist=float(cfg.get("map_range_m", 220.0)),
                    runtime_mode=lod_mode,
                    allow_blocking_load=bool(
                        cfg.get("spatial_blocking_load", lod_mode == "quality_preserving")
                    ),
                    spatial_snapshot=spatial_scene,
                    strict_snapshot=strict,
                    extra_gaussians=(None if fuse_extra else extra_g),
                    defer_concat=use_zero_concat,
                )
                if use_zero_concat and stream_sel.parts:
                    stream_parts = list(stream_sel.parts)
                    if extra_g is not None and len(extra_g) > 0:
                        stream_parts.append(extra_g)
                    defer_extra = None
                else:
                    g = stream_sel.gaussians
                    if fuse_extra:
                        defer_extra = extra_g
                # Drop intermediate concatenated tensor ref before rasterization so VRAM headroom matches legacy
                object.__setattr__(stream_sel, "gaussians", None)
                object.__setattr__(stream_sel, "parts", ())
        scene_xyz, scene_rgb = g.xyz, g.rgb
        if self.app_cache is not None:
            g = Gaussians(g.xyz, self.app_cache.apply(g.xyz, g.rgb), g.radius)
        nh_sphere = None
        if stream_parts is not None:
            if not ctx.view_ok and float(cfg.get("near_hide_m", 0.0)) > 0.0:
                eye_np = (ctx.T_we @ ctx.T_ego_cam)[:3, 3]
                nh_sphere = (
                    float(eye_np[0]),
                    float(eye_np[1]),
                    float(eye_np[2]),
                    float(ctx.T_we[2, 3]) + 1.0,
                    float(cfg["near_hide_m"]),
                )
            car_app = Gaussians(car_w, car_rgb, car_rad)
        elif not ctx.view_ok and (drone or cfg.get("near_hide_m", 0.0) > 0):
            car_app = Gaussians(car_w, car_rgb, car_rad)
            g = apply_drone_occlusion(
                g,
                ctx.T_we,
                ctx.T_ego_cam,
                cfg,
                dev,
                corridor=drone,
                append=car_app,
                extra=defer_extra,
            )
        elif defer_extra is not None and len(defer_extra) > 0:
            g = Gaussians(
                torch.cat([g.xyz, defer_extra.xyz, car_w]),
                torch.cat([g.rgb, defer_extra.rgb, car_rgb]),
                torch.cat([g.radius, defer_extra.radius, car_rad]),
            )
        else:
            g = Gaussians(
                torch.cat([g.xyz, car_w]),
                torch.cat([g.rgb, car_rgb]),
                torch.cat([g.radius, car_rad]),
            )
        rlap("r_car_occl")
        render_ev = None
        try:
            if stream_parts is not None:
                out = render_parts(
                    stream_parts,
                    K_t,
                    T_cw,
                    W,
                    H,
                    max_radius_px=cfg.get("max_radius_px", 5),
                    fill_holes=cfg.get("fill_holes", 2),
                    near=cfg.get("near_m", 2.0),
                    count_visible=False,
                    near_hide_sphere=nh_sphere,
                    unfiltered_parts=(car_app,),
                )
                stream_parts.clear()
            else:
                out = render(
                    g.xyz,
                    g.rgb,
                    g.radius,
                    K_t,
                    T_cw,
                    W,
                    H,
                    max_radius_px=cfg.get("max_radius_px", 5),
                    fill_holes=cfg.get("fill_holes", 2),
                    near=cfg.get("near_m", 2.0),
                    count_visible=False,
                )
            if stream_sel is not None and dev.type == "cuda" and torch.cuda.is_available():
                render_ev = torch.cuda.Event()
                render_ev.record(torch.cuda.current_stream(dev))
        finally:
            if stream_sel is not None:
                self.streamer.release_view(stream_sel, render_done_event=render_ev)
        rlap("r_raster")
        if post_raster_cb is not None:
            post_raster_cb(car_w, car_rgb, car_rad)
        alpha_map, depth_map = out.alpha, out.depth
        car_d = None
        if tex_views is not None:
            T_wc_v = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float32, device=dev)
            rgb_tex, real_sky, observed = retexture(
                out.rgb,
                out.depth,
                out.alpha,
                K_t,
                T_wc_v,
                tex_views,
                float(ctx.T_we[2, 3]),
                return_observed=True,
            )
            car_d = render(
                car_w,
                car_rgb,
                car_rad,
                K_t,
                T_cw,
                W,
                H,
                max_radius_px=7,
                fill_holes=0,
                near=0.5,
                count_visible=False,
            ).depth
            own = torch.isfinite(car_d) & (car_d <= out.depth + 0.05)
            rgb_tex = torch.where(own[..., None], out.rgb, rgb_tex)
            if cfg.get("fill_sky", True):
                bg0 = background(K_t, ctx.T_we @ ctx.T_ego_cam, float(ctx.T_we[2, 3]), H, W)
                sky_dir = (bg0[..., 2] > bg0[..., 0] + 0.05) & (out.alpha < 0.3)
                rgb_tex, real_sky = fill_sky(rgb_tex, real_sky, sky_dir, bg0)
                real_sky = real_sky.float()
            out = type(out)(rgb_tex, out.alpha, out.depth, out.n_visible, out.n_fragments)
        else:
            real_sky = torch.zeros_like(out.alpha)
            observed = None
        rlap("r_texture")
        if self.painter is not None:
            img = self._apply_painter(out, real_sky, ctx, ground_rgb)
        else:
            out, img, car_d_bg = self._compose_background_and_fill(
                ctx, geom, out, real_sky, gz_r, ground_rgb, car_w, car_rgb, car_rad, snap=snap
            )
            if car_d is None:
                car_d = car_d_bg
        rlap("r_bg_fill_shadow")
        return RenderState(
            img=img,
            img_map=img,
            out=out,
            alpha_map=alpha_map,
            depth_map=depth_map,
            real_sky=real_sky,
            observed=observed,
            scene_xyz=scene_xyz,
            scene_rgb=scene_rgb,
            car_w=car_w,
            car_rgb=car_rgb,
            car_rad=car_rad,
            geom=geom,
            car_depth=car_d,
        )
