"""Virtual camera trajectory presets, drone occlusion avoidance, and held-out view handling."""

from __future__ import annotations

import numpy as np
import torch

from kineticworld.geometry.camera import OrbitCamera, intrinsics_from_fov
from kineticworld.geometry.se3 import se3_inv
from kineticworld.mapping.stream_map import Gaussians


class CameraController:
    """Computes virtual camera pose and intrinsics for each tick."""

    def __init__(self, args, cfg: dict, dev: torch.device):
        self.args = args
        self.cfg = cfg
        self.dev = dev
        self.W = cfg.get("render_w", 720)
        self.H = cfg.get("render_h", 405)
        self.cam = OrbitCamera(hfov_deg=cfg.get("hfov_deg", 75.0))
        if args.azimuth is not None:
            self.cam.azimuth_deg = args.azimuth
        K = intrinsics_from_fov(self.W, self.H, self.cam.hfov_deg)
        self.K_t = torch.tensor(K, dtype=torch.float32, device=dev)
        self.drone_yaw: float | None = None
        self.drone_scale: float | None = None
        self.T_ego_cam_real: np.ndarray | None = None

    def handle_key(self, key: int) -> bool:
        return self.cam.handle_key(key)

    def _apply_presets(self, tt: float, duration_s: float) -> None:
        args, cam = self.args, self.cam
        if args.sway_deg:
            cam.azimuth_deg = (args.azimuth or 0.0) + args.sway_deg * np.sin(
                2 * np.pi * tt / args.sway_period
            )
        if args.tour:
            a1, a2 = 0.3 * duration_s, 0.65 * duration_s
            ease = lambda x: 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))  # noqa: E731
            if tt < a1:
                cam.azimuth_deg = 30.0 * np.sin(2 * np.pi * tt / 8.0)
            elif tt < a2:
                cam.azimuth_deg = 30.0 * np.sin(2 * np.pi * a1 / 8.0) * (
                    1 - ease((tt - a1) / 1.0)
                ) + 360.0 * ease((tt - a1) / (a2 - a1))
            else:
                cam.azimuth_deg = (
                    360.0
                    + 180.0 * ease((tt - a2) / 2.0)
                    + 20.0 * np.sin(2 * np.pi * max(tt - a2 - 2.0, 0) / 8.0)
                )
        if args.orbit_dps:
            cam.azimuth_deg = (args.azimuth or 0.0) + args.orbit_dps * tt
            cam.height = 5.5 + 2.5 * np.sin(tt * 0.5)
            cam.distance = 12.0 + 3.0 * np.sin(tt * 0.3)
        if args.drone:
            cam.azimuth_deg = 12.0 * np.sin(2 * np.pi * tt / 16.0)
            cam.height = 6.5
            cam.distance = 12.0
            cam.look_ahead = 6.0

    def _avoid_occlusion(
        self, T_ws: np.ndarray, T_we: np.ndarray, g_xyz: torch.Tensor, dt_c: float
    ) -> np.ndarray:
        """Pull camera inward and up if obstacles block the car->camera corridor or crowd within 2 m of the lens."""
        T_ego_cam = se3_inv(T_we) @ T_ws @ self.cam.T_ego_cam()
        if g_xyz.shape[0] == 0:
            return T_ego_cam

        car_c = torch.tensor(
            T_we[:3, 3] + np.array([0, 0, 1.0]), dtype=torch.float32, device=self.dev
        )
        gz = float(T_we[2, 3])

        def n_block(eye_np):
            e = torch.tensor(eye_np, dtype=torch.float32, device=self.dev)
            lo = torch.minimum(car_c - 1.0, e - 2.0)
            hi = torch.maximum(car_c + 1.0, e + 2.0)
            m = (g_xyz >= lo).all(1) & (g_xyz <= hi).all(1) & (g_xyz[:, 2] > gz + 0.4)
            p = g_xyz[m]
            if p.shape[0] == 0:
                return 0
            seg = e - car_c
            tt = ((p - car_c) @ seg / (seg @ seg).clamp(min=1e-6)).clamp(0, 1)
            dist = (p - (car_c + tt[:, None] * seg)).norm(dim=1)
            corridor = (dist < 1.2) & (tt > 0.12)
            near_eye = ((p - e).norm(dim=1) < 2.0) & (p[:, 2] > gz + 0.8)
            return int((corridor | near_eye).sum())

        base_eye = (T_ws @ self.cam.T_ego_cam())[:3, 3]
        want = 1.0
        car_c_np = car_c.cpu().numpy()
        for sc in (1.0, 0.85, 0.7, 0.55):
            eye_c = car_c_np + (base_eye - car_c_np) * sc + np.array([0, 0, (1 - sc) * 6.6])
            if n_block(eye_c) < 80:
                want = sc
                break
        else:
            want = 0.55
        self.drone_scale = (
            want
            if self.drone_scale is None
            else self.drone_scale + (want - self.drone_scale) * (1 - np.exp(-dt_c / 0.8))
        )
        if self.drone_scale < 0.999:
            d0, h0 = self.cam.distance, self.cam.height
            self.cam.distance, self.cam.height = (
                d0 * self.drone_scale,
                h0 + (1 - self.drone_scale) * 6.6,
            )
            T_ego_cam = se3_inv(T_we) @ T_ws @ self.cam.T_ego_cam()
            self.cam.distance, self.cam.height = d0, h0
        return T_ego_cam

    def _drone_pose(self, T_we: np.ndarray, g_xyz: torch.Tensor, tick_rate_hz: float) -> np.ndarray:
        yaw = float(np.arctan2(T_we[1, 0], T_we[0, 0]))
        if self.drone_yaw is None:
            self.drone_yaw = yaw
        dt_c = 1.0 / max(tick_rate_hz, 1e-3)
        self.drone_yaw += float(np.angle(np.exp(1j * (yaw - self.drone_yaw)))) * (
            1 - np.exp(-dt_c / 1.5)
        )
        T_ws = np.eye(4)
        T_ws[:3, :3] = np.array(
            [
                [np.cos(self.drone_yaw), -np.sin(self.drone_yaw), 0],
                [np.sin(self.drone_yaw), np.cos(self.drone_yaw), 0],
                [0, 0, 1],
            ]
        )
        T_ws[:3, 3] = T_we[:3, 3]
        return self._avoid_occlusion(T_ws, T_we, g_xyz, dt_c)

    def _real_camera_view(self, fs_full, T_we: np.ndarray):
        args, W, H, dev = self.args, self.W, self.H, self.dev
        vc = args.view_cam
        T_ego_cam = se3_inv(T_we) @ fs_full.T_world_ego_at_image[vc] @ fs_full.T_ego_cam[vc]
        Kc = np.asarray(fs_full.K[vc], np.float64)
        ih, iw = fs_full.images[vc].shape[:2]
        vs = W / iw
        vy0 = int(np.clip(round(vs * Kc[1, 2] - 0.5 * H), 0, max(0, round(vs * ih) - H)))
        self.K_t = torch.tensor(
            [[vs * Kc[0, 0], 0, vs * Kc[0, 2]], [0, vs * Kc[1, 1], vs * Kc[1, 2] - vy0], [0, 0, 1]],
            dtype=torch.float32,
            device=dev,
        )
        self.T_ego_cam_real = T_ego_cam
        if args.pairs_shift > 0:
            sh = np.eye(4)
            sh[0, 3] = np.random.uniform(1.0, max(1.0, args.pairs_shift)) * np.random.choice(
                [-1, 1]
            )
            sh[1, 3] = np.random.uniform(-0.3, 0.3)
            T_ego_cam = T_ego_cam @ sh
        elif args.pairs_lift > 0:
            h_ = np.random.uniform(3.0, max(3.0, args.pairs_lift))
            b_ = np.random.uniform(3.0, 10.0)
            th = np.arctan2(h_, np.random.uniform(12.0, 30.0) + b_)
            sh = np.eye(4)
            sh[:3, :3] = [[1, 0, 0], [0, np.cos(th), np.sin(th)], [0, -np.sin(th), np.cos(th)]]
            sh[:3, 3] = [np.random.uniform(-1.0, 1.0), -h_, -b_]
            T_ego_cam = T_ego_cam @ sh
        return T_ego_cam, vs, vy0

    def compute_view(
        self,
        fs_full,
        view_ok: bool,
        T_we: np.ndarray,
        g_xyz: torch.Tensor,
        tt: float,
        duration_s: float,
        tick_rate_hz: float,
    ) -> tuple[np.ndarray, float | None, int | None]:
        """Compute `(T_ego_cam, vs, vy0)` for the current frame and update `self.K_t` / `self.T_ego_cam_real`."""
        self._apply_presets(tt, duration_s)
        if self.args.drone:
            T_ego_cam = self._drone_pose(T_we, g_xyz, tick_rate_hz)
        elif (
            not view_ok
            and (self.args.tour or self.args.orbit_dps)
            and self.cfg.get("cam_avoid_occlusion", False)
        ):
            T_ego_cam = self._avoid_occlusion(T_we, T_we, g_xyz, 1.0 / max(tick_rate_hz, 1e-3))
        else:
            T_ego_cam = self.cam.T_ego_cam()
        vs = vy0 = None
        if view_ok:
            T_ego_cam, vs, vy0 = self._real_camera_view(fs_full, T_we)
        return T_ego_cam, vs, vy0


def apply_drone_occlusion(
    g: Gaussians,
    T_we: np.ndarray,
    T_ego_cam: np.ndarray,
    cfg: dict,
    dev: torch.device,
    corridor: bool = True,
    append: Gaussians | None = None,
    extra: Gaussians | None = None,
) -> Gaussians:
    """Hide Gaussians along the camera-to-car corridor and/or near-camera high blobs, optionally appending `extra` (filtered) and `append`."""
    if extra is not None and len(extra) > 0:
        extra = apply_drone_occlusion(extra, T_we, T_ego_cam, cfg, dev, corridor=corridor)
    if g.xyz.shape[0] == 0:
        tail = [x for x in (extra, append) if x is not None and len(x) > 0]
        if not tail:
            return g
        if len(tail) == 1:
            return tail[0]
        return Gaussians(
            torch.cat([t.xyz for t in tail]),
            torch.cat([t.rgb for t in tail]),
            torch.cat([t.radius for t in tail]),
        )
    nh = float(cfg.get("near_hide_m", 0.0))
    occl = None
    if corridor or nh > 0:
        eye_w = torch.tensor((T_we @ T_ego_cam)[:3, 3], dtype=torch.float32, device=dev)
        if corridor:
            car_cw = torch.tensor(
                T_we[:3, 3] + np.array([0.0, 0.0, 0.8]), dtype=torch.float32, device=dev
            )
            seg = car_cw - eye_w
            tt = (g.xyz - eye_w) @ seg / (seg @ seg).clamp(min=1e-6)
            dist = (g.xyz - (eye_w + tt.clamp(0, 1)[:, None] * seg)).norm(dim=1)
            occl = (tt > 0.02) & (tt < 0.85) & (dist < 1.6 + 0.6 * tt)
        if nh > 0:
            z_cut = float(T_we[2, 3]) + 1.0
            # Cheap coordinate AABB pre-filter on 4M+ points; evaluate squared distance on compact candidate subset only.
            nh_box = (
                (g.xyz[:, 2] > z_cut)
                & ((g.xyz[:, 0] - eye_w[0]).abs() < nh)
                & ((g.xyz[:, 1] - eye_w[1]).abs() < nh)
            )
            cand = torch.nonzero(nh_box, as_tuple=False).squeeze(1)
            if cand.numel() > 0:
                sub_hit = ((g.xyz[cand] - eye_w) ** 2).sum(dim=1) < (nh * nh)
                hit_idx = cand[sub_hit]
                if hit_idx.numel() > 0:
                    nh_occl = torch.zeros(g.xyz.shape[0], dtype=torch.bool, device=dev)
                    nh_occl[hit_idx] = True
                    occl = nh_occl if occl is None else (occl | nh_occl)
    tail = [x for x in (extra, append) if x is not None and len(x) > 0]
    if occl is not None and bool(occl.any()):
        keep_idx = torch.nonzero(~occl, as_tuple=False).squeeze(1)
        if tail:
            nk = int(keep_idx.numel())
            na = sum(int(len(t)) for t in tail)
            out_xyz = torch.empty((nk + na, 3), dtype=g.xyz.dtype, device=dev)
            out_rgb = torch.empty((nk + na, 3), dtype=g.rgb.dtype, device=dev)
            out_rad = torch.empty((nk + na,), dtype=g.radius.dtype, device=dev)
            if nk > 0:
                torch.index_select(g.xyz, 0, keep_idx, out=out_xyz[:nk])
                torch.index_select(g.rgb, 0, keep_idx, out=out_rgb[:nk])
                torch.index_select(g.radius, 0, keep_idx, out=out_rad[:nk])
            off = nk
            for t_g in tail:
                nt = int(len(t_g))
                out_xyz[off : off + nt].copy_(t_g.xyz)
                out_rgb[off : off + nt].copy_(t_g.rgb)
                out_rad[off : off + nt].copy_(t_g.radius)
                off += nt
            return Gaussians(out_xyz, out_rgb, out_rad)
        return Gaussians(g.xyz[keep_idx], g.rgb[keep_idx], g.radius[keep_idx])
    if tail:
        return Gaussians(
            torch.cat([g.xyz, *[t.xyz for t in tail]]),
            torch.cat([g.rgb, *[t.rgb for t in tail]]),
            torch.cat([g.radius, *[t.radius for t in tail]]),
        )
    return g
