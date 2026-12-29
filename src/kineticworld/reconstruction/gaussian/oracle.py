"""STAND-IN geometry source until our photos-only predictor [B] is trained.

Produces what [B] will produce: per-camera, per-pixel (strided) depth -> Gaussians coloured by the camera,
with a static/dynamic label, track id and velocity. Depth: latest LiDAR sweep projected into each camera,
densified by inverse-depth interpolation between beams (exact for planes; gated at depth edges), walls
extended upward to the sky line. Static/dynamic + velocity: ground-truth 3D boxes. Strictly causal, but
LiDAR + GT boxes don't exist on Tesla footage; these outputs are the supervision targets for [B].
"""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from kineticworld.data.harness import FrameSet, ReplayHarness
from kineticworld.geometry.ego import ego_body_hit
from kineticworld.geometry.se3 import quat_to_rot
from kineticworld.reconstruction.gaussian.oracle_boxes import (
    DEFORMABLE,
    DYNAMIC_CATEGORIES,
    Boxes,
    _t,
    inside_any_box,
)
from kineticworld.reconstruction.gaussian.oracle_ops import (
    BIG,
    _behind_mover_impl,
    _far_ai,
    _far_consensus,
    _harmonize_impl,
    _interp_along,
    _promote_static_impl,
)
from kineticworld.mapping.stream_map import Gaussians

_POOL = ThreadPoolExecutor(max_workers=8)


class LidarOracleSource:
    name = "LiDAR-depth oracle (stand-in for photos-only predictor [B])"

    def __init__(
        self,
        harness: ReplayHarness,
        device: torch.device,
        max_range_m: float = 80.0,
        min_box_speed: float = 1.0,
        move_dist_m: float = 1.0,
        stride: int = 4,
        max_gap_v: int = 10,
        max_gap_h: int = 4,
        wall_extend: int = 80,
        accumulate_sweeps: int = 6,
        fusion=None,
    ):
        self.h = harness
        self.dev = device
        self.max_range = max_range_m
        self.min_speed = min_box_speed
        self.move_dist = move_dist_m
        self.stride = stride
        # gap limits are tuned for stride 4; keep them constant in pixels for other strides
        self.max_gap_v = max_gap_v * 4 // stride
        self.max_gap_h = max_gap_h * 4 // stride
        self.wall_extend = wall_extend * 4 // stride
        self.lidar_h = 1.64  # up_lidar mount height (calibration), metres above ground
        self.lidar_top_deg = 25.0  # measured: lasers 32-63 reach +25 deg, lasers 0-31 +15 deg
        self._sweep_ts = -1
        self._lidar_w = self._lidar_v = None
        self._boxes: Boxes | None = None
        self._ego_masks: dict[tuple[str, int, int], np.ndarray] = {}
        self.harmonize = False
        self.occlusion_test = False
        self.ego_shadow_pad = 0.0
        self.ego_pad_fill = 0.0
        self.glass_planes = 0.0  # r32: > 0 = min share of wall support round a pane
        self.edge_filter = 0.0  # r25: > 0 drops mixed pixels at depth edges
        self.edge_filter_movers = False
        self.far_live_m = 0.0
        self.far_ai_drop_m = 0.0
        self.far_consensus_m = 0.0  # r42
        self.far_consensus_hits = 6
        self._fc = None  # (sorted cell keys, hits, mean xy, last seen)
        self.mover_soft_zone = 0.0
        self.sky_thin_filter = False
        self.keep_view_colors = False
        self.change_detect, self.map_ref, self.change_radius_m = False, None, 60.0
        self.last_transient, self.last_changed = None, None
        self.ego_body_mask = False
        self.cam_gain: dict[str, torch.Tensor] = {}
        self._ref = None
        self.near_ground_m = 0.0
        self._ever_moved: set[str] = set()
        self._first_pos: dict[str, np.ndarray] = {}
        self.debug_color_by_camera = False
        self._sweep_hist: deque = deque(maxlen=accumulate_sweeps)
        self.fusion = fusion
        self._track_hist: dict[str, deque] = {}
        self.range_margin = 0.0
        self.halo_filter = False
        self.sky_from_depth = False
        self.long_boxes = False
        self.started_moving: list = []
        self.shadow_margin = 0.7
        self.last_views = None
        self.dense_movers = False

    def _ego_mask(
        self,
        cam: str,
        K: np.ndarray,
        T_ego_cam: np.ndarray,
        gh: int,
        gw: int,
        pad: float | None = None,
    ) -> np.ndarray:
        """Grid cells looking at the ego car itself (hood/trunk). Calibration-only, cached."""
        pad_ = self.ego_shadow_pad if pad is None else pad
        key = (cam, gh, gw, pad_)
        if key not in self._ego_masks:
            s = self.stride
            jj, ii = np.meshgrid(np.arange(gw), np.arange(gh))
            rays = np.stack(
                [
                    ((jj + 0.5) * s - K[0, 2]) / K[0, 0],
                    ((ii + 0.5) * s - K[1, 2]) / K[1, 1],
                    np.ones_like(jj, float),
                ],
                -1,
            )
            d = rays.reshape(-1, 3) @ T_ego_cam[:3, :3].T
            o = T_ego_cam[:3, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = -o[2] / d[:, 2]
            g = o[None, :2] + t[:, None] * d[:, :2]
            pad = pad_
            hit = (
                (d[:, 2] < 0)
                & (g[:, 0] > -3.6 - pad)
                & (g[:, 0] < 5.5 + pad)
                & (np.abs(g[:, 1]) < 2.0 + pad)
            )
            if self.ego_body_mask:
                near = (d[:, 2] < 0) & (g[:, 0] > -6.0) & (g[:, 0] < 8.0) & (np.abs(g[:, 1]) < 4.5)
                hit |= near & ego_body_hit(d, o)
            self._ego_masks[key] = hit.reshape(gh, gw)
        return self._ego_masks[key]

    # ---- per LiDAR sweep (10 Hz) ----
    def _prepare_sweep(self, ts_l: int, df, causal=None) -> None:
        dev = self.dev
        reader = causal if causal is not None else self.h
        pts_raw = _t(df[["x", "y", "z"]].to_numpy(), dev)
        rng = pts_raw[:, :2].norm(dim=1)
        ego_body = (
            (pts_raw[:, 0] > -1.5)
            & (pts_raw[:, 0] < 4.5)
            & (pts_raw[:, 1].abs() < 1.4)
            & (pts_raw[:, 2] < 2.8)
        )
        pts = pts_raw[(rng < self.max_range) & ~ego_body]
        T = reader.ego_pose(ts_l)
        cur = pts @ _t(T[:3, :3], dev).T + _t(T[:3, 3], dev)
        self._boxes = self._moving_boxes(ts_l, T, reader)
        b, in_sh, _ = self._boxes.label_zones(
            cur, ts_l / 1e9, body_margin=0.15, shadow_margin=self.shadow_margin
        )
        vel = torch.zeros_like(cur)
        static_now = b < 0
        if len(self._boxes):
            vel = torch.where((b >= 0)[:, None], self._boxes.v[b.clamp(min=0)], vel)
            if in_sh is not None:
                static_now &= ~in_sh
        hist = list(self._sweep_hist)
        self._lidar_w = torch.cat([cur] + hist)
        self._lidar_v = torch.cat([vel] + [torch.zeros_like(h_) for h_ in hist])
        self._sweep_hist.append(cur[static_now])
        self._sweep_ts = ts_l

    def _moving_boxes(self, ts_l: int, T_we: np.ndarray, causal=None) -> Boxes:
        dev = self.dev
        reader = causal if causal is not None else self.h
        z3 = torch.zeros(0, 3, device=dev)
        empty = Boxes(
            [],
            torch.zeros(0, dtype=torch.bool, device=dev),
            z3,
            torch.zeros(0, 3, 3, device=dev),
            z3,
            z3,
            ts_l / 1e9,
        )
        ann = reader.recent_annotations(2)
        if not ann or ann[0][0] != ts_l:
            return empty
        a0 = ann[0][1]
        a0 = a0[a0.category.isin(DYNAMIC_CATEGORIES)]
        if len(a0) == 0:
            return empty
        c = a0[["tx_m", "ty_m", "tz_m"]].values @ T_we[:3, :3].T + T_we[:3, 3]
        v = np.zeros_like(c)
        if len(ann) > 1:
            ts1, a1 = ann[1]
            T1 = reader.ego_pose(ts1)
            p1 = (
                a1.set_index("track_uuid")[["tx_m", "ty_m", "tz_m"]]
                .reindex(a0.track_uuid.values)
                .values
            )
            seen = ~np.isnan(p1[:, 0])
            v[seen] = (c[seen] - (p1[seen] @ T1[:3, :3].T + T1[:3, 3])) / ((ts_l - ts1) / 1e9)
        speed = np.linalg.norm(v[:, :2], axis=1)
        uuids = a0.track_uuid.values
        for u, ci in zip(uuids, c):
            self._first_pos.setdefault(u, ci[:2].copy())
        disp = np.array([np.linalg.norm(ci[:2] - self._first_pos[u]) for u, ci in zip(uuids, c)])
        R_all = T_we[:3, :3] @ quat_to_rot(a0[["qw", "qx", "qy", "qz"]].values)
        half_all = a0[["length_m", "width_m", "height_m"]].values / 2
        for k, u in enumerate(uuids):
            h_ = self._track_hist.setdefault(u, deque(maxlen=40))
            h_.append((c[k], R_all[k], half_all[k]))
        newly = set(uuids[(disp > self.move_dist) | (speed > self.min_speed)]) - self._ever_moved
        self._ever_moved.update(newly)
        self.started_moving = [b for u in newly for b in self._track_hist.get(u, [])]
        deform = a0.category.isin(DEFORMABLE).values
        moving = a0.track_uuid.isin(self._ever_moved).values | deform
        w = np.zeros(len(a0))
        if len(ann) > 1:
            q1 = (
                a1.set_index("track_uuid")[["qw", "qx", "qy", "qz"]]
                .reindex(a0.track_uuid.values)
                .values
            )
            ok = ~np.isnan(q1[:, 0])
            if ok.any():
                R0w = T_we[:3, :3] @ quat_to_rot(a0[["qw", "qx", "qy", "qz"]].values[ok])
                R1w = T1[:3, :3] @ quat_to_rot(q1[ok])
                d = np.arctan2(R0w[:, 1, 0], R0w[:, 0, 0]) - np.arctan2(R1w[:, 1, 0], R1w[:, 0, 0])
                w[ok] = np.arctan2(np.sin(d), np.cos(d)) / ((ts_l - ts1) / 1e9)
        w[np.abs(w) < 0.05] = 0.0
        v[speed < 0.2] = 0.0
        car = a0.category.isin(
            {"REGULAR_VEHICLE", "LARGE_VEHICLE"}
            | ({"BUS", "SCHOOL_BUS", "BOX_TRUCK", "TRUCK"} if self.long_boxes else set())
        ).values
        self.vehicle_boxes = {
            "c": _t(c[car], dev),
            "R": _t(R_all[car], dev),
            "half": _t(half_all[car], dev),
            "v": _t(v[car], dev),
            "w": _t(w[car], dev),
            "uuid": list(a0.track_uuid.values[car]),
        }
        self.vehicle_boxes_t = ts_l / 1e9
        a0, c, v, deform, w = a0[moving], c[moving], v[moving], deform[moving], w[moving]
        R = T_we[:3, :3] @ quat_to_rot(a0[["qw", "qx", "qy", "qz"]].values)
        return Boxes(
            list(a0.track_uuid.values),
            _t(deform, dev, torch.bool),
            _t(c, dev),
            _t(R, dev),
            _t(a0[["length_m", "width_m", "height_m"]].values / 2, dev),
            _t(v, dev),
            ts_l / 1e9,
            _t(w, dev),
            categories=tuple(str(cat) for cat in a0.category.values),
            source_mode="oracle_assisted",
        )

    def moving_boxes(self) -> Boxes | None:
        return self._boxes

    def checkpoint(self) -> dict:
        """O(1) shallow/CoW checkpoint of stateful oracle source fields."""
        return {
            "_sweep_ts": self._sweep_ts,
            "_lidar_w": self._lidar_w,
            "_lidar_v": self._lidar_v,
            "_boxes": self._boxes,
            "_ever_moved": set(self._ever_moved),
            "_first_pos": {k: v.copy() for k, v in self._first_pos.items()},
            "_sweep_hist": deque(self._sweep_hist, maxlen=self._sweep_hist.maxlen),
            "_track_hist": {k: deque(v, maxlen=v.maxlen) for k, v in self._track_hist.items()},
            "_fc": self._fc,
            "_ref": self._ref,
            "cam_gain": {k: v.clone() for k, v in self.cam_gain.items()},
            "cam_gain_eff": (
                {k: v.clone() for k, v in self.cam_gain_eff.items()}
                if hasattr(self, "cam_gain_eff") and self.cam_gain_eff is not None
                else None
            ),
            "started_moving": list(self.started_moving),
            "last_views": self.last_views,
            "last_transient": self.last_transient,
            "last_changed": self.last_changed,
            "last_from_ai": getattr(self, "last_from_ai", None),
            "last_q": getattr(self, "last_q", None),
            "last_fly": getattr(self, "last_fly", None),
            "_st_mask": getattr(self, "_st_mask", None),
            "vehicle_boxes": getattr(self, "vehicle_boxes", None),
            "vehicle_boxes_t": getattr(self, "vehicle_boxes_t", None),
            "ground_off": float(getattr(self, "ground_off", 0.0)),
        }

    def restore(self, ckpt: dict) -> None:
        """Roll back stateful oracle source history after a failed/rejected update."""
        self._sweep_ts = ckpt["_sweep_ts"]
        self._lidar_w = ckpt["_lidar_w"]
        self._lidar_v = ckpt["_lidar_v"]
        self._boxes = ckpt["_boxes"]
        self._ever_moved = set(ckpt["_ever_moved"])
        self._first_pos = {k: v.copy() for k, v in ckpt["_first_pos"].items()}
        self._sweep_hist = deque(ckpt["_sweep_hist"], maxlen=ckpt["_sweep_hist"].maxlen)
        self._track_hist = {k: deque(v, maxlen=v.maxlen) for k, v in ckpt["_track_hist"].items()}
        self._fc = ckpt["_fc"]
        self._ref = ckpt["_ref"]
        self.cam_gain = {k: v.clone() for k, v in ckpt["cam_gain"].items()}
        if ckpt["cam_gain_eff"] is not None:
            self.cam_gain_eff = {k: v.clone() for k, v in ckpt["cam_gain_eff"].items()}
        elif hasattr(self, "cam_gain_eff"):
            self.cam_gain_eff = {}
        self.started_moving = list(ckpt["started_moving"])
        self.last_views = ckpt["last_views"]
        self.last_transient = ckpt["last_transient"]
        self.last_changed = ckpt["last_changed"]
        if ckpt["last_from_ai"] is not None:
            self.last_from_ai = ckpt["last_from_ai"]
        if ckpt["last_q"] is not None:
            self.last_q = ckpt["last_q"]
        if ckpt["last_fly"] is not None:
            self.last_fly = ckpt["last_fly"]
        if ckpt["_st_mask"] is not None:
            self._st_mask = ckpt["_st_mask"]
        if ckpt["vehicle_boxes"] is not None:
            self.vehicle_boxes = ckpt["vehicle_boxes"]
        if ckpt["vehicle_boxes_t"] is not None:
            self.vehicle_boxes_t = ckpt["vehicle_boxes_t"]
        self.ground_off = ckpt["ground_off"]

    # ---- per update: all cameras batched on a padded stride grid ----
    def _densify(
        self,
        D: torch.Tensor,
        rz: torch.Tensor,
        rxy: torch.Tensor,
        cam_h: torch.Tensor,
        sky: torch.Tensor,
    ) -> torch.Tensor:
        """D: C x GH x GW sparse depth (BIG = empty). rz / rxy: world vertical / horizontal extent per unit depth."""
        ch = cam_h.view(-1, 1, 1)

        def gate_v(d0, d1, i0, i1):
            ratio = torch.maximum(d0, d1) / torch.minimum(d0, d1)
            ground = ((ch + d0 * torch.gather(rz, 1, i0)).abs() < 0.35) & (
                (ch + d1 * torch.gather(rz, 1, i1)).abs() < 0.35
            )
            return (ratio < 1.12) | (ground & (ratio < 1.6))

        def gate_ground(d0, d1, i0, i1):
            ratio = torch.maximum(d0, d1) / torch.minimum(d0, d1)
            ground = ((ch + d0 * torch.gather(rz, 1, i0)).abs() < 0.3) & (
                (ch + d1 * torch.gather(rz, 1, i1)).abs() < 0.3
            )
            return ground & (ratio < 2.5)

        def gate_h(d0, d1, i0, i1):
            return torch.maximum(d0, d1) / torch.minimum(d0, d1) < 1.12

        if D.is_cuda and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
            from kineticworld.native.cuda_boxes_ops import cuda_densify_interp4

            cu_d = cuda_densify_interp4(
                D, rz, cam_h, self.max_gap_v, self.max_gap_h, max(3, 12 // self.stride)
            )
            if cu_d is not None:
                D = cu_d
            else:
                D = _interp_along(D, 1, self.max_gap_v, gate_v)
                D = _interp_along(D, 1, self.max_gap_v * 3, gate_ground)
                D = _interp_along(D, 2, self.max_gap_h, gate_h)
                D = _interp_along(D, 1, max(3, 12 // self.stride), gate_h)
        else:
            D = _interp_along(D, 1, self.max_gap_v, gate_v)
            D = _interp_along(D, 1, self.max_gap_v * 3, gate_ground)
            D = _interp_along(D, 2, self.max_gap_h, gate_h)
            D = _interp_along(D, 1, max(3, 12 // self.stride), gate_h)

        C, GH, GW = D.shape
        r = torch.arange(GH, device=D.device).view(1, GH, 1).expand_as(D)
        valid = D < BIG
        top = torch.where(valid, r, torch.full_like(r, GH)).min(dim=1, keepdim=True).values
        tc = top.clamp(max=GH - 1)
        d_top = torch.gather(D, 1, tc)
        d_below = torch.gather(D, 1, (top + 3).clamp(max=GH - 1))

        def lidar_elev(d, rz_, rxy_):
            return torch.rad2deg(
                torch.atan2(ch + d * rz_ - self.lidar_h, (d * rxy_).clamp(min=1e-3))
            )

        e_top = lidar_elev(d_top, torch.gather(rz, 1, tc), torch.gather(rxy, 1, tc))
        wall = (
            (top < GH)
            & (d_below < BIG)
            & ((d_below - d_top).abs() < 0.05 * d_top)
            & (e_top > self.lidar_top_deg - 7)
        )
        e_cell = lidar_elev(d_top.expand_as(D), rz, rxy)
        h_cell = ch + d_top.expand_as(D) * rz
        above = (r < top) & (e_cell > self.lidar_top_deg - 1) & (h_cell < 30.0)
        okc = (~sky | (r >= top)).flip(1).float().cumprod(1).flip(1).bool()
        D = torch.where(above & okc & wall, d_top.expand_as(D), D)
        if self.near_ground_m > 0:
            valid = D < BIG
            bot = torch.where(valid, r, torch.full_like(r, -1)).max(dim=1, keepdim=True).values
            bc = bot.clamp(min=0)
            d_bot = torch.gather(D, 1, bc)
            on_road = (bot >= 0) & ((ch + d_bot * torch.gather(rz, 1, bc)).abs() < 0.3)
            d_plane = -ch / rz.clamp(max=-1e-4)
            fill = (
                (r > bot) & on_road & (rz < -1e-3) & (d_plane < self.near_ground_m) & ~sky & ~valid
            )
            D = torch.where(fill, d_plane, D)
        return D

    def _mover_depth(self, D, lid, dense, ray_w, T_wc, t_img, D_lidar):
        """Dense pixel-level depth on moving objects by per-box AI-depth rescaling against LiDAR hits."""
        b = self._boxes
        C = D.shape[0]
        o = T_wc[:, :3, 3]
        obj = torch.zeros_like(D, dtype=torch.bool)
        best = torch.full_like(D, BIG)
        rw = torch.stack(ray_w, -1)
        for k in range(len(b)):
            for c in range(C):
                ctr = b.c[k] + b.v[k] * t_img[c]
                Rk, hk = b.R[k], b.half[k] + 0.05
                ol = (o[c] - ctr) @ Rk
                dl = rw[c] @ Rk
                inv = 1.0 / torch.where(dl.abs() < 1e-6, torch.full_like(dl, 1e-6), dl)
                t1, t2 = (-hk - ol) * inv, (hk - ol) * inv
                t_in = torch.minimum(t1, t2).amax(-1).clamp(min=0.3)
                t_out = torch.maximum(t1, t2).amin(-1)
                hit = t_out > t_in
                if not bool(hit.any()):
                    continue
                ld = lid[c]
                m = hit & (ld > 0) & (ld > t_in - 0.2) & (ld < t_out + 0.2) & (dense[c] < BIG)
                scale = (
                    (ld[m] / dense[c][m]).median()
                    if int(m.sum()) >= 3
                    else torch.tensor(1.0, device=D.device)
                )
                d = dense[c] * scale
                inside = (
                    hit
                    & (dense[c] < BIG)
                    & (d > t_in - 0.4)
                    & (d < t_out + 0.4)
                    & (D_lidar[c] >= BIG)
                )
                d = torch.minimum(torch.maximum(d, t_in), t_out)
                take = inside & (d < best[c])
                best[c] = torch.where(take, d, best[c])
                obj[c] |= take
        return torch.where(obj, best, D), obj

    def _lap(self, name):
        arb = getattr(self, "_gpu_arbiter", None)
        if name is not None and arb is not None:
            arb.checkpoint(self.dev)
        cb = getattr(self, "prof_cb", None)
        if cb is None:
            return
        import time

        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        if name is not None:
            cb(name, (now - self._lap_t) * 1e3)
        self._lap_t = now

    def _project_lidar(
        self,
        cams,
        sizes,
        GH: int,
        GW: int,
        T_cw: torch.Tensor,
        Ks: torch.Tensor,
        t_img: torch.Tensor,
        lim: torch.Tensor,
    ) -> torch.Tensor:
        dev, s = self.dev, self.stride
        C = len(cams)
        p = self._lidar_w[None] + self._lidar_v[None] * t_img[:, None, None]
        p = torch.einsum("cij,cnj->cni", T_cw[:, :3, :3], p) + T_cw[:, None, :3, 3]
        z = p[..., 2]
        zc = z.clamp(min=1e-3)
        u = (Ks[:, None, 0, 0] * p[..., 0] / zc + Ks[:, None, 0, 2]) / s
        v = (Ks[:, None, 1, 1] * p[..., 1] / zc + Ks[:, None, 1, 2]) / s
        ok = (z > 0.5) & (u >= 0) & (v >= 0) & (u < lim[:, None, 1]) & (v < lim[:, None, 0])
        cidx = torch.arange(C, device=dev)[:, None].expand_as(z)
        cell = (cidx * GH + v.long().clamp(0, GH - 1)) * GW + u.long().clamp(0, GW - 1)
        D = (
            torch.full((C * GH * GW,), BIG, device=dev)
            .scatter_reduce_(0, cell[ok], z[ok], "amin")
            .view(C, GH, GW)
        )
        self._lap("lidar_proj")
        return D

    def prepare_cpu(self, fs: FrameSet) -> None:
        """Read-only CPU pre-preparation (LiDAR/ann fetch + multi-cam resize & ego masks) runnable before GPUArbiter."""
        if getattr(fs, "causal_view", None) is not None:
            causal = fs
        elif self.h is not None and hasattr(self.h, "causal_view"):
            causal = self.h.causal_view(int(fs.tick_ts_ns))
        else:
            causal = self.h
        lid = causal.latest_lidar()
        if lid is None:
            self._cpu_staged = None
            return
        causal.recent_annotations(2)
        causal.ego_pose(lid[0])
        s = self.stride
        cams = list(fs.images)
        C = len(cams)
        sizes = [(fs.images[c].shape[0] // s, fs.images[c].shape[1] // s) for c in cams]
        GH, GW = max(g[0] for g in sizes), max(g[1] for g in sizes)
        col = np.zeros((C, GH, GW, 3), np.uint8)
        ego = np.ones((C, GH, GW), bool)
        ego_soft = np.zeros((C, GH, GW), bool)

        def prep(i):
            c = cams[i]
            gh, gw = sizes[i]
            col[i, :gh, :gw] = cv2.resize(fs.images[c], (gw, gh), interpolation=cv2.INTER_AREA)
            ego[i, :gh, :gw] = self._ego_mask(c, fs.K[c], fs.T_ego_cam[c], gh, gw)
            if self.ego_pad_fill > 0:
                hard = self._ego_mask(c, fs.K[c], fs.T_ego_cam[c], gh, gw, pad=0.3)
                ego_soft[i, :gh, :gw] = ego[i, :gh, :gw] & ~hard
                ego[i, :gh, :gw] = hard

        list(_POOL.map(prep, range(C)))
        self._cpu_staged = (int(fs.tick_ts_ns), tuple(cams), col, ego, ego_soft)

    def _prepare_camera_grids(
        self,
        fs: FrameSet,
        cams: list[str],
        sizes,
        GH: int,
        GW: int,
        T_wc: torch.Tensor,
        Ks: torch.Tensor,
    ):
        dev, s = self.dev, self.stride
        C = len(cams)
        staged = getattr(self, "_cpu_staged", None)
        self._cpu_staged = None
        if staged is not None and staged[0] == int(fs.tick_ts_ns) and staged[1] == tuple(cams):
            _, _, col, ego, ego_soft = staged
        else:
            col = np.zeros((C, GH, GW, 3), np.uint8)
            ego = np.ones((C, GH, GW), bool)
            ego_soft = np.zeros((C, GH, GW), bool)

            def prep(i):
                c = cams[i]
                gh, gw = sizes[i]
                col[i, :gh, :gw] = cv2.resize(fs.images[c], (gw, gh), interpolation=cv2.INTER_AREA)
                ego[i, :gh, :gw] = self._ego_mask(c, fs.K[c], fs.T_ego_cam[c], gh, gw)
                if self.ego_pad_fill > 0:
                    hard = self._ego_mask(c, fs.K[c], fs.T_ego_cam[c], gh, gw, pad=0.3)
                    ego_soft[i, :gh, :gw] = ego[i, :gh, :gw] & ~hard
                    ego[i, :gh, :gw] = hard

            list(_POOL.map(prep, range(C)))
        ego_t = torch.from_numpy(ego).to(dev)
        ego_soft_t = torch.from_numpy(ego_soft).to(dev) if self.ego_pad_fill > 0 else None
        rgb_grid = torch.from_numpy(col).to(dev).float() / 255.0
        bright = rgb_grid.mean(-1)
        sat = rgb_grid.max(-1).values - rgb_grid.min(-1).values
        sky = (bright > 0.5) & (
            (rgb_grid[..., 2] > rgb_grid[..., 0] + 0.04) | ((sat < 0.1) & (bright > 0.72))
        )
        jj = torch.arange(GW, device=dev).float().view(1, 1, GW) + 0.5
        ii = torch.arange(GH, device=dev).float().view(1, GH, 1) + 0.5
        rx = (jj * s - Ks[:, 0, 2].view(C, 1, 1)) / Ks[:, 0, 0].view(C, 1, 1)
        ry = (ii * s - Ks[:, 1, 2].view(C, 1, 1)) / Ks[:, 1, 1].view(C, 1, 1)
        R = T_wc[:, :3, :3]
        ray_w = [
            R[:, k, 0].view(C, 1, 1) * rx + R[:, k, 1].view(C, 1, 1) * ry + R[:, k, 2].view(C, 1, 1)
            for k in range(3)
        ]
        rz = ray_w[2]
        rxy = torch.sqrt(ray_w[0] ** 2 + ray_w[1] ** 2)
        ego_z = float(fs.T_world_ego_at_tick[2, 3])
        cam_h = T_wc[:, 2, 3] - ego_z
        return rgb_grid, sky, ego_t, ego_soft_t, ray_w, rz, rxy, cam_h

    def _fuse_and_densify_depth(
        self,
        D: torch.Tensor,
        rgb_grid: torch.Tensor,
        sky: torch.Tensor,
        ray_w,
        rz: torch.Tensor,
        rxy: torch.Tensor,
        cam_h: torch.Tensor,
        T_wc: torch.Tensor,
        t_img: torch.Tensor,
        sizes,
    ):
        C = D.shape[0]
        if self.fusion is not None:
            lid = torch.where(D < BIG, D, torch.zeros_like(D))
            dense = torch.zeros_like(D)
            for portrait in (False, True):
                idx = [i for i in range(C) if (sizes[i][0] > sizes[i][1]) == portrait]
                if not idx:
                    continue
                gh, gw = sizes[idx[0]]
                imgs = rgb_grid[idx, :gh, :gw].permute(0, 3, 1, 2)
                from kineticworld.runtime.system.thermal import ensure_headroom

                ensure_headroom(20.0)
                disp = self.fusion.relative_disparity(imgs)
                if self.sky_from_depth:
                    q98 = torch.quantile(disp.flatten(1)[:, ::16].float(), 0.98, dim=1).view(
                        -1, 1, 1
                    )
                    sky[idx, :gh, :gw] = sky[idx, :gh, :gw] & ~(disp > 0.04 * q98)
                dense[idx, :gh, :gw] = self.fusion.fuse(disp, lid[idx, :gh, :gw])
            self._lap("colour_depth_ai")
            dense = torch.where(dense > 0, dense, torch.full_like(D, BIG))
            dmax = F.max_pool2d(dense[:, None], 3, 1, 1)[:, 0]
            dmin = -F.max_pool2d(-dense[:, None], 3, 1, 1)[:, 0]
            dense = torch.where(dmax <= dmin * 1.08, dense, torch.full_like(D, BIG))
            D_lidar = self._densify(D, rz, rxy, cam_h, sky)
            from_ai = (D_lidar >= BIG) & (dense < BIG)
            D = torch.where(D_lidar < BIG, D_lidar, dense)
            if self.halo_filter:
                thin = (D_lidar < BIG) & (lid <= 0) & (dense < D_lidar * 0.85)
                D = torch.where(thin, dense, D)
                from_ai = from_ai | thin
            self._lap("densify")
            if self.dense_movers and len(self._boxes):
                D, obj_dense = self._mover_depth(D, lid, dense, ray_w, T_wc, t_img, D_lidar)
                from_ai = from_ai & ~obj_dense
        else:
            D = self._densify(D, rz, rxy, cam_h, sky)
            from_ai = torch.zeros_like(D, dtype=torch.bool)
        if self.halo_filter:
            inv = torch.where(D < BIG, 1.0 / D.clamp(min=1e-3), torch.zeros_like(D))
            halo = torch.zeros_like(D, dtype=torch.bool)
            for k in (1, 2):
                for dim in (1, 2):
                    a_ = torch.roll(inv, k, dim)
                    b_ = torch.roll(inv, -k, dim)
                    halo |= (a_ > 0) & (b_ > 0) & (inv > 0) & ((a_ + b_ - 2 * inv) > 0.12 * inv)
            D = torch.where(halo, torch.full_like(D, BIG), D)
        self._lap("mover_halo")
        return D, sky, from_ai

    def _fit_glass_planes(
        self,
        D: torch.Tensor,
        sky: torch.Tensor,
        ego: np.ndarray,
        cam_h: torch.Tensor,
        rz: torch.Tensor,
    ):
        if self.glass_planes <= 0:
            return D, sky
        dev = self.dev
        C = D.shape[0]
        ds, kw = 4, 31
        have = (D < BIG) & ~sky
        inv_ = torch.where(have, 1.0 / D.clamp(min=1e-3), torch.zeros_like(D))
        GH_, GW_ = D.shape[1:]
        gcache = getattr(self, "_glass_xy_cache", None)
        if gcache is None or gcache[0] != (GH_, GW_, str(dev)):
            yy_, xx_ = torch.meshgrid(
                torch.arange(GH_, device=dev) / GW_,
                torch.arange(GW_, device=dev) / GW_,
                indexing="ij",
            )
            basis = torch.stack(
                [torch.ones_like(xx_), xx_, yy_, xx_ * xx_, xx_ * yy_, yy_ * yy_], 0
            )[
                None
            ]  # 1 x 6 x GH x GW
            self._glass_xy_cache = ((GH_, GW_, str(dev)), xx_, yy_, basis)
        else:
            _, xx_, yy_, basis = gcache
        rhs_basis = torch.stack([inv_, inv_ * xx_, inv_ * yy_], 1)  # C x 3 x GH x GW
        eye3 = 1e-9 * torch.eye(3, device=dev)

        def fit(wt):
            # Pack all 9 moment terms into one tensor so downsampling + separable 31x31 box filter run in 3 pool calls instead of 14.
            feats = torch.cat([basis.expand(C, -1, -1, -1), rhs_basis], 1) * wt[:, None]
            p4 = F.avg_pool2d(feats, ds)
            pv = F.avg_pool2d(p4, (kw, 1), 1, (kw // 2, 0), count_include_pad=True)
            pm = F.avg_pool2d(pv, (1, kw), 1, (0, kw // 2), count_include_pad=True).permute(
                0, 2, 3, 1
            )  # C x h4 x w4 x 9
            m1, mx, my, mxx, mxy, myy, r0, r1, r2 = pm.unbind(-1)
            A = (
                torch.stack(
                    [
                        torch.stack([m1, mx, my], -1),
                        torch.stack([mx, mxx, mxy], -1),
                        torch.stack([my, mxy, myy], -1),
                    ],
                    -2,
                )
                + eye3
            )
            rhs = torch.stack([r0, r1, r2], -1)
            co = torch.linalg.solve(A.double(), rhs.double()[..., None])[..., 0].float()
            co = F.interpolate(
                co.permute(0, 3, 1, 2), size=(GH_, GW_), mode="bilinear", align_corners=False
            )
            sup = F.interpolate(m1[:, None], size=(GH_, GW_), mode="bilinear", align_corners=False)[
                :, 0
            ]
            return co[:, 0] + co[:, 1] * xx_ + co[:, 2] * yy_, sup

        p1, _ = fit(have.float())
        inl = have & ((inv_ - p1).abs() < 0.08 * p1.abs())
        p2, sup = fit(inl.float())
        ok_p = (sup > self.glass_planes) & (p2 > 1.0 / self.max_range)
        Dp = 1.0 / p2.clamp(min=1e-3)
        behind = have & (inv_ < p2 * 0.94) & (D - Dp > 0.3)
        has_wall_above = inl.int().cumsum(dim=1) > 0
        ego_t = ego if torch.is_tensor(ego) else torch.from_numpy(ego).to(dev)
        snap = (
            ok_p
            & (behind | (D >= BIG) | (sky & has_wall_above))
            & (cam_h.view(C, 1, 1) + Dp * rz > 0.5)
            & ~ego_t
        )
        D = torch.where(snap, Dp, D)
        sky = sky & ~snap
        self._lap("glass_planes")
        return D, sky

    def _compute_edge_fly_mask(self, D: torch.Tensor, Dg: torch.Tensor) -> torch.Tensor:
        thr = self.edge_filter * Dg + 0.05
        val = D < BIG

        def mixed(dim):
            sh = lambda x, k: torch.roll(x, k, dim)  # noqa: E731
            d1, d2 = Dg - sh(Dg, 1), sh(Dg, -1) - Dg
            o1, o2 = (sh(Dg, 1) - sh(Dg, 2)).abs(), (sh(Dg, -2) - sh(Dg, -1)).abs()
            ok = val & sh(val, 1) & sh(val, -1) & sh(val, 2) & sh(val, -2)
            steep = ok & (d1 * d2 > 0) & (d1.abs() > thr) & (d2.abs() > thr)
            core = steep & (torch.minimum(o1, o2) < torch.minimum(d1.abs(), d2.abs()) / 3)
            grow = F.max_pool2d(core[:, None].float(), 3, 1, 1)[:, 0] > 0
            return steep & grow

        return mixed(2) | mixed(1)

    def _label_and_filter_points(
        self,
        fs: FrameSet,
        pw: torch.Tensor,
        D: torch.Tensor,
        Ks: torch.Tensor,
        T_wc: torch.Tensor,
        T_cw: torch.Tensor,
        rgb_grid: torch.Tensor,
        sky: torch.Tensor,
        cam_h: torch.Tensor,
        rz: torch.Tensor,
        ci: torch.Tensor,
        gi: torch.Tensor,
        gj: torch.Tensor,
        t_img: torch.Tensor,
        from_ai: torch.Tensor,
        radius: torch.Tensor,
    ):
        dev, s = self.dev, self.stride
        t_abs = self._sweep_ts / 1e9 + t_img[ci].double()
        if len(self._boxes):
            rng_cam = (pw - T_wc[ci, :3, 3]).norm(dim=1)
            sh_m = self.shadow_margin + self.range_margin * rng_cam
            so_m = (
                (self.mover_soft_zone + self.range_margin * rng_cam)
                if self.mover_soft_zone > 0
                else None
            )
            box, in_shadow, in_soft = self._boxes.label_zones(
                pw, t_abs, body_margin=0.15, shadow_margin=sh_m, soft_margin=so_m
            )
            if self.occlusion_test:
                occl = self._behind_mover(
                    T_wc[ci, :3, 3], pw, t_abs, range_margin=self.range_margin
                )
                box = torch.where((box == -1) & occl, torch.full_like(box, -2), box)
            box = torch.where((box < 0) & in_shadow, torch.full_like(box, -2), box)
            if in_soft is not None:
                soft = in_soft & (box == -1)
                radius = torch.where(soft, radius * 4.0, radius)
                self.last_q = torch.where(soft, self.last_q * 4.0, self.last_q)
        else:
            box = torch.full((pw.shape[0],), -1, dtype=torch.long, device=dev)
        self._lap("labels_zone")
        self.last_from_ai = from_ai[ci, gi, gj]
        self.last_changed = None
        if self.change_detect and self.map_ref is not None and len(self.map_ref.static):
            from kineticworld.reconstruction.gaussian.change_detect import (
                changed_mask,
                grow_region,
                map_depth,
                map_points_near,
            )

            ego_xyz = torch.tensor(fs.T_world_ego_at_tick[:3, 3], dtype=torch.float32, device=dev)
            mxyz = map_points_near(self.map_ref, ego_xyz, radius=self.change_radius_m)
            Kg = Ks / s * torch.tensor([1, 1, s], device=dev).view(1, 3, 1)
            chg = []
            for i in range(D.shape[0]):
                Di = torch.where(D[i] < BIG, D[i], torch.zeros_like(D[i]))
                seed = changed_mask(Di, map_depth(mxyz, T_cw[i], Kg[i], D.shape[1], D.shape[2]))
                hgt = cam_h[i] + Di * rz[i]
                body = (hgt > 0.2) & (hgt < 4.5) & ~sky[i]
                chg.append(grow_region(seed & body, Di, allow=body))
            chg = torch.stack(chg)
            self.last_changed = chg
            dbg = os.environ.get("RV_DBG_CHANGE")
            if dbg and fs.tick_idx % 20 == 0:
                tiles = []
                for i in range(chg.shape[0]):
                    im = (rgb_grid[i].cpu().numpy() * 255).astype("uint8")[..., ::-1].copy()
                    m = chg[i].cpu().numpy()
                    im[m] = (0.4 * im[m] + 0.6 * np.array([40, 40, 255])).astype("uint8")
                    tiles.append(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))))
                hmax = max(t.shape[0] for t in tiles)
                tiles = [np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
                os.makedirs(dbg, exist_ok=True)
                cv2.imwrite(f"{dbg}/chg_{fs.tick_idx:05d}.jpg", np.hstack(tiles))
            box = torch.where((box == -1) & chg[ci, gi, gj], torch.full_like(box, -3), box)
            box = self._promote_static(pw, box)
        self._lap("change_detect")
        if len(self._boxes) and bool(from_ai.any()):
            ai_all = from_ai[ci, gi, gj]
            box = torch.where(ai_all & (box >= 0), torch.full_like(box, -2), box)
            ai = ai_all & (box == -1)
            if bool(ai.any()):
                _, z2_sh, _ = self._boxes.label_zones(
                    pw[ai], t_abs[ai], body_margin=2.0, shadow_margin=2.0
                )
                b_ai = box[ai]
                box[ai] = torch.where(z2_sh, torch.full_like(b_ai, -2), b_ai)
        return box, radius, t_abs

    def _dump_label_debug(
        self,
        fs: FrameSet,
        D: torch.Tensor,
        box: torch.Tensor,
        ci: torch.Tensor,
        gi: torch.Tensor,
        gj: torch.Tensor,
        rgb_grid: torch.Tensor,
    ) -> None:
        dbg_l = os.environ.get("RV_DBG_LABEL")
        if not (dbg_l and fs.tick_idx % 20 == 0):
            return
        tiles = []
        lab = torch.full(D.shape, -9, dtype=torch.long, device=self.dev)
        lab[ci, gi, gj] = box
        for i in range(D.shape[0]):
            im = (rgb_grid[i].cpu().numpy() * 255).astype("uint8")[..., ::-1].copy()
            l_ = lab[i].cpu().numpy()
            for v_, col_ in ((-2, (40, 40, 255)), (-3, (40, 255, 40)), (-9, (0, 0, 0))):
                m = l_ == v_
                im[m] = (0.4 * im[m] + 0.6 * np.array(col_)).astype("uint8")
            m = l_ >= 0
            im[m] = (0.4 * im[m] + 0.6 * np.array((255, 80, 40))).astype("uint8")
            tiles.append(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))))
        hmax = max(t_.shape[0] for t_ in tiles)
        tiles = [np.pad(t_, ((0, hmax - t_.shape[0]), (0, 0), (0, 0))) for t_ in tiles]
        os.makedirs(dbg_l, exist_ok=True)
        cv2.imwrite(f"{dbg_l}/lab_{fs.tick_idx:05d}.jpg", np.hstack(tiles))

    def _store_last_views(
        self,
        D: torch.Tensor,
        ego: np.ndarray,
        T_cw: torch.Tensor,
        Ks: torch.Tensor,
        sky: torch.Tensor,
        t_img: torch.Tensor,
        cams: list[str],
        rgb_grid: torch.Tensor,
        box: torch.Tensor,
        ci: torch.Tensor,
        gi: torch.Tensor,
        gj: torch.Tensor,
    ) -> None:
        dev, s = self.dev, self.stride
        ego_t = ego if torch.is_tensor(ego) else torch.from_numpy(ego).to(dev)
        valid_obs = (D < self.max_range) & ~ego_t
        self.last_views = {
            "D": torch.where(valid_obs, D, torch.zeros_like(D)),
            "T_cw": T_cw,
            "K": Ks / s * torch.tensor([1, 1, s], device=dev).view(1, 3, 1),
            "sky": sky,
            "t_cam": self._sweep_ts / 1e9 + t_img.double(),
        }
        if self.keep_view_colors:
            G = (
                torch.stack(
                    [
                        getattr(self, "cam_gain_eff", self.cam_gain).get(
                            c, torch.ones(3, device=dev)
                        )
                        for c in cams
                    ]
                )
                if self.harmonize
                else torch.ones(len(cams), 3, device=dev)
            )
            mov = torch.zeros_like(D, dtype=torch.bool)
            nb = box != -1
            mov[ci[nb], gi[nb], gj[nb]] = True
            mov = F.max_pool2d(mov.float()[:, None], 5, 1, 2)[:, 0] > 0
            self.last_views["rgb"] = (rgb_grid * G[:, None, None, :]).clamp(0, 1)
            self.last_views["mov"] = mov
        self._lap("ai_margin_views")

    def _camera_gaussians(self, fs: FrameSet):
        dev, s = self.dev, self.stride
        self._lap(None)
        cams = list(fs.images)
        C = len(cams)
        sizes = [(fs.images[c].shape[0] // s, fs.images[c].shape[1] // s) for c in cams]
        GH, GW = max(g[0] for g in sizes), max(g[1] for g in sizes)
        T_wc_np = np.stack([fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c] for c in cams])
        T_cw = _t(np.linalg.inv(T_wc_np), dev)
        T_wc = _t(T_wc_np, dev)
        Ks = _t(np.stack([fs.K[c] for c in cams]), dev)
        t_img = _t([fs.image_ts_ns[c] / 1e9 - self._sweep_ts / 1e9 for c in cams], dev)
        lim = _t(sizes, dev, torch.long)

        D = self._project_lidar(cams, sizes, GH, GW, T_cw, Ks, t_img, lim)
        rgb_grid, sky, ego, ego_soft, ray_w, rz, rxy, cam_h = self._prepare_camera_grids(
            fs, cams, sizes, GH, GW, T_wc, Ks
        )
        D, sky, from_ai = self._fuse_and_densify_depth(
            D, rgb_grid, sky, ray_w, rz, rxy, cam_h, T_wc, t_img, sizes
        )
        D, sky = self._fit_glass_planes(D, sky, ego, cam_h, rz)

        valid = (D < self.max_range) & ~ego
        valid = valid & ~(sky & (cam_h.view(C, 1, 1) + D * rz > 2.5))
        if self.sky_thin_filter:
            frac_ = F.avg_pool2d(sky.float()[:, None], 9, 1, 4)[:, 0]
            valid = valid & ~((~sky) & (frac_ > 0.6) & (cam_h.view(C, 1, 1) + D * rz > 4.0))

        ci, gi, gj = torch.nonzero(valid, as_tuple=True)
        zz = D[ci, gi, gj]
        K = Ks[ci]
        x = ((gj.float() + 0.5) * s - K[:, 0, 2]) / K[:, 0, 0] * zz
        y = ((gi.float() + 0.5) * s - K[:, 1, 2]) / K[:, 1, 1] * zz
        pw = (
            torch.einsum("nij,nj->ni", T_wc[ci, :3, :3], torch.stack([x, y, zz], 1))
            + T_wc[ci, :3, 3]
        )
        rgb = rgb_grid[ci, gi, gj]
        if self.harmonize:
            rgb = self._harmonize(
                pw,
                rgb,
                ci,
                cams,
                float(fs.T_world_ego_at_tick[2, 3]) - getattr(self, "ground_off", 0.0),
                fs.tick_ts_ns / 1e9,
            )
        radius = zz * s / K[:, 0, 0] * 0.7
        if self.ego_pad_fill > 0 and ego_soft is not None:
            radius = torch.where(ego_soft[ci, gi, gj], radius * self.ego_pad_fill, radius)

        Dg = torch.where(D < BIG, D, torch.zeros_like(D))
        gx = torch.zeros_like(Dg)
        gy = torch.zeros_like(Dg)
        gx[:, :, 1:-1] = (Dg[:, :, 2:] - Dg[:, :, :-2]).abs() / 2
        gy[:, 1:-1] = (Dg[:, 2:] - Dg[:, :-2]).abs() / 2
        pix = (Dg * s / Ks[:, 0, 0].view(C, 1, 1)).clamp(min=1e-4)
        stretch = torch.sqrt(1 + (torch.maximum(gx, gy) / pix) ** 2).clamp(max=20.0)
        self.last_q = radius * stretch[ci, gi, gj]
        self.last_fly = (
            self._compute_edge_fly_mask(D, Dg)[ci, gi, gj] if self.edge_filter > 0 else None
        )
        if self.debug_color_by_camera:
            palette = torch.tensor(
                [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
                device=dev,
            )
            rgb = palette[ci].float()
        self._lap("points_harmonize")

        box, radius, t_abs = self._label_and_filter_points(
            fs, pw, D, Ks, T_wc, T_cw, rgb_grid, sky, cam_h, rz, ci, gi, gj, t_img, from_ai, radius
        )
        self._dump_label_debug(fs, D, box, ci, gi, gj, rgb_grid)
        self._store_last_views(D, ego, T_cw, Ks, sky, t_img, cams, rgb_grid, box, ci, gi, gj)
        return pw, rgb, radius, box, t_abs

    def update(self, fs: FrameSet):
        """Returns (static Gaussians, dynamic observations, boxes, t_ref) or None before the first sweep."""
        if getattr(fs, "causal_view", None) is not None:
            causal = fs
        elif self.h is not None and hasattr(self.h, "causal_view"):
            causal = self.h.causal_view(int(fs.tick_ts_ns))
        else:
            causal = self.h
        lid = causal.latest_lidar()
        if lid is None:
            return None
        if lid[0] != self._sweep_ts:
            self._prepare_sweep(lid[0], lid[1], causal)
        pw, rgb, radius, box, t_obs = self._camera_gaussians(fs)
        st, dy = box == -1, box >= 0
        if getattr(self, "last_fly", None) is not None and self.last_fly.shape[0] == box.shape[0]:
            st = st & ~self.last_fly
            if self.edge_filter_movers:
                dy = dy & ~self.last_fly
        self._st_mask = st
        gen = box == -3
        self.last_transient = Gaussians(pw[gen], rgb[gen], radius[gen]) if bool(gen.any()) else None
        st_idx = torch.nonzero(st, as_tuple=False).squeeze(1)
        dy_idx = torch.nonzero(dy, as_tuple=False).squeeze(1)
        q = getattr(self, "last_q", None)
        static = Gaussians(
            pw[st_idx],
            rgb[st_idx],
            radius[st_idx],
            q=q[st_idx] if q is not None and q.shape[0] == pw.shape[0] else None,
        )
        if self.far_consensus_m > 0 and bool((far_ := self._far_ai(static, fs)).any()):
            static = self._far_consensus(static, far_, fs)
        elif self.far_ai_drop_m > 0:
            ego_xy = torch.tensor(
                fs.T_world_ego_at_tick[:2, 3], dtype=torch.float32, device=pw.device
            )
            kf = ~(
                ((static.xyz[:, :2] - ego_xy).norm(dim=1) > self.far_ai_drop_m)
                & self.last_from_ai[st_idx]
            )
            static = Gaussians(
                static.xyz[kf],
                static.rgb[kf],
                static.radius[kf],
                q=static.q[kf] if static.q is not None else None,
            )
        elif self.far_live_m > 0:
            ego_xy = torch.tensor(
                fs.T_world_ego_at_tick[:2, 3], dtype=torch.float32, device=pw.device
            )
            static.far = (
                (static.xyz[:, :2] - ego_xy).norm(dim=1) > self.far_live_m
            ) & self.last_from_ai[st_idx]
        dyn_obs = (pw[dy_idx], rgb[dy_idx], radius[dy_idx], box[dy_idx], t_obs[dy_idx])
        return static, dyn_obs, self._boxes, fs.tick_ts_ns / 1e9


LidarOracleSource._harmonize = _harmonize_impl
LidarOracleSource._far_ai = _far_ai
LidarOracleSource._far_consensus = _far_consensus
LidarOracleSource._promote_static = _promote_static_impl
LidarOracleSource._behind_mover = _behind_mover_impl

__all__ = [
    "BIG",
    "Boxes",
    "DEFORMABLE",
    "DYNAMIC_CATEGORIES",
    "LidarOracleSource",
    "_POOL",
    "_behind_mover_impl",
    "_far_ai",
    "_far_consensus",
    "_harmonize_impl",
    "_interp_along",
    "_promote_static_impl",
    "_t",
    "inside_any_box",
]
