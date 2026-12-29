"""360-degree vehicle completion: a car-body template per vehicle box, only where the car was never observed.

Cars next to / behind the ego car are usually seen from one side or from above only, so the map holds a partial
shell that renders as a blob from the chase camera. Here every car-like box (parked or moving) gets a body template
(the procedural car shape, scaled to the box), tinted with the car's observed paint colour, and only the template
points with no observed Gaussian nearby are added ("predicted" part, kept separate from real observations, which
always win). Later the generator (AVM-style) replaces the template colours with generated appearance.
"""

from __future__ import annotations

import os

import numpy as np
import torch


from reality_view.mapping.stream_map import Gaussians

CAR_LIKE = {"REGULAR_VEHICLE", "LARGE_VEHICLE"}
_TEMPLATE: dict = {}


def _unit_template(dev: torch.device, voxel: float = 0.03):
    """Car surface in a unit box frame (centre 0, half extents 1) + shading per point: paint ~1 (lit from above),
    glass / trim / tyres dark, rims grey, lights. Built from the detailed crossover body (ego_car_pbr).
    """
    key = (str(dev), voxel)
    if key not in _TEMPLATE:
        from reality_view.rendering.composition import ego_car_pbr as pb

        car = pb.build(voxel=voxel)
        keep = car["mat"] != pb.SHADOW
        xyz, n, mat = car["xyz"][keep], car["n"][keep], car["mat"][keep]
        lo = np.array([xyz[:, 0].min(), xyz[:, 1].min(), 0.0])
        hi = np.array([xyz[:, 0].max(), xyz[:, 1].max(), xyz[:, 2].max()])
        unit = ((xyz - (lo + hi) / 2) / ((hi - lo) / 2)).astype(np.float32)
        lit = (0.72 + 0.28 * n[:, 2:3]).astype(np.float32)  # sky light from above
        f = {
            pb.PAINT: 1.0,
            pb.GLASS: 0.16,
            pb.TRIM: 0.12,
            pb.TYRE: 0.08,
            pb.RIM: 0.55,
            pb.TAIL: 0.5,
            pb.HEAD: 1.3,
        }
        shade = np.array([f[int(m)] for m in mat], np.float32)[:, None] * lit
        roof = (mat == pb.GLASS) & (
            n[:, 2] > 0.85
        )  # the template's glass roof panel (most cars have a painted roof)
        _TEMPLATE[key] = (
            torch.from_numpy(unit).to(dev),
            torch.from_numpy(np.clip(shade, 0.05, 1.3)).to(dev),
            torch.from_numpy(roof).to(dev),
            torch.from_numpy(lit).to(dev),
        )
    return _TEMPLATE[key]


def _box_template(dev: torch.device, n: int = 200):
    """W68: long vehicles (buses, trucks): a rounded box surface in the unit frame (sides, roof, ends, no floor),
    dark lower band (wheels / underbody) and a dark window band on the sides; paint elsewhere."""
    key = ("box", str(dev), n)
    if key not in _TEMPLATE:
        g = torch.linspace(-1, 1, n, device=dev)
        a, b = torch.meshgrid(g, g, indexing="ij")
        faces = []
        for axis in range(3):
            for sgn in (-1.0, 1.0):
                if axis == 2 and sgn < 0:
                    continue  # no floor
                cols = [a, b]
                pt = [None, None, None]
                others = [k for k in range(3) if k != axis]
                pt[axis] = torch.full_like(a, sgn)
                pt[others[0]], pt[others[1]] = cols
                faces.append(torch.stack(pt, -1).reshape(-1, 3))
        unit = torch.cat(faces)
        z = unit[:, 2]
        side = unit[:, 1].abs() > 0.999
        shade = torch.full((unit.shape[0], 1), 0.95, device=dev)
        shade[z < -0.55] = 0.12  # wheels / underbody
        shade[side & (z > 0.05) & (z < 0.6)] = 0.22  # window band
        shade[unit[:, 2] > 0.999] = 1.05  # roof, lit from above
        _TEMPLATE[key] = (unit, shade)
    return _TEMPLATE[key]


class VehicleCompletion:
    _BEV_OFF = 1 << 20
    _CHUNK_TPL = 32768

    def __init__(self, device: torch.device, observed_m: float = 0.08):
        self.dev, self.obs_m = device, observed_m
        self.underlay = False
        self.true_colours = (
            False  # r17: underlay takes the colour of the real points next to it (blocky: rejected)
        )
        self.paint_roof = False  # r18
        self.long_moving = False  # r22: MOVING vans / trucks / buses get a plain body just inside their box (no see-through)
        self.long_body = False
        # W74 stand-in: a MOVING car is drawn as one clean body (template at box size, one steady paint colour per
        # track) and its scanned points are not drawn at all. The scanned shell of a moving car is rebuilt from the
        # last fraction of a second of noisy points every frame: fuzzy outline, different shape each frame (flicker).
        self.standin, self.standin_speed = False, 1.0
        self.live_texture = False
        self._si_tracks: set = set()
        self._si_col: dict = {}
        self.si_boxes = None  # (c, R, half, v) of the stand-in cars at t_ref, for the renderer to drop their points
        self.parts = Gaussians(
            torch.zeros(0, 3, device=device),
            torch.zeros(0, 3, device=device),
            torch.zeros(0, device=device),
        )
        self.vel = torch.zeros(0, 3, device=device)
        self.t_ref = 0.0
        self._hash_mul = torch.tensor([1 << 20, 1 << 10, 1], dtype=torch.long, device=device)
        self._nbr_offs = torch.tensor(
            [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
            dtype=torch.float32,
            device=device,
        )
        self._box_scale = torch.tensor([0.97, 0.9, 0.9], dtype=torch.float32, device=device)
        self._default_col = torch.tensor([0.45, 0.45, 0.47], dtype=torch.float32, device=device)

    def _voxel_keys(self, pts: torch.Tensor, cell: float) -> torch.Tensor:
        return ((torch.floor(pts / cell).long() + 512) * self._hash_mul).sum(1)

    def checkpoint(self) -> tuple:
        return (
            set(self._si_tracks),
            {k: v.clone() if torch.is_tensor(v) else v for k, v in self._si_col.items()},
            self.si_boxes,
            self.parts,
            self.vel,
            float(self.t_ref),
        )

    def restore(self, ckpt: tuple) -> None:
        si_tracks, si_col, si_boxes, parts, vel, t_ref = ckpt
        self._si_tracks = set(si_tracks)
        self._si_col = {k: v.clone() if torch.is_tensor(v) else v for k, v in si_col.items()}
        self.si_boxes = si_boxes
        self.parts = parts
        self.vel = vel
        self.t_ref = float(t_ref)

    @torch.no_grad()
    def update(self, boxes, observed: Gaussians, t_ref: float, views: dict | None = None) -> None:
        """boxes: dict with c (B,3), R (B,3,3 box->world), half (B,3), v (B,3) world, at t_ref; observed: all map
        Gaussians (static + objects at t_ref)."""
        dev = self.dev
        if boxes is None or len(boxes["c"]) == 0:
            self.parts = Gaussians(
                torch.zeros(0, 3, device=dev),
                torch.zeros(0, 3, device=dev),
                torch.zeros(0, device=dev),
            )
            self.vel = torch.zeros(0, 3, device=dev)
            self.si_boxes = None
            self.t_ref = t_ref
            return
        unit, shade, roof_m, lit_m = _unit_template(dev)
        if self.paint_roof:  # r18: painted roof instead of the template's black glass roof
            shade = torch.where(roof_m[:, None], lit_m, shade)
        out_xyz, out_rgb, out_v, out_r = [], [], [], []
        si = []
        uu = boxes.get("uuid") or [None] * len(boxes["c"])

        # Copy box scalars once to CPU to eliminate per-box/per-column GPU->CPU syncs.
        c_cpu = boxes["c"].detach().cpu().numpy()
        half_cpu = boxes["half"].detach().cpu().numpy()
        v_cpu = boxes["v"].detach().cpu().numpy()
        rad_cpu = np.linalg.norm(half_cpu[:, :2] * 1.15 + 0.1, axis=1)
        v_norm_cpu = np.linalg.norm(v_cpu, axis=1)

        # Vectorized AABB + single-pass box assignment + batched 64-bit voxel lookup across all active vehicles.
        c_t = boxes["c"]
        R_t = boxes["R"]
        half_t = boxes["half"]
        v_t = boxes["v"]
        B = len(c_cpu)

        active_meta = []
        act_indices = []
        for bi in range(B):
            long_v = bool(half_cpu[bi, 0] > 3.25)
            long_mv = long_v and self.long_moving and bool(v_norm_cpu[bi] > 1.0)
            act = not (long_v and not (self.long_body or long_mv))
            active_meta.append((long_v, long_mv, act))
            if act:
                act_indices.append(bi)

        p_all = observed.xyz
        if p_all.shape[0] > 0 and act_indices:
            c_act = c_cpu[act_indices]
            r_act = rad_cpu[act_indices] + 0.15
            hz_act = half_cpu[act_indices, 2] * 1.15 + 0.15
            x0_a, x1_a = float((c_act[:, 0] - r_act).min()), float((c_act[:, 0] + r_act).max())
            y0_a, y1_a = float((c_act[:, 1] - r_act).min()), float((c_act[:, 1] + r_act).max())
            z0_a, z1_a = float((c_act[:, 2] - hz_act).min()), float((c_act[:, 2] + hz_act).max())
            box_mask = (
                (p_all[:, 0] >= x0_a)
                & (p_all[:, 0] <= x1_a)
                & (p_all[:, 1] >= y0_a)
                & (p_all[:, 1] <= y1_a)
                & (p_all[:, 2] >= z0_a)
                & (p_all[:, 2] <= z1_a)
            )
            p_cand = p_all[box_mask]
            rgb_cand = observed.rgb[box_mask]
        else:
            p_cand = p_all[:0]
            rgb_cand = observed.rgb[:0]

        if p_cand.shape[0] > 0 and act_indices:
            act_t = torch.tensor(act_indices, dtype=torch.long, device=dev)
            c_a = c_t[act_t]
            d_edge = torch.cdist(p_cand[:, :2], c_a[:, :2]) - half_t[act_t, :2].norm(dim=1)[None]
            k_top = min(2, len(act_indices))
            cand_k = d_edge.topk(k_top, largest=False).indices
            best_b = torch.full((p_cand.shape[0],), -1, dtype=torch.long, device=dev)
            best_q = torch.zeros_like(p_cand)
            h_lim = half_t * 1.15 + 0.1
            for kk in range(k_top):
                bi_k = act_t[cand_k[:, kk]]
                loc_k = torch.einsum("nji,nj->ni", R_t[bi_k], p_cand - c_t[bi_k])
                ins_k = (loc_k.abs() <= h_lim[bi_k]).all(1) & (best_b < 0)
                best_b = torch.where(ins_k, bi_k, best_b)
                best_q = torch.where(ins_k[:, None], loc_k, best_q)
            valid_q = best_b >= 0
            q_all = best_q[valid_q]
            paint_all = rgb_cand[valid_q]
            bi_all = best_b[valid_q]
            if q_all.shape[0] > 0:
                ord_b = torch.argsort(bi_all)
                q_all = q_all[ord_b]
                paint_all = paint_all[ord_b]
                bi_all = bi_all[ord_b]
                b_cnts = torch.bincount(bi_all, minlength=B)
                b_offs = torch.zeros(B + 1, dtype=torch.long, device=dev)
                b_offs[1:] = torch.cumsum(b_cnts, 0)
                b_cnts_cpu = b_cnts.cpu().numpy()
                b_offs_cpu = b_offs.cpu().numpy()
            else:
                b_cnts_cpu = np.zeros(B, dtype=np.int64)
                b_offs_cpu = np.zeros(B + 1, dtype=np.int64)
        else:
            q_all = p_cand[:0]
            paint_all = rgb_cand[:0]
            bi_all = torch.zeros(0, dtype=torch.long, device=dev)
            b_cnts_cpu = np.zeros(B, dtype=np.int64)
            b_offs_cpu = np.zeros(B + 1, dtype=np.int64)

        # Single batched 64-bit voxel hash for ALL >=30-pt boxes (eliminates B per-car torch.unique/searchsorted loops).
        cell = self.obs_m
        std_obs_bis = [
            bi for bi in act_indices if not active_meta[bi][0] and int(b_cnts_cpu[bi]) >= 30
        ]
        seen_batch: dict[int, torch.Tensor] = {}
        local_batch: dict[int, torch.Tensor] = {}
        col_batch: dict[int, torch.Tensor] = {}
        if std_obs_bis:

            def _key64(pts3: torch.Tensor, b_ids: torch.Tensor) -> torch.Tensor:
                ijk = (torch.floor(pts3 / cell).long() + 512).clamp(1, 1022)
                return (b_ids.long() << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]

            sel_mask = torch.zeros(B, dtype=torch.bool, device=dev)
            sel_mask[torch.tensor(std_obs_bis, dtype=torch.long, device=dev)] = True
            keep_pt = sel_mask[bi_all]
            q_std = q_all[keep_pt]
            p_std = paint_all[keep_pt]
            bi_std = bi_all[keep_pt]
            k_obs_raw = _key64(q_std, bi_std)
            ks_all, inv_all = torch.unique(k_obs_raw, return_inverse=True)
            need_local_all = self.true_colours and self.underlay
            if need_local_all:
                c_sum_all = torch.zeros(ks_all.numel(), 3, device=dev).index_add_(0, inv_all, p_std)
                c_cnt_all = torch.zeros(ks_all.numel(), device=dev).index_add_(
                    0, inv_all, torch.ones(inv_all.shape[0], device=dev)
                )

            # Query all N_std * T template vertices in chunks using exact bit-packed 64-bit offsets (no 27x coord expansion).
            off27_64 = getattr(self, "_off27_64", None)
            if off27_64 is None or off27_64.device != dev:
                offs_27 = [
                    (int(dx) << 32) + (int(dy) << 16) + int(dz)
                    for dx in (-1, 0, 1)
                    for dy in (-1, 0, 1)
                    for dz in (-1, 0, 1)
                ]
                off27_64 = torch.tensor(offs_27, dtype=torch.long, device=dev).view(1, 27)
                self._off27_64 = off27_64
            n_std = len(std_obs_bis)
            T_u = unit.shape[0]
            act_std_t = torch.tensor(std_obs_bis, dtype=torch.long, device=dev)
            tpl_std = unit[None] * half_t[act_std_t, None]  # N_std x T x 3
            tpl_flat = tpl_std.reshape(-1, 3)
            bi_tpl_flat = act_std_t[:, None].expand(n_std, T_u).reshape(-1)
            seen_flat = torch.zeros(tpl_flat.shape[0], dtype=torch.bool, device=dev)
            loc_flat = torch.zeros(tpl_flat.shape[0], 3, device=dev)
            if self.dev.type == "cuda" and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
                from reality_view.native.cuda_boxes_ops import cuda_completion_lookup

                cu_res = cuda_completion_lookup(
                    ks_all,
                    tpl_flat,
                    bi_tpl_flat,
                    c_sum_all if need_local_all else None,
                    c_cnt_all if need_local_all else None,
                    cell,
                    need_local=need_local_all,
                )
            else:
                cu_res = None
            if cu_res is not None:
                seen_flat, loc_flat_cu = cu_res
                if need_local_all:
                    loc_flat = loc_flat_cu
            else:
                chunk_n = max(4096, self._CHUNK_TPL * 4)
                kmax_all = ks_all.numel() - 1
                for s0 in range(0, tpl_flat.shape[0], chunk_n):
                    tc = tpl_flat[s0 : s0 + chunk_n]
                    bc = bi_tpl_flat[s0 : s0 + chunk_n]
                    kt = _key64(tc, bc)[:, None] + off27_64
                    pos = torch.searchsorted(ks_all, kt).clamp(max=kmax_all)
                    hit = ks_all[pos] == kt
                    seen_flat[s0 : s0 + chunk_n] = hit.any(dim=1)
                    if need_local_all:
                        l_sum = (c_sum_all[pos] * hit[..., None]).sum(dim=1)
                        l_cnt = (c_cnt_all[pos] * hit).sum(dim=1)
                        loc_flat[s0 : s0 + chunk_n] = l_sum / l_cnt.clamp(min=1)[:, None]
            seen_2d = seen_flat.view(n_std, T_u)
            loc_3d = loc_flat.view(n_std, T_u, 3)
            for idx_s, bi in enumerate(std_obs_bis):
                seen_batch[bi] = seen_2d[idx_s]
                local_batch[bi] = loc_3d[idx_s]
                paint_bi = paint_all[int(b_offs_cpu[bi]) : int(b_offs_cpu[bi + 1])]
                if paint_bi.shape[0] > 10:
                    lum = paint_bi.mean(1)
                    body = paint_bi[torch.topk(lum, (lum.numel() + 1) // 2, sorted=False).indices]
                else:
                    body = paint_bi
                col_batch[bi] = body.median(0).values

        for bi in act_indices:
            c, R, half, v = c_t[bi], R_t[bi], half_t[bi], v_t[bi]
            long_v, long_mv, _ = active_meta[bi]
            uid = uu[bi] if bi < len(uu) else None
            o0, o1 = int(b_offs_cpu[bi]), int(b_offs_cpu[bi + 1])
            q = q_all[o0:o1]
            paint = paint_all[o0:o1]
            if long_v:
                u_b, s_b = _box_template(dev)
                tpl = u_b * half * self._box_scale
                shade_v = torch.where(
                    u_b[:, 2:3] < -0.6, torch.full_like(s_b, 0.15), torch.ones_like(s_b)
                )
                if int(b_cnts_cpu[bi]) >= 30:
                    ks, inv_ = torch.unique(self._voxel_keys(q, cell), return_inverse=True)
                    cu_l = None
                    if dev.type == "cuda" and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
                        from reality_view.native.cuda_boxes_ops import cuda_completion_lookup

                        # Reuse lookup kernel cleanly with virtual bi=0 matching _voxel_keys offset (+512, 16-bit packed)
                        ijk_l = (torch.floor(q / cell).long() + 512).clamp(1, 1022)
                        k_l64 = torch.unique(
                            (ijk_l[:, 0] << 32) | (ijk_l[:, 1] << 16) | ijk_l[:, 2]
                        )
                        bi_zero = torch.zeros(tpl.shape[0], dtype=torch.long, device=dev)
                        cu_l = cuda_completion_lookup(
                            k_l64, tpl, bi_zero, None, None, cell, need_local=False
                        )
                    if cu_l is not None:
                        seen = cu_l[0]
                    else:
                        seen = torch.zeros(tpl.shape[0], dtype=torch.bool, device=dev)
                        offs_m = self._nbr_offs * cell
                        for s0 in range(0, tpl.shape[0], self._CHUNK_TPL):
                            tc = tpl[s0 : s0 + self._CHUNK_TPL]
                            pts_nbr = (tc[:, None, :] + offs_m[None, :, :]).reshape(-1, 3)
                            kt = self._voxel_keys(pts_nbr, cell)
                            pos = torch.searchsorted(ks, kt).clamp(max=ks.numel() - 1)
                            seen[s0 : s0 + self._CHUNK_TPL] = (
                                (ks[pos] == kt).view(tc.shape[0], 27).any(dim=1)
                            )
                    lum = paint.mean(1)
                    body = paint[lum >= lum.median()] if paint.shape[0] > 10 else paint
                    col = body.median(0).values
                else:
                    seen = torch.zeros(tpl.shape[0], dtype=torch.bool, device=dev)
                    col = self._default_col
                local = torch.zeros(tpl.shape[0], 3, device=dev)
            else:
                tpl, shade_v = unit * half, shade
                if bi in seen_batch:
                    seen, local, col = seen_batch[bi], local_batch[bi], col_batch[bi]
                else:
                    seen = torch.zeros(tpl.shape[0], dtype=torch.bool, device=dev)
                    col = self._default_col
                    local = torch.zeros(tpl.shape[0], 3, device=dev)
            standin = False
            if self.standin and (not long_v or self.long_body) and uid is not None:
                if float(v_norm_cpu[bi]) > self.standin_speed:
                    self._si_tracks.add(uid)
                standin = uid in self._si_tracks
            if (
                long_v and not standin and not long_mv
            ):  # parked long vehicles keep their scanned points only (a box body hid them)
                continue
            if standin:
                if q.shape[0] >= 30:
                    prev = self._si_col.get(uid)
                    self._si_col[uid] = col if prev is None else prev * 0.92 + col * 0.08
                col = self._si_col.get(uid, col)
                si.append((c, R, half, v))
                pw_t = tpl @ R.T + c
                rgb_t = (shade_v * col).clamp(0, 1)
                if self.live_texture and views is not None and "rgb" in views and "t_cam" in views:
                    rgb_t = self._live_colours(pw_t, v, rgb_t, views, t_ref)
                out_xyz.append(pw_t)
                out_rgb.append(rgb_t)
                out_v.append(v.expand(tpl.shape[0], 3))
                out_r.append(torch.full((tpl.shape[0],), 0.03, device=dev))
                continue
            if self.underlay:
                # W67: the solid body is always there; where observed it sits a few cm inside the observed shell
                # (real points win the depth test), so gaps between sparse LiDAR-pixel points show the car's paint,
                # not the road through the car (see-through shells)
                shrink = torch.where(
                    seen[:, None] & (not long_v),
                    1.0 - 0.06 / half.clamp(min=0.3),
                    torch.ones_like(tpl),
                )
                tq = tpl * shrink
            else:
                tq = tpl
            rgb_k = (shade_v * col).clamp(0, 1)
            if self.true_colours and self.underlay and not long_v:
                rgb_k = torch.where(
                    seen[:, None], local, rgb_k
                )  # gaps between real points show the colour around them
            if self.underlay:
                n_keep = tpl.shape[0]
                out_xyz.append(tq @ R.T + c)
                out_rgb.append(rgb_k)
            else:
                keep = ~seen
                n_keep = int(keep.sum())
                out_xyz.append(tq[keep] @ R.T + c)
                out_rgb.append(rgb_k[keep])
            out_v.append(v.expand(n_keep, 3))
            out_r.append(torch.full((n_keep,), 0.06 if long_v else 0.03, device=dev))
        self.si_boxes = tuple(torch.stack(x) for x in zip(*si)) if si else None
        if not out_xyz:
            self.parts = Gaussians(
                torch.zeros(0, 3, device=dev),
                torch.zeros(0, 3, device=dev),
                torch.zeros(0, device=dev),
            )
            self.vel = torch.zeros(0, 3, device=dev)
            self.t_ref = t_ref
            return
        xyz = torch.cat(out_xyz)
        self.parts = Gaussians(xyz, torch.cat(out_rgb), torch.cat(out_r))
        self.vel = torch.cat(out_v)
        self.t_ref = t_ref

    def _live_colours(self, pw, v, base, views, t_ref):
        """W74: the clean body is the SHAPE; its colours are the live camera pixels projected onto it (real appearance,
        steady because it is video). A body point takes the camera in which it is seen best: in the image, in front
        of the camera, and the camera's own depth there is at the body (not something in front of it, not the road
        behind it). Points no camera sees keep the paint colour."""
        D, T_cw, K, RGB, tc = views["D"], views["T_cw"], views["K"], views["rgb"], views["t_cam"]
        C, GH, GW = D.shape
        if C == 0 or pw.shape[0] == 0:
            return base.clone()
        dt = (tc - t_ref).to(dtype=pw.dtype).view(C, 1, 1)
        p = pw.unsqueeze(0) + v.view(1, 1, 3) * dt  # (C, P, 3)
        q = torch.einsum("cpj,cij->cpi", p, T_cw[:, :3, :3]) + T_cw[:, None, :3, 3]
        z = q[..., 2]
        z_safe = z.clamp(min=1e-3)
        u = K[:, 0, 0:1] * q[..., 0] / z_safe + K[:, 0, 2:3]
        w_ = K[:, 1, 1:2] * q[..., 1] / z_safe + K[:, 1, 2:3]
        ok = (z > 0.5) & (u >= 1) & (w_ >= 1) & (u < GW - 1) & (w_ < GH - 1)
        ui = u.long().clamp(0, GW - 1)
        vi = w_.long().clamp(0, GH - 1)
        cam_idx = torch.arange(C, device=pw.device).view(C, 1)
        d = D[cam_idx, vi, ui]
        ok = ok & (d > 0) & ((d - z).abs() < 0.6 + 0.03 * z)
        cu = (1 - ((u / GW) * 2 - 1).abs()).clamp(0, 1)
        cv = (1 - ((w_ / GH) * 2 - 1).abs()).clamp(0, 1)
        wgt = torch.where(ok, cu * cv / z.clamp(min=1.0), torch.zeros_like(z))
        best_c = wgt.argmax(dim=0)
        best_w = wgt.gather(0, best_c.unsqueeze(0)).squeeze(0)
        p_idx = torch.arange(pw.shape[0], device=pw.device)
        best_vi = vi[best_c, p_idx]
        best_ui = ui[best_c, p_idx]
        sampled = RGB[best_c, best_vi, best_ui]
        return torch.where((best_w > 0).unsqueeze(-1), sampled, base)

    def gather(self, t: float) -> Gaussians:
        """Predicted parts at time t (moving cars advance with their velocity)."""
        g = self.parts
        return Gaussians(g.xyz + self.vel * (t - self.t_ref), g.rgb, g.radius)

    def snapshot(self):
        """Return an immutable `CompletionSnapshot` handle for the render thread."""
        from reality_view.runtime.pipeline.snapshot import CompletionSnapshot

        si = tuple(x.detach() for x in self.si_boxes) if self.si_boxes is not None else None
        tr = float(self.t_ref)
        return CompletionSnapshot(
            parts=Gaussians(
                self.parts.xyz.detach(), self.parts.rgb.detach(), self.parts.radius.detach()
            ),
            vel=self.vel.detach(),
            t_ref=tr,
            t_ref_ns=int(round(tr * 1e9)),
            si_boxes=si,
            provenance="completed_underlay",
            observed_only=False,
        )
