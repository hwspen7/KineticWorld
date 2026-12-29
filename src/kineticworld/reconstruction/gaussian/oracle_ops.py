"""Pure geometry, depth-interpolation, colour-harmonization, and mover-occlusion operations for LidarOracleSource."""

from __future__ import annotations

import numpy as np
import torch

from kineticworld.mapping.stream_map import Gaussians

BIG = 1e6


def _interp_along(D: torch.Tensor, dim: int, max_gap: int, gate) -> torch.Tensor:
    """Fill empty cells by inverse-depth interpolation between the nearest valid cells along `dim`."""
    n = D.shape[dim]
    shape = [1] * D.dim()
    shape[dim] = n
    r = torch.arange(n, device=D.device).view(shape).expand_as(D)
    valid = D < BIG
    prev_i = torch.cummax(torch.where(valid, r, torch.full_like(r, -1)), dim=dim).values
    nxt_i = (
        n
        - 1
        - torch.cummax(
            torch.where(valid, n - 1 - r, torch.full_like(r, -1)).flip(dim), dim=dim
        ).values.flip(dim)
    )
    has = (prev_i >= 0) & (nxt_i < n) & ~valid & (nxt_i - prev_i <= max_gap)
    i0, i1 = prev_i.clamp(0, n - 1), nxt_i.clamp(0, n - 1)
    d0, d1 = torch.gather(D, dim, i0), torch.gather(D, dim, i1)
    ok = has & gate(d0, d1, i0, i1)
    a = (r - prev_i).float() / (nxt_i - prev_i).clamp(min=1).float()
    inv = (1 - a) / d0 + a / d1
    return torch.where(ok, 1.0 / inv.clamp(min=1e-6), D)


def _far_ai(self, static, fs):
    """Static points whose depth comes from the depth model and that lie beyond far_ai_drop_m of the car."""
    ego_xy = torch.tensor(
        fs.T_world_ego_at_tick[:2, 3], dtype=torch.float32, device=static.xyz.device
    )
    st = self._st_mask
    return ((static.xyz[:, :2] - ego_xy).norm(dim=1) > self.far_ai_drop_m) & self.last_from_ai[st]


def _far_consensus(self, static, far, fs):
    """r42: far surfaces from the depth model, placed by agreement over time instead of per frame."""
    dev = static.xyz.device
    cell, t = self.far_consensus_m, fs.tick_ts_ns / 1e9
    ego = torch.tensor(fs.T_world_ego_at_tick[:3, 3], dtype=torch.float32, device=dev)
    P = static.xyz[far]
    q = torch.floor(P[:, :2].double() / cell).long()
    key = (q[:, 0] + (1 << 20)) * (1 << 21) + (q[:, 1] + (1 << 20))
    uq, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
    mxy = torch.zeros(len(uq), 2, device=dev).index_add_(0, inv, P[:, :2]) / cnt[:, None]
    vote = cnt >= 8
    uq_v, mxy_v = uq[vote], mxy[vote]
    if self._fc is None:
        self._fc = (
            uq_v,
            torch.ones(len(uq_v), device=dev),
            mxy_v,
            torch.full((len(uq_v),), t, device=dev, dtype=torch.float64),
        )
    else:
        k0, n0, xy0, t0 = self._fc
        live = t0 > t - 3.0  # a cell nobody voted for in 3 s is forgotten
        k0, n0, xy0, t0 = k0[live], n0[live], xy0[live], t0[live]
        allk = torch.cat([k0, uq_v])
        k1, inv1 = torch.unique(allk, return_inverse=True)
        n1 = torch.zeros(len(k1), device=dev).index_add_(0, inv1[: len(k0)], n0)
        xy1 = torch.zeros(len(k1), 2, device=dev)
        xy1[inv1[: len(k0)]] = xy0
        t1 = torch.zeros(len(k1), device=dev, dtype=torch.float64)
        t1[inv1[: len(k0)]] = t0
        j = inv1[len(k0) :]
        new = n1[j] == 0
        n1[j] += 1
        w = torch.where(new, torch.ones_like(n1[j]), (1.0 / n1[j]).clamp(min=0.1))[:, None]
        xy1[j] = xy1[j] + (mxy_v - xy1[j]) * w
        t1[j] = t
        self._fc = (k1, n1, xy1, t1)
    k, n, xy, _ = self._fc
    pos = torch.searchsorted(k, key).clamp(max=max(len(k) - 1, 0))
    ok = (
        (k[pos] == key) & (n[pos] >= self.far_consensus_hits)
        if len(k)
        else torch.zeros_like(key, dtype=torch.bool)
    )
    d = P - ego
    r = d[:, :2].norm(dim=1).clamp(min=1.0)
    r_new = ((xy[pos] - ego[:2]) * d[:, :2]).sum(1) / r if len(k) else r
    sc = r_new / r
    ok &= (sc > 0.8) & (sc < 1.25)
    near = ~far
    idx_far = torch.nonzero(far).squeeze(1)[ok]
    xyz = torch.cat([static.xyz[near], ego + d[ok] * sc[ok, None]])
    rgb = torch.cat([static.rgb[near], static.rgb[idx_far]])
    rad = torch.cat([static.radius[near], static.radius[idx_far] * sc[ok]])
    qq = torch.cat([static.q[near], static.q[idx_far]]) if static.q is not None else None
    out = Gaussians(xyz, rgb, rad, q=qq)
    out.far = torch.cat(
        [
            torch.zeros(int(near.sum()), dtype=torch.bool, device=dev),
            torch.ones(int(ok.sum()), dtype=torch.bool, device=dev),
        ]
    )
    self.last_far_stats = (int(far.sum()), int(ok.sum()), len(k))
    return out


def _harmonize_impl(
    self,
    pw,
    rgb,
    ci,
    cams,
    ground_z,
    t,
    cell=0.3,
    keep_s=4.0,
    rate=0.05,
    ref_cam="ring_front_center",
):
    """Per-camera RGB gains from road cells seen by two different cameras within keep_s."""
    dev = rgb.device
    names = list(cams)
    for c in names:
        if c not in self.cam_gain:
            self.cam_gain[c] = torch.ones(3, device=dev)
    G = torch.stack([self.cam_gain[c] for c in names])
    if getattr(self, "harmonize_center", False):
        Gc = G / G.mean(1, keepdim=True)
        C = torch.exp(-torch.log(Gc.clamp(min=1e-3)).mean(0))
        self.cam_gain_eff = {c: self.cam_gain[c] * C for c in names}
        G = G * C
    else:
        self.cam_gain_eff = self.cam_gain
    if getattr(self, "harmonize_lum", False):
        Gl = G.mean(1, keepdim=True)
        G = (Gl * torch.exp(-torch.log(Gl.clamp(min=1e-3)).mean())).expand(-1, 3)
        self.cam_gain_eff = {c: G[j] for j, c in enumerate(names)}
        rate = max(rate, 0.2)
    out = (rgb * G[ci]).clamp(0, 1)
    road = (pw[:, 2] - ground_z).abs() < 0.35
    if int(road.sum()) < 500:
        return out
    pr, cr, cc = pw[road], out[road], ci[road]
    ijk = torch.floor(pr[:, :2].double() / cell).long()
    key = ((ijk[:, 0] & 0xFFFFFF) << 24) | (ijk[:, 1] & 0xFFFFFF)
    kc = key * 16 + cc
    uk, inv, cnt = torch.unique(kc, return_inverse=True, return_counts=True)
    col = torch.zeros(uk.shape[0], 3, device=dev).index_add_(0, inv, cr) / cnt[:, None]
    ukey, ucam = uk // 16, uk % 16
    ok = cnt >= 3
    ukey, ucam, col = ukey[ok], ucam[ok], col[ok]
    if self._ref is not None and len(self._ref[0]) and len(ukey):
        rk, rcol, rcam, rt = self._ref
        pos = torch.searchsorted(rk, ukey).clamp(max=len(rk) - 1)
        hit = (rk[pos] == ukey) & (rcam[pos] != ucam) & (rt[pos] > t - keep_s)
        if bool(hit.any()):
            a, b = col[hit], rcol[pos[hit]]
            good = (a.mean(1) > 0.06) & (b.mean(1) > 0.06) & (a.mean(1) < 0.95) & (b.mean(1) < 0.95)
            lr = torch.log(b.clamp(min=1e-3) / a.clamp(min=1e-3))[good]
            cam_h = ucam[hit][good]
            if lr.numel() > 0:
                for j, c in enumerate(names):
                    if c == ref_cam:
                        continue
                    sub = lr[cam_h == j]
                    if sub.shape[0] >= 50:
                        med = torch.median(sub, dim=0).values.clamp(-0.1, 0.1)
                        g = self.cam_gain[c] * torch.exp(rate * med)
                        lum = g.mean().clamp(0.8, 1.25)
                        self.cam_gain[c] = lum * (g / g.mean()).clamp(0.88, 1.12)
                        if getattr(self, "harmonize_lum", False):
                            self.cam_gain[c] = g.mean().clamp(0.7, 1.4).expand_as(g)
    if len(ukey):
        order = torch.argsort(ukey)
        nk, ncol, ncam = ukey[order], col[order], ucam[order]
        first = torch.ones_like(nk, dtype=torch.bool)
        first[1:] = nk[1:] != nk[:-1]
        nk, ncol, ncam = nk[first], ncol[first], ncam[first]
        nt = torch.full((len(nk),), t, dtype=torch.float64, device=dev)
        if self._ref is not None:
            rk, rcol, rcam, rt = self._ref
            pos_r = torch.searchsorted(nk, rk).clamp(max=len(nk) - 1)
            keep = (rt > t - keep_s) & (nk[pos_r] != rk)
            nk, ncol, ncam, nt = (
                torch.cat([rk[keep], nk]),
                torch.cat([rcol[keep], ncol]),
                torch.cat([rcam[keep], ncam]),
                torch.cat([rt[keep], nt]),
            )
            o2 = torch.argsort(nk)
            nk, ncol, ncam, nt = nk[o2], ncol[o2], ncam[o2], nt[o2]
        self._ref = (nk, ncol, ncam, nt)
    return out


def _promote_static_impl(self, pw, box, cell=0.25, need=3, forget=3, count_update=True):
    """Changed points that stay at the same world cell for `need` consecutive updates become static (W47b)."""
    self._upd = getattr(self, "_upd", 0) + (1 if count_update else 0)
    gen = box == -3
    dev = pw.device
    if not bool(gen.any()):
        return box
    ijk = torch.floor(pw[gen].double() / cell).long() + (1 << 20)
    key = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
    uk = torch.unique(key)
    if getattr(self, "_cand_k", None) is None:
        self._cand_k = torch.zeros(0, dtype=torch.long, device=dev)
        self._cand_n = torch.zeros(0, dtype=torch.long, device=dev)
        self._cand_t = torch.zeros(0, dtype=torch.long, device=dev)
    k, n, t = self._cand_k, self._cand_n, self._cand_t
    alive = t >= self._upd - forget
    k, n, t = k[alive], n[alive], t[alive]
    pos = torch.searchsorted(k, uk).clamp(max=max(len(k) - 1, 0))
    hit = (k[pos] == uk) if len(k) else torch.zeros_like(uk, dtype=torch.bool)
    if bool(hit.any()):
        n[pos[hit]] += 1
        t[pos[hit]] = self._upd
    new = uk[~hit]
    k = torch.cat([k, new])
    n = torch.cat([n, torch.ones_like(new)])
    t = torch.cat([t, torch.full_like(new, self._upd)])
    o = torch.argsort(k)
    self._cand_k, self._cand_n, self._cand_t = k[o], n[o], t[o]
    pos = torch.searchsorted(self._cand_k, key).clamp(max=len(self._cand_k) - 1)
    steady = self._cand_n[pos] >= need
    idx = torch.nonzero(gen).squeeze(1)
    box = box.clone()
    box[idx[steady]] = -1
    return box


def _behind_mover_impl(self, o, p, t_abs, margin=0.2, chunk=2_000_000, range_margin=0.0):
    """o, p: N x 3 ray origins / points (world). True where segment o -> p enters a moving box before p."""
    import os

    b = self._boxes
    if (
        p.is_cuda
        and len(b) > 0
        and p.shape[0] > 0
        and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1"
    ):
        from kineticworld.native.cuda_boxes_ops import cuda_behind_mover

        cu = cuda_behind_mover(o, p, b, t_abs, margin=margin, range_margin=range_margin)
        if cu is not None:
            return cu
    out = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    for s0 in range(0, p.shape[0], chunk):
        P, O = p[s0 : s0 + chunk], o[s0 : s0 + chunk]
        dt = (
            (t_abs[s0 : s0 + chunk] - b.t_ref).float()
            if torch.is_tensor(t_abs)
            else (t_abs - b.t_ref)
        )
        hit = torch.zeros(P.shape[0], dtype=torch.bool, device=p.device)
        dn = torch.nn.functional.normalize(P - O, dim=-1)
        for k in range(len(b)):
            c = b.c[k] + b.v[k] * (dt[:, None] if torch.is_tensor(dt) else dt)
            R, h = b.R[k], b.half[k] + margin
            cv_ = c - O
            dist_ = cv_.norm(dim=-1)
            if range_margin > 0:
                h = h + range_margin * dist_[:, None]
            r_ = h.norm(dim=-1) if h.dim() > 1 else float(h.norm())
            sin2 = (r_ / dist_.clamp(min=1e-3)) ** 2
            sel = (sin2 >= 1.0) | (
                ((dn * cv_).sum(-1) / dist_.clamp(min=1e-3))
                >= torch.sqrt((1.0 - sin2).clamp(min=0.0))
            )
            ix = torch.nonzero(sel).squeeze(1)
            if ix.numel() == 0:
                continue
            ck = c[ix] if c.dim() > 1 else c
            hk = h[ix] if h.dim() > 1 else h
            lo = (O[ix] - ck) @ R
            lp = (P[ix] - ck) @ R
            d = lp - lo
            inv = 1.0 / torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d)
            t1, t2 = (-hk - lo) * inv, (hk - lo) * inv
            tmin = torch.minimum(t1, t2).amax(1)
            tmax = torch.maximum(t1, t2).amin(1)
            hit[ix] |= (tmax >= tmin) & (tmin > 0.0) & (tmin < 0.97)
        out[s0 : s0 + chunk] = hit
    return out
