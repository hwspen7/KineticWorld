"""3D bounding-box categories, tracking containers, and world-space box membership queries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

DYNAMIC_CATEGORIES = {
    "REGULAR_VEHICLE",
    "LARGE_VEHICLE",
    "BUS",
    "BOX_TRUCK",
    "TRUCK",
    "TRUCK_CAB",
    "VEHICULAR_TRAILER",
    "ARTICULATED_BUS",
    "SCHOOL_BUS",
    "MOTORCYCLE",
    "MOTORCYCLIST",
    "BICYCLE",
    "BICYCLIST",
    "PEDESTRIAN",
    "WHEELCHAIR",
    "STROLLER",
    "DOG",
    "WHEELED_DEVICE",
    "WHEELED_RIDER",
}
DEFORMABLE = {
    "PEDESTRIAN",
    "BICYCLIST",
    "MOTORCYCLIST",
    "WHEELED_RIDER",
    "DOG",
    "STROLLER",
    "WHEELCHAIR",
}


def _t(x, dev, dtype=torch.float32):
    arr = np.asarray(x)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.as_tensor(arr, dtype=dtype, device=dev)


@dataclass
class Boxes:
    """Moving boxes in world coordinates at time t_ref (seconds)."""

    uuids: list[str]
    deformable: torch.Tensor  # B bool (pedestrians etc.: short memory)
    c: torch.Tensor  # B x 3
    R: torch.Tensor  # B x 3 x 3 (box -> world)
    half: torch.Tensor  # B x 3
    v: torch.Tensor  # B x 3
    t_ref: float
    w: torch.Tensor | None = None  # B yaw rate (rad/s, about world z): turning cars
    categories: list[str] | tuple[str, ...] | None = None
    source_mode: str = "oracle_assisted"

    def __len__(self) -> int:
        return len(self.uuids)

    def near_mask(self, p: torch.Tensor, t: float, cell: float = 0.5) -> torch.Tensor:
        """Cheap BEV pre-filter: points in coarse grid cells touched by any (padded, advected) box."""
        dev = p.device
        c = self.c + self.v * (t - self.t_ref)
        r = (
            self.half[:, :2].norm(dim=1) + 3.0
        )  # circumscribed radius + margin (>= the 0.7 m shadow zone)
        n = int(torch.ceil(r.max() / cell).item()) if len(self) else 0
        g = torch.arange(-n, n + 1, device=dev)
        off = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(-1, 2)  # K x 2
        cc = torch.floor(c[:, :2] / cell).long()
        cells = cc[:, None] + off[None]  # B x K x 2
        inside = (off[None].float() * cell).norm(dim=-1) <= r[:, None] + cell
        cells = cells[inside]
        key = lambda ij: (ij[:, 0] + (1 << 20)) * (1 << 21) + (ij[:, 1] + (1 << 20))  # noqa: E731
        ks = torch.unique(key(cells))
        kp = key(torch.floor(p[:, :2] / cell).long())
        pos = torch.searchsorted(ks, kp).clamp(max=ks.numel() - 1)
        return ks[pos] == kp

    def label(
        self, p: torch.Tensor, t, prefilter: bool = True, margin: float = 0.15, ground: bool = False
    ) -> torch.Tensor:
        """Box index for each world point observed at time t (float or per-point tensor), -1 if none.

        margin: horizontal padding (m). ground=False skips the bottom 12 cm (road under the object);
        ground=True includes it and 30 cm below (the object's shadow/contact zone)."""
        idx = torch.full((p.shape[0],), -1, dtype=torch.long, device=p.device)
        if len(self) == 0 or p.shape[0] == 0:
            return idx
        import os

        if (
            not ground
            and p.is_cuda
            and not torch.is_tensor(margin)
            and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1"
        ):
            from reality_view.native.cuda_boxes_ops import cuda_boxes_label_zones

            cu_b, _, _ = cuda_boxes_label_zones(p, self, t, body_margin=float(margin)) or (
                None,
                None,
                None,
            )
            if cu_b is not None:
                return cu_b
        if (
            prefilter and p.shape[0] > 100_000
        ):  # pre-filter large point sets with the coarse BEV grid
            t0 = float(t.mean()) if torch.is_tensor(t) else t
            sel = torch.nonzero(self.near_mask(p, t0, cell=1.0)).squeeze(1)
            if sel.numel():
                idx[sel] = self.label(
                    p[sel],
                    t[sel] if torch.is_tensor(t) else t,
                    False,
                    margin[sel] if torch.is_tensor(margin) else margin,
                    ground,
                )
            return idx
        if (
            p.shape[0] * len(self) > 200_000_000
        ):  # crowded scene (hundreds of boxes): in chunks, bounded memory
            step = max(200_000_000 // len(self), 1)
            for i in range(0, p.shape[0], step):
                sl = slice(i, i + step)
                idx[sl] = self.label(
                    p[sl],
                    t[sl] if torch.is_tensor(t) else t,
                    False,
                    margin[sl] if torch.is_tensor(margin) else margin,
                    ground,
                )
            return idx
        dt = (t - self.t_ref).float()[:, None] if torch.is_tensor(t) else (t - self.t_ref)
        # candidates by distance to the box EDGE, not its centre (W45)
        cen = self.c[:, :2] + self.v[:, :2] * (float(dt.mean()) if torch.is_tensor(dt) else dt)
        d_edge = torch.cdist(p[:, :2], cen) - self.half[:, :2].norm(dim=1)[None]
        cand = d_edge.topk(min(3, len(self)), largest=False).indices
        for k in range(cand.shape[1]):  # each point vs its nearest boxes (BEV)
            b = cand[:, k]
            local = torch.einsum("nji,nj->ni", self.R[b], p - (self.c[b] + self.v[b] * dt))
            hb = self.half[b]
            z_lo = -hb[:, 2] - 0.3 if ground else -hb[:, 2] + 0.12
            inside = (
                (local[:, 0].abs() < hb[:, 0] + margin)
                & (local[:, 1].abs() < hb[:, 1] + margin)
                & (local[:, 2] > z_lo)
                & (local[:, 2] < hb[:, 2] + 0.25)
            )
            idx = torch.where(inside & (idx < 0), b, idx)
        return idx

    def label_zones(
        self,
        p: torch.Tensor,
        t,
        body_margin: float = 0.15,
        shadow_margin: float | torch.Tensor | None = None,
        soft_margin: float | torch.Tensor | None = None,
        prefilter: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute body index (`-1` if outside), optional ground shadow bool mask, and optional soft-zone bool mask
        in a single BEV near_mask + cdist + topk + einsum pass."""
        n = p.shape[0]
        dev = p.device
        body_idx = torch.full((n,), -1, dtype=torch.long, device=dev)
        sh_mask = (
            torch.zeros(n, dtype=torch.bool, device=dev) if shadow_margin is not None else None
        )
        so_mask = torch.zeros(n, dtype=torch.bool, device=dev) if soft_margin is not None else None
        if len(self) == 0 or n == 0:
            return body_idx, sh_mask, so_mask
        import os

        if p.is_cuda and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
            from reality_view.native.cuda_boxes_ops import cuda_boxes_label_zones

            cu = cuda_boxes_label_zones(
                p,
                self,
                t,
                body_margin=float(body_margin),
                shadow_margin=shadow_margin,
                soft_margin=soft_margin,
            )
            if cu is not None:
                return cu

        if prefilter and n > 100_000:
            t0 = float(t.mean()) if torch.is_tensor(t) else t
            sel = torch.nonzero(self.near_mask(p, t0, cell=1.0)).squeeze(1)
            if sel.numel():
                b_s, sh_s, so_s = self.label_zones(
                    p[sel],
                    t[sel] if torch.is_tensor(t) else t,
                    body_margin=body_margin,
                    shadow_margin=(
                        shadow_margin[sel] if torch.is_tensor(shadow_margin) else shadow_margin
                    ),
                    soft_margin=soft_margin[sel] if torch.is_tensor(soft_margin) else soft_margin,
                    prefilter=False,
                )
                body_idx[sel] = b_s
                if sh_mask is not None and sh_s is not None:
                    sh_mask[sel] = sh_s
                if so_mask is not None and so_s is not None:
                    so_mask[sel] = so_s
            return body_idx, sh_mask, so_mask

        if n * len(self) > 200_000_000:
            step = max(200_000_000 // len(self), 1)
            for i in range(0, n, step):
                sl = slice(i, i + step)
                b_s, sh_s, so_s = self.label_zones(
                    p[sl],
                    t[sl] if torch.is_tensor(t) else t,
                    body_margin=body_margin,
                    shadow_margin=(
                        shadow_margin[sl] if torch.is_tensor(shadow_margin) else shadow_margin
                    ),
                    soft_margin=soft_margin[sl] if torch.is_tensor(soft_margin) else soft_margin,
                    prefilter=False,
                )
                body_idx[sl] = b_s
                if sh_mask is not None and sh_s is not None:
                    sh_mask[sl] = sh_s
                if so_mask is not None and so_s is not None:
                    so_mask[sl] = so_s
            return body_idx, sh_mask, so_mask

        dt = (t - self.t_ref).float()[:, None] if torch.is_tensor(t) else (t - self.t_ref)
        cen = self.c[:, :2] + self.v[:, :2] * (float(dt.mean()) if torch.is_tensor(dt) else dt)
        d_edge = torch.cdist(p[:, :2], cen) - self.half[:, :2].norm(dim=1)[None]
        cand = d_edge.topk(min(3, len(self)), largest=False).indices
        for k in range(cand.shape[1]):
            b = cand[:, k]
            local = torch.einsum("nji,nj->ni", self.R[b], p - (self.c[b] + self.v[b] * dt))
            hb = self.half[b]
            ax, ay, lz = local[:, 0].abs(), local[:, 1].abs(), local[:, 2]
            in_z_top = lz < hb[:, 2] + 0.25
            in_b = (
                (ax < hb[:, 0] + body_margin)
                & (ay < hb[:, 1] + body_margin)
                & (lz > -hb[:, 2] + 0.12)
                & in_z_top
            )
            body_idx = torch.where(in_b & (body_idx < 0), b, body_idx)
            in_g_z = (lz > -hb[:, 2] - 0.3) & in_z_top
            if sh_mask is not None:
                sh_mask |= (
                    (ax < hb[:, 0] + shadow_margin) & (ay < hb[:, 1] + shadow_margin) & in_g_z
                )
            if so_mask is not None:
                so_mask |= (ax < hb[:, 0] + soft_margin) & (ay < hb[:, 1] + soft_margin) & in_g_z
        return body_idx, sh_mask, so_mask

    def _carve_chunk(
        self,
        ps: torch.Tensor,
        t: float,
        body_margin: float,
        shadow_margin: float,
        need_body: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        dt = t - self.t_ref
        cen = self.c[:, :2] + self.v[:, :2] * dt
        d_edge = torch.cdist(ps[:, :2], cen) - self.half[:, :2].norm(dim=1)[None]
        cand = d_edge.topk(min(3, len(self)), largest=False).indices
        body = torch.zeros(ps.shape[0], dtype=torch.bool, device=ps.device) if need_body else None
        shadow = torch.zeros(ps.shape[0], dtype=torch.bool, device=ps.device)
        for k in range(cand.shape[1]):
            b = cand[:, k]
            local = torch.einsum("nji,nj->ni", self.R[b], ps - (self.c[b] + self.v[b] * dt))
            hb = self.half[b]
            ax, ay, lz = local[:, 0].abs(), local[:, 1].abs(), local[:, 2]
            in_z_top = lz < hb[:, 2] + 0.25
            if need_body:
                body |= (
                    (ax < hb[:, 0] + body_margin)
                    & (ay < hb[:, 1] + body_margin)
                    & (lz > -hb[:, 2] + 0.12)
                    & in_z_top
                )
            shadow |= (
                (ax < hb[:, 0] + shadow_margin)
                & (ay < hb[:, 1] + shadow_margin)
                & (lz > -hb[:, 2] - 0.3)
                & in_z_top
            )
        return body, shadow

    def carve_mask(
        self,
        p: torch.Tensor,
        t: float,
        t_seen: torch.Tensor | None = None,
        body_margin: float = 0.15,
        shadow_margin: float = 0.7,
        recent_s: float | None = None,
    ) -> torch.Tensor:
        """Combined body + recent-shadow carve mask in a single near_mask + einsum pass."""
        out = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
        if len(self) == 0 or p.shape[0] == 0:
            return out
        import os

        if p.is_cuda and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
            from reality_view.native.cuda_boxes_ops import cuda_boxes_carve_mask

            cu_out = cuda_boxes_carve_mask(
                p,
                self.c,
                self.R,
                self.half,
                self.v,
                self.t_ref,
                t,
                t_seen,
                body_margin,
                shadow_margin,
                recent_s,
            )
            if cu_out is not None:
                return cu_out
        need_body = t_seen is not None and recent_s is not None
        active_margin = max(body_margin, shadow_margin) if need_body else shadow_margin
        if active_margin <= 2.0:
            sel = torch.nonzero(self.near_mask(p, t, cell=1.0)).squeeze(1)
            if sel.numel() == 0:
                return out
            ps = p[sel]
        else:
            sel = None
            ps = p

        n_pts = ps.shape[0]
        if n_pts * len(self) > 200_000_000:
            step = max(200_000_000 // len(self), 1)
            body = torch.zeros(n_pts, dtype=torch.bool, device=p.device) if need_body else None
            shadow = torch.zeros(n_pts, dtype=torch.bool, device=p.device)
            for i in range(0, n_pts, step):
                sl = slice(i, i + step)
                b_sl, s_sl = self._carve_chunk(
                    ps[sl], t, body_margin, shadow_margin, need_body=need_body
                )
                if need_body:
                    body[sl] = b_sl
                shadow[sl] = s_sl
        else:
            body, shadow = self._carve_chunk(ps, t, body_margin, shadow_margin, need_body=need_body)

        if need_body:
            ts = t_seen[sel] if sel is not None else t_seen
            hit = body | (shadow & (ts > t - recent_s))
        else:
            hit = shadow
        if sel is not None:
            out[sel] = hit
            return out
        return hit


def inside_any_box(p: torch.Tensor, boxes: list, margin: float = 0.4) -> torch.Tensor:
    """Points inside any of the given world boxes (centre, R box->world, half extents); ground zone included."""
    dev = p.device
    out = torch.zeros(p.shape[0], dtype=torch.bool, device=dev)
    for c, R, half in boxes:
        c_t, R_t, h_t = _t(c, dev), _t(R, dev), _t(half, dev)
        near = (p[:, :2] - c_t[:2]).norm(dim=1) < float(np.linalg.norm(half[:2])) + margin + 0.5
        idx = torch.nonzero(near).squeeze(1)
        if idx.numel() == 0:
            continue
        local = (p[idx] - c_t) @ R_t
        ins = (
            (local[:, 0].abs() < h_t[0] + margin)
            & (local[:, 1].abs() < h_t[1] + margin)
            & (local[:, 2] > -h_t[2] - 0.3)
            & (local[:, 2] < h_t[2] + 0.3)
        )
        out[idx[ins]] = True
    return out
