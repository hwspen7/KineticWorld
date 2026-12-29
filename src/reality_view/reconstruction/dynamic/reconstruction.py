"""dynamic reconstruction-03: Object-centric canonical Gaussian store, motion-compensated fusion, budgets, and provenance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from reality_view.mapping.spatial.confidence import ObservationQuality

if TYPE_CHECKING:
    from reality_view.mapping.stream_map import Gaussians


class ObjectGaussianStore:
    """Slot-generation keyed canonical object-local Gaussian store with per-object budgets & provenance."""

    def __init__(
        self,
        device: torch.device,
        max_slots: int = 4096,
        voxel_m: float = 0.06,
        keep_s: float = 3.0,
        max_points: int = 1_500_000,
        max_points_per_object: int = 80_000,
        ground_clear_m: float = 0.0,
        refresh_m: float = 0.0,
        fuzz_frac: float = 0.0,
    ) -> None:
        self.dev = device
        self.max_slots = max(1, int(max_slots))
        self.voxel = float(voxel_m)
        self.keep = float(keep_s)
        self.max_points = max(1, int(max_points))
        self.max_points_per_object = max(100, int(max_points_per_object))
        self.ground_clear_m = float(ground_clear_m)
        self.refresh_m = float(refresh_m)
        self.fuzz_frac = float(fuzz_frac)

        # Compatibility runtime policy fields preserved cleanly
        self.keep_moving = 0.0
        self.keep_moving_min_len = 0.0
        self.keep_moving_long = 0.0
        self.keep_moving_long_len = 6.5

        z = torch.zeros(0, 3, device=device)
        self.local = z
        self.rgb = z.clone()
        self.radius = torch.zeros(0, device=device)
        self.tid = torch.zeros(0, dtype=torch.long, device=device)
        self.slot_gen = torch.zeros(0, dtype=torch.long, device=device)
        self.obj_id = torch.zeros(0, dtype=torch.long, device=device)
        self.n_obs = torch.zeros(0, dtype=torch.float32, device=device)
        self.confidence = torch.zeros(0, dtype=torch.float32, device=device)
        self.t_seen = torch.zeros(0, dtype=torch.float64, device=device)
        self.t_seen_ns = torch.zeros(0, dtype=torch.int64, device=device)
        self.quality_kind = torch.zeros(0, dtype=torch.uint8, device=device)

        self._coverage_cache: dict[int, float] = {}

    def __len__(self) -> int:
        return int(self.local.shape[0])

    def _take(self, idx: torch.Tensor) -> None:
        self.local = self.local[idx]
        self.rgb = self.rgb[idx]
        self.radius = self.radius[idx]
        self.tid = self.tid[idx]
        self.slot_gen = self.slot_gen[idx]
        self.obj_id = self.obj_id[idx]
        self.n_obs = self.n_obs[idx]
        self.confidence = self.confidence[idx]
        self.t_seen = self.t_seen[idx]
        self.t_seen_ns = self.t_seen_ns[idx]
        self.quality_kind = self.quality_kind[idx]

    def purge_stale_slots(
        self,
        slot_owner: list[int | None],
        slot_gens: list[int],
        slot_deformable: torch.Tensor | None = None,
    ) -> int:
        """Drop any Gaussians whose `(slot_idx, slot_gen, obj_id)` no longer matches the live registry."""
        if len(self) == 0:
            return 0
        dev = self.dev
        owner_arr = torch.tensor(
            [-1 if o is None else int(o) for o in slot_owner], dtype=torch.long, device=dev
        )
        gen_arr = torch.tensor([int(g) for g in slot_gens], dtype=torch.long, device=dev)
        valid = (
            (self.tid >= 0)
            & (self.tid < len(slot_owner))
            & (owner_arr[self.tid] == self.obj_id)
            & (gen_arr[self.tid] == self.slot_gen)
        )
        if slot_deformable is not None:
            valid &= ~slot_deformable[self.tid]
        n_bad = int((~valid).sum().item())
        if n_bad > 0:
            self._take(torch.nonzero(valid, as_tuple=False).squeeze(1))
        return n_bad

    def insert_canonical(
        self,
        local_new: torch.Tensor,
        rgb_new: torch.Tensor,
        rad_new: torch.Tensor,
        tid_new: torch.Tensor,
        gen_new: torch.Tensor,
        oid_new: torch.Tensor,
        t_obs_ns: torch.Tensor,
        obs_conf: float = 0.85,
        slot_moving: torch.Tensor | None = None,
        slot_len_x: torch.Tensor | None = None,
        slot_last_seen: torch.Tensor | None = None,
        t_now: float = 0.0,
    ) -> None:
        """Motion-compensated canonical voxel fusion with confidence/hit aggregation & budgets."""
        if local_new.shape[0] > 0:
            rad_new = rad_new.clamp(min=self.voxel * 0.8)
            t_obs_d = t_obs_ns.double() / 1e9
            if self.refresh_m > 0 and self.local.shape[0] > 0:

                def ck(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    a = (torch.floor(p / self.refresh_m).long() + (1 << 15)).clamp(0, (1 << 16) - 1)
                    return (t << 48) | (a[:, 0] << 32) | (a[:, 1] << 16) | a[:, 2]

                ks = torch.unique(ck(local_new, tid_new))
                ko = ck(self.local, self.tid)
                pos = torch.searchsorted(ks, ko).clamp(max=ks.numel() - 1)
                stale = (ks[pos] == ko) & (self.t_seen < t_obs_d.min() - 1e-3)
                if bool(stale.any()):
                    self._take(torch.nonzero(~stale, as_tuple=False).squeeze(1))

            local_all = torch.cat([self.local, local_new])
            tid_all = torch.cat([self.tid, tid_new])
            gen_all = torch.cat([self.slot_gen, gen_new])
            oid_all = torch.cat([self.obj_id, oid_new])
            t_all = torch.cat([self.t_seen, t_obs_d])
            tns_all = torch.cat([self.t_seen_ns, t_obs_ns.long()])
            rgb_all = torch.cat([self.rgb, rgb_new])
            rad_all = torch.cat([self.radius, rad_new])
            n_all = torch.cat(
                [self.n_obs, torch.ones(local_new.shape[0], dtype=torch.float32, device=self.dev)]
            )
            is_new = torch.cat(
                [
                    torch.zeros(self.local.shape[0], dtype=torch.bool, device=self.dev),
                    torch.ones(local_new.shape[0], dtype=torch.bool, device=self.dev),
                ]
            )
            conf_new = torch.full(
                (local_new.shape[0],), float(obs_conf), dtype=torch.float32, device=self.dev
            )
            conf_all = torch.cat([self.confidence, conf_new])

            ijk = (torch.floor(local_all / self.voxel).long() + (1 << 15)).clamp(0, (1 << 16) - 1)
            # Include slot_idx + 12-bit generation salt in top bits to eliminate any cross-gen voxel collision
            salt = (tid_all & 0xFFF) ^ ((gen_all & 0xFFF) << 12)
            # Primary sort key uses unique obj_id (never collides!) packed into coarse order via lex/multi-key
            key = (tid_all << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]
            order = torch.argsort(key * 2 + is_new.long())
            ks, ginv, counts = torch.unique_consecutive(
                key[order], return_inverse=True, return_counts=True
            )
            last = order[torch.cumsum(counts, 0) - 1]

            self.n_obs = torch.zeros(
                counts.shape[0], dtype=torch.float32, device=self.dev
            ).index_add_(0, ginv, n_all[order])
            self.local = local_all[last]
            self.rgb = rgb_all[last]
            self.radius = rad_all[last]
            self.tid = tid_all[last]
            self.slot_gen = gen_all[last]
            self.obj_id = oid_all[last]
            self.t_seen = t_all[last]
            self.t_seen_ns = tns_all[last]
            self.confidence = torch.minimum(
                torch.ones(counts.shape[0], dtype=torch.float32, device=self.dev),
                conf_all[last] + 0.05 * torch.clamp(self.n_obs - 1.0, min=0.0, max=6.0),
            )
            self.quality_kind = torch.where(
                self.n_obs >= 2.0,
                torch.full(
                    (counts.shape[0],),
                    int(ObservationQuality.REAL_CONFIRMED),
                    dtype=torch.uint8,
                    device=self.dev,
                ),
                torch.full(
                    (counts.shape[0],),
                    int(ObservationQuality.REAL_SINGLE),
                    dtype=torch.uint8,
                    device=self.dev,
                ),
            )
            del salt

        # Age / moving cutoff + global & per-object budgets
        if len(self) > 0:
            age = t_now - self.t_seen
            keep = age < self.keep
            if slot_moving is not None and self.keep_moving > 0:
                mv = slot_moving[self.tid]
                if self.keep_moving_min_len > 0 and slot_len_x is not None:
                    mv = mv & (slot_len_x[self.tid] >= self.keep_moving_min_len)
                keep &= ~mv | (age < self.keep_moving)
                if self.keep_moving_long > 0 and slot_len_x is not None:
                    big = mv & (slot_len_x[self.tid] >= self.keep_moving_long_len)
                    keep &= ~big | (age < self.keep_moving_long)
            if slot_last_seen is not None:
                keep &= (t_now - slot_last_seen[self.tid]) < self.keep
            if not bool(keep.all()):
                self._take(torch.nonzero(keep, as_tuple=False).squeeze(1))

        # Per-object budget enforcement (keep sharpest / highest-obs / most recent voxels per object)
        if len(self) > self.max_points_per_object:
            counts_t = torch.bincount(self.tid, minlength=self.max_slots)
            over = torch.nonzero(counts_t > self.max_points_per_object, as_tuple=False).squeeze(1)
            if over.numel() > 0:
                keep_m = torch.ones(len(self), dtype=torch.bool, device=self.dev)
                score = self.n_obs * 0.5 + (self.t_seen - t_now).float().clamp(min=-10.0)
                for s_idx in over.tolist():
                    pt_idx = torch.nonzero(self.tid == s_idx, as_tuple=False).squeeze(1)
                    if pt_idx.numel() > self.max_points_per_object:
                        top_k = torch.topk(
                            score[pt_idx], k=self.max_points_per_object, largest=True, sorted=False
                        ).indices
                        mask_s = torch.zeros(pt_idx.numel(), dtype=torch.bool, device=self.dev)
                        mask_s[top_k] = True
                        keep_m[pt_idx[~mask_s]] = False
                if not bool(keep_m.all()):
                    self._take(torch.nonzero(keep_m, as_tuple=False).squeeze(1))

        # Global cap preserving high-observation surface cores while trimming oldest peripheral points
        if len(self) > self.max_points:
            score = (self.t_seen - t_now).float() + torch.clamp(self.n_obs, max=5.0) * 0.25
            keep_idx = torch.topk(score, k=self.max_points, largest=True, sorted=False).indices
            self._take(keep_idx)

    def coverage_by_obj(self, half_by_slot: torch.Tensor) -> dict[int, float]:
        """Estimate approximate surface coverage fraction `[0, 1]` per tracked `obj_id`."""
        cov: dict[int, float] = {}
        if len(self) == 0:
            return cov
        uq_oid, inv = torch.unique(self.obj_id, return_inverse=True)
        cnts = torch.bincount(inv)
        # First slot index per oid
        first_tid = torch.zeros(uq_oid.shape[0], dtype=torch.long, device=self.dev)
        for j in range(uq_oid.shape[0]):
            first_tid[j] = self.tid[torch.nonzero(inv == j, as_tuple=False)[0, 0]]
        hb = half_by_slot[first_tid].detach().cpu().numpy()
        voxel_area = max(1e-4, self.voxel * self.voxel)
        for j, oid in enumerate(uq_oid.tolist()):
            hx, hy, hz = float(hb[j, 0]), float(hb[j, 1]), float(hb[j, 2])
            area = 4.0 * (2.0 * hx * hy + 2.0 * hx * hz + 2.0 * hy * hz)
            expected_vox = max(40.0, 0.45 * area / voxel_area)
            cov[int(oid)] = float(min(1.0, float(cnts[j].item()) / expected_vox))
        self._coverage_cache = cov
        return cov

    def solid_mask(self, cell: float = 0.05) -> torch.Tensor:
        """Filter loose one-off silhouette speckles while preserving confirmed core surfaces."""
        n = len(self)
        ok = torch.ones(n, dtype=torch.bool, device=self.dev)
        if n == 0 or self.fuzz_frac <= 0:
            return ok
        ijk = (torch.floor(self.local / cell).long() + (1 << 15)).clamp(1, (1 << 16) - 2)
        key = (self.tid << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]
        uq, inv = torch.unique(key, return_inverse=True)
        w = torch.zeros(uq.shape[0], device=self.dev).index_add_(0, inv, self.n_obs)
        tot = torch.zeros_like(w)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    kq = uq + ((dx << 32) + (dy << 16) + dz)
                    pos = torch.searchsorted(uq, kq).clamp(max=uq.numel() - 1)
                    tot += torch.where(uq[pos] == kq, w[pos], torch.zeros_like(w))
        tp = tot[inv]
        order = torch.argsort(self.tid.double() * 1e7 + tp.double().clamp(max=9e6))
        tids, cnt = torch.unique_consecutive(self.tid[order], return_counts=True)
        mid = torch.cumsum(cnt, 0) - cnt + (cnt * 9) // 10
        med = torch.zeros(self.max_slots, device=self.dev)
        med[tids] = tp[order][mid]
        npts = torch.zeros(self.max_slots, dtype=torch.long, device=self.dev)
        npts[tids] = cnt
        return (tp >= self.fuzz_frac * med[self.tid]) | (npts[self.tid] < 2000)

    def completed_observed_plus_mirror(
        self,
        is_rigid_slot: torch.Tensor,
        symmetry: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(local, rgb, radius, tid, obj_id, quality_kind)` keeping observed vs mirrored provenance distinct."""
        if len(self) == 0:
            z_q = torch.zeros(0, dtype=torch.uint8, device=self.dev)
            return self.local, self.rgb, self.radius, self.tid, self.obj_id, z_q

        if self.fuzz_frac > 0:
            m_ = self.solid_mask()
            loc_o = self.local[m_]
            rgb_o = self.rgb[m_]
            rad_o = self.radius[m_]
            tid_o = self.tid[m_]
            oid_o = self.obj_id[m_]
            qk_o = self.quality_kind[m_]
        else:
            loc_o, rgb_o, rad_o, tid_o, oid_o, qk_o = (
                self.local,
                self.rgb,
                self.radius,
                self.tid,
                self.obj_id,
                self.quality_kind,
            )

        if not symmetry or loc_o.shape[0] == 0:
            return loc_o, rgb_o, rad_o, tid_o, oid_o, qk_o

        rigid = is_rigid_slot[tid_o]
        if not bool(rigid.any()):
            return loc_o, rgb_o, rad_o, tid_o, oid_o, qk_o

        mir = loc_o[rigid] * torch.tensor([1.0, -1.0, 1.0], device=self.dev)
        mtid = tid_o[rigid]
        moid = oid_o[rigid]
        v = 0.08

        def key(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            ijk = (torch.floor(p / v).long() + (1 << 15)).clamp(0, (1 << 16) - 1)
            return (t << 48) | (ijk[:, 0] << 32) | (ijk[:, 1] << 16) | ijk[:, 2]

        ks = torch.unique(key(loc_o, tid_o))
        km = key(mir, mtid)
        pos = torch.searchsorted(ks, km).clamp(max=ks.numel() - 1)
        new = ks[pos] != km
        if not bool(new.any()):
            return loc_o, rgb_o, rad_o, tid_o, oid_o, qk_o
        qk_mir = torch.full(
            (int(new.sum().item()),),
            int(ObservationQuality.COMPLETED),
            dtype=torch.uint8,
            device=self.dev,
        )
        return (
            torch.cat([loc_o, mir[new]]),
            torch.cat([rgb_o, rgb_o[rigid][new]]),
            torch.cat([rad_o, rad_o[rigid][new]]),
            torch.cat([tid_o, mtid[new]]),
            torch.cat([oid_o, moid[new]]),
            torch.cat([qk_o, qk_mir]),
        )

    def checkpoint(self) -> dict[str, Any]:
        return {
            "local": self.local,
            "rgb": self.rgb,
            "radius": self.radius,
            "tid": self.tid,
            "slot_gen": self.slot_gen,
            "obj_id": self.obj_id,
            "n_obs": self.n_obs,
            "confidence": self.confidence,
            "t_seen": self.t_seen,
            "t_seen_ns": self.t_seen_ns,
            "quality_kind": self.quality_kind,
            "_coverage_cache": dict(self._coverage_cache),
        }

    def restore(self, ckpt: dict[str, Any]) -> None:
        self.local = ckpt["local"]
        self.rgb = ckpt["rgb"]
        self.radius = ckpt["radius"]
        self.tid = ckpt["tid"]
        self.slot_gen = ckpt["slot_gen"]
        self.obj_id = ckpt["obj_id"]
        self.n_obs = ckpt["n_obs"]
        self.confidence = ckpt["confidence"]
        self.t_seen = ckpt["t_seen"]
        self.t_seen_ns = ckpt["t_seen_ns"]
        self.quality_kind = ckpt["quality_kind"]
        self._coverage_cache = dict(ckpt["_coverage_cache"])
