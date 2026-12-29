"""dynamic reconstruction-04: Static/dynamic ownership classification & transactional static/archived spatial map protection."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import numpy as np
import torch

from reality_view.mapping.spatial.coords import ChunkKey, local_to_world_np
from reality_view.mapping.spatial.lod import ChunkLODMetadata, build_chunk_lods


class OwnershipKind(str, Enum):
    STATIC = "STATIC"
    DYNAMIC_RIGID = "DYNAMIC_RIGID"
    NONRIGID_TRANSIENT = "NONRIGID_TRANSIENT"
    AMBIGUOUS = "AMBIGUOUS"
    COMPLETED = "COMPLETED"


@dataclass(frozen=True)
class SelectiveCarveEvent:
    """Directed selective static cleanup request emitted when an object starts moving."""

    obj_id: int
    source_uid: str
    first_seen_ts_ns: int
    move_start_ts_ns: int
    poses_xyz_R_half: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    confidence: float = 0.90
    side_margin_m: float = 0.12
    floor_clear_m: float = 0.14


class DynamicOwnershipClassifier:
    """Tracks object state transitions (`STATIC_CANDIDATE`, `MOVING`, `AMBIGUOUS`) and emits carve events."""

    def __init__(
        self,
        move_dist_m: float = 1.0,
        min_speed_mps: float = 1.0,
        quarantine_min_obs: int = 2,
    ) -> None:
        self.move_dist_m = float(move_dist_m)
        self.min_speed_mps = float(min_speed_mps)
        self.quarantine_min_obs = max(1, int(quarantine_min_obs))
        self._first_seen_ns: dict[int, int] = {}
        self._anchor_pos: dict[int, np.ndarray] = {}
        self._ever_moved_oids: set[int] = set()
        self._pose_hist: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._last_ownership: dict[int, OwnershipKind] = {}

    def classify_and_collect_carves(
        self,
        objects: list[dict[str, Any]],
        ts_ns: int,
    ) -> tuple[dict[int, OwnershipKind], list[SelectiveCarveEvent]]:
        """Update ownership per `obj_id` cleanly and emit selective carve events only on validated motion."""
        ownership: dict[int, OwnershipKind] = {}
        carves: list[SelectiveCarveEvent] = []
        ts_i = int(ts_ns)
        for obj in objects:
            oid = int(obj["obj_id"])
            uid = str(obj.get("source_uid", ""))
            deformable = bool(obj.get("deformable", False))
            c = np.asarray(obj["pos"], dtype=np.float32)
            R = np.asarray(obj["R"], dtype=np.float32)
            half = np.asarray(obj["half"], dtype=np.float32)
            speed = float(
                np.linalg.norm(np.asarray(obj.get("vel", (0.0, 0.0, 0.0)), dtype=np.float32)[:2])
            )
            obs_count = int(obj.get("obs_count", 1))
            ambiguous = bool(obj.get("ambiguous", False))

            if deformable:
                ownership[oid] = OwnershipKind.NONRIGID_TRANSIENT
                continue
            if ambiguous:
                ownership[oid] = OwnershipKind.AMBIGUOUS
                continue

            if oid not in self._first_seen_ns:
                self._first_seen_ns[oid] = ts_i
                self._anchor_pos[oid] = c.copy()
                self._pose_hist[oid] = []

            hist = self._pose_hist[oid]
            if len(hist) < 48:
                hist.append((c.copy(), R.copy(), half.copy()))
            disp = float(np.linalg.norm(c[:2] - self._anchor_pos[oid][:2]))
            moved_now = (disp > self.move_dist_m) or (speed > self.min_speed_mps)

            if oid in self._ever_moved_oids or moved_now:
                if oid not in self._ever_moved_oids and moved_now:
                    self._ever_moved_oids.add(oid)
                    carves.append(
                        SelectiveCarveEvent(
                            obj_id=oid,
                            source_uid=uid,
                            first_seen_ts_ns=self._first_seen_ns[oid],
                            move_start_ts_ns=ts_i,
                            poses_xyz_R_half=tuple(hist),
                            confidence=min(1.0, 0.5 + 0.25 * obs_count),
                        )
                    )
                ownership[oid] = OwnershipKind.DYNAMIC_RIGID
            elif obs_count < self.quarantine_min_obs:
                # Newly seen stationary candidate stays quarantined as AMBIGUOUS until confirmed
                ownership[oid] = OwnershipKind.AMBIGUOUS
            else:
                ownership[oid] = (
                    OwnershipKind.DYNAMIC_RIGID
                    if obj.get("keep_in_object_memory", True)
                    else OwnershipKind.STATIC
                )

            self._last_ownership[oid] = ownership[oid]
        return ownership, carves

    def checkpoint(self) -> dict[str, Any]:
        return {
            "_first_seen_ns": dict(self._first_seen_ns),
            "_anchor_pos": {k: v.copy() for k, v in self._anchor_pos.items()},
            "_ever_moved_oids": set(self._ever_moved_oids),
            "_pose_hist": {
                k: [(c.copy(), R.copy(), h.copy()) for c, R, h in v]
                for k, v in self._pose_hist.items()
            },
            "_last_ownership": dict(self._last_ownership),
        }

    def restore(self, ckpt: dict[str, Any]) -> None:
        self._first_seen_ns = dict(ckpt["_first_seen_ns"])
        self._anchor_pos = {k: v.copy() for k, v in ckpt["_anchor_pos"].items()}
        self._ever_moved_oids = set(ckpt["_ever_moved_oids"])
        self._pose_hist = {
            k: [(c.copy(), R.copy(), h.copy()) for c, R, h in v]
            for k, v in ckpt["_pose_hist"].items()
        }
        self._last_ownership = dict(ckpt["_last_ownership"])


class SpatialStaticProtector:
    """Selectively removes object-attributable contamination across active, archived, and chunked spatial maps."""

    def __init__(self) -> None:
        self.active_pts_carved: int = 0
        self.spatial_pts_carved: int = 0
        self.chunks_repaired: int = 0
        self.events_applied: int = 0

    def checkpoint(self) -> dict[str, int]:
        return {
            "active_pts_carved": self.active_pts_carved,
            "spatial_pts_carved": self.spatial_pts_carved,
            "chunks_repaired": self.chunks_repaired,
            "events_applied": self.events_applied,
        }

    def restore(self, ckpt: dict[str, int]) -> None:
        self.active_pts_carved = int(ckpt["active_pts_carved"])
        self.spatial_pts_carved = int(ckpt["spatial_pts_carved"])
        self.chunks_repaired = int(ckpt["chunks_repaired"])
        self.events_applied = int(ckpt["events_applied"])

    @staticmethod
    def _dedup_poses(
        poses: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
        min_pos_m: float = 0.16,
        min_rot_err: float = 0.05,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Collapse redundant near-identical stationary poses (e.g. 40 parked snapshots -> 1)."""
        kept: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for c_np, R_np, h_np in poses:
            c32 = np.asarray(c_np, dtype=np.float32)
            R32 = np.asarray(R_np, dtype=np.float32)
            h32 = np.asarray(h_np, dtype=np.float32)
            dup = False
            for kc, kR, kh in kept:
                if (
                    float(np.linalg.norm(c32 - kc)) < min_pos_m
                    and float(np.max(np.abs(R32 - kR))) < min_rot_err
                    and float(np.max(np.abs(h32 - kh))) < 0.02
                ):
                    dup = True
                    break
            if not dup:
                kept.append((c32, R32, h32))
        return kept

    @staticmethod
    def _selective_mask_torch(
        xyz: torch.Tensor,
        t_seen: torch.Tensor | None,
        events: list[SelectiveCarveEvent],
        carve_unbounded_time: bool = False,
    ) -> torch.Tensor:
        """Mask ONLY points above road floor inside box body that lack post-departure static proof."""
        dev = xyz.device
        out = torch.zeros(xyz.shape[0], dtype=torch.bool, device=dev)
        if xyz.shape[0] == 0 or not events:
            return out

        for ev in events:
            t0_s = ev.first_seen_ts_ns / 1e9 - 0.15
            t1_s = ev.move_start_ts_ns / 1e9 + 0.15
            poses = SpatialStaticProtector._dedup_poses(ev.poses_xyz_R_half)
            for c_np, R_np, h_np in poses:
                c_t = torch.as_tensor(c_np, dtype=torch.float32, device=dev)
                R_t = torch.as_tensor(R_np, dtype=torch.float32, device=dev)
                h_t = torch.as_tensor(h_np, dtype=torch.float32, device=dev)
                rad_xy = float(np.linalg.norm(h_np[:2])) + ev.side_margin_m + 0.5
                near = (
                    (xyz[:, 0] > float(c_np[0]) - rad_xy)
                    & (xyz[:, 0] < float(c_np[0]) + rad_xy)
                    & (xyz[:, 1] > float(c_np[1]) - rad_xy)
                    & (xyz[:, 1] < float(c_np[1]) + rad_xy)
                )
                idx = torch.nonzero(near, as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    continue
                loc = (xyz[idx] - c_t) @ R_t
                # Exclude the bottom slab (road surface) & outer sidewalk curb margin
                ins = (
                    (loc[:, 0].abs() < h_t[0] + ev.side_margin_m)
                    & (loc[:, 1].abs() < h_t[1] + ev.side_margin_m)
                    & (loc[:, 2] > -h_t[2] + ev.floor_clear_m)
                    & (loc[:, 2] < h_t[2] + 0.25)
                )
                if (
                    not carve_unbounded_time
                    and t_seen is not None
                    and t_seen.shape[0] == xyz.shape[0]
                ):
                    # Never erase newly re-observed background revealed AFTER the object vacated
                    ts_sub = t_seen[idx]
                    ins &= (ts_sub <= t1_s) & (ts_sub >= t0_s - 0.25)
                out[idx[ins]] = True
        return out

    @staticmethod
    def _selective_mask_np(
        w_xyz: np.ndarray,
        t_seen: np.ndarray | None,
        events: list[SelectiveCarveEvent],
        carve_unbounded_time: bool = False,
        chunk_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        out = np.zeros(len(w_xyz), dtype=bool)
        if len(w_xyz) == 0 or not events:
            return out
        wx = w_xyz[:, 0]
        wy = w_xyz[:, 1]
        wz = w_xyz[:, 2]
        for ev in events:
            t0_s = ev.first_seen_ts_ns / 1e9 - 0.15
            t1_s = ev.move_start_ts_ns / 1e9 + 0.15
            poses = SpatialStaticProtector._dedup_poses(ev.poses_xyz_R_half)
            for c_np, R_np, h_np in poses:
                c64 = np.asarray(c_np, dtype=np.float64)
                R64 = np.asarray(R_np, dtype=np.float64)
                h64 = np.asarray(h_np, dtype=np.float64)
                rad_xy = float(np.linalg.norm(h64[:2])) + ev.side_margin_m + 0.5
                z_lo = float(c64[2] - h64[2] - 0.3)
                z_hi = float(c64[2] + h64[2] + 0.5)
                if chunk_bounds is not None:
                    cmin, cmax = chunk_bounds
                    if (
                        c64[0] + rad_xy < cmin[0]
                        or c64[0] - rad_xy > cmax[0]
                        or c64[1] + rad_xy < cmin[1]
                        or c64[1] - rad_xy > cmax[1]
                        or z_hi < cmin[2]
                        or z_lo > cmax[2]
                    ):
                        continue
                near = (
                    (wx > c64[0] - rad_xy)
                    & (wx < c64[0] + rad_xy)
                    & (wy > c64[1] - rad_xy)
                    & (wy < c64[1] + rad_xy)
                    & (wz > z_lo)
                    & (wz < z_hi)
                )
                idx = np.nonzero(near)[0]
                if len(idx) == 0:
                    continue
                loc = (w_xyz[idx] - c64) @ R64
                ins = (
                    (np.abs(loc[:, 0]) < h64[0] + ev.side_margin_m)
                    & (np.abs(loc[:, 1]) < h64[1] + ev.side_margin_m)
                    & (loc[:, 2] > -h64[2] + ev.floor_clear_m)
                    & (loc[:, 2] < h64[2] + 0.25)
                )
                if not carve_unbounded_time and t_seen is not None and len(t_seen) == len(w_xyz):
                    ts_sub = t_seen[idx]
                    ins &= (ts_sub <= t1_s) & (ts_sub >= t0_s - 0.25)
                out[idx[ins]] = True
        return out

    def apply_carve_events(
        self,
        gmap,
        events: list[SelectiveCarveEvent],
        build_lods: bool = False,
        carve_active: bool = True,
    ) -> dict[str, int]:
        """Transaction-safe selective carving across active `gmap.static`, `SpatialChunkMap`, L1/L2, and LODs."""
        if not events:
            return {"active_carved": 0, "spatial_carved": 0, "chunks_repaired": 0}

        dedup_events = [
            replace(ev, poses_xyz_R_half=tuple(self._dedup_poses(ev.poses_xyz_R_half)))
            for ev in events
            if ev.poses_xyz_R_half
        ]
        dedup_events = [ev for ev in dedup_events if ev.poses_xyz_R_half]
        if not dedup_events:
            return {"active_carved": 0, "spatial_carved": 0, "chunks_repaired": 0}

        n_active = 0
        if carve_active:
            n_active = gmap.carve(
                lambda xyz: self._selective_mask_torch(
                    xyz, getattr(gmap, "t_seen", None), dedup_events
                )
            )
            self.active_pts_carved += int(n_active)
        self.events_applied += len(dedup_events)

        smap = getattr(gmap, "spatial_map", None)
        n_sp = 0
        n_chunks = 0
        if smap is not None:
            cs = float(smap.chunk_size_m)
            # Map ONLY chunks directly touched by each pose's padded AABB -> O(1) chunks per pose
            chunk_pose_map: dict[
                ChunkKey,
                dict[
                    int, tuple[SelectiveCarveEvent, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
                ],
            ] = {}
            for ev_i, ev in enumerate(dedup_events):
                for c_np, R_np, h_np in ev.poses_xyz_R_half:
                    r = float(np.linalg.norm(h_np[:2])) + ev.side_margin_m + 0.5
                    x0, x1 = float(c_np[0] - r), float(c_np[0] + r)
                    y0, y1 = float(c_np[1] - r), float(c_np[1] + r)
                    z0, z1 = float(c_np[2] - h_np[2] - 0.3), float(c_np[2] + h_np[2] + 0.5)
                    cx0, cx1 = int(math.floor(x0 / cs)), int(math.floor(x1 / cs))
                    cy0, cy1 = int(math.floor(y0 / cs)), int(math.floor(y1 / cs))
                    cz0, cz1 = int(math.floor(z0 / cs)), int(math.floor(z1 / cs))
                    for cx in range(cx0, cx1 + 1):
                        for cy in range(cy0, cy1 + 1):
                            for cz in range(cz0, cz1 + 1):
                                ck = ChunkKey(cx, cy, cz)
                                per_ev = chunk_pose_map.setdefault(ck, {})
                                if ev_i not in per_ev:
                                    per_ev[ev_i] = (ev, [])
                                per_ev[ev_i][1].append((c_np, R_np, h_np))

            def _events_for_key(ck: ChunkKey) -> list[SelectiveCarveEvent]:
                per_ev = chunk_pose_map.get(ck)
                if not per_ev:
                    return []
                return [replace(ev0, poses_xyz_R_half=tuple(pl)) for ev0, pl in per_ev.values()]

            def _fast_chunk_mask(
                p, orig: np.ndarray, key: ChunkKey, cmin: np.ndarray | None, cmax: np.ndarray | None
            ) -> np.ndarray:
                evs_k = _events_for_key(key)
                if not evs_k or len(p) == 0:
                    return np.zeros(len(p), dtype=bool)
                # Coarse union local AABB filter in float32 before allocating any float64 world arrays
                lx = p.local_xyz[:, 0]
                ly = p.local_xyz[:, 1]
                lz = p.local_xyz[:, 2]
                cand = np.zeros(len(p), dtype=bool)
                for ev0 in evs_k:
                    for c_np, _R_np, h_np in ev0.poses_xyz_R_half:
                        r = float(np.linalg.norm(h_np[:2])) + ev0.side_margin_m + 0.5
                        cl = c_np.astype(np.float64) - orig
                        z0 = float(cl[2] - h_np[2] - 0.3)
                        z1 = float(cl[2] + h_np[2] + 0.5)
                        cand |= (
                            (lx > float(cl[0] - r))
                            & (lx < float(cl[0] + r))
                            & (ly > float(cl[1] - r))
                            & (ly < float(cl[1] + r))
                            & (lz > z0)
                            & (lz < z1)
                        )
                c_idx = np.nonzero(cand)[0]
                if len(c_idx) == 0:
                    return cand
                w_sub = local_to_world_np(p.local_xyz[c_idx], orig, out_dtype=np.float64)
                t_sub = p.t_seen[c_idx] if p.t_seen is not None else None
                bad_sub = self._selective_mask_np(
                    w_sub, t_sub, evs_k, chunk_bounds=(cmin, cmax) if cmin is not None else None
                )
                out_m = np.zeros(len(p), dtype=bool)
                out_m[c_idx[bad_sub]] = True
                return out_m

            with smap._lock:
                # Flush raw archived batches belonging to active txn if needed so archived tails are also covered
                if getattr(smap, "_raw_archived_batches", None):
                    smap._flush_raw_archived_batches_locked()
                # Also selectively carve `_archived_tails` ONLY for touched keys
                for key in list(smap._archived_tails.keys()):
                    if key not in chunk_pose_map:
                        continue
                    cmin = (
                        np.asarray(smap.chunks[key].meta.bounds_min, dtype=np.float64)
                        if key in smap.chunks
                        else None
                    )
                    cmax = (
                        np.asarray(smap.chunks[key].meta.bounds_max, dtype=np.float64)
                        if key in smap.chunks
                        else None
                    )
                    orig = smap.chunks[key].origin_np if key in smap.chunks else None
                    if orig is None:
                        from reality_view.mapping.spatial.coords import chunk_origin_np

                        orig = chunk_origin_np(key, smap.chunk_size_m)
                    parts = smap._archived_tails[key]
                    new_parts = []
                    changed_tail = False
                    for p in parts:
                        bad = _fast_chunk_mask(p, orig, key, cmin, cmax)
                        if np.any(bad):
                            changed_tail = True
                            n_sp += int(np.sum(bad))
                            km = ~bad
                            if np.any(km):
                                from reality_view.mapping.spatial.chunk import ChunkPayload

                                new_parts.append(
                                    ChunkPayload(
                                        local_xyz=p.local_xyz[km],
                                        rgb=p.rgb[km],
                                        radius=p.radius[km],
                                        q=p.q[km],
                                        n_obs=p.n_obs[km],
                                        t_seen=p.t_seen[km],
                                        farflag=p.farflag[km],
                                        quality_kind=p.quality_kind[km],
                                        confidence=p.confidence[km],
                                        lods=None,
                                    )
                                )
                        else:
                            new_parts.append(p)
                    if changed_tail:
                        smap._save_archive_backup(key)
                        if new_parts:
                            smap._archived_tails[key] = tuple(new_parts)
                        else:
                            smap._archived_tails.pop(key, None)

                for key in list(chunk_pose_map.keys()):
                    ch = smap.chunks.get(key)
                    if ch is None:
                        continue
                    cmin = np.asarray(ch.meta.bounds_min, dtype=np.float64)
                    cmax = np.asarray(ch.meta.bounds_max, dtype=np.float64)
                    p = smap._get_payload(key, allow_ssd=True)
                    if p is None or len(p) == 0:
                        continue
                    bad = _fast_chunk_mask(p, ch.origin_np, key, cmin, cmax)
                    n_bad = int(np.sum(bad))
                    if n_bad == 0:
                        continue
                    n_sp += n_bad
                    n_chunks += 1
                    km = ~bad
                    smap._save_archive_backup(key)
                    smap._live_sigs.pop(key, None)
                    smap._gpu_live_sigs.pop(key, None)
                    if not np.any(km):
                        smap._record_chunk_del(key)
                    else:
                        from reality_view.mapping.spatial.chunk import ChunkPayload

                        had_lods = bool(
                            build_lods or ch.meta.lod_meta.n_lod1 > 0 or (p.lods is not None)
                        )
                        trimmed = ChunkPayload(
                            local_xyz=np.ascontiguousarray(p.local_xyz[km]),
                            rgb=np.ascontiguousarray(p.rgb[km]),
                            radius=np.ascontiguousarray(p.radius[km]),
                            q=np.ascontiguousarray(p.q[km]),
                            n_obs=np.ascontiguousarray(p.n_obs[km]),
                            t_seen=np.ascontiguousarray(p.t_seen[km]),
                            farflag=np.ascontiguousarray(p.farflag[km]),
                            quality_kind=np.ascontiguousarray(p.quality_kind[km]),
                            confidence=np.ascontiguousarray(p.confidence[km]),
                            lods=None,
                        )
                        new_ch = smap._make_chunk(
                            key,
                            trimmed,
                            prev_version=ch.meta.version,
                            dirty=True,
                            build_lods=had_lods,
                        )
                        smap._record_chunk_put(key, new_ch)
                if n_chunks > 0:
                    smap.version += 1
                    if not smap._in_txn:
                        smap.committed_version = smap.version

            self.spatial_pts_carved += n_sp
            self.chunks_repaired += n_chunks

        return {
            "active_carved": int(n_active),
            "spatial_carved": int(n_sp),
            "chunks_repaired": int(n_chunks),
        }
