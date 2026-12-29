"""Streaming Gaussian map [C] on the GPU.

Static layer: accumulated in world space, deduplicated on a voxel grid (newest observation wins),
culled by distance from the ego car, age since last observation, and a hard cap.
Object memory: each moving track accumulates Gaussians in its own box frame (canonical space), so sides
seen earlier persist after they leave view; rendered at the track's pose extrapolated by its velocity.
Deformable tracks (pedestrians) keep only very recent observations.
"""

from __future__ import annotations

import itertools
import os
import threading
from collections import deque
from dataclasses import dataclass

import torch

_BITS = 20
_OFF = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1


@dataclass
class Gaussians:
    xyz: torch.Tensor  # N x 3 world
    rgb: torch.Tensor  # N x 3 in 0..1
    radius: torch.Tensor  # N, metres
    vel: torch.Tensor | None = None  # N x 3 m/s (dynamic only)
    far: torch.Tensor | None = (
        None  # N bool: observed from beyond the memory range (static inserts, W72)
    )
    q: torch.Tensor | None = (
        None  # N view-quality footprint (m) incl. grazing angle; smaller = sharper (static inserts)
    )

    def __len__(self) -> int:
        return int(self.xyz.shape[0])


def _rz(a: torch.Tensor) -> torch.Tensor:
    """Batch of rotations about z by angle a (N) -> N x 3 x 3."""
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], 1).view(-1, 3, 3)


def _cat(a: Gaussians, b: Gaussians) -> Gaussians:
    return Gaussians(
        torch.cat([a.xyz, b.xyz]), torch.cat([a.rgb, b.rgb]), torch.cat([a.radius, b.radius])
    )


def _take(g: Gaussians, idx: torch.Tensor) -> Gaussians:
    return Gaussians(
        g.xyz[idx], g.rgb[idx], g.radius[idx], g.vel[idx] if g.vel is not None else None
    )


from reality_view.reconstruction.dynamic.motion import CausalMotionTracker
from reality_view.reconstruction.dynamic.nonrigid import NonRigidTransientManager
from reality_view.reconstruction.dynamic.occlusion import OcclusionEvaluator
from reality_view.reconstruction.dynamic.reconstruction import ObjectGaussianStore
from reality_view.reconstruction.dynamic.registry import (
    DynamicIdentityRegistry,
    ObjectLifecycleState,
)
from reality_view.reconstruction.dynamic.separation import (
    DynamicOwnershipClassifier,
    OwnershipKind,
    SpatialStaticProtector,
)
from reality_view.mapping.spatial.confidence import ObservationQuality


class ObjectMemory:
    def __init__(
        self,
        device: torch.device,
        voxel_m: float = 0.06,
        keep_s: float = 3.0,
        keep_deformable_s: float = 0.25,
        max_tracks: int = 4096,
        max_points: int = 1_500_000,
        max_points_per_object: int = 80_000,
        session_id: str = "default",
        start_obj_id: int = 1,
    ):
        self.dev = device
        self.voxel = voxel_m
        self.keep = keep_s
        self.keep_deform = keep_deformable_s
        self.max_tracks = max(1, int(max_tracks))
        self.max_points = max(1, int(max_points))
        self.len_x = torch.zeros(self.max_tracks, device=device)

        # dynamic reconstruction-01/02/03/05/06 modular core integrated cleanly inside ObjectMemory
        self.registry = DynamicIdentityRegistry(
            max_slots=self.max_tracks,
            session_id=session_id,
            start_obj_id=start_obj_id,
            min_active_obs=1,
            retire_after_s=keep_s,
        )
        self.motion_tracker = CausalMotionTracker(max_prediction_s=max(0.5, min(keep_s, 1.5)))
        self.store = ObjectGaussianStore(
            device=device,
            max_slots=self.max_tracks,
            voxel_m=voxel_m,
            keep_s=keep_s,
            max_points=self.max_points,
            max_points_per_object=max_points_per_object,
        )
        self.occlusion = OcclusionEvaluator(max_retain_geometry_s=keep_s)
        self.nonrigid = NonRigidTransientManager(device=device, keep_deformable_s=keep_deformable_s)
        self.ownership = DynamicOwnershipClassifier()
        self.use_filtered_poses: bool = (
            False  # True when raw noisy boxes need filtering in pipeline
        )

        self.ids: dict[str, int] = {}
        T = self.max_tracks
        self.c = torch.zeros(T, 3, device=device)
        self.R = torch.eye(3, device=device).repeat(T, 1, 1)
        self.v = torch.zeros(T, 3, device=device)
        self.w = torch.zeros(T, device=device)  # yaw rate (turning cars)
        # times are float64: absolute timestamps (~3e8 s) are only resolved to ~32 s in float32
        self.t_ref = torch.zeros(T, dtype=torch.float64, device=device)
        self.last_seen = torch.full((T,), -1e9, dtype=torch.float64, device=device)
        self.deform = torch.zeros(T, dtype=torch.bool, device=device)
        self.slot_gen_t = torch.zeros(T, dtype=torch.long, device=device)
        self.obj_id_t = torch.zeros(T, dtype=torch.long, device=device)
        self.render_mask_t = torch.ones(T, dtype=torch.bool, device=device)
        self._last_visibility: dict = {}
        self._last_ownership: dict = {}

    @property
    def keep_moving(self) -> float:
        return self.store.keep_moving

    @keep_moving.setter
    def keep_moving(self, value: float) -> None:
        self.store.keep_moving = float(value)

    @property
    def keep_moving_min_len(self) -> float:
        return self.store.keep_moving_min_len

    @keep_moving_min_len.setter
    def keep_moving_min_len(self, value: float) -> None:
        self.store.keep_moving_min_len = float(value)

    @property
    def keep_moving_long(self) -> float:
        return self.store.keep_moving_long

    @keep_moving_long.setter
    def keep_moving_long(self, value: float) -> None:
        self.store.keep_moving_long = float(value)

    @property
    def keep_moving_long_len(self) -> float:
        return self.store.keep_moving_long_len

    @keep_moving_long_len.setter
    def keep_moving_long_len(self, value: float) -> None:
        self.store.keep_moving_long_len = float(value)

    @property
    def ground_clear_m(self) -> float:
        return self.store.ground_clear_m

    @ground_clear_m.setter
    def ground_clear_m(self, value: float) -> None:
        self.store.ground_clear_m = float(value)

    @property
    def fuzz_frac(self) -> float:
        return self.store.fuzz_frac

    @fuzz_frac.setter
    def fuzz_frac(self, value: float) -> None:
        self.store.fuzz_frac = float(value)

    @property
    def refresh_m(self) -> float:
        return self.store.refresh_m

    @refresh_m.setter
    def refresh_m(self, value: float) -> None:
        self.store.refresh_m = float(value)

    @property
    def local(self) -> torch.Tensor:
        return self.store.local

    @local.setter
    def local(self, v: torch.Tensor) -> None:
        self.store.local = v

    @property
    def rgb(self) -> torch.Tensor:
        return self.store.rgb

    @rgb.setter
    def rgb(self, v: torch.Tensor) -> None:
        self.store.rgb = v

    @property
    def radius(self) -> torch.Tensor:
        return self.store.radius

    @radius.setter
    def radius(self, v: torch.Tensor) -> None:
        self.store.radius = v

    @property
    def tid(self) -> torch.Tensor:
        return self.store.tid

    @tid.setter
    def tid(self, v: torch.Tensor) -> None:
        self.store.tid = v

    @property
    def n_obs(self) -> torch.Tensor:
        return self.store.n_obs

    @n_obs.setter
    def n_obs(self, v: torch.Tensor) -> None:
        self.store.n_obs = v

    @property
    def t_seen(self) -> torch.Tensor:
        return self.store.t_seen

    @t_seen.setter
    def t_seen(self, v: torch.Tensor) -> None:
        self.store.t_seen = v

    def __len__(self) -> int:
        return len(self.store) + len(self.nonrigid)

    def checkpoint(self) -> tuple:
        """O(1) Copy-on-Write checkpoint of ObjectMemory identity, kinematics, store, occlusion & nonrigid state."""
        return (
            self.ids.copy(),
            self.c,
            self.R,
            self.v,
            self.w,
            self.t_ref,
            self.last_seen,
            self.deform,
            self.len_x,
            self.slot_gen_t,
            self.obj_id_t,
            self.render_mask_t,
            self.registry.checkpoint(),
            self.motion_tracker.checkpoint(),
            self.store.checkpoint(),
            self.occlusion.checkpoint(),
            self.nonrigid.checkpoint(),
            self.ownership.checkpoint(),
            dict(self._last_visibility),
            dict(self._last_ownership),
        )

    def restore(self, ckpt: tuple) -> None:
        """Roll back all ObjectMemory state cleanly to a previous CoW checkpoint."""
        (
            ids,
            self.c,
            self.R,
            self.v,
            self.w,
            self.t_ref,
            self.last_seen,
            self.deform,
            self.len_x,
            self.slot_gen_t,
            self.obj_id_t,
            self.render_mask_t,
            reg_ckpt,
            mot_ckpt,
            st_ckpt,
            occ_ckpt,
            nr_ckpt,
            own_ckpt,
            last_vis,
            last_own,
        ) = ckpt
        self.ids = ids.copy()
        self.registry.restore(reg_ckpt)
        self.motion_tracker.restore(mot_ckpt)
        self.store.restore(st_ckpt)
        self.occlusion.restore(occ_ckpt)
        self.nonrigid.restore(nr_ckpt)
        self.ownership.restore(own_ckpt)
        self._last_visibility = dict(last_vis)
        self._last_ownership = dict(last_own)

    def update(self, boxes, obs, t_now: float, views: dict | None = None, ego_pos=None) -> list:
        """Update identity registry, causal kinematics, rigid canonical store, nonrigid buffer, and ownership carves.

        Returns a list of `SelectiveCarveEvent` triggered by tracks transitioning stationary -> moving.
        """
        import numpy as np

        ts_now_ns = int(round(float(t_now) * 1e9))
        observed_recs = []
        retired_recs = []
        carve_events = []

        if len(boxes):
            deform_list = [bool(x) for x in boxes.deformable.detach().cpu().tolist()]
            cats = getattr(boxes, "categories", None)
            src_mode = str(getattr(boxes, "source_mode", "oracle_assisted"))
            obs_recs, retired_recs = self.registry.observe_batch(
                boxes.uuids,
                cats,
                deform_list,
                ts_ns=ts_now_ns,
                source_mode=src_mode,
            )
            observed_recs = obs_recs
            idx_list = [r.slot_idx for r in obs_recs]
            idx = torch.tensor(idx_list, dtype=torch.long, device=self.dev)

            # Copy-on-write slot tensor clones so active snapshots never mutate underneath readers
            self.c, self.R, self.v, self.w = (
                self.c.clone(),
                self.R.clone(),
                self.v.clone(),
                self.w.clone(),
            )
            self.t_ref, self.last_seen, self.deform = (
                self.t_ref.clone(),
                self.last_seen.clone(),
                self.deform.clone(),
            )
            self.slot_gen_t, self.obj_id_t, self.render_mask_t = (
                self.slot_gen_t.clone(),
                self.obj_id_t.clone(),
                self.render_mask_t.clone(),
            )

            box_t_ref_f = float(boxes.t_ref)
            box_t_ref_ns = int(round(box_t_ref_f * 1e9))
            c_np = boxes.c.detach().cpu().numpy()
            R_np = boxes.R.detach().cpu().numpy()
            v_np = boxes.v.detach().cpu().numpy()
            w_t = (
                boxes.w
                if getattr(boxes, "w", None) is not None
                else torch.zeros(len(boxes), device=self.dev)
            )
            w_np = w_t.detach().cpu().numpy()
            has_half = getattr(boxes, "half", None) is not None
            half_np = boxes.half.detach().cpu().numpy() if has_half else None

            c_upd, R_upd, v_upd, w_upd = [], [], [], []
            mot_objects_eval = []
            for k, rec in enumerate(obs_recs):
                h_k = half_np[k] if half_np is not None else None
                mst = self.motion_tracker.update(
                    rec.obj_id,
                    obs_ts_ns=box_t_ref_ns,
                    pos=c_np[k],
                    R=R_np[k],
                    half_extents=h_k,
                    meas_vel=v_np[k],
                    meas_yaw_rate=float(w_np[k]),
                    source_mode=src_mode,
                )
                if self.use_filtered_poses:
                    c_upd.append(mst.pos_np())
                    R_upd.append(mst.rot_matrix())
                    v_upd.append(mst.vel_np())
                    w_upd.append(mst.yaw_rate)
                mot_objects_eval.append(
                    {
                        "obj_id": rec.obj_id,
                        "source_uid": rec.source_uid,
                        "deformable": rec.deformable,
                        "pos": mst.pos,
                        "R": mst.rot_matrix(),
                        "half": (
                            h_k if h_k is not None else np.array([2.2, 1.0, 0.8], dtype=np.float32)
                        ),
                        "vel": mst.vel,
                        "obs_count": rec.obs_count,
                        "obs_ts_ns": mst.obs_ts_ns,
                        "observed_in_tick": True,
                    }
                )

            if self.use_filtered_poses and c_upd:
                self.c[idx] = torch.as_tensor(np.stack(c_upd), dtype=torch.float32, device=self.dev)
                self.R[idx] = torch.as_tensor(np.stack(R_upd), dtype=torch.float32, device=self.dev)
                self.v[idx] = torch.as_tensor(np.stack(v_upd), dtype=torch.float32, device=self.dev)
                self.w[idx] = torch.as_tensor(w_upd, dtype=torch.float32, device=self.dev)
            else:
                self.c[idx], self.R[idx], self.v[idx] = boxes.c, boxes.R, boxes.v
                self.w[idx] = w_t
            self.t_ref[idx] = box_t_ref_f
            self.last_seen[idx] = float(t_now)
            self.deform[idx] = boxes.deformable
            self.slot_gen_t[idx] = torch.tensor(
                [r.slot_gen for r in obs_recs], dtype=torch.long, device=self.dev
            )
            self.obj_id_t[idx] = torch.tensor(
                [r.obj_id for r in obs_recs], dtype=torch.long, device=self.dev
            )
            self.render_mask_t[idx] = True
            if has_half:
                self.len_x = self.len_x.clone()
                self.len_x[idx] = boxes.half[:, 0] * 2

            # Include occluded/dormant active registry objects in ownership & occlusion checks
            obs_oid_set = {r.obj_id for r in obs_recs}
            for rec in self.registry.records.values():
                if rec.obj_id in obs_oid_set:
                    continue
                pred_st = self.motion_tracker.predict_at(rec.obj_id, ts_now_ns)
                if pred_st is not None:
                    mot_objects_eval.append(
                        {
                            "obj_id": rec.obj_id,
                            "source_uid": rec.source_uid,
                            "deformable": rec.deformable,
                            "pos": pred_st.pos,
                            "R": pred_st.rot_matrix(),
                            "half": pred_st.half_np(),
                            "vel": pred_st.vel,
                            "obs_count": rec.obs_count,
                            "obs_ts_ns": pred_st.obs_ts_ns,
                            "observed_in_tick": False,
                        }
                    )

            own_map, carve_events = self.ownership.classify_and_collect_carves(
                mot_objects_eval, ts_now_ns
            )
            self._last_ownership = own_map
            ego_xyz_np = (
                np.zeros(3, dtype=np.float32)
                if ego_pos is None
                else np.asarray(ego_pos, dtype=np.float32).reshape(3)
            )
            vis_map = self.occlusion.evaluate(mot_objects_eval, views, ego_xyz_np, ts_now_ns)
            self._last_visibility = vis_map
            retired_occ = self.registry.mark_occlusion_states(
                {oid: vr.state.value for oid, vr in vis_map.items()},
                ts_ns=ts_now_ns,
            )
            retired_recs.extend(retired_occ)
            for oid, vr in vis_map.items():
                rec_v = self.registry.records.get(oid)
                if rec_v is not None:
                    self.render_mask_t[rec_v.slot_idx] = bool(vr.should_render)

            self.ids = {r.source_uid: r.slot_idx for r in self.registry.records.values()}
            for rr in retired_recs:
                self.motion_tracker.remove(rr.obj_id)

            # Purge points from any recycled/retired/deformable slot before inserting new observations
            self.store.purge_stale_slots(
                self.registry.slot_owner, self.registry.slot_gens, self.deform
            )

            pw, rgb, rad, b, t_obs = obs
            if pw.shape[0]:
                tid_pt = idx[b]
                is_def_pt = self.deform[tid_pt]
                is_rig_pt = ~is_def_pt

                if bool(is_def_pt.any()):
                    di = torch.nonzero(is_def_pt, as_tuple=False).squeeze(1)
                    d_tid = tid_pt[di]
                    d_oid = self.obj_id_t[d_tid]
                    d_vel = self.v[d_tid]
                    d_tns = torch.round(t_obs[di].double() * 1e9).long()
                    act_def_oids = {
                        r.obj_id for r in self.registry.records.values() if r.deformable
                    }
                    self.nonrigid.update(
                        ts_now_ns,
                        new_xyz=pw[di],
                        new_rgb=rgb[di],
                        new_radius=rad[di],
                        new_vel=d_vel,
                        new_t_obs_ns=d_tns,
                        new_obj_id=d_oid,
                        active_deformable_ids=act_def_oids,
                    )
                else:
                    act_def_oids = {
                        r.obj_id for r in self.registry.records.values() if r.deformable
                    }
                    self.nonrigid.update(ts_now_ns, active_deformable_ids=act_def_oids)

                if bool(is_rig_pt.any()):
                    ri = torch.nonzero(is_rig_pt, as_tuple=False).squeeze(1)
                    pw_r, rgb_r, rad_r, b_r, t_obs_r = pw[ri], rgb[ri], rad[ri], b[ri], t_obs[ri]
                    tid_r = tid_pt[ri]
                    dt = (t_obs_r.double() - self.t_ref[tid_r]).float()
                    centre = self.c[tid_r] + self.v[tid_r] * dt[:, None]
                    R_obs = _rz(self.w[tid_r] * dt) @ self.R[tid_r]
                    local = torch.einsum("nji,nj->ni", R_obs, pw_r - centre)
                    if self.ground_clear_m > 0 and has_half:
                        okg = local[:, 2] > -boxes.half[b_r][:, 2] + self.ground_clear_m
                        local, rgb_r, rad_r, tid_r, t_obs_r = (
                            local[okg],
                            rgb_r[okg],
                            rad_r[okg],
                            tid_r[okg],
                            t_obs_r[okg],
                        )
                    if local.shape[0] > 0:
                        t_obs_ns_r = torch.round(t_obs_r.double() * 1e9).long()
                        gen_r = self.slot_gen_t[tid_r]
                        oid_r = self.obj_id_t[tid_r]
                        mv_slots = self.v.norm(dim=1) > 1.0
                        self.store.insert_canonical(
                            local,
                            rgb_r,
                            rad_r,
                            tid_r,
                            gen_r,
                            oid_r,
                            t_obs_ns_r,
                            slot_moving=mv_slots,
                            slot_len_x=self.len_x,
                            slot_last_seen=self.last_seen,
                            t_now=float(t_now),
                        )
                    else:
                        mv_slots = self.v.norm(dim=1) > 1.0
                        z3 = torch.zeros((0, 3), device=self.dev)
                        z1 = torch.zeros((0,), device=self.dev)
                        zl = torch.zeros((0,), dtype=torch.long, device=self.dev)
                        self.store.insert_canonical(
                            z3,
                            z3,
                            z1,
                            zl,
                            zl,
                            zl,
                            zl,
                            slot_moving=mv_slots,
                            slot_len_x=self.len_x,
                            slot_last_seen=self.last_seen,
                            t_now=float(t_now),
                        )
            else:
                act_def_oids = {r.obj_id for r in self.registry.records.values() if r.deformable}
                self.nonrigid.update(ts_now_ns, active_deformable_ids=act_def_oids)
                mv_slots = self.v.norm(dim=1) > 1.0
                z3 = torch.zeros((0, 3), device=self.dev)
                z1 = torch.zeros((0,), device=self.dev)
                zl = torch.zeros((0,), dtype=torch.long, device=self.dev)
                self.store.insert_canonical(
                    z3,
                    z3,
                    z1,
                    zl,
                    zl,
                    zl,
                    zl,
                    slot_moving=mv_slots,
                    slot_len_x=self.len_x,
                    slot_last_seen=self.last_seen,
                    t_now=float(t_now),
                )
        else:
            _, retired_recs = self.registry.observe_batch((), (), (), ts_ns=ts_now_ns)
            self.ids = {r.source_uid: r.slot_idx for r in self.registry.records.values()}
            for rr in retired_recs:
                self.motion_tracker.remove(rr.obj_id)
            self.store.purge_stale_slots(
                self.registry.slot_owner, self.registry.slot_gens, self.deform
            )
            act_def_oids = {r.obj_id for r in self.registry.records.values() if r.deformable}
            self.nonrigid.update(ts_now_ns, active_deformable_ids=act_def_oids)
            mv_slots = self.v.norm(dim=1) > 1.0
            z3 = torch.zeros((0, 3), device=self.dev)
            z1 = torch.zeros((0,), device=self.dev)
            zl = torch.zeros((0,), dtype=torch.long, device=self.dev)
            self.store.insert_canonical(
                z3,
                z3,
                z1,
                zl,
                zl,
                zl,
                zl,
                slot_moving=mv_slots,
                slot_len_x=self.len_x,
                slot_last_seen=self.last_seen,
                t_now=float(t_now),
            )
        return carve_events

    def solid_mask(self, cell: float = 0.05) -> torch.Tensor:
        return self.store.solid_mask(cell=cell)

    def gather(self, t: float, max_extrap_s: float | None = None) -> Gaussians:
        g_rig = _objects_at(
            t,
            self.store.local,
            self.store.rgb,
            self.store.radius,
            self.store.tid,
            self.c,
            self.R,
            self.v,
            self.t_ref,
            self.w,
            max_extrap_s=max_extrap_s,
        )
        g_nr = self.nonrigid.gather_at(t, max_extrap_s=max_extrap_s)
        return _cat(g_rig, g_nr) if len(g_nr) > 0 else g_rig

    def completed(self) -> tuple:
        """Return `(local, rgb, radius, tid)` for rigid objects keeping symmetry completion separate internally."""
        is_rigid_slot = ~self.deform
        loc, rgb, rad, tid, _oid, _qk = self.store.completed_observed_plus_mirror(
            is_rigid_slot, symmetry=True
        )
        return (loc, rgb, rad, tid)

    def build_dynamic_snapshot(
        self,
        scene_version: int,
        input_version: int,
        t_ref_ns: int,
        t_ref: float,
        symmetry: bool = False,
        max_extrapolation_s: float = 0.5,
        completion_counts: dict[int, int] | None = None,
    ):
        """Construct an immutable `DynamicSceneSnapshot` decoupled from mutable ObjectMemory tensors."""
        from types import MappingProxyType
        from reality_view.reconstruction.dynamic.occlusion import VisibilityState
        from reality_view.reconstruction.dynamic.snapshot import (
            DynamicObjectSnapshot,
            DynamicSceneSnapshot,
        )

        is_rigid_slot = ~self.deform
        loc, rgb, rad, tid, oid_pts, qk_pts = self.store.completed_observed_plus_mirror(
            is_rigid_slot, symmetry=symmetry
        )
        pt_gen = (
            self.slot_gen_t[tid]
            if len(tid) > 0
            else torch.zeros(0, dtype=torch.long, device=self.dev)
        )
        observed_tuple = (
            loc.detach(),
            rgb.detach(),
            rad.detach(),
            tid.detach(),
            self.c.detach(),
            self.R.detach(),
            self.v.detach(),
            self.t_ref.detach(),
            self.w.detach(),
            pt_gen.detach(),
            oid_pts.detach(),
            qk_pts.detach(),
            self.render_mask_t.detach(),
            self.slot_gen_t.detach(),
        )

        # Aggregate per-object counts without touching GPU scalars repeatedly
        obs_cnts: dict[int, int] = {}
        comp_cnts: dict[int, int] = dict(completion_counts or {})
        if len(oid_pts) > 0:
            is_comp = qk_pts == int(ObservationQuality.COMPLETED)
            o_np = oid_pts.detach().cpu().numpy()
            c_np = is_comp.detach().cpu().numpy()
            for o_i in np.unique(o_np).tolist() if False else set(o_np.tolist()):
                m = o_np == o_i
                n_c = int(c_np[m].sum())
                obs_cnts[int(o_i)] = int(m.sum()) - n_c
                comp_cnts[int(o_i)] = comp_cnts.get(int(o_i), 0) + n_c

        cov_map = self.store._coverage_cache
        objs: list[DynamicObjectSnapshot] = []
        own_counts: dict[str, int] = {}
        for rec in self.registry.records.values():
            mst = self.motion_tracker.latest_state(rec.obj_id)
            if mst is None:
                continue
            vis_rec = self._last_visibility.get(rec.obj_id)
            vis_state = vis_rec.state if vis_rec is not None else VisibilityState.OBSERVED
            should_render = bool(vis_rec.should_render) if vis_rec is not None else True
            own_kind = self._last_ownership.get(
                rec.obj_id,
                OwnershipKind.NONRIGID_TRANSIENT if rec.deformable else OwnershipKind.DYNAMIC_RIGID,
            )
            own_counts[own_kind.value] = own_counts.get(own_kind.value, 0) + 1
            objs.append(
                DynamicObjectSnapshot(
                    obj_id=rec.obj_id,
                    slot_idx=rec.slot_idx,
                    slot_gen=rec.slot_gen,
                    session_id=rec.session_id,
                    source_uid=rec.source_uid,
                    category=rec.category,
                    deformable=rec.deformable,
                    lifecycle=rec.lifecycle,
                    visibility=vis_state,
                    ownership=own_kind,
                    motion=mst,
                    coverage=float(cov_map.get(rec.obj_id, 0.0)),
                    n_observed_pts=obs_cnts.get(rec.obj_id, 0),
                    n_completed_pts=comp_cnts.get(rec.obj_id, 0),
                    should_render=should_render,
                    source_mode=rec.source_mode,
                )
            )

        nr_snap = self.nonrigid.snapshot(t_ref_ns) if len(self.nonrigid) > 0 else None
        return DynamicSceneSnapshot(
            scene_version=int(scene_version),
            input_version=int(input_version),
            t_ref_ns=int(t_ref_ns),
            t_ref=float(t_ref),
            objects=tuple(objs),
            pinned_slot_gens=self.registry.active_slot_gens(),
            observed_tuple=observed_tuple,
            nonrigid_snapshot=nr_snap,
            max_extrapolation_s=float(max_extrapolation_s),
            ownership_summary=MappingProxyType(own_counts),
        )


def _objects_at(
    t, local, rgb, radius, tid, c, R, v, t_ref, w=None, max_extrap_s: float | None = None
) -> Gaussians:
    dt = (t - t_ref[tid]).float()
    if max_extrap_s is not None and max_extrap_s > 0.0 and dt.numel():
        dt = dt.clamp(max=float(max_extrap_s))
    centre = c[tid] + v[tid] * dt[:, None]
    Rt = (
        R[tid] if w is None else _rz(w[tid] * dt) @ R[tid]
    )  # turning cars keep turning between boxes
    return Gaussians(torch.einsum("nij,nj->ni", Rt, local) + centre, rgb, radius)


@dataclass(frozen=True)
class MapSnapshot:
    """Immutable view of the map for the render thread (tensors are never modified in place)."""

    static: Gaussians
    objects: tuple
    transient: Gaussians

    def gather(self, t: float, max_extrap_s: float | None = None) -> tuple[Gaussians, int, int]:
        obj = _cat(_objects_at(t, *self.objects, max_extrap_s=max_extrap_s), self.transient)
        return _cat(self.static, obj), len(self.static), len(obj)


class StreamingGaussianMap:
    def __init__(
        self,
        device: torch.device,
        voxel_m: float = 0.12,
        max_static: int = 2_000_000,
        max_range_m: float = 100.0,
        max_age_s: float = 30.0,
        fuse_min_obs: int = 1,
        min_show: int = 1,
        symmetry: bool = False,
        keep: str = "newest",
        object_voxel_m: float = 0.06,
        color_fuse: bool = False,
        min_neighbors: int = 0,
        neighbor_cell_m: float = 0.25,
        object_refresh_m: float = 0.0,
    ):
        """fuse_min_obs = 1: newest observation wins per voxel (accurate LiDAR-grade depth).
        fuse_min_obs > 1: voxels average all observations and are only shown once that many separate
        updates agreed (rejects single-frame flying pixels from noisy learned depth)."""
        self.dev = device
        # keep="newest": the latest observation wins per voxel. keep="best": the sharpest one (smallest footprint =
        # closest, highest-resolution view) wins, so a surface only gets sharper as the car approaches and never
        # degrades to a far / oblique view as it drives away (stable colours: a persistent world, not re-stitching)
        self.keep = keep
        # color_fuse: a voxel's colour = quality-weighted mean of all near-best observations (several cameras /
        # moments) instead of one observation: no exposure blotches between neighbouring voxels, less shimmer
        self.color_fuse = color_fuse
        self.cw = torch.zeros(0, device=device)  # accumulated colour weight per static Gaussian
        self.min_obs = fuse_min_obs
        # floater filter: hide static Gaussians whose coarse cell (and its 26 neighbours) hold fewer than
        # min_neighbors Gaussians: isolated flying pixels at depth edges, wires and tree fringe in the sky
        self.min_nb, self.nb_cell = min_neighbors, neighbor_cell_m
        self.shadow_free_ground = False
        self.archive = None  # list of archived point chunks when enable_archive() was called
        self.ground_q_floor = 0.0
        self.min_show = (
            min_show  # show a voxel only after this many updates observed it (no one-off streaks)
        )
        self.symmetry = symmetry  # mirror-complete rigid objects (vehicles) for 360-degree shape
        self.voxel = voxel_m
        self.max_static = max_static
        self.max_range = max_range_m
        self.max_age = max_age_s
        empty = torch.zeros(0, 3, device=device)
        self.static = Gaussians(empty, empty.clone(), torch.zeros(0, device=device))
        self.t_seen = torch.zeros(0, dtype=torch.float64, device=device)
        self.n_obs = torch.zeros(0, device=device)
        self.n_ghost = torch.zeros(0, device=device)
        self.q = torch.zeros(
            0, device=device
        )  # raw footprint (m) of the kept observation: smaller = sharper view
        self.objects = ObjectMemory(device, voxel_m=object_voxel_m)
        self.objects.refresh_m = object_refresh_m
        self.transient = Gaussians(
            empty.clone(), empty.clone(), torch.zeros(0, device=device)
        )  # replaced per update
        # W70 persistence: a coarse cell (1 m x 1 m x 0.25 m) becomes permanent only after it stayed occupied for
        # persist_s without a gap; until then its points are shown for the moment they are observed only. A moving
        # thing with no box (cars beyond annotation range, anything unlabelled) leaves each cell within a fraction of
        # a second, so it can never write a trail into the map. Category-free, causal.
        self.persist_s, self.persist_gap = 0.0, 0.35
        self._pk = torch.zeros(0, dtype=torch.long, device=device)
        self._pt0 = torch.zeros(0, dtype=torch.float64, device=device)
        self._pt1 = torch.zeros(0, dtype=torch.float64, device=device)
        self._pconf = torch.zeros(0, dtype=torch.bool, device=device)
        self._t_ins = -1e9
        # W72 level of detail: the voxel a point lives in matches the footprint of the view it came from
        # (voxel * 2^level). With one fixed 2.5 cm voxel, anything seen from > ~15 m almost never hit the same voxel
        # twice, so it was never confirmed (min_show) and never drawn: 70 % of the stored map was invisible, the
        # 40 M cap was full after 3 s and the cap then deleted the oldest CONFIRMED areas (the road and buildings
        # we had passed). Coarse points give way to finer ones of the same surface, never the other way round.
        self.lod, self.lod_max = False, 6
        self.lvl = torch.zeros(0, dtype=torch.long, device=device)
        self.unconfirmed_keep_s = 0.5
        self._n_ins = 0
        # W73 speed: every map operation ran over all stored points every tick (sort, carve, gates: ~1.5 s at 40 M).
        # Points seen from close that are now > freeze_m from the car cannot get better (keep = best) and nothing
        # observes them closely any more: they move to a frozen store that is only rendered. New (far) observations
        # of a frozen cell are dropped at insert (immutable memory), observations of its holes still go in.
        self.freeze_m = 0.0
        self.frozen = Gaussians(
            torch.zeros(0, 3, device=device),
            torch.zeros(0, 3, device=device),
            torch.zeros(0, device=device),
        )
        self._fz_keys = torch.zeros(0, dtype=torch.long, device=device)
        self._ver, self._vis_ver, self._vis = 0, -1, None
        self._fz_edge: list = []
        # r4 sky vote: how often a stored point was looked at, and how often the camera saw SKY where it should be
        self.n_look = torch.zeros(0, device=device)
        self.n_skyv = torch.zeros(0, device=device)
        # far (AI-depth) points: tracked separately so horizon views disappear cleanly once stale
        self.farflag = torch.zeros(0, dtype=torch.bool, device=device)
        self._archive_txn = False
        self._archive_txn_id: int | None = None
        self._archive_staging: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._archive_policy = "lossless"
        self._archive_spill_dir = None
        self._archive_spill_files: list = []
        self._archive_spilled_chunks = 0
        self._archive_spilled_points = 0
        self._archive_dropped = 0
        self._archive_dropped_points = 0
        self._archive_drop_reason: str | None = None
        self._max_archive_chunks = 256
        self._archive_error: BaseException | None = None
        self._archive_lock = threading.Lock()
        self._archive_cond = threading.Condition(self._archive_lock)
        self._archive_state = "CLOSED"
        self._archive_inflight_enqueues = 0
        self._archive_txn_seq = itertools.count(1)
        self._archive_committed_order: deque[int] = deque(maxlen=4096)
        self._archive_committed_set: set[int] = set()
        self._archive_pending_txns: set[int] = set()
        self._archive_batches_committed = 0
        self._archive_batches_done = 0
        self._archive_points_committed = 0
        self._archive_points_persisted = 0
        self._archive_stop_requested = False
        self._archive_closing = False
        self._archive_closed = False
        self._archive_closed_cleanly = False
        self._archive_close_error: str | None = None
        self._archive_worker_done = threading.Event()
        self.spatial_map: Any = None
        self.residency_mgr: Any = None
        self.world_store: Any = None
        self.static_protector = SpatialStaticProtector()
        self.dynamic_recorder: Any = None

    def attach_spatial_world(
        self,
        world_dir: str | None = None,
        chunk_size_m: float = 32.0,
        max_gpu_bytes: int = 768 * 1024 * 1024,
        max_cpu_bytes: int = 1024 * 1024 * 1024,
        scene_id: str = "live_session",
        continue_existing: bool = False,
        verify_checksums: bool = True,
    ):
        """Attach a spatial mapping SpatialChunkMap + L1/L2/L3 HierarchicalResidencyManager (+ optional SSD store)."""
        from reality_view.mapping.spatial.chunk import SpatialChunkMap
        from reality_view.mapping.spatial.coords import WorldOriginRef
        from reality_view.mapping.spatial.persistence import PersistentWorldStore
        from reality_view.mapping.spatial.residency import HierarchicalResidencyManager

        store = PersistentWorldStore(world_dir) if world_dir is not None else None
        if store is not None and continue_existing and store.manifest_path.exists():
            smap = store.load_world(load_payloads=False, verify_checksums=verify_checksums)
            smap.freeze_preloaded_prior()
            from reality_view.reconstruction.dynamic.persistence import DynamicWorldReader

            if (store.root / "dynamic" / "index.json").exists():
                dyn_reader = DynamicWorldReader(store.root, verify_checksums=verify_checksums)
                seed = dyn_reader.continuation_seed()
                self.objects.registry.next_obj_id = max(
                    self.objects.registry.next_obj_id,
                    int(seed.get("next_obj_id", 1)),
                )
        else:
            smap = SpatialChunkMap(
                chunk_size_m=chunk_size_m,
                voxel_m=self.voxel,
                keep=self.keep,
                color_fuse=self.color_fuse,
                world_ref=WorldOriginRef(scene_id=scene_id),
            )
        rmgr = HierarchicalResidencyManager(
            smap,
            store=store,
            dev=self.dev,
            max_gpu_bytes=max_gpu_bytes,
            max_cpu_bytes=max_cpu_bytes,
        )
        if continue_existing and len(smap.chunks) > 0:
            rmgr.seed_from_map(persist_if_over_cpu_budget=True)
        self._spatial_archived_keys: set = set(smap.chunks.keys()) if continue_existing else set()
        self._spatial_live_keys: set = set()
        self._spatial_newly_archived: set = set()
        self.spatial_map = smap
        self.residency_mgr = rmgr
        self.world_store = store
        if self.dynamic_recorder is not None and hasattr(self.dynamic_recorder, "bind_spatial_map"):
            self.dynamic_recorder.bind_spatial_map(smap)
        return smap, rmgr

    def sync_static_to_spatial(
        self,
        g_delta: Gaussians | None = None,
        t_now: float | None = None,
        ground_z: float | None = None,
        only_confirmed: bool = True,
        build_lods: bool = False,
    ) -> list:
        """Sync exact GPU-filtered `visible_static()` (or delta) into the attached SpatialChunkMap."""
        if self.spatial_map is None:
            return []
        if self.dynamic_recorder is not None and hasattr(self.dynamic_recorder, "bind_spatial_map"):
            self.dynamic_recorder.bind_spatial_map(self.spatial_map)
        st = self.visible_static() if g_delta is None else g_delta
        if len(st) == 0:
            return []
        t_last = float(self._t_ins if t_now is None else t_now)
        arch = getattr(self, "_spatial_archived_keys", None)
        live = getattr(self, "_spatial_live_keys", None)
        newly_arch = set(getattr(self, "_spatial_newly_archived", ()))
        if hasattr(self, "_spatial_newly_archived"):
            self._spatial_newly_archived.clear()
        return self.spatial_map.replace_or_merge_visible_window(
            st.xyz,
            (st.rgb.clamp(0, 1) * 255).byte(),
            st.radius.half(),
            t_now=t_last,
            archived_chunks=arch,
            live_keys=live,
            build_lods=build_lods,
            newly_archived=newly_arch,
        )

    def spatial_stats(self) -> dict | None:
        if self.residency_mgr is not None:
            return self.residency_mgr.stats()
        if self.spatial_map is not None:
            return {
                "total_chunks": len(self.spatial_map.chunks),
                "total_points": self.spatial_map.total_points(),
            }
        return None

    def close_spatial(self, save_dirty: bool = True) -> None:
        if (
            save_dirty
            and self.spatial_map is not None
            and not getattr(self.spatial_map, "_in_txn", False)
        ):
            self.spatial_map.flush_archived_tails(build_lods=(self.world_store is not None))
        if self.residency_mgr is not None:
            if save_dirty and self.world_store is not None:
                self.residency_mgr.flush_dirty_to_l3(build_lods=True)
            self.residency_mgr.close()
        elif save_dirty and self.world_store is not None and self.spatial_map is not None:
            self.world_store.save_world(self.spatial_map, build_lods=True)

    def checkpoint(self) -> dict:
        """O(1) Copy-on-Write transaction checkpoint (zero deep copy of static map tensors or chunk payloads)."""
        return {
            "static": self.static,
            "t_seen": self.t_seen,
            "n_obs": self.n_obs,
            "n_ghost": self.n_ghost,
            "q": self.q,
            "cw": self.cw,
            "lvl": self.lvl,
            "farflag": self.farflag,
            "n_look": self.n_look,
            "n_skyv": self.n_skyv,
            "transient": self.transient,
            "frozen": self.frozen,
            "_fz_keys": self._fz_keys,
            "_fz_edge": list(self._fz_edge),
            "_pk": self._pk,
            "_pt0": self._pt0,
            "_pt1": self._pt1,
            "_pconf": self._pconf,
            "_t_ins": self._t_ins,
            "_n_ins": self._n_ins,
            "_n_cull": getattr(self, "_n_cull", 0),
            "_ver": self._ver,
            "_vis_ver": self._vis_ver,
            "_vis": self._vis,
            "_archive_txn": self._archive_txn,
            "_archive_txn_id": self._archive_txn_id,
            "_archive_staging": list(self._archive_staging),
            "objects": self.objects.checkpoint(),
            "_spatial_archived_keys": set(getattr(self, "_spatial_archived_keys", ())),
            "_spatial_live_keys": set(getattr(self, "_spatial_live_keys", ())),
            "_spatial_newly_archived": set(getattr(self, "_spatial_newly_archived", ())),
            "static_protector": self.static_protector.checkpoint(),
        }

    def begin_transaction(self, txn_id: int | None = None) -> dict:
        """Start a staged map + spatial transaction, deferring archive enqueue and L1/L2 commit until commit."""
        self._archive_txn = True
        self._archive_txn_id = int(txn_id) if txn_id is not None else next(self._archive_txn_seq)
        self._archive_staging = []
        if self.spatial_map is not None:
            self.spatial_map.begin_transaction(txn_id=int(self._archive_txn_id))
        return self.checkpoint()

    @staticmethod
    def _validate_archive_chunk(item: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not isinstance(item, tuple) or len(item) != 3:
            raise ValueError(f"invalid archive chunk tuple: {type(item).__name__}")
        x, c, r = item
        if x.ndim != 2 or x.shape[1] != 3 or c.ndim != 2 or c.shape[1] != 3 or r.ndim != 1:
            raise ValueError(
                f"invalid archive chunk shapes: x={tuple(x.shape)} c={tuple(c.shape)} r={tuple(r.shape)}"
            )
        if len(x) != len(c) or len(x) != len(r):
            raise ValueError(f"mismatched archive chunk lengths: {len(x)} vs {len(c)} vs {len(r)}")
        if len(x) > 0 and (not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(r).all())):
            raise ValueError("non-finite archive coordinates or radii")
        return (x.detach().clone(), c.detach().clone(), r.detach().clone())

    def commit_transaction(self) -> None:
        """Atomically validate, bind to txn_id, and commit archive batches together with spatial map + residency."""
        items = list(self._archive_staging)
        txn_id = self._archive_txn_id
        self._archive_txn = False
        self._archive_txn_id = None
        self._archive_staging = []
        if self.archive is not None and items:
            if txn_id is None:
                txn_id = next(self._archive_txn_seq)
            with self._archive_cond:
                if self._archive_state != "OPEN":
                    raise RuntimeError(
                        f"archive cannot accept commit in state={self._archive_state}"
                    )
                if txn_id in self._archive_committed_set or txn_id in self._archive_pending_txns:
                    raise RuntimeError(f"duplicate archive commit for txn_id={txn_id}")
            # Validate and isolate every chunk BEFORE entering admission/worker queue (zero partial batch enqueue).
            prepared = tuple(self._validate_archive_chunk(it) for it in items)
            pts_total = sum(int(ch[0].shape[0]) for ch in prepared)
            payload = ("__TXN_BATCH__", int(txn_id), prepared)
            self._enqueue_archive_item(payload, txn_id=int(txn_id), n_points=pts_total)
        if self.spatial_map is not None and getattr(self.spatial_map, "_in_txn", False):
            self.spatial_map.commit_transaction()

    def restore(self, ckpt: dict) -> None:
        """Atomically roll back all map, spatial chunk map, residency, and object memory state to `ckpt`."""
        self._archive_txn = False
        self._archive_txn_id = None
        self._archive_staging = []
        self.static = ckpt["static"]
        self.t_seen = ckpt["t_seen"]
        self.n_obs = ckpt["n_obs"]
        self.n_ghost = ckpt["n_ghost"]
        self.q = ckpt["q"]
        self.cw = ckpt["cw"]
        self.lvl = ckpt["lvl"]
        self.farflag = ckpt["farflag"]
        self.n_look = ckpt["n_look"]
        self.n_skyv = ckpt["n_skyv"]
        self.transient = ckpt["transient"]
        self.frozen = ckpt["frozen"]
        self._fz_keys = ckpt["_fz_keys"]
        self._fz_edge = list(ckpt["_fz_edge"])
        self._pk = ckpt["_pk"]
        self._pt0 = ckpt["_pt0"]
        self._pt1 = ckpt["_pt1"]
        self._pconf = ckpt["_pconf"]
        self._t_ins = ckpt["_t_ins"]
        self._n_ins = ckpt["_n_ins"]
        self._n_cull = ckpt["_n_cull"]
        self._ver = ckpt["_ver"]
        self._vis_ver = ckpt["_vis_ver"]
        self._vis = ckpt["_vis"]
        self.objects.restore(ckpt["objects"])
        if "_spatial_archived_keys" in ckpt:
            self._spatial_archived_keys = set(ckpt["_spatial_archived_keys"])
        if "_spatial_live_keys" in ckpt:
            self._spatial_live_keys = set(ckpt["_spatial_live_keys"])
        if "_spatial_newly_archived" in ckpt:
            self._spatial_newly_archived = set(ckpt["_spatial_newly_archived"])
        if self.spatial_map is not None and getattr(self.spatial_map, "_in_txn", False):
            self.spatial_map.rollback_transaction()
        if "static_protector" in ckpt:
            self.static_protector.restore(ckpt["static_protector"])

    def _record_committed_batch_locked(self, txn_id: int | None, n_points: int) -> None:
        if txn_id is not None:
            self._archive_pending_txns.discard(int(txn_id))
            if len(self._archive_committed_order) >= self._archive_committed_order.maxlen:
                evicted = self._archive_committed_order.popleft()
                self._archive_committed_set.discard(evicted)
            self._archive_committed_order.append(int(txn_id))
            self._archive_committed_set.add(int(txn_id))
        self._archive_batches_committed += 1
        self._archive_points_committed += int(n_points)

    def _record_committed_batch(self, txn_id: int | None, n_points: int) -> None:
        with self._archive_cond:
            self._record_committed_batch_locked(txn_id, n_points)

    def _enqueue_archive_item(
        self,
        item: Any,
        txn_id: int | None = None,
        n_points: int | None = None,
    ) -> None:
        import queue
        import time

        q = getattr(self, "_archive_q", None)
        if isinstance(item, tuple) and len(item) == 3 and item[0] == "__TXN_BATCH__":
            pts = sum(int(ch[0].shape[0]) for ch in item[2]) if n_points is None else int(n_points)
            tid = int(item[1]) if txn_id is None else int(txn_id)
        else:
            pts = int(item[0].shape[0]) if n_points is None else int(n_points)
            tid = txn_id

        with self._archive_cond:
            if tid is not None and (
                tid in self._archive_committed_set or tid in self._archive_pending_txns
            ):
                raise RuntimeError(f"duplicate archive commit for txn_id={tid}")
            if (
                q is None
                or self._archive_state != "OPEN"
                or getattr(self, "_archive_closed", False)
                or getattr(self, "_archive_closing", False)
            ):
                raise RuntimeError(f"archive queue unavailable in state={self._archive_state}")
            err = getattr(self, "_archive_error", None)
            if err is not None:
                self._archive_state = "FAILED"
                raise RuntimeError(f"archive worker previously failed: {err}") from err
            if tid is not None:
                self._archive_pending_txns.add(tid)
            self._archive_inflight_enqueues += 1

        wait_budget = 10.0 if self._archive_policy == "lossless" else 1.0
        deadline = time.perf_counter() + wait_budget
        enqueued = False
        try:
            while True:
                with self._archive_cond:
                    err_now = getattr(self, "_archive_error", None)
                    if err_now is not None or self._archive_state == "FAILED":
                        self._archive_state = "FAILED"
                        raise RuntimeError(
                            f"archive worker failed during commit: {err_now}"
                        ) from err_now
                try:
                    q.put(item, timeout=0.05)
                    enqueued = True
                    break
                except queue.Full as exc:
                    if time.perf_counter() >= deadline:
                        with self._archive_cond:
                            self._archive_dropped += 1
                            self._archive_dropped_points += pts
                            self._archive_drop_reason = f"queue_full:{type(exc).__name__}"
                            if self._archive_policy == "lossless":
                                self._archive_state = "FAILED"
                                if self._archive_error is None:
                                    self._archive_error = RuntimeError(
                                        f"lossless archive enqueue timed out ({pts} pts)"
                                    )
                                raise RuntimeError(
                                    f"lossless archive enqueue failed ({pts} pts): {exc}"
                                ) from exc
                        return
                except Exception as exc:
                    with self._archive_cond:
                        self._archive_dropped += 1
                        self._archive_dropped_points += pts
                        self._archive_drop_reason = f"queue_err:{type(exc).__name__}"
                        if self._archive_policy == "lossless":
                            self._archive_state = "FAILED"
                            if self._archive_error is None:
                                self._archive_error = exc
                            raise RuntimeError(
                                f"lossless archive enqueue failed ({pts} pts): {exc}"
                            ) from exc
                    return

            if enqueued:
                with self._archive_cond:
                    err_after = getattr(self, "_archive_error", None)
                    if err_after is not None or self._archive_state == "FAILED":
                        self._archive_state = "FAILED"
                        raise RuntimeError(
                            f"archive worker failed during commit: {err_after}"
                        ) from err_after
                    self._record_committed_batch_locked(tid, pts)
        finally:
            with self._archive_cond:
                if tid is not None and not enqueued:
                    self._archive_pending_txns.discard(tid)
                self._archive_inflight_enqueues = max(0, self._archive_inflight_enqueues - 1)
                self._archive_cond.notify_all()

    @staticmethod
    def _pkey(xyz: torch.Tensor) -> torch.Tensor:
        ix = torch.floor(xyz[:, 0]).long() + (1 << 20)
        iy = torch.floor(xyz[:, 1]).long() + (1 << 20)
        iz = (torch.floor(xyz[:, 2] / 0.25).long() + (1 << 11)).clamp(0, (1 << 12) - 1)
        return (ix << 34) | (iy << 12) | iz

    def _persist_update(self, xyz: torch.Tensor, t: float) -> None:
        k = torch.unique(self._pkey(xyz))
        if self._pk.numel():
            pos = torch.searchsorted(self._pk, k).clamp(max=self._pk.numel() - 1)
            old = self._pk[pos] == k
            i = pos[old]
            t0, t1, cf = self._pt0.clone(), self._pt1.clone(), self._pconf.clone()
            t0[i] = torch.where(t - t1[i] > self.persist_gap, torch.full_like(t0[i], t), t0[i])
            t1[i] = t
            cf[i] |= (t - t0[i]) >= self.persist_s
            kn = k[~old]
        else:
            t0, t1, cf, kn = self._pt0, self._pt1, self._pconf, k
        if kn.numel():
            tn = torch.full((kn.numel(),), t, dtype=torch.float64, device=self.dev)
            allk = torch.cat([self._pk, kn])
            o = torch.argsort(allk)
            self._pk = allk[o]
            t0, t1 = torch.cat([t0, tn])[o], torch.cat([t1, tn])[o]
            cf = torch.cat([cf, torch.zeros(kn.numel(), dtype=torch.bool, device=self.dev)])[o]
        self._pt0, self._pt1, self._pconf = t0, t1, cf
        if self._pk.numel() > 6_000_000:  # forget cells not seen for max_age
            keep = (t - self._pt1) < self.max_age
            self._pk, self._pt0, self._pt1, self._pconf = (
                self._pk[keep],
                self._pt0[keep],
                self._pt1[keep],
                self._pconf[keep],
            )
        self._t_ins = t

    def _persistent(self, xyz: torch.Tensor) -> torch.Tensor:
        if self._pk.numel() == 0:
            return torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
        k = self._pkey(xyz)
        pos = torch.searchsorted(self._pk, k).clamp(max=self._pk.numel() - 1)
        return (self._pk[pos] == k) & self._pconf[pos]

    def _keys(self, xyz: torch.Tensor, lvl: torch.Tensor | int | None = None) -> torch.Tensor:
        if lvl is None:
            ijk = torch.floor(xyz / self.voxel).long() + _OFF
            ijk = ijk.clamp(0, _MASK)
            return (ijk[:, 0] << (2 * _BITS)) | (ijk[:, 1] << _BITS) | ijk[:, 2]
        if isinstance(lvl, int):
            size, lv = self.voxel * (1 << lvl), lvl
            ijk = (torch.floor(xyz / size).long() + _OFF).clamp(0, _MASK)
        else:
            size, lv = self.voxel * torch.pow(2.0, lvl.float()), lvl
            ijk = (torch.floor(xyz / size[:, None]).long() + _OFF).clamp(0, _MASK)
        return (lv << (3 * _BITS)) | (ijk[:, 0] << (2 * _BITS)) | (ijk[:, 1] << _BITS) | ijk[:, 2]

    @staticmethod
    def _fzkey(xyz: torch.Tensor, cell: float = 0.4) -> torch.Tensor:
        ijk = (torch.floor(xyz / cell).long() + (1 << 19)).clamp(0, (1 << 20) - 1)
        return (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]

    def freeze(self, ego_xyz: torch.Tensor) -> int:
        """Move settled, close-seen points beyond freeze_m into the frozen store. Returns how many."""
        if self.freeze_m <= 0 or len(self.static) == 0:
            return 0
        d = torch.linalg.norm(self.static.xyz[:, :2] - ego_xyz[:2], dim=1)
        far_ok = (
            ~self.farflag
            if self.farflag.shape[0] == len(self.static)
            else torch.ones_like(d, dtype=torch.bool)
        )
        cand = (
            (d > self.freeze_m) & far_ok & (self._lvl_ok() <= 1)
        )  # <= 5 cm voxels: seen from within ~40 m, i.e. passed
        if int(cand.sum()) < 200_000:
            return 0
        vis = self._visible_mask()
        mv = cand & vis
        n = int(mv.sum())
        if n:
            i = torch.nonzero(mv).squeeze(1)
            self.frozen = _cat(
                self.frozen,
                Gaussians(self.static.xyz[i], self.static.rgb[i], self.static.radius[i]),
            )
            self._fz_keys = torch.unique(
                torch.cat([self._fz_keys, self._fzkey(self.static.xyz[i])])
            )
            self._fz_edge = (self._fz_edge + [self.static.xyz[i]])[-4:]
        drop = mv | (
            cand & ~vis & (d > self.freeze_m + 20.0) & False
        )  # never-shown leftovers far behind: gone
        self._take_idx(torch.nonzero(~drop).squeeze(1))
        fd = torch.linalg.norm(self.frozen.xyz[:, :2] - ego_xyz[:2], dim=1) < self.max_range
        if not bool(fd.all()):
            self.frozen = _take(self.frozen, torch.nonzero(fd).squeeze(1))
        return n

    def _lvl_ok(self) -> torch.Tensor:
        if self.lvl.shape[0] != len(self.static):
            self.lvl = torch.zeros(len(self.static), dtype=torch.long, device=self.dev)
        return self.lvl

    def _lod_suppress(self) -> int:
        """Drop coarse points whose cell holds a confirmed finer point (the same surface seen from closer)."""
        lvl = self._lvl_ok()
        need = max(self.min_obs, self.min_show)
        conf = self.n_obs >= need
        lvl_counts = torch.bincount(
            lvl.clamp(min=0, max=self.lod_max), minlength=self.lod_max + 1
        ).tolist()
        bad = torch.zeros(len(self.static), dtype=torch.bool, device=self.dev)
        for L in range(1, self.lod_max + 1):
            if lvl_counts[L] == 0:
                continue
            ci = torch.nonzero(lvl == L).squeeze(1)
            fi = torch.nonzero((lvl < L) & conf).squeeze(1)
            if ci.numel() == 0 or fi.numel() == 0:
                continue
            # neighbourhood = a cell 4x the coarse voxel: a far view's depth is off by more than its own voxel, so
            # its point floats just in front of / behind the surface the close view placed (dark discs on the
            # road and walls); the finer points still have to add up to half a coarse voxel's surface
            Ln = min(L + 2, 7)
            ck = self._keys(self.static.xyz[ci], Ln)
            uk, inv = torch.unique(ck, return_inverse=True)
            fk = self._keys(self.static.xyz[fi], Ln)
            pos = torch.searchsorted(uk, fk).clamp(max=uk.numel() - 1)
            # the finer points must cover at least half of the coarse cell's surface (else a hole would open
            # where the close view only caught a corner of it)
            hit = uk[pos] == fk
            fi_hit = fi[hit]
            cov = torch.zeros(uk.numel(), device=self.dev).index_add_(
                0, pos[hit], torch.pow(4.0, (lvl[fi_hit] - L).float())
            )
            bad[ci[(cov >= 0.5)[inv]]] = True
        n = int(bad.sum())
        if n:
            self._take_idx(torch.nonzero(~bad).squeeze(1))
        return n

    def _take_idx(self, idx: torch.Tensor) -> None:
        n0 = len(self.static)
        self._ver += 1
        self.static = _take(self.static, idx)
        self.t_seen = self.t_seen[idx]
        self.n_obs = self.n_obs[idx]
        self.n_ghost = self.n_ghost[idx]
        if self.q.shape[0] == n0:
            self.q = self.q[idx]
        if self.cw.shape[0] == n0:
            self.cw = self.cw[idx]
        if self.lvl.shape[0] == n0:
            self.lvl = self.lvl[idx]
        if self.farflag.shape[0] == n0:
            self.farflag = self.farflag[idx]
        if self.n_look.shape[0] == n0:
            self.n_look, self.n_skyv = self.n_look[idx], self.n_skyv[idx]

    def insert_static(self, g: Gaussians, t: float, ground_z: float | None = None) -> None:
        """ground_z (W36, keep="best"): road-level voxels keep the BRIGHTEST of their near-best-quality
        observations, so transient shadows (passing cars, people, our own car) never stay baked into the road;
        permanent shadows (buildings) have no bright observation and stay."""
        if len(g) == 0:
            return
        self._ver += 1
        if self._fz_keys.numel():  # frozen cells are immutable
            kq = self._fzkey(g.xyz)
            pos = torch.searchsorted(self._fz_keys, kq).clamp(max=self._fz_keys.numel() - 1)
            free = self._fz_keys[pos] != kq
            if not bool(free.all()):
                g = Gaussians(
                    g.xyz[free],
                    g.rgb[free],
                    g.radius[free],
                    q=g.q[free] if g.q is not None else None,
                    far=g.far[free] if g.far is not None else None,
                )
        far_new = (
            g.far if g.far is not None else torch.zeros(len(g), dtype=torch.bool, device=self.dev)
        )
        if self.persist_s > 0:
            self._persist_update(g.xyz, t)
        self._t_ins = t
        # one Gaussian survives per voxel, so it must be at least voxel-sized to keep surfaces closed
        q_new = (
            g.q if g.q is not None else g.radius.clone()
        )  # footprint on the surface: keep="best" score
        if self.lod:
            # footprint of the view on the surface: across the ray (radius / 0.7 = one pixel) x sqrt(grazing stretch)
            stretch = (q_new / g.radius.clamp(min=1e-6)).clamp(1.0, 20.0)
            foot = (
                g.radius / 0.7 * torch.sqrt(stretch).clamp(max=2.0)
            )  # foliage: depth noise, not grazing
            lv_new = (
                torch.round(torch.log2((foot / self.voxel).clamp(min=1.0)))
                .long()
                .clamp(0, self.lod_max)
            )
            g = Gaussians(
                g.xyz,
                g.rgb,
                torch.maximum(g.radius, self.voxel * 0.8 * torch.pow(2.0, lv_new.float())),
            )
        else:
            lv_new = torch.zeros(len(g), dtype=torch.long, device=self.dev)
            g = Gaussians(g.xyz, g.rgb, g.radius.clamp(min=self.voxel * 0.8))
        if self.min_obs > 1:
            self._fuse(g, t)
            return
        allg = _cat(self.static, g)
        t_all = torch.cat(
            [self.t_seen, torch.full((len(g),), t, dtype=torch.float64, device=self.dev)]
        )
        n_all = torch.cat([self.n_obs, torch.zeros(len(g), device=self.dev)])
        gh_all = torch.cat([self.n_ghost, torch.zeros(len(g), device=self.dev)])
        is_new = torch.cat(
            [
                torch.zeros(len(self.static), dtype=torch.bool, device=self.dev),
                torch.ones(len(g), dtype=torch.bool, device=self.dev),
            ]
        )
        lv_all = torch.cat([self._lvl_ok(), lv_new]) if self.lod else None
        far_old = (
            self.farflag
            if self.farflag.shape[0] == len(self.static)
            else torch.zeros(len(self.static), dtype=torch.bool, device=self.dev)
        )
        far_all = torch.cat([far_old, far_new])
        keys = self._keys(allg.xyz, lv_all) if self.lod else self._keys(allg.xyz)
        q_all = torch.cat(
            [self.q if self.q.shape[0] == len(self.static) else self.static.radius, q_new]
        )
        if (
            self.keep == "best"
        ):  # within a voxel the smallest footprint sorts last (ties: newer last)
            # Fast single-sort dedup: sort keys once; 95%+ voxels are singletons and need no score tie-break.
            keys_s, order = torch.sort(keys)
            _, inv, counts = torch.unique_consecutive(
                keys_s, return_inverse=True, return_counts=True
            )
            last = order[torch.cumsum(counts, 0) - 1]
            multi_vox = counts > 1
            mc = int(multi_vox.sum())
            has_multi = mc > 0
            dup_pt = multi_vox[inv] if has_multi else None
            pts_c = order[dup_pt] if has_multi else None
            inv_c = (
                torch.unique_consecutive(inv[dup_pt], return_inverse=True)[1] if has_multi else None
            )
            if has_multi:
                q_c = q_all[pts_c]
                isn_c = is_new[pts_c].float()
                score_c = -q_c * 1e3 + isn_c * 1e-3
                if ground_z is not None and self.shadow_free_ground:
                    qmin_c = torch.full((mc,), 1e9, device=self.dev).scatter_reduce_(
                        0, inv_c, q_c, "amin"
                    )
                    zc = allg.xyz[pts_c, 2]
                    ground_c = (zc > ground_z - 0.8) & (zc < ground_z + 0.4)
                    ok_c = ground_c & (
                        q_c <= torch.clamp(qmin_c[inv_c] * 2.0, min=self.ground_q_floor) + 1e-6
                    )
                    score_c = torch.where(
                        ok_c, 1e6 + allg.rgb[pts_c].mean(1) * 1e3 + isn_c * 1e-3, score_c
                    )
                max_sc = torch.full((mc,), -1e30, device=self.dev).scatter_reduce_(
                    0, inv_c, score_c, "amax"
                )
                cand_pt = torch.where(score_c == max_sc[inv_c], pts_c, torch.full_like(pts_c, -1))
                last[multi_vox] = torch.full(
                    (mc,), -1, dtype=torch.long, device=self.dev
                ).scatter_reduce_(0, inv_c, cand_pt, "amax")
        else:
            order = torch.argsort(
                keys * 2 + is_new.long()
            )  # within a voxel, new observations sort last
            _, inv, counts = torch.unique_consecutive(
                keys[order], return_inverse=True, return_counts=True
            )
            last = order[torch.cumsum(counts, 0) - 1]
            multi_vox = counts > 1
            mc = int(multi_vox.sum())
            has_multi = mc > 0
            dup_pt = multi_vox[inv] if has_multi else None
            pts_c = order[dup_pt] if has_multi else None
            inv_c = (
                torch.unique_consecutive(inv[dup_pt], return_inverse=True)[1] if has_multi else None
            )
        m = counts.shape[0]
        last_is_new = is_new[last]
        old_n = torch.where(
            ~last_is_new, n_all[last], torch.zeros(m, dtype=n_all.dtype, device=self.dev)
        )
        hit = last_is_new.float()
        t_seen_out = t_all[last]
        if has_multi:
            isn_mc = is_new[pts_c].float()
            old_n[multi_vox] = torch.zeros(mc, dtype=n_all.dtype, device=self.dev).index_add_(
                0, inv_c, n_all[pts_c] * (1.0 - isn_mc)
            )
            hit[multi_vox] = torch.zeros(mc, device=self.dev).scatter_reduce_(
                0, inv_c, isn_mc, "amax"
            )
            t_seen_out[multi_vox] = torch.full(
                (mc,), -1e9, dtype=torch.float64, device=self.dev
            ).scatter_reduce_(0, inv_c, t_all[pts_c], "amax")
        self.static = _take(allg, last)
        if self.color_fuse:
            cw_old = (
                self.cw
                if self.cw.shape[0] == n_all.shape[0] - len(g)
                else torch.ones(n_all.shape[0] - len(g), device=self.dev)
            )
            w_all = torch.cat([cw_old.clamp(max=6.0), torch.ones(len(g), device=self.dev)])
            wsum = w_all[last]
            if has_multi:
                w_c = w_all[pts_c]
                qo_c = q_all[pts_c].clamp(min=1e-4)
                rgb_c = allg.rgb[pts_c]
                qmin_col = torch.full((mc,), 1e9, device=self.dev).scatter_reduce_(
                    0, inv_c, qo_c, "amin"
                )
                wc = w_c * (qmin_col[inv_c] / qo_c) ** 2 * (qo_c <= qmin_col[inv_c] * 1.5).float()
                wsum_c = torch.zeros(mc, device=self.dev).index_add_(0, inv_c, wc)
                col_c = (
                    torch.zeros(mc, 3, device=self.dev).index_add_(0, inv_c, rgb_c * wc[:, None])
                    / wsum_c.clamp(min=1e-6)[:, None]
                )
                # _take(allg, last) already created a fresh rgb tensor; write col_c directly without cloning.
                self.static.rgb[multi_vox] = col_c
                wsum[multi_vox] = wsum_c
            self.cw = wsum
        self.q = q_all[last]
        # seen time = latest observation of the voxel (with keep="best" the kept one may be older)
        self.t_seen = t_seen_out
        self.n_obs = old_n + hit  # number of updates that observed this voxel (confidence)
        self.n_ghost = gh_all[last]
        self.lvl = lv_all[last] if self.lod else torch.empty(0, dtype=torch.long, device=self.dev)
        self.farflag = far_all[last]
        n_old_ = n_all.shape[0] - len(g)
        if self.n_look.shape[0] == n_old_:
            z_ = torch.zeros(len(g), device=self.dev)
            self.n_look, self.n_skyv = (
                torch.cat([self.n_look, z_])[last],
                torch.cat([self.n_skyv, z_])[last],
            )
        else:
            self.n_look, self.n_skyv = torch.zeros(len(last), device=self.dev), torch.zeros(
                len(last), device=self.dev
            )
        if self.lod:
            self._lod_suppress()
        self._n_ins += 1
        if self._n_ins % 10 == 0 and self.dev.type == "cuda":
            # Reclaim allocator fragments only when fragmentation exceeds threshold to avoid global stream stalls.
            if (
                torch.cuda.memory_reserved(self.dev) - torch.cuda.memory_allocated(self.dev)
            ) > 1536 * 1024 * 1024:
                lock = getattr(self, "_mem_lock", None)
                if lock is not None:
                    with lock:
                        torch.cuda.empty_cache()
                else:
                    torch.cuda.empty_cache()

    def _fuse(self, g: Gaussians, t: float) -> None:
        """Running average per voxel; n_obs counts separate updates that hit the voxel."""
        n_old, dev = len(self.static), self.dev
        allg = _cat(self.static, g)
        w = torch.cat(
            [self.n_obs.clamp(max=8.0), torch.ones(len(g), device=dev)]
        )  # old weight capped: adapts
        is_new = torch.cat([torch.zeros(n_old, device=dev), torch.ones(len(g), device=dev)])
        keys, inv = torch.unique(self._keys(allg.xyz), return_inverse=True)
        m = keys.shape[0]
        wsum = torch.zeros(m, device=dev).index_add_(0, inv, w)
        xyz = (
            torch.zeros(m, 3, device=dev).index_add_(0, inv, allg.xyz * w[:, None]) / wsum[:, None]
        )
        rgb = (
            torch.zeros(m, 3, device=dev).index_add_(0, inv, allg.rgb * w[:, None]) / wsum[:, None]
        )
        rad = torch.full((m,), 1e9, device=dev).scatter_reduce_(0, inv, allg.radius, "amin")
        hit = torch.zeros(m, device=dev).scatter_reduce_(0, inv, is_new, "amax")
        n_prev = (
            torch.zeros(m, device=dev).index_add_(0, inv[:n_old], self.n_obs)
            if n_old
            else torch.zeros(m, device=dev)
        )
        t_prev = torch.full((m,), -1e9, dtype=torch.float64, device=dev)
        if n_old:
            t_prev.scatter_reduce_(0, inv[:n_old], self.t_seen, "amax")
        self.static = Gaussians(xyz, rgb, rad)
        self._ver += 1
        self.q = rad.clone()
        self.n_obs = n_prev + hit
        self.n_ghost = torch.zeros(m, device=dev)
        self.t_seen = torch.where(hit > 0, torch.full_like(t_prev, t), t_prev)

    def set_transient(self, g: Gaussians, t_now_ns: int | None = None) -> None:
        """Moving-object Gaussians from the latest update only (photos-only geometry has no tracks yet)."""
        self.transient = g
        if t_now_ns is not None and hasattr(self.objects, "nonrigid"):
            self.objects.nonrigid.update(
                int(t_now_ns),
                new_xyz=g.xyz if len(g) else None,
                new_rgb=g.rgb if len(g) else None,
                new_radius=g.radius if len(g) else None,
                replace_category_free=True,
            )

    def carve_near(self, pts: torch.Tensor, cell: float = 0.4) -> int:
        """Remove static Gaussians sharing a coarse cell with any of `pts` (e.g. currently moving pixels)."""
        if pts.shape[0] == 0 or len(self.static) == 0:
            return 0

        def key(x):
            ijk = (torch.floor(x / cell).long() + (1 << 19)).clamp(0, (1 << 20) - 1)
            return (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]

        ks = torch.unique(key(pts))
        kp = key(self.static.xyz)
        pos = torch.searchsorted(ks, kp).clamp(max=ks.numel() - 1)
        return self.carve(lambda xyz: ks[pos] == kp)

    def update_objects(
        self,
        boxes,
        obs,
        t_now: float,
        views: dict | None = None,
        ego_pos=None,
        build_spatial_lods: bool = False,
    ) -> list:
        carve_events = self.objects.update(boxes, obs, t_now, views=views, ego_pos=ego_pos)
        if carve_events:
            self.static_protector.apply_carve_events(
                self, carve_events, build_lods=build_spatial_lods
            )
        return carve_events

    def ground_color(self, ego_xyz: torch.Tensor, radius_m: float = 20.0) -> torch.Tensor | None:
        """Median colour of static Gaussians on the ground near the ego car (for the ground fallback)."""
        if len(self.static) == 0:
            return None
        d = self.static.xyz - ego_xyz
        sel = (d[:, :2].norm(dim=1) < radius_m) & (d[:, 2].abs() < 0.3)
        n_sel = int(sel.sum())
        if n_sel < 100:
            return None
        rgb_sel = self.static.rgb[sel]
        if n_sel > 4096:
            rgb_sel = rgb_sel[:: max(1, n_sel // 4096)]
        return rgb_sel.median(dim=0).values

    def carve(self, inside_fn) -> int:
        """Remove static Gaussians for which inside_fn(xyz) is True (e.g. inside moving objects). Returns count."""
        if len(self.static) == 0:
            return 0
        bad = inside_fn(self.static.xyz)
        n = int(bad.sum())
        if n:
            self._take_idx(torch.nonzero(~bad).squeeze(1))
        return n

    def cull(self, ego_xyz: torch.Tensor, t: float) -> None:
        self._n_cull = getattr(self, "_n_cull", 0) + 1
        if self.freeze_m > 0 and self._n_cull % 10 == 0:
            self.freeze(ego_xyz)
        d = torch.linalg.norm(self.static.xyz[:, :2] - ego_xyz[:2], dim=1)
        age = t - self.t_seen
        keep = (d < self.max_range) & (age < self.max_age)
        conf = self.n_obs >= max(self.min_obs, self.min_show)
        if (
            self.lod
        ):  # a point nobody confirmed within 2 s is a one-off (noise, a mover): it only fills the cap
            keep &= conf | (age < self.unconfirmed_keep_s)
            if self.farflag.shape[0] == len(self.static):
                keep &= ~self.farflag | (age < 1.0)
        if int(keep.sum()) > self.max_static:  # beyond the cap: the stalest go
            rank = torch.where(
                keep, age.float(), torch.full((age.shape[0],), float("inf"), device=self.dev)
            )  # (fresh unconfirmed points must
            # survive: dropping them first meant nothing new was ever confirmed once the cap was reached)
            keep = torch.zeros_like(keep)
            keep[torch.argsort(rank)[: self.max_static]] = True
        if not bool(keep.all()):
            gone_conf = (
                torch.nonzero(~keep & conf, as_tuple=False).squeeze(1)
                if (self.spatial_map is not None or self.archive is not None)
                else None
            )
            if self.spatial_map is not None and gone_conf is not None and gone_conf.numel():
                gone_sp = gone_conf
                sp_fn = getattr(self.spatial_map, "append_archived_world_points", None)
                q_s = self.q[gone_sp].half() if self.q.shape[0] == len(self.static) else None
                f_s = self.farflag[gone_sp] if self.farflag.shape[0] == len(self.static) else None
                n_s = self.n_obs[gone_sp]
                if callable(sp_fn):
                    sp_touched = sp_fn(
                        self.static.xyz[gone_sp],
                        (self.static.rgb[gone_sp].clamp(0, 1) * 255).byte(),
                        self.static.radius[gone_sp].half(),
                        t_now=float(t),
                        q=q_s,
                        farflag=f_s,
                        n_obs=n_s,
                    )
                    if hasattr(self, "_spatial_newly_archived"):
                        self._spatial_newly_archived.update(sp_touched)
                else:
                    sp_touched = self.spatial_map.insert_world_points(
                        self.static.xyz[gone_sp],
                        (self.static.rgb[gone_sp].clamp(0, 1) * 255).byte(),
                        self.static.radius[gone_sp].half(),
                        t_now=float(t),
                        q=q_s,
                        farflag=f_s,
                        n_obs=n_s,
                    )
                if hasattr(self, "_spatial_archived_keys"):
                    self._spatial_archived_keys.update(sp_touched)
            if self.archive is not None and gone_conf is not None and gone_conf.numel():
                # world archive: confirmed points that only leave the live window (too far behind / too old / over the
                # cap) are kept for the full map of the drive. Staged until transaction commit so rollbacks don't leak.
                gone = gone_conf
                item = (self.static.xyz[gone], self.static.rgb[gone], self.static.radius[gone])
                if self._archive_txn:
                    self._archive_staging.append(item)
                else:
                    self._enqueue_archive_item(item)
            self._take_idx(torch.nonzero(keep).squeeze(1))

    def enable_archive(
        self,
        max_queue: int = 64,
        max_chunks: int = 256,
        archive_policy: str = "lossless",
        spill_dir: str | None = None,
    ) -> None:
        import queue
        import shutil
        import tempfile
        import threading
        from pathlib import Path

        if archive_policy not in ("lossless", "lossy"):
            raise ValueError(
                f"invalid archive_policy={archive_policy!r}; expected 'lossless' or 'lossy'"
            )
        self._archive_policy = archive_policy
        self._max_archive_chunks = max(1, int(max_chunks))
        self._archive_spilled_chunks = 0
        self._archive_spilled_points = 0
        self._archive_dropped = 0
        self._archive_dropped_points = 0
        self._archive_drop_reason = None
        self._archive_error = None
        self._archive_spill_files = []
        if archive_policy == "lossless":
            if spill_dir is not None:
                sdir = Path(spill_dir).expanduser()
                sdir.mkdir(parents=True, exist_ok=True)
                self._archive_spill_dir = (sdir, False)
            else:
                self._archive_spill_dir = (Path(tempfile.mkdtemp(prefix="rv_archive_")), True)
        else:
            self._archive_spill_dir = None

        self.archive, self._archive_q = [], queue.Queue(maxsize=max(4, int(max_queue)))
        with self._archive_cond:
            self._archive_state = "OPEN"
            self._archive_inflight_enqueues = 0
            self._archive_closed = False
            self._archive_closing = False
            self._archive_stop_requested = False
            self._archive_closed_cleanly = False
            self._archive_close_error = None
            self._archive_batches_committed = 0
            self._archive_batches_done = 0
            self._archive_points_committed = 0
            self._archive_points_persisted = 0
            self._archive_committed_order = deque(maxlen=4096)
            self._archive_committed_set = set()
            self._archive_pending_txns = set()
            self._archive_worker_done = threading.Event()
        worker_seen_txns: set[int] = set()

        def _convert_chunk(it: tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
            x, c, r = it
            return (
                x.detach().cpu().numpy().astype("float32"),
                (c.detach().clamp(0, 1) * 255).byte().cpu().numpy(),
                r.detach().cpu().numpy().astype("float16"),
            )

        def work():
            import numpy as np

            try:
                while True:
                    try:
                        item = self._archive_q.get(timeout=0.05)
                    except queue.Empty:
                        if self._archive_stop_requested:
                            return
                        continue
                    if item is None:
                        self._archive_q.task_done()
                        return
                    try:
                        if (
                            isinstance(item, tuple)
                            and len(item) == 3
                            and item[0] == "__TXN_BATCH__"
                        ):
                            tid, raw_items = int(item[1]), list(item[2])
                            if tid in worker_seen_txns:
                                raise RuntimeError(f"duplicate worker batch txn_id={tid}")
                            worker_seen_txns.add(tid)
                        else:
                            tid, raw_items = None, [item]

                        staged_np = [_convert_chunk(ch) for ch in raw_items]
                        batch_pts = sum(int(ch[0].shape[0]) for ch in staged_np)

                        if (
                            self._archive_policy == "lossless"
                            and self._archive_spill_dir is not None
                        ):
                            sroot, _ = self._archive_spill_dir
                            proj_len = len(self.archive) + len(staged_np)
                            need_spill = max(0, proj_len - self._max_archive_chunks)
                            spill_from_archive = min(need_spill, len(self.archive))
                            spill_from_staged = need_spill - spill_from_archive
                            new_spill_paths: list[Path] = []
                            tmp_paths: list[Path] = []
                            spilled_pts = 0
                            base_idx = self._archive_spilled_chunks
                            try:
                                candidates = list(self.archive[:spill_from_archive]) + list(
                                    staged_np[:spill_from_staged]
                                )
                                for off, (sx, sc, sr) in enumerate(candidates):
                                    final_sp = sroot / f"spill_{base_idx + off:06d}.npz"
                                    tmp_sp = sroot / f".tmp_spill_{base_idx + off:06d}.npz"
                                    try:
                                        np.savez(tmp_sp, xyz=sx, rgb=sc, rad=sr)
                                        os.replace(tmp_sp, final_sp)
                                    except BaseException:
                                        try:
                                            tmp_sp.unlink(missing_ok=True)
                                        except OSError:
                                            pass
                                        raise
                                    tmp_paths.append(final_sp)
                                    new_spill_paths.append(final_sp)
                                    spilled_pts += int(len(sx))
                            except BaseException:
                                for tp in tmp_paths:
                                    try:
                                        tp.unlink(missing_ok=True)
                                    except OSError:
                                        pass
                                raise
                            with self._archive_lock:
                                if spill_from_archive > 0:
                                    del self.archive[:spill_from_archive]
                                self._archive_spill_files.extend(new_spill_paths)
                                self._archive_spilled_chunks += len(new_spill_paths)
                                self._archive_spilled_points += spilled_pts
                                self.archive.extend(staged_np[spill_from_staged:])
                                self._archive_batches_done += 1
                                self._archive_points_persisted += batch_pts
                        else:
                            with self._archive_lock:
                                self.archive.extend(staged_np)
                                while len(self.archive) > self._max_archive_chunks:
                                    old_x, _, _ = self.archive.pop(0)
                                    self._archive_dropped += 1
                                    self._archive_dropped_points += int(len(old_x))
                                    self._archive_drop_reason = "lossy_ram_cap"
                                self._archive_batches_done += 1
                                self._archive_points_persisted += batch_pts
                    finally:
                        self._archive_q.task_done()
            except BaseException as exc:  # noqa: BLE001
                with self._archive_cond:
                    self._archive_error = exc
                    self._archive_state = "FAILED"
                    self._archive_cond.notify_all()
            finally:
                self._archive_worker_done.set()

        self._archive_t = threading.Thread(target=work, name="reality_view-archive", daemon=True)
        self._archive_t.start()

    def archive_stats(self) -> dict:
        with self._archive_cond:
            return {
                "enabled": self.archive is not None,
                "state": self._archive_state,
                "inflight_enqueues": int(self._archive_inflight_enqueues),
                "policy": self._archive_policy,
                "ram_chunks": 0 if self.archive is None else len(self.archive),
                "batches_committed": int(self._archive_batches_committed),
                "batches_done": int(self._archive_batches_done),
                "points_committed": int(self._archive_points_committed),
                "points_persisted": int(self._archive_points_persisted),
                "spilled_chunks": int(self._archive_spilled_chunks),
                "spilled_points": int(self._archive_spilled_points),
                "dropped_chunks": int(self._archive_dropped),
                "dropped_points": int(self._archive_dropped_points),
                "drop_reason": self._archive_drop_reason,
                "closed_cleanly": bool(self._archive_closed_cleanly),
                "close_error": self._archive_close_error,
                "error": None if self._archive_error is None else str(self._archive_error),
            }

    def close_archive(self, timeout_s: float = 5.0, cleanup_spill: bool = False) -> None:
        """Idempotently drain and stop the archive worker without racing admitted enqueues."""
        import shutil
        import time

        q = getattr(self, "_archive_q", None)
        t = getattr(self, "_archive_t", None)
        deadline = time.perf_counter() + max(0.01, float(timeout_s))
        with self._archive_cond:
            first_close = not self._archive_closing
            if self._archive_state == "OPEN":
                self._archive_state = "CLOSING"
            self._archive_closing = True
            self._archive_closed = True
            while self._archive_inflight_enqueues > 0:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._archive_cond.wait(timeout=min(0.05, rem))
            inflight_left = self._archive_inflight_enqueues
            # Only signal worker stop / enqueue sentinel after all admitted inflight txns have finished putting into q
            # so a sentinel can never bypass or overtake a legally admitted transaction.
            self._archive_stop_requested = True

        if q is not None and first_close and inflight_left == 0 and t is not None and t.is_alive():
            try:
                q.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass
        if t is not None and t.is_alive():
            rem_join = max(0.01, deadline - time.perf_counter())
            t.join(timeout=rem_join)

        still_alive = bool(t is not None and t.is_alive())
        q_rem = 0 if q is None else q.qsize()
        with self._archive_cond:
            if inflight_left > 0:
                self._archive_closed_cleanly = False
                self._archive_state = "FAILED"
                self._archive_close_error = (
                    f"archive close timed out waiting for {inflight_left} admitted enqueue(s)"
                )
                if self._archive_error is None:
                    self._archive_error = RuntimeError(self._archive_close_error)
            elif still_alive:
                self._archive_closed_cleanly = False
                self._archive_state = "FAILED"
                self._archive_close_error = (
                    f"archive worker timed out after {timeout_s:.2f}s (queued_remaining={q_rem})"
                )
                if self._archive_error is None:
                    self._archive_error = RuntimeError(self._archive_close_error)
            elif self._archive_error is not None:
                self._archive_closed_cleanly = False
                self._archive_state = "FAILED"
                self._archive_close_error = str(self._archive_error)
            elif self._archive_policy == "lossless" and (
                q_rem > 0
                or self._archive_batches_done != self._archive_batches_committed
                or self._archive_points_persisted != self._archive_points_committed
                or self._archive_dropped > 0
            ):
                self._archive_closed_cleanly = False
                self._archive_state = "FAILED"
                self._archive_close_error = (
                    f"lossless archive conservation violation: committed={self._archive_batches_committed}b/"
                    f"{self._archive_points_committed}p persisted={self._archive_batches_done}b/"
                    f"{self._archive_points_persisted}p dropped={self._archive_dropped} rem_q={q_rem}"
                )
            else:
                self._archive_closed_cleanly = True
                self._archive_state = "CLOSED"
                self._archive_close_error = None

        if cleanup_spill and not still_alive and self._archive_spill_dir is not None:
            sroot, own = self._archive_spill_dir
            if own and sroot.exists():
                shutil.rmtree(sroot, ignore_errors=True)
            self._archive_spill_dir = None
            self._archive_spill_files = []

    def archive_arrays(self):
        """(xyz, rgb uint8, radius) of everything archived; raises on incomplete/failed archive."""
        import numpy as np

        if self.archive is None:
            return None
        self.close_archive(timeout_s=30.0, cleanup_spill=False)
        if self._archive_error is not None:
            raise RuntimeError(
                f"archive worker failed: {self._archive_error}"
            ) from self._archive_error
        if not self._archive_closed_cleanly:
            raise RuntimeError(
                f"archive export incomplete: {self._archive_close_error or 'unclean close'}"
            )
        chunks = list(self.archive)
        for sp in self._archive_spill_files:
            with np.load(sp) as z:
                chunks.append((z["xyz"], z["rgb"], z["rad"]))
        if not chunks:
            self.close_archive(timeout_s=0.1, cleanup_spill=True)
            return np.zeros((0, 3), "float32"), np.zeros((0, 3), "uint8"), np.zeros((0,), "float16")
        xyz, rgb, rad = (np.concatenate([a[k] for a in chunks]) for k in range(3))
        self.close_archive(timeout_s=0.1, cleanup_spill=True)
        # far points are re-observed and leave the window again every update: keep the newest per map voxel
        key = np.floor(xyz.astype(np.float64) / self.voxel).astype(np.int64)
        key = (key[:, 0] << 42) ^ (key[:, 1] << 21) ^ key[:, 2]
        _, idx = np.unique(key[::-1], return_index=True)
        idx = len(key) - 1 - idx
        return xyz[idx], rgb[idx], rad[idx]

    def sky_vote(
        self, views: dict, max_dist: float = 80.0, min_looks: int = 4, frac: float = 0.6
    ) -> int:
        """Remove stored points that the cameras keep seeing SKY through (loose dots round tree crowns, roof lines,
        poles and overhead signs: a depth edge put foreground colour at a wrong depth, or sky colour on a point).
        A point is looked at when it projects inside a camera image closer than max_dist; the look is a sky vote
        when that pixel is sky (sky colour and no depth-model disparity). Dropped after >= min_looks looks with
        >= frac sky votes. A real thin object covers its own pixel, which is then not sky."""
        if views is None or "sky" not in views or len(self.static) == 0:
            return 0
        n = len(self.static)
        if self.n_look.shape[0] != n:
            self.n_look, self.n_skyv = torch.zeros(n, device=self.dev), torch.zeros(
                n, device=self.dev
            )
        D, T_cw, K, SKY = views["D"], views["T_cw"], views["K"], views["sky"]
        C, GH, GW = D.shape
        rig = -(T_cw[0, :3, :3].T @ T_cw[0, :3, 3])
        if self.static.xyz.is_cuda and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
            from reality_view.native.cuda_boxes_ops import cuda_sky_vote

            cu_sv = cuda_sky_vote(
                self.static.xyz,
                rig,
                T_cw,
                K,
                D,
                SKY,
                self.n_look,
                self.n_skyv,
                max_dist,
                min_looks,
                frac,
            )
            if cu_sv is not None:
                self.n_look, self.n_skyv, any_bad = cu_sv
                if not any_bad:
                    return 0
                return self.carve(
                    lambda xyz: (self.n_look >= min_looks) & (self.n_skyv >= frac * self.n_look)
                )
        sub = torch.nonzero((self.static.xyz - rig).norm(dim=1) < max_dist + 6.0).squeeze(1)
        if sub.numel() == 0:
            return 0
        p = self.static.xyz[sub]
        look = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
        sky = torch.zeros_like(look)
        solid = torch.zeros_like(look)
        for c in range(C):
            q = p @ T_cw[c, :3, :3].T + T_cw[c, :3, 3]
            z = q[:, 2]
            zc = z.clamp(min=1e-3)
            u = (K[c, 0, 0] * q[:, 0] / zc + K[c, 0, 2]).long()
            v = (K[c, 1, 1] * q[:, 1] / zc + K[c, 1, 2]).long()
            inb = (z > 1.0) & (z < max_dist) & (u >= 2) & (u < GW - 2) & (v >= 2) & (v < GH - 2)
            uc, vc = u.clamp(0, GW - 1), v.clamp(0, GH - 1)
            look |= inb
            sky |= inb & SKY[c, vc, uc]
            solid |= (
                inb & ~SKY[c, vc, uc] & (D[c, vc, uc] > 0) & (D[c, vc, uc] < z * 1.15 + 0.5)
            )  # seen, or hidden behind something
        vote = sky & ~solid
        self.n_look = self.n_look.clone()
        self.n_skyv = self.n_skyv.clone()
        self.n_look[sub] += look.float()
        self.n_skyv[sub] += vote.float()
        bad = (self.n_look >= min_looks) & (self.n_skyv >= frac * self.n_look)
        if not bool(bad.any()):
            return 0
        return self.carve(lambda xyz: bad)

    def carve_free_space(
        self, views: dict, max_dist: float = 45.0, confirm: int = 2, ratio: float = 0.96
    ) -> int:
        """Remove static Gaussians that the cameras currently see THROUGH (observed depth along the ray is
        clearly farther): stale copies of things that moved away. Needs `confirm` consecutive updates.
        """
        if views is None or len(self.static) == 0:
            return 0
        D, T_cw, K = views["D"], views["T_cw"], views["K"]
        C, GH, GW = D.shape
        # W73: only points within reach of the test (max_dist of the rig) are projected, not the whole map
        rig = -(T_cw[0, :3, :3].T @ T_cw[0, :3, 3])
        if self.static.xyz.is_cuda and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
            from reality_view.native.cuda_boxes_ops import cuda_carve_free_space

            lvl_sz = self.voxel * torch.pow(2.0, self._lvl_ok().float()) if self.lod else None
            cu_cf = cuda_carve_free_space(
                self.static.xyz, rig, T_cw, K, D, lvl_sz, self.n_ghost, max_dist, confirm, ratio
            )
            if cu_cf is not None:
                self.n_ghost, any_bad = cu_cf
                if not any_bad:
                    return 0
                return self.carve(lambda xyz: self.n_ghost >= confirm)
        sub = torch.nonzero((self.static.xyz - rig).norm(dim=1) < max_dist + 6.0).squeeze(1)
        if sub.numel() == 0:
            return 0
        p = self.static.xyz[sub]
        ghost = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
        agree = torch.zeros_like(ghost)
        coarse_ghost = torch.zeros_like(ghost)
        size = self.voxel * torch.pow(2.0, self._lvl_ok()[sub].float()) if self.lod else None
        for c in range(C):
            q = p @ T_cw[c, :3, :3].T + T_cw[c, :3, 3]
            z = q[:, 2]
            zc = z.clamp(min=1e-3)
            u = (K[c, 0, 0] * q[:, 0] / zc + K[c, 0, 2]).long()
            v = (K[c, 1, 1] * q[:, 1] / zc + K[c, 1, 2]).long()
            inb = (z > 1.0) & (z < max_dist) & (u >= 0) & (u < GW) & (v >= 0) & (v < GH)
            d_obs = D[c, v.clamp(0, GH - 1), u.clamp(0, GW - 1)]
            seen = inb & (d_obs > 0)
            ghost |= seen & (
                z < d_obs * ratio - 0.25
            )  # tight for LiDAR (0.96); looser for camera depth
            agree |= seen & ((z - d_obs).abs() < 0.08 * d_obs + 0.1)
            if size is not None:
                # W72g: a point stored from a far view (voxel much larger than this camera's pixel at that depth) that
                # hovers in front of what this closer, sharper view measures is the far view's depth error: the
                # closer view wins (grey discs floating in front of walls and over the road)
                coarse_ghost |= (
                    seen & (size > 3.0 * z / K[c, 0, 0]) & (z < d_obs - (0.03 * d_obs + 0.10))
                )
        if size is not None:
            agree = agree & ~coarse_ghost
            ghost = ghost | coarse_ghost
        ng = self.n_ghost[sub]
        self.n_ghost = self.n_ghost.clone()
        self.n_ghost[sub] = torch.where(
            ghost & ~agree, ng + 1, torch.where(agree, torch.zeros_like(ng), ng)
        )
        if not bool((self.n_ghost[sub] >= confirm).any()):
            return 0
        return self.carve(lambda xyz: self.n_ghost >= confirm)

    def _visible_mask(self) -> torch.Tensor:
        need = max(self.min_obs, self.min_show)
        keep = (
            self.n_obs >= need
            if need > 1
            else torch.ones(len(self.static), dtype=torch.bool, device=self.dev)
        )
        if self.persist_s > 0 and len(self.static):
            keep &= self._persistent(self.static.xyz) | (self.t_seen >= self._t_ins - 0.06)
        if self.farflag.shape[0] == len(self.static) and len(self.static):
            # far (AI-depth) points: exactly what the cameras see this moment. No confirmation needed (their depth
            # jumps by more than a voxel between frames, so they never confirmed and the far scene was missing)
            keep = torch.where(self.farflag, self.t_seen >= self._t_ins - 0.16, keep)
        if self.min_nb > 0 and len(self.static):
            keep &= self._dense(self.static.xyz, keep, (4 ** self._lvl_ok()) if self.lod else None)
        return keep

    def debug_gates(self) -> dict:
        """Which gate hides each stored static point (RV_DBG_BEV): shown / too few observations / not persistent /
        too few neighbours. Memory that exists but is not drawn."""
        n = len(self.static)
        one = torch.ones(n, dtype=torch.bool, device=self.dev)
        need = max(self.min_obs, self.min_show)
        g_obs = self.n_obs >= need if need > 1 else one
        g_per = (
            (self._persistent(self.static.xyz) | (self.t_seen >= self._t_ins - 0.06))
            if self.persist_s > 0 and n
            else one
        )
        g_nb = (
            self._dense(self.static.xyz, g_obs & g_per, (4 ** self._lvl_ok()) if self.lod else None)
            if self.min_nb > 0 and n
            else one
        )
        return {"obs": g_obs, "persist": g_per, "dense": g_nb}

    def visible_static(self) -> Gaussians:
        if self._vis_ver == self._ver and self._vis is not None:
            return self._vis
        keep = self._visible_mask()
        st = self.static if bool(keep.all()) else _take(self.static, torch.nonzero(keep).squeeze(1))
        if len(self.frozen):
            st = _cat(st, self.frozen)
        self._vis, self._vis_ver = st, self._ver
        return st

    def _dense(
        self, xyz: torch.Tensor, valid: torch.Tensor, w: torch.Tensor | None = None
    ) -> torch.Tensor:
        """True where the 3x3x3 block of coarse cells around a point holds >= min_neighbors valid points."""
        c = self.nb_cell
        ijk = (torch.floor(xyz / c).long() + (1 << 19)).clamp(1, (1 << 20) - 2)
        key = lambda a: (a[:, 0] << 40) | (a[:, 1] << 20) | a[:, 2]  # noqa: E731
        kv = key(ijk[valid])
        wv = (
            w[valid]
            if w is not None
            else torch.ones(kv.shape[0], dtype=torch.long, device=xyz.device)
        )
        if (
            self._fz_edge
        ):  # points frozen recently still count as neighbours (no thinned ring at the freeze boundary)
            ex = torch.cat(self._fz_edge)
            kv = torch.cat(
                [kv, key((torch.floor(ex / c).long() + (1 << 19)).clamp(1, (1 << 20) - 2))]
            )
            wv = torch.cat([wv, torch.full((ex.shape[0],), 2, dtype=torch.long, device=xyz.device)])
        ks, kinv = torch.unique(
            kv, return_inverse=True
        )  # one coarse point stands for 4^level fine ones
        cnt = torch.zeros(ks.numel(), dtype=torch.long, device=xyz.device).index_add_(0, kinv, wv)
        if ks.numel() == 0:
            return torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
        # neighbour sums per occupied cell (far fewer cells than points), then looked up per point (W33: ~10x faster)
        # Bitfields are clamped to [1, (1<<20)-2], so +/-1 cell offsets never carry across 20-bit lanes in key space.
        uq, inv = torch.unique(key(ijk), return_inverse=True)
        tot_c = torch.zeros(uq.shape[0], dtype=torch.long, device=xyz.device)
        off_k = getattr(self, "_off27_keys", None)
        if off_k is None or off_k.device != xyz.device:
            offs = [
                (dx << 40) + (dy << 20) + dz
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ]
            off_k = torch.tensor(offs, dtype=torch.long, device=xyz.device).view(1, 27)
            self._off27_keys = off_k
        kmax = ks.numel() - 1
        step = 262_144
        for s in range(0, uq.shape[0], step):
            e = min(s + step, uq.shape[0])
            kq = uq[s:e, None] + off_k
            pos = torch.searchsorted(ks, kq).clamp(max=kmax)
            tot_c[s:e] = torch.where(ks[pos] == kq, cnt[pos], 0).sum(dim=1)
        tot = tot_c[inv]
        return tot >= self.min_nb

    def snapshot(self) -> MapSnapshot:
        o = self.objects
        if self.symmetry:
            loc, rgb, rad, tid = o.completed()
        else:
            m_ = o.solid_mask()
            loc, rgb, rad, tid = o.local[m_], o.rgb[m_], o.radius[m_], o.tid[m_]
        # Include live nonrigid/deformable points cleanly in MapSnapshot.transient alongside category-free transient
        nr_g = o.nonrigid.gather_at(self._t_ins) if len(o.nonrigid) > 0 else None
        tr_eff = (
            _cat(self.transient, nr_g) if (nr_g is not None and len(nr_g) > 0) else self.transient
        )
        return MapSnapshot(
            self.visible_static(), (loc, rgb, rad, tid, o.c, o.R, o.v, o.t_ref, o.w), tr_eff
        )

    def gather(self, t: float) -> tuple[Gaussians, int, int]:
        """All Gaussians at time t: static map + object memory at the tracks' extrapolated poses."""
        obj = self.objects.gather(t)
        st = self.visible_static()
        return _cat(st, obj), len(st), len(obj)
