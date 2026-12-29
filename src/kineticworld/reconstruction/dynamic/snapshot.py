"""dynamic reconstruction-07: Immutable DynamicSceneSnapshot & validation for concurrent render/geometry isolation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping

import torch

from kineticworld.reconstruction.dynamic.motion import MotionStateKind, ObjectMotionState
from kineticworld.reconstruction.dynamic.nonrigid import TransientSnapshot
from kineticworld.reconstruction.dynamic.occlusion import VisibilityState
from kineticworld.reconstruction.dynamic.registry import ObjectLifecycleState
from kineticworld.reconstruction.dynamic.separation import OwnershipKind
from kineticworld.mapping.spatial.confidence import ObservationQuality

if TYPE_CHECKING:
    from kineticworld.mapping.stream_map import Gaussians


@dataclass(frozen=True)
class DynamicObjectSnapshot:
    """Immutable metadata and kinematic state for a single tracked object inside one scene version."""

    obj_id: int
    slot_idx: int
    slot_gen: int
    session_id: str
    source_uid: str
    category: str
    deformable: bool
    lifecycle: ObjectLifecycleState
    visibility: VisibilityState
    ownership: OwnershipKind
    motion: ObjectMotionState
    coverage: float = 0.0
    n_observed_pts: int = 0
    n_completed_pts: int = 0
    should_render: bool = True
    source_mode: str = "oracle_assisted"


@dataclass(frozen=True)
class DynamicSceneSnapshot:
    """Unified, immutable dynamic scene state atomically published on `SceneSnapshot`."""

    scene_version: int
    input_version: int
    t_ref_ns: int
    t_ref: float
    objects: tuple[DynamicObjectSnapshot, ...] = ()
    pinned_slot_gens: tuple[tuple[int, int], ...] = ()
    # Tuple fields:
    # 0: local (N,3), 1: rgb (N,3), 2: radius (N,), 3: tid (N,),
    # 4: c (T,3), 5: R (T,3,3), 6: v (T,3), 7: t_ref_f64 (T,), 8: w (T,),
    # 9: slot_gen_pts (N,), 10: obj_id_pts (N,), 11: quality_kind (N,),
    # 12: slot_render_mask (T,) bool, 13: slot_expected_gen (T,) long
    observed_tuple: tuple[Any, ...] | None = None
    nonrigid_snapshot: TransientSnapshot | None = None
    max_extrapolation_s: float = 0.5
    ownership_summary: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def n_objects(self) -> int:
        return len(self.objects)

    def gather_at(
        self,
        t_s: float,
        max_extrap_s: float | None = None,
        include_completed: bool = True,
        include_nonrigid: bool = True,
    ) -> tuple[Gaussians, int, int, bool]:
        """Gather render-ready `(Gaussians, n_observed_pts, n_completed_pts, was_clamped)` cleanly."""
        from kineticworld.mapping.stream_map import Gaussians, _rz

        max_ex = self.max_extrapolation_s if max_extrap_s is None else float(max_extrap_s)
        was_clamped = False
        obs_g = None
        n_obs = 0
        n_comp = 0

        if self.observed_tuple is not None and len(self.observed_tuple) >= 9:
            loc, rgb, rad, tid, c, R, v, t_ref_o, w = self.observed_tuple[:9]
            if len(loc) > 0:
                if len(self.observed_tuple) >= 14:
                    pt_gen, _pt_oid, qk, slot_rmask, slot_gen_expected = self.observed_tuple[9:14]
                    vis_m = slot_rmask[tid] & (slot_gen_expected[tid] == pt_gen)
                    if not include_completed:
                        vis_m = vis_m & (qk != int(ObservationQuality.COMPLETED))
                    if not bool(vis_m.all()):
                        idx = torch.nonzero(vis_m, as_tuple=False).squeeze(1)
                        loc, rgb, rad, tid = loc[idx], rgb[idx], rad[idx], tid[idx]
                        qk = qk[idx]
                    n_comp = (
                        int((qk == int(ObservationQuality.COMPLETED)).sum().item())
                        if len(loc) > 0
                        else 0
                    )
                    n_obs = len(loc) - n_comp
                else:
                    n_obs = len(loc)

                if len(loc) > 0:
                    dt_raw = (float(t_s) - t_ref_o[tid]).float()
                    if max_ex > 0.0 and bool((dt_raw > max_ex).any()):
                        was_clamped = True
                        dt = dt_raw.clamp(max=max_ex)
                    else:
                        dt = dt_raw
                    centre = c[tid] + v[tid] * dt[:, None]
                    Rt = R[tid] if w is None else (_rz(w[tid] * dt) @ R[tid])
                    xyz_w = torch.einsum("nij,nj->ni", Rt, loc) + centre
                    obs_g = Gaussians(xyz_w, rgb, rad)

        nr_g = None
        if (
            include_nonrigid
            and self.nonrigid_snapshot is not None
            and len(self.nonrigid_snapshot) > 0
        ):
            nr_g = self.nonrigid_snapshot.gather_at(t_s, max_extrap_s=max_ex)
            n_obs += len(nr_g)

        if obs_g is not None and nr_g is not None and len(nr_g) > 0:
            merged = Gaussians(
                torch.cat([obs_g.xyz, nr_g.xyz]),
                torch.cat([obs_g.rgb, nr_g.rgb]),
                torch.cat([obs_g.radius, nr_g.radius]),
            )
            return merged, n_obs, n_comp, was_clamped
        if obs_g is not None:
            return obs_g, n_obs, n_comp, was_clamped
        if nr_g is not None:
            return nr_g, n_obs, 0, was_clamped

        dev = torch.device("cpu")
        if (
            self.observed_tuple is not None
            and len(self.observed_tuple) >= 1
            and torch.is_tensor(self.observed_tuple[0])
        ):
            dev = self.observed_tuple[0].device
        z3 = torch.zeros((0, 3), dtype=torch.float32, device=dev)
        return (
            Gaussians(z3, z3.clone(), torch.zeros((0,), dtype=torch.float32, device=dev)),
            0,
            0,
            was_clamped,
        )


def validate_dynamic_scene_snapshot(
    dyn_snap: DynamicSceneSnapshot | None,
    scene_t_ref_ns: int,
    max_horizon_ns: int | None = None,
) -> list[str]:
    """Validate structural, causal timestamp, and slot-generation invariants on `DynamicSceneSnapshot`."""
    if dyn_snap is None:
        return []
    errs: list[str] = []
    t_bound_ns = int(scene_t_ref_ns) + 2_000
    if max_horizon_ns is not None:
        t_bound_ns = min(t_bound_ns, int(max_horizon_ns) + 2_000)

    if int(dyn_snap.t_ref_ns) > t_bound_ns:
        errs.append(f"dynamic_scene t_ref_ns {dyn_snap.t_ref_ns} > causal bound {t_bound_ns}")

    seen_slots: set[int] = set()
    seen_oids: set[int] = set()
    for obj in dyn_snap.objects:
        if obj.obj_id in seen_oids:
            errs.append(f"duplicate obj_id {obj.obj_id} in DynamicSceneSnapshot")
        seen_oids.add(obj.obj_id)
        if obj.slot_idx in seen_slots:
            errs.append(f"duplicate active slot_idx {obj.slot_idx} in DynamicSceneSnapshot")
        seen_slots.add(obj.slot_idx)
        if int(obj.motion.obs_ts_ns) > t_bound_ns:
            errs.append(
                f"obj_id={obj.obj_id} obs_ts_ns {obj.motion.obs_ts_ns} > causal bound {t_bound_ns}"
            )
        if int(obj.motion.ref_ts_ns) > t_bound_ns:
            errs.append(
                f"obj_id={obj.obj_id} ref_ts_ns {obj.motion.ref_ts_ns} > causal bound {t_bound_ns}"
            )
        if not (
            math.isfinite(obj.motion.pos[0])
            and math.isfinite(obj.motion.pos[1])
            and math.isfinite(obj.motion.pos[2])
            and math.isfinite(obj.motion.yaw_rad)
        ):
            errs.append(f"obj_id={obj.obj_id} non-finite motion pose")

    if dyn_snap.observed_tuple is not None and len(dyn_snap.observed_tuple) >= 14:
        loc, rgb, rad, tid, c, R, v, t_ref_o, _w, pt_gen, _pt_oid, _qk, _rm, slot_exp_gen = (
            dyn_snap.observed_tuple[:14]
        )
        n = int(loc.shape[0])
        if rgb.shape != (n, 3) or rad.shape != (n,) or tid.shape != (n,) or pt_gen.shape != (n,):
            errs.append("dynamic observed_tuple point tensor shape mismatch")
        if n > 0:
            if not (
                bool(torch.isfinite(loc).all())
                and bool(torch.isfinite(rgb).all())
                and bool(torch.isfinite(rad).all())
            ):
                errs.append("dynamic observed_tuple points contain non-finite values")
            max_t = float(t_ref_o[tid].max().item())
            if max_t > (t_bound_ns / 1e9) + 1e-6:
                errs.append(
                    f"dynamic observed_tuple t_ref {max_t:.6f} > causal bound {t_bound_ns / 1e9:.6f}"
                )

    if dyn_snap.nonrigid_snapshot is not None and len(dyn_snap.nonrigid_snapshot) > 0:
        nr = dyn_snap.nonrigid_snapshot
        if not (
            bool(torch.isfinite(nr.xyz).all())
            and bool(torch.isfinite(nr.rgb).all())
            and bool(torch.isfinite(nr.radius).all())
        ):
            errs.append("nonrigid_snapshot contains non-finite values")
        max_nr_ns = int(nr.t_obs_ns.max().item())
        if max_nr_ns > t_bound_ns:
            errs.append(f"nonrigid t_obs_ns {max_nr_ns} > causal bound {t_bound_ns}")

    return errs
