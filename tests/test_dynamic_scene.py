"""Comprehensive unit & integration regression tests for dynamic reconstruction-01 .. dynamic reconstruction-08."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reality_view.reconstruction.dynamic import (
    CausalMotionTracker,
    CorruptDynamicRecordError,
    DynamicIdentityRegistry,
    DynamicOwnershipClassifier,
    DynamicSceneSnapshot,
    DynamicWorldReader,
    DynamicWorldRecorder,
    DynamicWorldStore,
    IdentityCapacityError,
    IdentityConflictError,
    MotionStateKind,
    NonRigidTransientManager,
    ObjectGaussianStore,
    ObjectLifecycleState,
    OcclusionEvaluator,
    OwnershipKind,
    SelectiveCarveEvent,
    SpatialStaticProtector,
    VisibilityState,
    validate_dynamic_scene_snapshot,
    wrap_angle_rad,
    yaw_to_rot_np,
)
from reality_view.runtime.pipeline.causal import CausalEnforcer
from reality_view.runtime.pipeline.causal import CausalViolationError
from reality_view.runtime.pipeline.geometry_worker import GeometryUpdater
from reality_view.runtime.pipeline.recorder import save_final_world
from reality_view.runtime.pipeline.types import SceneAddons
from reality_view.runtime.pipeline.versioning import SceneVersionManager
from reality_view.mapping.spatial.chunk import ChunkPayload
from reality_view.mapping.spatial.chunk import SpatialChunkMap
from reality_view.mapping.spatial.persistence import PersistentWorldStore
from reality_view.reconstruction.gaussian.oracle_boxes import Boxes
from reality_view.mapping.stream_map import Gaussians
from reality_view.mapping.stream_map import ObjectMemory
from reality_view.mapping.stream_map import StreamingGaussianMap


def _box_batch(
    uids: list[str],
    centers: list[list[float]],
    vels: list[list[float]],
    t_ref: float,
    yaws: list[float] | None = None,
    w_list: list[float] | None = None,
    deforms: list[bool] | None = None,
    cats: list[str] | None = None,
    half_val: list[float] | None = None,
    dev: torch.device = torch.device("cpu"),
) -> Boxes:
    n = len(uids)
    c = torch.tensor(centers, dtype=torch.float32, device=dev)
    v = torch.tensor(vels, dtype=torch.float32, device=dev)
    hv = half_val or [2.2, 1.0, 0.8]
    half = torch.tensor([hv] * n, dtype=torch.float32, device=dev)
    R_l = [yaw_to_rot_np(0.0 if yaws is None else yaws[i]) for i in range(n)]
    R = torch.tensor(np.stack(R_l), dtype=torch.float32, device=dev)
    w = torch.tensor([0.0] * n if w_list is None else w_list, dtype=torch.float32, device=dev)
    deform = torch.tensor([False] * n if deforms is None else deforms, dtype=torch.bool, device=dev)
    return Boxes(
        uuids=list(uids),
        deformable=deform,
        c=c,
        R=R,
        half=half,
        v=v,
        t_ref=float(t_ref),
        w=w,
        categories=cats,
        source_mode="oracle_assisted",
    )


def test_p9_01_identity_lifecycle_recycling_pinning_and_rollback():
    reg = DynamicIdentityRegistry(
        max_slots=4,
        session_id="s0",
        min_active_obs=2,
        dormant_after_s=0.5,
        retire_after_s=1.2,
    )
    t0 = 1_000_000_000_000

    # Duplicate source_uid in a single tick must raise IdentityConflictError
    with pytest.raises(IdentityConflictError):
        reg.observe_batch(["u1", "u1"], ["REGULAR_VEHICLE", "REGULAR_VEHICLE"], [False, False], t0)

    # First observation puts objects in TENTATIVE, second promotes to ACTIVE
    recs1, _ = reg.observe_batch(
        ["u0", "u1", "u2", "u3"],
        ["REGULAR_VEHICLE"] * 4,
        [False] * 4,
        t0,
    )
    assert len(recs1) == 4
    assert len({r.obj_id for r in recs1}) == 4
    assert len({r.slot_idx for r in recs1}) == 4
    assert all(r.lifecycle == ObjectLifecycleState.TENTATIVE for r in recs1)

    recs2, _ = reg.observe_batch(
        ["u0", "u1", "u2", "u3"],
        ["REGULAR_VEHICLE"] * 4,
        [False] * 4,
        t0 + 100_000_000,
    )
    assert all(r.lifecycle == ObjectLifecycleState.ACTIVE for r in recs2)

    # Snapshot lease pins (slot_idx, slot_gen) of all 4 slots -> cannot recycle into them while pinned
    pinned_pairs = reg.active_slot_gens()
    reg.pin_slot_gens(pinned_pairs)
    with pytest.raises(IdentityCapacityError):
        reg.observe_batch(["u4"], ["REGULAR_VEHICLE"], [False], t0 + 2_000_000_000)

    # Once snapshot releases its pin and existing tracks age out, slots are recycled with higher slot_gen
    reg.unpin_slot_gens(pinned_pairs)
    old_gens = {r.slot_idx: r.slot_gen for r in recs2}

    ckpt = reg.checkpoint()
    recs_new, retired = reg.observe_batch(
        ["u4", "u5", "u6", "u7"],
        ["REGULAR_VEHICLE"] * 4,
        [False] * 4,
        t0 + 2_000_000_000,
    )
    assert len(retired) == 4
    assert all(r.lifecycle == ObjectLifecycleState.RETIRED for r in retired)
    assert len({r.obj_id for r in recs_new}) == 4
    assert all(r.slot_gen > old_gens[r.slot_idx] for r in recs_new)

    # Exact rollback restores pre-eviction identities and generations
    reg.restore(ckpt)
    assert {r.source_uid for r in reg.records.values()} == {"u0", "u1", "u2", "u3"}
    assert {r.slot_idx: r.slot_gen for r in reg.records.values()} == old_gens

    # Drive cumulative identities >= 3x max_slots with deterministic slot reuse and occlusion->reappear
    for k in range(8, 22):
        ts = t0 + k * 2_000_000_000
        batch_recs, _ = reg.observe_batch([f"u{k}"], ["REGULAR_VEHICLE"], [False], ts)
        assert len(batch_recs) == 1
    assert len(reg.records) <= 4
    assert reg.next_obj_id > 15

    # Session restart with reused source UID produces a brand-new internal obj_id
    recs_s1, _ = reg.observe_batch(
        ["u0"], ["REGULAR_VEHICLE"], [False], t0 + 60_000_000_000, session_id="s1"
    )
    assert recs_s1[0].obj_id not in {r.obj_id for r in recs2}


def test_p9_02_causal_motion_kinematics_horizon_and_covariance():
    tracker = CausalMotionTracker(max_prediction_s=0.5)
    epoch = 1_700_000_000_000_000_000

    # 1) Constant velocity over irregular intervals & large AV2 epoch timestamps
    t_steps_s = [0.0, 0.05, 0.18, 0.25, 0.58, 0.60, 0.85]
    vx = 8.0
    for ts_s in t_steps_s:
        ts_ns = epoch + int(round(ts_s * 1e9))
        st = tracker.update(
            1,
            ts_ns,
            np.array([vx * ts_s, 1.5, 0.8], dtype=np.float64),
            R=yaw_to_rot_np(0.0),
            meas_vel=np.array([vx, 0.0, 0.0], dtype=np.float64),
            meas_yaw_rate=0.0,
        )
    pred_cv = tracker.predict_at(1, epoch + int(round(1.05 * 1e9)))  # +0.20s extrapolation
    assert pred_cv is not None and pred_cv.state_kind == MotionStateKind.PREDICTED
    assert abs(pred_cv.pos[0] - vx * 1.05) < 0.15
    assert pred_cv.pos_std_m > st.pos_std_m

    # Prediction beyond horizon must mark EXPIRED cleanly
    exp_cv = tracker.predict_at(1, epoch + int(round(1.50 * 1e9)))
    assert exp_cv is not None and exp_cv.state_kind == MotionStateKind.EXPIRED

    # Out-of-order stale observation cannot rewind state or corrupt future
    with pytest.raises(CausalViolationError):
        tracker.update(
            1,
            epoch + int(round(0.40 * 1e9)),
            np.array([0.0, 99.0, 0.8], dtype=np.float64),
            R=yaw_to_rot_np(1.0),
        )

    # 2) Constant turn rate (CTRV) across +/- pi boundary without wrap jump
    speed = 6.0
    yaw_rate = 0.8  # rad/s
    radius = speed / yaw_rate
    yaw0 = math.pi - 0.15
    x, y, yaw = 0.0, 0.0, yaw0
    dt = 0.05
    for k in range(12):
        ts_ns = epoch + int(round(k * dt * 1e9))
        vx_k = speed * math.cos(yaw)
        vy_k = speed * math.sin(yaw)
        st_t = tracker.update(
            2,
            ts_ns,
            np.array([x, y, 0.8], dtype=np.float64),
            R=yaw_to_rot_np(yaw),
            meas_vel=np.array([vx_k, vy_k, 0.0], dtype=np.float64),
            meas_yaw_rate=yaw_rate,
        )
        # Advance exact CTRV truth step
        yaw_n = wrap_angle_rad(yaw + yaw_rate * dt)
        x += radius * (math.sin(yaw + yaw_rate * dt) - math.sin(yaw))
        y += radius * (-math.cos(yaw + yaw_rate * dt) + math.cos(yaw))
        yaw = yaw_n

    assert abs(st_t.yaw_rate - yaw_rate) < 0.20
    pred_turn = tracker.predict_at(2, epoch + int(round(11 * dt * 1e9 + 0.15 * 1e9)))
    assert pred_turn is not None
    # Verify exact CTRV continuation crosses +/- pi smoothly
    yaw_exp = wrap_angle_rad(yaw0 + yaw_rate * (11 * dt + 0.15))
    assert abs(wrap_angle_rad(pred_turn.yaw_rad - yaw_exp)) < 0.08

    # 3) Braking / deceleration clamp (must stop cleanly without reversing backward)
    for k in range(8):
        tk = k * 0.1
        v_k = max(0.0, 6.0 - 4.0 * tk)
        x_k = 6.0 * tk - 0.5 * 4.0 * tk * tk if tk <= 1.5 else 4.5
        tracker.update(
            3,
            epoch + int(round(tk * 1e9)),
            np.array([x_k, 0.0, 0.8], dtype=np.float64),
            R=yaw_to_rot_np(0.0),
            meas_vel=np.array([v_k, 0.0, 0.0], dtype=np.float64),
            meas_yaw_rate=0.0,
        )
    pred_brake = tracker.predict_at(3, epoch + int(round(1.10 * 1e9)))  # +0.4s past 0.7s
    assert pred_brake is not None and pred_brake.vel[0] >= -1e-6

    # 4) Missing velocity/yaw-rate flag preserves explicit measurement provenance
    st_unmeas = tracker.update(
        4,
        epoch,
        np.array([1.0, 2.0, 0.8], dtype=np.float64),
        R=yaw_to_rot_np(0.0),
        meas_vel=None,
        meas_yaw_rate=None,
        source_mode="camera_only",
    )
    assert st_unmeas.has_measured_vel is False
    assert st_unmeas.source_mode == "camera_only"


def test_p9_03_object_canonical_fusion_motion_comp_and_completion_provenance():
    dev = torch.device("cpu")
    mem = ObjectMemory(
        dev, max_tracks=8, voxel_m=0.08, keep_s=3.0, max_points_per_object=120, max_points=300
    )
    mem.ground_clear_m = 0.10

    # Canonical body points on front & RIGHT side ONLY (y > 0) so symmetry mirrors left side (y < 0)
    y_l = torch.linspace(0.2, 0.9, 8)
    z_l = torch.linspace(-0.5, 0.6, 5)
    yy, zz = torch.meshgrid(y_l, z_l, indexing="ij")
    loc_gt = torch.stack(
        [torch.full_like(yy.reshape(-1), 2.0), yy.reshape(-1), zz.reshape(-1)], dim=-1
    )
    # Add ground points that should be filtered out by ground_clear_m=0.10
    ground_pts = torch.tensor([[0.0, 0.0, -0.78], [0.5, 0.2, -0.76]], dtype=torch.float32)
    loc_with_ground = torch.cat([loc_gt, ground_pts], dim=0)

    for k in range(5):
        t = 10.0 + k * 0.1
        yaw = 0.25 * k * 0.1
        R = torch.tensor(yaw_to_rot_np(yaw), dtype=torch.float32)
        c = torch.tensor([5.0 + 4.0 * k * 0.1, 1.0, 0.8], dtype=torch.float32)
        # Observation captured 20ms later than box.t_ref -> verify motion-compensated back-projection
        t_obs = t + 0.02
        c_obs = c + torch.tensor([4.0 * 0.02, 0.0, 0.0], dtype=torch.float32)
        R_obs = torch.tensor(yaw_to_rot_np(yaw + 0.25 * 0.02), dtype=torch.float32)
        w_pts = loc_with_ground @ R_obs.T + c_obs
        obs = (
            w_pts,
            torch.full((len(w_pts), 3), 0.7),
            torch.full((len(w_pts),), 0.04),
            torch.zeros(len(w_pts), dtype=torch.long),
            torch.full((len(w_pts),), t_obs),
        )
        bx = _box_batch(
            ["car_A"], [c.tolist()], [[4.0, 0.0, 0.0]], t_ref=t, yaws=[yaw], w_list=[0.25]
        )
        mem.update(bx, obs, t)

    # All canonical points remain tightly bound to canonical shell & ground points rejected
    assert len(mem.store.local) <= 120
    assert float(mem.store.local[:, 2].min()) > -0.8 + 0.10 - 1e-4
    # Motion compensation keeps canonical x dispersion near zero (no trailing shells!)
    non_ground_dx = float((mem.store.local[:, 0] - 2.0).abs().max())
    assert non_ground_dx < 0.08

    # Verify completion provenance stays explicitly distinct from observed points
    snap = mem.build_dynamic_snapshot(
        scene_version=1, input_version=1, t_ref_ns=10_400_000_000, t_ref=10.4, symmetry=True
    )
    obs_pts = snap.observed_tuple
    assert obs_pts is not None
    # observed_tuple[11] is qk; qk == 2 means COMPLETED, real observed points are >= 6
    qk_pts = obs_pts[11]
    assert int((qk_pts == 2).sum()) > 0
    assert int(((qk_pts == 6) | (qk_pts == 7)).sum()) > 0
    g_out, n_obs, n_comp, clamped = snap.gather_at(10.5, include_completed=True)
    assert n_obs > 0 and n_comp > 0 and not clamped and len(g_out) == n_obs + n_comp


def test_p9_04_selective_carving_static_spatial_protection_and_rollback(tmp_path):
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.10, max_static=10_000)
    smap, _rmgr = gmap.attach_spatial_world(chunk_size_m=15.0)
    protector = gmap.static_protector

    # Parked car sits across x=15.0m chunk boundary at center=(15.0, 2.0, 0.8), plus underlying road (z=0.02) and adjacent wall (y=5.5)
    gx, gy = np.meshgrid(np.linspace(12.0, 18.0, 25), np.linspace(0.5, 3.5, 13), indexing="ij")
    road_xyz = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.02)], axis=-1).astype(
        np.float32
    )
    wall_xyz = np.stack(
        [np.linspace(12.0, 18.0, 20), np.full(20, 5.5), np.full(20, 1.8)], axis=-1
    ).astype(np.float32)
    # Parked car static shell inside body
    cx, cy, cz = np.meshgrid(
        np.linspace(13.5, 16.5, 8),
        np.linspace(1.3, 2.7, 5),
        np.linspace(0.35, 1.35, 4),
        indexing="ij",
    )
    parked_car_xyz = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=-1).astype(np.float32)
    # Newly revealed road observation AFTER car moves at t=2.0 (t_seen=2.5)
    revealed_road = np.array([[15.0, 2.0, 0.5], [15.3, 2.1, 0.6]], dtype=np.float32)

    pts_early = np.concatenate([road_xyz, wall_xyz, parked_car_xyz], axis=0)
    gmap.insert_static(
        Gaussians(
            torch.from_numpy(pts_early),
            torch.full((len(pts_early), 3), 0.5),
            torch.full((len(pts_early),), 0.05),
        ),
        1.0,
    )
    gmap.sync_static_to_spatial(build_lods=True)
    gmap.insert_static(
        Gaussians(
            torch.from_numpy(revealed_road),
            torch.full((len(revealed_road), 3), 0.6),
            torch.full((len(revealed_road),), 0.05),
        ),
        2.5,
    )
    pts = np.concatenate([pts_early, revealed_road], axis=0)

    # Archive older chunk tail to prove selective carving cleans archived spatial tails + rebuilds LODs too
    ck_key = next(iter(smap.chunks.keys()))
    archived_payload = ChunkPayload(
        local_xyz=(parked_car_xyz[:12] - smap.chunks[ck_key].origin_np).astype(np.float32),
        rgb=np.full((12, 3), 0.5, dtype=np.float32),
        radius=np.full(12, 0.05, dtype=np.float32),
        q=np.ones(12, dtype=np.int32),
        n_obs=np.ones(12, dtype=np.int32),
        t_seen=np.ones(12, dtype=np.float64),
        farflag=np.zeros(12, dtype=bool),
        quality_kind=np.ones(12, dtype=np.int32),
        confidence=np.ones(12, dtype=np.float32),
    )
    smap._archived_tails[ck_key] = [archived_payload]

    smap.begin_transaction()
    ckpt = gmap.checkpoint()
    n_road_wall_before = len(road_xyz) + len(wall_xyz) + len(revealed_road)

    # Classifier emits selective carve when parked car starts moving at t=2.0
    clf = DynamicOwnershipClassifier(move_dist_m=1.0, min_speed_mps=1.0, quarantine_min_obs=2)
    own1, c1 = clf.classify_and_collect_carves(
        [
            {
                "obj_id": 10,
                "source_uid": "parked",
                "pos": [15.0, 2.0, 0.8],
                "R": np.eye(3),
                "half": [2.0, 0.9, 0.8],
                "vel": [0.0, 0.0, 0.0],
                "obs_count": 1,
            }
        ],
        ts_ns=1_000_000_000,
    )
    assert own1[10] == OwnershipKind.AMBIGUOUS and len(c1) == 0

    own2, c2 = clf.classify_and_collect_carves(
        [
            {
                "obj_id": 10,
                "source_uid": "parked",
                "pos": [17.0, 2.0, 0.8],
                "R": np.eye(3),
                "half": [2.0, 0.9, 0.8],
                "vel": [3.0, 0.0, 0.0],
                "obs_count": 2,
            }
        ],
        ts_ns=2_000_000_000,
    )
    assert own2[10] == OwnershipKind.DYNAMIC_RIGID and len(c2) == 1

    res = protector.apply_carve_events(gmap, c2, build_lods=True)
    assert res["active_carved"] >= len(parked_car_xyz) * 0.9
    assert res["spatial_carved"] >= len(parked_car_xyz)
    assert res["chunks_repaired"] >= 1
    # Road, wall, and post-move revealed observations are NOT erased
    after_xyz = gmap.static.xyz.numpy()
    road_kept = int((after_xyz[:, 2] < 0.05).sum())
    wall_kept = int((after_xyz[:, 1] > 5.0).sum())
    post_kept = int((gmap.t_seen.numpy() > 2.2).sum())
    assert road_kept == len(road_xyz)
    assert wall_kept == len(wall_xyz)
    assert post_kept == len(revealed_road)

    # Archived tail inside carved footprint was cleaned cleanly
    assert sum(len(p.local_xyz) for p in smap._archived_tails.get(ck_key, [])) == 0

    # Transaction rollback restores active map, spatial chunks, and archived tails identically
    gmap.restore(ckpt)
    assert len(gmap.static) == len(pts)
    assert sum(len(p.local_xyz) for p in smap._archived_tails.get(ck_key, [])) == 12


def test_p9_05_occlusion_visibility_reappearance_and_crossing_association():
    occ = OcclusionEvaluator(
        max_render_occlusion_s=0.5, max_retain_geometry_s=2.0, depart_range_m=50.0
    )
    t0 = 10_000_000_000
    # Camera at origin looking down +x
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_cw = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    depth = np.full((480, 640), 12.0, dtype=np.float32)  # Occluder wall/truck at depth 12 m
    views = {"FRONT": SimpleNamespace(K=K, T_cam_world=T_cw, depth=depth)}
    ego = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # Object 1 at x=10m (in front of occluder) -> OBSERVED
    # Object 2 at x=20m (behind occluder at 12m, not observed this tick) -> FULL_OCCLUDED
    # Object 3 at x=60m -> DEPARTED
    vis = occ.evaluate(
        [
            {
                "obj_id": 1,
                "pos": [10.0, 0.0, 0.0],
                "R": np.eye(3),
                "half": [2.0, 1.0, 0.8],
                "last_obs_ns": t0,
                "observed_in_tick": True,
            },
            {
                "obj_id": 2,
                "pos": [20.0, 0.0, 0.0],
                "R": np.eye(3),
                "half": [2.0, 1.0, 0.8],
                "last_obs_ns": t0 - 200_000_000,
                "observed_in_tick": False,
            },
            {
                "obj_id": 3,
                "pos": [60.0, 0.0, 0.0],
                "R": np.eye(3),
                "half": [2.0, 1.0, 0.8],
                "last_obs_ns": t0 - 200_000_000,
                "observed_in_tick": False,
            },
        ],
        views=views,
        ego_pos=ego,
        t_now_ns=t0,
    )
    assert vis[1].state == VisibilityState.OBSERVED and vis[1].should_render
    assert (
        vis[2].state == VisibilityState.FULL_OCCLUDED
        and vis[2].should_render
        and vis[2].should_keep_geometry
    )
    assert vis[3].state == VisibilityState.DEPARTED

    # After 0.8s occlusion (> 0.5s render limit, < 2.0s retain limit): stops rendering blindly while preserving canonical geometry
    vis_late = occ.evaluate(
        [
            {
                "obj_id": 2,
                "pos": [20.0, 0.0, 0.0],
                "R": np.eye(3),
                "half": [2.0, 1.0, 0.8],
                "last_obs_ns": t0 - 200_000_000,
                "observed_in_tick": False,
            }
        ],
        views=views,
        ego_pos=ego,
        t_now_ns=t0 + 600_000_000,
    )
    assert vis_late[2].should_render is False and vis_late[2].should_keep_geometry is True

    # Reappearance restores OBSERVED cleanly
    vis_back = occ.evaluate(
        [
            {
                "obj_id": 2,
                "pos": [20.5, 0.0, 0.0],
                "R": np.eye(3),
                "half": [2.0, 1.0, 0.8],
                "last_obs_ns": t0 + 700_000_000,
                "observed_in_tick": True,
            }
        ],
        views=views,
        ego_pos=ego,
        t_now_ns=t0 + 700_000_000,
    )
    assert vis_back[2].state == VisibilityState.OBSERVED and vis_back[2].should_render

    # Ambiguous crossing detection rejects unsafe swap
    matches, unm = occ.uncertainty_aware_associate(
        [(10, np.array([5.0, 0.0, 0.0]), 0.5), (11, np.array([5.3, 0.0, 0.0]), 0.5)],
        [np.array([5.15, 0.0, 0.0])],
        ambiguity_ratio=1.6,
    )
    assert len(matches) == 0 and unm == [0]


def test_p9_06_nonrigid_transient_budget_decay_and_camera_only_adapter():
    dev = torch.device("cpu")
    nr = NonRigidTransientManager(
        dev,
        keep_deformable_s=0.30,
        keep_transient_s=0.25,
        half_life_s=0.15,
        max_points=50,
        max_points_per_obj=20,
    )
    t0_ns = 5_000_000_000

    ped = torch.randn(35, 3)
    tr = torch.randn(40, 3)
    nr.update(
        t0_ns,
        new_xyz=torch.cat([ped, tr], dim=0),
        new_rgb=torch.ones(75, 3),
        new_radius=torch.full((75,), 0.05),
        new_vel=torch.cat(
            [torch.tensor([[2.0, 0.0, 0.0]]).expand(35, 3), torch.zeros(40, 3)], dim=0
        ),
        new_t_obs_ns=torch.full((75,), t0_ns, dtype=torch.int64),
        new_obj_id=torch.cat(
            [torch.full((35,), 101, dtype=torch.int64), torch.full((40,), -1, dtype=torch.int64)]
        ),
        active_deformable_ids={101},
    )

    assert len(nr.gather_at(5.05)) <= 50
    ckpt = nr.checkpoint()
    # Past keep_deformable_s + keep_transient_s everything expires cleanly
    nr.update(t0_ns + 400_000_000)
    assert len(nr.gather_at(5.40)) == 0
    nr.restore(ckpt)
    assert len(nr.gather_at(5.05)) > 0

    # CameraOnlySource transient adapter via GeometryUpdater
    gmap = StreamingGaussianMap(dev, max_static=1000)
    gmap.objects.nonrigid = nr
    empty_g = Gaussians(
        torch.zeros((0, 3), device=dev),
        torch.zeros((0, 3), device=dev),
        torch.zeros((0,), device=dev),
    )
    src = SimpleNamespace(
        last_views=None,
        shadow_margin=0.0,
        started_moving=[],
        checkpoint=lambda: None,
        restore=lambda c: None,
        update=lambda frame: (
            Gaussians(torch.tensor([[1.0, 2.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05])),
            Gaussians(torch.tensor([[2.0, 2.0, 0.5]]), torch.ones(1, 3), torch.tensor([0.05])),
            None,
            5.5,
        ),
    )
    from reality_view.runtime.pipeline.causal import CausalInputSnapshot
    from reality_view.runtime.pipeline.snapshot import MapSnapshot
    from reality_view.runtime.pipeline.snapshot import SceneSnapshot

    init_snap_nr = SceneSnapshot(
        scene_version=0,
        input_version=0,
        tick_id=0,
        t_ref_ns=0,
        t_ref=0.0,
        source_name="camera",
        map_snap=gmap.snapshot(),
    )
    vm = SceneVersionManager(init_snap_nr, dyn_registry=gmap.objects.registry)
    upd = GeometryUpdater(
        src,
        gmap,
        {
            "sky": False,
            "ego_car": False,
            "proj_tex": False,
            "ground_mosaic": False,
            "completion": False,
            "persist_s": 0.0,
        },
        dev,
        SimpleNamespace(add=lambda *a, **k: None),
        lambda: None,
        addons=SceneAddons(),
    )
    frame = CausalInputSnapshot.from_frameset(
        SimpleNamespace(
            tick_idx=1,
            tick_ts_ns=5_500_000_000,
            T_world_ego_at_tick=np.eye(4, dtype=np.float64),
            images={"FRONT": np.zeros((16, 16, 3), dtype=np.uint8)},
            image_ts_ns={"FRONT": 5_500_000_000},
            K={
                "FRONT": np.array(
                    [[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float32
                )
            },
            T_ego_cam={"FRONT": np.eye(4, dtype=np.float32)},
            T_world_ego_at_image={"FRONT": np.eye(4, dtype=np.float64)},
        ),
        input_version=1,
    )
    snap, _gc, _tr, _tv, _gms = upd.run(frame)
    assert snap is not None and snap.dynamic_scene is not None
    assert vm.try_publish(snap).accepted
    got, lease = vm.acquire_latest()
    try:
        assert got is not None and got.dynamic_scene is not None
        assert got.dynamic_scene.objects == ()
        assert (
            got.dynamic_scene.observed_tuple is not None
            and len(got.dynamic_scene.observed_tuple[0]) == 0
        )
        assert len(got.gather_dynamic(5.55)[0]) >= 1
    finally:
        lease.release()


def test_p9_07_dynamic_scene_snapshot_concurrent_isolation_and_causality():
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, max_static=1000)
    gmap.objects = ObjectMemory(dev, max_tracks=3)
    from reality_view.runtime.pipeline.snapshot import MapSnapshot
    from reality_view.runtime.pipeline.snapshot import SceneSnapshot

    empty_g = Gaussians(
        torch.zeros((0, 3), device=dev),
        torch.zeros((0, 3), device=dev),
        torch.zeros((0,), device=dev),
    )
    init_snap = SceneSnapshot(
        scene_version=0,
        input_version=0,
        tick_id=0,
        t_ref_ns=0,
        t_ref=0.0,
        source_name="oracle",
        map_snap=gmap.snapshot(),
    )
    vm = SceneVersionManager(init_snap, dyn_registry=gmap.objects.registry)

    obs1 = (
        torch.tensor([[10.0, 1.0, 0.8], [10.2, 1.0, 0.9]]),
        torch.full((2, 3), 0.2),
        torch.tensor([0.05, 0.05]),
        torch.tensor([0, 0], dtype=torch.long),
        torch.tensor([1.0, 1.0]),
    )
    b1 = _box_batch(["c1"], [[10.0, 1.0, 0.8]], [[4.0, 0.0, 0.0]], 1.0)
    gmap.update_objects(b1, obs1, 1.0)
    d1 = gmap.objects.build_dynamic_snapshot(1, 1, 1_000_000_000, 1.0)

    s1 = SceneSnapshot(
        scene_version=1,
        input_version=1,
        tick_id=1,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        source_name="oracle",
        map_snap=gmap.snapshot(),
        dynamic_scene=d1,
    )
    dec = vm.try_publish(s1)
    assert dec.accepted

    # Hold lease on snapshot 1 while ObjectMemory mutates & tries to overwrite / retire slots
    snap1, lease1 = vm.acquire_latest()
    try:
        g_before = snap1.gather_dynamic(1.05)[0].xyz.clone()
        assert gmap.objects.registry.is_slot_pinned(0, 1)
        for k in range(2, 6):
            bk = _box_batch([f"new_{k}"], [[float(k), 0.0, 0.8]], [[1.0, 0.0, 0.0]], 10.0 + k)
            ok_g = (
                torch.tensor([[float(k), 0.0, 0.8]]),
                torch.ones(1, 3),
                torch.tensor([0.05]),
                torch.tensor([0], dtype=torch.long),
                torch.tensor([10.0 + k]),
            )
            gmap.update_objects(bk, ok_g, 10.0 + k)
        # Slot 0 stays pinned in awaiting_unpin (never overwritten while lease1 active!)
        assert 0 in gmap.objects.registry._awaiting_unpin_slots
        assert gmap.objects.registry.slot_gens[0] == 1
        g_after = snap1.gather_dynamic(1.05)[0].xyz
        assert torch.allclose(g_before, g_after)
    finally:
        lease1.release()

    # Publish empty s2 so s1 retires and gets reclaimed cleanly -> slot 0 becomes free for reuse
    s2 = SceneSnapshot(
        scene_version=2,
        input_version=2,
        tick_id=2,
        t_ref_ns=16_000_000_000,
        t_ref=16.0,
        source_name="oracle",
        map_snap=gmap.snapshot(),
    )
    assert vm.try_publish(s2).accepted
    vm.gc_retired(wait=True)
    assert 0 not in gmap.objects.registry._awaiting_unpin_slots
    assert not gmap.objects.registry.is_slot_pinned(0, 1)

    # Causality check rejects snapshot whose dynamic observation exceeds scene horizon
    from reality_view.reconstruction.dynamic import TransientSnapshot

    enforcer = CausalEnforcer()
    bad_dyn = DynamicSceneSnapshot(
        scene_version=2,
        input_version=2,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        objects=(),
        nonrigid_snapshot=TransientSnapshot(
            xyz=torch.tensor([[0.0, 0.0, 0.0]]),
            rgb=torch.ones(1, 3),
            radius=torch.tensor([0.05]),
            vel=torch.zeros(1, 3),
            t_obs_ns=torch.tensor([2_000_000_000], dtype=torch.int64),  # FUTURE!
            confidence=torch.tensor([1.0]),
            obj_id=torch.tensor([0], dtype=torch.int64),
            t_ref_ns=1_000_000_000,
        ),
    )
    errs = validate_dynamic_scene_snapshot(
        bad_dyn, scene_t_ref_ns=1_000_000_000, max_horizon_ns=1_000_000_000
    )
    assert len(errs) > 0
    bad_scene = SceneSnapshot(
        scene_version=2,
        input_version=2,
        tick_id=2,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        source_name="oracle",
        map_snap=gmap.snapshot(),
        dynamic_scene=bad_dyn,
    )
    with pytest.raises(CausalViolationError):
        enforcer.validate_scene_causality(bad_scene, 1_000_000_000)


def test_p9_08_4d_persistence_replay_continuation_corruption_and_p8_compat(tmp_path):
    dev = torch.device("cpu")
    world_dir = tmp_path / "test_world.rvworld"

    # Build a static+dynamic world across 3 ticks
    gmap = StreamingGaussianMap(dev, voxel_m=0.10, max_static=5000)
    smap, _rmgr = gmap.attach_spatial_world(world_dir=str(world_dir), chunk_size_m=15.0)
    rec = DynamicWorldRecorder()
    gmap.dynamic_recorder = rec

    st_pts = Gaussians(
        torch.tensor([[2.0, 2.0, 0.0], [3.0, 2.0, 0.0]]),
        torch.full((2, 3), 0.4),
        torch.full((2,), 0.05),
    )
    gmap.insert_static(st_pts, 1.0)
    gmap.sync_static_to_spatial()

    for k in range(3):
        t = 1.0 + k * 0.2
        cx = 10.0 + 5.0 * k * 0.2
        bx = _box_batch(["ego_neighbor"], [[cx, 0.0, 0.8]], [[5.0, 0.0, 0.0]], t_ref=t)
        obs = (
            torch.tensor([[cx + 1.5, 0.2, 0.8]]),
            torch.tensor([[0.9, 0.1, 0.1]]),
            torch.tensor([0.05]),
            torch.tensor([0], dtype=torch.long),
            torch.tensor([t]),
        )
        gmap.update_objects(bx, obs, t)
        dyn_snap = gmap.objects.build_dynamic_snapshot(
            k + 1, k + 1, int(round(t * 1e9)), t, symmetry=True
        )
        rec.record_snapshot(dyn_snap, store=gmap.objects.store)

    import logging

    save_final_world(world_dir, gmap, {"world_chunk_size_m": 15.0}, logging.getLogger("test_p9_08"))
    assert (world_dir / "manifest.json").exists()
    assert (world_dir / "dynamic" / "index.json").exists()

    # Readback & checksum verification
    reader = DynamicWorldReader(world_dir, verify_checksums=True)
    integ = reader.verify_integrity()
    assert integ["has_dynamic"] and integ["verified_objects"] == 1

    # Strict causal query at t=1.50 (predicting from last obs t=1.40) vs labeled offline interpolation at t=1.10
    qc = reader.query_at(1_500_000_000, causal=True, max_prediction_s=0.30)
    assert len(qc["objects"]) == 1 and qc["mode"] == "causal_online_replay"
    obj_q = next(iter(qc["objects"].values()))
    assert obj_q["causal"] is True
    assert abs(obj_q["pos"][0] - 12.5) < 0.15

    # Causal query way past horizon returns no predicted object pose; offline interpolation allowed ONLY when explicitly requested
    assert len(reader.query_at(5_000_000_000, causal=True, max_prediction_s=0.30)["objects"]) == 0
    qi = reader.query_at(1_100_000_000, causal=False, allow_offline_interp=True)
    assert (
        qi["mode"] == "offline_interpolated"
        and next(iter(qi["objects"].values()))["causal"] is False
    )

    # Export PLY in composed / static_only / object modes + trajectories json
    ply_comp = tmp_path / "composed.ply"
    ply_stat = tmp_path / "static.ply"
    ply_obj = tmp_path / "obj.ply"
    traj_json = tmp_path / "traj.json"
    c1 = reader.export_ply(ply_comp, mode="composed", t_ns=1_400_000_000)
    c2 = reader.export_ply(ply_stat, mode="static_only")
    c3 = reader.export_ply(ply_obj, mode="object", t_ns=1_400_000_000, obj_id=1)
    reader.export_trajectories_json(traj_json)
    assert c1["points"] == c2["points"] + c3["points"]
    assert traj_json.exists() and len(json.loads(traj_json.read_text())["objects"]) == 1

    # Continuation preserves monotonic next_obj_id and isolates new session namespace
    seed = reader.continuation_seed()
    assert seed["next_obj_id"] > 1
    gmap2 = StreamingGaussianMap(dev)
    gmap2.objects = ObjectMemory(dev, max_tracks=8, session_id="s1")
    gmap2.attach_spatial_world(str(world_dir), continue_existing=True, scene_id="s1")
    assert gmap2.objects.registry.next_obj_id >= seed["next_obj_id"]

    # Corruption detection raises CorruptDynamicRecordError
    traj_path = world_dir / "dynamic" / "trajectories.npz"
    raw = bytearray(traj_path.read_bytes())
    raw[-10] ^= 0xFF
    traj_path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDynamicRecordError):
        DynamicWorldReader(world_dir, verify_checksums=True).verify_integrity(verify_checksums=True)

    # spatial mapping backward compat: static-only .rvworld without dynamic/ opens cleanly
    static_only_dir = tmp_path / "static_p8.rvworld"
    PersistentWorldStore(static_only_dir).save_world(smap)
    r_p8 = DynamicWorldReader(static_only_dir)
    assert not r_p8.has_dynamic and not r_p8.verify_integrity()["has_dynamic"]
