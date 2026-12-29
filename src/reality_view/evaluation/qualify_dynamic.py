#!/usr/bin/env python
"""dynamic reconstruction Complete Qualification Runner: Controlled Scenarios + AV2 319f + 4D Persistence + 30-Min Soak."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.reconstruction.dynamic import (
    CausalMotionTracker,
    CorruptDynamicRecordError,
    DynamicIdentityRegistry,
    DynamicOwnershipClassifier,
    DynamicSceneSnapshot,
    DynamicWorldReader,
    DynamicWorldRecorder,
    MotionStateKind,
    NonRigidTransientManager,
    ObjectLifecycleState,
    OcclusionEvaluator,
    OwnershipKind,
    TransientSnapshot,
    VisibilityState,
    validate_dynamic_scene_snapshot,
    wrap_angle_rad,
    yaw_to_rot_np,
)
from reality_view.runtime.pipeline.causal import CausalEnforcer, CausalViolationError
from reality_view.runtime.pipeline.recorder import save_final_world
from reality_view.runtime.pipeline.versioning import SceneVersionManager
from reality_view.mapping.spatial import PersistentWorldStore, export_world_streaming_ply
from reality_view.mapping.spatial.chunk import ChunkPayload
from reality_view.reconstruction.gaussian.oracle_boxes import Boxes
from reality_view.mapping.stream_map import Gaussians, ObjectMemory, StreamingGaussianMap
from reality_view.cli import capture as run_live
from reality_view.evaluation import qualify_runtime

DEFAULT_LOG = Path(
    os.environ.get(
        "RV_TEST_LOG", "E:/Development/Datasets/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"
    )
)
P61_TOUR319_DIR = ROOT / "runs" / "20261219_182324_p61_tour319_full"
P81_SPATIAL_COLD_DIR = ROOT / "runs" / "20261225_222350_p8_1_spatial_cold_full_r1"
P81_WORLD_DIR = ROOT / "runs" / "p8_1_spatial_world_cold_r1"
P81_SUMMARY_PATH = ROOT / "runs" / "p8_1_qualification_summary.json"
RUNS_DIR = ROOT / "runs"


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
    half = torch.tensor([half_val or [2.2, 1.0, 0.8]] * n, dtype=torch.float32, device=dev)
    R = torch.tensor(
        np.stack([yaw_to_rot_np(0.0 if yaws is None else yaws[i]) for i in range(n)]),
        dtype=torch.float32,
        device=dev,
    )
    w = torch.tensor([0.0] * n if w_list is None else w_list, dtype=torch.float32, device=dev)
    deform = torch.tensor([False] * n if deforms is None else deforms, dtype=torch.bool, device=dev)
    return Boxes(
        list(uids),
        deform,
        c,
        R,
        half,
        v,
        float(t_ref),
        w,
        categories=cats,
        source_mode="oracle_assisted",
    )


def _fnum(v: Any) -> float | None:
    return qualify_runtime._finite_float(v)


def run_synthetic_qualification(work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all dynamic reconstruction-01..dynamic reconstruction-08 controlled synthetic scenarios & dynamic reconstruction-G01..G07 invariant proofs."""
    work_dir.mkdir(parents=True, exist_ok=True)
    epoch = 1_700_000_000_000_000_000
    g_flags = {f"P9-G0{i}": 0 for i in range(1, 8)}

    # ------------------------------------------------------------------
    # S1..S4: Motion kinematics (CV, CTRV + +/-pi wrap, Braking, Stop-Go)
    # ------------------------------------------------------------------
    tr = CausalMotionTracker(max_prediction_s=0.5)
    # S1 Straight CV
    cv_errs_m, cv_yaw_errs = [], []
    vx = 10.0
    for k in range(20):
        tk = k * 0.05
        ts_ns = epoch + int(round(tk * 1e9))
        px = vx * tk
        tr.update(
            1,
            ts_ns,
            np.array([px, 2.0, 0.8]),
            yaw_to_rot_np(0.0),
            meas_vel=np.array([vx, 0.0, 0.0]),
            meas_yaw_rate=0.0,
        )
        if k >= 3 and k < 19:
            q_s = tk + 0.10
            q_ns = epoch + int(round(q_s * 1e9))
            st_p = tr.predict_at(1, q_ns)
            assert st_p is not None
            cv_errs_m.append(
                float(np.linalg.norm(np.array(st_p.pos) - np.array([vx * q_s, 2.0, 0.8])))
            )
            cv_yaw_errs.append(abs(math.degrees(wrap_angle_rad(st_p.yaw_rad))))

    # S2 CTRV crossing +/- pi
    ctrv_errs_m, ctrv_yaw_errs = [], []
    spd, wr = 7.0, 0.85
    rad = spd / wr
    x, y, yaw = 0.0, 0.0, math.pi - 0.25
    for k in range(20):
        tk = k * 0.05
        ts_ns = epoch + int(round(tk * 1e9))
        tr.update(
            2,
            ts_ns,
            np.array([x, y, 0.8]),
            yaw_to_rot_np(yaw),
            meas_vel=np.array([spd * math.cos(yaw), spd * math.sin(yaw), 0.0]),
            meas_yaw_rate=wr,
        )
        if k >= 4:
            dt_q = 0.10
            st_p = tr.predict_at(2, ts_ns + int(round(dt_q * 1e9)))
            assert st_p is not None
            y_gt = wrap_angle_rad(yaw + wr * dt_q)
            x_gt = x + rad * (math.sin(yaw + wr * dt_q) - math.sin(yaw))
            yy_gt = y + rad * (-math.cos(yaw + wr * dt_q) + math.cos(yaw))
            ctrv_errs_m.append(
                float(np.linalg.norm(np.array(st_p.pos[:2]) - np.array([x_gt, yy_gt])))
            )
            ctrv_yaw_errs.append(abs(math.degrees(wrap_angle_rad(st_p.yaw_rad - y_gt))))
        dt = 0.05
        x += rad * (math.sin(yaw + wr * dt) - math.sin(yaw))
        y += rad * (-math.cos(yaw + wr * dt) + math.cos(yaw))
        yaw = wrap_angle_rad(yaw + wr * dt)

    # S3 Braking clamp + horizon expiry check
    for k in range(10):
        tk = k * 0.1
        vk = max(0.0, 8.0 - 5.0 * tk)
        xk = 8.0 * tk - 0.5 * 5.0 * tk * tk if tk <= 1.6 else 6.4
        tr.update(
            3,
            epoch + int(round(tk * 1e9)),
            np.array([xk, 0.0, 0.8]),
            yaw_to_rot_np(0.0),
            meas_vel=np.array([vk, 0.0, 0.0]),
            meas_yaw_rate=0.0,
        )
    st_brk = tr.predict_at(3, epoch + int(round(1.30 * 1e9)))
    st_exp = tr.predict_at(3, epoch + int(round(2.00 * 1e9)))
    braking_no_reverse = bool(st_brk is not None and st_brk.vel[0] >= -1e-6)
    horizon_expired_ok = bool(st_exp is not None and st_exp.state_kind == MotionStateKind.EXPIRED)

    # S4 Stop-and-go
    sg_states = []
    for k in range(12):
        tk = k * 0.1
        if k < 4:
            px, vx_k = 4.0 * tk, 4.0
        elif k < 8:
            px, vx_k = 1.6, 0.0
        else:
            px, vx_k = 1.6 + 4.0 * (tk - 0.8), 4.0
        st_sg = tr.update(
            4,
            epoch + int(round(tk * 1e9)),
            np.array([px, 0.0, 0.8]),
            yaw_to_rot_np(0.0),
            meas_vel=np.array([vx_k, 0.0, 0.0]),
            meas_yaw_rate=0.0,
        )
        sg_states.append(st_sg.state_kind.value)
    stop_go_ok = (MotionStateKind.STATIONARY.value in sg_states) and (
        sg_states[-1] == MotionStateKind.MEASURED.value
    )

    cv_rmse = float(np.sqrt(np.mean(np.square(cv_errs_m))))
    ctrv_rmse = float(np.sqrt(np.mean(np.square(ctrv_errs_m))))
    max_yaw_err = float(max(max(cv_yaw_errs), max(ctrv_yaw_errs)))

    # ------------------------------------------------------------------
    # S5..S7: Occlusion, departure, crossing ambiguity
    # ------------------------------------------------------------------
    occ = OcclusionEvaluator(
        max_render_occlusion_s=0.5, max_retain_geometry_s=1.5, depart_range_m=50.0
    )
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_cw = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
    depth = np.full((480, 640), 12.0, dtype=np.float32)
    views = {"FRONT": SimpleNamespace(K=K, T_cam_world=T_cw, depth=depth)}
    v_w = occ.evaluate(
        [
            {
                "obj_id": 1,
                "pos": [20.0, 0.0, 0.0],
                "R": np.eye(3),
                "half": [2.0, 1.0, 0.8],
                "last_obs_ns": epoch,
                "observed_in_tick": False,
            }
        ],
        views,
        np.zeros(3, np.float32),
        epoch + 200_000_000,
    )
    v_p = occ.evaluate(
        [
            {
                "obj_id": 1,
                "pos": [20.0, 0.0, 0.0],
                "R": np.eye(3),
                "half": [2.0, 1.0, 0.8],
                "last_obs_ns": epoch,
                "observed_in_tick": False,
            }
        ],
        views,
        np.zeros(3, np.float32),
        epoch + 800_000_000,
    )
    v_dep = occ.evaluate(
        [
            {
                "obj_id": 2,
                "pos": [70.0, 0.0, 0.0],
                "R": np.eye(3),
                "half": [2.0, 1.0, 0.8],
                "last_obs_ns": epoch,
                "observed_in_tick": False,
            }
        ],
        views,
        np.zeros(3, np.float32),
        epoch + 200_000_000,
    )
    m_cross, u_cross = occ.uncertainty_aware_associate(
        [(10, np.array([5.0, 0.0, 0.0]), 0.5), (11, np.array([5.2, 0.0, 0.0]), 0.5)],
        [np.array([5.1, 0.0, 0.0])],
        ambiguity_ratio=1.6,
    )
    occ_continuity_ok = bool(
        v_w[1].state == VisibilityState.FULL_OCCLUDED
        and v_w[1].should_render
        and (not v_p[1].should_render)
        and v_dep[2].state == VisibilityState.DEPARTED
        and len(m_cross) == 0
        and u_cross == [0]
    )

    # ------------------------------------------------------------------
    # S8: Identity churn >= 3x capacity (dynamic reconstruction-G01) + snapshot lease isolation (dynamic reconstruction-G03)
    # ------------------------------------------------------------------
    reg = DynamicIdentityRegistry(max_slots=6, retire_after_s=1.0)
    seen_oids, collision_count = set(), 0
    for k in range(24):
        recs, _ = reg.observe_batch(
            [f"trk_{k}", f"trk_{k + 100}"],
            ["REGULAR_VEHICLE", "REGULAR_VEHICLE"],
            [False, False],
            epoch + k * 1_500_000_000,
        )
        for r in recs:
            seen_oids.add(r.obj_id)
        if len({r.slot_idx for r in reg.records.values()}) != len(reg.records):
            collision_count += 1
    g_flags["P9-G01"] = (
        1
        if (
            collision_count == 0
            and reg.conflicts_detected == 0
            and len(seen_oids) == 48
            and len(reg.records) <= 6
        )
        else 0
    )

    # Concurrent snapshot lease pinning + causal horizon rejection (dynamic reconstruction-G02, dynamic reconstruction-G03)
    dev_cpu = torch.device("cpu")
    gmap_iso = StreamingGaussianMap(dev_cpu, max_static=1000)
    gmap_iso.objects = ObjectMemory(dev_cpu, max_tracks=3)
    vm_iso = SceneVersionManager(
        (
            run_live._build_init_snapshot(gmap_iso)
            if hasattr(run_live, "_build_init_snapshot")
            else _init_scene_snap(gmap_iso)
        ),
        dyn_registry=gmap_iso.objects.registry,
    )
    bx0 = _box_batch(["iso0"], [[10.0, 0.0, 0.8]], [[4.0, 0.0, 0.0]], 1.0)
    obs0 = (
        torch.tensor([[10.5, 0.0, 0.8]]),
        torch.ones(1, 3),
        torch.tensor([0.05]),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([1.0]),
    )
    gmap_iso.update_objects(bx0, obs0, 1.0)
    from reality_view.runtime.pipeline.snapshot import SceneSnapshot

    d_iso = gmap_iso.objects.build_dynamic_snapshot(1, 1, 1_000_000_000, 1.0)
    s_iso = SceneSnapshot(
        scene_version=1,
        input_version=1,
        tick_id=1,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        source_name="oracle",
        map_snap=gmap_iso.snapshot(),
        dynamic_scene=d_iso,
    )
    assert vm_iso.try_publish(s_iso).accepted
    snap_held, lease_held = vm_iso.acquire_latest()
    try:
        xyz_b = snap_held.gather_dynamic(1.05)[0].xyz.clone()
        for k in range(2, 6):
            gmap_iso.update_objects(
                _box_batch([f"n{k}"], [[float(k), 0.0, 0.8]], [[1.0, 0.0, 0.0]], 10.0 + k),
                (
                    torch.tensor([[float(k), 0.0, 0.8]]),
                    torch.ones(1, 3),
                    torch.tensor([0.05]),
                    torch.tensor([0], dtype=torch.long),
                    torch.tensor([10.0 + k]),
                ),
                10.0 + k,
            )
        xyz_a = snap_held.gather_dynamic(1.05)[0].xyz
        cross_version_zero = int(not torch.allclose(xyz_b, xyz_a))
    finally:
        lease_held.release()
    g_flags["P9-G03"] = 1 if cross_version_zero == 0 else 0

    # dynamic reconstruction-G02 Causal violation test
    bad_dyn = DynamicSceneSnapshot(
        scene_version=2,
        input_version=2,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        objects=(),
        nonrigid_snapshot=TransientSnapshot(
            torch.zeros((1, 3)),
            torch.ones((1, 3)),
            torch.tensor([0.05]),
            torch.zeros((1, 3)),
            torch.tensor([2_000_000_000], dtype=torch.int64),
            torch.tensor([1.0]),
            torch.tensor([0], dtype=torch.int64),
            1_000_000_000,
        ),
    )
    bad_errs = validate_dynamic_scene_snapshot(
        bad_dyn, scene_t_ref_ns=1_000_000_000, max_horizon_ns=1_000_000_000
    )
    g_flags["P9-G02"] = 1 if len(bad_errs) > 0 else 0

    # ------------------------------------------------------------------
    # S10: Rotating canonical fusion ghost reduction >= 25% vs uncompensated
    # ------------------------------------------------------------------
    mem_comp = ObjectMemory(
        dev_cpu, max_tracks=8, voxel_m=0.06, max_points_per_object=150, max_points=300
    )
    y_l = torch.linspace(0.2, 0.9, 8)
    z_l = torch.linspace(-0.4, 0.5, 5)
    yy, zz = torch.meshgrid(y_l, z_l, indexing="ij")
    loc_gt = torch.stack(
        [torch.full_like(yy.reshape(-1), 2.0), yy.reshape(-1), zz.reshape(-1)], dim=-1
    )
    raw_uncomp_pts = []
    for k in range(6):
        tk = 10.0 + k * 0.1
        yaw_k = 0.35 * k * 0.1
        c_k = torch.tensor([5.0 + 6.0 * k * 0.1, 1.0, 0.8], dtype=torch.float32)
        R_k = torch.tensor(yaw_to_rot_np(yaw_k), dtype=torch.float32)
        # 30ms sensor delay between observation and box reference time
        dt_obs = 0.03
        c_obs = c_k + torch.tensor([6.0 * dt_obs, 0.0, 0.0], dtype=torch.float32)
        R_obs = torch.tensor(yaw_to_rot_np(yaw_k + 0.35 * dt_obs), dtype=torch.float32)
        w_pts = loc_gt @ R_obs.T + c_obs
        raw_loc_uncomp = (w_pts - c_k) @ R_k
        raw_uncomp_pts.append(raw_loc_uncomp)
        mem_comp.update(
            _box_batch(
                ["rotcar"], [c_k.tolist()], [[6.0, 0.0, 0.0]], t_ref=tk, yaws=[yaw_k], w_list=[0.35]
            ),
            (
                w_pts,
                torch.full((len(w_pts), 3), 0.7),
                torch.full((len(w_pts),), 0.04),
                torch.zeros(len(w_pts), dtype=torch.long),
                torch.full((len(w_pts),), tk + dt_obs),
            ),
            tk,
        )
    raw_cat = torch.cat(raw_uncomp_pts, dim=0)
    ghost_raw = float((raw_cat[:, 0] - 2.0).abs().max())
    ghost_comp = float((mem_comp.store.local[:, 0] - 2.0).abs().max())
    ghost_reduction = (ghost_raw - ghost_comp) / max(1e-6, ghost_raw)

    # ------------------------------------------------------------------
    # S9: Parked -> moving carve across chunk boundary & rollback (dynamic reconstruction-G04, dynamic reconstruction-G06)
    # ------------------------------------------------------------------
    gm_sep = StreamingGaussianMap(dev_cpu, voxel_m=0.10, max_static=10_000)
    sm_sep, _ = gm_sep.attach_spatial_world(chunk_size_m=15.0)
    gx, gy = np.meshgrid(np.linspace(12.0, 18.0, 25), np.linspace(0.5, 3.5, 13), indexing="ij")
    road_xyz = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.02)], axis=-1).astype(
        np.float32
    )
    wall_xyz = np.stack(
        [np.linspace(12.0, 18.0, 20), np.full(20, 5.5), np.full(20, 1.8)], axis=-1
    ).astype(np.float32)
    cx, cy, cz = np.meshgrid(
        np.linspace(13.5, 16.5, 8),
        np.linspace(1.3, 2.7, 5),
        np.linspace(0.35, 1.35, 4),
        indexing="ij",
    )
    parked_car_xyz = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=-1).astype(np.float32)
    pts_early = np.concatenate([road_xyz, wall_xyz, parked_car_xyz], axis=0)
    gm_sep.insert_static(
        Gaussians(
            torch.from_numpy(pts_early),
            torch.full((len(pts_early), 3), 0.5),
            torch.full((len(pts_early),), 0.05),
        ),
        1.0,
    )
    gm_sep.sync_static_to_spatial(build_lods=True)
    sm_sep.begin_transaction()
    ckpt_sep = gm_sep.checkpoint()
    clf = DynamicOwnershipClassifier(1.0, 1.0, 2)
    clf.classify_and_collect_carves(
        [
            {
                "obj_id": 10,
                "source_uid": "p",
                "pos": [15.0, 2.0, 0.8],
                "R": np.eye(3),
                "half": [2.0, 0.9, 0.8],
                "vel": [0.0, 0.0, 0.0],
                "obs_count": 1,
            }
        ],
        1_000_000_000,
    )
    _, evs_sep = clf.classify_and_collect_carves(
        [
            {
                "obj_id": 10,
                "source_uid": "p",
                "pos": [17.0, 2.0, 0.8],
                "R": np.eye(3),
                "half": [2.0, 0.9, 0.8],
                "vel": [3.0, 0.0, 0.0],
                "obs_count": 2,
            }
        ],
        2_000_000_000,
    )
    gm_sep.static_protector.apply_carve_events(gm_sep, evs_sep, build_lods=True)
    # Count any residual car points inside SpatialChunkMap above road clear height (z > 0.25 & x in [13.4,16.6] & y in [1.2,2.8])
    rem_sp = []
    for k in sm_sep.chunks:
        pl = sm_sep._get_payload(k)
        if pl is not None and len(pl) > 0:
            w = pl.local_xyz + sm_sep.chunks[k].origin_np
            rem_sp.append(w)
    w_all = np.concatenate(rem_sp, axis=0)
    residual_car_pts = int(
        (
            (w_all[:, 0] > 13.4)
            & (w_all[:, 0] < 16.6)
            & (w_all[:, 1] > 1.2)
            & (w_all[:, 1] < 2.8)
            & (w_all[:, 2] > 0.25)
        ).sum()
    )
    bg_kept_ratio = float(((w_all[:, 2] < 0.05) | (w_all[:, 1] > 5.0)).sum()) / float(
        len(road_xyz) + len(wall_xyz)
    )
    # Verify rollback restores identically (dynamic reconstruction-G06)
    gm_sep.restore(ckpt_sep)
    rollback_exact = len(gm_sep.static) == len(pts_early) and sm_sep.committed_version == 1
    g_flags["P9-G04"] = 1 if (residual_car_pts == 0 and bg_kept_ratio >= 0.98) else 0
    g_flags["P9-G06"] = 1 if rollback_exact else 0

    # ------------------------------------------------------------------
    # S11: Non-rigid & transient bounded decay + expiry (dynamic reconstruction-G07)
    # ------------------------------------------------------------------
    nr = NonRigidTransientManager(
        dev_cpu,
        keep_deformable_s=0.30,
        keep_transient_s=0.25,
        half_life_s=0.15,
        max_points=60,
        max_points_per_obj=25,
    )
    nr.update(
        5_000_000_000,
        new_xyz=torch.randn(80, 3),
        new_rgb=torch.ones(80, 3),
        new_radius=torch.full((80,), 0.05),
        new_obj_id=torch.full((80,), -1, dtype=torch.int64),
        new_t_obs_ns=torch.full((80,), 5_000_000_000, dtype=torch.int64),
    )
    nr_capped = len(nr.gather_at(5.05)) <= 60
    nr.update(5_400_000_000)
    nr_expired = len(nr.gather_at(5.40))
    g_flags["P9-G07"] = (
        1 if (nr_capped and nr_expired == 0 and len(mem_comp.store.local) <= 150) else 0
    )

    # ------------------------------------------------------------------
    # S12: 4D persistence, causal query determinism, corruption & spatial mapping compat (dynamic reconstruction-G05)
    # ------------------------------------------------------------------
    syn_world = work_dir / "syn_4d.rvworld"
    gm_p = StreamingGaussianMap(dev_cpu, voxel_m=0.10, max_static=5000)
    sm_p, _ = gm_p.attach_spatial_world(world_dir=str(syn_world), chunk_size_m=15.0)
    gm_p.dynamic_recorder = DynamicWorldRecorder()
    gm_p.insert_static(
        Gaussians(
            torch.tensor([[2.0, 2.0, 0.0], [3.0, 2.0, 0.0]]),
            torch.full((2, 3), 0.4),
            torch.full((2,), 0.05),
        ),
        1.0,
    )
    gm_p.sync_static_to_spatial()
    for k in range(3):
        t_k = 1.0 + k * 0.2
        cx_k = 10.0 + 5.0 * k * 0.2
        gm_p.update_objects(
            _box_batch(["syn_car"], [[cx_k, 0.0, 0.8]], [[5.0, 0.0, 0.0]], t_k),
            (
                torch.tensor([[cx_k + 1.5, 0.2, 0.8]]),
                torch.tensor([[0.9, 0.1, 0.1]]),
                torch.tensor([0.05]),
                torch.tensor([0], dtype=torch.long),
                torch.tensor([t_k]),
            ),
            t_k,
        )
        gm_p.dynamic_recorder.record_snapshot(
            gm_p.objects.build_dynamic_snapshot(
                k + 1, k + 1, int(round(t_k * 1e9)), t_k, symmetry=True
            ),
            store=gm_p.objects.store,
        )
    import logging

    save_final_world(syn_world, gm_p, {"world_chunk_size_m": 15.0}, logging.getLogger("p9_syn"))
    rdr = DynamicWorldReader(syn_world, verify_checksums=True)
    integ = rdr.verify_integrity()
    q_c = rdr.query_at(1_500_000_000, causal=True, max_prediction_s=0.30)
    q_i = rdr.query_at(1_100_000_000, causal=False, allow_offline_interp=True)
    ply_c = rdr.export_ply(work_dir / "syn_composed.ply", mode="composed", t_ns=1_400_000_000)
    ply_s = rdr.export_ply(work_dir / "syn_static.ply", mode="static_only")
    ply_o = rdr.export_ply(work_dir / "syn_obj.ply", mode="object", t_ns=1_400_000_000, obj_id=1)

    # Corruption injection must raise CorruptDynamicRecordError
    traj_f = syn_world / "dynamic" / "trajectories.npz"
    raw_b = bytearray(traj_f.read_bytes())
    raw_b[-8] ^= 0xFF
    traj_f.write_bytes(bytes(raw_b))
    corrupt_rejected = False
    try:
        DynamicWorldReader(syn_world, verify_checksums=True).verify_integrity(verify_checksums=True)
    except CorruptDynamicRecordError:
        corrupt_rejected = True
    g_flags["P9-G05"] = 1 if corrupt_rejected else 0

    motion_metrics = {
        "straight_cv_pos_rmse_m": round(cv_rmse, 5),
        "ctrv_wrap_pos_rmse_m": round(ctrv_rmse, 5),
        "max_yaw_err_deg": round(max_yaw_err, 4),
        "braking_no_reverse": braking_no_reverse,
        "horizon_expired_ok": horizon_expired_ok,
        "stop_go_transitions_ok": stop_go_ok,
        "occlusion_continuity_ok": occ_continuity_ok,
        "canonical_ghost_raw_m": round(ghost_raw, 4),
        "canonical_ghost_comp_m": round(ghost_comp, 4),
        "canonical_ghost_reduction_ratio": round(ghost_reduction, 4),
        "carve_residual_car_pts": residual_car_pts,
        "carve_bg_retained_ratio": round(bg_kept_ratio, 5),
        "nonrigid_expired_pts": nr_expired,
        "invariant_flags": g_flags,
    }
    persistence_summary = {
        "world_dir": str(syn_world),
        "integrity": integ,
        "causal_query_mode": q_c.get("mode"),
        "causal_query_objects": len(q_c.get("objects", {})),
        "offline_interp_mode": q_i.get("mode"),
        "ply_composed_pts": ply_c["points"],
        "ply_static_pts": ply_s["points"],
        "ply_object_pts": ply_o["points"],
        "conservation_exact": ply_c["points"] == ply_s["points"] + ply_o["points"],
        "corruption_rejected": corrupt_rejected,
    }
    return motion_metrics, persistence_summary


def _init_scene_snap(gmap: StreamingGaussianMap):
    from reality_view.runtime.pipeline.snapshot import SceneSnapshot

    return SceneSnapshot(
        scene_version=0,
        input_version=0,
        tick_id=0,
        t_ref_ns=0,
        t_ref=0.0,
        source_name="init",
        map_snap=gmap.snapshot(),
    )


def _evaluate_av2_causal_motion_accuracy(world_dir: Path) -> dict[str, Any]:
    """Compare online causal predictions from recorded trajectories against post-run AV2 ground observations."""
    rdr = DynamicWorldReader(world_dir, verify_checksums=True)
    if not rdr.has_dynamic or rdr._traj is None or len(rdr._traj["obj_id"]) == 0:
        return {"evaluated_tracks": 0, "err_010s_mean_m": 999.0, "err_025s_mean_m": 999.0}
    tr = rdr._traj
    oids = tr["obj_id"]
    ref_ns = tr["ref_ts_ns"]
    obs_ns = tr["obs_ts_ns"]
    pos = tr["pos"]
    vel = tr["vel"]

    err_010, err_025 = [], []
    eval_tracks = 0
    for oid in np.unique(oids).tolist():
        m = oids == oid
        idx = np.nonzero(m)[0]
        if len(idx) < 4:
            continue
        ord_i = idx[np.argsort(ref_ns[idx])]
        eval_tracks += 1
        for i in range(len(ord_i) - 1):
            i0 = int(ord_i[i])
            if np.linalg.norm(vel[i0, :2]) < 0.5:
                continue
            t0 = int(obs_ns[i0])
            for j in range(i + 1, len(ord_i)):
                ij = int(ord_i[j])
                dt = (int(obs_ns[ij]) - t0) / 1e9
                if 0.04 <= dt <= 0.30:
                    p_pred = pos[i0] + vel[i0] * dt
                    e = float(np.linalg.norm(p_pred[:2] - pos[ij, :2]))
                    if dt <= 0.14:
                        err_010.append(e)
                    else:
                        err_025.append(e)
    return {
        "evaluated_tracks": eval_tracks,
        "samples_010s": len(err_010),
        "samples_025s": len(err_025),
        "err_010s_mean_m": round(float(np.mean(err_010)) if err_010 else 0.0, 4),
        "err_025s_mean_m": round(float(np.mean(err_025)) if err_025 else 0.0, 4),
    }


def _verify_video(vid_path: Path) -> tuple[bool, int]:
    cap = cv2.VideoCapture(str(vid_path))
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return (n > 0), n


def run_av2_dynamic_319(log_path: Path) -> dict[str, Any]:
    """Run real AV2 319f dynamic reconstruction dynamic spatial world build & compute quality/motion/persistence telemetry."""
    wdir = RUNS_DIR / "p9_av2_world_319"
    spatial_ov = {
        "max_ticks": 319,
        "realtime": False,
        "sync_geometry": False,
        "spatial_world": True,
        "spatial_streaming": True,
        "lod_mode": "quality_preserving",
        "spatial_max_gpu_mb": 256,
        "spatial_max_cpu_mb": 768,
    }
    sum_run = qualify_runtime._run_one(
        "p9_av2_dynamic_319",
        log_path,
        cfg_overrides=spatial_ov,
        record=True,
        save_world=str(wdir),
        tour=True,
        fresh_subprocess=True,
    )
    run_dir = Path(sum_run["run_dir"])
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    vid_p9 = run_dir / "demo.mp4"
    vid_ok, vid_frames = _verify_video(vid_p9)

    par_p61 = (
        qualify_runtime._compare_videos(P61_TOUR319_DIR / "demo.mp4", vid_p9, sample_step=4)
        if (P61_TOUR319_DIR / "demo.mp4").exists()
        else {}
    )
    par_p81 = (
        qualify_runtime._compare_videos(P81_SPATIAL_COLD_DIR / "demo.mp4", vid_p9, sample_step=4)
        if (P81_SPATIAL_COLD_DIR / "demo.mp4").exists()
        else {}
    )

    p81_m = (
        json.loads((P81_SPATIAL_COLD_DIR / "metrics.json").read_text(encoding="utf-8"))
        if (P81_SPATIAL_COLD_DIR / "metrics.json").exists()
        else {}
    )
    p81_ref_ssim_p61 = None
    if P81_SUMMARY_PATH.exists():
        try:
            p81_sum = json.loads(P81_SUMMARY_PATH.read_text(encoding="utf-8"))
            cohorts = p81_sum.get("cohorts", {})
            c_nat = (
                cohorts.get("native_spatial_cold_full_319")
                or cohorts.get("matched_cold_full_319")
                or {}
            )
            p81_ref_ssim_p61 = _fnum((c_nat.get("video_parity_vs_p61") or {}).get("ssim_mean"))
        except Exception:
            p81_ref_ssim_p61 = None
    sp_verify = PersistentWorldStore(wdir).verify_all_chunks_streaming(verify_checksums=True)
    dyn_reader = DynamicWorldReader(wdir, verify_checksums=True)
    dyn_integ = dyn_reader.verify_integrity(verify_checksums=True)
    motion_av2 = _evaluate_av2_causal_motion_accuracy(wdir)

    ply_comp = RUNS_DIR / "p9_av2_319_composed.ply"
    ply_stat = RUNS_DIR / "p9_av2_319_static_only.ply"
    ply_c_res = dyn_reader.export_ply(ply_comp, mode="composed")
    ply_s_res = dyn_reader.export_ply(ply_stat, mode="static_only")
    traj_json_res = str(
        dyn_reader.export_trajectories_json(RUNS_DIR / "p9_av2_319_trajectories.json")
    )

    # Continuation load + 15-tick segment on a temporary copy so p9_av2_world_319 stays pure 319f
    cont_wdir = RUNS_DIR / "_p9_cont_tmp"
    shutil.rmtree(cont_wdir, ignore_errors=True)
    shutil.copytree(wdir, cont_wdir)
    cont_sum = qualify_runtime._run_one(
        "p9_av2_continue_15",
        log_path,
        cfg_overrides={**spatial_ov, "max_ticks": 15, "continue_world": True},
        record=False,
        save_world=str(cont_wdir),
        tour=True,
        fresh_subprocess=True,
    )
    cont_metrics = json.loads(
        (Path(cont_sum["run_dir"]) / "metrics.json").read_text(encoding="utf-8")
    )
    shutil.rmtree(cont_wdir, ignore_errors=True)

    p9_dyn = metrics.get("p9_dynamic", {})
    lat = metrics.get("latency_ms", {})
    cm = metrics.get("cuda_memory_mib", {})
    return {
        "metadata": qualify_runtime.collect_qualification_metadata(log_path),
        "run_dir": str(run_dir),
        "world_dir": str(wdir),
        "ticks": int(metrics.get("harness", {}).get("ticks_delivered", 0)),
        "achieved_rate_hz": _fnum(metrics.get("achieved_rate_hz")),
        "render_p50_ms": _fnum(lat.get("render", {}).get("p50")),
        "geometry_p50_ms": _fnum(lat.get("geometry", {}).get("p50")),
        "cuda_reserved_mib": _fnum(cm.get("reserved", cm.get("reserved_peak"))),
        "p81_ref_render_p50_ms": _fnum(p81_m.get("latency_ms", {}).get("render", {}).get("p50")),
        "p81_ref_geometry_p50_ms": _fnum(
            p81_m.get("latency_ms", {}).get("geometry", {}).get("p50")
        ),
        "p81_ref_ssim_p61": p81_ref_ssim_p61,
        "video_readable": vid_ok,
        "video_frames": vid_frames,
        "parity_vs_p61": par_p61,
        "parity_vs_p81": par_p81,
        "spatial_world_verify": sp_verify,
        "dynamic_world_verify": dyn_integ,
        "av2_causal_motion": motion_av2,
        "p9_dynamic": p9_dyn,
        "residency_errors": (
            len(metrics.get("spatial_residency", {}).get("errors", []))
            if isinstance(metrics.get("spatial_residency"), dict)
            else 0
        ),
        "ply_composed": ply_c_res,
        "ply_static": ply_s_res,
        "trajectories_json": traj_json_res,
        "continue_15_p9_dynamic": cont_metrics.get("p9_dynamic", {}),
        "continue_15_ticks": int(cont_metrics.get("harness", {}).get("ticks_delivered", 0)),
    }


def run_p9_dynamic_soak(log_path: Path, target_minutes: float = 30.2) -> dict[str, Any]:
    """Run continuous 30.0+ min in-process dynamic AV2 spatial soak validating zero VRAM/residency/identity leaks."""
    t0 = time.monotonic()
    target_s = float(target_minutes) * 60.0
    soak_world = RUNS_DIR / "p9_soak_world"
    shutil.rmtree(soak_world, ignore_errors=True)
    seg_offsets = (0.0, 4.0, 8.0)
    seg_idx = 0
    segments: list[dict[str, Any]] = []
    base_post_alloc: float | None = None
    max_reserved_mib = 0.0
    max_allocated_mib = 0.0
    total_residency_errors = 0
    total_id_collisions = 0
    total_causal_violations = 0
    dev_cuda = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_run_dirs: list[Path] = []
    while (time.monotonic() - t0) < target_s:
        offset = seg_offsets[seg_idx % len(seg_offsets)]
        cli = [
            "--config",
            str(ROOT / "configs" / "reality_view_av2_16g.yaml"),
            "--log_path",
            str(log_path),
            "--headless",
            "--no_record",
            "--tour",
            "--save_world",
            str(soak_world),
            "--name",
            f"p9_soak_seg{seg_idx:03d}",
        ]
        args = run_live.parse_args(cli)
        cfg = run_live.load_config(args.config, {"log_path": args.log_path, "speed": args.speed})
        cfg.update(
            {
                "start_s": offset,
                "max_ticks": 80,
                "realtime": False,
                "sync_geometry": False,
                "spatial_world": True,
                "spatial_streaming": True,
                "lod_mode": "adaptive_lod" if (seg_idx % 2 == 1) else "quality_preserving",
                "adaptive_lod": (seg_idx % 2 == 1),
                "spatial_max_gpu_mb": 256,
                "spatial_max_cpu_mb": 512,
                "continue_world": (seg_idx > 0),
            }
        )
        out = run_live.run_session(args, cfg=cfg)
        rdir = Path(out["run"])
        seg_run_dirs.append(rdir)
        m_s = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        del out
        gc.collect()
        if dev_cuda.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            post_alloc = round(float(torch.cuda.memory_allocated() / (1024 * 1024)), 2)
        else:
            post_alloc = 0.0

        cm = m_s.get("cuda_memory_mib", {})
        alloc_peak = float(_fnum(cm.get("allocated", cm.get("allocated_peak", 0.0))) or 0.0)
        res_peak = float(_fnum(cm.get("reserved", cm.get("reserved_peak", 0.0))) or 0.0)
        if base_post_alloc is None:
            base_post_alloc = post_alloc
        max_reserved_mib = max(max_reserved_mib, res_peak)
        max_allocated_mib = max(max_allocated_mib, alloc_peak)
        sr = m_s.get("spatial_residency", {})
        res_errs = len(sr.get("errors", [])) if isinstance(sr, dict) else 0
        pd = m_s.get("p9_dynamic", {})
        idc = int(
            pd.get("identity", {}).get("conflicts_detected", 0) or pd.get("identity_conflicts", 0)
        )
        cver = int(pd.get("out_of_order_rejected", 0) or pd.get("causal_violations", 0))
        total_residency_errors += res_errs
        total_id_collisions += idc
        total_causal_violations += cver
        row = {
            "seg": seg_idx,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "post_alloc_mib": post_alloc,
            "allocated_peak_mib": round(alloc_peak, 2),
            "reserved_peak_mib": round(res_peak, 2),
            "residency_errors": res_errs,
            "identity_conflicts": idc,
            "ticks": int(m_s.get("harness", {}).get("ticks_delivered", 0)),
        }
        segments.append(row)
        print(
            f"[p9 soak seg {seg_idx:03d} t={row['elapsed_s']:.1f}s] ticks={row['ticks']} "
            f"post_alloc={post_alloc:.2f}MiB res_peak={res_peak:.1f}MiB err={res_errs}",
            flush=True,
        )
        seg_idx += 1

    actual_minutes = (time.monotonic() - t0) / 60.0
    last_post = segments[-1]["post_alloc_mib"] if segments else 0.0
    drift_mib = abs(last_post - (base_post_alloc if base_post_alloc is not None else last_post))
    sp_ok = PersistentWorldStore(soak_world).verify_all_chunks_streaming(verify_checksums=True)
    dyn_ok = DynamicWorldReader(soak_world, verify_checksums=True).verify_integrity(
        verify_checksums=True
    )
    shutil.rmtree(soak_world, ignore_errors=True)
    for d in seg_run_dirs:
        shutil.rmtree(d, ignore_errors=True)
    return {
        "actual_minutes": round(actual_minutes, 3),
        "segments_completed": len(segments),
        "total_ticks": sum(s["ticks"] for s in segments),
        "first_post_alloc_mib": round(base_post_alloc if base_post_alloc is not None else 0.0, 2),
        "last_post_alloc_mib": round(last_post, 2),
        "post_alloc_drift_mib": round(drift_mib, 3),
        "max_allocated_mib": round(max_allocated_mib, 2),
        "max_reserved_mib": round(max_reserved_mib, 2),
        "zero_residency_errors": total_residency_errors == 0,
        "zero_identity_conflicts": total_id_collisions == 0,
        "zero_causal_violations": total_causal_violations == 0,
        "world_integrity_verified": bool(
            sp_ok.get("all_checksums_verified") and dyn_ok.get("has_dynamic")
        ),
        "spatial_verify": sp_ok,
        "dynamic_verify": dyn_ok,
        "segments": segments,
    }


def _find_nonfinite_path(obj: Any, prefix: str = "payload") -> str | None:
    if isinstance(obj, float):
        return prefix if not math.isfinite(obj) else None
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad = _find_nonfinite_path(v, f"{prefix}.{k}")
            if bad is not None:
                return bad
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad = _find_nonfinite_path(v, f"{prefix}[{i}]")
            if bad is not None:
                return bad
    return None


def _validate_provenance(meta: Any) -> tuple[bool, str]:
    if not isinstance(meta, dict) or not meta:
        return False, "missing metadata"
    git_c = str(meta.get("git_commit", "")).strip()
    if len(git_c) < 7 or any(ch not in "0123456789abcdefABCDEF" for ch in git_c):
        return False, f"invalid git_commit={git_c!r}"
    cfg_sha = str(meta.get("config_sha256", "")).strip()
    if len(cfg_sha) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in cfg_sha):
        return False, f"invalid config_sha256={cfg_sha!r}"
    dlog = str(meta.get("dataset_log", "")).replace("\\", "/")
    if not dlog.endswith("d5fa4d54-74ba-369c-a758-636441ad7f07"):
        return False, f"unexpected dataset_log={dlog!r}"
    if int(meta.get("width", 0)) != 1280 or int(meta.get("height", 0)) != 720:
        return False, f"unexpected resolution {meta.get('width')}x{meta.get('height')}"
    if int(meta.get("geometry_hz", 0)) != 6:
        return False, f"unexpected geometry_hz={meta.get('geometry_hz')}"
    if "depth-anything-v2-large" not in str(meta.get("depth_model", "")).lower():
        return False, f"unexpected depth_model={meta.get('depth_model')!r}"
    if "difix" not in str(meta.get("refiner_model", "")).lower():
        return False, f"unexpected refiner_model={meta.get('refiner_model')!r}"
    if not str(meta.get("recorded_at_utc", "")).strip():
        return False, "missing recorded_at_utc"
    return True, "ok"


def evaluate_p9_gates(payload: dict[str, Any], require_soak: bool = True) -> dict[str, Any]:
    """Fail-closed evaluator against frozen docs/DYNAMIC_QUALIFICATION.md."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def _req(name: str, cond: bool, detail: str) -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(f"{name}: {detail}")

    if not isinstance(payload, dict) or not payload:
        _req("p9.payload_non_empty", False, "empty payload")
        return {
            "passed": False,
            "checks": checks,
            "failures": failures,
            "items": {},
            "invariants": {},
        }

    bad_nf = _find_nonfinite_path(payload)
    _req("payload.finite_ok", bad_nf is None, f"non-finite value at {bad_nf}")

    mot = payload.get("motion_metrics")
    per = payload.get("persistence_summary")
    av2 = payload.get("dynamic_quality_summary")
    soak = payload.get("soak_summary")
    _req(
        "payload.sections_valid",
        isinstance(mot, dict) and isinstance(per, dict) and isinstance(av2, dict),
        "malformed payload section types",
    )
    mot = mot if isinstance(mot, dict) else {}
    per = per if isinstance(per, dict) else {}
    av2 = av2 if isinstance(av2, dict) else {}
    soak = soak if isinstance(soak, dict) else {}
    flags = mot.get("invariant_flags") if isinstance(mot.get("invariant_flags"), dict) else {}

    for g in ("P9-G01", "P9-G02", "P9-G03", "P9-G04", "P9-G05", "P9-G06", "P9-G07"):
        _req(f"inv.{g}", int(flags.get(g, 0)) == 1, f"{g}={flags.get(g)}")

    # Motion + fusion + separation + occlusion + nonrigid thresholds
    cv_rmse = _fnum(mot.get("straight_cv_pos_rmse_m"))
    ctrv_rmse = _fnum(mot.get("ctrv_wrap_pos_rmse_m"))
    yaw_err = _fnum(mot.get("max_yaw_err_deg"))
    ghost_red = _fnum(mot.get("canonical_ghost_reduction_ratio"))
    bg_ret = _fnum(mot.get("carve_bg_retained_ratio"))
    _req(
        "syn.cv_rmse",
        cv_rmse is not None and cv_rmse <= 0.15,
        str(mot.get("straight_cv_pos_rmse_m")),
    )
    _req(
        "syn.ctrv_rmse",
        ctrv_rmse is not None and ctrv_rmse <= 0.15,
        str(mot.get("ctrv_wrap_pos_rmse_m")),
    )
    _req("syn.yaw_err", yaw_err is not None and yaw_err <= 3.0, str(mot.get("max_yaw_err_deg")))
    _req(
        "syn.braking_horizon",
        bool(mot.get("braking_no_reverse"))
        and bool(mot.get("horizon_expired_ok"))
        and bool(mot.get("stop_go_transitions_ok")),
        "motion state checks failed",
    )
    _req("syn.occlusion", bool(mot.get("occlusion_continuity_ok")), "occlusion failed")
    _req(
        "syn.fusion_ghost",
        ghost_red is not None and ghost_red >= 0.25,
        str(mot.get("canonical_ghost_reduction_ratio")),
    )
    _req(
        "syn.carve_clean",
        int(mot.get("carve_residual_car_pts", 1)) == 0 and bg_ret is not None and bg_ret >= 0.98,
        "static/dyn separation failed",
    )
    _req(
        "syn.nonrigid",
        int(mot.get("nonrigid_expired_pts", 1)) == 0,
        str(mot.get("nonrigid_expired_pts")),
    )
    _req(
        "syn.persistence",
        bool(per.get("integrity", {}).get("has_dynamic"))
        and bool(per.get("conservation_exact"))
        and bool(per.get("corruption_rejected")),
        str(per),
    )

    # Real AV2 319f gates (fail-closed: provenance, runtime parity, spatial mapping common-ref & direct parity, latency)
    prov_ok, prov_msg = _validate_provenance(av2.get("metadata"))
    _req("av2.provenance_ok", prov_ok, prov_msg)
    _req("av2.ticks_319", int(av2.get("ticks", 0) or 0) == 319, str(av2.get("ticks")))
    _req(
        "av2.video_319",
        bool(av2.get("video_readable")) and int(av2.get("video_frames", 0) or 0) == 319,
        str(av2.get("video_frames")),
    )
    p61 = av2.get("parity_vs_p61") if isinstance(av2.get("parity_vs_p61"), dict) else {}
    p81 = av2.get("parity_vs_p81") if isinstance(av2.get("parity_vs_p81"), dict) else {}
    psnr61 = _fnum(p61.get("psnr_mean"))
    ssim61 = _fnum(p61.get("ssim_mean"))
    _req(
        "av2.psnr_p61",
        psnr61 is not None and psnr61 >= 30.0 and int(p61.get("compared", 0) or 0) > 0,
        str(p61.get("psnr_mean")),
    )
    _req(
        "av2.ssim_p61",
        ssim61 is not None and ssim61 >= 0.94 and int(p61.get("compared", 0) or 0) > 0,
        str(p61.get("ssim_mean")),
    )

    # Direct dynamic reconstruction-vs-spatial mapping image similarity (mandatory, never skipped if parity_vs_p81 empty)
    ssim81_direct = _fnum(p81.get("ssim_mean"))
    _req(
        "av2.ssim_vs_p81",
        ssim81_direct is not None
        and ssim81_direct >= 0.94
        and int(p81.get("compared", 0) or 0) > 0,
        f"missing_or_low parity_vs_p81 ssim_mean={p81.get('ssim_mean')}",
    )

    # Common-reference quality non-regression against runtime baseline: |SSIM(dynamic reconstruction, runtime) - SSIM(spatial mapping, runtime)| <= 0.015
    p81_ref_ssim61 = _fnum(av2.get("p81_ref_ssim_p61"))
    if p81_ref_ssim61 is None and P81_SUMMARY_PATH.exists():
        try:
            _p81_doc = json.loads(P81_SUMMARY_PATH.read_text(encoding="utf-8"))
            _co = _p81_doc.get("cohorts", {})
            _c = _co.get("native_spatial_cold_full_319") or _co.get("matched_cold_full_319") or {}
            p81_ref_ssim61 = _fnum((_c.get("video_parity_vs_p61") or {}).get("ssim_mean"))
        except Exception:
            p81_ref_ssim61 = None
    _req(
        "av2.ssim_common_ref_nonreg",
        (
            ssim61 is not None
            and p81_ref_ssim61 is not None
            and 0.0 < p81_ref_ssim61 <= 1.0
            and abs(ssim61 - p81_ref_ssim61) <= 0.015
        ),
        f"ssim61={ssim61} p81_ref_ssim61={p81_ref_ssim61}",
    )

    cm_av2 = av2.get("av2_causal_motion") if isinstance(av2.get("av2_causal_motion"), dict) else {}
    err010 = _fnum(cm_av2.get("err_010s_mean_m"))
    err025 = _fnum(cm_av2.get("err_025s_mean_m"))
    _req(
        "av2.motion_010s", err010 is not None and err010 <= 0.25, str(cm_av2.get("err_010s_mean_m"))
    )
    _req(
        "av2.motion_025s", err025 is not None and err025 <= 0.65, str(cm_av2.get("err_025s_mean_m"))
    )
    vram_res = _fnum(av2.get("cuda_reserved_mib"))
    _req(
        "av2.vram",
        vram_res is not None and 0.0 < vram_res <= 12800.0,
        str(av2.get("cuda_reserved_mib")),
    )
    r50 = _fnum(av2.get("render_p50_ms"))
    g50 = _fnum(av2.get("geometry_p50_ms"))
    p81_r50 = _fnum(av2.get("p81_ref_render_p50_ms"))
    p81_g50 = _fnum(av2.get("p81_ref_geometry_p50_ms"))
    _req(
        "av2.latency_render_nonreg",
        p81_r50 is not None
        and p81_r50 > 0
        and r50 is not None
        and r50 > 0
        and r50 <= 1.15 * p81_r50,
        f"r50={r50} p81_r50={p81_r50}",
    )
    _req(
        "av2.latency_geo_nonreg",
        p81_g50 is not None
        and p81_g50 > 0
        and g50 is not None
        and g50 > 0
        and g50 <= 1.15 * p81_g50,
        f"g50={g50} p81_g50={p81_g50}",
    )
    spv = av2.get("spatial_world_verify") or {}
    wp = int(spv.get("verified_points", spv.get("total_points", 0)))
    _req("av2.world_points", wp >= 14_000_000, str(wp))
    _req(
        "av2.residency_zero_err",
        int(av2.get("residency_errors", -1)) == 0,
        str(av2.get("residency_errors")),
    )
    _req(
        "av2.world_verify",
        bool(spv.get("all_checksums_verified"))
        and bool(av2.get("dynamic_world_verify", {}).get("has_dynamic")),
        "av2 4D world verify failed",
    )
    _req(
        "av2.continue_15",
        int(av2.get("continue_15_ticks", 0)) == 15,
        str(av2.get("continue_15_ticks")),
    )

    # Soak gates
    if require_soak:
        sm = _fnum(soak.get("actual_minutes"))
        sd = _fnum(soak.get("post_alloc_drift_mib"))
        _req("soak.minutes", sm is not None and sm >= 30.0, str(soak.get("actual_minutes")))
        _req("soak.drift", sd is not None and sd <= 16.0, str(soak.get("post_alloc_drift_mib")))
        _req(
            "soak.residency",
            bool(soak.get("zero_residency_errors")),
            str(soak.get("zero_residency_errors")),
        )
        _req(
            "soak.integrity",
            bool(soak.get("world_integrity_verified")),
            str(soak.get("world_integrity_verified")),
        )

    _p909_keys = (
        "payload.finite_ok",
        "payload.sections_valid",
        "av2.provenance_ok",
        "av2.ticks_319",
        "av2.video_319",
        "av2.psnr_p61",
        "av2.ssim_p61",
        "av2.ssim_vs_p81",
        "av2.ssim_common_ref_nonreg",
        "av2.latency_render_nonreg",
        "av2.latency_geo_nonreg",
        "av2.vram",
    )
    items = {
        "P9-01": 1 if (checks.get("inv.P9-G01") and checks.get("av2.continue_15")) else 0,
        "P9-02": (
            1
            if all(
                checks.get(k)
                for k in (
                    "syn.cv_rmse",
                    "syn.ctrv_rmse",
                    "syn.yaw_err",
                    "syn.braking_horizon",
                    "av2.motion_010s",
                    "av2.motion_025s",
                )
            )
            else 0
        ),
        "P9-03": 1 if checks.get("syn.fusion_ghost") else 0,
        "P9-04": (
            1
            if (
                checks.get("inv.P9-G04")
                and checks.get("syn.carve_clean")
                and checks.get("inv.P9-G06")
            )
            else 0
        ),
        "P9-05": 1 if checks.get("syn.occlusion") else 0,
        "P9-06": 1 if (checks.get("syn.nonrigid") and checks.get("inv.P9-G07")) else 0,
        "P9-07": (
            1
            if (
                checks.get("inv.P9-G02")
                and checks.get("inv.P9-G03")
                and checks.get("av2.residency_zero_err")
            )
            else 0
        ),
        "P9-08": (
            1
            if (
                checks.get("inv.P9-G05")
                and checks.get("syn.persistence")
                and checks.get("av2.world_verify")
            )
            else 0
        ),
        "P9-09": (
            1
            if all(checks.get(k) for k in _p909_keys)
            and (
                (not require_soak)
                or all(
                    checks.get(k)
                    for k in ("soak.minutes", "soak.drift", "soak.residency", "soak.integrity")
                )
            )
            else 0
        ),
    }
    return {
        "passed": len(failures) == 0,
        "checks": checks,
        "failures": failures,
        "items": items,
        "invariants": {
            g: int(flags.get(g, 0))
            for g in ("P9-G01", "P9-G02", "P9-G03", "P9-G04", "P9-G05", "P9-G06", "P9-G07")
        },
        "preserved_p8_1_r06_debt": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P9 Qualification Runner")
    ap.add_argument("--log_path", default=str(DEFAULT_LOG))
    ap.add_argument("--skip_soak", action="store_true")
    ap.add_argument("--soak_only", action="store_true")
    ap.add_argument("--evaluate_only", action="store_true")
    ap.add_argument("--soak_minutes", type=float, default=30.2)
    args = ap.parse_args(argv)

    log_path = Path(args.log_path)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    qual_work = RUNS_DIR / "_p9_syn_tmp"

    if args.soak_only or args.evaluate_only:
        mot = json.loads((RUNS_DIR / "p9_motion_metrics.json").read_text(encoding="utf-8"))
        per = json.loads((RUNS_DIR / "p9_persistence_summary.json").read_text(encoding="utf-8"))
        av2 = json.loads((RUNS_DIR / "p9_dynamic_quality_summary.json").read_text(encoding="utf-8"))
        if av2.get("cuda_reserved_mib") is None and av2.get("run_dir"):
            mp = Path(av2["run_dir"]) / "metrics.json"
            if mp.exists():
                cm = json.loads(mp.read_text(encoding="utf-8")).get("cuda_memory_mib", {})
                av2["cuda_reserved_mib"] = _fnum(cm.get("reserved", cm.get("reserved_peak")))
                (RUNS_DIR / "p9_dynamic_quality_summary.json").write_text(
                    json.dumps(av2, indent=2), encoding="utf-8"
                )
    else:
        shutil.rmtree(qual_work, ignore_errors=True)
        mot, per = run_synthetic_qualification(qual_work)
        shutil.rmtree(qual_work, ignore_errors=True)
        (RUNS_DIR / "p9_motion_metrics.json").write_text(
            json.dumps(mot, indent=2), encoding="utf-8"
        )
        (RUNS_DIR / "p9_persistence_summary.json").write_text(
            json.dumps(per, indent=2), encoding="utf-8"
        )
        av2 = run_av2_dynamic_319(log_path)
        (RUNS_DIR / "p9_dynamic_quality_summary.json").write_text(
            json.dumps(av2, indent=2), encoding="utf-8"
        )

    if (not args.skip_soak) and (not args.evaluate_only):
        soak = run_p9_dynamic_soak(log_path, target_minutes=float(args.soak_minutes))
        (RUNS_DIR / "p9_soak_summary.json").write_text(json.dumps(soak, indent=2), encoding="utf-8")
    elif (RUNS_DIR / "p9_soak_summary.json").exists():
        soak = json.loads((RUNS_DIR / "p9_soak_summary.json").read_text(encoding="utf-8"))
    else:
        soak = {}

    payload = {
        "motion_metrics": mot,
        "persistence_summary": per,
        "dynamic_quality_summary": av2,
        "soak_summary": soak,
    }
    res = evaluate_p9_gates(payload, require_soak=not args.skip_soak)
    (RUNS_DIR / "p9_qualification_summary.json").write_text(
        json.dumps({**payload, "evaluation": res}, indent=2), encoding="utf-8"
    )
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
