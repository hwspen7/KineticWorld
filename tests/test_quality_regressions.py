"""render quality-00 regression tests: R01 causal historical .rvworld reconstruction & R02 strict dynamic reconstruction qualification gates."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from kineticworld.reconstruction.dynamic import (
    CausalHistoryUnavailableError,
    CorruptDynamicRecordError,
    DynamicWorldReader,
    DynamicWorldRecorder,
    DynamicWorldStore,
    yaw_to_rot_np,
)
from kineticworld.runtime.pipeline.profiles import apply_operating_profile
from kineticworld.runtime.pipeline.profiles import normalize_profile_name
from kineticworld.runtime.pipeline.recorder import save_final_world
from kineticworld.mapping.spatial.persistence import PersistentWorldStore
from kineticworld.reconstruction.gaussian.oracle_boxes import Boxes
from kineticworld.mapping.stream_map import Gaussians
from kineticworld.mapping.stream_map import ObjectMemory
from kineticworld.mapping.stream_map import StreamingGaussianMap
from kineticworld.evaluation import qualify_quality
from kineticworld.evaluation import qualify_dynamic


def _box(uid: str, center: list[float], vel: list[float], t_ref: float) -> Boxes:
    c = torch.tensor([center], dtype=torch.float32)
    v = torch.tensor([vel], dtype=torch.float32)
    half = torch.tensor([[2.2, 1.0, 0.8]], dtype=torch.float32)
    R = torch.tensor(np.stack([yaw_to_rot_np(0.0)]), dtype=torch.float32)
    w = torch.tensor([0.0], dtype=torch.float32)
    deform = torch.tensor([False], dtype=torch.bool)
    return Boxes(
        [uid],
        deform,
        c,
        R,
        half,
        v,
        float(t_ref),
        w,
        categories=["REGULAR_VEHICLE"],
        source_mode="oracle_assisted",
    )


def test_p11_r01_causal_historical_scene_isolation_and_modes(tmp_path: Path):
    """Future object & static updates/carving must never leak into causal reconstruction at earlier timestamps."""
    dev = torch.device("cpu")
    wdir = tmp_path / "causal_4d.rvworld"
    gmap = StreamingGaussianMap(dev, voxel_m=0.10, max_static=5000)
    gmap.objects = ObjectMemory(dev, voxel_m=0.10, max_tracks=8)
    smap, _ = gmap.attach_spatial_world(world_dir=str(wdir), chunk_size_m=15.0)
    rec = DynamicWorldRecorder()
    gmap.dynamic_recorder = rec

    # Tick at t = 1.0 s: static point at (2.0, 2.0, 0.0) + point at (6.0, 6.0, 0.5) [to be carved later],
    # and dynamic car1 with green color [0, 255, 0]
    t1 = 1.0
    st1 = Gaussians(
        torch.tensor([[2.0, 2.0, 0.0], [6.0, 6.0, 0.5]]),
        torch.tensor([[0.2, 0.4, 0.8], [0.8, 0.2, 0.2]]),
        torch.full((2,), 0.05),
    )
    gmap.insert_static(st1, t1)
    gmap.sync_static_to_spatial(t_now=t1)
    bx1 = _box("veh_1", [10.0, 0.0, 0.8], [4.0, 0.0, 0.0], t1)
    obs1 = (
        torch.tensor([[10.4, 0.1, 0.8]]),
        torch.tensor([[0.0, 1.0, 0.0]]),
        torch.tensor([0.05]),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([t1]),
    )
    gmap.update_objects(bx1, obs1, t1)
    snap1 = gmap.objects.build_dynamic_snapshot(1, 1, 1_000_000_000, t1, symmetry=False)
    rec.record_snapshot(snap1, store=gmap.objects.store, spatial_map=smap)

    # Tick at t = 2.0 s: future overwrites static color at (2.0, 2.0, 0.0) + inserts future static (20.0, 2.0, 0.0),
    # and overwrites/adds red points onto veh_1 with new trajectory state
    t2 = 2.0
    st2 = Gaussians(
        torch.tensor([[2.0, 2.0, 0.0], [20.0, 2.0, 0.0]]),
        torch.tensor([[0.9, 0.9, 0.1], [0.5, 0.5, 0.5]]),
        torch.full((2,), 0.05),
    )
    gmap.insert_static(st2, t2)
    gmap.sync_static_to_spatial(t_now=t2)
    bx2 = _box("veh_1", [14.0, 0.0, 0.8], [4.0, 0.0, 0.0], t2)
    obs2 = (
        torch.tensor([[14.4, 0.1, 0.8], [13.6, -0.1, 0.8]]),
        torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        torch.tensor([0.05, 0.05]),
        torch.tensor([0, 0], dtype=torch.long),
        torch.tensor([t2, t2]),
    )
    gmap.update_objects(bx2, obs2, t2)
    snap2 = gmap.objects.build_dynamic_snapshot(2, 2, 2_000_000_000, t2, symmetry=False)
    rec.record_snapshot(snap2, store=gmap.objects.store, spatial_map=smap)

    save_final_world(wdir, gmap, {"world_chunk_size_m": 15.0}, logging.getLogger("test_p11_r01"))

    reader = DynamicWorldReader(wdir, verify_checksums=True)
    assert reader.supports_causal_historical_scene is True
    cap = reader.historical_capability()
    assert cap["supports_causal_historical_scene"] is True
    assert cap["dynamic_format_version"] == 2

    # Query strictly at t = 1.0 s in causal_recorded mode
    sc_rec = reader.reconstruct_scene_at(1_000_000_000, mode="causal_recorded")
    assert sc_rec["causal"] is True and sc_rec["mode"] == "causal_recorded"
    # Static at t=1.0 must contain the initial 2 points at chunk t=1.0, NOT the future (20, 2, 0) point
    static_xyz = np.concatenate([p[0] for p in sc_rec["static_parts"]], axis=0)
    static_rgb = np.concatenate([p[1] for p in sc_rec["static_parts"]], axis=0)
    assert len(static_xyz) == 2
    assert not np.any(np.isclose(static_xyz[:, 0], 20.0, atol=0.2))
    # Future overwrite at (2, 2, 0) must not have tainted t=1.0 blue color [~51, 102, 204]
    idx_22 = int(np.argmin(np.linalg.norm(static_xyz - np.array([[2.0, 2.0, 0.0]]), axis=1)))
    assert int(static_rgb[idx_22, 2]) > 150 and int(static_rgb[idx_22, 0]) < 100

    # Object geometry at t=1.0 must only have t_seen_ns <= 1e9 and green RGB (not future red overwrite!)
    assert 1 in sc_rec["objects"]
    obj1 = sc_rec["objects"][1]
    assert np.all(obj1["t_seen_ns"] <= 1_000_000_000)
    assert len(obj1["world_xyz"]) == 1
    assert int(obj1["rgb"][0, 1]) > 200 and int(obj1["rgb"][0, 0]) < 50

    # Causal predicted at t = 1.15 s predicts motion forward by 0.15 s without leaking future geometry
    sc_pred = reader.reconstruct_scene_at(
        1_150_000_000, mode="causal_predicted", max_prediction_s=0.5
    )
    assert sc_pred["causal"] is True and sc_pred["mode"] == "causal_predicted"
    assert abs(float(sc_pred["objects"][1]["pos"][0]) - 10.6) < 0.05
    assert np.all(sc_pred["objects"][1]["t_seen_ns"] <= 1_150_000_000)

    # Retrospective/offline modes are explicitly tagged non-causal and see final world
    sc_off = reader.reconstruct_scene_at(1_500_000_000, mode="offline_future")
    sc_ret = reader.reconstruct_scene_at(1_000_000_000, mode="retrospective_final")
    assert sc_off["causal"] is False and sc_off["mode"] == "offline_future"
    assert sc_ret["causal"] is False and sc_ret["mode"] == "retrospective_final"
    assert sc_ret["static_points"] == 3  # (2,2,0), (6,6,0.5), and future (20,2,0)

    # Causal PLY export at t=1.0s matches causal point counts
    ply_t1 = tmp_path / "t1_causal.ply"
    exp = reader.export_ply(ply_t1, mode="composed", t_ns=1_000_000_000, causal=True)
    assert exp["points"] == 3  # 2 static + 1 object point at t=1.0s

    # Corrupting a historical static chunk revision raises CorruptDynamicRecordError
    hist_npz = sorted((wdir / "dynamic" / "static_hist").glob("*.npz"))[0]
    raw_h = bytearray(hist_npz.read_bytes())
    raw_h[-10] ^= 0xFF
    hist_npz.write_bytes(bytes(raw_h))
    with pytest.raises(CorruptDynamicRecordError):
        DynamicWorldReader(wdir, verify_checksums=True).verify_integrity(verify_checksums=True)


def test_p11_r01_legacy_world_explicit_unavailability_and_corruption(tmp_path: Path):
    """Legacy v1 saves without history must reject historical causal requests rather than leaking future state."""
    dev = torch.device("cpu")
    wdir = tmp_path / "legacy_v1.rvworld"
    gmap = StreamingGaussianMap(dev, voxel_m=0.10, max_static=1000)
    smap, _ = gmap.attach_spatial_world(world_dir=str(wdir), chunk_size_m=15.0)
    gmap.insert_static(
        Gaussians(torch.tensor([[1.0, 1.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05])), 1.0
    )
    gmap.sync_static_to_spatial(t_now=1.0)
    PersistentWorldStore(wdir).save_world(smap)

    # Craft legacy format v1 dynamic index without object_history_files / static_history
    dyn_rec = DynamicWorldRecorder()
    bx = _box("veh_old", [5.0, 0.0, 0.8], [1.0, 0.0, 0.0], 2.0)
    obs = (
        torch.tensor([[5.2, 0.0, 0.8]]),
        torch.ones(1, 3),
        torch.tensor([0.05]),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([2.0]),
    )
    gmap.update_objects(bx, obs, 2.0)
    dyn_rec.record_snapshot(
        gmap.objects.build_dynamic_snapshot(1, 1, 2_000_000_000, 2.0, symmetry=False),
        store=gmap.objects.store,
    )
    DynamicWorldStore(wdir).save_dynamic(dyn_rec, chunk_map=smap)

    # Strip v2 history fields from index.json and re-sign to simulate genuine dynamic reconstruction v1 save
    import hashlib

    idx_p = wdir / "dynamic" / "index.json"
    env = json.loads(idx_p.read_text(encoding="utf-8"))
    body = env["body"]
    body["dynamic_format_version"] = 1
    body["time_min_ns"] = 1_000_000_000
    body["time_max_ns"] = 2_000_000_000
    body["supports_causal_historical_scene"] = False
    body.pop("object_history_files", None)
    body.pop("static_history", None)
    canon = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    env["index_sha256"] = hashlib.sha256(canon).hexdigest()
    idx_p.write_text(json.dumps(env, indent=2), encoding="utf-8")

    rdr = DynamicWorldReader(wdir, verify_checksums=True)
    assert rdr.supports_causal_historical_scene is False
    with pytest.raises(CausalHistoryUnavailableError):
        rdr.reconstruct_scene_at(1_000_000_000, mode="causal_recorded")
    with pytest.raises(CausalHistoryUnavailableError):
        rdr.export_ply(tmp_path / "fail.ply", mode="composed", t_ns=1_000_000_000, causal=True)
    # Retrospective mode still succeeds cleanly
    ret = rdr.reconstruct_scene_at(2_000_000_000, mode="retrospective_final")
    assert ret["causal"] is False and len(ret["objects"]) == 1


def _valid_p9_payload() -> dict:
    return {
        "motion_metrics": {
            "straight_cv_pos_rmse_m": 0.01,
            "ctrv_wrap_pos_rmse_m": 0.04,
            "max_yaw_err_deg": 0.5,
            "braking_no_reverse": True,
            "horizon_expired_ok": True,
            "stop_go_transitions_ok": True,
            "occlusion_continuity_ok": True,
            "canonical_ghost_reduction_ratio": 0.9,
            "carve_residual_car_pts": 0,
            "carve_bg_retained_ratio": 1.0,
            "nonrigid_expired_pts": 0,
            "invariant_flags": {f"P9-G0{i}": 1 for i in range(1, 8)},
        },
        "persistence_summary": {
            "integrity": {"has_dynamic": True},
            "conservation_exact": True,
            "corruption_rejected": True,
        },
        "dynamic_quality_summary": {
            "metadata": {
                "git_commit": "139e40f4c1f1780513526c7bd42bc0fdd781e47f",
                "config_sha256": "3a3177ba96c4bab4b6861ce796c9c453a9c02c2bb63569e42a99b1d190702b44",
                "dataset_log": r"E:\Development\Datasets\av2\d5fa4d54-74ba-369c-a758-636441ad7f07",
                "width": 1280,
                "height": 720,
                "geometry_hz": 6,
                "depth_model": "depth-anything/Depth-Anything-V2-Large-hf",
                "refiner_model": "nvidia/difix",
                "recorded_at_utc": "2026-12-26T00:00:00Z",
            },
            "ticks": 319,
            "video_readable": True,
            "video_frames": 319,
            "parity_vs_p61": {"compared": 80, "psnr_mean": 31.3, "ssim_mean": 0.958},
            "parity_vs_p81": {"compared": 80, "psnr_mean": 35.6, "ssim_mean": 0.980},
            "p81_ref_ssim_p61": 0.9648,
            "av2_causal_motion": {"err_010s_mean_m": 0.02, "err_025s_mean_m": 0.05},
            "cuda_reserved_mib": 11900.0,
            "render_p50_ms": 288.0,
            "geometry_p50_ms": 790.0,
            "p81_ref_render_p50_ms": 304.0,
            "p81_ref_geometry_p50_ms": 778.0,
            "spatial_world_verify": {"verified_points": 14888934, "all_checksums_verified": True},
            "dynamic_world_verify": {"has_dynamic": True},
            "residency_errors": 0,
            "continue_15_ticks": 15,
        },
        "soak_summary": {
            "actual_minutes": 30.5,
            "post_alloc_drift_mib": 0.0,
            "zero_residency_errors": True,
            "world_integrity_verified": True,
        },
    }


def test_p11_r02_strict_p9_gates_fail_closed_adversarial():
    """Missing spatial mapping parity/latency, common-ref SSIM divergence, NaN/Inf, and bad provenance must all fail closed."""
    base = _valid_p9_payload()
    assert qualify_dynamic.evaluate_p9_gates(base)["passed"] is True

    # 1. Missing/empty parity_vs_p81 must NOT skip check
    p_no_p81 = copy.deepcopy(base)
    p_no_p81["dynamic_quality_summary"]["parity_vs_p81"] = {}
    r1 = qualify_dynamic.evaluate_p9_gates(p_no_p81)
    assert (
        r1["passed"] is False
        and r1["checks"]["av2.ssim_vs_p81"] is False
        and r1["items"]["P9-09"] == 0
    )

    # 2. Missing spatial mapping latency baseline must NOT bypass latency gates
    p_no_lat = copy.deepcopy(base)
    p_no_lat["dynamic_quality_summary"]["p81_ref_render_p50_ms"] = None
    p_no_lat["dynamic_quality_summary"]["p81_ref_geometry_p50_ms"] = None
    r2 = qualify_dynamic.evaluate_p9_gates(p_no_lat)
    assert r2["passed"] is False
    assert r2["checks"]["av2.latency_render_nonreg"] is False
    assert r2["checks"]["av2.latency_geo_nonreg"] is False
    assert r2["items"]["P9-09"] == 0

    # 3. Common-reference SSIM divergence vs runtime (> 0.015) fails even if direct parity_vs_p81 is high
    p_cref = copy.deepcopy(base)
    p_cref["dynamic_quality_summary"]["parity_vs_p61"]["ssim_mean"] = 0.941
    p_cref["dynamic_quality_summary"]["p81_ref_ssim_p61"] = 0.9648
    r3 = qualify_dynamic.evaluate_p9_gates(p_cref)
    assert r3["passed"] is False and r3["checks"]["av2.ssim_common_ref_nonreg"] is False

    # 4. NaN or Inf anywhere fails closed
    p_nan = copy.deepcopy(base)
    p_nan["motion_metrics"]["straight_cv_pos_rmse_m"] = float("nan")
    r4 = qualify_dynamic.evaluate_p9_gates(p_nan)
    assert r4["passed"] is False and r4["checks"]["payload.finite_ok"] is False

    # 5. Bad provenance / wrong dataset or resolution fails closed
    p_prov = copy.deepcopy(base)
    p_prov["dynamic_quality_summary"]["metadata"]["dataset_log"] = "/tmp/wrong_log"
    r5 = qualify_dynamic.evaluate_p9_gates(p_prov)
    assert (
        r5["passed"] is False
        and r5["checks"]["av2.provenance_ok"] is False
        and r5["items"]["P9-09"] == 0
    )


def test_p11_operating_profiles_and_evaluator_fail_closed():
    """Operating profiles enforce calibrated defaults and render quality qualification gate evaluator fails closed."""
    for name in ("maximum_quality", "balanced", "maximum_performance"):
        norm = normalize_profile_name(name)
        assert norm == name
        cfg = apply_operating_profile({"operating_profile": name})
        assert cfg["stab_static_gamma"] == 0.0
        assert cfg["stab_feedback"] == 0.15
        assert cfg["stab_soft_alpha"] == 0.45
    cfg_bal = apply_operating_profile({"operating_profile": "balanced"})
    assert cfg_bal["refine_every"] == 3 and cfg_bal["refine_wh"] == [768, 432]
    cfg_mp = apply_operating_profile({"operating_profile": "maximum_performance"})
    assert cfg_mp["refine_every"] == 4 and cfg_mp["refine_wh"] == [768, 432]

    empty = qualify_quality.evaluate_p11_gates({})
    assert empty["passed"] is False
    partial = qualify_quality.evaluate_p11_gates(
        {
            "metadata": {"git_commit": "139e40f", "config_sha256": "abc", "width": 1280},
            "baseline": {
                "p9_319_reference": {"achieved_rate_hz": 1.989},
                "probe_achieved_rate_hz": 2.33,
            },
            "kernel_benchmarks": {"benchmarks": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}},
            "inference_benchmarks": {
                "depth_anything_v2_large_b6": {"p50": 1.0},
                "difix": {"p50": 1.0},
            },
        }
    )
    assert partial["passed"] is False
    assert partial["checks"]["p11.01_baseline_present"] is True
    assert partial["checks"]["p11.02_kernels_present"] is True
    assert partial["checks"]["p11.03_inference_present"] is True
