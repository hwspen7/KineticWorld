"""runtime Integrity Closure Verification Suite (runtime-R01 through runtime-R11).

Covers:
  - runtime-R01: True input ownership & DataFrame / array / cache immutability
  - runtime-R02: Strict scene isolation (zero fallback reads to mutable addons/source)
  - runtime-R03: Transactional map + addon updates, CoW checkpoints, archive staging, rollback
  - runtime-R04: Strict causal validation across map points, tracks, boxes, completion, and views
  - runtime-R05: Non-zero deadline budget rejection, overload transition, and recovery
  - runtime-R06: Bounded queues, bounded telemetry histories, fault/transition/retired/archive caps
  - runtime-R07: Real fault injection (recorder, map, completion, snapshot) & non-zero exit code
  - runtime-R08: Reconcilable telemetry counters and distinct latency axes (including end_to_end)
  - runtime-R09: Overlapping multithreaded producer + concurrent reader stress (zero pre-wait)
  - runtime-R10: Bounded shutdown timeout & safe isolation of blocked worker threads
  - runtime-R11: Native CUDA kernel availability, worker stream events, and lease lifecycle
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reality_view.rendering.composition.ground_mosaic import GroundMosaic
from reality_view.rendering.composition.projective_texture import TextureMemory
from reality_view.rendering.composition.projective_texture import TextureViews
from reality_view.rendering.composition.sky_panorama import SkyPanorama
from reality_view.rendering.composition.vehicle_completion import VehicleCompletion
from reality_view.data.harness import FrameSet
from reality_view.data.harness import ReplayHarness
from reality_view.geometry.se3 import se3_inv
from reality_view.runtime.pipeline import (
    CausalEnforcer,
    CausalInputSnapshot,
    CausalViolationError,
    DeadlineGeometryScheduler,
    FaultCategory,
    FaultSupervisor,
    FrameContext,
    FrameRecorder,
    GeometryUpdater,
    PostRefiner,
    RuntimeLifecycle,
    RuntimeState,
    RuntimeTelemetry,
    SceneAddons,
    SceneComposer,
    SceneSnapshot,
    SceneVersionManager,
    SchedulerConfig,
    SchedulerPolicy,
)
from reality_view.runtime.pipeline.causal import CausalDataView
from reality_view.runtime.pipeline.snapshot import GroundMosaicSnapshot
from reality_view.runtime.pipeline.snapshot import SkyPanoramaSnapshot
from reality_view.runtime.pipeline.snapshot import VehicleBoxesSnapshot
from reality_view.runtime.pipeline.snapshot import validate_scene_snapshot
from reality_view.runtime.system.profiler import Profiler
from reality_view.mapping.stream_map import Gaussians
from reality_view.mapping.stream_map import StreamingGaussianMap

LOG = Path(os.environ.get("RV_TEST_LOG", ""))


def _synth_frameset(tick_idx: int, ts_ns: int, cam: str = "cam0", img_val: int = 128) -> FrameSet:
    img = np.full((64, 64, 3), img_val, dtype=np.uint8)
    K = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    I4 = np.eye(4, dtype=np.float64)
    return FrameSet(
        tick_idx=tick_idx,
        tick_ts_ns=ts_ns,
        images={cam: img},
        image_ts_ns={cam: ts_ns - 5_000_000},
        K={cam: K},
        T_ego_cam={cam: I4.copy()},
        T_world_ego_at_image={cam: I4.copy()},
        T_world_ego_at_tick=I4.copy(),
        skew_ms={cam: 5.0},
    )


def _make_empty_scene(dev: torch.device) -> SceneSnapshot:
    return SceneSnapshot(
        scene_version=0,
        input_version=0,
        tick_id=-1,
        t_ref_ns=0,
        t_ref=0.0,
        source_name="p6_1_test",
        map_snap=StreamingGaussianMap(dev).snapshot(),
    )


class _DummyPoseTable:
    def interp(self, ts_ns: int, horizon_ns: int | None = None) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[0, 3] = float(ts_ns) / 1e9
        return T


class _MutableMockLog:
    def __init__(self, ts_ns: int) -> None:
        self.lidar_ts = np.array([ts_ns], dtype=np.int64)
        self.ego_poses = _DummyPoseTable()
        self.lidar_df = pd.DataFrame({"x": [1.0, 2.0], "y": [0.0, 0.5], "z": [0.2, 0.3]})
        self.annotations = pd.DataFrame(
            {
                "timestamp_ns": [ts_ns],
                "track_uuid": ["veh_0"],
                "category": ["REGULAR_VEHICLE"],
                "tx_m": [10.0],
                "ty_m": [1.0],
                "tz_m": [0.5],
                "length_m": [4.4],
                "width_m": [1.9],
                "height_m": [1.5],
                "qw": [1.0],
                "qx": [0.0],
                "qy": [0.0],
                "qz": [0.0],
            }
        )

    def read_lidar(self, ts_ns: int) -> pd.DataFrame:
        return self.lidar_df


# ---------------------------------------------------------------------------
# runtime-R01: True Input Immutability & DataFrame/Cache Isolation
# ---------------------------------------------------------------------------


def test_p6_1_r01_input_immutability_and_df_cache_isolation():
    ts_ns = 2_000_000_000
    fs = _synth_frameset(0, ts_ns, img_val=177)
    mock_log = _MutableMockLog(ts_ns - 10_000_000)
    shared_cache: dict[int, pd.DataFrame] = {}
    io_lock = threading.Lock()
    cview = CausalDataView(
        log=mock_log,
        horizon_ns=ts_ns,
        lidar_ts_ns=ts_ns - 10_000_000,
        annotation_ts_ns=(ts_ns - 10_000_000,),
        io_lock=io_lock,
        lidar_cache=shared_cache,
    )
    fs_with_view = replace(fs)
    object.__setattr__(fs_with_view, "causal_view", cview)
    cin = CausalInputSnapshot.from_frameset(fs_with_view, input_version=1)

    # Mutate ALL original caller numpy arrays, mock log DataFrames, and shared cache
    fs.images["cam0"][:] = 0
    fs.K["cam0"][:] = -999.0
    fs.T_world_ego_at_tick[:] = 888.0
    mock_log.lidar_df.loc[:, "x"] = -9999.0
    mock_log.annotations.loc[:, "tx_m"] = 9999.0
    shared_cache[ts_ns - 10_000_000].loc[:, "y"] = -555.0

    # Committed CausalInputSnapshot must remain bit-exact & read-only
    assert not cin.images["cam0"].flags.writeable
    assert not cin.K["cam0"].flags.writeable
    assert int(cin.images["cam0"][0, 0, 0]) == 177
    assert float(cin.K["cam0"][0, 0]) == pytest.approx(64.0)
    assert float(cin.T_world_ego_at_tick[0, 3]) == pytest.approx(0.0)

    lid_ts, lid_df = cin.latest_lidar()
    assert lid_ts == ts_ns - 10_000_000
    assert float(lid_df["x"].iloc[0]) == pytest.approx(1.0)
    assert float(lid_df["y"].iloc[0]) == pytest.approx(0.0)
    # Returned DataFrames are also copy-isolated from future reads
    lid_df.loc[:, "x"] = -1.0
    assert float(cin.latest_lidar()[1]["x"].iloc[0]) == pytest.approx(1.0)

    anns = cin.recent_annotations(1)
    assert len(anns) == 1
    assert float(anns[0][1]["tx_m"].iloc[0]) == pytest.approx(10.0)
    anns[0][1].loc[:, "tx_m"] = -1.0
    assert float(cin.recent_annotations(1)[0][1]["tx_m"].iloc[0]) == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# runtime-R02: Strict Scene Isolation (No mutable addons/source fallback)
# ---------------------------------------------------------------------------


def test_p6_1_r02_strict_scene_isolation_no_mutable_fallback():
    from reality_view.cli.capture import _prepare_frame_gaussians

    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev)
    gmap.insert_static(
        Gaussians(
            torch.tensor([[1.0, 2.0, 0.5]]), torch.tensor([[0.2, 0.8, 0.3]]), torch.tensor([0.1])
        ),
        1.0,
    )
    snap_empty_addons = SceneSnapshot(
        scene_version=1,
        input_version=1,
        tick_id=1,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        source_name="test",
        map_snap=gmap.snapshot(),
        completion=None,
        sky_pano=None,
        mosaic=None,
        vehicle_boxes=None,
        pose_correction=None,
        cam_gains=None,
        last_views=None,
    )

    # Live mutable addons & source populated AFTER/OUTSIDE snapshot v1
    live_comp = VehicleCompletion(dev)
    live_comp.parts = Gaussians(
        torch.tensor([[5.0, 5.0, 0.5]]), torch.ones(1, 3), torch.tensor([0.1])
    )
    live_comp.vel = torch.zeros(1, 3)

    live_sky = SkyPanorama(dev, w=32, h=8)
    live_sky.filled = torch.ones(8, 32, 3) * 0.9

    live_mosaic = GroundMosaic(dev, cell=0.5, half=2.0)
    live_mosaic.origin = np.array([-2.0, -2.0], dtype=np.float64)
    live_mosaic.filled = torch.ones(live_mosaic.n, live_mosaic.n, 3) * 0.95
    live_mosaic.cover = torch.ones(live_mosaic.n, live_mosaic.n)

    class _MutableSource:
        name = "mut"
        T_corr = np.diag([2.0, 2.0, 2.0, 1.0])
        vehicle_boxes = {
            "c": torch.tensor([[4.0, 0.0, 0.5]]),
            "R": torch.eye(3)[None],
            "half": torch.tensor([[2.0, 1.0, 0.7]]),
            "v": torch.zeros(1, 3),
            "uuid": ["u1"],
        }
        vehicle_boxes_t = 1.0
        cam_gain = {"cam0": torch.tensor([2.0, 2.0, 2.0])}
        last_views = {"unexpected": True}

        @staticmethod
        def moving_boxes():
            return [1, 2, 3]

    src = _MutableSource()
    addons = SceneAddons(
        car_xyz=torch.zeros(1, 3),
        car_rgb=torch.ones(1, 3),
        car_rad=torch.tensor([0.05]),
        sky_pano=live_sky,
        mosaic=live_mosaic,
        completion=live_comp,
    )
    cfg = {
        "ground_fill": True,
        "contact_shadows": True,
        "mosaic_replace_road": True,
        "projective_texture": False,
    }
    composer = SceneComposer(cfg, dev, src, addons)
    post = PostRefiner(cfg, dev, src, Profiler())

    # 1. _prepare_frame_gaussians must NOT leak addons.completion when SceneSnapshot has completion=None
    geom, _, _ = _prepare_frame_gaussians(snap_empty_addons, live_comp, 1.0, 1.0, dev)
    assert geom.n_compl == 0 and len(geom.g) == 1

    # 2. SceneComposer._snapshot_vehicle_boxes must NOT read mutable src.vehicle_boxes
    assert composer._snapshot_vehicle_boxes(snap_empty_addons, 1.0) is None

    # 3. _compose_background_and_fill uses ONLY snap.sky_pano (None -> gradient) & snap.mosaic (None)
    fs = _synth_frameset(1, 1_000_000_000)
    K_t = torch.tensor(fs.K["cam0"], dtype=torch.float32)
    T_we = np.eye(4, dtype=np.float64)
    T_ec = np.eye(4, dtype=np.float64)
    T_cw = torch.tensor(se3_inv(T_we @ T_ec), dtype=torch.float32)
    ctx = FrameContext(
        fs=fs,
        fs_full=fs,
        t=1.0,
        t_ref=1.0,
        T_we=T_we,
        T_ego_cam=T_ec,
        K_t=K_t,
        T_cw=T_cw,
        W=64,
        H=64,
        view_ok=False,
        T_ego_cam_real=T_ec,
        view_scale=1.0,
        view_y0=0,
        scene=snap_empty_addons,
    )
    state = composer.render_and_compose(ctx, snap_empty_addons, geom, None, None, lambda *_: None)
    # Since sky_pano is None and mosaic is None in snap v1, sky gradient shouldn't be 0.9 flat fill from live_sky
    assert float(state.img[0, 0].mean()) < 0.85

    # 4. PostRefiner.process with ctx.scene = snap_empty_addons must not fall back to src.vehicle_boxes
    called_vb = []
    out_img = post.process(
        ctx,
        state,
        lambda *_: None,
        dump_dir=Path(
            "."
        ),  # force vb_now lookup path without touching disk by setting dump_cb capture
        dump_cb=lambda d, c, i, s, e, vb: called_vb.append(vb),
        allow_refine=False,
    )
    assert out_img.shape == (64, 64, 3)
    assert called_vb == [None]


# ---------------------------------------------------------------------------
# runtime-R03: Transactional Map + Addons Rollback without Static Deep Copy
# ---------------------------------------------------------------------------


def test_p6_1_r03_transactional_map_addons_rollback_without_deep_copy():
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_range_m=20.0)
    gmap.enable_archive(max_queue=8, max_chunks=16)
    init_xyz = torch.tensor([[1.0, 1.0, 0.2]])
    gmap.insert_static(
        Gaussians(init_xyz, torch.tensor([[0.4, 0.5, 0.6]]), torch.tensor([0.08])), 1.0
    )
    orig_ptr = gmap.static.xyz.data_ptr()

    # Zero-copy CoW checkpoint of static map tensors
    ckpt = gmap.checkpoint()
    assert ckpt["static"].xyz.data_ptr() == orig_ptr

    sky = SkyPanorama(dev, w=32, h=8)
    mos = GroundMosaic(dev, cell=0.5, half=2.0)
    comp = VehicleCompletion(dev)
    tmem = TextureMemory(n_slots=4, interval_s=0.1)

    class _TxSource:
        name = "tx_src"
        stride = 2
        max_range = 50.0
        shadow_margin = 0.0
        last_views = None
        started_moving = []
        vehicle_boxes = {
            "c": torch.tensor([[4.0, 0.0, 0.5]]),
            "R": torch.eye(3)[None],
            "half": torch.tensor([[2.0, 1.0, 0.7]]),
            "v": torch.zeros(1, 3),
            "uuid": ["v1"],
        }
        vehicle_boxes_t = 1.1

        def __init__(self):
            self.counter = 0

        def checkpoint(self):
            return (self.counter, self.last_views)

        def restore(self, c):
            self.counter, self.last_views = c

        def update(self, fs):
            self.counter += 1
            xyz = torch.tensor([[9.0, 9.0, 0.5]])
            return (
                Gaussians(xyz, torch.ones_like(xyz), torch.tensor([0.1])),
                Gaussians(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0)),
                None,
                fs.tick_ts_ns / 1e9,
            )

    src = _TxSource()
    addons = SceneAddons(sky_pano=sky, mosaic=mos, completion=comp, tex_memory=tmem)
    updater = GeometryUpdater(
        src, gmap, {"projective_texture": False}, dev, Profiler(), None, addons=addons
    )

    # Inject crash inside completion.update AFTER gmap.insert_static has mutated gmap!
    orig_comp_upd = comp.update

    def boom_completion(*a, **kw):
        raise RuntimeError("injected completion failure")

    comp.update = boom_completion
    fs_bad = _synth_frameset(1, 1_100_000_000)
    cin_bad = CausalInputSnapshot.from_frameset(fs_bad, input_version=1)
    with pytest.raises(RuntimeError, match="injected completion failure"):
        updater.run(cin_bad, deferred_commit=True)

    # Map & source must be rolled back completely!
    assert len(gmap.static) == 1
    assert gmap.static.xyz.data_ptr() == orig_ptr
    assert src.counter == 0
    assert updater._rollback_count == 1
    assert len(gmap._archive_staging) == 0

    # Also verify rollback when scheduler rejects valid result for budget/stale
    comp.update = orig_comp_upd
    fs_rej = _synth_frameset(2, 1_200_000_000)
    cin_rej = CausalInputSnapshot.from_frameset(fs_rej, input_version=2)
    snap, _, _, _, _ = updater.run(cin_rej, deferred_commit=True)
    assert not hasattr(snap, "txn")
    assert len(gmap.static) == 2
    did_rb = updater.finalize_txn_for_input(snap.input_version, accepted=False)
    assert did_rb
    assert len(gmap.static) == 1
    assert src.counter == 0
    gmap.close_archive()


# ---------------------------------------------------------------------------
# runtime-R04: Comprehensive Causal Validation Across All Components
# ---------------------------------------------------------------------------


def test_p6_1_r04_strict_causal_validation_across_all_components():
    dev = torch.device("cpu")
    enforcer = CausalEnforcer(max_extrapolation_s=0.3)

    # Negative camera skew rejected
    fs_neg = _synth_frameset(0, 1_000_000_000)
    fs_neg.image_ts_ns["cam0"] = 1_050_000_000
    with pytest.raises(CausalViolationError):
        CausalInputSnapshot.from_frameset(fs_neg, input_version=1)

    # Negative prediction dt rejected
    with pytest.raises(CausalViolationError):
        enforcer.bound_extrapolation(2_000_000_000, 1_000_000_000)

    # Future component timestamps caught by validate_scene_snapshot & SceneVersionManager
    gmap = StreamingGaussianMap(dev)
    ms = gmap.snapshot()
    vb_fut = VehicleBoxesSnapshot(
        uuids=("v0",),
        c=torch.zeros(1, 3),
        R=torch.eye(3)[None],
        half=torch.ones(1, 3),
        v=torch.zeros(1, 3),
        t_ref=2.0,
        t_ref_ns=2_000_000_000,
    )
    bad_snap = SceneSnapshot(
        scene_version=0,
        input_version=1,
        tick_id=1,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        source_name="test",
        map_snap=ms,
        vehicle_boxes=vb_fut,
    )
    errs = validate_scene_snapshot(bad_snap, max_horizon_ns=1_000_000_000)
    assert any("vehicle_boxes.t_ref_ns" in e for e in errs)

    # Future completion rejected
    comp_fut = replace(bad_snap, vehicle_boxes=None, completion=VehicleCompletion(dev).snapshot())
    comp_fut = replace(
        comp_fut,
        completion=replace(
            comp_fut.completion,
            parts=Gaussians(torch.zeros(1, 3), torch.ones(1, 3), torch.tensor([0.1])),
            vel=torch.zeros(1, 3),
            t_ref=3.0,
            t_ref_ns=3_000_000_000,
        ),
    )
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    dec = vm.try_publish(comp_fut, render_tick_ns=1_000_000_000, max_horizon_ns=1_000_000_000)
    assert not dec.accepted and dec.reason == "causal_violation"
    assert vm.stats()["causal_rejected"] == 1

    # gmap.t_seen beyond horizon caught by CausalEnforcer.validate_scene_causality
    gmap.insert_static(
        Gaussians(torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.1])), 9.5
    )
    snap_ok_hdr = SceneSnapshot(
        scene_version=0,
        input_version=2,
        tick_id=2,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        source_name="test",
        map_snap=gmap.snapshot(),
    )
    with pytest.raises(CausalViolationError, match="gmap.t_seen"):
        enforcer.validate_scene_causality(snap_ok_hdr, max_horizon_ns=1_000_000_000, gmap=gmap)


# ---------------------------------------------------------------------------
# runtime-R05 & runtime-R08: Non-zero Deadline Budget, Overload, Recovery & Reconciliation
# ---------------------------------------------------------------------------


def test_p6_1_r05_r08_deadline_budget_overload_recovery_and_reconciliation():
    dev = torch.device("cpu")
    lc = RuntimeLifecycle()
    lc.enter_warming_up()
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    tel = RuntimeTelemetry(requested_geo_hz=10.0, policy="realtime_bounded")
    scfg = SchedulerConfig(
        policy=SchedulerPolicy.REALTIME_BOUNDED,
        geometry_hz=10.0,
        max_queue_size=1,
        max_in_flight=1,
        geo_budget_ms=15.0,
        max_geo_age_ms=120.0,
        overload_threshold=2,
        wait_warmup_sync=True,
    )

    ctrl = {"delay_s": 0.0}

    class _VariableLatencySource:
        name = "var_lat"
        stride = 2
        max_range = 50.0
        shadow_margin = 0.0
        last_views = None
        started_moving = []

        def update(self, fs):
            if ctrl["delay_s"] > 0:
                time.sleep(ctrl["delay_s"])
            x = float(fs.tick_id + 1)
            xyz = torch.tensor([[x, 0.0, 0.5]])
            return (
                Gaussians(xyz, torch.ones_like(xyz), torch.tensor([0.1])),
                Gaussians(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0)),
                None,
                fs.tick_ts_ns / 1e9,
            )

    gmap = StreamingGaussianMap(dev)
    updater = GeometryUpdater(
        _VariableLatencySource(), gmap, {"projective_texture": False}, dev, Profiler(), None
    )
    worker = ThreadPoolExecutor(max_workers=1)
    sched = DeadlineGeometryScheduler(scfg, worker, updater, vm, lc, tel)
    try:
        # 1. Warmup tick commits cleanly (v1)
        fs0 = _synth_frameset(0, 1_000_000_000)
        sched.step(
            CausalInputSnapshot.from_frameset(fs0, input_version=vm.allocate_input_version())
        )
        assert vm.read_latest().scene_version == 1
        assert lc.state == RuntimeState.RUNNING

        # 2. Overload phase: delay 45ms > 15ms budget -> rejected by budget & enters DEGRADED
        ctrl["delay_s"] = 0.045
        for k in range(1, 5):
            fs = _synth_frameset(k, 1_000_000_000 + k * 100_000_000)
            sched.step(
                CausalInputSnapshot.from_frameset(fs, input_version=vm.allocate_input_version())
            )
            time.sleep(0.06)
        # Drain last overload task synchronously
        sched.drain_on_shutdown()
        assert vm.stats()["budget_rejected"] >= 1
        assert lc.state == RuntimeState.DEGRADED
        # Rolled-back budget-exceeded updates never polluted static map (only initial point x=1.0)
        assert len(vm.read_latest().static) == 1
        assert float(vm.read_latest().static.xyz[0, 0]) == 1.0

        # 3. Recovery phase: fast compute -> commits fresh scene & transitions back to RUNNING
        ctrl["delay_s"] = 0.0
        fs_rec = _synth_frameset(6, 1_600_000_000)
        sched.step(
            CausalInputSnapshot.from_frameset(fs_rec, input_version=vm.allocate_input_version())
        )
        sched.drain_on_shutdown()
        assert lc.state == RuntimeState.RUNNING
        assert vm.read_latest().scene_version == 2
        assert tel.timeouts >= 1

        # runtime-R08 Exact Counter Reconciliation
        snap_d = tel.snapshot_dict(dev, [0.05] * 6, vm.stats(), lc.stats())
        c = snap_d["counts"]
        assert c["geo_submitted"] == c["geo_executed"] + c["geo_failed"] + c["geo_cancelled"]
        assert c["geo_executed"] == c["geo_published"] + c["geo_rejected"] + c["geo_empty"]
        rej_sum = (
            c["stale_rejections"]
            + c["budget_rejections"]
            + c["validation_rejections"]
            + c["out_of_order_rejections"]
            + c["duplicate_rejections"]
            + c["causal_rejections"]
        )
        assert c["geo_rejected"] == rej_sum
        assert snap_d["wall_latency_ms"]["end_to_end"]["n"] == c["geo_executed"]
        assert snap_d["wall_latency_ms"]["end_to_end"]["p50"] > 0.0
    finally:
        worker.shutdown(wait=True)


# ---------------------------------------------------------------------------
# runtime-R06: Bounded Queues, Histories & Archive Caps
# ---------------------------------------------------------------------------


def test_p6_1_r06_bounded_resources_and_archive_caps():
    sup = FaultSupervisor(
        max_recovery_attempts=100, max_consecutive_failures=100, max_fault_history=10
    )
    for k in range(30):
        sup.record_fault(FaultCategory.SOURCE_ERROR, f"e{k}", tick_id=k)
    assert sup.stats()["fault_count"] == 30
    assert sup.stats()["fault_history_retained"] == 10

    lc = RuntimeLifecycle(supervisor=sup, max_transitions=16)
    for k in range(25):
        lc.enter_degraded(f"d{k}")
        lc.enter_running(f"r{k}")
    assert lc.stats()["transition_count"] >= 40
    assert len(lc.transitions) <= 16

    vm = SceneVersionManager(_make_empty_scene(torch.device("cpu")), max_retired=5)
    for v in range(1, 15):
        s = replace(
            _make_empty_scene(torch.device("cpu")),
            input_version=v,
            t_ref_ns=v * 100_000_000,
            t_ref=v * 0.1,
        )
        vm.try_publish(s)
    assert vm.stats()["retired_pending"] <= 5

    gmap = StreamingGaussianMap(torch.device("cpu"), max_range_m=5.0, max_static=50)
    gmap.enable_archive(max_queue=4, max_chunks=3)
    for i in range(12):
        g = Gaussians(torch.tensor([[100.0 + i, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.1]))
        gmap.insert_static(g, float(i))
        gmap.cull(torch.zeros(3), float(i))
    gmap.close_archive()
    assert len(gmap.archive) <= 3


# ---------------------------------------------------------------------------
# runtime-R07: Real Fault Injection (Recorder) & Subprocess Non-Zero Exit Code
# ---------------------------------------------------------------------------


def test_p6_1_r07_recorder_fault_isolation_and_nonzero_exit(tmp_path):
    # 1. Real FrameRecorder VideoWriter fault detection
    prof = Profiler()
    log = logging.getLogger("test_rec")

    class _DummyH:
        tick_rate_hz = 20.0
        speed = 1.0

    rec = FrameRecorder(tmp_path, {}, _DummyH(), headless=True, no_record=True, prof=prof, log=log)

    class _FailingWriter:
        codec = "mock_fail"

        def write(self, _frame):
            raise OSError("disk full during encode")

        def release(self):
            pass

    rec.writer = _FailingWriter()
    fs = _synth_frameset(0, 1_000_000_000)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    hud = {
        "num_ticks": 1,
        "t": 0.0,
        "fps": 20.0,
        "target_hz": 20.0,
        "dropped": 0,
        "n_static": 0,
        "n_dynamic": 0,
        "geometry": "x",
        "stages": {},
    }
    # First step submits encoding -> wait briefly -> next step surfaces RuntimeError for supervisor isolation
    assert rec.step(fs, img, hud, 1_000_000_000, None)
    time.sleep(0.15)
    with pytest.raises(RuntimeError, match="video encode failure"):
        rec.step(_synth_frameset(1, 1_050_000_000), img, hud, 1_000_000_000, None)
    assert rec.recording_failed
    rec.close()

    # 2. Real subprocess execution of src/reality_view/cli/capture.py must exit non-zero on fatal failure
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "src/reality_view/cli/capture.py",
            "--config",
            "configs/nonexistent_fatal_check.yaml",
            "--headless",
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0


# ---------------------------------------------------------------------------
# runtime-R09: Overlapping Concurrency Without Pre-Wait
# ---------------------------------------------------------------------------


def test_p6_1_r09_overlapping_concurrency_worker_and_multi_readers():
    dev = torch.device("cpu")
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    lc = RuntimeLifecycle()
    lc.enter_warming_up()
    tel = RuntimeTelemetry(requested_geo_hz=20.0)
    scfg = SchedulerConfig(
        policy=SchedulerPolicy.REALTIME_BOUNDED,
        geometry_hz=20.0,
        max_queue_size=1,
        max_in_flight=1,
        max_geo_age_ms=2_000.0,
        wait_warmup_sync=False,
    )

    class _ConcurrentSource:
        name = "conc"
        stride = 2
        max_range = 50.0
        shadow_margin = 0.0
        last_views = None
        started_moving = []
        vehicle_boxes = {
            "c": torch.tensor([[5.0, 0.0, 0.5]]),
            "R": torch.eye(3)[None],
            "half": torch.tensor([[2.0, 1.0, 0.7]]),
            "v": torch.tensor([[1.0, 0.0, 0.0]]),
            "uuid": ["car1"],
        }
        vehicle_boxes_t = 0.0

        def update(self, fs):
            t = fs.t_sec
            self.vehicle_boxes = dict(self.vehicle_boxes, c=torch.tensor([[5.0 + t, 0.0, 0.5]]))
            self.vehicle_boxes_t = t
            xyz = torch.tensor([[float(fs.tick_id) * 0.2, 1.0, 0.2]])
            return (
                Gaussians(xyz, torch.ones_like(xyz), torch.tensor([0.08])),
                Gaussians(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0)),
                None,
                t,
            )

    gmap = StreamingGaussianMap(dev)
    comp = VehicleCompletion(dev)
    addons = SceneAddons(completion=comp)
    updater = GeometryUpdater(
        _ConcurrentSource(),
        gmap,
        {"projective_texture": False},
        dev,
        Profiler(),
        None,
        addons=addons,
    )
    worker = ThreadPoolExecutor(max_workers=1)
    sched = DeadlineGeometryScheduler(scfg, worker, updater, vm, lc, tel)

    stop = threading.Event()
    errors: list[str] = []
    reads_ok = [0]

    def _reader(rid: int):
        last_v = 0
        try:
            while not stop.is_set():
                s, lease = vm.acquire_latest(dev)
                with lease:
                    if s.scene_version < last_v:
                        errors.append(f"reader {rid} saw regression {s.scene_version} < {last_v}")
                    last_v = s.scene_version
                    if s.scene_version > 0:
                        g_all, n_st, _ = s.gather(s.t_ref)
                        assert n_st == len(s.static)
                        if s.completion is not None:
                            assert abs(s.completion.t_ref - s.t_ref) < 1e-4
                        if s.vehicle_boxes is not None:
                            assert abs(s.vehicle_boxes.t_ref - s.t_ref) < 1e-4
                    reads_ok[0] += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"reader {rid} exception: {exc}")

    t_r1 = threading.Thread(target=_reader, args=(1,))
    t_r2 = threading.Thread(target=_reader, args=(2,))
    t_r1.start()
    t_r2.start()
    try:
        for k in range(45):
            fs = _synth_frameset(k, 1_000_000_000 + k * 50_000_000)
            sched.step(
                CausalInputSnapshot.from_frameset(fs, input_version=vm.allocate_input_version())
            )
            time.sleep(0.004)
        sched.drain_on_shutdown()
    finally:
        stop.set()
        t_r1.join(timeout=5.0)
        t_r2.join(timeout=5.0)
        worker.shutdown(wait=True)

    assert not errors, errors
    assert reads_ok[0] > 20
    assert vm.read_latest().scene_version >= 5


# ---------------------------------------------------------------------------
# runtime-R10: Bounded Shutdown On Permanently Blocked Worker
# ---------------------------------------------------------------------------


def test_p6_1_r10_bounded_shutdown_isolates_blocked_worker():
    dev = torch.device("cpu")
    lc = RuntimeLifecycle()
    lc.enter_warming_up()
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    tel = RuntimeTelemetry(requested_geo_hz=10.0)
    scfg = SchedulerConfig(
        policy=SchedulerPolicy.REALTIME_BOUNDED,
        geometry_hz=10.0,
        shutdown_wait_s=0.25,
        wait_warmup_sync=False,
    )
    release = threading.Event()

    class _BlockedSource:
        name = "blocked"
        stride = 2
        max_range = 50.0
        shadow_margin = 0.0
        last_views = None
        started_moving = []

        def update(self, fs):
            release.wait(timeout=2.0)
            xyz = torch.tensor([[1.0, 0.0, 0.0]])
            return (
                Gaussians(xyz, torch.ones_like(xyz), torch.tensor([0.1])),
                Gaussians(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0)),
                None,
                fs.tick_ts_ns / 1e9,
            )

    updater = GeometryUpdater(
        _BlockedSource(),
        StreamingGaussianMap(dev),
        {"projective_texture": False},
        dev,
        Profiler(),
        None,
    )
    worker = ThreadPoolExecutor(max_workers=1)
    sched = DeadlineGeometryScheduler(scfg, worker, updater, vm, lc, tel)
    try:
        fs = _synth_frameset(0, 1_000_000_000)
        sched.step(CausalInputSnapshot.from_frameset(fs, input_version=vm.allocate_input_version()))
        t0 = time.perf_counter()
        sched.drain_on_shutdown()
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.8, f"shutdown blocked too long: {elapsed:.3f}s"
        assert sched.shutdown_timed_out
        assert len(sched.unjoined_tasks) == 1
        assert tel.timeouts >= 1
    finally:
        release.set()
        worker.shutdown(wait=True)


# ---------------------------------------------------------------------------
# runtime-R11: Native CUDA Kernel Availability + Async Stream Event Sync
# ---------------------------------------------------------------------------


def test_p6_1_r11_cuda_kernels_native_stream_and_lease_lifecycle():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")
    from reality_view.native import cuda_kernels
    from reality_view.rendering.gaussian.raster_metal import render

    dev = torch.device("cuda")
    assert cuda_kernels.available(
        dev
    ), "Native custom CUDA kernels must compile cleanly via MSVC + Ninja"

    # Non-default worker stream records CUDA event -> render default stream waits without CPU synchronize
    worker_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(worker_stream):
        xyz = torch.tensor([[0.0, 0.0, 5.0], [0.5, 0.0, 6.0]], dtype=torch.float32, device=dev)
        rgb = torch.tensor([[0.8, 0.2, 0.1], [0.1, 0.7, 0.2]], dtype=torch.float32, device=dev)
        rad = torch.tensor([0.2, 0.2], dtype=torch.float32, device=dev)
        gmap = StreamingGaussianMap(dev)
        gmap.insert_static(Gaussians(xyz, rgb, rad), 1.0)
        ev = torch.cuda.Event()
        ev.record(worker_stream)

    snap = SceneSnapshot(
        scene_version=1,
        input_version=1,
        tick_id=1,
        t_ref_ns=1_000_000_000,
        t_ref=1.0,
        source_name="cuda_stream_test",
        map_snap=gmap.snapshot(),
        cuda_ready_event=ev,
    )
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    assert vm.try_publish(snap).accepted

    K = torch.tensor(
        [[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev
    )
    T_cw = torch.eye(4, dtype=torch.float32, device=dev)
    held, lease = vm.acquire_latest(dev)
    with lease:
        out = render(
            held.static.xyz,
            held.static.rgb,
            held.static.radius,
            K,
            T_cw,
            64,
            64,
            max_radius_px=5,
            fill_holes=1,
            near=0.5,
        )
        assert float(out.alpha.max()) > 0.5
    vm.gc_retired(wait=True)
    assert vm.stats()["retired_pending"] == 0
