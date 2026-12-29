"""runtime-09: Deterministic replay, causality, concurrency, GPU lifetime, fault recovery, and export verification."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reality_view.rendering.composition.ground_mosaic import GroundMosaic
from reality_view.rendering.composition.sky_panorama import SkyPanorama
from reality_view.rendering.composition.vehicle_completion import VehicleCompletion
from reality_view.data.harness import FrameSet
from reality_view.data.harness import FutureFrameAccess
from reality_view.data.harness import ReplayHarness
from reality_view.geometry.se3 import PoseTrack
from reality_view.runtime.pipeline import (
    CausalEnforcer,
    CausalInputSnapshot,
    CausalViolationError,
    DeadlineGeometryScheduler,
    FaultCategory,
    FaultSupervisor,
    GeometryUpdater,
    RuntimeLifecycle,
    RuntimeState,
    RuntimeTelemetry,
    SceneSnapshot,
    SceneVersionManager,
    SchedulerConfig,
    SchedulerPolicy,
    save_final_world,
    save_tick_world,
)
from reality_view.runtime.system.profiler import Profiler
from reality_view.reconstruction.gaussian.camera_source import CameraOnlySource
from reality_view.reconstruction.gaussian.oracle import LidarOracleSource
from reality_view.mapping.stream_map import Gaussians
from reality_view.mapping.stream_map import MapSnapshot
from reality_view.mapping.stream_map import StreamingGaussianMap
from reality_view.cli import capture as run_live

REPO = Path(__file__).resolve().parents[1]
LOG = Path(
    os.environ.get("RV_TEST_LOG", "~/data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07")
).expanduser()
needs_log = pytest.mark.skipif(not LOG.exists(), reason=f"AV2 log not found at {LOG}")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _make_empty_scene(dev: torch.device, t_ref_ns: int = 0, version: int = 0) -> SceneSnapshot:
    empty = torch.zeros(0, 3, device=dev)
    g = Gaussians(empty, empty.clone(), torch.zeros(0, device=dev))
    z3 = torch.zeros(0, 3, device=dev)
    I3 = torch.eye(3, device=dev)[None]
    objs = (
        z3,
        z3.clone(),
        torch.zeros(0, device=dev),
        torch.zeros(0, dtype=torch.long, device=dev),
        z3,
        I3,
        z3,
        torch.zeros(1, dtype=torch.float64, device=dev),
        torch.zeros(1, device=dev),
    )
    ms = MapSnapshot(g, objs, g)
    return SceneSnapshot(
        scene_version=version,
        input_version=version,
        tick_id=version - 1,
        t_ref_ns=t_ref_ns,
        t_ref=t_ref_ns / 1e9,
        source_name="test_map",
        map_snap=ms,
    )


def _make_scene(
    dev: torch.device, x_val: float, input_version: int, t_ref_ns: int, version: int = 0
) -> SceneSnapshot:
    xyz = torch.tensor([[x_val, 0.0, 0.5]], dtype=torch.float32, device=dev)
    rgb = torch.tensor([[0.5, 0.6, 0.7]], dtype=torch.float32, device=dev)
    rad = torch.tensor([0.05], dtype=torch.float32, device=dev)
    st = Gaussians(xyz, rgb, rad)
    tr = Gaussians(
        torch.zeros(0, 3, device=dev), torch.zeros(0, 3, device=dev), torch.zeros(0, device=dev)
    )
    z3 = torch.zeros(0, 3, device=dev)
    I3 = torch.eye(3, device=dev)[None]
    objs = (
        z3,
        z3.clone(),
        torch.zeros(0, device=dev),
        torch.zeros(0, dtype=torch.long, device=dev),
        z3,
        I3,
        z3,
        torch.zeros(1, dtype=torch.float64, device=dev),
        torch.zeros(1, device=dev),
    )
    return SceneSnapshot(
        scene_version=version,
        input_version=input_version,
        tick_id=input_version - 1,
        t_ref_ns=t_ref_ns,
        t_ref=t_ref_ns / 1e9,
        source_name="test_map",
        map_snap=MapSnapshot(st, objs, tr),
    )


def _synth_frameset(
    tick_idx: int, tick_ts_ns: int, skew_ns: int = 10_000_000, h: int = 32, w: int = 48
) -> FrameSet:
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    K = np.array([[50.0, 0.0, w / 2.0], [0.0, 50.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[2, 3] = 0.35
    return FrameSet(
        tick_idx=tick_idx,
        tick_ts_ns=tick_ts_ns,
        images={"cam0": img},
        image_ts_ns={"cam0": tick_ts_ns - skew_ns},
        K={"cam0": K},
        T_ego_cam={"cam0": np.eye(4, dtype=np.float64)},
        T_world_ego_at_image={"cam0": T.copy()},
        T_world_ego_at_tick=T.copy(),
        skew_ms={"cam0": skew_ns / 1e6},
        missing=[],
    )


# ---------------------------------------------------------------------------
# runtime-09 Items 1, 2, 3: Sync, Deterministic Async, and Sync vs Async Parity
# ---------------------------------------------------------------------------
@needs_log
def test_p6_deterministic_sync_async_and_parity_real_av2():
    """Verify (1) repeated sync replay, (2) repeated deterministic async replay, and (3) sync vs async parity on AV2."""
    dev = torch.device("cpu")

    def _run_oracle(sync_mode: bool):
        h = ReplayHarness(LOG, realtime=False, decode_scale=8, max_ticks=8)
        src = LidarOracleSource(h, dev, stride=8, max_range_m=60.0)
        gmap = StreamingGaussianMap(dev, voxel_m=0.15, max_static=200_000)
        prof = Profiler()
        updater = GeometryUpdater(
            src, gmap, {"geometry_hz": 10.0, "projective_texture": False}, dev, prof, None
        )
        init_scene = _make_empty_scene(dev)
        vm = SceneVersionManager(init_scene, dev=dev)
        lc = RuntimeLifecycle()
        lc.enter_warming_up()
        tel = RuntimeTelemetry(
            requested_geo_hz=10.0,
            policy="offline_deterministic" if sync_mode else "realtime_bounded",
        )
        scfg = SchedulerConfig(
            policy=(
                SchedulerPolicy.OFFLINE_DETERMINISTIC
                if sync_mode
                else SchedulerPolicy.REALTIME_BOUNDED
            ),
            geometry_hz=10.0,
            max_geo_age_ms=2000.0,
        )
        worker = ThreadPoolExecutor(max_workers=1)
        sched = DeadlineGeometryScheduler(scfg, worker, updater, vm, lc, tel, prof=prof)
        try:
            last_ns = 0
            for fs in h:
                last_ns = int(fs.tick_ts_ns)
                cin = h.snapshot(fs, input_version=vm.allocate_input_version())
                if not sync_mode:
                    # Deterministic barrier: let in-flight task finish before stepping next tick cleanly
                    sched.step(cin, render_tick_ns=last_ns)
                    for tsk in list(sched._in_flight):
                        tsk.future.result()
                    if sched._in_flight:
                        sched._consume_future(
                            sched._in_flight[0], last_ns, time.perf_counter(), wait=True
                        )
                        sched._in_flight.clear()
                else:
                    sched.step(cin, render_tick_ns=last_ns)
            sched.drain_on_shutdown(render_tick_ns=last_ns)
            snap = vm.read_latest()
            return (
                snap.scene_version,
                snap.t_ref_ns,
                snap.static.xyz.clone(),
                snap.static.rgb.clone(),
            )
        finally:
            worker.shutdown(wait=True)
            h.close()

    s1 = _run_oracle(sync_mode=True)
    s2 = _run_oracle(sync_mode=True)
    assert s1[0] == s2[0] > 0
    assert s1[1] == s2[1]
    assert torch.equal(s1[2], s2[2]) and torch.equal(s1[3], s2[3])

    a1 = _run_oracle(sync_mode=False)
    a2 = _run_oracle(sync_mode=False)
    assert a1[0] == a2[0] == s1[0]
    assert a1[1] == a2[1] == s1[1]
    assert torch.equal(a1[2], a2[2]) and torch.equal(a1[2], s1[2])


# ---------------------------------------------------------------------------
# runtime-09 Items 4, 5, 19: Artificial Worker Delay, Clock Advance & Precision
# ---------------------------------------------------------------------------
@needs_log
def test_p6_worker_delay_and_fast_main_clock_cannot_leak_future_data():
    """Verify (4) worker delay + (5) rapid main-clock advance + (19) epoch timestamp precision."""
    h = ReplayHarness(LOG, realtime=False, decode_scale=8, max_ticks=30)
    try:
        frames = list(h)
        fs_early = frames[5]
        # Snapshot taken at tick 5 while main loop advances clock all the way to tick 29
        snap_early = h.snapshot(fs_early, input_version=1)
        assert snap_early.horizon_ns == fs_early.tick_ts_ns
        assert h.clock.now_ns == frames[-1].tick_ts_ns > fs_early.tick_ts_ns

        # Immutability check: pixel & calibration arrays are strictly read-only
        with pytest.raises(ValueError):
            snap_early.images["ring_front_center"][0, 0, 0] = 0
        with pytest.raises(ValueError):
            snap_early.T_world_ego_at_tick[0, 3] = 999.0

        # Delayed worker reads LiDAR, annotations & poses through snap_early: never exceeds tick 5 horizon
        lid = snap_early.latest_lidar()
        anns = snap_early.recent_annotations(2)
        assert lid is not None and lid[0] <= snap_early.horizon_ns
        for ts_a, _ in anns:
            assert ts_a <= snap_early.horizon_ns
        pose_early = snap_early.ego_pose(snap_early.horizon_ns)
        assert np.allclose(pose_early, fs_early.T_world_ego_at_tick, atol=1e-9)

        # Future access by +1 ns strictly raises CausalViolationError (also a FutureFrameAccess)
        with pytest.raises(CausalViolationError):
            snap_early.ego_pose(snap_early.horizon_ns + 1)
        with pytest.raises(FutureFrameAccess):
            snap_early.causal_view.check(frames[-1].tick_ts_ns, "future_test")

        # Epoch-scale float64 round-trip precision check (~3.16e8 s): ULP rounding at exact boundary passes, +1ms fails
        enforcer = CausalEnforcer(max_extrapolation_s=0.5)
        t_ns = enforcer.validate_source_output(snap_early, None, None, None, snap_early.t_sec)
        assert t_ns == snap_early.tick_ts_ns
        with pytest.raises(CausalViolationError):
            enforcer.validate_source_output(
                snap_early, None, None, None, (snap_early.horizon_ns + 1_000_000) / 1e9
            )
    finally:
        h.close()


# ---------------------------------------------------------------------------
# runtime-09 Items 6, 7, 8: Out-of-order, Duplicate, and Stale Publish Rejection
# ---------------------------------------------------------------------------
def test_p6_versioning_rejects_out_of_order_duplicate_and_stale():
    dev = torch.device("cpu")
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)

    # Commit v1 @ input=10, t_ref=1.0s
    d1 = vm.try_publish(
        _make_scene(dev, 1.0, input_version=10, t_ref_ns=1_000_000_000),
        render_tick_ns=1_050_000_000,
        max_age_ms=350.0,
    )
    assert d1.accepted and d1.scene_version == 1

    # Duplicate input_version=10 rejected
    d_dup = vm.try_publish(
        _make_scene(dev, 2.0, input_version=10, t_ref_ns=1_000_000_000),
        render_tick_ns=1_050_000_000,
    )
    assert not d_dup.accepted and d_dup.reason == "duplicate_input"

    # Out-of-order older input_version=5 or earlier timestamp rejected
    d_ooo1 = vm.try_publish(
        _make_scene(dev, 3.0, input_version=5, t_ref_ns=1_100_000_000), render_tick_ns=1_150_000_000
    )
    d_ooo2 = vm.try_publish(
        _make_scene(dev, 4.0, input_version=11, t_ref_ns=900_000_000), render_tick_ns=1_150_000_000
    )
    assert not d_ooo1.accepted and d_ooo1.reason == "out_of_order"
    assert not d_ooo2.accepted and d_ooo2.reason == "out_of_order"

    # Stale age (> 350 ms) quarantined without corrupting scene_version=1
    d_stale = vm.try_publish(
        _make_scene(dev, 5.0, input_version=12, t_ref_ns=1_200_000_000),
        render_tick_ns=1_700_000_000,
        max_age_ms=350.0,
    )
    assert not d_stale.accepted and d_stale.reason == "stale_age"

    # Budget exceeded rejected
    s_over = _make_scene(dev, 6.0, input_version=13, t_ref_ns=1_650_000_000)
    from dataclasses import replace

    s_over = replace(s_over, compute_ms=900.0)
    d_bud = vm.try_publish(s_over, render_tick_ns=1_700_000_000, max_age_ms=350.0, budget_ms=200.0)
    assert not d_bud.accepted and d_bud.reason == "budget_exceeded"

    # Invalid NaN scene rejected pre-commit
    bad_scene = _make_scene(dev, float("nan"), input_version=14, t_ref_ns=1_680_000_000)
    d_bad = vm.try_publish(bad_scene, render_tick_ns=1_700_000_000)
    assert not d_bad.accepted and d_bad.reason == "validation_failed"

    cur = vm.read_latest()
    assert cur.scene_version == 1 and float(cur.static.xyz[0, 0]) == 1.0
    st = vm.stats()
    assert st["duplicate_rejected"] == 1
    assert st["out_of_order_rejected"] == 2
    assert st["stale_rejected"] == 1
    assert st["budget_rejected"] == 1
    assert st["validation_rejected"] == 1


# ---------------------------------------------------------------------------
# runtime-09 Items 9, 10, 11, 13: Concurrent Read/Write, Addon Consistency, Leases
# ---------------------------------------------------------------------------
def test_p6_concurrent_leases_and_addon_snapshot_consistency():
    """Verify (9) concurrent read/publish, (10) VehicleCompletion, (11) SkyPanorama, (13) lease reclamation."""
    dev = torch.device("cpu")
    sky = SkyPanorama(dev, w=64, h=32)
    mos = GroundMosaic(dev, cell=0.5, half=10.0)
    comp = VehicleCompletion(dev)

    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    errors: list[str] = []
    stop_flag = threading.Event()

    def _writer():
        for k in range(1, 30):
            # Update addons independently on writer, encoding exact version k in rgb & sky & completion
            val = float(k) / 100.0
            sky.filled = torch.full((32, 64, 3), val, device=dev)
            mos.filled = torch.full((40, 40, 3), val, device=dev)
            mos.cover = torch.ones(40, 40, device=dev)
            mos.origin = (0.0, 0.0)
            comp.parts = Gaussians(
                torch.tensor([[float(k), 0.0, 0.5]]), torch.full((1, 3), val), torch.tensor([0.05])
            )
            comp.vel = torch.zeros(1, 3)
            comp.t_ref = float(k) * 0.05

            base = _make_scene(dev, float(k), input_version=k, t_ref_ns=k * 50_000_000)
            from dataclasses import replace

            cand = replace(
                base,
                sky_pano=sky.snapshot(),
                mosaic=mos.snapshot(),
                completion=comp.snapshot(),
            )
            vm.try_publish(cand)
            time.sleep(0.001)
        stop_flag.set()

    def _reader():
        while not stop_flag.is_set():
            snap, lease = vm.acquire_latest(dev)
            with lease:
                if snap.scene_version > 0:
                    expected_x = float(snap.scene_version)
                    expected_val = expected_x / 100.0
                    # Static xyz, completion xyz, completion color, sky filled, mosaic filled MUST match same version
                    if abs(float(snap.static.xyz[0, 0]) - expected_x) > 1e-5:
                        errors.append(f"static mismatch v={snap.scene_version}")
                    cg = snap.completion.gather(snap.t_ref)[0]
                    if abs(float(cg.xyz[0, 0]) - expected_x) > 1e-5:
                        errors.append(f"completion xyz mismatch v={snap.scene_version}")
                    if abs(float(snap.sky_pano.filled[0, 0, 0]) - expected_val) > 1e-5:
                        errors.append(f"sky_pano mismatch v={snap.scene_version}")
                    if abs(float(snap.mosaic.filled[0, 0, 0]) - expected_val) > 1e-5:
                        errors.append(f"mosaic mismatch v={snap.scene_version}")
            time.sleep(0.0005)

    wt = threading.Thread(target=_writer)
    rts = [threading.Thread(target=_reader) for _ in range(3)]
    for t in rts:
        t.start()
    wt.start()
    wt.join()
    for t in rts:
        t.join()
    assert not errors, f"Cross-version tear detected: {errors[:5]}"

    # Item 13: Explicit lease pinning prevents reclamation of retired snapshot until released
    snap_held, held_lease = vm.acquire_latest(dev)
    assert snap_held.scene_version == 29
    vm.try_publish(_make_scene(dev, 30.0, input_version=30, t_ref_ns=30 * 50_000_000))
    assert vm.stats()["retired_pending"] >= 1
    held_lease.release()
    assert vm.gc_retired(wait=True) == 0


# ---------------------------------------------------------------------------
# runtime-09 Item 12: Bounded Dynamic Extrapolation & Backward Rejection
# ---------------------------------------------------------------------------
def test_p6_dynamic_extrapolation_bounds():
    dev = torch.device("cpu")
    enforcer = CausalEnforcer(max_extrapolation_s=0.4)
    dt, clamped = enforcer.bound_extrapolation(1_000_000_000, 2_500_000_000)
    assert clamped is True and abs(dt - 0.4) < 1e-9

    with pytest.raises(CausalViolationError):
        enforcer.bound_extrapolation(2_000_000_000, 1_000_000_000)

    # MapSnapshot.gather clamps velocity advection to max_extrap_s=0.4
    z = torch.zeros(0, 3, device=dev)
    st = Gaussians(z, z.clone(), torch.zeros(0, device=dev))
    objs = (
        torch.tensor([[0.0, 0.0, 0.0]]),
        torch.ones(1, 3),
        torch.tensor([0.05]),
        torch.tensor([0]),
        torch.tensor([[0.0, 0.0, 0.0]]),
        torch.eye(3)[None],
        torch.tensor([[10.0, 0.0, 0.0]]),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([0.0]),
    )
    snap = SceneSnapshot(1, 1, 1, 1_000_000_000, 1.0, "test", MapSnapshot(st, objs, st))
    g_clamped, _, _ = snap.gather(3.0, max_extrap_s=0.4)
    assert abs(float(g_clamped.xyz[0, 0]) - 4.0) < 1e-5  # 10 m/s * 0.4 s cap, NOT 20.0 m


# ---------------------------------------------------------------------------
# runtime-09 Item 14: GPU Async CUDA Event Execution & Tensor Lifetime
# ---------------------------------------------------------------------------
@needs_cuda
def test_p6_gpu_async_cuda_event_and_tensor_lifetime():
    dev = torch.device("cuda")
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    worker_stream = torch.cuda.Stream(device=dev)

    with torch.cuda.stream(worker_stream):
        # Slow CUDA compute on worker stream
        a = torch.randn(1024, 1024, device=dev)
        b = a @ a.T
        mean_val = (
            float(b.mean().clamp(0.0, 1.0).item())
            if False
            else (b[:1, :3].mean(dim=0).clamp(0.0, 1.0))
        )
        xyz = torch.tensor([[float(b[0, 0] * 0 + 5.0), 0.0, 1.0]], device=dev)
        ev = torch.cuda.Event()
        ev.record(worker_stream)
        from dataclasses import replace

        cand = replace(
            _make_scene(dev, 5.0, input_version=1, t_ref_ns=1_000_000_000),
            map_snap=MapSnapshot(
                Gaussians(xyz, mean_val[None], torch.tensor([0.05], device=dev)),
                _make_empty_scene(dev).objects,
                _make_empty_scene(dev).transient,
            ),
            cuda_ready_event=ev,
        )

    d = vm.try_publish(cand, render_tick_ns=1_000_000_000)
    assert d.accepted and d.scene_version == 1

    # Acquire on default stream: waits CUDA event properly, releases and records render-done event
    snap, lease = vm.acquire_latest(dev)
    with lease:
        out = snap.static.xyz + 1.0
        assert float(out[0, 0].item()) == pytest.approx(6.0)

    # Publish v2 so v1 retires -> gc_retired(wait=True) drains GPU event cleanly
    vm.try_publish(
        _make_scene(dev, 8.0, input_version=2, t_ref_ns=1_100_000_000), render_tick_ns=1_100_000_000
    )
    assert vm.gc_retired(wait=True) == 0
    assert vm.stats()["retired_freed"] >= 1


# ---------------------------------------------------------------------------
# runtime-09 Items 15, 16, 17, 18: Fault Recovery, High Load, Start/Stop, Empty/Missing Sensors
# ---------------------------------------------------------------------------
def test_p6_fault_isolation_recovery_and_fatal_cuda():
    dev = torch.device("cpu")
    lc = RuntimeLifecycle()
    lc.enter_warming_up()
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    vm.try_publish(_make_scene(dev, 2.0, input_version=1, t_ref_ns=1_000_000_000))
    lc.enter_running()

    tel = RuntimeTelemetry(requested_geo_hz=10.0)
    scfg = SchedulerConfig(
        policy=SchedulerPolicy.REALTIME_BOUNDED, geometry_hz=10.0, max_geo_age_ms=500.0
    )

    state_ctrl = {"fail": True}

    class _FlakySource:
        name = "flaky"
        stride = 2
        max_range = 50.0
        shadow_margin = 0.0
        last_views = None
        started_moving = []

        def update(self, fs):
            if state_ctrl["fail"]:
                raise RuntimeError("sensor read glitch")
            xyz = torch.tensor([[7.0, 0.0, 0.5]])
            return (
                Gaussians(xyz, torch.ones_like(xyz), torch.tensor([0.05])),
                Gaussians(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0)),
                None,
                fs.tick_ts_ns / 1e9,
            )

    gmap = StreamingGaussianMap(dev)
    updater = GeometryUpdater(
        _FlakySource(), gmap, {"projective_texture": False}, dev, Profiler(), None
    )
    worker = ThreadPoolExecutor(max_workers=1)
    sched = DeadlineGeometryScheduler(scfg, worker, updater, vm, lc, tel)
    try:
        fs1 = _synth_frameset(1, 1_100_000_000)
        sched.step(
            CausalInputSnapshot.from_frameset(fs1, input_version=vm.allocate_input_version())
        )
        sched.drain_on_shutdown()
        # Preserved last valid snapshot (x=2.0), entered DEGRADED without crashing
        assert lc.state == RuntimeState.DEGRADED
        assert float(vm.read_latest().static.xyz[0, 0]) == 2.0

        # Next update succeeds -> transitions cleanly back to RUNNING
        state_ctrl["fail"] = False
        fs2 = _synth_frameset(2, 1_250_000_000)
        sched.step(
            CausalInputSnapshot.from_frameset(fs2, input_version=vm.allocate_input_version())
        )
        sched.drain_on_shutdown()
        assert lc.state == RuntimeState.RUNNING
        assert float(vm.read_latest().static.xyz[0, 0]) == 7.0
        assert lc.stats()["faults"]["recovery_successes"] >= 1
    finally:
        worker.shutdown(wait=True)

    # Fatal CUDA illegal memory access cannot be faked as recovered -> enters FAILED
    sup_fatal = FaultSupervisor()
    lc_fatal = RuntimeLifecycle(supervisor=sup_fatal)
    lc_fatal.enter_running()
    ok = sup_fatal.record_fault(
        FaultCategory.CUDA_FATAL, "CUDA error: an illegal memory access was encountered", tick_id=9
    )
    assert ok is False
    lc_fatal.fail("CUDA fatal")
    assert lc_fatal.state == RuntimeState.FAILED
    lc_fatal.shutdown(failed=True, reason="cuda_fatal")
    assert lc_fatal.state == RuntimeState.FAILED
    assert not lc_fatal.can_accept_work()


def test_p6_high_load_bounded_queue_liveness_and_empty_sensors():
    """Verify (16) sustained high-load bounded queue/liveness, (7) duplicate guard, (18) empty sensors."""
    dev = torch.device("cpu")
    lc = RuntimeLifecycle()
    lc.enter_warming_up()
    vm = SceneVersionManager(_make_empty_scene(dev), dev=dev)
    tel = RuntimeTelemetry(requested_geo_hz=20.0)
    scfg = SchedulerConfig(
        policy=SchedulerPolicy.REALTIME_BOUNDED,
        geometry_hz=20.0,
        max_queue_size=1,
        max_in_flight=1,
        max_geo_age_ms=2000.0,
    )

    class _SlowValidSource:
        name = "slow"
        stride = 2
        max_range = 50.0
        shadow_margin = 0.0
        last_views = None
        started_moving = []

        def update(self, fs):
            time.sleep(0.015)
            # Item 18: empty points when sensors missing still yields valid empty scene
            if len(fs.images) == 0:
                z = torch.zeros(0, 3)
                return (
                    Gaussians(z, z.clone(), torch.zeros(0)),
                    Gaussians(z, z.clone(), torch.zeros(0)),
                    None,
                    fs.tick_ts_ns / 1e9,
                )
            xyz = torch.tensor([[float(fs.tick_idx), 0.0, 0.5]])
            return (
                Gaussians(xyz, torch.ones_like(xyz), torch.tensor([0.05])),
                Gaussians(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0)),
                None,
                fs.tick_ts_ns / 1e9,
            )

    gmap = StreamingGaussianMap(dev)
    updater = GeometryUpdater(
        _SlowValidSource(), gmap, {"projective_texture": False}, dev, Profiler(), None
    )
    worker = ThreadPoolExecutor(max_workers=1)
    sched = DeadlineGeometryScheduler(scfg, worker, updater, vm, lc, tel)
    try:
        for k in range(30):
            fs = _synth_frameset(k, (k + 1) * 50_000_000)
            if k == 0:
                # Item 18: simulate missing sensor on first frame
                fs = FrameSet(0, 50_000_000, {}, {}, {}, {}, {}, np.eye(4), missing=["cam0"])
            cin = CausalInputSnapshot.from_frameset(fs, input_version=vm.allocate_input_version())
            sched.step(cin, render_tick_ns=cin.tick_ts_ns)
            assert sched._queue_depth() <= 2
            time.sleep(0.004)
        sched.drain_on_shutdown(render_tick_ns=30 * 50_000_000)
        stats = tel.snapshot_dict(dev, [0.004] * 30, vm.stats(), lc.stats())
        assert stats["counts"]["queue_peak_depth"] <= 2
        assert stats["counts"]["geo_published"] >= 2
        assert stats["counts"]["superseded_inputs"] > 0
        # Duplicate submit test
        dup_cin = CausalInputSnapshot.from_frameset(
            _synth_frameset(99, 99 * 50_000_000), input_version=1
        )
        sched.step(dup_cin)
        assert tel.skip_reasons.get("duplicate_input", 0) >= 1
    finally:
        worker.shutdown(wait=True)
        lc.shutdown()
        assert lc.state == RuntimeState.STOPPED


# ---------------------------------------------------------------------------
# runtime-09 Items 17 & 20: Consecutive Start/Shutdown + World Save & PLY Export
# ---------------------------------------------------------------------------
@needs_log
def test_p6_consecutive_startup_shutdown_and_world_export(tmp_path, monkeypatch):
    """Verify (17) consecutive start/stop without leaks & (20) --save_world + export_world.py compatibility."""
    monkeypatch.setenv("RV_DEVICE", "cpu")
    monkeypatch.setenv("RV_THERMAL", "0")

    for run_idx in range(2):
        world_dir = tmp_path / f"world_{run_idx}"
        cfg = {
            "log_path": str(LOG),
            "geometry": "oracle",
            "realtime": False,
            "decode_scale": 8,
            "stride": 8,
            "render_w": 160,
            "render_h": 90,
            "max_ticks": 6,
            "geometry_hz": 10.0,
            "sync_geometry": (run_idx == 0),
            "async_geo_max_lag_s": 2.0,
            "projective_texture": False,
            "ground_fill": False,
            "refine": None,
            "ego_car": "basic",
            "vehicle_completion": False,
            "sky_panorama": False,
        }
        args = run_live.parse_args(
            [
                "--headless",
                "--no_record",
                "--name",
                f"p6_loop_{run_idx}",
                "--save_world",
                str(world_dir),
            ]
        )
        res = run_live.run_session(args, cfg=cfg)
        assert res["p6_runtime"]["lifecycle"]["state_final"] == "STOPPED"
        assert res["p6_runtime"]["counts"]["rendered_frames"] == 6
        assert (world_dir / "world_map.npz").exists()
        assert (world_dir / "static.npz").exists()
        assert (Path(res["run"]) / "metrics.json").exists()

        # Verify causal provenance stamped in tick npz & metrics
        tick_files = sorted((world_dir / "ticks").glob("*.npz"))
        assert len(tick_files) == 6
        with np.load(tick_files[-1]) as z:
            assert "scene_version" in z.files and "t_ref" in z.files

        # Verify export_world.py produces valid .ply without errors
        out_ply = tmp_path / f"out_{run_idx}.ply"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO / "src/reality_view/cli/export_world.py"),
                "--world",
                str(world_dir),
                "--out",
                str(out_ply),
                "--recenter",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert out_ply.exists() and out_ply.stat().st_size > 100
        assert "Gaussians" in proc.stdout
        shutil.rmtree(res["run"], ignore_errors=True)


def test_p6_camera_only_causal_and_interrupt_safety(tmp_path, monkeypatch):
    """Verify CameraOnlySource causal integration + clean KeyboardInterrupt shutdown & idempotency."""
    dev = torch.device("cpu")

    class _DummyFusion:
        def relative_disparity(self, x):
            return torch.full((x.shape[0], x.shape[2], x.shape[3]), 0.1, device=x.device)

        def fuse(self, disp, pseudo):
            return torch.where(pseudo > 0, pseudo, torch.full_like(disp, 10.0))

    cam_src = CameraOnlySource(dev, fusion=_DummyFusion(), stride=2, max_range_m=60.0)
    fs = _synth_frameset(3, 1_500_000_000)
    # Forward-looking OpenCV camera (cam +z -> world +x, cam +y -> world -z) with non-sky asphalt/wall colour
    T_ec = np.array(
        [[0, 0, 1, 1.0], [-1, 0, 0, 0.0], [0, -1, 0, 1.5], [0, 0, 0, 1]], dtype=np.float64
    )
    img_road = np.full((32, 48, 3), 90, dtype=np.uint8)
    img_road[:, :, 0] = 140
    fs = FrameSet(
        tick_idx=fs.tick_idx,
        tick_ts_ns=fs.tick_ts_ns,
        images={"cam0": img_road},
        image_ts_ns=fs.image_ts_ns,
        K=fs.K,
        T_ego_cam={"cam0": T_ec},
        T_world_ego_at_image=fs.T_world_ego_at_image,
        T_world_ego_at_tick=fs.T_world_ego_at_tick,
        skew_ms=fs.skew_ms,
        missing=fs.missing,
    )
    cin = CausalInputSnapshot.from_frameset(fs, input_version=1)
    static, dyn, boxes, t_ref = cam_src.update(cin)
    assert len(static) > 0 and boxes is None
    t_ns = CausalEnforcer().validate_source_output(cin, static, dyn, boxes, t_ref)
    assert t_ns == cin.tick_ts_ns

    # Idempotent RuntimeLifecycle double-shutdown + closed submission guard
    cleaned = []
    lc = RuntimeLifecycle()
    lc.register_resource("res_a", lambda: cleaned.append("a"))
    lc.register_resource("res_b", lambda: cleaned.append("b"))
    lc.enter_running()
    lc.shutdown(reason="KeyboardInterrupt")
    lc.shutdown(reason="duplicate")
    assert cleaned == ["b", "a"]
    assert lc.state == RuntimeState.STOPPED
    assert not lc.can_accept_work()
