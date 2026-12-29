"""runtime reliability-00 Residual Closure Test Suite (runtime reliability-00A through runtime reliability-00G).

Covers:
  - runtime reliability-00A: Single-writer enforcement, interleaved transaction conflict, archive commit failure rollback
  - runtime reliability-00B: Complete transaction separation from SceneSnapshot, zero closure/checkpoint retention
  - runtime reliability-00C: Monotonic deadline/budget checking independent of poll cadence (geo/queue/e2e/warmup)
  - runtime reliability-00D: Real OS subprocess bounded exit on permanently blocked worker, broken VideoWriter, supervision
  - runtime reliability-00E: Retired snapshot pool backpressure, immediate current CUDA event clear, lossless disk spill vs lossy stats
  - runtime reliability-00F: Exact RuntimeTelemetry conservation equations across all termination modes
  - runtime reliability-00G: Causal/CoW immutability re-audit across sources, boxes, and streaming map
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import time
import weakref
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kineticworld.rendering.composition.ground_mosaic import GroundMosaic
from kineticworld.rendering.composition.projective_texture import TextureMemory
from kineticworld.rendering.composition.sky_panorama import SkyPanorama
from kineticworld.rendering.composition.vehicle_completion import VehicleCompletion
from kineticworld.data.harness import FrameSet
from kineticworld.data.harness import ReplayHarness
from kineticworld.runtime.pipeline import (
    CausalEnforcer,
    CausalInputSnapshot,
    DeadlineGeometryScheduler,
    GeometryUpdater,
    MapTransaction,
    RuntimeLifecycle,
    RuntimeState,
    RuntimeTelemetry,
    SceneAddons,
    SceneSnapshot,
    SceneVersionManager,
    SchedulerConfig,
    SchedulerPolicy,
    TransactionConflictError,
    TransactionError,
    TransactionState,
)
from kineticworld.runtime.system.profiler import Profiler
from kineticworld.runtime.system.worker import BoundedDaemonExecutor
from kineticworld.runtime.system.worker import run_supervised_subprocess
from kineticworld.reconstruction.gaussian.oracle_boxes import Boxes
from kineticworld.mapping.stream_map import Gaussians
from kineticworld.mapping.stream_map import ObjectMemory
from kineticworld.mapping.stream_map import StreamingGaussianMap

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG = Path(os.environ.get("RV_TEST_LOG", ""))


def _synth_fs(tick_idx: int, ts_ns: int, cam: str = "cam0") -> FrameSet:
    img = np.full((32, 32, 3), 100, dtype=np.uint8)
    K = np.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    I4 = np.eye(4, dtype=np.float64)
    return FrameSet(
        tick_idx=tick_idx,
        tick_ts_ns=ts_ns,
        images={cam: img},
        image_ts_ns={cam: ts_ns - 2_000_000},
        K={cam: K},
        T_ego_cam={cam: I4.copy()},
        T_world_ego_at_image={cam: I4.copy()},
        T_world_ego_at_tick=I4.copy(),
        skew_ms={cam: 2.0},
    )


class _CountingSource:
    name = "counting_src"
    stride = 2
    max_range = 40.0
    shadow_margin = 0.0
    last_views = None
    started_moving = []
    vehicle_boxes = None
    vehicle_boxes_t = None

    def __init__(self, dev: torch.device, empty_after: int = 999999):
        self.dev = dev
        self.counter = 0
        self.empty_after = empty_after

    def checkpoint(self):
        return (self.counter,)

    def restore(self, ckpt):
        (self.counter,) = ckpt

    def update(self, fs):
        self.counter += 1
        if self.counter > self.empty_after:
            return None
        xyz = torch.tensor([[float(self.counter), 1.0, 0.2]], device=self.dev)
        rgb = torch.full((1, 3), 0.5, device=self.dev)
        rad = torch.tensor([0.08], device=self.dev)
        empty = Gaussians(
            torch.zeros(0, 3, device=self.dev),
            torch.zeros(0, 3, device=self.dev),
            torch.zeros(0, device=self.dev),
        )
        return Gaussians(xyz, rgb, rad), empty, None, fs.tick_ts_ns / 1e9


# ---------------------------------------------------------------------------
# runtime reliability-00A: Single-Writer Enforcement & Atomic Commit / Rollback State Machine
# ---------------------------------------------------------------------------


def test_p7_00a_single_writer_clamp_interleave_and_archive_commit_failure(tmp_path):
    dev = torch.device("cpu")
    scfg = SchedulerConfig.from_cfg(
        {"geo_max_in_flight": 4, "sync_geometry": False, "geometry_hz": 10.0}
    )
    assert scfg.requested_max_in_flight == 4
    assert scfg.max_in_flight == 1

    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_range_m=20.0)
    gmap.insert_static(
        Gaussians(torch.tensor([[0.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.1])), 0.9
    )
    src = _CountingSource(dev)
    addons = SceneAddons(
        sky_pano=SkyPanorama(dev, w=16, h=4),
        mosaic=GroundMosaic(dev, cell=0.5, half=2.0),
        completion=VehicleCompletion(dev),
        tex_memory=TextureMemory(n_slots=2),
    )
    updater = GeometryUpdater(
        src, gmap, {"projective_texture": False}, dev, Profiler(), None, addons=addons
    )

    # First deferred transaction leaves open txn for input_version=1
    cin1 = CausalInputSnapshot.from_frameset(_synth_fs(0, 1_000_000_000), input_version=1)
    snap1, _, _, _, _ = updater.run(cin1, deferred_commit=True)
    assert updater.has_open_txn()

    # Starting a second transaction before first finishes must raise TransactionConflictError!
    cin2 = CausalInputSnapshot.from_frameset(_synth_fs(1, 1_100_000_000), input_version=2)
    with pytest.raises(TransactionConflictError, match="Single-writer"):
        updater.run(cin2, deferred_commit=True)
    assert len(gmap.static) == 2

    # Rollback input 1 restores exact initial state
    assert updater.finalize_txn_for_input(1, accepted=False)
    assert not updater.has_open_txn()
    assert len(gmap.static) == 1
    assert src.counter == 0

    # State machine illegal transition guards
    rolled = []
    txn = MapTransaction(99, 0, rollback_fn=lambda: rolled.append(1), commit_fn=lambda: None)
    assert txn.rollback() is True
    assert txn.rollback() is False
    with pytest.raises(TransactionError):
        txn.commit()

    # Archive commit failure during try_publish pre_commit_fn rolls back cleanly and refuses publish!
    gmap.enable_archive(
        max_queue=4, max_chunks=8, archive_policy="lossless", spill_dir=str(tmp_path / "spill")
    )
    init_scene = SceneSnapshot(0, 0, -1, 0, 0.0, src.name, gmap.snapshot())
    vm = SceneVersionManager(init_scene, dev=dev)
    cin3 = CausalInputSnapshot.from_frameset(_synth_fs(2, 1_200_000_000), input_version=3)
    snap3, _, _, _, _ = updater.run(cin3, deferred_commit=True)
    assert len(gmap.static) == 2

    # Inject archive failure at commit boundary (post-source, pre-atomic swap)
    gmap._archive_staging.append((torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1)))

    def _boom_archive(_item):
        raise RuntimeError("injected archive commit failure")

    gmap._enqueue_archive_item = _boom_archive
    dec = vm.try_publish(
        snap3,
        render_tick_ns=1_200_000_000,
        max_horizon_ns=cin3.horizon_ns,
        pre_commit_fn=lambda: updater.finalize_txn_for_input(snap3.input_version, accepted=True),
    )
    assert not dec.accepted
    assert dec.reason == "commit_failed"
    assert vm.read_latest().scene_version == 0
    # Rollback ran inside MapTransaction.commit() exception handler!
    assert len(gmap.static) == 1
    assert src.counter == 0
    gmap.close_archive()


# ---------------------------------------------------------------------------
# runtime reliability-00B: Zero Transaction Closure or Checkpoint Leaks in Published Snapshots
# ---------------------------------------------------------------------------


def test_p7_00b_snapshot_separates_txn_and_reclaims_checkpoints():
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_range_m=30.0)
    src = _CountingSource(dev)
    updater = GeometryUpdater(src, gmap, {"projective_texture": False}, dev, Profiler(), None)
    vm = SceneVersionManager(SceneSnapshot(0, 0, -1, 0, 0.0, src.name, gmap.snapshot()), dev=dev)

    weak_txns = []

    def _run_step(k: int) -> None:
        cin = CausalInputSnapshot.from_frameset(
            _synth_fs(k, 1_000_000_000 + k * 50_000_000), input_version=k
        )
        snap, _, _, _, _ = updater.run(cin, deferred_commit=True)
        assert not hasattr(snap, "txn")
        txn_obj = updater._open_txns[k]
        weak_txns.append(weakref.ref(txn_obj))
        accept = (k % 3) != 0
        if accept:
            dec = vm.try_publish(
                snap,
                render_tick_ns=cin.tick_ts_ns,
                max_horizon_ns=cin.horizon_ns,
                pre_commit_fn=lambda iv=k: updater.finalize_txn_for_input(iv, accepted=True),
            )
            assert dec.accepted
        else:
            updater.finalize_txn_for_input(k, accepted=False)
        assert not updater.has_open_txn()
        # No published snapshot refers back to MapTransaction
        assert all(not isinstance(r, MapTransaction) for r in gc.get_referrers(vm.read_latest()))

    for k in range(1, 31):
        _run_step(k)

    gc.collect()
    alive = sum(1 for w in weak_txns if w() is not None)
    assert alive == 0, f"expected all completed MapTransaction objects collected, {alive} alive"


# ---------------------------------------------------------------------------
# runtime reliability-00C: Monotonic Deadline & Budget Checking Independent of Poll Cadence
# ---------------------------------------------------------------------------


def test_p7_00c_deadline_independent_of_slow_poll_and_queue_e2e_warmup_budgets():
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_range_m=30.0)
    gmap.insert_static(
        Gaussians(torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.1])), 0.9
    )
    vm = SceneVersionManager(SceneSnapshot(0, 0, -1, 0, 0.0, "src", gmap.snapshot()), dev=dev)
    lc = RuntimeLifecycle()
    tel = RuntimeTelemetry(requested_geo_hz=20.0, policy="realtime_bounded")
    lc.enter_warming_up("init")

    class _CustomUpdater:
        def __init__(self):
            self.delay_s = 0.0

        def run(self, fs: CausalInputSnapshot, deferred_commit: bool = False):
            t0 = time.perf_counter()
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            t1 = time.perf_counter()
            snap = SceneSnapshot(
                0,
                fs.input_version,
                fs.tick_id,
                fs.tick_ts_ns,
                fs.t_sec,
                "custom",
                gmap.snapshot(),
                compute_ms=(t1 - t0) * 1e3,
                worker_start_wall_s=t0,
                worker_finish_wall_s=t1,
            )
            return snap, None, fs.t_sec, None, snap.compute_ms

    upd = _CustomUpdater()
    worker = BoundedDaemonExecutor(max_workers=1, max_pending=4)
    try:
        # Infrequent poll test: task takes 40 ms (> geo_budget_ms=15ms); caller sleeps 120ms before polling!
        cfg = SchedulerConfig(
            policy=SchedulerPolicy.REALTIME_BOUNDED,
            geometry_hz=20.0,
            max_queue_size=1,
            max_in_flight=1,
            geo_budget_ms=15.0,
            queue_budget_ms=25.0,
            e2e_budget_ms=60.0,
            max_geo_age_ms=2000.0,
            wait_warmup_sync=True,
        )
        sched = DeadlineGeometryScheduler(cfg, worker, upd, vm, lc, tel)
        # Tick 0 warmup commits v1
        sched.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(0, 1_000_000_000), input_version=vm.allocate_input_version()
            )
        )
        assert vm.read_latest().scene_version == 1

        # Tick 1 takes 40ms (>15ms budget). Before next poll, task already completed! Still must reject!
        upd.delay_s = 0.04
        sched.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(1, 1_050_000_000), input_version=vm.allocate_input_version()
            )
        )
        time.sleep(0.12)  # slow poll interval; future is already done here!
        sched.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(2, 1_100_000_000), input_version=vm.allocate_input_version()
            )
        )
        sched.drain_on_shutdown()
        assert vm.stats()["budget_rejected"] >= 1
        assert tel.timeouts >= 1
        assert vm.read_latest().scene_version == 1

        # Warmup finite budget test
        vm2 = SceneVersionManager(SceneSnapshot(0, 0, -1, 0, 0.0, "src", gmap.snapshot()), dev=dev)
        lc2 = RuntimeLifecycle()
        lc2.enter_warming_up("init")
        tel2 = RuntimeTelemetry(requested_geo_hz=20.0, policy="realtime_bounded")
        cfg_w = SchedulerConfig(
            policy=SchedulerPolicy.REALTIME_BOUNDED,
            geometry_hz=20.0,
            warmup_budget_ms=20.0,
            wait_warmup_sync=False,
        )
        sched2 = DeadlineGeometryScheduler(cfg_w, worker, upd, vm2, lc2, tel2)
        upd.delay_s = 0.045
        sched2.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(0, 1_000_000_000), input_version=vm2.allocate_input_version()
            )
        )
        time.sleep(0.08)
        sched2.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(1, 1_050_000_000), input_version=vm2.allocate_input_version()
            )
        )
        sched2.drain_on_shutdown()
        assert tel2.warmup_timeouts >= 1
        assert vm2.read_latest().scene_version == 0
    finally:
        worker.shutdown(wait=True, timeout_s=2.0)


# ---------------------------------------------------------------------------
# runtime reliability-00D: Real OS Process Bounded Exit & Orphan-Free Supervision
# ---------------------------------------------------------------------------


def test_p7_00d_real_subprocess_bounded_exit_blocked_worker_and_video(tmp_path):
    # 1. Child process simulates permanently blocked worker inside run_session -> must OS-exit non-zero cleanly
    code_hung = r"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve() / 'src'))
from kineticworld.cli import capture as run_live

def hung_update(self, fs):
    time.sleep(60.0)

from kineticworld.reconstruction.gaussian.oracle import LidarOracleSource
LidarOracleSource.update = hung_update
args = run_live.parse_args(['--headless', '--no_record', '--name', 'p7_hung_test'])
cfg = {
    'log_path': sys.argv[1],
    'geometry': 'oracle',
    'realtime': False,
    'decode_scale': 8,
    'stride': 8,
    'render_w': 64,
    'render_h': 36,
    'max_ticks': 3,
    'sync_geometry': False,
    'wait_warmup_sync': False,
    'geometry_hz': 10.0,
    'geo_shutdown_wait_s': 0.3,
    'ego_car': 'basic',
    'ground_fill': False,
    'refine': None,
    'projective_texture': False,
    'vehicle_completion': False,
    'sky_panorama': False,
}
try:
    run_live.run_session(args, cfg=cfg)
except run_live._AbandonedWorkerError:
    import logging, os
    logging.shutdown()
    os._exit(1)
"""
    if not LOG.exists():
        pytest.skip("RV_TEST_LOG not set")

    t0 = time.perf_counter()
    res = subprocess.run(
        [PY, "-c", code_hung, str(LOG)], cwd=str(ROOT), capture_output=True, text=True, timeout=15
    )
    dt = time.perf_counter() - t0
    assert res.returncode != 0
    assert dt < 10.0, f"hung worker subprocess took {dt:.2f}s instead of bounded exit"

    # 2. run_supervised_subprocess kills an uncooperative sleeping OS process within timeout
    rc, _, _, timed_out = run_supervised_subprocess(
        [PY, "-c", "import time; time.sleep(30)"], timeout_s=0.4
    )
    assert timed_out is True
    assert rc != 0

    # 3. Broken VideoWriter pipe raises fault cleanly
    from kineticworld.runtime.system.video import VideoWriter

    vw = VideoWriter(str(tmp_path / "dummy.mp4"), 20.0, (64, 36))
    if vw.proc is not None:
        vw.proc.kill()
        vw.proc.wait(timeout=2.0)
        with pytest.raises(RuntimeError, match="exited unexpectedly|pipe"):
            vw.write(np.zeros((36, 64, 3), dtype=np.uint8))
        vw.release()
    else:
        vw.release()


# ---------------------------------------------------------------------------
# runtime reliability-00E: Retired Pool Backpressure, Event Cleanup & Lossless Archive Spill
# ---------------------------------------------------------------------------


def test_p7_00e_retired_backpressure_object_cap_and_lossless_spill(tmp_path):
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_range_m=30.0)
    vm = SceneVersionManager(
        SceneSnapshot(0, 0, -1, 0, 0.0, "s", gmap.snapshot()), dev=dev, max_retired=2
    )

    # Pin retired snapshots by holding leases so retired pool reaches capacity=2
    held_leases = []
    for k in (1, 2):
        snap_old, lease = vm.acquire_latest(dev)
        held_leases.append(lease)
        cand = SceneSnapshot(0, k, k, k * 100_000_000, k * 0.1, "s", gmap.snapshot())
        assert vm.try_publish(cand, render_tick_ns=k * 100_000_000).accepted

    # Now len(_retired) == 2 == max_retired; next publish must backpressure reject instead of force-freeing leases!
    cand3 = SceneSnapshot(0, 3, 3, 300_000_000, 0.3, "s", gmap.snapshot())
    dec3 = vm.try_publish(cand3, render_tick_ns=300_000_000)
    assert not dec3.accepted
    assert dec3.reason == "retired_pool_full"
    assert vm.stats()["retired_rejected"] == 1

    # Mock cuda_ready_event on current clears immediately upon acquire/stats when done
    class _DoneEvt:
        def query(self):
            return True

        def synchronize(self):
            pass

    vm._current.snapshot = replace(vm._current.snapshot, cuda_ready_event=_DoneEvt())
    assert vm.read_latest().cuda_ready_event is not None
    assert vm.stats()["pending_cuda_events"] == 0
    assert vm.read_latest().cuda_ready_event is None

    for l_ in held_leases:
        l_.release()
    assert vm.gc_retired() == 0

    # ObjectMemory point cap
    om = ObjectMemory(dev, max_points=50)
    pts = torch.rand(120, 3)
    boxes = Boxes(
        uuids=["v0"],
        deformable=torch.tensor([False]),
        c=torch.zeros(1, 3),
        R=torch.eye(3)[None],
        half=torch.ones(1, 3),
        v=torch.zeros(1, 3),
        t_ref=1.0,
    )
    obs = (
        pts,
        torch.ones(120, 3),
        torch.full((120,), 0.05),
        torch.zeros(120, dtype=torch.long),
        torch.full((120,), 1.0),
    )
    om.update(boxes, obs, 1.0)
    assert len(om) <= 50

    # Lossless disk spill retains 100% of archived chunks even above max_chunks=2; lossy counts drops explicitly
    g_lossless = StreamingGaussianMap(dev, voxel_m=0.1, max_static=10)
    g_lossless.enable_archive(
        max_queue=16, max_chunks=2, archive_policy="lossless", spill_dir=str(tmp_path / "spill")
    )
    ego0 = torch.zeros(3)
    for s in range(5):
        pts_s = torch.stack(
            [
                torch.arange(14, dtype=torch.float32) * 0.5,
                torch.full((14,), float(s) * 0.5),
                torch.zeros(14),
            ],
            1,
        )
        g_lossless.insert_static(
            Gaussians(pts_s, torch.ones(14, 3), torch.full((14,), 0.05)), float(s)
        )
        g_lossless.cull(ego0, float(s))
    arr_l = g_lossless.archive_arrays()
    st_l = g_lossless.archive_stats()
    g_lossless.close_archive()
    assert st_l["spilled_chunks"] >= 1
    assert st_l["dropped_chunks"] == 0
    assert (
        arr_l is not None and len(arr_l[0]) == 4 + 14 * 4
    )  # 70 inserted across 5 steps - 10 live = 60 archived

    g_lossy = StreamingGaussianMap(dev, voxel_m=0.1, max_static=10)
    g_lossy.enable_archive(max_queue=16, max_chunks=2, archive_policy="lossy")
    for s in range(5):
        pts_s = torch.stack(
            [
                torch.arange(14, dtype=torch.float32) * 0.5,
                torch.full((14,), float(s) * 0.5),
                torch.zeros(14),
            ],
            1,
        )
        g_lossy.insert_static(
            Gaussians(pts_s, torch.ones(14, 3), torch.full((14,), 0.05)), float(s)
        )
        g_lossy.cull(ego0, float(s))
    g_lossy.close_archive()
    st_y = g_lossy.archive_stats()
    assert st_y["dropped_chunks"] >= 1
    assert st_y["dropped_points"] >= 4
    assert st_y["drop_reason"] == "lossy_ram_cap"


# ---------------------------------------------------------------------------
# runtime reliability-00F & runtime reliability-00G: Telemetry Conservation & Strict Causal Immutability Audit
# ---------------------------------------------------------------------------


def test_p7_00f_telemetry_conservation_with_queue_discard_and_abort():
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_range_m=30.0)
    vm = SceneVersionManager(SceneSnapshot(0, 0, -1, 0, 0.0, "s", gmap.snapshot()), dev=dev)
    lc = RuntimeLifecycle()
    lc.enter_warming_up("init")
    tel = RuntimeTelemetry(requested_geo_hz=20.0, policy="realtime_bounded")
    gate = threading.Event()

    class _MixedUpdater:
        def run(self, fs: CausalInputSnapshot, deferred_commit: bool = False):
            if fs.tick_id == 1:
                gate.wait(timeout=5.0)
            snap = SceneSnapshot(
                0,
                fs.input_version,
                fs.tick_id,
                fs.tick_ts_ns,
                fs.t_sec,
                "s",
                gmap.snapshot(),
                compute_ms=1.0,
            )
            return snap, None, fs.t_sec, None, 1.0

    worker = BoundedDaemonExecutor(max_workers=1, max_pending=4)
    try:
        cfg = SchedulerConfig(
            policy=SchedulerPolicy.REALTIME_BOUNDED,
            geometry_hz=20.0,
            max_queue_size=1,
            max_in_flight=1,
            max_geo_age_ms=2000.0,
            wait_warmup_sync=True,
            shutdown_wait_s=0.15,
        )
        sched = DeadlineGeometryScheduler(cfg, worker, _MixedUpdater(), vm, lc, tel)
        # Warmup tick 0 succeeds
        sched.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(0, 1_000_000_000), input_version=vm.allocate_input_version()
            )
        )
        # Tick 1 blocks until released after drain timeout; ticks 2 and 3 queue/discard unsubmitted items!
        sched.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(1, 1_050_000_000), input_version=vm.allocate_input_version()
            )
        )
        sched.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(2, 1_100_000_000), input_version=vm.allocate_input_version()
            )
        )
        sched.step(
            CausalInputSnapshot.from_frameset(
                _synth_fs(3, 1_150_000_000), input_version=vm.allocate_input_version()
            )
        )
        sched.drain_on_shutdown()
        gate.set()

        snap_d = tel.snapshot_dict(dev, [0.05] * 4, vm.stats(), lc.stats())
        c = snap_d["counts"]
        assert c["conservation_ok"] is True
        assert (
            c["geo_queue_discarded"] >= 2
        )  # queued tick 2 overwritten + tick 3 discarded on drain, NOT geo_cancelled!
        assert c["geo_cancelled"] == 0
        assert c["geo_abandoned"] == 1
        assert (
            c["geo_submitted"]
            == c["geo_executed"] + c["geo_failed"] + c["geo_cancelled"] + c["geo_abandoned"]
        )
        assert c["geo_executed"] == c["geo_published"] + c["geo_rejected"] + c["geo_empty"]
    finally:
        gate.set()
        worker.shutdown(wait=True, timeout_s=2.0)


def test_p7_00g_causal_snapshot_and_map_cow_isolation():
    fs = _synth_fs(0, 1_000_000_000)
    cin = CausalInputSnapshot.from_frameset(fs, input_version=1)
    # Mutating original caller array must NOT mutate snapshot or underlying data view
    fs.images["cam0"][:] = 0
    assert int(cin.images["cam0"][0, 0, 0]) == 100
    assert not cin.images["cam0"].flags.writeable
    with pytest.raises((ValueError, TypeError)):
        cin.images["cam0"][0, 0, 0] = 12
    # Zero-copy tensor preservation on map CoW checkpoint vs carve/insert mutation
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.2, max_range_m=30.0)
    gmap.insert_static(
        Gaussians(torch.tensor([[1.0, 2.0, 0.5]]), torch.ones(1, 3), torch.tensor([0.05])), 1.0
    )
    snap0 = gmap.snapshot()
    orig_xyz = snap0.static.xyz.clone()
    gmap.carve(lambda xyz: xyz[:, 0] > 0.0)
    assert len(gmap.static) == 0
    assert torch.equal(snap0.static.xyz, orig_xyz)


def test_p7_optimization_numerical_parity():
    """Verify runtime reliability vectorized/fused GPU optimizations match reference math strictly."""
    from kineticworld.rendering.composition.fill import contact_shadows
    from kineticworld.reconstruction.depth.mono_fusion import MonoDepthFusion

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 1. Boxes.label_zones exact equality vs 3x Boxes.label calls
    boxes = Boxes(
        uuids=["a", "b"],
        deformable=torch.tensor([False, True], device=dev),
        c=torch.tensor([[5.0, 1.0, 0.5], [12.0, -2.0, 0.6]], device=dev),
        R=torch.eye(3, device=dev).repeat(2, 1, 1),
        half=torch.tensor([[2.2, 1.0, 0.8], [1.8, 0.9, 0.7]], device=dev),
        v=torch.tensor([[3.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=dev),
        t_ref=1.0,
    )
    pts = torch.rand(5000, 3, device=dev) * torch.tensor(
        [20.0, 12.0, 3.0], device=dev
    ) - torch.tensor([2.0, 6.0, 1.0], device=dev)
    t_abs = torch.full((5000,), 1.05, device=dev)
    sh_m = torch.full((5000,), 0.6, device=dev)
    so_m = torch.full((5000,), 1.2, device=dev)

    b_ref = boxes.label(pts, t_abs)
    sh_ref = boxes.label(pts, t_abs, margin=sh_m, ground=True) >= 0
    so_ref = boxes.label(pts, t_abs, margin=so_m, ground=True) >= 0
    b_opt, sh_opt, so_opt = boxes.label_zones(
        pts, t_abs, body_margin=0.15, shadow_margin=sh_m, soft_margin=so_m
    )
    assert torch.equal(b_ref, b_opt)
    assert torch.equal(sh_ref, sh_opt)
    assert torch.equal(so_ref, so_opt)

    # 2. SkyPanorama return_both vs dual render calls
    sky = SkyPanorama(dev, w=64, h=16)
    sky.filled = torch.rand(16, 64, 3, device=dev)
    K = torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 16.0], [0.0, 0.0, 1.0]], device=dev)
    Twc = np.eye(4, dtype=np.float32)
    fb = torch.full((32, 64, 3), 0.3, device=dev)
    b1 = sky.render(K, Twc, 32, 64, fb, force=False)
    b2 = sky.render(K, Twc, 32, 64, fb, force=True)
    b_pair1, b_pair2 = sky.render(K, Twc, 32, 64, fb, return_both=True)
    assert (b1 - b_pair1).abs().max().item() < 1e-6
    assert (b2 - b_pair2).abs().max().item() < 1e-6

    # 3. MonoDepthFusion.fuse batched IRLS preserves under-threshold zeroing & accuracy
    disp = torch.rand(3, 64, 64, device=dev) * 2.0 + 0.2
    gt_z = 1.0 / (0.15 * disp + 0.05)
    lid = torch.where(torch.rand(3, 64, 64, device=dev) > 0.7, gt_z, torch.zeros_like(gt_z))
    lid[1] = 0.0  # < 200 valid lidar pts -> zeroed out cleanly without CPU sync
    fused = MonoDepthFusion.fuse(disp, lid)
    assert float(fused[1].abs().max()) == 0.0
    rel_err = ((fused[0] - gt_z[0]).abs() / gt_z[0]).median().item()
    assert rel_err < 1e-2

    # 4. contact_shadows matches per-box range cleanly
    depth_cs = torch.full((32, 64), 6.0, device=dev)
    cs = contact_shadows(
        depth_cs, K, torch.eye(4, device=dev), 0.0, {"c": boxes.c, "R": boxes.R, "half": boxes.half}
    )
    assert cs.shape == (32, 64)
    assert float(cs.min()) >= 0.0 and float(cs.max()) <= 1.0
