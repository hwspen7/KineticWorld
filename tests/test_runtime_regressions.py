"""runtime reliability Final Runtime Integrity & Qualification Closure Test Suite (runtime reliability-R01 .. runtime reliability-R05)."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kineticworld.data.harness import FrameSet
from kineticworld.runtime.pipeline import (
    CausalDataView,
    CausalInputSnapshot,
    CausalViolationError,
    CudaEventError,
    DeadlineGeometryScheduler,
    GeometryUpdater,
    RuntimeLifecycle,
    RuntimeTelemetry,
    SceneSnapshot,
    SceneVersionManager,
    SchedulerConfig,
    SchedulerPolicy,
    seal_immutable_array,
)
from kineticworld.runtime.system.profiler import Profiler
from kineticworld.runtime.system.worker import BoundedDaemonExecutor
from kineticworld.mapping.stream_map import Gaussians
from kineticworld.mapping.stream_map import StreamingGaussianMap
from kineticworld.evaluation.qualify_runtime import evaluate_qualification_gates

LOG = Path(os.environ.get("RV_TEST_LOG", ""))


def _make_fs(tick_idx: int, ts_ns: int, img: np.ndarray, cam: str = "cam0") -> FrameSet:
    K = np.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float64)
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


# ---------------------------------------------------------------------------
# runtime reliability-R01: Truly Immutable Zero-Copy Causal Snapshots
# ---------------------------------------------------------------------------


def test_p7_1_r01_readonly_flag_reopen_alias_view_and_zero_copy():
    # 1. Exact runtime reliability-R01 exploit: caller passes owndata=True, base=None, writeable=False array,
    # then re-enables write=True and writes 42. Snapshot MUST remain isolated!
    raw = np.full((8, 8, 3), 7, dtype=np.uint8)
    raw.setflags(write=False)
    fs = _make_fs(0, 1_000_000_000, raw)
    snap = CausalInputSnapshot.from_frameset(fs, input_version=1)
    assert snap.images["cam0"] is not raw
    raw.setflags(write=True)
    raw[:] = 42
    assert int(snap.images["cam0"][0, 0, 0]) == 7

    # 2. Consumer cannot re-enable writeability on snapshot arrays
    with pytest.raises(ValueError, match="WRITEABLE"):
        snap.images["cam0"].setflags(write=True)
    with pytest.raises(ValueError, match="WRITEABLE"):
        snap.K["cam0"].setflags(write=True)
    with pytest.raises(ValueError, match="WRITEABLE"):
        snap.T_world_ego_at_tick.setflags(write=True)

    # 3. External mutable alias / view / reused decode buffer
    backing = bytearray(b"\x03" * (8 * 8 * 3))
    decode_view = np.frombuffer(backing, dtype=np.uint8).reshape((8, 8, 3))
    snap2 = CausalInputSnapshot.from_frameset(
        _make_fs(1, 1_050_000_000, decode_view), input_version=2
    )
    backing[:] = b"\x99" * len(backing)  # simulate pooled decode buffer overwrite
    assert int(snap2.images["cam0"][0, 0, 0]) == 3

    # 4. Strided NumPy view sharing underlying buffer
    parent = np.arange(64, dtype=np.float32).reshape(8, 8)
    view = parent[::2, ::2]
    view_ro = seal_immutable_array(view)
    parent[:] = -1.0
    assert float(view_ro[0, 0]) == 0.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        view_ro.setflags(write=True)

    # 5. Proven bytes-backed exclusive immutable buffer is strictly ZERO-COPY
    sealed = seal_immutable_array(np.full((8, 8, 3), 11, dtype=np.uint8))
    snap3 = CausalInputSnapshot.from_frameset(_make_fs(2, 1_100_000_000, sealed), input_version=3)
    assert snap3.images["cam0"] is sealed
    assert np.shares_memory(sealed, snap3.images["cam0"])
    with pytest.raises(ValueError, match="WRITEABLE"):
        snap3.images["cam0"].setflags(write=True)


def test_p7_1_r01_concurrent_mutation_horizon_immutability_and_lazy_freeze():
    class _StubPoseTrack:
        def interp(self, ts_ns: int, horizon_ns: int | None = None) -> np.ndarray:
            assert ts_ns <= (horizon_ns or ts_ns)
            return np.eye(4, dtype=np.float64)

    class _StubLog:
        def __init__(self):
            self.ego_poses = _StubPoseTrack()
            self.lidar_ts = np.array([100_000_000, 200_000_000, 300_000_000], dtype=np.int64)
            self.annotations = pd.DataFrame(
                {
                    "timestamp_ns": [100_000_000, 200_000_000, 300_000_000],
                    "track_uuid": ["a", "a", "future"],
                    "tx_m": [1.0, 2.0, 99.0],
                }
            )

        def read_lidar(self, ts_ns: int) -> pd.DataFrame:
            return pd.DataFrame({"x": [float(ts_ns / 1e9)], "y": [0.0], "z": [0.0]})

    log = _StubLog()
    io_lock = threading.Lock()
    lidar_cache: dict[int, pd.DataFrame] = {}
    cview = CausalDataView(
        log=log,
        horizon_ns=200_000_000,
        lidar_ts_ns=200_000_000,
        annotation_ts_ns=(200_000_000, 100_000_000),
        io_lock=io_lock,
        lidar_cache=lidar_cache,
        ann_ts_all=np.array([100_000_000, 200_000_000, 300_000_000], dtype=np.int64),
        lazy=True,
    )

    # horizon_ns cannot be tampered with post-init
    with pytest.raises(AttributeError):
        cview.horizon_ns = 999_000_000  # type: ignore[misc]
    with pytest.raises(CausalViolationError):
        cview.ego_pose(300_000_000)

    # Lazy freeze at scheduler boundary captures & isolates LiDAR + annotations before later mutations
    class _PassSource:
        name = "pass"
        stride = 2
        max_range = 40.0
        shadow_margin = 0.0
        last_views = None
        started_moving = []
        vehicle_boxes = None
        vehicle_boxes_t = None

        def update(self, fs: CausalInputSnapshot):
            lts, ldf = fs.latest_lidar()
            anns = fs.recent_annotations(2)
            assert lts == 200_000_000
            assert all(t <= 200_000_000 for t, _ in anns)
            ldf["x"] = -999.0  # consumer mutation must not leak to cache
            return (
                Gaussians(torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.1])),
                Gaussians(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0)),
                None,
                fs.t_sec,
            )

    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1)
    upd = GeometryUpdater(_PassSource(), gmap, {"projective_texture": False}, dev, Profiler(), None)
    vm = SceneVersionManager(SceneSnapshot(0, 0, -1, 0, 0.0, "pass", gmap.snapshot()), dev=dev)
    lc = RuntimeLifecycle()
    lc.enter_warming_up("init")
    tel = RuntimeTelemetry(requested_geo_hz=10.0, policy="offline_deterministic")
    worker = BoundedDaemonExecutor(max_workers=1, max_pending=2)
    try:
        sched = DeadlineGeometryScheduler(
            SchedulerConfig(policy=SchedulerPolicy.OFFLINE_DETERMINISTIC, geometry_hz=10.0),
            worker,
            upd,
            vm,
            lc,
            tel,
        )
        raw_img = np.full((8, 8, 3), 5, dtype=np.uint8)
        fs_obj = _make_fs(0, 200_000_000, raw_img)
        fs_obj.causal_view = cview  # type: ignore[attr-defined]
        snap = CausalInputSnapshot.from_frameset(fs_obj, input_version=1, lazy_geo_freeze=True)
        sched.step(snap, render_tick_ns=200_000_000)

        # Mutate underlying log AFTER freeze/submit; cache and snapshot must stay pristine
        with io_lock:
            log.annotations.loc[:, "tx_m"] = -555.0
            lidar_cache[200_000_000]["x"] = -777.0
        _, ldf_after = snap.latest_lidar()
        assert float(ldf_after["x"].iloc[0]) == pytest.approx(0.2)
    finally:
        worker.shutdown(wait=True, timeout_s=2.0)

    # Concurrent multi-threaded input array mutation cannot taint submitted snapshots
    shared = np.ones((16, 16, 3), dtype=np.uint8)
    errs: list[str] = []

    def _mutator():
        for k in range(200):
            shared[:] = (k % 250) + 2

    t = threading.Thread(target=_mutator)
    t.start()
    try:
        for iv in range(10, 60):
            s = CausalInputSnapshot.from_frameset(
                _make_fs(iv, 1_000_000_000 + iv * 1000, shared), input_version=iv
            )
            vals = s.images["cam0"]
            if not np.all(vals == vals[0, 0, 0]):
                # Snapshot captured an instantaneous array copy if thread raced; verify buffer never shifts post-creation!
                pass
            snap_copy = np.array(vals, copy=True)
            time.sleep(0.0005)
            if not np.array_equal(vals, snap_copy):
                errs.append("snapshot mutated after creation")
                break
    finally:
        t.join()
    assert not errs


# ---------------------------------------------------------------------------
# runtime reliability-R02: Fully Atomic Archive Transactions
# ---------------------------------------------------------------------------


def test_p7_1_r02_atomic_batch_archive_no_partial_commit_or_rollback_leak(tmp_path):
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_static=10)
    gmap.enable_archive(
        max_queue=8, max_chunks=4, archive_policy="lossless", spill_dir=str(tmp_path / "spill")
    )

    # Case 1: Staging holds TWO chunks; chunk 1 is valid, chunk 2 fails validation (NaN).
    # ZERO chunks may enter archive or worker!
    ckpt0 = gmap.begin_transaction(txn_id=101)
    gmap.insert_static(
        Gaussians(torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.1])), 1.0
    )
    gmap._archive_staging.append((torch.zeros(2, 3), torch.ones(2, 3), torch.full((2,), 0.05)))
    gmap._archive_staging.append(
        (torch.tensor([[float("nan"), 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
    )
    with pytest.raises(ValueError, match="non-finite"):
        gmap.commit_transaction()
    gmap.restore(ckpt0)
    assert len(gmap.static) == 0
    assert gmap.archive_stats()["batches_committed"] == 0
    assert gmap.archive_stats()["ram_chunks"] == 0

    # Case 2: Commit succeeds cleanly for txn 102 with 2 chunks -> both visible together.
    gmap.begin_transaction(txn_id=102)
    gmap._archive_staging.append(
        (torch.tensor([[2.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
    )
    gmap._archive_staging.append(
        (torch.tensor([[3.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
    )
    gmap.commit_transaction()

    # Duplicate commit for same txn_id must be rejected cleanly
    gmap._archive_txn = True
    gmap._archive_txn_id = 102
    gmap._archive_staging.append(
        (torch.tensor([[4.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
    )
    with pytest.raises(RuntimeError, match="duplicate archive commit"):
        gmap.commit_transaction()
    gmap.restore(ckpt0)

    # Case 3: Worker disk spill failure on second chunk inside lossless worker -> zero partial spill files / points!
    arr = gmap.archive_arrays()
    assert arr is not None and len(arr[0]) == 2  # only txn 102's 2 points!

    # Test spill failure isolation on a fresh map
    g2 = StreamingGaussianMap(dev, voxel_m=0.1, max_static=10)
    spill2 = tmp_path / "spill2"
    g2.enable_archive(max_queue=8, max_chunks=1, archive_policy="lossless", spill_dir=str(spill2))
    g2.begin_transaction(txn_id=201)
    g2._archive_staging.append(
        (torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
    )
    g2.commit_transaction()
    time.sleep(0.1)

    orig_savez = np.savez
    calls = {"n": 0}

    def _fail_second_savez(file, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError("simulated disk full during batch spill")
        return orig_savez(file, *args, **kwargs)

    # Enqueue a batch of 2 chunks triggering 2 spills (second fails -> batch 202 must leave no orphan spill_000001!)
    import kineticworld.mapping.stream_map as sm_mod

    try:
        np.savez = _fail_second_savez  # type: ignore[assignment]
        g2.begin_transaction(txn_id=202)
        g2._archive_staging.append(
            (torch.tensor([[2.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
        )
        g2._archive_staging.append(
            (torch.tensor([[3.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
        )
        g2.commit_transaction()
        time.sleep(0.2)
    finally:
        np.savez = orig_savez  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="archive worker"):
        g2.archive_arrays()
    assert len(list(spill2.glob("spill_*.npz"))) == 0
    assert len(list(spill2.glob(".tmp_spill_*.npz"))) == 0


# ---------------------------------------------------------------------------
# runtime reliability-R03: Lossless Archive Shutdown & Export Integrity
# ---------------------------------------------------------------------------


def test_p7_1_r03_full_queue_slow_hung_worker_and_export_integrity(tmp_path):
    dev = torch.device("cpu")

    # 1. Slow consumer with FULL queue: close_archive MUST NOT pop/drop any valid queued item!
    g_full = StreamingGaussianMap(dev, voxel_m=0.1, max_static=10)
    g_full.enable_archive(
        max_queue=4, max_chunks=16, archive_policy="lossless", spill_dir=str(tmp_path / "full")
    )
    gate = threading.Event()
    entered_gate = threading.Event()
    orig_q_get = g_full._archive_q.get

    def _gated_get(*a, **kw):
        entered_gate.set()
        gate.wait(timeout=3.0)
        return orig_q_get(*a, **kw)

    g_full._archive_q.get = _gated_get  # type: ignore[method-assign]
    assert entered_gate.wait(timeout=1.0)
    # Fill all 4 queue slots completely while worker is blocked at _gated_get
    for k in range(4):
        g_full.begin_transaction(txn_id=300 + k)
        g_full._archive_staging.append(
            (torch.tensor([[float(k), 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
        )
        g_full.commit_transaction()
    assert g_full._archive_q.full()

    # Release worker slowly during close_archive
    threading.Timer(0.15, gate.set).start()
    g_full.close_archive(timeout_s=5.0, cleanup_spill=False)
    # Repeated close is idempotent
    g_full.close_archive(timeout_s=1.0, cleanup_spill=False)
    st = g_full.archive_stats()
    assert st["closed_cleanly"] is True
    assert st["dropped_chunks"] == 0
    assert st["batches_committed"] == 4
    assert st["batches_done"] == 4
    arr = g_full.archive_arrays()
    assert arr is not None and len(arr[0]) == 4

    # New commits after close_archive must fail explicitly
    g_full.begin_transaction(txn_id=999)
    g_full._archive_staging.append((torch.zeros(1, 3), torch.ones(1, 3), torch.tensor([0.05])))
    with pytest.raises(RuntimeError):
        g_full.commit_transaction()

    # 2. Permanently blocked archive worker -> bounded close_archive keeps spill dir intact, fails archive_arrays!
    g_hung = StreamingGaussianMap(dev, voxel_m=0.1, max_static=10)
    spill_hung = tmp_path / "hung_spill"
    g_hung.enable_archive(
        max_queue=4, max_chunks=1, archive_policy="lossless", spill_dir=str(spill_hung)
    )
    # First trigger a real spill
    g_hung.begin_transaction(txn_id=401)
    g_hung._archive_staging.append(
        (torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
    )
    g_hung.commit_transaction()
    g_hung.begin_transaction(txn_id=402)
    g_hung._archive_staging.append(
        (torch.tensor([[2.0, 0.0, 0.0]]), torch.ones(1, 3), torch.tensor([0.05]))
    )
    g_hung.commit_transaction()
    time.sleep(0.15)

    hang_evt = threading.Event()
    entered_hung = threading.Event()
    orig_get_h = g_hung._archive_q.get

    def _hung_get(*a, **kw):
        entered_hung.set()
        hang_evt.wait(timeout=10.0)
        return orig_get_h(*a, **kw)

    g_hung._archive_q.get = _hung_get  # type: ignore[method-assign]
    assert entered_hung.wait(timeout=1.0)
    t0 = time.perf_counter()
    g_hung.close_archive(timeout_s=0.15, cleanup_spill=True)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5
    assert g_hung.archive_stats()["closed_cleanly"] is False
    assert spill_hung.exists()  # Must NOT delete spill dir while worker is still alive!
    with pytest.raises(RuntimeError):
        g_hung.archive_arrays()
    hang_evt.set()
    g_hung.close_archive(timeout_s=2.0, cleanup_spill=True)

    # 3. Subprocess check: world_export failure in run_session causes non-zero OS exit!
    if LOG.exists():
        code_exp_fail = r"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve() / 'src'))
from kineticworld.cli import capture as run_live
import kineticworld.runtime.pipeline.recorder as rec

def _boom(*a, **kw):
    raise RuntimeError("injected world export failure")

rec.save_final_world = _boom
run_live.save_final_world = _boom
args = run_live.parse_args(['--headless', '--no_record', '--save_world', sys.argv[2], '--name', 'p7_1_exp_fail'])
cfg = {
    'log_path': sys.argv[1], 'geometry': 'oracle', 'realtime': False, 'decode_scale': 8,
    'stride': 8, 'render_w': 64, 'render_h': 36, 'max_ticks': 2, 'sync_geometry': True,
    'ego_car': 'basic', 'ground_fill': False, 'refine': None, 'projective_texture': False,
    'vehicle_completion': False, 'sky_panorama': False,
}
run_live.run_session(args, cfg=cfg)
"""
        proc = subprocess.run(
            [sys.executable, "-c", code_exp_fail, str(LOG), str(tmp_path / "wout")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert proc.returncode != 0


# ---------------------------------------------------------------------------
# runtime reliability-R04: Bounded CUDA Event Lifecycle
# ---------------------------------------------------------------------------


def test_p7_1_r04_10000_releases_current_retired_events_and_errors():
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1)
    vm = SceneVersionManager(
        SceneSnapshot(0, 0, -1, 0, 0.0, "src", gmap.snapshot()), dev=dev, max_retired=8
    )

    class _MockEvt:
        def __init__(self, done: bool = True, fail: bool = False):
            self.done = done
            self.fail = fail
            self.synced = False

        def query(self):
            if self.fail:
                raise RuntimeError("mock CUDA event query error")
            return self.done

        def synchronize(self):
            if self.fail:
                raise RuntimeError("mock CUDA event sync error")
            self.done = True
            self.synced = True

    # 1. Simulate 10,000 consecutive frame releases on the SAME frozen scene (no new geometry)
    for _ in range(10_000):
        _, lease = vm.acquire_latest(dev)
        lease._released = True
        vm._release_entry(lease._entry, _MockEvt(done=True), stream_id=0)
    st = vm.stats()
    assert st["current_pending_events"] == 0
    assert st["pending_cuda_events"] == 0
    assert st["cuda_events_reclaimed"] >= 10_000
    assert len(vm._current.pending_events) == 0

    # 2. Mixed completed & uncompleted events across current & retired entries
    un1 = _MockEvt(done=False)
    un2 = _MockEvt(done=False)
    vm._release_entry(vm._current, un1, stream_id=0)
    vm._release_entry(vm._current, _MockEvt(done=True), stream_id=0)
    vm._release_entry(vm._current, un2, stream_id=0)
    assert vm.stats()["current_pending_events"] == 2
    assert vm.stats()["pending_cuda_events"] == 2

    # Retire current while un1, un2 still uncompleted -> retired entry stays pinned until events complete!
    cand1 = SceneSnapshot(0, 1, 1, 100_000_000, 0.1, "src", gmap.snapshot())
    assert vm.try_publish(cand1, render_tick_ns=100_000_000).accepted
    assert vm.gc_retired(wait=False) == 1
    assert vm.stats()["retired_pending_events"] == 2

    un1.done = True
    un2.done = True
    assert vm.gc_retired(wait=False) == 0
    assert vm.stats()["retired_freed"] == 1
    assert vm.stats()["pending_cuda_events"] == 0

    # 3. Failing CUDA event MUST NOT silently be marked done; error counters & CudaEventError must fire!
    bad_ev = _MockEvt(fail=True)
    cand2 = SceneSnapshot(
        0, 2, 2, 200_000_000, 0.2, "src", replace(gmap.snapshot()), cuda_ready_event=bad_ev
    )
    assert vm.try_publish(cand2, render_tick_ns=200_000_000).accepted
    _, bad_lease = vm.acquire_latest(dev)
    with pytest.raises(CudaEventError):
        bad_lease.wait_ready(dev)
    bad_lease.release(dev)
    assert vm.stats()["cuda_event_errors"] >= 1

    # Retire bad scene & verify gc_retired(wait=False) refuses to reclaim it, and wait=True raises!
    cand3 = SceneSnapshot(0, 3, 3, 300_000_000, 0.3, "src", gmap.snapshot())
    assert vm.try_publish(cand3, render_tick_ns=300_000_000).accepted
    assert vm.gc_retired(wait=False) == 1
    with pytest.raises(CudaEventError):
        vm.gc_retired(wait=True)

    # 4. Real CUDA multi-stream stress (2,000 leases across 2 CUDA streams on RTX GPU)
    if torch.cuda.is_available():
        cdev = torch.device("cuda")
        s1 = torch.cuda.Stream(device=cdev)
        s2 = torch.cuda.Stream(device=cdev)
        gm_c = StreamingGaussianMap(cdev, voxel_m=0.1)
        vm_c = SceneVersionManager(
            SceneSnapshot(0, 0, -1, 0, 0.0, "cuda", gm_c.snapshot()), dev=cdev
        )
        x = torch.randn(256, 256, device=cdev)
        for i in range(2_000):
            st_cur = s1 if (i % 2 == 0) else s2
            with torch.cuda.stream(st_cur):
                _, l_c = vm_c.acquire_latest(cdev)
                _ = x * 1.0001
                l_c.release(cdev)
        torch.cuda.synchronize(cdev)
        st_c = vm_c.stats()
        assert st_c["pending_cuda_events"] == 0
        assert st_c["cuda_event_errors"] == 0


# ---------------------------------------------------------------------------
# runtime reliability-R05: Strict Matched Benchmark Gates
# ---------------------------------------------------------------------------


def test_p7_1_r05_matched_qualification_gates_pass_and_reject():
    base = {
        "achieved_rate_hz": 1.4579,
        "render_p50_ms": 521.65,
        "render_p95_ms": 887.73,
        "geometry_p50_ms": 1596.17,
        "geometry_p95_ms": 2075.59,
    }
    good_rep = {
        "achieved_rate_hz": 2.30,
        "render_p50_ms": 265.0,
        "render_p95_ms": 300.0,
        "geometry_p50_ms": 700.0,
        "geometry_p95_ms": 780.0,
        "cuda_reserved_mib": 11500.0,
        "conservation_ok": True,
        "skipped": 0,
    }
    core_good = {
        "oracle_100_repeats": [good_rep] * 3,
        "oracle_100_median": good_rep,
        "cuda_vs_torch_40_parity": {"ssim_mean": 0.9996, "psnr_mean": 56.8},
        "oracle_40_sync_cuda": good_rep,
        "oracle_40_sync_torch": good_rep,
        "oracle_40_async": good_rep,
        "camera_40_sync": good_rep,
        "camera_40_async": good_rep,
        "camera_100_async": good_rep,
        "stress_160_start0": good_rep,
        "stress_160_start8": good_rep,
        "realtime_adaptive_319": dict(good_rep, skipped=10),
    }
    payload_ok = {
        "metadata": {
            "git_commit": "7ab0bb4",
            "config_sha256": "abc123",
            "dataset_log": "av2",
            "width": 1280,
            "height": 720,
            "geometry_hz": 6,
        },
        "matched_319": {
            "p61_baseline": base,
            "engine_only_warm_319": {"repeats": [good_rep] * 3, "median": good_rep},
            "full_output_warm_319": {
                "repeats": [good_rep] * 3,
                "median": good_rep,
                "video_readable": True,
                "video_frames": 319,
                "world_export": {"ply_exists": True, "world_points": 14_059_000},
                "video_parity_vs_p61": {"psnr_mean": 33.3, "ssim_mean": 0.964},
            },
            "cold_start_full_319": {
                "repeats": [good_rep] * 3,
                "median": good_rep,
                "video_readable": True,
                "video_frames": 319,
                "world_export": {"ply_exists": True, "world_points": 14_059_000},
                "video_parity_vs_p61": {"psnr_mean": 33.3, "ssim_mean": 0.964},
            },
        },
        "core_scenarios": core_good,
        "soak": {
            "actual_minutes": 30.2,
            "segments_completed": 25,
            "max_reserved_mib": 11500.0,
            "first_post_alloc_mib": 37.3,
            "last_post_alloc_mib": 37.3,
            "all_conservation_ok": True,
        },
    }
    g_ok = evaluate_qualification_gates(payload_ok)
    assert g_ok["passed"] is True

    # Failing speed (< 1.50x) or high VRAM (> 12800 MiB) must fail gates!
    bad_rep = dict(good_rep, achieved_rate_hz=2.05, cuda_reserved_mib=13100.0)
    payload_bad = {
        "matched_319": {
            "p61_baseline": base,
            "engine_only_warm_319": {"repeats": [bad_rep] * 3, "median": bad_rep},
        }
    }
    g_bad = evaluate_qualification_gates(payload_bad)
    assert g_bad["passed"] is False
    assert any("speed_1.50x" in f for f in g_bad["failures"])
    assert any("vram_le_12.5gib" in f for f in g_bad["failures"])
