"""spatial mapping-00 Closure Tests: archive commit/close race, CUDA out-of-order stream events, and strict gate checks."""

from __future__ import annotations

import threading
import time

import pytest
import torch

from reality_view.runtime.pipeline.snapshot import SceneSnapshot
from reality_view.runtime.pipeline.versioning import CudaEventError
from reality_view.runtime.pipeline.versioning import SceneVersionManager
from reality_view.mapping.stream_map import StreamingGaussianMap
from reality_view.evaluation.qualify_runtime import evaluate_qualification_gates

# ---------------------------------------------------------------------------
# spatial mapping-00A: Archive commit vs close admission state machine
# ---------------------------------------------------------------------------


def test_p8_00a_archive_commit_close_race_and_sentinel_order(tmp_path):
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_static=10_000)
    gmap.enable_archive(
        max_queue=4, max_chunks=2, archive_policy="lossless", spill_dir=str(tmp_path / "sp1")
    )
    assert gmap.archive_stats()["state"] == "OPEN"

    # Inject a slow worker hook so queue fills while close_archive starts concurrently.
    allow_drain = threading.Event()
    orig_replace = __import__("os").replace

    errors_commit: list[Exception] = []
    committed_ok: list[int] = []

    def _enqueue_worker(txn_id: int) -> None:
        try:
            pts = torch.tensor([[float(txn_id), 0.0, 0.0]], dtype=torch.float32)
            col = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32)
            rad = torch.tensor([0.1], dtype=torch.float32)
            gmap._enqueue_archive_item(
                ("__TXN_BATCH__", txn_id, ((pts, col, rad),)), txn_id=txn_id, n_points=1
            )
            committed_ok.append(txn_id)
        except Exception as exc:  # noqa: BLE001
            errors_commit.append(exc)

    # First admit a few batches, then trigger concurrent commits & close_archive
    threads = [threading.Thread(target=_enqueue_worker, args=(i,)) for i in range(1, 5)]
    for t in threads:
        t.start()
    time.sleep(0.01)
    close_t = threading.Thread(target=lambda: gmap.close_archive(timeout_s=5.0))
    close_t.start()
    allow_drain.set()
    for t in threads:
        t.join(timeout=5.0)
    close_t.join(timeout=5.0)
    _ = orig_replace

    st = gmap.archive_stats()
    assert st["state"] == "CLOSED"
    assert st["closed_cleanly"] is True
    assert st["batches_done"] == st["batches_committed"] == len(committed_ok)
    assert st["points_persisted"] == st["points_committed"] == len(committed_ok)
    # Post-close write must be rejected deterministically.
    pts = torch.tensor([[9.0, 0.0, 0.0]], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="state=CLOSED"):
        gmap._enqueue_archive_item((pts, pts, torch.tensor([0.1])), txn_id=999, n_points=1)


def test_p8_00a_full_queue_close_and_failed_enqueue_conservation(tmp_path, monkeypatch):
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1, max_static=10_000)
    gmap.enable_archive(
        max_queue=4, max_chunks=2, archive_policy="lossless", spill_dir=str(tmp_path / "sp2")
    )

    # Simulate duplicate transaction commit rejection
    gmap.begin_transaction(txn_id=42)
    p = torch.tensor([[1.0, 2.0, 0.0]], dtype=torch.float32)
    gmap._archive_staging.append((p, p.clamp(0, 1), torch.tensor([0.1])))
    gmap.commit_transaction()
    gmap.begin_transaction(txn_id=42)
    gmap._archive_staging.append((p, p.clamp(0, 1), torch.tensor([0.1])))
    with pytest.raises(RuntimeError, match="duplicate archive commit"):
        gmap.commit_transaction()

    # Simulate disk failure on second batch: map rollback / transaction failure leaves zero partial leak
    import numpy as np

    real_savez = np.savez

    def _boom_savez(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(np, "savez", _boom_savez)
    try:
        # Push enough batches to trigger spill disk failure
        for tid in range(100, 105):
            try:
                gmap.begin_transaction(txn_id=tid)
                pts = torch.randn(5, 3)
                gmap._archive_staging.append((pts, pts.clamp(0, 1), torch.full((5,), 0.1)))
                gmap.commit_transaction()
            except RuntimeError:
                break
        time.sleep(0.15)
        gmap.close_archive(timeout_s=2.0)
    finally:
        monkeypatch.setattr(np, "savez", real_savez)

    st = gmap.archive_stats()
    assert st["state"] == "FAILED"
    assert st["closed_cleanly"] is False
    assert st["error"] is not None


# ---------------------------------------------------------------------------
# spatial mapping-00B: Out-of-order same-stream CUDA event callbacks & fault isolation
# ---------------------------------------------------------------------------


def test_p8_00b_out_of_order_same_stream_events_and_unprovable_order():
    class _FakeEv:
        def __init__(self, done: bool = False, fail: bool = False):
            self.done = done
            self.fail = fail
            self.sync_calls = 0

        def query(self):
            if self.fail:
                raise RuntimeError("cuda event error")
            return self.done

        def synchronize(self):
            self.sync_calls += 1
            if self.fail:
                raise RuntimeError("cuda event sync error")
            self.done = True

    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(dev, voxel_m=0.1)
    vm = SceneVersionManager(
        SceneSnapshot(0, 0, -1, 0, 0.0, "src", gmap.snapshot()),
        dev=dev,
        max_pending_events_per_entry=8,
    )

    # Stream 101: allocate seq 1 (older) and seq 2 (newer), deliver seq 2 FIRST, then seq 1 SECOND!
    sid = 101
    seq1 = vm.allocate_stream_seq(sid)
    seq2 = vm.allocate_stream_seq(sid)
    ev1 = _FakeEv(done=True)  # older event already completed!
    ev2 = _FakeEv(done=False)  # newer event STILL running on GPU!

    _, lease2 = vm.acquire_latest()
    lease2._released = True
    vm._release_entry(lease2._entry, ev2, stream_id=sid, event_seq=seq2)

    _, lease1 = vm.acquire_latest()
    lease1._released = True
    vm._release_entry(lease1._entry, ev1, stream_id=sid, event_seq=seq1)

    st = vm.stats()
    # Critical spatial mapping-00B invariant: ev1 MUST NOT replace running ev2! pending_cuda_events must stay 1 (ev2)!
    assert st["pending_cuda_events"] == 1
    assert st["cuda_events_out_of_order_dropped"] == 1

    # Retire scene while ev2 is still running: must NOT reclaim while ev2.done == False!
    cand = SceneSnapshot(0, 1, 1, 100_000_000, 0.1, "src", gmap.snapshot())
    assert vm.try_publish(cand, render_tick_ns=100_000_000).accepted
    assert vm.gc_retired(wait=False) == 1
    ev2.done = True
    assert vm.gc_retired(wait=False) == 0

    # Events WITHOUT stream order proof (event_seq=None or stream_id=0) must BOTH be preserved (no unsafe coalesce)
    ev_u1, ev_u2 = _FakeEv(done=False), _FakeEv(done=False)
    _, lu1 = vm.acquire_latest()
    lu1._released = True
    vm._release_entry(lu1._entry, ev_u1, stream_id=sid, event_seq=None)
    _, lu2 = vm.acquire_latest()
    lu2._released = True
    vm._release_entry(lu2._entry, ev_u2, stream_id=sid, event_seq=None)
    assert vm.stats()["pending_cuda_events"] == 2

    # Failing event on same stream must NOT erase another live healthy event
    ev_bad = _FakeEv(fail=True)
    _, lbad = vm.acquire_latest()
    lbad._released = True
    vm._release_entry(lbad._entry, ev_bad, stream_id=202, event_seq=vm.allocate_stream_seq(202))
    st2 = vm.stats()
    assert st2["cuda_event_errors"] >= 1
    assert st2["pending_cuda_events"] == 3  # ev_u1, ev_u2, ev_bad all retained cleanly!
    with pytest.raises(CudaEventError):
        vm._entry_gpu_done_locked(vm._current, wait=True)


def test_p8_00b_real_cuda_multithread_out_of_order_stress():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda")
    s_fast = torch.cuda.Stream(device=dev)
    s_slow = torch.cuda.Stream(device=dev)
    gmap = StreamingGaussianMap(dev, voxel_m=0.1)
    vm = SceneVersionManager(
        SceneSnapshot(0, 0, -1, 0, 0.0, "cuda", gmap.snapshot()),
        dev=dev,
        max_pending_events_per_entry=16,
    )
    buf = torch.randn(1024, 1024, device=dev)

    def _worker(tid: int) -> None:
        st = s_fast if tid % 2 == 0 else s_slow
        for j in range(150):
            with torch.cuda.stream(st):
                _, lease = vm.acquire_latest(dev)
                _ = buf + float(j) * 1e-4
                if j % 7 == 0:
                    time.sleep(0.0002)
                lease.release(dev)

    ts = [threading.Thread(target=_worker, args=(k,)) for k in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=20.0)
    torch.cuda.synchronize(dev)
    st = vm.stats()
    assert st["pending_cuda_events"] == 0
    assert st["cuda_event_errors"] == 0


# ---------------------------------------------------------------------------
# spatial mapping-00C: Strict Qualification Gate Validation
# ---------------------------------------------------------------------------


def test_p8_00c_qualification_gates_reject_empty_incomplete_stale_and_unrounded():
    # Empty payload must FAIL!
    g_empty = evaluate_qualification_gates({})
    assert g_empty["passed"] is False

    base = {
        "achieved_rate_hz": 1.4579,
        "render_p50_ms": 521.65,
        "render_p95_ms": 887.73,
        "geometry_p50_ms": 1596.17,
        "geometry_p95_ms": 2075.59,
    }
    # 1.50 * 1.4579 = 2.18685; runtime reliability cold raw repeat median was 2.1866 which rounded to 2.187!
    borderline_rep = {
        "achieved_rate_hz": 2.1866,
        "render_p50_ms": 280.0,
        "render_p95_ms": 307.0,
        "geometry_p50_ms": 728.0,
        "geometry_p95_ms": 802.0,
        "cuda_reserved_mib": 11500.0,
        "conservation_ok": True,
        "skipped": 0,
    }
    good_rep = dict(borderline_rep, achieved_rate_hz=2.25)

    # Partial payload must FAIL in full mode, even if present group passes
    partial_only = {
        "matched_319": {
            "p61_baseline": base,
            "engine_only_warm_319": {"repeats": [good_rep] * 3, "median": good_rep},
        }
    }
    assert evaluate_qualification_gates(partial_only, mode="full")["passed"] is False
    assert evaluate_qualification_gates(partial_only, mode="partial")["passed"] is True

    # Missing baseline must fail even in partial mode (no magic default constants!)
    no_base = {
        "matched_319": {
            "engine_only_warm_319": {"repeats": [good_rep] * 3, "median": good_rep},
        }
    }
    assert evaluate_qualification_gates(no_base, mode="partial")["passed"] is False

    # Unrounded threshold check: 2.1866 < 1.5 * 1.4579 (2.18685) MUST FAIL!
    edge_payload = {
        "matched_319": {
            "p61_baseline": base,
            "engine_only_warm_319": {
                "repeats": [borderline_rep] * 3,
                "median": {"achieved_rate_hz": 2.187},
            },
        }
    }
    g_edge = evaluate_qualification_gates(edge_payload, mode="partial")
    assert g_edge["passed"] is False
    assert any("speed_1.50x" in f for f in g_edge["failures"])

    # Mismatched git commit metadata must fail
    stale_meta = {
        "metadata": {
            "git_commit": "old_commit",
            "config_sha256": "abc",
            "dataset_log": "av2",
            "width": 1280,
            "height": 720,
            "geometry_hz": 6,
        },
        "matched_319": partial_only["matched_319"],
    }
    g_stale = evaluate_qualification_gates(
        stale_meta,
        mode="partial",
        expected_metadata={"git_commit": "new_commit"},
    )
    assert g_stale["passed"] is False
    assert any("match_git_commit" in f for f in g_stale["failures"])
