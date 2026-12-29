"""spatial mapping Runtime Integrity, Snapshot Isolation, Streaming Consistency, Off-Sample Audit & Adversarial Gate Tests."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from kineticworld.geometry.camera import intrinsics_from_fov
from kineticworld.geometry.camera import look_at
from kineticworld.runtime.pipeline.causal import CausalEnforcer
from kineticworld.runtime.pipeline.causal import CausalViolationError
from kineticworld.runtime.pipeline.snapshot import SceneSnapshot
from kineticworld.runtime.pipeline.snapshot import validate_scene_snapshot
from kineticworld.runtime.pipeline.versioning import SceneVersionManager
from kineticworld.mapping.spatial import (
    ChunkKey,
    CorruptChunkError,
    HierarchicalResidencyManager,
    LOD_COARSE,
    LOD_HIGH,
    LODSelector,
    PersistentWorldStore,
    SpatialChunkMap,
    StreamingConsistencyError,
    ViewDrivenStreamer,
)
from kineticworld.mapping.stream_map import Gaussians
from kineticworld.mapping.stream_map import StreamingGaussianMap
from kineticworld.evaluation import qualify_runtime
from kineticworld.evaluation import qualify_mapping


class _FakeEv:
    def __init__(self, done: bool = False) -> None:
        self.done = done

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.done = True


def _make_g(
    pts: list[list[float]], rgb: tuple[float, float, float], dev: torch.device
) -> Gaussians:
    n = len(pts)
    return Gaussians(
        torch.tensor(pts, dtype=torch.float32, device=dev),
        torch.tensor([rgb] * n, dtype=torch.float32, device=dev),
        torch.full((n,), 0.06, dtype=torch.float32, device=dev),
    )


# ---------------------------------------------------------------------------
# spatial mapping-R01: Spatial Transaction Atomicity & Clean Rollback
# ---------------------------------------------------------------------------


def test_p8_1_r01_spatial_txn_isolation_and_rollback(tmp_path):
    dev = torch.device("cpu")
    gmap = StreamingGaussianMap(
        dev, voxel_m=0.1, max_static=10_000, max_range_m=80.0, keep="newest"
    )
    wdir = tmp_path / "r01_world"
    smap, rmgr = gmap.attach_spatial_world(str(wdir), chunk_size_m=32.0, scene_id="r01")

    # Transaction 1: valid commit establishes committed chunk (0, 0, 0) at v1
    ckpt1 = gmap.begin_transaction(txn_id=1)
    g1 = _make_g([[2.0, 2.0, 0.5], [3.0, 2.0, 0.5]], (0.1, 0.8, 0.2), dev)
    gmap.insert_static(g1, 1.0)
    gmap.sync_static_to_spatial(t_now=1.0)
    gmap.commit_transaction()

    k0 = ChunkKey(0, 0, 0)
    assert k0 in smap.committed_chunks_view()
    v1_ver = smap.committed_chunks_view()[k0].meta.version
    v1_pts = smap.committed_chunks_view()[k0].meta.n_points
    v1_sig = smap.committed_chunks_view()[k0].payload._sig_fast
    assert rmgr.get_cached_cpu(k0, version=v1_ver) is not None

    # Transaction 2: mutate legacy + spatial chunk map + add chunk k1, then ABORT / ROLLBACK
    k1 = ChunkKey(2, 0, 0)
    ckpt2 = gmap.begin_transaction(txn_id=2)
    g2 = _make_g([[66.0, 2.0, 0.5], [67.0, 2.0, 0.5], [2.5, 2.5, 0.5]], (0.9, 0.1, 0.1), dev)
    gmap.insert_static(g2, 2.0)
    gmap.sync_static_to_spatial(t_now=2.0)
    gmap._spatial_archived_keys.add(ChunkKey(9, 9, 9))

    # Critical R01 invariant: BEFORE commit, committed view & L2 MUST NOT see staged k1 or bumped v2!
    assert k1 not in smap.committed_chunks_view()
    assert smap.committed_chunks_view()[k0].meta.version == v1_ver
    assert smap.committed_chunks_view()[k0].meta.n_points == v1_pts
    assert rmgr.get_cached_cpu(k1) is None

    # Rollback (simulating rejection/timeout/failure before commit)
    gmap.restore(ckpt2)
    assert k1 not in smap.chunks
    assert k1 not in smap.committed_chunks_view()
    assert smap.chunks[k0].meta.version == v1_ver
    assert smap.chunks[k0].meta.n_points == v1_pts
    assert smap.chunks[k0].payload._sig_fast == v1_sig
    assert ChunkKey(9, 9, 9) not in gmap._spatial_archived_keys
    assert rmgr.get_cached_cpu(k0, version=v1_ver) is not None
    assert smap.committed_snapshot().map_version == smap.committed_version

    # Failure injection DURING commit hook inside SceneVersionManager.try_publish (non-empty failing pre_commit)
    empty_ms = StreamingGaussianMap(dev, voxel_m=0.1).snapshot()
    ckpt3 = gmap.begin_transaction(txn_id=3)
    g3 = _make_g([[68.0, 3.0, 0.5]], (0.2, 0.2, 0.9), dev)
    gmap.insert_static(g3, 3.0)
    gmap.sync_static_to_spatial(t_now=3.0)
    cand = SceneSnapshot(
        scene_version=0,
        input_version=3,
        tick_id=3,
        t_ref_ns=3_000_000_000,
        t_ref=3.0,
        source_name="test",
        map_snap=gmap.snapshot(),
        chunk_map_version=smap.version,
        spatial_scene=smap.staging_snapshot(t_ref_ns=3_000_000_000),
    )
    vm = SceneVersionManager(
        SceneSnapshot(
            scene_version=1,
            input_version=1,
            tick_id=1,
            t_ref_ns=1_000_000_000,
            t_ref=1.0,
            source_name="test",
            map_snap=empty_ms,
            spatial_scene=smap.committed_snapshot(t_ref_ns=1_000_000_000),
        ),
        dev=dev,
        residency_mgr=rmgr,
    )

    def _boom_commit() -> None:
        raise RuntimeError("injected archive commit failure")

    dec = vm.try_publish(cand, render_tick_ns=3_000_000_000, pre_commit_fn=_boom_commit)
    assert not dec.accepted and dec.reason == "commit_failed"
    gmap.restore(ckpt3)
    assert k1 not in smap.chunks
    assert smap.committed_chunks_view()[k0].meta.version == v1_ver
    assert smap.committed_chunks_view()[k0].meta.n_points == v1_pts

    # Suppression check: negative causal t_seen inside spatial chunk rejects scene cleanly
    rmgr.close()


# ---------------------------------------------------------------------------
# spatial mapping-R02: Immutable Spatial Scene Snapshots & Lease/Event Reclamation
# ---------------------------------------------------------------------------


def test_p8_1_r02_immutable_spatial_snapshot_isolation_and_causality(tmp_path):
    dev = torch.device("cpu")
    empty_ms = StreamingGaussianMap(dev, voxel_m=0.1).snapshot()
    smap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.1)
    rmgr = HierarchicalResidencyManager(
        smap, store=None, dev=dev, max_gpu_bytes=64 * 1024 * 1024, max_cpu_bytes=64 * 1024 * 1024
    )
    streamer = ViewDrivenStreamer(smap, rmgr, lod_selector=LODSelector(), dev=dev)

    # Publish scene v1 containing chunk A (red) and chunk B (blue)
    kA, kB = ChunkKey(0, 0, 0), ChunkKey(1, 0, 0)
    smap.begin_transaction(1)
    smap.insert_world_points(
        np.array([[10.0, 2.0, 1.0], [42.0, 2.0, 1.0]], dtype=np.float64),
        np.array([[220, 10, 10], [10, 10, 220]], dtype=np.uint8),
        np.array([0.08, 0.08], dtype=np.float32),
        t_now=1.0,
    )
    sp1 = smap.staging_snapshot(t_ref_ns=1_000_000_000)
    smap.commit_transaction()

    vm = SceneVersionManager(
        SceneSnapshot(
            scene_version=1,
            input_version=1,
            tick_id=1,
            t_ref_ns=1_000_000_000,
            t_ref=1.0,
            source_name="test",
            map_snap=empty_ms,
            chunk_map_version=sp1.map_version,
            spatial_scene=sp1,
        ),
        dev=dev,
        residency_mgr=rmgr,
    )
    snap1, lease1 = vm.acquire_latest(dev)

    # Publish scene v2 overwriting chunk A with green and removing chunk B
    live_keys = {kA, kB}
    smap.begin_transaction(2)
    smap.replace_or_merge_visible_window(
        torch.tensor([[10.0, 2.0, 1.0], [12.0, 2.0, 1.0]], dtype=torch.float32),
        torch.tensor([[10, 220, 10], [10, 220, 10]], dtype=torch.uint8),
        torch.tensor([0.08, 0.08], dtype=torch.float16),
        t_now=2.0,
        live_keys=live_keys,
    )
    assert kB not in smap.chunks  # deleted in staging
    sp2 = smap.staging_snapshot(t_ref_ns=2_000_000_000)
    cand2 = SceneSnapshot(
        scene_version=0,
        input_version=2,
        tick_id=2,
        t_ref_ns=2_000_000_000,
        t_ref=2.0,
        source_name="test",
        map_snap=empty_ms,
        chunk_map_version=sp2.map_version,
        spatial_scene=sp2,
    )
    dec2 = vm.try_publish(
        cand2, render_tick_ns=2_000_000_000, pre_commit_fn=smap.commit_transaction
    )
    assert dec2.accepted

    # Critical R02 invariant: while holding snap1, streamer MUST see v1 chunks (kA v1 red AND kB v1 blue), NOT v2 green!
    K = intrinsics_from_fov(320, 180, 75.0)
    T_cw = np.linalg.inv(look_at(np.array([2.0, 2.0, 2.0]), np.array([25.0, 2.0, 1.0])))
    sel1 = streamer.select_and_prepare(
        K,
        T_cw,
        np.array([2.0, 2.0, 2.0]),
        320,
        180,
        runtime_mode="quality_preserving",
        allow_blocking_load=True,
        spatial_snapshot=snap1.spatial_scene,
        strict_snapshot=True,
    )
    assert kA in sel1.chunk_keys and kB in sel1.chunk_keys
    assert sel1.chunk_versions[kA] == snap1.spatial_scene.chunks[kA].version
    assert float(sel1.gaussians.rgb[:, 0].max().item()) > 0.7  # v1 red preserved!
    streamer.release_view(sel1)

    # New reader sees v2 (green only, kB absent)
    snap2, lease2 = vm.acquire_latest(dev)
    sel2 = streamer.select_and_prepare(
        K,
        T_cw,
        np.array([2.0, 2.0, 2.0]),
        320,
        180,
        runtime_mode="quality_preserving",
        allow_blocking_load=True,
        spatial_snapshot=snap2.spatial_scene,
        strict_snapshot=True,
    )
    assert kA in sel2.chunk_keys and kB not in sel2.chunk_keys
    assert float(sel2.gaussians.rgb[:, 1].max().item()) > 0.7
    streamer.release_view(sel2)

    # v1 retained payload stays pinned while lease1 active, then reclaimed when lease1 released
    assert (kB, snap1.spatial_scene.chunks[kB].version) in rmgr._snapshot_retained
    lease1.release()
    vm.gc_retired(wait=True)
    assert (kB, snap1.spatial_scene.chunks[kB].version) not in rmgr._snapshot_retained
    lease2.release()

    # Causal violation if spatial chunk max_t_seen > t_ref
    smap.insert_world_points(
        np.array([[11.0, 2.0, 1.0]], dtype=np.float64),
        np.array([[50, 50, 50]], dtype=np.uint8),
        np.array([0.05], dtype=np.float32),
        t_now=9.0,
    )
    bad_sp = smap.committed_snapshot(t_ref_ns=2_000_000_000)
    bad_snap = SceneSnapshot(
        scene_version=0,
        input_version=3,
        tick_id=3,
        t_ref_ns=2_000_000_000,
        t_ref=2.0,
        source_name="test",
        map_snap=empty_ms,
        spatial_scene=bad_sp,
    )
    assert any("max_t_seen" in e for e in validate_scene_snapshot(bad_snap))
    with pytest.raises(CausalViolationError):
        CausalEnforcer().validate_scene_causality(bad_snap, max_horizon_ns=2_000_000_000)

    # Preloaded disk prior from continue_world allows prior max_t_seen, but still rejects newer session violations
    smap.freeze_preloaded_prior()
    prior_sp = smap.committed_snapshot(t_ref_ns=2_000_000_000)
    prior_snap = SceneSnapshot(
        scene_version=0,
        input_version=4,
        tick_id=4,
        t_ref_ns=2_000_000_000,
        t_ref=2.0,
        source_name="test",
        map_snap=empty_ms,
        spatial_scene=prior_sp,
    )
    assert validate_scene_snapshot(prior_snap) == []
    CausalEnforcer().validate_scene_causality(prior_snap, max_horizon_ns=2_000_000_000)
    smap.insert_world_points(
        np.array([[12.0, 2.0, 1.0]], dtype=np.float64),
        np.array([[50, 50, 50]], dtype=np.uint8),
        np.array([0.05], dtype=np.float32),
        t_now=12.0,
    )
    newer_bad_snap = SceneSnapshot(
        scene_version=0,
        input_version=5,
        tick_id=5,
        t_ref_ns=2_000_000_000,
        t_ref=2.0,
        source_name="test",
        map_snap=empty_ms,
        spatial_scene=smap.committed_snapshot(t_ref_ns=2_000_000_000),
    )
    with pytest.raises(CausalViolationError):
        CausalEnforcer().validate_scene_causality(newer_bad_snap, max_horizon_ns=2_000_000_000)
    rmgr.close()


# ---------------------------------------------------------------------------
# spatial mapping-R03: Streaming Renderer Consistency & Error Propagation
# ---------------------------------------------------------------------------


def test_p8_1_r03_quality_preserving_forbids_silent_drop_or_coarse_lod(tmp_path):
    dev = torch.device("cpu")
    store = PersistentWorldStore(tmp_path / "r03_world")
    smap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.1)
    rmgr = HierarchicalResidencyManager(
        smap, store=store, dev=dev, max_gpu_bytes=64 * 1024 * 1024, max_cpu_bytes=16 * 1024 * 1024
    )
    streamer = ViewDrivenStreamer(
        smap, rmgr, lod_selector=LODSelector(lod1_dist_m=10.0, lod2_dist_m=20.0), dev=dev
    )

    rng = np.random.default_rng(123)
    pts = np.column_stack(
        [rng.uniform(42.0, 50.0, 400), rng.uniform(-2.0, 2.0, 400), rng.uniform(0.0, 2.0, 400)]
    )
    smap.insert_world_points(
        pts,
        np.full((400, 3), 180, dtype=np.uint8),
        np.full((400,), 0.06, dtype=np.float32),
        t_now=1.0,
        build_lods=True,
    )
    store.save_world(smap, build_lods=True)
    sp = smap.committed_snapshot(t_ref_ns=1_000_000_000)

    k = ChunkKey(1, 0, 0)
    K = intrinsics_from_fov(320, 180, 75.0)
    T_cw = np.linalg.inv(look_at(np.array([0.0, 0.0, 2.0]), np.array([45.0, 0.0, 1.0])))

    # 1. Missing strict snapshot raises StreamingConsistencyError
    with pytest.raises(StreamingConsistencyError):
        streamer.select_and_prepare(
            K, T_cw, np.zeros(3), 320, 180, spatial_snapshot=None, strict_snapshot=True
        )

    # 2. If chunk is only in coarse LOD on GPU (unpinned cache mismatch) & unavailable on disk, quality_preserving must NOT fall back to LOD_COARSE!
    ent_c = rmgr.try_get_chunk_gpu(k, lod_level=LOD_COARSE, allow_load_cpu=True)
    assert ent_c is not None
    # Simulate backing L2/L3 unavailability while only coarse LOD exists on L1
    with rmgr._lock:
        rmgr._l2.clear()
        rmgr._l2_versions.clear()
        rmgr._l2_bytes = 0
        smap.chunks[k].payload = None
    store.chunk_path(k).unlink()

    with pytest.raises(StreamingConsistencyError):
        streamer.select_and_prepare(
            K,
            T_cw,
            np.zeros(3),
            320,
            180,
            runtime_mode="quality_preserving",
            allow_blocking_load=False,
            spatial_snapshot=sp,
            strict_snapshot=True,
        )
    assert streamer.coarse_fallbacks_total == 0
    rmgr.close()


# ---------------------------------------------------------------------------
# spatial mapping-R05: Full Streaming Verification Catching Off-Sample Bitrot & Missing Chunks
# ---------------------------------------------------------------------------


def test_p8_1_r05_off_sample_corruption_and_missing_chunk_detection(tmp_path):
    store = PersistentWorldStore(tmp_path / "r05_world")
    smap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.1)
    total_target = 0
    for cx in range(40):
        pts = np.column_stack(
            [np.full(50, cx * 32.0 + 4.0) + np.arange(50) * 0.25, np.zeros(50), np.zeros(50)]
        )
        smap.insert_world_points(
            pts,
            np.full((50, 3), 150, dtype=np.uint8),
            np.full((50,), 0.05, dtype=np.float32),
            t_now=1.0,
        )
    total_target = smap.total_points()
    store.save_world(smap, build_lods=False)

    ver_ok = store.verify_all_chunks_streaming(
        verify_checksums=True, expected_total_points=total_target
    )
    assert ver_ok["all_checksums_verified"] is True
    assert ver_ok["manifest_complete"] is True
    assert ver_ok["unique_chunks_ok"] is True
    assert ver_ok["conservation_ok"] is True
    assert ver_ok["verified_chunks"] == 40

    # Corrupt chunk #39 (far beyond first 24 chunks)
    k39 = ChunkKey(39, 0, 0)
    p39 = store.chunk_path(k39)
    orig = p39.read_bytes()
    with np.load(p39) as z:
        d = {name: z[name].copy() for name in z.files}
    d["rgb"][0, 1] ^= 255
    np.savez(p39, **d)
    with pytest.raises(CorruptChunkError):
        store.verify_all_chunks_streaming(
            verify_checksums=True, raise_on_error=True, expected_total_points=total_target
        )
    ver_bad = store.verify_all_chunks_streaming(
        verify_checksums=True, raise_on_error=False, expected_total_points=total_target
    )
    assert ver_bad["all_checksums_verified"] is False
    assert k39.id_str in ver_bad["corrupted_chunks"]

    # Restore #39, delete #27 -> must report manifest_complete=False
    p39.write_bytes(orig)
    store.chunk_path(ChunkKey(27, 0, 0)).unlink()
    ver_miss = store.verify_all_chunks_streaming(
        verify_checksums=True, raise_on_error=False, expected_total_points=total_target
    )
    assert ver_miss["all_checksums_verified"] is False
    assert ver_miss["manifest_complete"] is False


# ---------------------------------------------------------------------------
# spatial mapping-R04: Adversarial Fail-Closed Qualification Gate Mutation Matrix
# ---------------------------------------------------------------------------


def _build_valid_p81_payload_and_ref() -> tuple[dict[str, Any], dict[str, Any]]:
    meta = qualify_runtime.collect_qualification_metadata(qualify_mapping.DEFAULT_LOG)
    base = {
        "achieved_rate_hz": 1.4579,
        "render_p50_ms": 521.65,
        "render_p95_ms": 887.73,
        "geometry_p50_ms": 1596.17,
        "geometry_p95_ms": 2075.59,
    }

    def _cohort(prefix: str, spatial: bool) -> dict[str, Any]:
        def _reps(tag: str, hz: float) -> list[dict[str, Any]]:
            return [
                {
                    "run_dir": f"runs/{prefix}_{tag}_r{i}",
                    "ticks": 319,
                    "achieved_rate_hz": hz,
                    "render_p50_ms": 270.0,
                    "render_p95_ms": 310.0,
                    "geometry_p50_ms": 720.0,
                    "geometry_p95_ms": 820.0,
                    "cuda_reserved_mib": 11500.0,
                    "conservation_ok": True,
                    "skipped": 0,
                    "spatial_enabled": spatial,
                    "residency_errors": 0,
                }
                for i in (1, 2, 3)
            ]

        out = {
            "p61_baseline": dict(base),
            "cold_start_full_319": {
                "repeats": _reps("cold", 2.25),
                "video_frames": 319,
                "video_readable": True,
                "world_export": {"ply_exists": True, "world_points": 14_060_000},
                "video_parity_vs_p61": {"psnr_mean": 33.5, "ssim_mean": 0.96},
            },
            "engine_only_warm_319": {"repeats": _reps("eng", 2.35)},
            "full_output_warm_319": {
                "repeats": _reps("full", 2.28),
                "video_frames": 319,
                "video_readable": True,
                "world_export": {"ply_exists": True, "world_points": 14_060_000},
                "video_parity_vs_p61": {"psnr_mean": 33.5, "ssim_mean": 0.96},
            },
        }
        if spatial:
            for k in ("cold_start_full_319", "full_output_warm_319"):
                out[k]["spatial_export"] = {
                    "world_verify": {"all_checksums_verified": True, "manifest_complete": True},
                    "streaming_ply": {"points": 14_060_000},
                }
            out["adaptive_lod_319"] = {
                "ticks": 319,
                "conservation_ok": True,
                "cuda_reserved_mib": 10800.0,
                "video_readable": True,
                "spatial_enabled": True,
                "residency_errors": 0,
            }
            out["save_reload_continue_ply"] = {
                "conservation_ok": True,
                "world_verify": {"all_checksums_verified": True, "manifest_complete": True},
                "streaming_ply": {"points": 14_060_000},
            }
        return out

    matched = _cohort("leg", spatial=False)
    native_sp = _cohort("nat", spatial=True)
    p71_ref = {"matched_319": copy.deepcopy(matched)}

    cs = {
        "oracle_100_repeats": [
            {
                "run_dir": f"runs/c100_{i}",
                "achieved_rate_hz": 2.4,
                "cuda_reserved_mib": 9000.0,
                "conservation_ok": True,
            }
            for i in (1, 2, 3)
        ],
        "cuda_vs_torch_40_parity": {"ssim_mean": 0.998},
    }
    for ck in (
        "oracle_40_sync_cuda",
        "oracle_40_sync_torch",
        "oracle_40_async",
        "camera_40_sync",
        "camera_40_async",
        "camera_100_async",
        "stress_160_start0",
        "stress_160_start8",
        "realtime_adaptive_319",
    ):
        cs[ck] = {"conservation_ok": True, "cuda_reserved_mib": 9200.0}

    payload = {
        "metadata": meta,
        "matched_319": matched,
        "native_spatial_319": native_sp,
        "core_scenarios": cs,
        "p8_chunked_av2": {
            "chunked_40_quality_preserving": {"conservation_ok": True, "cuda_reserved_mib": 9000.0},
            "chunked_40_adaptive_lod": {"conservation_ok": True, "cuda_reserved_mib": 8800.0},
            "chunked_40_continue_build": {"conservation_ok": True, "cuda_reserved_mib": 9100.0},
            "chunked_100": {"conservation_ok": True, "cuda_reserved_mib": 9500.0},
            "chunked_100_spatial_residency": {
                "total_chunks": 24,
                "total_points": 2_500_000,
                "l1_gpu_bytes": 120_000_000,
                "l1_gpu_budget_bytes": 384 * 1024 * 1024,
                "l2_cpu_bytes": 160_000_000,
                "l2_cpu_budget_bytes": 1024 * 1024 * 1024,
                "errors": [],
            },
            "chunked_vs_legacy_40_parity": {"ssim_mean": 0.996},
            "streaming_ply_export": {"points": 3_000_000},
            "world_qp_verify": {"all_checksums_verified": True, "manifest_complete": True},
        },
        "lod_comparison": {
            "quality_preserving": {"render_p50_ms": 12.0, "gaussians_rendered": 100000},
            "adaptive_lod": {
                "render_p50_ms": 8.0,
                "coarse_selected": 4,
                "gaussians_rendered": 45000,
            },
        },
        "fault_suite": {"all_passed": True},
        "capacity_100m": {
            "actual_points_stored": 100_000_000,
            "chunks_count": 400,
            "chunks_verified": 400,
            "all_chunks_verified": True,
            "manifest_complete": True,
            "unique_chunks_ok": True,
            "off_sample_corruption_detected": True,
            "zero_data_loss": True,
            "zero_errors": True,
            "l1_gpu_budget_mib": 384.0,
            "l1_gpu_peak_mib": 210.0,
            "l1_within_budget": True,
            "l2_cpu_budget_mib": 512.0,
            "l2_cpu_peak_mib": 480.0,
            "l2_within_budget": True,
        },
        "soak": {
            "actual_minutes": 30.5,
            "segments_completed": 10,
            "max_reserved_mib": 11200.0,
            "first_post_alloc_mib": 50.0,
            "last_post_alloc_mib": 50.0,
            "all_conservation_ok": True,
            "world_integrity_verified": True,
            "zero_residency_errors": True,
        },
    }
    return payload, p71_ref


def run_adversarial_gate_suite() -> dict[str, Any]:
    """Execute full adversarial mutation suite and verify every mutated payload is rejected."""
    base_payload, p71_ref = _build_valid_p81_payload_and_ref()
    # Intentionally call without expected_metadata to prove independent host provenance enforcement!
    g_valid = qualify_mapping.evaluate_p8_gates(base_payload, p71_ref=p71_ref)
    assert g_valid["passed"] is True, g_valid["failures"]

    cases: list[tuple[str, Any, Any]] = []

    def _case(name: str, mut_fn) -> None:
        p = copy.deepcopy(base_payload)
        ref = copy.deepcopy(p71_ref)
        mode = mut_fn(p, ref)
        res = qualify_mapping.evaluate_p8_gates(
            p,
            p71_ref=(None if mode == "no_p71" else ref),
            mode=("partial" if mode == "partial" else "full"),
        )
        cases.append((name, res["passed"], res["failures"][:3]))

    _case("empty_payload", lambda p, r: p.clear())
    _case("delete_lod_comparison", lambda p, r: p.pop("lod_comparison"))
    _case(
        "delete_chunked_40_adaptive_lod",
        lambda p, r: p["p8_chunked_av2"].pop("chunked_40_adaptive_lod"),
    )
    _case(
        "delete_chunked_100_spatial_residency",
        lambda p, r: p["p8_chunked_av2"].pop("chunked_100_spatial_residency"),
    )
    _case(
        "soak_world_integrity_false",
        lambda p, r: p["soak"].__setitem__("world_integrity_verified", False),
    )
    _case(
        "soak_residency_errors_false",
        lambda p, r: p["soak"].__setitem__("zero_residency_errors", False),
    )
    _case(
        "capacity_100m_gpu_budget_exceeded",
        lambda p, r: p["capacity_100m"].__setitem__("l1_gpu_peak_mib", 500.0),
    )
    _case(
        "capacity_100m_cpu_budget_exceeded",
        lambda p, r: p["capacity_100m"].__setitem__("l2_cpu_peak_mib", 600.0),
    )
    _case(
        "chunked_100_gpu_budget_exceeded",
        lambda p, r: p["p8_chunked_av2"]["chunked_100_spatial_residency"].__setitem__(
            "l1_gpu_bytes", 999 * 1024 * 1024
        ),
    )
    _case(
        "unrelated_git_commit", lambda p, r: p["metadata"].__setitem__("git_commit", "deadbeef" * 5)
    )
    _case(
        "mismatched_config_sha256",
        lambda p, r: p["metadata"].__setitem__("config_sha256_lf", "0" * 64),
    )
    _case("missing_p71_reference", lambda p, r: "no_p71")
    _case(
        "nan_metric_injection",
        lambda p, r: p["matched_319"]["engine_only_warm_319"]["repeats"][0].__setitem__(
            "achieved_rate_hz", float("nan")
        ),
    )
    _case(
        "inf_metric_injection",
        lambda p, r: p["native_spatial_319"]["full_output_warm_319"]["repeats"][0].__setitem__(
            "render_p50_ms", float("inf")
        ),
    )
    _case(
        "duplicate_repeat_run_dir",
        lambda p, r: p["native_spatial_319"]["engine_only_warm_319"]["repeats"][1].__setitem__(
            "run_dir", p["native_spatial_319"]["engine_only_warm_319"]["repeats"][0]["run_dir"]
        ),
    )
    _case("partial_mode_cannot_pass", lambda p, r: "partial")
    _case("missing_native_spatial_319", lambda p, r: p.pop("native_spatial_319"))
    _case(
        "capacity_off_sample_corrupt_false",
        lambda p, r: p["capacity_100m"].__setitem__("off_sample_corruption_detected", False),
    )
    _case(
        "capacity_partial_checksum_verify",
        lambda p, r: p["capacity_100m"].__setitem__("chunks_verified", 24),
    )

    results = {}
    all_rejected = True
    for name, passed, sample_failures in cases:
        rejected = not bool(passed)
        if not rejected:
            all_rejected = False
        results[name] = {"rejected": rejected, "sample_failures": sample_failures}

    return {"valid_baseline_passed": True, "all_mutations_rejected": all_rejected, "cases": results}


def test_p8_1_r04_fail_closed_adversarial_gates_and_crlf_lf(tmp_path):
    summary = run_adversarial_gate_suite()
    assert summary["valid_baseline_passed"] is True
    assert summary["all_mutations_rejected"] is True, summary

    # Canonical CRLF vs LF config hash independence
    lf_f = tmp_path / "cfg_lf.yaml"
    crlf_f = tmp_path / "cfg_crlf.yaml"
    lf_f.write_bytes(b"width: 1280\nheight: 720\ngeometry_hz: 6\n")
    crlf_f.write_bytes(b"width: 1280\r\nheight: 720\r\ngeometry_hz: 6\r\n")
    assert qualify_runtime._config_canonical_digest(
        lf_f
    ) == qualify_runtime._config_canonical_digest(crlf_f)
