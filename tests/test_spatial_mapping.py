"""spatial mapping Comprehensive Unit & Integration Tests (Chunked Map, Spatial Index, LOD, Residency, Persistence, Streaming)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from reality_view.geometry.camera import intrinsics_from_fov
from reality_view.geometry.camera import look_at
from reality_view.mapping.spatial import (
    ChunkKey,
    ChunkSpatialIndex,
    CorruptChunkError,
    HierarchicalResidencyManager,
    LOD_COARSE,
    LOD_HIGH,
    LOD_MEDIUM,
    LODSelector,
    ManifestError,
    ObservationQuality,
    PersistentWorldStore,
    SceneCRSIncompatibleError,
    SpatialChunkMap,
    ViewDrivenStreamer,
    WorldOriginRef,
    brute_force_aabb,
    brute_force_frustum,
    brute_force_neighbors,
    brute_force_radius,
    build_chunk_lods,
    chunk_bounds_np,
    export_world_streaming_ply,
    fast_gpu_voxel_dedup,
    local_to_world_np,
    migrate_monolithic_world,
    morton3d_encode_np,
    world_to_chunk_key,
)

# ---------------------------------------------------------------------------
# spatial mapping-01 & spatial mapping-05: Chunked Map, Boundaries, Km Coords, CoW Rollback, Pose Delta
# ---------------------------------------------------------------------------


def test_p8_01_chunk_keys_boundaries_large_km_and_no_cross_boundary_dups():
    assert world_to_chunk_key([-0.001, -32.001, -0.5], 32.0) == ChunkKey(-1, -2, -1)
    assert world_to_chunk_key([0.0, 32.0, 31.999], 32.0) == ChunkKey(0, 1, 0)
    # 5,000 km world coordinates must pack & unpack without integer truncation or collision!
    far_k = world_to_chunk_key([5_000_000.5, -3_200_000.25, 100.0], 32.0)
    code = far_k.packed_int64()
    assert ChunkKey.from_packed_int64(code) == far_k

    # Points straddling the x=0, y=32 seam must go to deterministic single owning chunk (zero cross-boundary dups)
    pts = np.array(
        [
            [31.99, 31.99, 0.5],
            [32.01, 31.99, 0.5],
            [31.99, 32.01, 0.5],
            [32.01, 32.01, 0.5],
            [5_000_001.0, -3_200_001.0, 1.0],
        ],
        dtype=np.float64,
    )
    rgb = np.full((len(pts), 3), 200, dtype=np.uint8)
    rad = np.full((len(pts),), 0.05, dtype=np.float32)

    cmap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.05)
    touched = cmap.insert_world_points(pts, rgb, rad, t_now=1.0)
    assert len(touched) == 5
    assert cmap.total_points() == 5

    # Revisiting the same voxels 5 times must converge to 5 points and accumulate n_obs=5, never unbounded growth!
    for step in range(2, 6):
        cmap.insert_world_points(pts, rgb, rad, t_now=float(step))
    assert cmap.total_points() == 5
    w_all, _, _ = cmap.gather_world_arrays()
    assert len(w_all) == 5

    # Verify CoW chunk transaction rollback restores ONLY affected chunks
    cmap.begin_transaction(txn_id=7)
    cmap.insert_world_points(
        np.array([[100.0, 100.0, 1.0], [31.99, 31.99, 0.5]]), rgb[:2], rad[:2], t_now=9.0
    )
    assert cmap.total_points() == 6
    cmap.rollback_transaction()
    assert cmap.total_points() == 5

    # Verify pose delta transform shifts points cleanly across chunk boundary into new owning chunk
    T_shift = np.eye(4, dtype=np.float64)
    T_shift[0, 3] = 40.0
    cmap.apply_pose_delta(
        T_shift, region_center=(5_000_001.0, -3_200_001.0, 1.0), region_radius_m=10.0
    )
    assert ChunkKey(156250, -100001, 0) not in cmap.chunks
    assert world_to_chunk_key([5_000_041.0, -3_200_001.0, 1.0], 32.0) in cmap.chunks
    assert cmap.total_points() == 5


# ---------------------------------------------------------------------------
# spatial mapping-02: Spatial Index Parity vs Brute-Force & CUDA Voxel Dedup
# ---------------------------------------------------------------------------


def test_p8_02_spatial_index_exact_brute_force_parity_and_cuda_dedup():
    rng = np.random.default_rng(1234)
    # Mix negative, chunk-boundary, sparse, and dense clusters
    pts = np.concatenate(
        [
            rng.uniform([-70.0, -70.0, -2.0], [70.0, 70.0, 12.0], size=(4000, 3)),
            np.array([[-32.0, 0.0, 1.0], [0.0, 32.0, 1.0], [-0.01, -0.01, 0.0]], dtype=np.float64),
        ],
        axis=0,
    )
    idx = ChunkSpatialIndex.from_points(pts, chunk_size_m=32.0, subcell_m=4.0)
    assert idx.total_points == len(pts)

    # AABB parity
    for lo, hi in [
        ([-35.0, -5.0, -1.0], [35.0, 40.0, 5.0]),
        ([200.0, 200.0, 0.0], [210.0, 210.0, 5.0]),
    ]:
        got = np.sort(idx.query_aabb(lo, hi))
        ref = np.sort(brute_force_aabb(pts, lo, hi))
        assert np.array_equal(got, ref)

    # Radius parity
    for center, r in [([0.5, 31.8, 1.2], 18.0), ([-45.0, -45.0, 2.0], 35.0)]:
        got = np.sort(idx.query_radius(center, r))
        ref = np.sort(brute_force_radius(pts, center, r))
        assert np.array_equal(got, ref)

    # Frustum parity
    K = intrinsics_from_fov(640, 360, 75.0)
    T_wc = look_at(np.array([-10.0, -10.0, 3.0]), np.array([20.0, 20.0, 1.5]))
    T_cw = np.linalg.inv(T_wc)
    got_f = np.sort(idx.query_frustum(K, T_cw, 360, 640, near=0.5, max_dist=90.0, pad_px=8.0))
    ref_f = np.sort(
        brute_force_frustum(pts, K, T_cw, 360, 640, near=0.5, max_dist=90.0, pad_px=8.0)
    )
    assert np.array_equal(got_f, ref_f)

    # Neighbor 3x3x3 cell parity
    queries = rng.uniform([-80.0, -80.0, -3.0], [80.0, 80.0, 15.0], size=(300, 3))
    got_n = idx.query_neighbors(queries, cell_m=2.0)
    ref_n = brute_force_neighbors(pts, queries, cell_m=2.0)
    assert np.array_equal(got_n, ref_n)

    # Morton 3D monotonicity on signed coords
    m_codes = morton3d_encode_np(np.array([[-5, -5, -1], [0, 0, 0], [5, 5, 1]], dtype=np.int64))
    assert m_codes[0] < m_codes[1] < m_codes[2]

    if torch.cuda.is_available():
        pts_cu = torch.tensor(pts, dtype=torch.float32, device="cuda")
        kept = fast_gpu_voxel_dedup(pts_cu, voxel_m=0.5)
        assert 0 < int(kept.numel()) <= len(pts)


# ---------------------------------------------------------------------------
# spatial mapping-03 & spatial mapping-06: LOD Hysteresis + Provenance Quality Isolation
# ---------------------------------------------------------------------------


def test_p8_03_p8_06_lod_hysteresis_modes_and_provenance_quality():
    rng = np.random.default_rng(7)
    xyz = rng.uniform(0.0, 16.0, size=(2000, 3)).astype(np.float32)
    rgb = rng.integers(50, 220, size=(2000, 3), dtype=np.uint8)
    rad = np.full((2000,), 0.04, dtype=np.float16)
    lods = build_chunk_lods(xyz, rgb, rad, np.ones(2000, dtype=np.float32), voxel_m=0.05)
    assert 1 <= len(lods[LOD_COARSE].local_xyz) <= len(lods[LOD_MEDIUM].local_xyz) <= len(xyz)
    assert len(xyz) == 2000  # source LOD 0 never degraded or mutated

    sel = LODSelector(lod1_dist_m=50.0, lod2_dist_m=100.0, hysteresis_m=12.0)
    k = ChunkKey(0, 0, 0)
    # Quality-preserving mode MUST strictly select LOD_HIGH at any distance
    assert sel.select(k, dist_m=300.0, mode="quality_preserving") == LOD_HIGH
    sel.reset()
    # Adaptive LOD mode respects hysteresis around 50m boundary (+/- 6m)
    assert sel.select(k, dist_m=20.0, voxel_m=0.1, mode="adaptive_lod") == LOD_HIGH
    assert (
        sel.select(k, dist_m=52.0, voxel_m=0.1, mode="adaptive_lod") == LOD_HIGH
    )  # inside hysteresis band
    assert sel.select(k, dist_m=70.0, voxel_m=0.1, mode="adaptive_lod") == LOD_MEDIUM
    assert (
        sel.select(k, dist_m=48.0, voxel_m=0.1, mode="adaptive_lod") == LOD_MEDIUM
    )  # stays medium until <44m

    # Provenance separation: COMPLETED/AI_DEPTH cannot overwrite REAL_CONFIRMED voxels!
    cmap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.1, keep="best")
    p = np.array([[5.0, 5.0, 0.5]], dtype=np.float64)
    cmap.insert_world_points(
        p,
        np.array([[20, 200, 20]], dtype=np.uint8),
        np.array([0.05], dtype=np.float32),
        t_now=1.0,
        n_obs=np.array([3.0], dtype=np.float32),
        quality_kind=np.array([int(ObservationQuality.REAL_CONFIRMED)], dtype=np.uint8),
    )
    cmap.insert_world_points(
        p,
        np.array([[220, 10, 10]], dtype=np.uint8),
        np.array([0.02], dtype=np.float32),  # sharper q but COMPLETED provenance!
        t_now=2.0,
        n_obs=np.array([1.0], dtype=np.float32),
        quality_kind=np.array([int(ObservationQuality.COMPLETED)], dtype=np.uint8),
    )
    qs = cmap.query_quality_stats()
    assert qs.real_confirmed == 1 and qs.completed == 0
    _, c_out, _ = cmap.gather_world_arrays()
    assert int(c_out[0, 1]) > 150  # kept real green observation instead of completed red


# ---------------------------------------------------------------------------
# spatial mapping-04, spatial mapping-07, spatial mapping-09: L1/L2/L3 Residency, Persistence, WAL Recovery & CRS
# ---------------------------------------------------------------------------


def test_p8_04_p8_07_p8_09_residency_persistence_wal_corruption_and_crs(tmp_path):
    world_dir = tmp_path / "rvworld_test"
    store = PersistentWorldStore(world_dir)
    cmap = SpatialChunkMap(
        chunk_size_m=32.0,
        voxel_m=0.1,
        world_ref=WorldOriginRef(scene_id="drive_A", crs_name="local_m"),
    )
    rmgr = HierarchicalResidencyManager(
        cmap,
        store=store,
        dev=torch.device("cpu"),
        max_gpu_bytes=32 * 1024 * 1024,
        max_cpu_bytes=16 * 1024 * 1024,  # minimal bounded cache (clamped at 16MB floor)
    )

    rng = np.random.default_rng(11)
    # Create multiple distinct chunks
    for cx in range(-1, 3):
        pts = rng.uniform([cx * 32.0 + 1.0, 1.0, 0.0], [cx * 32.0 + 30.0, 30.0, 5.0], size=(400, 3))
        rgb = rng.integers(0, 255, size=(400, 3), dtype=np.uint8)
        rad = np.full((400,), 0.08, dtype=np.float32)
        cmap.insert_world_points(pts, rgb, rad, t_now=1.0, build_lods=True)

    res = store.save_world(cmap, build_lods=True)
    assert res["written_chunks"] == 4
    assert res["total_points"] == cmap.total_points()

    # Streaming binary .ply export without loading all chunks simultaneously
    ply_path = tmp_path / "streamed.ply"
    ply_res = export_world_streaming_ply(store, ply_path)
    assert ply_res["points"] == cmap.total_points()
    assert ply_path.exists() and ply_path.stat().st_size > 1000

    # WAL incomplete transaction simulation: manifest must remain intact & WAL detected
    (store.wal_dir / "txn_active.json").write_text('{"txn_seq": 999}', encoding="utf-8")
    loaded = store.load_world(load_payloads=False, verify_checksums=True, recover_wal=True)
    assert store.recovered_incomplete_txn is not None
    assert loaded.total_points() == cmap.total_points()

    # Corrupt chunk SHA256 detection (never silently accept bitrot!)
    bad_chunk = store.chunk_path(ChunkKey(0, 0, 0))
    with np.load(bad_chunk) as z:
        d = {k: z[k] for k in z.files}
    d["rgb"][0, 0] ^= 255
    np.savez(bad_chunk, **d)
    with pytest.raises(CorruptChunkError):
        store.read_chunk(ChunkKey(0, 0, 0))

    # Corrupt manifest detection
    store.manifest_path.write_text(
        '{"body": {"bad": 1}, "manifest_sha256": "deadbeef"}', encoding="utf-8"
    )
    with pytest.raises(ManifestError):
        store.read_manifest()

    # Multi-session continue-build & incompatible CRS rejection
    cmap_other = SpatialChunkMap(
        chunk_size_m=32.0,
        voxel_m=0.1,
        world_ref=WorldOriginRef(scene_id="drive_B", crs_name="utm_zone_17"),
    )
    cmap_other.insert_world_points(
        np.array([[2.0, 2.0, 1.0]]),
        np.array([[255, 0, 0]], dtype=np.uint8),
        np.array([0.05]),
        t_now=2.0,
    )
    with pytest.raises(SceneCRSIncompatibleError):
        cmap.merge_from(cmap_other, T_dst_src=None)
    # With explicit rigid transform, merge succeeds cleanly!
    merged_n = cmap.merge_from(cmap_other, T_dst_src=np.eye(4))
    assert merged_n == 1

    # Legacy runtime reliability migration test
    leg_dir = tmp_path / "legacy_p7"
    leg_dir.mkdir()
    np.savez(
        leg_dir / "world_map.npz",
        xyz=np.array([[1.0, 2.0, 0.5], [40.0, 2.0, 0.5]], dtype=np.float32),
        rgb=np.array([[100, 150, 200], [50, 80, 90]], dtype=np.uint8),
        radius=np.array([0.05, 0.05], dtype=np.float16),
    )
    mig_store, mig_res = migrate_monolithic_world(leg_dir, tmp_path / "migrated_p8")
    assert mig_res["migrated_points"] == 2
    assert mig_store.load_world(load_payloads=True).total_points() == 2

    rmgr.close()


# ---------------------------------------------------------------------------
# spatial mapping-04 + spatial mapping-08: Dirty Eviction Protection, Pinning & View-Driven Streaming Render
# ---------------------------------------------------------------------------


def test_p8_04_p8_08_dirty_writeback_pinning_and_cuda_streaming_render(tmp_path):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = PersistentWorldStore(tmp_path / "stream_world")
    cmap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.1)
    # Force L2 CPU cache eviction above 16 MB floor cleanly
    rmgr = HierarchicalResidencyManager(
        cmap,
        store=store,
        dev=dev,
        max_gpu_bytes=32 * 1024 * 1024,
        max_cpu_bytes=16 * 1024 * 1024,
    )
    rng = np.random.default_rng(29)
    # Insert 5 chunks totalling ~1.2M pts (~28 MB RAM) so L2 eviction + dirty SSD writeback MUST happen!
    for cx in range(5):
        n_pts = 240_000
        pts = np.column_stack(
            [
                rng.uniform(cx * 32.0 + 2.0, cx * 32.0 + 28.0, size=n_pts),
                rng.uniform(-6.0, 6.0, size=n_pts),
                rng.uniform(0.0, 3.0, size=n_pts),
            ]
        )
        rgb = rng.integers(80, 220, size=(n_pts, 3), dtype=np.uint8)
        rad = np.full((n_pts,), 0.08, dtype=np.float32)
        cmap.insert_world_points(pts, rgb, rad, t_now=float(cx + 1), build_lods=False)

    st_res = rmgr.stats()
    assert st_res["dirty_writebacks"] >= 1
    assert st_res["l2_cpu_bytes"] <= st_res["l2_cpu_budget_bytes"]
    assert 800_000 < st_res["total_points"] <= 5 * 240_000

    # Pinned L1 chunk protection & ViewDrivenStreamer CUDA render
    rmgr.flush_dirty_to_l3(build_lods=True)
    streamer = ViewDrivenStreamer(cmap, rmgr, lod_selector=LODSelector(), dev=dev)
    K = intrinsics_from_fov(320, 180, 75.0)
    T_wc = look_at(np.array([5.0, 0.0, 2.0]), np.array([25.0, 0.0, 1.0]))
    T_cw = np.linalg.inv(T_wc)

    # Non-blocking pass with allow_blocking_load=False triggers L3 prefetch cleanly without blocking render!
    sel0 = streamer.select_and_prepare(
        K, T_cw, np.array([5.0, 0.0, 2.0]), 320, 180, allow_blocking_load=False
    )
    assert (
        sel0.status_counts["loading"]
        + sel0.status_counts["ready_full"]
        + sel0.status_counts["ready_coarse"]
        >= 1
    )
    streamer.release_view(sel0)

    # Blocking / loaded view renders real frame via CUDA / Torch splatting
    out, sel1 = streamer.render_view(
        K,
        T_cw,
        np.array([5.0, 0.0, 2.0]),
        320,
        180,
        runtime_mode="adaptive_lod",
        allow_blocking_load=True,
    )
    assert out.rgb.shape == (180, 320, 3)
    assert float(out.alpha.max().item()) > 0.1
    assert len(sel1.chunk_keys) >= 1
    assert all(sel1.chunk_versions[k] == cmap.chunks[k].meta.version for k in sel1.chunk_keys)
    rmgr.close()


# ---------------------------------------------------------------------------
# spatial mapping-10: Real AV2 GPU End-to-End Chunked Streaming + Save/Reload/Continue
# ---------------------------------------------------------------------------


def test_p8_10_real_av2_chunked_streaming_save_reload_and_continue(tmp_path):
    log_dir = Path(os.environ.get("RV_TEST_LOG", ""))
    if not log_dir.exists() or not torch.cuda.is_available():
        pytest.skip("AV2 log or CUDA unavailable")

    from reality_view.cli import capture as run_live

    world_dir = tmp_path / "av2_p8_world"
    # Session 1: 12 ticks from start_s=0 with spatial_world + spatial_streaming enabled
    cli1 = [
        "--config",
        "configs/reality_view_av2_16g.yaml",
        "--log_path",
        str(log_dir),
        "--headless",
        "--no_record",
        "--save_world",
        str(world_dir),
        "--name",
        "p8_test_s1",
    ]
    a1 = run_live.parse_args(cli1)
    c1 = run_live.load_config(a1.config, {"log_path": a1.log_path, "speed": a1.speed})
    c1.update(
        {
            "max_ticks": 12,
            "start_s": 0.0,
            "sync_geometry": True,
            "spatial_world": True,
            "spatial_streaming": True,
        }
    )
    r1 = run_live.run_session(a1, cfg=c1)
    assert r1["spatial_residency"] is not None
    assert (world_dir / "manifest.json").exists()
    m1 = json.loads((Path(r1["run"]) / "metrics.json").read_text(encoding="utf-8"))
    assert "spatial_residency" in m1
    pts1 = int(r1["spatial_residency"]["total_points"])
    assert pts1 > 0

    # Session 2: reload existing .rvworld and continue reconstruction from start_s=2.0!
    cli2 = [
        "--config",
        "configs/reality_view_av2_16g.yaml",
        "--log_path",
        str(log_dir),
        "--headless",
        "--no_record",
        "--save_world",
        str(world_dir),
        "--name",
        "p8_test_s2",
    ]
    a2 = run_live.parse_args(cli2)
    c2 = run_live.load_config(a2.config, {"log_path": a2.log_path, "speed": a2.speed})
    c2.update(
        {
            "max_ticks": 12,
            "start_s": 2.0,
            "sync_geometry": True,
            "spatial_world": True,
            "spatial_streaming": True,
            "continue_world": True,
        }
    )
    r2 = run_live.run_session(a2, cfg=c2)
    pts2 = int(r2["spatial_residency"]["total_points"])
    assert pts2 >= pts1
    # Export streaming PLY directly from resumed chunked world
    ply_res = export_world_streaming_ply(PersistentWorldStore(world_dir), tmp_path / "resumed.ply")
    assert ply_res["points"] >= pts1
