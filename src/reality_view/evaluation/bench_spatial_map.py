#!/usr/bin/env python
"""spatial mapping-10 Spatial Index Microbenchmark & 100,000,000-Point Hierarchical Capacity Qualification (stored on E:)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.geometry.camera import intrinsics_from_fov, look_at
from reality_view.runtime.pipeline.telemetry import cpu_rss_peak_mib
from reality_view.mapping.spatial import (
    ChunkKey,
    ChunkSpatialIndex,
    HierarchicalResidencyManager,
    LOD_HIGH,
    LODSelector,
    ObservationQuality,
    PersistentWorldStore,
    SpatialChunkMap,
    ViewDrivenStreamer,
    brute_force_aabb,
    brute_force_radius,
    fast_gpu_voxel_dedup,
    local_to_world_np,
    morton3d_encode_np,
)


def _gpu_mb() -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    mib = 1024 * 1024
    return (
        round(float(torch.cuda.max_memory_allocated() / mib), 1),
        round(float(torch.cuda.max_memory_reserved() / mib), 1),
    )


def bench_spatial_scale(n_points: int, seed: int = 42) -> dict[str, Any]:
    """Benchmark index build, Morton key generation, local AABB/radius/frustum latency, and GPU fusion at N scale."""
    rng = np.random.default_rng(seed)
    chunk_size_m = 32.0
    # Spread corridor realistically along X so chunk culling scales like long-distance drives
    span_x = max(64.0, (float(n_points) / 250_000.0) * 32.0)
    xyz = np.empty((n_points, 3), dtype=np.float32)
    xyz[:, 0] = rng.uniform(0.0, span_x, size=n_points)
    xyz[:, 1] = rng.uniform(-32.0, 32.0, size=n_points)
    xyz[:, 2] = rng.uniform(-1.0, 12.0, size=n_points)

    # 1. Key generation (Morton 3D) timing
    t0 = time.perf_counter()
    ijk = np.floor(xyz[: min(n_points, 5_000_000)].astype(np.float64) / 0.05).astype(np.int64)
    _ = morton3d_encode_np(ijk)
    key_rate_mpts_s = (min(n_points, 5_000_000) / max(1e-6, time.perf_counter() - t0)) / 1e6
    key_ms_for_n = (float(n_points) / 1e6) / max(1e-6, key_rate_mpts_s) * 1e3

    # 2. Index construction
    t_b0 = time.perf_counter()
    subcell_m = 8.0 if n_points >= 50_000_000 else 4.0
    idx = ChunkSpatialIndex.from_points(xyz, chunk_size_m=chunk_size_m, subcell_m=subcell_m)
    build_ms = (time.perf_counter() - t_b0) * 1e3

    # 3. Query latency distribution (AABB, Radius, Chunk Frustum)
    q_xs = rng.uniform(10.0, max(20.0, span_x - 10.0), size=25)
    aabb_ms, rad_ms, fru_ms = [], [], []
    K = intrinsics_from_fov(1280, 720, 75.0)
    for qx in q_xs:
        lo = [qx - 12.0, -10.0, -0.5]
        hi = [qx + 12.0, 10.0, 6.0]
        ts = time.perf_counter()
        _ = idx.query_aabb(lo, hi)
        aabb_ms.append((time.perf_counter() - ts) * 1e3)

        ts = time.perf_counter()
        _ = idx.query_radius([qx, 0.0, 1.5], 14.0)
        rad_ms.append((time.perf_counter() - ts) * 1e3)

        T_wc = look_at(np.array([qx - 8.0, 0.0, 2.5]), np.array([qx + 25.0, 0.0, 1.0]))
        T_cw = np.linalg.inv(T_wc)
        ts = time.perf_counter()
        _ = idx.query_chunks_frustum(K, T_cw, 720, 1280, near=1.0, max_dist=120.0)
        fru_ms.append((time.perf_counter() - ts) * 1e3)

    # 4. Parity spot-check against brute force on small 200k slice
    if n_points <= 5_000_000:
        lo0 = [span_x * 0.4, -8.0, 0.0]
        hi0 = [span_x * 0.4 + 25.0, 8.0, 4.0]
        assert np.array_equal(
            np.sort(idx.query_aabb(lo0, hi0)), np.sort(brute_force_aabb(xyz, lo0, hi0))
        )
        c0 = [span_x * 0.5, 0.0, 1.5]
        assert np.array_equal(
            np.sort(idx.query_radius(c0, 12.0)), np.sort(brute_force_radius(xyz, c0, 12.0))
        )

    # 5. GPU voxel deduplication / fusion throughput on bounded active GPU batch
    fuse_mpts_s = 0.0
    if torch.cuda.is_available():
        batch_n = min(n_points, 2_000_000)
        pts_cu = torch.from_numpy(xyz[:batch_n]).cuda()
        torch.cuda.synchronize()
        tf0 = time.perf_counter()
        _ = fast_gpu_voxel_dedup(pts_cu, voxel_m=0.05)
        torch.cuda.synchronize()
        fuse_mpts_s = (batch_n / max(1e-6, time.perf_counter() - tf0)) / 1e6
        del pts_cu

    alloc_mb, res_mb = _gpu_mb()
    res = {
        "n_points": int(n_points),
        "synthetic_capacity_benchmark": True,
        "chunks": len(idx.chunks),
        "build_ms": round(build_ms, 2),
        "key_gen_ms_est": round(key_ms_for_n, 2),
        "key_rate_mpts_s": round(key_rate_mpts_s, 2),
        "aabb_query_ms": {
            "p50": round(float(np.percentile(aabb_ms, 50)), 3),
            "p95": round(float(np.percentile(aabb_ms, 95)), 3),
            "p99": round(float(np.percentile(aabb_ms, 99)), 3),
        },
        "radius_query_ms": {
            "p50": round(float(np.percentile(rad_ms, 50)), 3),
            "p95": round(float(np.percentile(rad_ms, 95)), 3),
            "p99": round(float(np.percentile(rad_ms, 99)), 3),
        },
        "visible_chunk_select_ms": {
            "p50": round(float(np.percentile(fru_ms, 50)), 3),
            "p95": round(float(np.percentile(fru_ms, 95)), 3),
            "p99": round(float(np.percentile(fru_ms, 99)), 3),
        },
        "gpu_fusion_mpts_s": round(fuse_mpts_s, 2),
        "cpu_rss_peak_mib": cpu_rss_peak_mib(),
        "cuda_alloc_mib": alloc_mb,
        "cuda_reserved_mib": res_mb,
    }
    del idx, xyz, ijk
    gc.collect()
    return res


def run_100m_hierarchical_capacity_test(
    world_dir: Path,
    target_points: int = 100_000_000,
    pts_per_chunk: int = 250_000,
    keep_world: bool = False,
) -> dict[str, Any]:
    """Build, persist on E:, index, randomly seek, stream via CUDA, and verify 100,000,000 Gaussians."""
    if world_dir.exists():
        shutil.rmtree(world_dir, ignore_errors=True)
    world_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(str(world_dir))
    free_gb = disk.free / (1024**3)
    if free_gb < 8.0:
        raise RuntimeError(
            f"Insufficient free space on {world_dir}: {free_gb:.2f} GB < 8 GB required"
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    # Explicit tight byte budgets proving GPU & CPU remain strictly bounded while world holds 100M pts on SSD
    max_gpu_bytes = 384 * 1024 * 1024
    max_cpu_bytes = 512 * 1024 * 1024
    cmap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.05)
    store = PersistentWorldStore(world_dir)
    rmgr = HierarchicalResidencyManager(
        cmap,
        store=store,
        dev=dev,
        max_gpu_bytes=max_gpu_bytes,
        max_cpu_bytes=max_cpu_bytes,
    )

    n_chunks = target_points // pts_per_chunk
    assert n_chunks * pts_per_chunk == target_points
    rng = np.random.default_rng(2026)

    # Generate & ingest 400 unique spatial chunks (250k distinct voxels each = 100,000,000 Gaussians!)
    # Use deterministic 500x500x1 grid (~0.06m spacing inside 32m chunk) so zero voxel collapse loses target count.
    gx, gy = np.meshgrid(
        np.linspace(0.5, 31.5, 500, dtype=np.float32), np.linspace(0.5, 31.5, 500, dtype=np.float32)
    )
    base_xy = np.column_stack([gx.ravel(), gy.ravel()])  # 250,000 unique cells >= 0.062m apart
    base_rad = np.full((pts_per_chunk,), 0.05, dtype=np.float16)

    max_l2_seen = 0
    for idx in range(n_chunks):
        cx = idx % 200
        cy = (idx // 200) - 1
        key = ChunkKey(cx, cy, 0)
        z_off = (0.2 + 0.01 * (idx % 10)) + rng.uniform(-0.02, 0.02, size=pts_per_chunk).astype(
            np.float32
        )
        loc_xyz = np.column_stack([base_xy[:, 0], base_xy[:, 1], z_off]).astype(np.float32)
        rgb = np.column_stack(
            [
                np.full(pts_per_chunk, (cx * 17) % 255, dtype=np.uint8),
                np.full(pts_per_chunk, 120 if cy < 0 else 180, dtype=np.uint8),
                rng.integers(40, 220, size=pts_per_chunk, dtype=np.uint8),
            ]
        )
        world_pts = local_to_world_np(
            loc_xyz, np.array([cx * 32.0, cy * 32.0, 0.0]), out_dtype=np.float64
        )
        # Direct chunk creation avoids float64 100M concatenation while using genuine SpatialChunkMap + L2->L3 pipeline
        from reality_view.mapping.spatial.chunk import ChunkPayload
        from reality_view.mapping.spatial.confidence import classify_observations_np

        nobs = np.full((pts_per_chunk,), 2.0, dtype=np.float32)
        q_f16 = np.full((pts_per_chunk,), 0.05, dtype=np.float16)
        t_arr = np.full((pts_per_chunk,), float(idx + 1), dtype=np.float64)
        far_b = np.zeros((pts_per_chunk,), dtype=bool)
        qk, qc = classify_observations_np(nobs, farflag=far_b, t_seen=t_arr)
        payload = ChunkPayload(
            local_xyz=loc_xyz,
            rgb=rgb,
            radius=base_rad.copy(),
            q=q_f16,
            n_obs=nobs,
            t_seen=t_arr,
            farflag=far_b,
            quality_kind=qk,
            confidence=qc,
        )
        cmap.chunks[key] = cmap._make_chunk(
            key, payload, prev_version=0, dirty=True, build_lods=False
        )
        rmgr.put_chunk_cpu(cmap.chunks[key])
        max_l2_seen = max(max_l2_seen, rmgr.stats()["l2_cpu_bytes"])

    # Flush remaining dirty chunks cleanly to L3 manifest
    rmgr.flush_dirty_to_l3(build_lods=False)
    build_persist_s = time.perf_counter() - t_start

    # Clear L2 and reload manifest-only from disk to verify SSD persistence & chunk index integrity
    rmgr.close()
    reloaded = store.load_world(load_payloads=False, verify_checksums=True)
    assert reloaded.total_points() == target_points
    assert len(reloaded.chunks) == n_chunks

    # R05: Full 100% streaming integrity verification across ALL 400 chunks in O(1-chunk) RAM
    full_verify = store.verify_all_chunks_streaming(
        verify_checksums=True,
        expected_total_points=target_points,
    )
    assert full_verify["all_checksums_verified"], full_verify
    assert full_verify["manifest_complete"], full_verify
    assert full_verify["unique_chunks_ok"], full_verify
    assert full_verify["conservation_ok"], full_verify
    assert int(full_verify["verified_chunks"]) == n_chunks

    # R05: Off-sample corruption detection (mutate chunk NOT in the 24-chunk sample, assert catch, then restore)
    off_sample_key = ChunkKey(199, 0, 0)
    off_p = store.chunk_path(off_sample_key)
    orig_bytes = off_p.read_bytes()
    off_sample_detected = False
    try:
        with np.load(off_p) as z:
            corrupt_data = {name: z[name].copy() for name in z.files}
        corrupt_data["rgb"][0, 0] ^= 255
        np.savez(off_p, **corrupt_data)
        bad_verify = store.verify_all_chunks_streaming(
            verify_checksums=True,
            raise_on_error=False,
            expected_total_points=target_points,
        )
        off_sample_detected = (not bool(bad_verify["all_checksums_verified"])) and (
            off_sample_key.id_str in bad_verify["corrupted_chunks"]
        )
        assert off_sample_detected, f"failed to detect off-sample chunk corruption: {bad_verify}"
    finally:
        off_p.write_bytes(orig_bytes)

    rmgr2 = HierarchicalResidencyManager(
        reloaded,
        store=store,
        dev=dev,
        max_gpu_bytes=max_gpu_bytes,
        max_cpu_bytes=max_cpu_bytes,
    )
    streamer = ViewDrivenStreamer(reloaded, rmgr2, lod_selector=LODSelector(), dev=dev)
    K = intrinsics_from_fov(640, 360, 75.0)

    # Random chunk access & SHA256 verification across 24 chunks
    rand_ms = []
    for k in [ChunkKey(i * 8, (i % 2) - 1, 0) for i in range(24)]:
        ts = time.perf_counter()
        p_loaded = rmgr2.acquire_chunk_cpu(k)
        rand_ms.append((time.perf_counter() - ts) * 1e3)
        assert p_loaded is not None and len(p_loaded) == pts_per_chunk

    # Continuous streaming trajectory along corridor with CUDA rendering + unload/reload
    stream_ms = []
    max_l1_seen = 0
    for step in range(40):
        x_cam = step * 140.0
        T_wc = look_at(np.array([x_cam, 0.0, 4.0]), np.array([x_cam + 40.0, 0.0, 0.5]))
        T_cw = np.linalg.inv(T_wc)
        ts = time.perf_counter()
        out, sel = streamer.render_view(
            K,
            T_cw,
            np.array([x_cam, 0.0, 0.0]),
            640,
            360,
            near=1.0,
            max_dist=140.0,
            runtime_mode="quality_preserving",
            allow_blocking_load=True,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        stream_ms.append((time.perf_counter() - ts) * 1e3)
        assert len(sel.chunk_keys) >= 1
        assert float(out.alpha.max().item()) > 0.05
        st_cur = rmgr2.stats()
        max_l1_seen = max(max_l1_seen, int(st_cur["l1_gpu_bytes"]))
        max_l2_seen = max(max_l2_seen, int(st_cur["l2_cpu_bytes"]))

    # Brute-force parity check on sampled chunk points
    sample_k = ChunkKey(10, 0, 0)
    p_s = rmgr2.acquire_chunk_cpu(sample_k)
    w_s = local_to_world_np(p_s.local_xyz, np.array([10 * 32.0, 0.0, 0.0]), out_dtype=np.float64)
    cidx = ChunkSpatialIndex.from_points(w_s, chunk_size_m=32.0, subcell_m=4.0)
    lo_t, hi_t = [325.0, 5.0, 0.0], [340.0, 20.0, 2.0]
    assert np.array_equal(
        np.sort(cidx.query_aabb(lo_t, hi_t)), np.sort(brute_force_aabb(w_s, lo_t, hi_t))
    )

    st_final = rmgr2.stats()
    alloc_mb, res_mb = _gpu_mb()
    l1_ok = max_l1_seen <= max_gpu_bytes
    l2_ok = max_l2_seen <= max_cpu_bytes
    assert (
        l1_ok and l2_ok
    ), f"Residency budget exceeded: L1={max_l1_seen}/{max_gpu_bytes}, L2={max_l2_seen}/{max_cpu_bytes}"
    summary = {
        "target_points": int(target_points),
        "actual_points_stored": int(reloaded.total_points()),
        "synthetic_capacity_benchmark": True,
        "chunks_count": len(reloaded.chunks),
        "world_dir": str(world_dir),
        "ssd_bytes": int(store.ssd_bytes()),
        "ssd_gib": round(store.ssd_bytes() / (1024**3), 3),
        "build_and_persist_s": round(build_persist_s, 2),
        "l1_gpu_budget_mib": round(max_gpu_bytes / (1024 * 1024), 1),
        "l1_gpu_peak_mib": round(max_l1_seen / (1024 * 1024), 1),
        "l2_cpu_budget_mib": round(max_cpu_bytes / (1024 * 1024), 1),
        "l2_cpu_peak_mib": round(max_l2_seen / (1024 * 1024), 1),
        "l1_within_budget": bool(l1_ok),
        "l2_within_budget": bool(l2_ok),
        "cuda_alloc_peak_mib": alloc_mb,
        "cuda_reserved_peak_mib": res_mb,
        "cpu_rss_peak_mib": cpu_rss_peak_mib(),
        "random_chunk_load_p50_ms": round(float(np.percentile(rand_ms, 50)), 2),
        "random_chunk_load_p95_ms": round(float(np.percentile(rand_ms, 95)), 2),
        "stream_render_p50_ms": round(float(np.percentile(stream_ms, 50)), 2),
        "stream_render_p95_ms": round(float(np.percentile(stream_ms, 95)), 2),
        "full_streaming_verify": full_verify,
        "all_chunks_verified": bool(full_verify["all_checksums_verified"]),
        "chunks_verified": int(full_verify["verified_chunks"]),
        "manifest_complete": bool(full_verify["manifest_complete"]),
        "unique_chunks_ok": bool(full_verify["unique_chunks_ok"]),
        "off_sample_corruption_detected": bool(off_sample_detected),
        "residency_stats": st_final,
        "streamer_stats": streamer.stats(),
        "zero_data_loss": bool(
            reloaded.total_points() == target_points and full_verify["conservation_ok"]
        ),
        "zero_errors": len(st_final["errors"]) == 0,
    }
    rmgr2.close()
    if not keep_world:
        shutil.rmtree(world_dir, ignore_errors=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "p8_capacity_summary.json"))
    ap.add_argument("--skip_100m_store", action="store_true")
    ap.add_argument("--keep_world", action="store_true")
    args = ap.parse_args()

    scales = [1_000_000, 5_000_000, 10_000_000, 50_000_000, 100_000_000]
    micro = []
    for n in scales:
        row = bench_spatial_scale(n)
        micro.append(row)
        print(f"[index {n // 1_000_000:3d}M]", json.dumps(row))

    cap_100m = None
    if not args.skip_100m_store:
        wdir = ROOT / "runs" / "p8_capacity_100m_rvworld"
        cap_100m = run_100m_hierarchical_capacity_test(wdir, keep_world=args.keep_world)
        print("[100M capacity]", json.dumps(cap_100m))

    payload = {
        "e_drive_free_gib": round(shutil.disk_usage(str(ROOT)).free / (1024**3), 2),
        "index_microbenchmarks": micro,
        "capacity_100m_hierarchical": cap_100m,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved capacity benchmark summary to {out_p}")


if __name__ == "__main__":
    main()
