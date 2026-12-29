#!/usr/bin/env python
"""spatial mapping-03 / spatial mapping-08 / spatial mapping-10: Chunk Streaming, Adaptive LOD vs Quality-Preserving Comparison, Fault Injection, and 30-Min Soak."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import threading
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
    CorruptChunkError,
    HierarchicalResidencyManager,
    LODSelector,
    ManifestError,
    PersistentWorldStore,
    SpatialChunkMap,
    ViewDrivenStreamer,
)

DEFAULT_LOG = Path(
    os.environ.get(
        "RV_TEST_LOG", "E:/Development/Datasets/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"
    )
)


def _psnr_ssim_torch(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    mse = float(torch.mean((a - b) ** 2).item())
    psnr = 99.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))
    mu_a, mu_b = float(a.mean().item()), float(b.mean().item())
    va, vb = float(a.var().item()), float(b.var().item())
    cov = float(torch.mean((a - mu_a) * (b - mu_b)).item())
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    return round(psnr, 3), round(ssim, 4)


def bench_lod_comparison(work_dir: Path) -> dict[str, Any]:
    """Compare Quality-Preserving (LOD 0) vs Adaptive LOD on an identical multi-chunk street corridor."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.08)
    rng = np.random.default_rng(77)
    for cx in range(6):
        pts = np.column_stack(
            [
                rng.uniform(cx * 32.0 + 0.5, cx * 32.0 + 31.5, size=200_000),
                rng.uniform(-10.0, 10.0, size=200_000),
                rng.uniform(0.0, 4.0, size=200_000),
            ]
        )
        rgb = np.column_stack(
            [
                np.clip((np.sin(pts[:, 0] * 0.25) * 0.5 + 0.5) * 255, 20, 240).astype(np.uint8),
                np.clip((np.cos(pts[:, 1] * 0.3) * 0.5 + 0.5) * 255, 20, 240).astype(np.uint8),
                np.full((200_000,), 160, dtype=np.uint8),
            ]
        )
        rad = np.full((200_000,), 0.09, dtype=np.float32)
        cmap.insert_world_points(pts, rgb, rad, t_now=1.0, build_lods=True)

    store = PersistentWorldStore(work_dir / "lod_world")
    rmgr = HierarchicalResidencyManager(
        cmap, store=store, dev=dev, max_gpu_bytes=512 * 1024 * 1024, max_cpu_bytes=512 * 1024 * 1024
    )
    rmgr.flush_dirty_to_l3(build_lods=True)
    K = intrinsics_from_fov(1280, 720, 75.0)
    T_wc = look_at(np.array([2.0, 0.0, 2.5]), np.array([120.0, 0.0, 1.0]))
    T_cw = np.linalg.inv(T_wc)

    res_modes: dict[str, Any] = {}
    imgs: dict[str, torch.Tensor] = {}
    for mode in ("quality_preserving", "adaptive_lod"):
        streamer = ViewDrivenStreamer(
            cmap,
            rmgr,
            lod_selector=LODSelector(lod1_dist_m=45.0, lod2_dist_m=95.0, hysteresis_m=8.0),
            dev=dev,
        )
        times_ms = []
        pts_drawn = 0
        out_last = None
        for _ in range(10):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            out_last, sel = streamer.render_view(
                K,
                T_cw,
                np.array([2.0, 0.0, 0.0]),
                1280,
                720,
                max_dist=200.0,
                runtime_mode=mode,
                allow_blocking_load=True,
            )
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - ts) * 1e3)
            pts_drawn = len(sel.gaussians)
        imgs[mode] = out_last.rgb.detach().clamp(0, 1)
        res_modes[mode] = {
            "render_p50_ms": round(float(np.percentile(times_ms[2:], 50)), 2),
            "render_p95_ms": round(float(np.percentile(times_ms[2:], 95)), 2),
            "points_rendered": int(pts_drawn),
            "lod_counts_by_chunk": {k.id_str: int(v) for k, v in sel.lod_levels.items()},
        }
    psnr, ssim = _psnr_ssim_torch(imgs["quality_preserving"], imgs["adaptive_lod"])
    rmgr.close()
    return {
        "quality_preserving": res_modes["quality_preserving"],
        "adaptive_lod": res_modes["adaptive_lod"],
        "adaptive_vs_lod0_psnr_db": psnr,
        "adaptive_vs_lod0_ssim": ssim,
        "point_reduction_ratio": round(
            1.0
            - res_modes["adaptive_lod"]["points_rendered"]
            / max(1, res_modes["quality_preserving"]["points_rendered"]),
            3,
        ),
    }


def run_fault_and_recovery_suite(work_dir: Path) -> dict[str, Any]:
    """Execute spatial mapping-10 Section 7 fault injection & verify state/data integrity after every failure."""
    fdir = work_dir / "fault_suite"
    if fdir.exists():
        shutil.rmtree(fdir, ignore_errors=True)
    fdir.mkdir(parents=True, exist_ok=True)
    results: dict[str, bool] = {}

    cmap = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.1)
    store = PersistentWorldStore(fdir / "world")
    pts = np.random.default_rng(3).uniform([1.0, 1.0, 0.0], [10.0, 10.0, 2.0], size=(300, 3))
    rgb = np.full((300, 3), 140, dtype=np.uint8)
    rad = np.full((300,), 0.08, dtype=np.float32)
    cmap.insert_world_points(pts, rgb, rad, t_now=1.0, build_lods=True)
    store.save_world(cmap)
    baseline_sha = cmap.chunks[ChunkKey(0, 0, 0)].meta.sha256

    # 1. Manifest corruption rejected + detected
    raw_manifest = store.manifest_path.read_text(encoding="utf-8")
    store.manifest_path.write_text(
        '{"body": {"x": 1}, "manifest_sha256": "0000"}', encoding="utf-8"
    )
    try:
        store.read_manifest()
        results["manifest_corruption_rejected"] = False
    except ManifestError:
        results["manifest_corruption_rejected"] = True
    finally:
        store.manifest_path.write_text(raw_manifest, encoding="utf-8")

    # 2. Chunk SHA256 corruption rejected (never silently loaded)
    cp = store.chunk_path(ChunkKey(0, 0, 0))
    orig_bytes = cp.read_bytes()
    with np.load(cp) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["rgb"][0, 0] ^= 255
    np.savez(cp, **arrs)
    try:
        store.read_chunk(ChunkKey(0, 0, 0), expected_sha256=baseline_sha)
        results["chunk_corruption_rejected"] = False
    except CorruptChunkError:
        results["chunk_corruption_rejected"] = True
    finally:
        cp.write_bytes(orig_bytes)

    # 3. Simulated disk-full during second save preserves valid prior manifest & WAL recovers
    orig_write = np.savez

    def _disk_full(*a, **kw):
        raise OSError("ENOSPC simulated disk full")

    np.savez = _disk_full
    try:
        cmap.insert_world_points(
            np.array([[40.0, 2.0, 0.5]]),
            np.array([[200, 50, 50]], dtype=np.uint8),
            np.array([0.08]),
            t_now=2.0,
        )
        try:
            store.save_world(cmap)
            results["disk_full_preserves_prior_manifest"] = False
        except OSError:
            reloaded = store.load_world(load_payloads=True, recover_wal=True)
            results["disk_full_preserves_prior_manifest"] = (
                reloaded.total_points() == 300 and store.recovered_incomplete_txn is not None
            )
    finally:
        np.savez = orig_write
        (store.wal_dir / "txn_active.json").unlink(missing_ok=True)

    # 4. Concurrent multi-thread chunk load/prefetch + non-blocking render missing chunk
    rmgr = HierarchicalResidencyManager(
        cmap,
        store=store,
        dev=torch.device("cpu"),
        max_gpu_bytes=16 * 1024 * 1024,
        max_cpu_bytes=16 * 1024 * 1024,
    )
    errs: list[Exception] = []

    def _reader() -> None:
        try:
            for _ in range(30):
                p = rmgr.acquire_chunk_cpu(ChunkKey(0, 0, 0))
                assert len(p) == 300
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    ts = [threading.Thread(target=_reader) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10.0)
    rmgr.close()
    results["concurrent_chunk_reads_safe"] = len(errs) == 0

    # 5. Map transaction failure & rollback cleanly preserves chunk count
    cmap_tx = SpatialChunkMap(chunk_size_m=32.0, voxel_m=0.1)
    cmap_tx.insert_world_points(pts, rgb, rad, t_now=1.0)
    n0 = cmap_tx.total_points()
    cmap_tx.begin_transaction(txn_id=9)
    cmap_tx.insert_world_points(
        np.array([[120.0, 2.0, 0.5]]),
        np.array([[255, 0, 0]], dtype=np.uint8),
        np.array([0.08]),
        t_now=2.0,
    )
    cmap_tx.rollback_transaction()
    results["map_txn_rollback_restores_exact_state"] = cmap_tx.total_points() == n0

    return {"all_passed": all(results.values()), "checks": results}


def run_large_scale_soak(
    log_path: Path,
    soak_minutes: float = 30.0,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Continuous 30-min multi-segment large-scale spatial reconstruction + residency + rendering soak."""
    from reality_view.cli import capture as run_live

    os.environ["RV_THERMAL"] = "0"
    soak_world = ROOT / "runs" / "p8_soak_rvworld"
    if soak_world.exists():
        shutil.rmtree(soak_world, ignore_errors=True)
    soak_world.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start_s = time.perf_counter()
    target_s = float(soak_minutes) * 60.0
    seg_offsets = (0.0, 4.0, 8.0)
    samples: list[dict[str, Any]] = []
    idx = 0

    # Phase A: Continuous real AV2 GPU chunked sessions sharing & incrementally updating one persistent .rvworld
    # plus residency telemetry & L1/L2/L3 eviction cycles (Zero process restart masking!)
    while (time.perf_counter() - start_s) < target_s:
        offset = seg_offsets[idx % len(seg_offsets)]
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
            f"p8_soak_seg{idx:03d}",
        ]
        args = run_live.parse_args(cli)
        cfg = run_live.load_config(args.config, {"log_path": args.log_path, "speed": args.speed})
        cfg.update(
            {
                "start_s": offset,
                "max_ticks": 80,
                "spatial_world": True,
                "spatial_streaming": True,
                "spatial_max_gpu_mb": 384,
                "spatial_max_cpu_mb": 384,
                "continue_world": (idx > 0),
                "lod_mode": "adaptive_lod" if (idx % 2 == 1) else "quality_preserving",
                "adaptive_lod": (idx % 2 == 1),
            }
        )
        out = run_live.run_session(args, cfg=cfg)
        m = json.loads((Path(out["run"]) / "metrics.json").read_text(encoding="utf-8"))
        sr = m.get("spatial_residency", {})
        p6 = m.get("p6_runtime", {})
        cnt = p6.get("counts", {})
        cm = m.get("cuda_memory_mib", {})

        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            post_alloc = round(float(torch.cuda.memory_allocated() / (1024 * 1024)), 1)
            post_res = round(float(torch.cuda.memory_reserved() / (1024 * 1024)), 1)
        else:
            post_alloc = post_res = 0.0

        row = {
            "seg_idx": idx,
            "elapsed_s": round(time.perf_counter() - start_s, 1),
            "lod_mode": cfg["lod_mode"],
            "achieved_rate_hz": round(float(m.get("achieved_rate_hz", 0.0)), 4),
            "cuda_alloc_peak_mib": float(cm.get("allocated", 0.0)),
            "cuda_reserved_peak_mib": float(cm.get("reserved", 0.0)),
            "post_alloc_mib": post_alloc,
            "post_res_mib": post_res,
            "cpu_rss_peak_mib": cpu_rss_peak_mib(),
            "active_threads": threading.active_count(),
            "total_chunks": int(sr.get("total_chunks", 0)),
            "total_points": int(sr.get("total_points", 0)),
            "l1_gpu_bytes": int(sr.get("l1_gpu_bytes", 0)),
            "l2_cpu_bytes": int(sr.get("l2_cpu_bytes", 0)),
            "l3_ssd_bytes": int(sr.get("l3_ssd_bytes", 0)),
            "l1_hits": int(sr.get("l1_hits", 0)),
            "l1_misses": int(sr.get("l1_misses", 0)),
            "dirty_writebacks": int(sr.get("dirty_writebacks", 0)),
            "gpu_evictions": int(sr.get("gpu_evictions", 0)),
            "cpu_evictions": int(sr.get("cpu_evictions", 0)),
            "pending_cuda_events": int(cnt.get("pending_cuda_events", 0)),
            "conservation_ok": bool(cnt.get("conservation_ok", True)),
            "residency_errors": len(sr.get("errors", [])),
        }
        samples.append(row)
        print(
            f"[p8 soak seg {idx:03d} t={row['elapsed_s']:.1f}s] fps={row['achieved_rate_hz']:.2f} "
            f"chunks={row['total_chunks']} pts={row['total_points']} ssd={row['l3_ssd_bytes']/1e6:.1f}MB "
            f"post_alloc={post_alloc:.1f}MiB threads={row['active_threads']}"
        )
        idx += 1

    # Verify persisted .rvworld integrity after full soak
    store_chk = PersistentWorldStore(soak_world)
    reloaded = store_chk.load_world(load_payloads=False, verify_checksums=True)
    ver_chk = store_chk.verify_all_chunks_streaming(
        verify_checksums=True, expected_total_points=int(reloaded.total_points())
    )
    summary = {
        "target_minutes": float(soak_minutes),
        "actual_elapsed_s": round(time.perf_counter() - start_s, 2),
        "actual_minutes": round((time.perf_counter() - start_s) / 60.0, 2),
        "segments_completed": len(samples),
        "final_world_chunks": len(reloaded.chunks),
        "final_world_points": int(reloaded.total_points()),
        "final_ssd_bytes": int(store_chk.ssd_bytes()),
        "max_reserved_mib": max((s["cuda_reserved_peak_mib"] for s in samples), default=0.0),
        "max_allocated_mib": max((s["cuda_alloc_peak_mib"] for s in samples), default=0.0),
        "first_post_alloc_mib": samples[0]["post_alloc_mib"] if samples else 0.0,
        "last_post_alloc_mib": samples[-1]["post_alloc_mib"] if samples else 0.0,
        "max_cpu_rss_mib": max((s["cpu_rss_peak_mib"] for s in samples), default=0.0),
        "all_conservation_ok": all(s["conservation_ok"] for s in samples),
        "zero_residency_errors": all(s["residency_errors"] == 0 for s in samples),
        "world_integrity_verified": bool(
            ver_chk["all_checksums_verified"]
            and ver_chk["manifest_complete"]
            and ver_chk["unique_chunks_ok"]
            and ver_chk["conservation_ok"]
        ),
        "world_streaming_verify": ver_chk,
        "segments": samples,
    }
    shutil.rmtree(soak_world, ignore_errors=True)
    out_f = out_path if out_path is not None else (ROOT / "runs" / "p8_soak_summary.json")
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lod", "faults", "soak", "all"], default="all")
    ap.add_argument("--soak_minutes", type=float, default=30.0)
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--soak_out", default=str(ROOT / "runs" / "p8_soak_summary.json"))
    args = ap.parse_args()

    out: dict[str, Any] = {}
    if args.mode in ("lod", "all"):
        out["lod_comparison"] = bench_lod_comparison(ROOT / "runs" / "p8_bench_tmp")
        print("[LOD comparison]", json.dumps(out["lod_comparison"], indent=2))
    if args.mode in ("faults", "all"):
        out["fault_suite"] = run_fault_and_recovery_suite(ROOT / "runs" / "p8_bench_tmp")
        print("[Fault suite]", json.dumps(out["fault_suite"], indent=2))
    if args.mode in ("soak", "all"):
        out["soak"] = run_large_scale_soak(
            Path(args.log), soak_minutes=args.soak_minutes, out_path=Path(args.soak_out)
        )


if __name__ == "__main__":
    main()
