#!/usr/bin/env python
"""spatial mapping Complete Qualification Runner: Fail-closed R04 gates + Native Spatial 319f (R06) + Core/LOD/Faults/100M/Soak."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kineticworld.evaluation import bench_chunk_streaming
from kineticworld.cli import capture as run_live
from kineticworld.evaluation import qualify_runtime
from kineticworld.mapping.spatial import PersistentWorldStore, export_world_streaming_ply

DEFAULT_LOG = Path(
    os.environ.get(
        "RV_TEST_LOG", "E:/Development/Datasets/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"
    )
)
P71_SUMMARY_PATH = ROOT / "runs" / "p7_1_qualification_summary.json"
_fnum = qualify_runtime._finite_float


def _verify_spatial_store_and_ply(world_dir: Path, ply_out: Path) -> dict[str, Any]:
    store = PersistentWorldStore(world_dir)
    chk = store.verify_all_chunks_streaming(verify_checksums=True)
    ply = export_world_streaming_ply(store, ply_out)
    return {"world_verify": chk, "streaming_ply": ply}


def run_native_spatial_319(log_path: Path) -> dict[str, Any]:
    """spatial mapping-R06: Execute true native spatial mapping spatial-path 319f cohorts (spatial_world=True, spatial_streaming=True)."""
    spatial_ov = {
        "spatial_world": True,
        "spatial_streaming": True,
        "lod_mode": "quality_preserving",
        "spatial_max_gpu_mb": 256,
        "spatial_max_cpu_mb": 768,
    }
    matched_sp = qualify_runtime.run_matched_319(
        log_path, cfg_overrides=spatial_ov, tag="p8_1_spatial"
    )

    # Verify persistent .rvworld & streaming PLY on first repeats cleanly
    for grp_k, tag_name in (("cold_start_full_319", "cold"), ("full_output_warm_319", "warm")):
        wdir = ROOT / "runs" / f"p8_1_spatial_world_{tag_name}_r1"
        ply_p = ROOT / "runs" / f"p8_1_spatial_world_{tag_name}_r1_stream.ply"
        if (wdir / "manifest.json").exists():
            matched_sp[grp_k]["spatial_export"] = _verify_spatial_store_and_ply(wdir, ply_p)

    # Adaptive LOD 319f cohort on native spatial streaming
    adap_319 = qualify_runtime._run_one(
        "p8_1_spatial_adaptive_319",
        log_path,
        cfg_overrides={
            **spatial_ov,
            "max_ticks": 319,
            "realtime": False,
            "sync_geometry": False,
            "runtime_mode": "realtime_adaptive",
            "lod_mode": "adaptive_lod",
            "adaptive_lod": True,
            "adaptive_runtime": True,
            "wait_warmup_sync": True,
            "geo_budget_ms": 900.0,
            "max_geo_age_ms": 1200.0,
            "adaptive_target_tick_ms": 250.0,
            "adaptive_escalate_ticks": 2,
            "adaptive_recover_ticks": 3,
            "adaptive_cooldown_s": 0.2,
        },
        record=True,
        tour=True,
    )
    adap_vid = Path(adap_319["run_dir"]) / "demo.mp4"
    cap = cv2.VideoCapture(str(adap_vid))
    n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok_r, _ = cap.read()
    cap.release()
    adap_319["video_frames"] = n_f
    adap_319["video_readable"] = bool(ok_r and n_f == 319)
    m_adap = json.loads((Path(adap_319["run_dir"]) / "metrics.json").read_text(encoding="utf-8"))
    adap_319["spatial_residency"] = m_adap.get("spatial_residency", {})

    # Spatial save -> reload -> continue -> streaming PLY verification
    cont_dir = ROOT / "runs" / "p8_1_spatial_cont_world"
    if cont_dir.exists():
        shutil.rmtree(cont_dir, ignore_errors=True)
    src_w = ROOT / "runs" / "p8_1_spatial_world_warm_r1"
    shutil.copytree(src_w, cont_dir)
    cont_res = qualify_runtime._run_one(
        "p8_1_spatial_cont_20",
        log_path,
        cfg_overrides={
            **spatial_ov,
            "start_s": 14.0,
            "max_ticks": 20,
            "continue_world": True,
        },
        save_world=str(cont_dir),
        tour=True,
    )
    cont_ver = _verify_spatial_store_and_ply(
        cont_dir, ROOT / "runs" / "p8_1_spatial_cont_stream.ply"
    )
    shutil.rmtree(cont_dir, ignore_errors=True)

    matched_sp["adaptive_lod_319"] = adap_319
    matched_sp["save_reload_continue_ply"] = {
        **cont_res,
        **cont_ver,
    }
    return matched_sp


def run_p8_chunked_av2_scenarios(log_path: Path) -> dict[str, Any]:
    """Run real AV2 GPU scenarios with spatial mapping spatial_world + spatial_streaming enabled."""
    world_qp = ROOT / "runs" / "p8_1_av2_world_qp"
    world_100 = ROOT / "runs" / "p8_1_av2_world_100"
    for wd in (world_qp, world_100):
        if wd.exists():
            shutil.rmtree(wd, ignore_errors=True)
    chunked_40_qp = qualify_runtime._run_one(
        "p8_1_q_chunked_40_qp",
        log_path,
        cfg_overrides={
            "max_ticks": 40,
            "sync_geometry": True,
            "spatial_world": True,
            "spatial_streaming": True,
            "lod_mode": "quality_preserving",
        },
        save_world=str(world_qp),
        dump_dir=str(ROOT / "runs" / "p8_1_q_dump_chunked_40"),
    )
    chunked_40_lod = qualify_runtime._run_one(
        "p8_1_q_chunked_40_lod",
        log_path,
        cfg_overrides={
            "max_ticks": 40,
            "sync_geometry": True,
            "spatial_world": True,
            "spatial_streaming": True,
            "lod_mode": "adaptive_lod",
            "adaptive_lod": True,
        },
    )
    chunked_cont = qualify_runtime._run_one(
        "p8_1_q_chunked_40_continue",
        log_path,
        cfg_overrides={
            "start_s": 2.0,
            "max_ticks": 40,
            "sync_geometry": True,
            "spatial_world": True,
            "spatial_streaming": True,
            "continue_world": True,
        },
        save_world=str(world_qp),
    )
    chunked_100 = qualify_runtime._run_one(
        "p8_1_q_chunked_100",
        log_path,
        cfg_overrides={
            "max_ticks": 100,
            "sync_geometry": False,
            "spatial_world": True,
            "spatial_streaming": True,
        },
        save_world=str(world_100),
    )
    parity = {}
    leg_dump = ROOT / "runs" / "p7_q_dump_cuda"
    ch_dump = ROOT / "runs" / "p8_1_q_dump_chunked_40"
    if leg_dump.exists() and ch_dump.exists():
        parity = qualify_runtime._compare_dumps(leg_dump, ch_dump)

    ply_res = export_world_streaming_ply(
        PersistentWorldStore(world_qp), ROOT / "runs" / "p8_1_av2_world_qp_stream.ply"
    )
    world_chk = PersistentWorldStore(world_qp).verify_all_chunks_streaming(verify_checksums=True)
    m100 = json.loads((Path(chunked_100["run_dir"]) / "metrics.json").read_text(encoding="utf-8"))
    mlod = json.loads(
        (Path(chunked_40_lod["run_dir"]) / "metrics.json").read_text(encoding="utf-8")
    )
    return {
        "chunked_40_quality_preserving": chunked_40_qp,
        "chunked_40_adaptive_lod": chunked_40_lod,
        "chunked_40_adaptive_spatial_residency": mlod.get("spatial_residency", {}),
        "chunked_40_continue_build": chunked_cont,
        "chunked_100": chunked_100,
        "chunked_100_spatial_residency": m100.get("spatial_residency", {}),
        "chunked_vs_legacy_40_parity": parity,
        "streaming_ply_export": ply_res,
        "world_qp_verify": world_chk,
    }


def _check_cohort_non_regression(
    _req: Any,
    prefix: str,
    matched_dict: dict[str, Any],
    p71_ref: dict[str, Any] | None,
    require_spatial: bool = False,
) -> None:
    req_groups = ("engine_only_warm_319", "full_output_warm_319", "cold_start_full_319")
    base = (matched_dict or {}).get("p61_baseline")
    has_base = isinstance(base, dict) and all(
        (_fnum(base.get(k)) or 0.0) > 0.0
        for k in (
            "achieved_rate_hz",
            "render_p50_ms",
            "render_p95_ms",
            "geometry_p50_ms",
            "geometry_p95_ms",
        )
    )
    _req(f"{prefix}.p61_baseline_valid", has_base, f"invalid p61_baseline: {base!r}")

    ref_m = (p71_ref or {}).get("matched_319") if isinstance(p71_ref, dict) else None
    for grp in req_groups:
        cur_g = (matched_dict or {}).get(grp)
        _req(
            f"{prefix}.{grp}_present",
            isinstance(cur_g, dict) and bool(cur_g),
            f"missing {prefix}.{grp}",
        )
        cur_reps = (cur_g or {}).get("repeats") if isinstance(cur_g, dict) else None
        _req(
            f"{prefix}.{grp}_repeats_ge_3",
            isinstance(cur_reps, list) and len(cur_reps) >= 3,
            f"repeats={len(cur_reps) if isinstance(cur_reps, list) else 0} < 3",
        )
        run_dirs = [str(r.get("run_dir", "")) for r in (cur_reps or []) if isinstance(r, dict)]
        _req(
            f"{prefix}.{grp}_independent_repeats",
            bool(cur_reps)
            and len(run_dirs) == len(cur_reps)
            and all(bool(d) for d in run_dirs)
            and len(set(run_dirs)) == len(cur_reps),
            f"duplicate or missing run_dir in {run_dirs}",
        )
        if not isinstance(cur_reps, list) or not cur_reps:
            for m in (
                "speed_1.50x",
                "render_p50_25pct",
                "geo_p50_20pct",
                "render_p95_non_reg",
                "geo_p95_non_reg",
                "vram_le_12.5gib",
                "conservation_ok",
                "zero_skips",
                "fps_vs_p71_5pct",
                "rp50_vs_p71_5pct",
                "rp95_vs_p71_5pct",
                "gp50_vs_p71_5pct",
                "gp95_vs_p71_5pct",
            ):
                _req(f"{prefix}.{grp}_{m}", False, "missing repeats")
            continue

        hz_v = [_fnum(r.get("achieved_rate_hz")) for r in cur_reps]
        rp50_v = [_fnum(r.get("render_p50_ms")) for r in cur_reps]
        rp95_v = [_fnum(r.get("render_p95_ms")) for r in cur_reps]
        gp50_v = [_fnum(r.get("geometry_p50_ms")) for r in cur_reps]
        gp95_v = [_fnum(r.get("geometry_p95_ms")) for r in cur_reps]
        vram_v = [_fnum(r.get("cuda_reserved_mib")) for r in cur_reps]
        all_fin = all(
            v is not None and v > 0.0
            for arr in (hz_v, rp50_v, rp95_v, gp50_v, gp95_v, vram_v)
            for v in arr
        )
        _req(f"{prefix}.{grp}_finite_metrics", all_fin, "non-finite or non-positive metrics")
        if not all_fin:
            continue

        c_hz = float(statistics.median(float(v) for v in hz_v if v is not None))
        c_rp50 = float(statistics.median(float(v) for v in rp50_v if v is not None))
        c_rp95 = float(statistics.median(float(v) for v in rp95_v if v is not None))
        c_gp50 = float(statistics.median(float(v) for v in gp50_v if v is not None))
        c_gp95 = float(statistics.median(float(v) for v in gp95_v if v is not None))

        if has_base:
            b_hz = float(base["achieved_rate_hz"])
            b_rp50 = float(base["render_p50_ms"])
            b_rp95 = float(base["render_p95_ms"])
            b_gp50 = float(base["geometry_p50_ms"])
            b_gp95 = float(base["geometry_p95_ms"])
            _req(
                f"{prefix}.{grp}_speed_1.50x",
                c_hz >= 1.50 * b_hz,
                f"{c_hz:.6f} < {1.50 * b_hz:.6f}",
            )
            _req(
                f"{prefix}.{grp}_render_p50_25pct",
                c_rp50 <= 0.75 * b_rp50,
                f"{c_rp50:.4f} > {0.75 * b_rp50:.4f}",
            )
            _req(
                f"{prefix}.{grp}_geo_p50_20pct",
                c_gp50 <= 0.80 * b_gp50,
                f"{c_gp50:.4f} > {0.80 * b_gp50:.4f}",
            )
            _req(
                f"{prefix}.{grp}_render_p95_non_reg",
                c_rp95 <= b_rp95,
                f"{c_rp95:.4f} > {b_rp95:.4f}",
            )
            _req(
                f"{prefix}.{grp}_geo_p95_non_reg", c_gp95 <= b_gp95, f"{c_gp95:.4f} > {b_gp95:.4f}"
            )

        _req(
            f"{prefix}.{grp}_vram_le_12.5gib",
            all(0.0 < float(v) <= 12800.0 for v in vram_v if v is not None),
            f"reserved={vram_v}",
        )
        _req(
            f"{prefix}.{grp}_conservation_ok",
            all(bool(r.get("conservation_ok")) for r in cur_reps),
            "conservation failed",
        )
        _req(
            f"{prefix}.{grp}_zero_skips",
            all(int(r.get("skipped", -1)) == 0 for r in cur_reps),
            "unexpected skips in quality_preserving",
        )
        _req(
            f"{prefix}.{grp}_ticks_319",
            all(int(r.get("ticks", 0)) == 319 for r in cur_reps),
            "expected 319 ticks",
        )
        if require_spatial:
            _req(
                f"{prefix}.{grp}_spatial_active",
                all(
                    bool(r.get("spatial_enabled")) and int(r.get("residency_errors", -1)) == 0
                    for r in cur_reps
                ),
                "native spatial mode inactive or had residency errors",
            )
        if "full" in grp:
            _req(
                f"{prefix}.{grp}_video_319",
                bool(
                    (cur_g or {}).get("video_readable")
                    and int((cur_g or {}).get("video_frames", 0)) == 319
                ),
                f"frames={(cur_g or {}).get('video_frames')} readable={(cur_g or {}).get('video_readable')}",
            )
            we = (cur_g or {}).get("world_export") or {}
            _req(
                f"{prefix}.{grp}_world_ply",
                bool(we.get("ply_exists") and int(we.get("world_points", 0)) >= 14_000_000),
                str(we),
            )
            vp = (cur_g or {}).get("video_parity_vs_p61") or {}
            psnr_v = _fnum(vp.get("psnr_mean"))
            ssim_v = _fnum(vp.get("ssim_mean"))
            _req(
                f"{prefix}.{grp}_psnr_ssim",
                psnr_v is not None and ssim_v is not None and psnr_v >= 30.0 and ssim_v >= 0.94,
                str(vp),
            )
            if require_spatial:
                se = (cur_g or {}).get("spatial_export") or {}
                wv = se.get("world_verify") or {}
                sply = se.get("streaming_ply") or {}
                _req(
                    f"{prefix}.{grp}_spatial_world_verify",
                    bool(
                        wv.get("all_checksums_verified")
                        and wv.get("manifest_complete")
                        and int(sply.get("points", 0)) >= 14_000_000
                    ),
                    str(se),
                )

        # Un-omittable runtime reliability 5% non-regression checks
        ref_reps = (
            ((ref_m or {}).get(grp) or {}).get("repeats") if isinstance(ref_m, dict) else None
        )
        if not isinstance(ref_reps, list) or len(ref_reps) < 3:
            for m in (
                "fps_vs_p71_5pct",
                "rp50_vs_p71_5pct",
                "rp95_vs_p71_5pct",
                "gp50_vs_p71_5pct",
                "gp95_vs_p71_5pct",
            ):
                _req(f"{prefix}.{grp}_{m}", False, "missing P7.1 reference repeats")
        else:
            r_hz = float(statistics.median(float(r["achieved_rate_hz"]) for r in ref_reps))
            r_rp50 = float(statistics.median(float(r["render_p50_ms"]) for r in ref_reps))
            r_rp95 = float(statistics.median(float(r["render_p95_ms"]) for r in ref_reps))
            r_gp50 = float(statistics.median(float(r["geometry_p50_ms"]) for r in ref_reps))
            r_gp95 = float(statistics.median(float(r["geometry_p95_ms"]) for r in ref_reps))
            _req(
                f"{prefix}.{grp}_fps_vs_p71_5pct",
                c_hz >= 0.95 * r_hz,
                f"{c_hz:.4f} < {0.95 * r_hz:.4f}",
            )
            _req(
                f"{prefix}.{grp}_rp50_vs_p71_5pct",
                c_rp50 <= 1.05 * r_rp50,
                f"{c_rp50:.2f} > {1.05 * r_rp50:.2f}",
            )
            _req(
                f"{prefix}.{grp}_rp95_vs_p71_5pct",
                c_rp95 <= 1.05 * r_rp95,
                f"{c_rp95:.2f} > {1.05 * r_rp95:.2f}",
            )
            _req(
                f"{prefix}.{grp}_gp50_vs_p71_5pct",
                c_gp50 <= 1.05 * r_gp50,
                f"{c_gp50:.2f} > {1.05 * r_gp50:.2f}",
            )
            _req(
                f"{prefix}.{grp}_gp95_vs_p71_5pct",
                c_gp95 <= 1.05 * r_gp95,
                f"{c_gp95:.2f} > {1.05 * r_gp95:.2f}",
            )


def evaluate_p8_gates(
    payload: dict[str, Any],
    p71_ref: dict[str, Any] | None = None,
    expected_metadata: dict[str, Any] | None = None,
    mode: str = "full",
) -> dict[str, Any]:
    """Fail-closed spatial mapping qualification gate evaluator with independent provenance & zero optional core gates."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def _req(name: str, cond: bool, detail: str) -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(f"{name}: {detail}")

    _req(
        "p8.full_mode_required", mode == "full", f"mode={mode!r} cannot grant full P8.1 acceptance"
    )
    if not isinstance(payload, dict) or not payload:
        _req("p8.payload_non_empty", False, "payload is empty or invalid")
        return {"passed": False, "mode": mode, "checks": checks, "failures": failures}

    # Independent host provenance computation (NEVER copy expected_metadata from payload["metadata"])
    if expected_metadata is not None:
        exp_meta = dict(expected_metadata)
    else:
        meta_raw = payload.get("metadata")
        host_log = (
            Path(str(meta_raw.get("dataset_log")))
            if isinstance(meta_raw, dict) and meta_raw.get("dataset_log")
            else DEFAULT_LOG
        )
        exp_meta = qualify_runtime.collect_qualification_metadata(host_log)

    base_gates = qualify_runtime.evaluate_qualification_gates(
        payload, mode="full", expected_metadata=exp_meta
    )
    checks.update(base_gates["checks"])
    failures.extend(base_gates["failures"])

    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    _req(
        "p8.meta_resolution",
        int(meta.get("width", 0)) == 1280 and int(meta.get("height", 0)) == 720,
        str(meta),
    )
    _req("p8.meta_geometry_hz", int(meta.get("geometry_hz", 0)) == 6, str(meta.get("geometry_hz")))
    if exp_meta.get("depth_model"):
        _req(
            "p8.meta_depth_model",
            meta.get("depth_model") == exp_meta.get("depth_model"),
            str(meta.get("depth_model")),
        )
    if exp_meta.get("refiner_model"):
        _req(
            "p8.meta_refiner_model",
            meta.get("refiner_model") == exp_meta.get("refiner_model"),
            str(meta.get("refiner_model")),
        )
    if exp_meta.get("source_fingerprint") and meta.get("source_fingerprint"):
        _req(
            "p8.meta_source_fingerprint",
            meta.get("source_fingerprint") == exp_meta.get("source_fingerprint"),
            "source_fingerprint mismatch",
        )

    # 1. Require runtime reliability reference explicitly (never skip runtime reliability comparison gates!)
    has_p71_ref = (
        isinstance(p71_ref, dict)
        and isinstance(p71_ref.get("matched_319"), dict)
        and bool(p71_ref["matched_319"])
    )
    _req(
        "p8.p71_reference_present",
        has_p71_ref,
        "missing p71_ref matched_319 qualification baseline",
    )
    matched = payload.get("matched_319") if isinstance(payload.get("matched_319"), dict) else {}
    _check_cohort_non_regression(_req, "p8.matched", matched, p71_ref, require_spatial=False)

    # 2. Require R06 Native spatial mapping Spatial-Path 319f Cohorts
    native_sp = (
        payload.get("native_spatial_319")
        if isinstance(payload.get("native_spatial_319"), dict)
        else {}
    )
    _req("p8.native_spatial_319_present", bool(native_sp), "missing native_spatial_319")
    _check_cohort_non_regression(
        _req, "p8.native_spatial", native_sp, p71_ref, require_spatial=True
    )

    adap_319 = native_sp.get("adaptive_lod_319") if isinstance(native_sp, dict) else None
    _req(
        "p8.native_adaptive_319_present",
        isinstance(adap_319, dict) and bool(adap_319),
        "missing adaptive_lod_319",
    )
    if isinstance(adap_319, dict):
        avram = _fnum(adap_319.get("cuda_reserved_mib"))
        _req(
            "p8.native_adaptive_319_ticks",
            int(adap_319.get("ticks", 0)) == 319,
            str(adap_319.get("ticks")),
        )
        _req(
            "p8.native_adaptive_319_conservation",
            bool(adap_319.get("conservation_ok")),
            "adaptive_319 conservation failed",
        )
        _req(
            "p8.native_adaptive_319_vram", avram is not None and 0.0 < avram <= 12800.0, str(avram)
        )
        _req(
            "p8.native_adaptive_319_video",
            bool(adap_319.get("video_readable")),
            "adaptive_319 video unreadable",
        )
        _req(
            "p8.native_adaptive_319_spatial_ok",
            bool(adap_319.get("spatial_enabled"))
            and int(adap_319.get("residency_errors", -1)) == 0,
            str(adap_319.get("residency_errors")),
        )

    cont_ply = native_sp.get("save_reload_continue_ply") if isinstance(native_sp, dict) else None
    _req(
        "p8.native_save_reload_continue_present",
        isinstance(cont_ply, dict) and bool(cont_ply),
        "missing save_reload_continue_ply",
    )
    if isinstance(cont_ply, dict):
        wv = cont_ply.get("world_verify") or {}
        sply = cont_ply.get("streaming_ply") or {}
        _req(
            "p8.native_continue_conservation",
            bool(cont_ply.get("conservation_ok")),
            "continue conservation failed",
        )
        _req(
            "p8.native_continue_verify",
            bool(wv.get("all_checksums_verified") and wv.get("manifest_complete")),
            str(wv),
        )
        _req("p8.native_continue_ply", int(sply.get("points", 0)) > 1_000_000, str(sply))

    # 3. Require spatial mapping chunked AV2 scenarios + residency bounds (NEVER optional!)
    p8c = payload.get("p8_chunked_av2") if isinstance(payload.get("p8_chunked_av2"), dict) else {}
    _req("p8.chunked_av2_present", bool(p8c), "missing p8_chunked_av2")
    _req(
        "p8.chunked_40_qp_ok",
        bool((p8c.get("chunked_40_quality_preserving") or {}).get("conservation_ok")),
        "chunked_40_qp missing/failed",
    )
    lod40 = p8c.get("chunked_40_adaptive_lod") or {}
    lod40_vram = _fnum(lod40.get("cuda_reserved_mib"))
    _req(
        "p8.chunked_40_adaptive_lod_ok",
        bool(lod40.get("conservation_ok"))
        and lod40_vram is not None
        and 0.0 < lod40_vram <= 12800.0,
        str(lod40),
    )
    _req(
        "p8.chunked_40_continue_ok",
        bool((p8c.get("chunked_40_continue_build") or {}).get("conservation_ok")),
        "chunked_40_continue missing/failed",
    )
    _req(
        "p8.chunked_100_ok",
        bool((p8c.get("chunked_100") or {}).get("conservation_ok")),
        "chunked_100 missing/failed",
    )

    sr100 = p8c.get("chunked_100_spatial_residency")
    _req(
        "p8.chunked_100_residency_present",
        isinstance(sr100, dict) and bool(sr100),
        "missing chunked_100_spatial_residency",
    )
    if isinstance(sr100, dict) and sr100:
        l1_b = _fnum(sr100.get("l1_gpu_bytes"))
        l1_bud = _fnum(sr100.get("l1_gpu_budget_bytes"))
        l2_b = _fnum(sr100.get("l2_cpu_bytes"))
        l2_bud = _fnum(sr100.get("l2_cpu_budget_bytes"))
        _req(
            "p8.chunked_100_residency_chunks",
            int(sr100.get("total_chunks", 0)) >= 1
            and int(sr100.get("total_points", 0)) > 1_000_000,
            str(sr100),
        )
        _req(
            "p8.chunked_100_residency_budgets",
            l1_b is not None
            and l1_bud is not None
            and l1_bud > 0
            and l1_b <= l1_bud
            and l2_b is not None
            and l2_bud is not None
            and l2_bud > 0
            and l2_b <= l2_bud,
            f"l1={l1_b}/{l1_bud} l2={l2_b}/{l2_bud}",
        )
        _req(
            "p8.chunked_100_residency_zero_errors",
            isinstance(sr100.get("errors"), list) and len(sr100.get("errors", [])) == 0,
            str(sr100.get("errors")),
        )

    par = p8c.get("chunked_vs_legacy_40_parity") or {}
    par_ssim = _fnum(par.get("ssim_mean"))
    _req("p8.chunked_vs_legacy_ssim", par_ssim is not None and par_ssim >= 0.99, str(par))
    ply = p8c.get("streaming_ply_export") or {}
    _req("p8.streaming_ply_ok", int(ply.get("points", 0)) > 1_000_000, str(ply))
    wqp_v = p8c.get("world_qp_verify") or {}
    _req(
        "p8.chunked_40_qp_world_verified",
        bool(wqp_v.get("all_checksums_verified") and wqp_v.get("manifest_complete")),
        str(wqp_v),
    )

    # 4. Require LOD comparison, fault injection, 100M integrity, and spatial soak unconditionally
    lod_cmp = (
        payload.get("lod_comparison") if isinstance(payload.get("lod_comparison"), dict) else {}
    )
    _req("p8.lod_comparison_present", bool(lod_cmp), "missing lod_comparison")
    qp_l = (
        lod_cmp.get("quality_preserving")
        if isinstance(lod_cmp.get("quality_preserving"), dict)
        else {}
    )
    ad_l = lod_cmp.get("adaptive_lod") if isinstance(lod_cmp.get("adaptive_lod"), dict) else {}
    qp_ms = _fnum(qp_l.get("render_p50_ms"))
    ad_ms = _fnum(ad_l.get("render_p50_ms"))
    qp_pts = int(qp_l.get("points_rendered", qp_l.get("gaussians_rendered", 0)))
    ad_pts = int(ad_l.get("points_rendered", ad_l.get("gaussians_rendered", 0)))
    ad_lod_map = (
        ad_l.get("lod_counts_by_chunk") if isinstance(ad_l.get("lod_counts_by_chunk"), dict) else {}
    )
    has_coarse_lod = int(ad_l.get("coarse_selected", 0)) >= 1 or any(
        int(v) >= 1 for v in ad_lod_map.values()
    )
    _req(
        "p8.lod_comparison_valid",
        bool(qp_l and ad_l)
        and qp_ms is not None
        and qp_ms > 0.0
        and ad_ms is not None
        and ad_ms > 0.0
        and has_coarse_lod
        and ad_pts > 0
        and qp_pts > 0
        and ad_pts < qp_pts,
        str(lod_cmp),
    )

    faults = payload.get("fault_suite") if isinstance(payload.get("fault_suite"), dict) else {}
    _req("p8.fault_suite_passed", bool(faults.get("all_passed")), str(faults))

    cap = payload.get("capacity_100m") if isinstance(payload.get("capacity_100m"), dict) else {}
    _req("p8.capacity_100m_present", bool(cap), "missing capacity_100m")
    _req(
        "p8.capacity_100m_stored",
        int(cap.get("actual_points_stored", 0)) == 100_000_000,
        str(cap.get("actual_points_stored")),
    )
    _req(
        "p8.capacity_100m_all_verified",
        bool(cap.get("all_chunks_verified"))
        and int(cap.get("chunks_verified", 0)) == 400
        and bool(cap.get("manifest_complete"))
        and bool(cap.get("unique_chunks_ok")),
        str(cap.get("chunks_verified")),
    )
    _req(
        "p8.capacity_100m_off_sample_corrupt_check",
        bool(cap.get("off_sample_corruption_detected")),
        str(cap.get("off_sample_corruption_detected")),
    )
    _req(
        "p8.capacity_100m_zero_loss",
        bool(cap.get("zero_data_loss") and cap.get("zero_errors")),
        str(cap),
    )
    c_l1_p = _fnum(cap.get("l1_gpu_peak_mib"))
    c_l1_b = _fnum(cap.get("l1_gpu_budget_mib"))
    c_l2_p = _fnum(cap.get("l2_cpu_peak_mib"))
    c_l2_b = _fnum(cap.get("l2_cpu_budget_mib"))
    _req(
        "p8.capacity_100m_residency_budgets",
        bool(cap.get("l1_within_budget") and cap.get("l2_within_budget"))
        and c_l1_p is not None
        and c_l1_b is not None
        and 0.0 < c_l1_p <= c_l1_b
        and c_l2_p is not None
        and c_l2_b is not None
        and 0.0 < c_l2_p <= c_l2_b,
        f"L1={c_l1_p}/{c_l1_b} MiB L2={c_l2_p}/{c_l2_b} MiB",
    )

    soak = payload.get("soak") if isinstance(payload.get("soak"), dict) else {}
    _req(
        "p8.soak_world_integrity_verified",
        bool(soak.get("world_integrity_verified")),
        str(soak.get("world_integrity_verified")),
    )
    _req(
        "p8.soak_zero_residency_errors",
        bool(soak.get("zero_residency_errors")),
        str(soak.get("zero_residency_errors")),
    )

    return {"passed": len(failures) == 0, "mode": mode, "checks": checks, "failures": failures}


def main() -> None:
    import subprocess

    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--out", default=str(ROOT / "runs" / "p8_1_qualification_summary.json"))
    ap.add_argument("--soak_out", default=str(ROOT / "runs" / "p8_1_soak_summary.json"))
    ap.add_argument("--cap_summary", default=str(ROOT / "runs" / "p8_1_capacity_summary.json"))
    ap.add_argument("--soak_minutes", type=float, default=30.0)
    ap.add_argument("--skip_soak", action="store_true")
    ap.add_argument("--no_enforce_gates", action="store_true")
    ap.add_argument(
        "--_cohort", choices=["all", "matched", "native_spatial", "misc"], default="all"
    )
    ap.add_argument("--_cohort_out", default="")
    args = ap.parse_args()

    os.environ["RV_THERMAL"] = "0"
    log_path = Path(args.log)

    if args._cohort != "all":
        if not args._cohort_out:
            raise ValueError("--_cohort_out is required when --_cohort != all")
        cohort_out = Path(args._cohort_out)
        cohort_out.parent.mkdir(parents=True, exist_ok=True)
        if args._cohort == "matched":
            cohort_data: Any = qualify_runtime.run_matched_319(
                log_path, cfg_overrides=None, tag="p8_1_ref"
            )
        elif args._cohort == "native_spatial":
            cohort_data = run_native_spatial_319(log_path)
        elif args._cohort == "misc":
            cohort_data = {
                "core_scenarios": qualify_runtime.run_core_scenarios(log_path),
                "p8_chunked_av2": run_p8_chunked_av2_scenarios(log_path),
                "lod_comparison": bench_chunk_streaming.bench_lod_comparison(
                    ROOT / "runs" / "p8_bench_tmp"
                ),
                "fault_suite": bench_chunk_streaming.run_fault_and_recovery_suite(
                    ROOT / "runs" / "p8_bench_tmp"
                ),
            }
        else:
            raise ValueError(f"Unknown cohort: {args._cohort}")
        cohort_out.write_text(json.dumps(cohort_data, indent=2), encoding="utf-8")
        return

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    meta = qualify_runtime.collect_qualification_metadata(log_path)
    payload: dict[str, Any] = {
        "metadata": meta,
        "external_unavailable_platforms": {
            "metal_mps_backend": 0,
            "pandaset_playback": 0,
            "tesla_playback": 0,
            "da3_source": 0,
            "map_anything_source": 0,
            "learned_geometry_source": 0,
        },
    }

    def _run_isolated_cohort(cohort_name: str) -> Any:
        c_file = out_file.parent / f".{out_file.stem}.{cohort_name}.json"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--log",
                str(log_path),
                "--_cohort",
                cohort_name,
                "--_cohort_out",
                str(c_file),
            ],
            check=True,
        )
        data = json.loads(c_file.read_text(encoding="utf-8"))
        try:
            c_file.unlink()
        except OSError:
            pass
        return data

    # 1. Core runtime reliability-matched legacy reference 319 cohorts (isolated subprocess)
    payload["matched_319"] = _run_isolated_cohort("matched")
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 2. spatial mapping-R06 Native Spatial-Path 319f cohorts (isolated subprocess, zero parent CUDA ctx)
    payload["native_spatial_319"] = _run_isolated_cohort("native_spatial")
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3. Core scenario suite & chunked AV2 scenarios + LOD comparison + fault injection
    misc_data = _run_isolated_cohort("misc")
    payload["core_scenarios"] = misc_data["core_scenarios"]
    payload["p8_chunked_av2"] = misc_data["p8_chunked_av2"]
    payload["lod_comparison"] = misc_data["lod_comparison"]
    payload["fault_suite"] = misc_data["fault_suite"]
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 4. Link 100M capacity summary if present
    cap_p = Path(args.cap_summary)
    if cap_p.exists():
        cap_doc = json.loads(cap_p.read_text(encoding="utf-8"))
        payload["capacity_100m"] = cap_doc.get("capacity_100m_hierarchical")

    # 5. 30-min Large-Scale spatial mapping Soak (or load existing if --skip_soak)
    soak_p = Path(args.soak_out)
    if not args.skip_soak:
        payload["soak"] = bench_chunk_streaming.run_large_scale_soak(
            log_path, soak_minutes=args.soak_minutes, out_path=soak_p
        )
    elif soak_p.exists():
        payload["soak"] = json.loads(soak_p.read_text(encoding="utf-8"))

    p71_ref = (
        json.loads(P71_SUMMARY_PATH.read_text(encoding="utf-8"))
        if P71_SUMMARY_PATH.exists()
        else None
    )
    gates = evaluate_p8_gates(payload, p71_ref=p71_ref, expected_metadata=meta, mode="full")
    payload["gates"] = gates
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("P8.1 Qualification Gates:", json.dumps(gates, indent=2))
    if not args.no_enforce_gates and not gates["passed"]:
        print("P8.1 QUALIFICATION FAILED:", gates["failures"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
