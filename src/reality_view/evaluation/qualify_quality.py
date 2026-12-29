#!/usr/bin/env python
"""render quality Complete Qualification Runner: Matched 319f + 3 Operating Profiles + Visual Quality + spatial mapping-R06 + 30-Min Soak."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.reconstruction.dynamic import DynamicWorldReader  # noqa: E402
from reality_view.runtime.pipeline.telemetry import (
    cpu_rss_current_mib,
    cpu_rss_peak_mib,
)  # noqa: E402
from reality_view.mapping.spatial import PersistentWorldStore  # noqa: E402
from reality_view.evaluation import visual_quality
from reality_view.cli import capture as run_live
from reality_view.evaluation import qualify_runtime, qualify_mapping  # noqa: E402
from reality_view.evaluation.quality_evidence import (
    soak_checks,
    heldout_nonregression,
)  # noqa: E402

DEFAULT_LOG = Path(
    os.environ.get(
        "RV_TEST_LOG", "E:/Development/Datasets/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"
    )
)
RUNS_DIR = ROOT / "runs"
P71_SUMMARY_PATH = RUNS_DIR / "p7_1_qualification_summary.json"
P9_REF_SUMMARY_PATH = RUNS_DIR / "p9_qualification_summary.json"
_fnum = qualify_runtime._finite_float


def _enrich_repeats(cohort: dict[str, Any]) -> None:
    """Attach exact cpu_rss_current_mib, separated p6 rates, and sensor_to_display metrics from metrics.json."""
    for grp_k in ("cold_start_full_319", "engine_only_warm_319", "full_output_warm_319"):
        grp = cohort.get(grp_k)
        if not isinstance(grp, dict):
            continue
        reps = grp.get("repeats") or []
        for r in reps:
            rdir = Path(r["run_dir"])
            m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
            p6 = m.get("p6_runtime", {})
            rates = p6.get("rates_hz", {})
            res = p6.get("resources", {})
            wl = p6.get("wall_latency_ms", {})
            r["cpu_rss_current_mib"] = float(
                res.get("cpu_rss_current_mib", r.get("cpu_rss_peak_mib", 0.0))
            )
            r["cpu_rss_peak_mib"] = float(
                res.get("cpu_rss_peak_mib", r.get("cpu_rss_peak_mib", 0.0))
            )
            r["sensor_to_display_p50_ms"] = float(wl.get("sensor_to_display", {}).get("p50", 0.0))
            r["sensor_to_display_p95_ms"] = float(wl.get("sensor_to_display", {}).get("p95", 0.0))
            r["rates_hz"] = dict(rates)
            r["cuda_pools_mib"] = dict(res.get("cuda_pools_mib", {}))
            r["residency_errors"] = len((m.get("spatial_residency") or {}).get("errors", []))
            r["async_skipped"] = int((m.get("async_geometry") or {}).get("skipped", 0))
            r["zero_skips_actual"] = r["async_skipped"] == 0
        if reps:
            # In-process cross-repeat RSS drift across r1 -> last repeat
            rss_vals = [float(x.get("cpu_rss_current_mib", 0.0)) for x in reps]
            grp["rss_current_series_mib"] = rss_vals
            grp["rss_cross_repeat_drift_mib"] = (
                round(max(0.0, max(rss_vals) - rss_vals[0]), 2) if len(rss_vals) >= 2 else 0.0
            )
            s2d = [float(x.get("sensor_to_display_p50_ms", 0.0)) for x in reps]
            grp.setdefault("median", {})
            grp["median"]["sensor_to_display_p50_ms"] = float(statistics.median(s2d))
            grp["median"]["valid_rendered_fps"] = float(
                statistics.median(float(x.get("valid_rendered_fps", 0.0)) for x in reps)
            )


def _verify_rvworld_extra(world_dir: Path) -> dict[str, Any]:
    sp = PersistentWorldStore(world_dir).verify_all_chunks_streaming(verify_checksums=True)
    dyn = DynamicWorldReader(world_dir, verify_checksums=True).verify_integrity(
        verify_checksums=True
    )
    return {"spatial_verify": sp, "dynamic_verify": dyn}


def _run_matched_cohort(log_path: Path, cfg_overrides: dict[str, Any], tag: str) -> dict[str, Any]:
    res = qualify_runtime.run_matched_319(log_path, cfg_overrides=cfg_overrides, tag=tag)
    _enrich_repeats(res)
    for grp_k, kind in (("cold_start_full_319", "cold"), ("full_output_warm_319", "warm")):
        wdir = RUNS_DIR / f"{tag}_world_{kind}_r1"
        if (wdir / "manifest.json").exists():
            res[grp_k]["rvworld_verify"] = _verify_rvworld_extra(wdir)
            if cfg_overrides.get("lod_mode") == "quality_preserving":
                ply = RUNS_DIR / f"{tag}_world_{kind}_r1_stream.ply"
                res[grp_k]["spatial_export"] = qualify_mapping._verify_spatial_store_and_ply(
                    wdir, ply
                )
    return res


def _run_single_profile_cohort(log_path: Path, profile: str, tag: str) -> dict[str, Any]:
    ov = {"operating_profile": profile}
    w_cold = RUNS_DIR / f"{tag}_world_cold_r1"
    ply_cold = RUNS_DIR / f"{tag}_world_cold_r1.ply"
    cold = qualify_runtime._run_one(
        f"{tag}_cold_full_r1",
        log_path,
        cfg_overrides=ov,
        record=True,
        save_world=str(w_cold),
        tour=True,
        fresh_subprocess=True,
    )
    cold_out = qualify_runtime._verify_world_and_video(Path(cold["run_dir"]), w_cold, ply_cold)
    cold_rv = _verify_rvworld_extra(w_cold)

    pre = qualify_runtime._run_one(
        f"{tag}_prewarm_15",
        log_path,
        cfg_overrides={**ov, "max_ticks": 15},
        record=False,
        tour=True,
    )
    eng = qualify_runtime._run_one(
        f"{tag}_engine_warm_r1",
        log_path,
        cfg_overrides=ov,
        record=False,
        save_world=None,
        tour=True,
    )
    w_warm = RUNS_DIR / f"{tag}_world_warm_r1"
    ply_warm = RUNS_DIR / f"{tag}_world_warm_r1.ply"
    warm = qualify_runtime._run_one(
        f"{tag}_full_warm_r1",
        log_path,
        cfg_overrides=ov,
        record=True,
        save_world=str(w_warm),
        tour=True,
    )
    warm_out = qualify_runtime._verify_world_and_video(Path(warm["run_dir"]), w_warm, ply_warm)
    warm_rv = _verify_rvworld_extra(w_warm)

    out = {
        "profile": profile,
        "prewarm": pre,
        "cold_start_full_319": {
            "repeats": [cold],
            "median": qualify_runtime._median_rows([cold]),
            **cold_out,
            "rvworld_verify": cold_rv,
        },
        "engine_only_warm_319": {"repeats": [eng], "median": qualify_runtime._median_rows([eng])},
        "full_output_warm_319": {
            "repeats": [warm],
            "median": qualify_runtime._median_rows([warm]),
            **warm_out,
            "rvworld_verify": warm_rv,
        },
    }
    _enrich_repeats(out)
    return out


def run_p11_soak(
    log_path: Path,
    target_minutes: float = 30.2,
    profile: str = "balanced",
    *,
    probe_segments: int = 0,
) -> dict[str, Any]:
    """Run >= 30.0 min continuous default-profile soak validating zero VRAM, RSS, residency, or identity leaks."""
    if not torch.cuda.is_available():
        raise RuntimeError("P11 soak requires the native CUDA workstation")
    if not math.isfinite(target_minutes) or target_minutes <= 0 or probe_segments < 0:
        raise ValueError("Invalid soak duration or probe segments")
    t0 = time.monotonic()
    target_s = float(target_minutes) * 60.0
    soak_world = RUNS_DIR / ("p11_scratch_probe_world" if probe_segments else "p11_soak_world")
    shutil.rmtree(soak_world, ignore_errors=True)
    seg_offsets = (0.0, 4.0, 8.0)
    seg_idx = 0
    segments: list[dict[str, Any]] = []
    base_post_alloc: float | None = None
    base_rss: float | None = None
    max_reserved_mib = 0.0
    max_allocated_mib = 0.0
    max_rss_mib = 0.0
    total_residency_errors = 0
    total_id_collisions = 0
    total_causal_violations = 0
    all_conservation_ok = True
    dev_cuda = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    while (seg_idx < probe_segments) if probe_segments else ((time.monotonic() - t0) < target_s):
        offset = seg_offsets[seg_idx % len(seg_offsets)]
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
            f"p11_{'probe' if probe_segments else 'soak'}_seg{seg_idx:03d}",
        ]
        args = run_live.parse_args(cli)
        cfg = run_live.load_config(args.config, {"log_path": args.log_path, "speed": args.speed})
        cfg.update(
            {
                "operating_profile": profile,
                "start_s": offset,
                "max_ticks": 80,
                "continue_world": (seg_idx > 0),
            }
        )
        out = run_live.run_session(args, cfg=cfg)
        rdir = Path(out["run"])
        m_s = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        del out
        shutil.rmtree(rdir, ignore_errors=True)
        gc.collect()
        if dev_cuda.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            post_alloc = round(float(torch.cuda.memory_allocated() / (1024 * 1024)), 2)
        else:
            post_alloc = 0.0
        cur_rss = round(float(cpu_rss_current_mib()), 2)
        peak_rss = round(float(cpu_rss_peak_mib()), 2)

        cm = m_s.get("cuda_memory_mib", {})
        alloc_peak = float(_fnum(cm.get("allocated", 0.0)) or 0.0)
        res_peak = float(_fnum(cm.get("reserved", 0.0)) or 0.0)
        if base_post_alloc is None:
            base_post_alloc = post_alloc
        if base_rss is None:
            base_rss = cur_rss
        max_reserved_mib = max(max_reserved_mib, res_peak)
        max_allocated_mib = max(max_allocated_mib, alloc_peak)
        max_rss_mib = max(max_rss_mib, peak_rss)
        sr = m_s.get("spatial_residency") or {}
        if not isinstance(sr.get("errors"), list):
            raise RuntimeError("Missing residency telemetry")
        res_errs = len(sr["errors"])
        pd = m_s.get("p9_dynamic") or {}
        idc = pd.get("identity", {}).get("conflicts_detected")
        cnt = m_s.get("p6_runtime", {}).get("counts", {})
        dynamic_causal = pd.get("out_of_order_rejected")
        runtime_causal = cnt.get("causal_rejections")
        if any(type(x) is not int or x < 0 for x in (idc, dynamic_causal, runtime_causal)):
            raise RuntimeError("Missing or invalid dynamic/causal telemetry")
        cver = dynamic_causal + runtime_causal
        # Final shutdown must account for every submitted item, not just <=.
        work = [
            cnt.get(k)
            for k in (
                "geo_submitted",
                "geo_published",
                "geo_rejected",
                "geo_empty",
                "geo_failed",
                "geo_cancelled",
                "geo_abandoned",
            )
        ]
        cons_ok = (
            cnt.get("conservation_ok") is True
            and all(type(x) is int and x >= 0 for x in work)
            and work[0] == sum(work[1:])
        )
        all_conservation_ok = all_conservation_ok and cons_ok
        total_residency_errors += res_errs
        total_id_collisions += idc
        total_causal_violations += cver

        row = {
            "seg": seg_idx,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "post_alloc_mib": post_alloc,
            "allocated_peak_mib": round(alloc_peak, 2),
            "reserved_peak_mib": round(res_peak, 2),
            "cpu_rss_current_mib": cur_rss,
            "residency_errors": res_errs,
            "identity_conflicts": idc,
            "causal_violations": cver,
            "conservation_ok": cons_ok,
            "ticks": int(m_s.get("harness", {}).get("ticks_delivered", 0)),
        }
        segments.append(row)
        print(
            f"[p11 soak seg {seg_idx:03d} t={row['elapsed_s']:.1f}s] ticks={row['ticks']} "
            f"post_alloc={post_alloc:.2f}MiB res_peak={res_peak:.1f}MiB rss={cur_rss:.1f}MiB err={res_errs}",
            flush=True,
        )
        seg_idx += 1

    actual_minutes = (time.monotonic() - t0) / 60.0
    last_post = segments[-1]["post_alloc_mib"] if segments else 0.0
    last_rss = segments[-1]["cpu_rss_current_mib"] if segments else 0.0
    post_vals = [s["post_alloc_mib"] for s in segments]
    drift_mib = max(post_vals) - min(post_vals) if post_vals else float("inf")
    rss_drift = abs(last_rss - (base_rss if base_rss is not None else last_rss))
    sp_ok = PersistentWorldStore(soak_world).verify_all_chunks_streaming(verify_checksums=True)
    dyn_ok = DynamicWorldReader(soak_world, verify_checksums=True).verify_integrity(
        verify_checksums=True
    )
    shutil.rmtree(soak_world, ignore_errors=True)
    return {
        "profile": profile,
        "mode": "probe" if probe_segments else "full",
        "source_fingerprint": qualify_runtime._source_tree_fingerprint(),
        "actual_minutes": round(actual_minutes, 3),
        "segments_completed": len(segments),
        "total_ticks": sum(s["ticks"] for s in segments),
        "first_post_alloc_mib": round(base_post_alloc if base_post_alloc is not None else 0.0, 2),
        "last_post_alloc_mib": round(last_post, 2),
        "max_post_alloc_mib": round(max(post_vals) if post_vals else 0.0, 2),
        "post_alloc_drift_mib": round(drift_mib, 3),
        "first_rss_mib": round(base_rss if base_rss is not None else 0.0, 2),
        "last_rss_mib": round(last_rss, 2),
        "rss_drift_mib": round(rss_drift, 2),
        "max_rss_peak_mib": round(max_rss_mib, 2),
        "max_allocated_mib": round(max_allocated_mib, 2),
        "max_reserved_mib": round(max_reserved_mib, 2),
        "zero_residency_errors": total_residency_errors == 0,
        "zero_identity_conflicts": total_id_collisions == 0,
        "zero_causal_violations": total_causal_violations == 0,
        "all_conservation_ok": all_conservation_ok,
        "world_integrity_verified": bool(
            sp_ok.get("all_checksums_verified")
            and sp_ok.get("conservation_ok")
            and dyn_ok.get("has_dynamic")
        ),
        "spatial_verify": sp_ok,
        "dynamic_verify": dyn_ok,
        "segments": segments,
    }


def evaluate_p8_1_r06_honest(matched_cohort: dict[str, Any]) -> dict[str, Any]:
    """Evaluate exact frozen spatial mapping-R06 cohort performance gates honestly (binary 1/0) without altering thresholds."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def _req(name: str, cond: bool, detail: str) -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(f"{name}: {detail}")

    p71_ref = (
        json.loads(P71_SUMMARY_PATH.read_text(encoding="utf-8"))
        if P71_SUMMARY_PATH.exists()
        else None
    )
    qualify_mapping._check_cohort_non_regression(
        _req, "p8_1_r06.native_spatial", matched_cohort, p71_ref, require_spatial=True
    )
    # Count exact performance-gate subset corresponding to the historical 22 failures
    perf_keys = [
        k
        for k in checks
        if any(
            sfx in k
            for sfx in (
                "_speed_1.50x",
                "_fps_vs_p71_5pct",
                "_rp50_vs_p71_5pct",
                "_rp95_vs_p71_5pct",
                "_gp50_vs_p71_5pct",
                "_gp95_vs_p71_5pct",
                "_render_p50_25pct",
                "_geo_p50_20pct",
                "_render_p95_non_reg",
                "_geo_p95_non_reg",
            )
        )
    ]
    return {
        "passed": len(failures) == 0,
        "checks_binary": {k: int(v) for k, v in checks.items()},
        "perf_subset_passed": sum(int(checks[k]) for k in perf_keys),
        "perf_subset_total": len(perf_keys),
        "failures": failures,
    }


def _parse_video_check(txt: str) -> dict[str, float]:
    import re

    out: dict[str, float] = {}
    for key, pat in (
        ("flicker_mean", r"mean\s+([0-9.]+)"),
        ("pop10_far_pct", r"far half\s+([0-9.]+)%"),
        ("pop10_near_pct", r"near half\s+([0-9.]+)%"),
        ("pop20_pct", r"popping>20:\s+([0-9.]+)%"),
    ):
        m = re.search(pat, txt)
        if m:
            out[key] = float(m.group(1))
    return out


def evaluate_p11_gates(
    payload: dict[str, Any], expected_metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Fail-closed render quality evaluator enforcing docs/QUALITY_QUALIFICATION.md."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def _req(name: str, cond: bool, detail: str) -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(f"{name}: {detail}")

    if not isinstance(payload, dict) or not payload:
        _req("payload.non_empty", False, "empty payload")
        return {"passed": False, "gates_binary": {}, "checks": checks, "failures": failures}

    p9_ref = (
        json.loads(P9_REF_SUMMARY_PATH.read_text(encoding="utf-8"))
        if P9_REF_SUMMARY_PATH.exists()
        else {}
    )
    p9_matched = p9_ref.get("matched_av2_spatial_319", {})
    p9_hz = float(_fnum(p9_matched.get("achieved_rate_hz")) or 1.9892623372360931)
    p9_rp50 = float(_fnum(p9_matched.get("render_p50_ms")) or 288.42960000110907)
    p9_gp50 = float(_fnum(p9_matched.get("geometry_p50_ms")) or 791.8803000029584)

    # render quality-00..06 artifacts
    meta = payload.get("metadata") or {}
    ok_meta = bool(
        meta.get("git_commit") and meta.get("config_sha256") and int(meta.get("width", 0)) == 1280
    )
    if expected_metadata:
        ok_meta = ok_meta and (
            meta.get("config_sha256_lf") == expected_metadata.get("config_sha256_lf")
        )
    ok_meta = ok_meta and bool(meta.get("source_fingerprint"))
    if expected_metadata:
        ok_meta = ok_meta and meta.get("source_fingerprint") == expected_metadata.get(
            "source_fingerprint"
        )
    _req("p11.metadata_valid", ok_meta, str(meta))
    test_evidence = payload.get("test_evidence") or {}
    _req(
        "p11.00_tests_passed",
        payload.get("pytest_passed") is True
        and test_evidence.get("source_fingerprint") == meta.get("source_fingerprint")
        and type(test_evidence.get("exit_code")) is int
        and test_evidence["exit_code"] == 0
        and type(test_evidence.get("passed")) is int
        and test_evidence["passed"] > 0,
        "full-suite test evidence missing, mismatched or failed",
    )

    p11_baseline = payload.get("baseline") or {}
    _req(
        "p11.01_baseline_present",
        bool(p11_baseline.get("p9_319_reference") and p11_baseline.get("probe_achieved_rate_hz")),
        "missing P11-01 baseline",
    )
    kb = payload.get("kernel_benchmarks") or {}
    _req("p11.02_kernels_present", len(kb.get("benchmarks", {})) >= 5, "missing P11-02 kernels")
    ib = payload.get("inference_benchmarks") or {}
    _req(
        "p11.03_inference_present",
        bool(ib.get("depth_anything_v2_large_b6") and ib.get("difix")),
        "missing P11-03 inference",
    )

    matched = payload.get("matched_319") or {}
    balanced = payload.get("balanced_319") or {}
    mq = payload.get("maximum_quality_319") or {}
    mp = payload.get("maximum_performance_319") or {}

    for nm, coh, min_reps in (
        ("matched_319", matched, 3),
        ("balanced_319", balanced, 3),
        ("maximum_quality_319", mq, 1),
        ("maximum_performance_319", mp, 1),
    ):
        _req(f"p11.{nm}.present", bool(coh), f"missing {nm}")
        for grp in ("cold_start_full_319", "engine_only_warm_319", "full_output_warm_319"):
            g = coh.get(grp) or {}
            reps = g.get("repeats") or []
            _req(f"p11.{nm}.{grp}_reps", len(reps) >= min_reps, f"len={len(reps)} < {min_reps}")
            _req(
                f"p11.{nm}.{grp}_ticks_319",
                bool(reps) and all(int(r.get("ticks", 0)) == 319 for r in reps),
                "expected 319 ticks",
            )
            _req(
                f"p11.{nm}.{grp}_conservation",
                bool(reps) and all(bool(r.get("conservation_ok")) for r in reps),
                "conservation failed",
            )
            _req(
                f"p11.{nm}.{grp}_vram_budget",
                bool(reps)
                and all(0.0 < float(r.get("cuda_reserved_mib", 0.0)) <= 12800.0 for r in reps),
                "VRAM > 12800 MiB",
            )
            _req(
                f"p11.{nm}.{grp}_zero_residency_errors",
                bool(reps) and all(int(r.get("residency_errors", -1)) == 0 for r in reps),
                "residency errors",
            )
            if min_reps >= 3 and "warm" in grp:
                _req(
                    f"p11.{nm}.{grp}_rss_drift_le_256",
                    float(g.get("rss_cross_repeat_drift_mib", 9999.0)) <= 256.0,
                    str(g.get("rss_cross_repeat_drift_mib")),
                )

    # Speedup & stage thresholds across balanced default & maximum_performance
    bal_med_eng = (balanced.get("engine_only_warm_319") or {}).get("median") or {}
    bal_med_full = (balanced.get("full_output_warm_319") or {}).get("median") or {}
    mp_med_eng = (mp.get("engine_only_warm_319") or {}).get("median") or {}
    mp_med_full = (mp.get("full_output_warm_319") or {}).get("median") or {}
    mat_med_cold = (matched.get("cold_start_full_319") or {}).get("median") or {}

    _req(
        "p11.matched_beats_p61_1.50x",
        float(mat_med_cold.get("achieved_rate_hz", 0.0)) >= 2.186839619679883,
        str(mat_med_cold.get("achieved_rate_hz")),
    )
    _req(
        "p11.balanced_speed_2.0x_p9",
        float(bal_med_eng.get("achieved_rate_hz", 0.0)) >= 2.0 * p9_hz,
        f"{bal_med_eng.get('achieved_rate_hz')} < {2.0 * p9_hz:.4f}",
    )
    _req(
        "p11.balanced_render_p50_le_50pct_p9",
        float(bal_med_eng.get("render_p50_ms", 9999.0)) <= 0.5 * p9_rp50,
        f"{bal_med_eng.get('render_p50_ms')} > {0.5 * p9_rp50:.2f}",
    )
    _req(
        "p11.max_perf_geo_p50_le_65pct_p9",
        float(mp_med_eng.get("geometry_p50_ms", 9999.0)) <= 0.65 * p9_gp50,
        f"{mp_med_eng.get('geometry_p50_ms')} > {0.65 * p9_gp50:.2f}",
    )

    # Visual parity vs runtime & temporal stability
    bal_par = (balanced.get("full_output_warm_319") or {}).get("video_parity_vs_p61") or {}
    mq_par = (mq.get("full_output_warm_319") or {}).get("video_parity_vs_p61") or {}
    _req(
        "p11.balanced_p61_parity",
        float(bal_par.get("psnr_mean", 0.0)) >= 29.5
        and float(bal_par.get("ssim_mean", 0.0)) >= 0.93,
        str(bal_par),
    )
    _req(
        "p11.max_quality_p61_parity",
        float(mq_par.get("psnr_mean", 0.0)) >= 30.5 and float(mq_par.get("ssim_mean", 0.0)) >= 0.95,
        str(mq_par),
    )

    mat_vc = _parse_video_check(
        (matched.get("full_output_warm_319") or {}).get("video_check_stdout", "")
    )
    bal_vc = _parse_video_check(
        (balanced.get("full_output_warm_319") or {}).get("video_check_stdout", "")
    )
    _req(
        "p11.matched_temporal_flicker_improved_vs_p9",
        mat_vc.get("pop20_pct", 99.0) < 0.44 and mat_vc.get("flicker_mean", 99.0) < 1.78,
        str(mat_vc),
    )
    _req(
        "p11.balanced_temporal_flicker_improved_vs_p9",
        bal_vc.get("pop20_pct", 99.0) < 0.44 and bal_vc.get("flicker_mean", 99.0) < 1.78,
        str(bal_vc),
    )

    vis = payload.get("visual_eval") or {}
    _req(
        "p11.07_heldout_present",
        bool(vis.get("p9_baseline_heldout") and vis.get("balanced")),
        str(list(vis.keys())),
    )
    _req(
        "p11.07_heldout_nonregression",
        heldout_nonregression(vis),
        "missing/invalid or regressed held-out quality",
    )
    debt = evaluate_p8_1_r06_honest(matched)
    _req("p11.09_p8_1_r06_closed", debt.get("passed") is True, str(debt.get("failures")))

    par = payload.get("pareto") or {}
    _req("p11.09_pareto_present", len(par.get("candidates", [])) >= 5, "missing pareto sweep")

    soak = payload.get("soak") or {}
    for key, passed in soak_checks(soak).items():
        _req(f"p11.10_soak_{key}", passed, f"invalid or failing {key} evidence")
    _req(
        "p11.10_soak_source_match",
        bool(meta.get("source_fingerprint"))
        and soak.get("source_fingerprint") == meta.get("source_fingerprint"),
        "soak source mismatch",
    )

    # Summary binary table render quality-00 .. render quality-10
    p11_gates = {
        "P11-00": int(checks["p11.00_tests_passed"]),
        "P11-01": int(checks["p11.01_baseline_present"]),
        "P11-02": int(checks["p11.02_kernels_present"]),
        "P11-03": int(checks["p11.03_inference_present"]),
        "P11-04": int(checks["p11.02_kernels_present"]),
        "P11-05": int(
            checks["p11.balanced_319.present"]
            and checks["p11.balanced_319.engine_only_warm_319_conservation"]
            and checks["p11.matched_beats_p61_1.50x"]
            and checks["p11.balanced_speed_2.0x_p9"]
            and checks["p11.balanced_render_p50_le_50pct_p9"]
            and checks["p11.max_perf_geo_p50_le_65pct_p9"]
        ),
        "P11-06": int(
            all(
                checks[k]
                for k in checks
                if "vram_budget" in k or "zero_residency_errors" in k or "rss_drift" in k
            )
        ),
        "P11-07": int(
            checks["p11.07_heldout_present"]
            and checks["p11.07_heldout_nonregression"]
            and checks["p11.balanced_p61_parity"]
            and checks["p11.max_quality_p61_parity"]
        ),
        "P11-08": int(
            checks["p11.balanced_temporal_flicker_improved_vs_p9"]
            and checks["p11.matched_temporal_flicker_improved_vs_p9"]
        ),
        "P11-09": int(checks["p11.09_pareto_present"] and checks["p11.09_p8_1_r06_closed"]),
        "P11-10": int(
            checks["p11.10_soak_minutes"]
            and checks["p11.10_soak_post_alloc_drift"]
            and checks["p11.10_soak_vram"]
            and checks["p11.10_soak_integrity"]
            and checks["p11.10_soak_source_match"]
        ),
    }
    return {
        "passed": len(failures) == 0 and all(p11_gates.values()),
        "gates_binary": p11_gates,
        "checks": checks,
        "failures": failures,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--soak_minutes", type=float, default=30.2)
    ap.add_argument("--skip_soak", action="store_true")
    ap.add_argument(
        "--probe_segments",
        type=int,
        default=0,
        help="Short diagnostic only; never full qualification",
    )
    ap.add_argument("--test_evidence", type=Path, default=RUNS_DIR / "p11_test_evidence.json")
    ap.add_argument(
        "--_cohort",
        choices=[
            "all",
            "matched",
            "balanced",
            "maximum_quality",
            "maximum_performance",
            "visual",
            "soak",
        ],
        default="all",
    )
    ap.add_argument("--_cohort_out", default="")
    args = ap.parse_args()

    os.environ["RV_THERMAL"] = "0"
    log_path = Path(args.log).expanduser().resolve()

    if args._cohort != "all":
        assert args._cohort_out, "--_cohort_out required"
        c_out = Path(args._cohort_out)
        c_out.parent.mkdir(parents=True, exist_ok=True)
        if args._cohort == "matched":
            data: Any = _run_matched_cohort(
                log_path,
                {
                    "spatial_world": True,
                    "spatial_streaming": True,
                    "lod_mode": "quality_preserving",
                    "spatial_max_gpu_mb": 256,
                    "spatial_max_cpu_mb": 768,
                },
                "p11_matched",
            )
        elif args._cohort == "balanced":
            data = _run_matched_cohort(log_path, {"operating_profile": "balanced"}, "p11_balanced")
        elif args._cohort == "maximum_quality":
            data = _run_single_profile_cohort(log_path, "maximum_quality", "p11_mq")
        elif args._cohort == "maximum_performance":
            data = _run_single_profile_cohort(log_path, "maximum_performance", "p11_mp")
        elif args._cohort == "visual":
            vis_main = (
                json.loads((RUNS_DIR / "p11_visual_eval.json").read_text(encoding="utf-8"))
                if (RUNS_DIR / "p11_visual_eval.json").exists()
                else {}
            )
            data = {
                "p9_baseline_heldout": vis_main.get("p9_baseline_heldout"),
                "matched_default": visual_quality.evaluate_pairs(
                    ROOT,
                    log_path,
                    max_ticks=80,
                    out_tag="qual_matched",
                    cfg_overrides={
                        "spatial_world": True,
                        "spatial_streaming": True,
                        "lod_mode": "quality_preserving",
                        "spatial_max_gpu_mb": 256,
                        "spatial_max_cpu_mb": 768,
                    },
                ),
                "maximum_quality": visual_quality.evaluate_pairs(
                    ROOT,
                    log_path,
                    max_ticks=80,
                    out_tag="qual_mq",
                    cfg_overrides={"operating_profile": "maximum_quality"},
                ),
                "balanced": visual_quality.evaluate_pairs(
                    ROOT,
                    log_path,
                    max_ticks=80,
                    out_tag="qual_bal",
                    cfg_overrides={"operating_profile": "balanced"},
                ),
                "maximum_performance": visual_quality.evaluate_pairs(
                    ROOT,
                    log_path,
                    max_ticks=80,
                    out_tag="qual_mp",
                    cfg_overrides={"operating_profile": "maximum_performance"},
                ),
            }
        elif args._cohort == "soak":
            data = run_p11_soak(
                log_path,
                target_minutes=args.soak_minutes,
                profile="balanced",
                probe_segments=args.probe_segments,
            )
            (
                RUNS_DIR
                / (
                    "p11_scratch_probe_summary.json"
                    if args.probe_segments
                    else "p11_soak_summary.json"
                )
            ).write_text(json.dumps(data, indent=2), encoding="utf-8")
        c_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return 0

    if args.probe_segments:
        ap.error("--probe_segments requires --_cohort soak")
    meta = qualify_runtime.collect_qualification_metadata(log_path)
    out_qual = RUNS_DIR / "p11_qualification_summary.json"
    out_perf = RUNS_DIR / "p11_performance_summary.json"
    out_quality = RUNS_DIR / "p11_quality_summary.json"

    def _run_iso(cname: str) -> Any:
        tmp = RUNS_DIR / f".p11_{cname}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--log",
            str(log_path),
            "--_cohort",
            cname,
            "--_cohort_out",
            str(tmp),
        ]
        if cname == "soak":
            cmd.extend(["--soak_minutes", str(args.soak_minutes)])
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        d = json.loads(tmp.read_text(encoding="utf-8"))
        tmp.unlink(missing_ok=True)
        return d

    payload: dict[str, Any] = {"metadata": meta}
    if args.test_evidence.is_file():
        evidence = json.loads(args.test_evidence.read_text(encoding="utf-8"))
        payload["test_evidence"] = evidence
        payload["pytest_passed"] = evidence.get("exit_code") == 0 and evidence.get(
            "source_fingerprint"
        ) == meta.get("source_fingerprint")
    for key in ("baseline", "kernel_benchmarks", "inference_benchmarks", "pareto"):
        fp = (
            RUNS_DIR
            / {
                "baseline": "p11_baseline_summary.json",
                "kernel_benchmarks": "p11_kernel_benchmarks.json",
                "inference_benchmarks": "p11_inference_benchmarks.json",
                "pareto": "p11_pareto_summary.json",
            }[key]
        )
        if fp.exists():
            payload[key] = json.loads(fp.read_text(encoding="utf-8"))

    payload["matched_319"] = _run_iso("matched")
    payload["p8_1_r06"] = evaluate_p8_1_r06_honest(payload["matched_319"])
    out_qual.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["balanced_319"] = _run_iso("balanced")
    out_qual.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["maximum_quality_319"] = _run_iso("maximum_quality")
    payload["maximum_performance_319"] = _run_iso("maximum_performance")
    out_qual.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["visual_eval"] = _run_iso("visual")
    out_qual.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    soak_p = RUNS_DIR / "p11_soak_summary.json"
    if not args.skip_soak:
        payload["soak"] = _run_iso("soak")
    elif soak_p.exists():
        payload["soak"] = json.loads(soak_p.read_text(encoding="utf-8"))

    gates = evaluate_p11_gates(payload, expected_metadata=meta)
    payload["gates"] = gates
    out_qual.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    perf_summary = {
        "metadata": meta,
        "matched_319": payload["matched_319"],
        "balanced_319": payload["balanced_319"],
        "maximum_quality_319": payload["maximum_quality_319"],
        "maximum_performance_319": payload["maximum_performance_319"],
        "pareto": payload.get("pareto"),
        "p8_1_r06": payload["p8_1_r06"],
        "soak": payload.get("soak"),
    }
    out_perf.write_text(json.dumps(perf_summary, indent=2), encoding="utf-8")

    qual_summary = {
        "metadata": meta,
        "visual_eval": payload["visual_eval"],
        "balanced_video_parity_vs_p61": (
            payload["balanced_319"].get("full_output_warm_319") or {}
        ).get("video_parity_vs_p61"),
        "maximum_quality_video_parity_vs_p61": (
            payload["maximum_quality_319"].get("full_output_warm_319") or {}
        ).get("video_parity_vs_p61"),
        "maximum_performance_video_parity_vs_p61": (
            payload["maximum_performance_319"].get("full_output_warm_319") or {}
        ).get("video_parity_vs_p61"),
        "matched_video_parity_vs_p61": (
            payload["matched_319"].get("full_output_warm_319") or {}
        ).get("video_parity_vs_p61"),
        "temporal_checks": {
            "matched": (payload["matched_319"].get("full_output_warm_319") or {}).get(
                "video_check_stdout"
            ),
            "balanced": (payload["balanced_319"].get("full_output_warm_319") or {}).get(
                "video_check_stdout"
            ),
            "maximum_quality": (
                payload["maximum_quality_319"].get("full_output_warm_319") or {}
            ).get("video_check_stdout"),
            "maximum_performance": (
                payload["maximum_performance_319"].get("full_output_warm_319") or {}
            ).get("video_check_stdout"),
        },
    }
    out_quality.write_text(json.dumps(qual_summary, indent=2), encoding="utf-8")
    print("P11 Qualification Gates:", json.dumps(gates, indent=2), flush=True)
    return 0 if gates["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
