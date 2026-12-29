"""runtime reliability-10 Full GPU, Quality, Parity, Realtime Adaptive, and Continuous Soak Qualification Runner."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.runtime.pipeline.telemetry import cpu_rss_peak_mib
from reality_view.cli import capture as run_live

DEFAULT_LOG = Path(
    os.environ.get(
        "RV_TEST_LOG", "E:/Development/Datasets/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"
    )
)
DEFAULT_CFG = str(ROOT / "configs" / "reality_view_av2_16g.yaml")
P61_BASELINE_RUN = ROOT / "runs" / "20261219_182324_p61_tour319_full"


def _load_metrics(run_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "metrics.json").read_text(encoding="utf-8"))


def _git_head_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def _config_digest(cfg_path: Path) -> str:
    return hashlib.sha256(cfg_path.read_bytes()).hexdigest()


def _config_canonical_digest(cfg_path: Path) -> str:
    """Line-ending-normalized config digest handling Windows CRLF vs Git LF cleanly."""
    return hashlib.sha256(cfg_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _source_tree_fingerprint() -> str:
    """Compute a deterministic LF-normalized SHA256 fingerprint across src/, tools/, and configs/."""
    h = hashlib.sha256()
    for sub in ("src", "tools", "configs"):
        base = ROOT / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix not in (".py", ".yaml", ".yml", ".cu", ".cuh", ".cpp", ".h"):
                continue
            rel = p.relative_to(ROOT).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
            h.update(b"\n")
    return h.hexdigest()


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def collect_qualification_metadata(log_path: Path, cfg_path: Path | None = None) -> dict[str, Any]:
    import yaml

    cp = Path(cfg_path) if cfg_path is not None else Path(DEFAULT_CFG)
    cfg = yaml.safe_load(cp.read_text(encoding="utf-8")) or {}
    return {
        "git_commit": _git_head_sha(),
        "config_path": str(cp),
        "config_sha256": _config_digest(cp),
        "config_sha256_lf": _config_canonical_digest(cp),
        "source_fingerprint": _source_tree_fingerprint(),
        "dataset_log": str(log_path),
        "width": int(cfg.get("width", 1280)),
        "height": int(cfg.get("height", 720)),
        "geometry_hz": int(cfg.get("geometry_hz", 6)),
        "depth_model": str(cfg.get("depth_model", "depth-anything/Depth-Anything-V2-Large-hf")),
        "refiner_model": str(cfg.get("refiner_model", cfg.get("refiner", "nvidia/difix"))),
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _extract_summary(m: dict[str, Any], run_dir: str | Path) -> dict[str, Any]:
    lat = m.get("latency_ms", {})
    p6 = m.get("p6_runtime", {})
    rates = p6.get("rates_hz", {})
    cnt = p6.get("counts", {})
    cm = m.get("cuda_memory_mib", {})
    gf = m.get("gaussians_final", {})
    ag = m.get("async_geometry", {})
    rc = p6.get("runtime_control", {})
    sr = m.get("spatial_residency") or {}
    return {
        "run_dir": str(run_dir),
        "ticks": int(m.get("harness", {}).get("ticks_delivered", 0)),
        "elapsed_wall_s": float(p6.get("elapsed_wall_s", 0.0)),
        "warmup_ms": float(p6.get("warmup_ms", 0.0)),
        "achieved_rate_hz": float(m.get("achieved_rate_hz", 0.0)),
        "steady_state_render_fps": float(rates.get("steady_state_render_fps", 0.0)),
        "valid_rendered_fps": float(rates.get("valid_rendered_fps", 0.0)),
        "render_p50_ms": float(lat.get("render", {}).get("p50", 0.0)),
        "render_p95_ms": float(lat.get("render", {}).get("p95", 0.0)),
        "geometry_p50_ms": float(lat.get("geometry", {}).get("p50", 0.0)),
        "geometry_p95_ms": float(lat.get("geometry", {}).get("p95", 0.0)),
        "geo_n": int(lat.get("geometry", {}).get("n", 0)),
        "geo_published": int(cnt.get("geo_published", ag.get("consumed", 0))),
        "skipped": int(ag.get("skipped", 0)),
        "stale_rejected": int(cnt.get("stale_rejections", 0)),
        "timeouts": int(cnt.get("timeouts", 0)),
        "conservation_ok": bool(cnt.get("conservation_ok", True)),
        "cuda_alloc_mib": float(cm.get("allocated", 0.0)),
        "cuda_reserved_mib": float(cm.get("reserved", 0.0)),
        "cpu_rss_peak_mib": float(p6.get("resources", {}).get("cpu_rss_peak_mib", 0.0)),
        "static_gaussians": int(gf.get("static", 0)),
        "dynamic_gaussians": int(gf.get("dynamic", 0)),
        "mode": rc.get("mode", "quality_preserving"),
        "degrade_transitions": int(rc.get("degrade_transitions", 0)),
        "recover_transitions": int(rc.get("recover_transitions", 0)),
        "spatial_enabled": bool(m.get("spatial_residency") is not None),
        "residency_errors": len(sr.get("errors", [])) if isinstance(sr, dict) else 0,
    }


def _run_one(
    name: str,
    log_path: Path,
    cfg_overrides: dict[str, Any] | None = None,
    record: bool = False,
    save_world: str | None = None,
    dump_dir: str | None = None,
    tour: bool = True,
    extra_env: dict[str, str] | None = None,
    fresh_subprocess: bool = False,
) -> dict[str, Any]:
    if extra_env or fresh_subprocess:
        # Execute in a clean child Python subprocess for cold-start measurements or isolated env overrides.
        script = (
            "import json, sys; from reality_view.cli import capture as run_live; "
            "p = json.loads(sys.argv[1]); "
            "args = run_live.parse_args(p['cli']); "
            "cfg = run_live.load_config(args.config, {'log_path': args.log_path, 'speed': args.speed}); "
            "cfg.update(p['ov']); "
            "out = run_live.run_session(args, cfg=cfg); "
            "print('__RUN_OUT__' + json.dumps({'run': out['run']}))"
        )
        cli = ["--config", DEFAULT_CFG, "--log_path", str(log_path), "--headless", "--name", name]
        if tour:
            cli.append("--tour")
        if not record:
            cli.append("--no_record")
        if save_world:
            cli.extend(["--save_world", save_world])
        if dump_dir:
            cli.extend(["--dump", dump_dir])
        env = os.environ.copy()
        env["RV_THERMAL"] = "0"
        if extra_env:
            env.update(extra_env)
        t_proc0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-c", script, json.dumps({"cli": cli, "ov": cfg_overrides or {}})],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        proc_wall_s = round(time.perf_counter() - t_proc0, 3)
        run_dir = None
        for ln in proc.stdout.splitlines():
            if ln.startswith("__RUN_OUT__"):
                run_dir = json.loads(ln[len("__RUN_OUT__") :])["run"]
        assert run_dir is not None, proc.stdout[-500:] + "\n" + proc.stderr[-500:]
        out = _extract_summary(_load_metrics(run_dir), run_dir)
        out["process_wall_s"] = proc_wall_s
        return out

    cli = ["--config", DEFAULT_CFG, "--log_path", str(log_path), "--headless", "--name", name]
    if tour:
        cli.append("--tour")
    if not record:
        cli.append("--no_record")
    if save_world:
        cli.extend(["--save_world", save_world])
    if dump_dir:
        cli.extend(["--dump", dump_dir])
    args = run_live.parse_args(cli)
    cfg = run_live.load_config(args.config, {"log_path": args.log_path, "speed": args.speed})
    if cfg_overrides:
        cfg.update(cfg_overrides)
    out = run_live.run_session(args, cfg=cfg)
    run_dir = out["run"]
    return _extract_summary(_load_metrics(run_dir), run_dir)


def _compute_psnr_ssim(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    af = a.astype(np.float64) / 255.0
    bf = b.astype(np.float64) / 255.0
    mse = float(np.mean((af - bf) ** 2))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))
    c1, c2 = 0.01**2, 0.03**2
    mu_x = cv2.GaussianBlur(af, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(bf, (11, 11), 1.5)
    sig_x = cv2.GaussianBlur(af * af, (11, 11), 1.5) - mu_x * mu_x
    sig_y = cv2.GaussianBlur(bf * bf, (11, 11), 1.5) - mu_y * mu_y
    sig_xy = cv2.GaussianBlur(af * bf, (11, 11), 1.5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sig_x + sig_y + c2)
    )
    return psnr, float(np.mean(ssim_map))


def _compare_videos(vid_a: Path, vid_b: Path, sample_step: int = 8) -> dict[str, Any]:
    ca, cb = cv2.VideoCapture(str(vid_a)), cv2.VideoCapture(str(vid_b))
    na = int(ca.get(cv2.CAP_PROP_FRAME_COUNT))
    nb = int(cb.get(cv2.CAP_PROP_FRAME_COUNT))
    psnrs, ssims = [], []
    idx = 0
    while True:
        oka, fa = ca.read()
        okb, fb = cb.read()
        if not oka or not okb:
            break
        if idx % sample_step == 0:
            if fa.shape != fb.shape:
                fb = cv2.resize(fb, (fa.shape[1], fa.shape[0]))
            p, s = _compute_psnr_ssim(fa, fb)
            psnrs.append(p)
            ssims.append(s)
        idx += 1
    ca.release()
    cb.release()
    return {
        "frames_a": na,
        "frames_b": nb,
        "compared": len(psnrs),
        "psnr_mean": round(float(np.mean(psnrs)) if psnrs else 0.0, 3),
        "psnr_p50": round(float(np.median(psnrs)) if psnrs else 0.0, 3),
        "ssim_mean": round(float(np.mean(ssims)) if ssims else 0.0, 4),
        "ssim_p50": round(float(np.median(ssims)) if ssims else 0.0, 4),
    }


def _compare_dumps(dump_a: Path, dump_b: Path) -> dict[str, Any]:
    files_a = sorted(dump_a.glob("*.npz"))
    psnrs, ssims, d_maes, alpha_diffs = [], [], [], []
    for fa in files_a:
        fb = dump_b / fa.name
        if not fb.exists():
            continue
        da, db = np.load(fa), np.load(fb)
        p, s = _compute_psnr_ssim(da["img"], db["img"])
        psnrs.append(p)
        ssims.append(s)
        d0, d1 = da["depth"].astype(np.float32), db["depth"].astype(np.float32)
        fin = np.isfinite(d0) & np.isfinite(d1)
        if np.any(fin):
            d_maes.append(float(np.mean(np.abs(d0[fin] - d1[fin]))))
        alpha_diffs.append(
            float(
                np.mean(
                    np.abs(da["alpha"].astype(np.float32) - db["alpha"].astype(np.float32)) / 255.0
                )
            )
        )
    return {
        "ticks_compared": len(psnrs),
        "psnr_mean": round(float(np.mean(psnrs)) if psnrs else 0.0, 3),
        "ssim_mean": round(float(np.mean(ssims)) if ssims else 0.0, 4),
        "depth_mae_m": round(float(np.mean(d_maes)) if d_maes else 0.0, 5),
        "alpha_mae": round(float(np.mean(alpha_diffs)) if alpha_diffs else 0.0, 5),
    }


def _median_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact unrounded medians so threshold checks never pass due to display rounding."""
    keys = [
        "achieved_rate_hz",
        "steady_state_render_fps",
        "valid_rendered_fps",
        "render_p50_ms",
        "render_p95_ms",
        "geometry_p50_ms",
        "geometry_p95_ms",
        "cuda_alloc_mib",
        "cuda_reserved_mib",
        "static_gaussians",
        "dynamic_gaussians",
        "elapsed_wall_s",
        "warmup_ms",
    ]
    return {k: float(statistics.median(float(r[k]) for r in rows)) for k in keys}


def _verify_world_and_video(run_dir: Path, world_dir: Path, ply_out: Path) -> dict[str, Any]:
    vid_path = run_dir / "demo.mp4"
    cap = cv2.VideoCapture(str(vid_path))
    n_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok_read, _ = cap.read()
    cap.release()
    vc_res = subprocess.run(
        [sys.executable, str(ROOT / "src/reality_view/evaluation/video_check.py"), str(run_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src/reality_view/cli/export_world.py"),
            "--world",
            str(world_dir),
            "--out",
            str(ply_out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    wm = np.load(world_dir / "world_map.npz")
    world_stats = {
        "world_points": int(wm["xyz"].shape[0]),
        "ply_exists": ply_out.exists(),
        "ply_bytes": int(ply_out.stat().st_size) if ply_out.exists() else 0,
    }
    video_parity = (
        _compare_videos(P61_BASELINE_RUN / "demo.mp4", vid_path, sample_step=8)
        if (P61_BASELINE_RUN / "demo.mp4").exists()
        else {}
    )
    return {
        "video_frames": n_vid_frames,
        "video_readable": bool(ok_read and n_vid_frames == 319),
        "video_check_stdout": vc_res.stdout.strip(),
        "video_parity_vs_p61": video_parity,
        "world_export": world_stats,
    }


def run_matched_319(
    log_path: Path,
    cfg_overrides: dict[str, Any] | None = None,
    tag: str = "p7_1",
) -> dict[str, Any]:
    """Matched 319f benchmark protocol (never mixing output configs or cold/warm)."""
    p61_base = (
        _extract_summary(_load_metrics(P61_BASELINE_RUN), P61_BASELINE_RUN)
        if P61_BASELINE_RUN.exists()
        else {}
    )

    # 1. C: Cold-Start Full-Output Benchmark (3x fresh cold subprocesses with --record --save_world, matching runtime)
    cold_reps = []
    cold_outputs = []
    for idx in (1, 2, 3):
        wdir = ROOT / "runs" / f"{tag}_world_cold_r{idx}"
        ply_out = ROOT / "runs" / f"{tag}_world_cold_r{idx}.ply"
        r = _run_one(
            f"{tag}_cold_full_r{idx}",
            log_path,
            cfg_overrides=cfg_overrides,
            record=True,
            save_world=str(wdir),
            tour=True,
            fresh_subprocess=True,
        )
        cold_reps.append(r)
        print(f"[{tag} 319 cold full rep {idx}]", json.dumps(r))
        if idx == 1:
            cold_outputs.append(_verify_world_and_video(Path(r["run_dir"]), wdir, ply_out))

    # 2. Pre-warm model & CUDA caches once cleanly so Groups A and B are strictly Warm-Start matched
    pre_ov = dict(cfg_overrides or {})
    pre_ov["max_ticks"] = 15
    prewarm = _run_one(f"{tag}_prewarm_15", log_path, cfg_overrides=pre_ov, record=False, tour=True)
    print(f"[{tag} prewarm 15t]", json.dumps(prewarm))

    # 3. A: Engine-Only Warm-Start Benchmark (3x identical --no_record, no --save_world)
    engine_reps = []
    for idx in (1, 2, 3):
        r = _run_one(
            f"{tag}_engine_warm_r{idx}",
            log_path,
            cfg_overrides=cfg_overrides,
            record=False,
            save_world=None,
            tour=True,
        )
        engine_reps.append(r)
        print(f"[{tag} 319 engine warm rep {idx}]", json.dumps(r))

    # 4. B: Full-Output Warm-Start Benchmark (3x identical --record --save_world)
    full_warm_reps = []
    full_warm_outputs = []
    for idx in (1, 2, 3):
        wdir = ROOT / "runs" / f"{tag}_world_warm_r{idx}"
        ply_out = ROOT / "runs" / f"{tag}_world_warm_r{idx}.ply"
        r = _run_one(
            f"{tag}_full_warm_r{idx}",
            log_path,
            cfg_overrides=cfg_overrides,
            record=True,
            save_world=str(wdir),
            tour=True,
        )
        full_warm_reps.append(r)
        print(f"[{tag} 319 full warm rep {idx}]", json.dumps(r))
        if idx == 1:
            full_warm_outputs.append(_verify_world_and_video(Path(r["run_dir"]), wdir, ply_out))

    return {
        "p61_baseline": p61_base,
        "prewarm": prewarm,
        "cold_start_full_319": {
            "mode": "cold_subprocess_full_output",
            "repeats": cold_reps,
            "median": _median_rows(cold_reps),
            **cold_outputs[0],
        },
        "engine_only_warm_319": {
            "mode": "warm_in_process_engine_only",
            "repeats": engine_reps,
            "median": _median_rows(engine_reps),
        },
        "full_output_warm_319": {
            "mode": "warm_in_process_full_output",
            "repeats": full_warm_reps,
            "median": _median_rows(full_warm_reps),
            **full_warm_outputs[0],
        },
    }


def evaluate_qualification_gates(
    payload: dict[str, Any],
    mode: str = "full",
    expected_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Programmatically verify runtime reliability / runtime reliability / spatial mapping performance, output, and quality thresholds without fallbacks."""
    if mode not in ("full", "partial"):
        raise ValueError(f"invalid gate evaluation mode={mode!r}; expected 'full' or 'partial'")
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def _req(name: str, cond: bool, detail: str) -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(f"{name}: {detail}")

    if not isinstance(payload, dict) or not payload:
        _req("payload.non_empty", False, "qualification payload is empty")
        return {"passed": False, "mode": mode, "checks": checks, "failures": failures}

    # Metadata & run provenance verification (no stale commit/config mixing).
    meta = payload.get("metadata")
    if mode == "full" or meta is not None:
        _req(
            "metadata.present",
            isinstance(meta, dict) and bool(meta),
            "missing qualification metadata",
        )
        if isinstance(meta, dict):
            for mkey in (
                "git_commit",
                "config_sha256",
                "dataset_log",
                "width",
                "height",
                "geometry_hz",
            ):
                _req(f"metadata.{mkey}", bool(meta.get(mkey)), f"missing metadata.{mkey}")
            if expected_metadata:
                for ek in ("git_commit", "dataset_log", "width", "height", "geometry_hz"):
                    if expected_metadata.get(ek) is not None and expected_metadata.get(ek) != "":
                        _req(
                            f"metadata.match_{ek}",
                            meta.get(ek) == expected_metadata.get(ek),
                            f"stale/mismatched {ek}: {meta.get(ek)!r} != {expected_metadata.get(ek)!r}",
                        )
                exp_cfg_lf = expected_metadata.get("config_sha256_lf")
                exp_cfg_raw = expected_metadata.get("config_sha256")
                got_cfg_lf = meta.get("config_sha256_lf")
                got_cfg_raw = meta.get("config_sha256")
                if exp_cfg_lf and got_cfg_lf:
                    cfg_match = got_cfg_lf == exp_cfg_lf
                elif exp_cfg_raw and got_cfg_raw:
                    cfg_match = got_cfg_raw == exp_cfg_raw
                else:
                    cfg_match = False if (exp_cfg_lf or exp_cfg_raw) else True
                _req(
                    "metadata.match_config_sha256",
                    cfg_match,
                    f"mismatched config digest: lf={got_cfg_lf!r}!={exp_cfg_lf!r} raw={got_cfg_raw!r}!={exp_cfg_raw!r}",
                )

    matched = payload.get("matched_319")
    if mode == "full":
        _req(
            "matched_319.present",
            isinstance(matched, dict) and bool(matched),
            "missing matched_319",
        )
    if isinstance(matched, dict) and matched:
        base = matched.get("p61_baseline")
        base_nums = (
            [
                _finite_float(base.get(k))
                for k in (
                    "achieved_rate_hz",
                    "render_p50_ms",
                    "render_p95_ms",
                    "geometry_p50_ms",
                    "geometry_p95_ms",
                )
            ]
            if isinstance(base, dict)
            else []
        )
        has_base = isinstance(base, dict) and all(v is not None and v > 0.0 for v in base_nums)
        _req("matched_319.baseline_present", has_base, f"invalid or missing p61_baseline: {base!r}")
        if has_base:
            base_hz = float(base_nums[0])
            base_rp50 = float(base_nums[1])
            base_rp95 = float(base_nums[2])
            base_gp50 = float(base_nums[3])
            base_gp95 = float(base_nums[4])

            req_groups = ("engine_only_warm_319", "full_output_warm_319", "cold_start_full_319")
            present_groups = [k for k in req_groups if matched.get(k)]
            if mode == "partial":
                _req(
                    "matched_319.any_group",
                    len(present_groups) > 0,
                    "no matched_319 cohorts present",
                )
            for grp_key in req_groups:
                grp = matched.get(grp_key)
                if mode == "partial" and not grp:
                    continue
                _req(
                    f"{grp_key}.present", isinstance(grp, dict) and bool(grp), f"missing {grp_key}"
                )
                if not isinstance(grp, dict) or not grp:
                    continue
                reps = grp.get("repeats") or []
                _req(
                    f"{grp_key}.repeats_ge_3",
                    isinstance(reps, list) and len(reps) >= 3,
                    f"repeats={len(reps) if isinstance(reps, list) else type(reps).__name__} < 3",
                )
                if not isinstance(reps, list) or not reps:
                    continue
                if all(isinstance(r, dict) and "run_dir" in r for r in reps):
                    run_dirs = [str(r.get("run_dir", "")) for r in reps]
                    _req(
                        f"{grp_key}.independent_repeats",
                        all(bool(d) for d in run_dirs) and len(set(run_dirs)) == len(reps),
                        f"duplicate or missing repeat run_dir: {run_dirs}",
                    )
                hz_vals = [
                    _finite_float(r.get("achieved_rate_hz")) if isinstance(r, dict) else None
                    for r in reps
                ]
                rp50_vals = [
                    _finite_float(r.get("render_p50_ms")) if isinstance(r, dict) else None
                    for r in reps
                ]
                rp95_vals = [
                    _finite_float(r.get("render_p95_ms")) if isinstance(r, dict) else None
                    for r in reps
                ]
                gp50_vals = [
                    _finite_float(r.get("geometry_p50_ms")) if isinstance(r, dict) else None
                    for r in reps
                ]
                gp95_vals = [
                    _finite_float(r.get("geometry_p95_ms")) if isinstance(r, dict) else None
                    for r in reps
                ]
                vram_vals = [
                    _finite_float(r.get("cuda_reserved_mib")) if isinstance(r, dict) else None
                    for r in reps
                ]
                valid_nums = all(
                    v is not None and v > 0.0
                    for arr in (hz_vals, rp50_vals, rp95_vals, gp50_vals, gp95_vals, vram_vals)
                    for v in arr
                )
                _req(
                    f"{grp_key}.finite_metrics",
                    valid_nums,
                    "non-finite or non-positive repeat metrics",
                )
                if not valid_nums:
                    continue

                # Compute exact unrounded medians directly from repeat measurements.
                hz_med = float(statistics.median(float(v) for v in hz_vals if v is not None))
                rp50_med = float(statistics.median(float(v) for v in rp50_vals if v is not None))
                rp95_med = float(statistics.median(float(v) for v in rp95_vals if v is not None))
                gp50_med = float(statistics.median(float(v) for v in gp50_vals if v is not None))
                gp95_med = float(statistics.median(float(v) for v in gp95_vals if v is not None))

                _req(
                    f"{grp_key}.speed_1.50x",
                    hz_med >= 1.50 * base_hz,
                    f"{hz_med:.6f} < {1.50 * base_hz:.6f}",
                )
                _req(
                    f"{grp_key}.render_p50_25pct",
                    rp50_med <= 0.75 * base_rp50,
                    f"{rp50_med:.4f} > {0.75 * base_rp50:.4f}",
                )
                _req(
                    f"{grp_key}.geo_p50_20pct",
                    gp50_med <= 0.80 * base_gp50,
                    f"{gp50_med:.4f} > {0.80 * base_gp50:.4f}",
                )
                _req(
                    f"{grp_key}.render_p95_non_reg",
                    rp95_med <= base_rp95,
                    f"{rp95_med:.4f} > {base_rp95:.4f}",
                )
                _req(
                    f"{grp_key}.geo_p95_non_reg",
                    gp95_med <= base_gp95,
                    f"{gp95_med:.4f} > {base_gp95:.4f}",
                )
                _req(
                    f"{grp_key}.vram_le_12.5gib",
                    all(0.0 < float(v) <= 12800.0 for v in vram_vals if v is not None),
                    f"reserved={vram_vals}",
                )
                _req(
                    f"{grp_key}.conservation_ok",
                    all(bool(r.get("conservation_ok")) for r in reps),
                    "telemetry conservation failed",
                )
                _req(
                    f"{grp_key}.zero_skips",
                    all(int(r.get("skipped", -1)) == 0 for r in reps),
                    "unexpected skips in quality_preserving 319f",
                )
                if "full" in grp_key or "video_readable" in grp:
                    _req(
                        f"{grp_key}.video_319",
                        bool(grp.get("video_readable") and int(grp.get("video_frames", 0)) == 319),
                        f"frames={grp.get('video_frames')}, readable={grp.get('video_readable')}",
                    )
                    we = grp.get("world_export") or {}
                    _req(
                        f"{grp_key}.world_ply",
                        bool(we.get("ply_exists") and int(we.get("world_points", 0)) >= 14_000_000),
                        str(we),
                    )
                    vp = grp.get("video_parity_vs_p61") or {}
                    psnr_v = _finite_float(vp.get("psnr_mean"))
                    ssim_v = _finite_float(vp.get("ssim_mean"))
                    _req(
                        f"{grp_key}.psnr_ssim",
                        psnr_v is not None
                        and ssim_v is not None
                        and psnr_v >= 30.0
                        and ssim_v >= 0.94,
                        str(vp),
                    )

    cs = payload.get("core_scenarios")
    if mode == "full":
        _req("core_scenarios.present", isinstance(cs, dict) and bool(cs), "missing core_scenarios")
    if isinstance(cs, dict) and cs:
        reps100 = cs.get("oracle_100_repeats") or []
        if mode == "full" or "oracle_100_repeats" in cs or "oracle_100_median" in cs:
            _req(
                "core.oracle_100_repeats_ge_3",
                isinstance(reps100, list) and len(reps100) >= 3,
                f"len={len(reps100) if isinstance(reps100, list) else 0}",
            )
            hz100_vals = (
                [
                    _finite_float(r.get("achieved_rate_hz")) if isinstance(r, dict) else None
                    for r in reps100
                ]
                if isinstance(reps100, list)
                else []
            )
            hz100 = (
                float(statistics.median(float(v) for v in hz100_vals if v is not None))
                if hz100_vals and all(v is not None for v in hz100_vals)
                else 0.0
            )
            _req("core.oracle_100_speed", hz100 >= 2.0, str(hz100))
        if mode == "full" or "cuda_vs_torch_40_parity" in cs:
            par = cs.get("cuda_vs_torch_40_parity") or {}
            par_ssim = _finite_float(par.get("ssim_mean"))
            _req("core.cuda_vs_torch_parity", par_ssim is not None and par_ssim >= 0.995, str(par))
        req_core = (
            "oracle_40_sync_cuda",
            "oracle_40_sync_torch",
            "oracle_40_async",
            "camera_40_sync",
            "camera_40_async",
            "camera_100_async",
            "stress_160_start0",
            "stress_160_start8",
            "realtime_adaptive_319",
        )
        for k in req_core:
            if mode == "partial" and k not in cs:
                continue
            _req(f"core.{k}_present", isinstance(cs.get(k), dict), f"missing core.{k}")
            if isinstance(cs.get(k), dict):
                _req(f"core.{k}_conservation", bool(cs[k].get("conservation_ok")), k)
                kv = _finite_float(cs[k].get("cuda_reserved_mib"))
                _req(
                    f"core.{k}_vram",
                    kv is not None and 0.0 < kv <= 12800.0,
                    str(cs[k].get("cuda_reserved_mib")),
                )

    soak = payload.get("soak")
    if mode == "full":
        _req("soak.present", isinstance(soak, dict) and bool(soak), "missing soak summary")
    if isinstance(soak, dict) and soak:
        s_min = _finite_float(soak.get("actual_minutes"))
        s_res = _finite_float(soak.get("max_reserved_mib"))
        s_p0 = _finite_float(soak.get("first_post_alloc_mib"))
        s_p1 = _finite_float(soak.get("last_post_alloc_mib"))
        _req(
            "soak.minutes_ge_30",
            s_min is not None and s_min >= 30.0,
            str(soak.get("actual_minutes")),
        )
        _req(
            "soak.segments_ge_1",
            int(soak.get("segments_completed", 0)) >= 1,
            str(soak.get("segments_completed")),
        )
        _req(
            "soak.vram_le_12.5gib",
            s_res is not None and 0.0 < s_res <= 12800.0,
            str(soak.get("max_reserved_mib")),
        )
        _req(
            "soak.zero_post_leak",
            s_p0 is not None and s_p1 is not None and s_p1 <= s_p0 + 16.0,
            str(soak),
        )
        _req(
            "soak.conservation_ok",
            bool(soak.get("all_conservation_ok")),
            "soak conservation failed",
        )

    if not checks:
        _req("gates.non_empty_checks", False, "no qualification checks evaluated")

    return {"passed": len(failures) == 0, "mode": mode, "checks": checks, "failures": failures}


def run_main_319(log_path: Path) -> dict[str, Any]:
    return run_matched_319(log_path)


def run_core_scenarios(log_path: Path) -> dict[str, Any]:
    reps100 = []
    for idx in (1, 2, 3):
        r = _run_one(f"p7_q_100_r{idx}", log_path, cfg_overrides={"max_ticks": 100}, tour=True)
        reps100.append(r)
        print(f"[100 rep {idx}]", json.dumps(r))

    dump_cuda = ROOT / "runs" / "p7_q_dump_cuda"
    dump_torch = ROOT / "runs" / "p7_q_dump_torch"
    oracle_sync_cu = _run_one(
        "p7_q_40_sync_cuda",
        log_path,
        cfg_overrides={"max_ticks": 40, "sync_geometry": True},
        dump_dir=str(dump_cuda),
    )
    oracle_sync_torch = _run_one(
        "p7_q_40_sync_torch",
        log_path,
        cfg_overrides={"max_ticks": 40, "sync_geometry": True},
        dump_dir=str(dump_torch),
        extra_env={"RV_NO_CUDA_KERNELS": "1"},
    )
    cuda_vs_torch_parity = _compare_dumps(dump_cuda, dump_torch)
    oracle_async_40 = _run_one(
        "p7_q_40_async",
        log_path,
        cfg_overrides={"max_ticks": 40, "sync_geometry": False},
    )

    cam_sync_40 = _run_one(
        "p7_q_cam_40_sync",
        log_path,
        cfg_overrides={"max_ticks": 40, "sync_geometry": True, "geometry": "camera"},
    )
    cam_async_40 = _run_one(
        "p7_q_cam_40_async",
        log_path,
        cfg_overrides={"max_ticks": 40, "sync_geometry": False, "geometry": "camera"},
    )
    cam_long_100 = _run_one(
        "p7_q_cam_100_async",
        log_path,
        cfg_overrides={"max_ticks": 100, "sync_geometry": False, "geometry": "camera"},
    )

    stress_seg_0 = _run_one(
        "p7_q_stress_160_s0",
        log_path,
        cfg_overrides={"start_s": 0.0, "max_ticks": 160},
    )
    stress_seg_8 = _run_one(
        "p7_q_stress_160_s8",
        log_path,
        cfg_overrides={"start_s": 8.0, "max_ticks": 160},
    )

    realtime_adaptive = _run_one(
        "p7_q_realtime_adaptive",
        log_path,
        cfg_overrides={
            "max_ticks": 319,
            "realtime": True,
            "sync_geometry": False,
            "runtime_mode": "realtime_adaptive",
            "adaptive_runtime": True,
            "wait_warmup_sync": True,
            "geo_budget_ms": 900.0,
            "max_geo_age_ms": 1200.0,
            "adaptive_target_tick_ms": 300.0,
            "adaptive_escalate_ticks": 2,
            "adaptive_recover_ticks": 3,
            "adaptive_cooldown_s": 0.2,
        },
    )

    return {
        "oracle_100_repeats": reps100,
        "oracle_100_median": _median_rows(reps100),
        "oracle_40_sync_cuda": oracle_sync_cu,
        "oracle_40_sync_torch": oracle_sync_torch,
        "cuda_vs_torch_40_parity": cuda_vs_torch_parity,
        "oracle_40_async": oracle_async_40,
        "camera_40_sync": cam_sync_40,
        "camera_40_async": cam_async_40,
        "camera_100_async": cam_long_100,
        "stress_160_start0": stress_seg_0,
        "stress_160_start8": stress_seg_8,
        "realtime_adaptive_319": realtime_adaptive,
    }


def run_continuous_soak(
    log_path: Path,
    soak_minutes: float = 30.0,
    soak_out: Path | None = None,
) -> dict[str, Any]:
    """Multi-segment continuous in-process soak monitoring VRAM, CPU RSS, threads, CUDA, and outputs."""
    os.environ["RV_THERMAL"] = "0"
    start_s = time.perf_counter()
    target_s = float(soak_minutes) * 60.0
    segments: list[dict[str, Any]] = []
    seg_offsets = (0.0, 4.0, 8.0)
    idx = 0
    while (time.perf_counter() - start_s) < target_s:
        offset = seg_offsets[idx % len(seg_offsets)]
        r = _run_one(
            f"p7_soak_seg{idx:03d}",
            log_path,
            cfg_overrides={"start_s": offset, "max_ticks": 160},
            record=(idx == 0),
            tour=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            cur_alloc = round(float(torch.cuda.memory_allocated() / (1024 * 1024)), 1)
            cur_res = round(float(torch.cuda.memory_reserved() / (1024 * 1024)), 1)
        else:
            cur_alloc = cur_res = 0.0
        r["soak_seg_idx"] = idx
        r["soak_elapsed_s"] = round(time.perf_counter() - start_s, 1)
        r["post_session_cuda_alloc_mib"] = cur_alloc
        r["post_session_cuda_res_mib"] = cur_res
        r["active_threads"] = threading.active_count()
        r["cpu_rss_now_peak_mib"] = cpu_rss_peak_mib()
        segments.append(r)
        print(
            f"[soak seg {idx:03d} t={r['soak_elapsed_s']:.1f}s] "
            f"fps={r['achieved_rate_hz']:.2f} res={r['cuda_reserved_mib']:.1f}MiB "
            f"post_alloc={cur_alloc:.1f}MiB threads={r['active_threads']} rss={r['cpu_rss_now_peak_mib']:.1f}MiB"
        )
        idx += 1

    out_path = soak_out if soak_out is not None else (ROOT / "runs" / "p7_1_soak_summary.json")
    summary = {
        "target_minutes": float(soak_minutes),
        "actual_elapsed_s": round(time.perf_counter() - start_s, 2),
        "actual_minutes": round((time.perf_counter() - start_s) / 60.0, 2),
        "segments_completed": len(segments),
        "max_reserved_mib": max((s["cuda_reserved_mib"] for s in segments), default=0.0),
        "max_allocated_mib": max((s["cuda_alloc_mib"] for s in segments), default=0.0),
        "first_post_alloc_mib": segments[0]["post_session_cuda_alloc_mib"] if segments else 0.0,
        "last_post_alloc_mib": segments[-1]["post_session_cuda_alloc_mib"] if segments else 0.0,
        "max_cpu_rss_mib": max((s["cpu_rss_now_peak_mib"] for s in segments), default=0.0),
        "all_conservation_ok": all(s["conservation_ok"] for s in segments),
        "segments": segments,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        choices=["matched_319", "main_319", "core_scenarios", "soak", "all", "p7_1_all"],
        default="p7_1_all",
    )
    ap.add_argument("--soak_minutes", type=float, default=30.0)
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--out", default=str(ROOT / "runs" / "p7_1_qualification_summary.json"))
    ap.add_argument("--soak_out", default=str(ROOT / "runs" / "p7_1_soak_summary.json"))
    ap.add_argument("--no_enforce_gates", action="store_true")
    args = ap.parse_args()

    os.environ["RV_THERMAL"] = "0"
    log_path = Path(args.log)
    out_file = Path(args.out)
    soak_file = Path(args.soak_out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    meta = collect_qualification_metadata(log_path)
    # Never mix prior commits/configs into a full qualification payload.
    payload: dict[str, Any] = {"metadata": meta}

    if args.suite in ("matched_319", "main_319", "all", "p7_1_all"):
        payload["matched_319"] = run_matched_319(log_path)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.suite in ("core_scenarios", "all", "p7_1_all"):
        payload["core_scenarios"] = run_core_scenarios(log_path)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.suite in ("soak", "all", "p7_1_all"):
        payload["soak"] = run_continuous_soak(
            log_path, soak_minutes=args.soak_minutes, soak_out=soak_file
        )
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    eval_mode = "full" if args.suite in ("all", "p7_1_all") else "partial"
    gates = evaluate_qualification_gates(payload, mode=eval_mode, expected_metadata=meta)
    payload["gates"] = gates
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved qualification summary to {out_file}")
    print("Qualification gates:", json.dumps(gates, indent=2))
    if not args.no_enforce_gates and not gates["passed"]:
        print("QUALIFICATION FAILED:", gates["failures"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
