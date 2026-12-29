#!/usr/bin/env python
"""render quality focused diagnostic/benchmark tool; never updates frozen render quality gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from kineticworld.evaluation.focused_evidence import (
    atomic_json,
    fingerprint,
    same_samples,
    strict_rss_series,
)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def minimal_runtime(metrics):
    p6 = metrics.get("p6_runtime", {})
    return {
        "ticks": metrics.get("harness", {}).get("ticks_delivered"),
        "fps": metrics.get("achieved_rate_hz"),
        "latency_ms": metrics.get("latency_ms"),
        "cuda_memory_mib": metrics.get("cuda_memory_mib"),
        "counts": p6.get("counts"),
        "skip_reasons": p6.get("skip_reasons"),
        "harness": metrics.get("harness"),
        "policy": p6.get("policy"),
        "spatial_residency": metrics.get("spatial_residency"),
        "scene_timeline_ms": p6.get("scene_timeline_ms"),
        "async_geometry": metrics.get("async_geometry"),
    }


def score_capture(case, log):
    import cv2
    import numpy as np
    from kineticworld.data.av2_log import AV2Log
    from kineticworld.evaluation.visual_quality import _psnr_ssim, _dyn_box_mask, _lidar_depth_gt

    info = load(case / "worker.json")
    alog = AV2Log(log)
    rows = []
    for tick in info["sample_ticks"]:
        prefix = case / "pairs" / f"{tick:05d}"
        meta = load(prefix.with_suffix(".json"))
        if int(meta["tick"]) != tick or meta["cam"] != info["camera"]:
            raise RuntimeError(f"metadata mismatch at tick {tick}")
        names = [str(prefix) + x for x in ("_pre.png", "_final.png", "_target.png")]
        imgs = [cv2.imread(n, cv2.IMREAD_COLOR) for n in names]
        if any(x is None for x in imgs):
            raise RuntimeError(f"missing image at tick {tick}")
        pre, final, target = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in imgs]
        if pre.shape != final.shape or pre.shape != target.shape:
            raise RuntimeError("nonmatching image dimensions")
        H, W = target.shape[:2]
        K, Twc, ts = np.asarray(meta["K"]), np.asarray(meta["T_wc"]), int(meta["ts_ns"])
        if (
            meta.get("hold_out") != info["camera"]
            or meta.get("shift") != 0
            or meta.get("lift") != 0
        ):
            raise RuntimeError("held-out camera provenance mismatch")
        if (
            K.shape != (3, 3)
            or Twc.shape != (4, 4)
            or not np.isfinite(K).all()
            or not np.isfinite(Twc).all()
        ):
            raise RuntimeError("invalid camera calibration")
        geometry_sha = hashlib.sha256(
            np.ascontiguousarray(K, dtype="<f8").tobytes()
            + np.ascontiguousarray(Twc, dtype="<f8").tobytes()
        ).hexdigest()
        dyn = _dyn_box_mask(alog, ts, K, Twc, W, H)

        def score(im):
            result = {}
            for name, mask in (("full", None), ("static", ~dyn), ("dynamic", dyn)):
                p, s = _psnr_ssim(im, target, mask)
                result[name + "_psnr_db"] = p if math.isfinite(p) else None
                result[name + "_ssim"] = s if math.isfinite(s) else None
            return result

        depth = np.load(str(prefix) + "_depth.npy", allow_pickle=False).astype(np.float32)
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
        gt = _lidar_depth_gt(alog, ts, K, Twc, W, H)
        valid_gt = gt > 1.5
        valid = valid_gt & np.isfinite(depth) & (depth > 0.5) & (depth < 120.0)
        count = int(valid.sum())
        row = {
            "tick": tick,
            "ts_ns": ts,
            "cam": meta["cam"],
            "shape": list(target.shape),
            "target_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
            "camera_geometry_sha256": geometry_sha,
            "pre": score(pre),
            "final": score(final),
            "depth_valid_pixels": count,
            "depth_gt_pixels": int(valid_gt.sum()),
            "depth_coverage": count / int(valid_gt.sum()) if valid_gt.any() else None,
            "depth_l1_m": float(np.mean(np.abs(depth[valid] - gt[valid]))) if count > 50 else None,
            "final_black": not bool(final.any()),
        }
        rows.append(row)
    if not rows or any(
        r["pre"]["full_psnr_db"] is None or r["final"]["full_psnr_db"] is None for r in rows
    ):
        raise RuntimeError("missing mandatory image metrics")

    def mean(v):
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None

    summary = {
        stage: {k: mean([r[stage][k] for r in rows]) for k in rows[0][stage]}
        for stage in ("pre", "final")
    }
    summary.update(
        {
            "n_frames": len(rows),
            "depth_l1_m": mean([r["depth_l1_m"] for r in rows]),
            "depth_coverage": mean([r["depth_coverage"] for r in rows]),
            "depth_frames": sum(r["depth_l1_m"] is not None for r in rows),
            "black_sample_frames": sum(r["final_black"] for r in rows),
        }
    )
    return {
        "profile": info["profile"],
        "policy": info["policy"],
        "run_dir": info["run_dir"],
        "summary": summary,
        "samples": rows,
        "runtime": minimal_runtime(info["metrics"]),
    }


def run_case(repo, a, out, name, policy, profile):
    case = out / name
    cmd = [
        sys.executable,
        str(ROOT / "src/kineticworld/evaluation/capture_quality.py"),
        "--repo",
        str(repo),
        "--log",
        str(a.log),
        "--out",
        str(case),
        "--ticks",
        str(a.ticks),
        "--every",
        str(a.every),
        "--camera",
        a.camera,
        "--profile",
        profile,
        "--policy",
        policy,
    ]
    print("+", " ".join(cmd), flush=True)
    env = {**os.environ, "RV_THERMAL": "0"}
    env.pop("RV_PROFILE", None)
    subprocess.run(cmd, check=True, env=env)
    result = score_capture(case, a.log)
    atomic_json(case / "scores.json", result)
    return result


def paired_delta(a, b):
    if not same_samples(a["samples"], b["samples"]):
        return {"comparable": False, "reason": "held-out target/tick/timestamp/shape differs"}

    def delta(k):
        p = a["summary"]["final"].get(k)
        q = b["summary"]["final"].get(k)
        return q - p if p is not None and q is not None else None

    return {
        "comparable": True,
        "b_minus_a_final_psnr_db": delta("full_psnr_db"),
        "b_minus_a_final_ssim": delta("full_ssim"),
        "a_black_samples": a["summary"]["black_sample_frames"],
        "b_black_samples": b["summary"]["black_sample_frames"],
    }


def existing(out):
    """Re-evaluate only the central panel in existing 1920x1080 demo videos;
    remove main-panel text bands as well as camera insets and HUD; never treat this as GT."""
    import cv2
    from kineticworld.evaluation.visual_quality import _psnr_ssim

    q = load(ROOT / "runs/p11_qualification_summary.json")
    baseline = Path(
        q["matched_319"].get("p61_baseline", {}).get("run_dir")
        or ROOT / "runs/20261219_182324_p61_tour319_full"
    )
    import yaml

    def check_layout(path):
        cfg = load_yaml(path / "config.yaml")
        return cfg.get("layout") in ("demo", "grid")

    def load_yaml(path):
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    if not check_layout(baseline):
        raise RuntimeError("P6.1 reference must have demo/grid layout")
    answer = {}
    # Known main panel 1440x810. Remove header and footer text, plus all other panels.
    for name in ("matched_319", "balanced_319", "maximum_quality_319", "maximum_performance_319"):
        path = Path(q[name]["full_output_warm_319"]["repeats"][0]["run_dir"])
        if not check_layout(path):
            raise RuntimeError(f"unsupported layout {path}")
        c1 = cv2.VideoCapture(str(baseline / "demo.mp4"))
        c2 = cv2.VideoCapture(str(path / "demo.mp4"))
        scores = []
        n = 0
        try:
            if not c1.isOpened() or not c2.isOpened():
                raise RuntimeError("cannot read both videos")
            while True:
                ok1, f1 = c1.read()
                ok2, f2 = c2.read()
                if ok1 != ok2:
                    raise RuntimeError("video lengths differ")
                if not ok1:
                    break
                if f1.shape != (1080, 1920, 3) or f2.shape != f1.shape:
                    raise RuntimeError("unsupported/mismatched video dimensions")
                if n % 8 == 0:
                    scores.append(_psnr_ssim(f1[96:770, :1440], f2[96:770, :1440]))
                n += 1
        finally:
            c1.release()
            c2.release()
        if n != 319 or len(scores) != 40:
            raise RuntimeError(f"expected 319 decoded frames and 40 samples, got {n}/{len(scores)}")
        answer[name] = {
            "frames": n,
            "compared": len(scores),
            "psnr_mean": sum(x[0] for x in scores) / len(scores),
            "ssim_mean": sum(x[1] for x in scores) / len(scores),
            "reference": str(baseline),
            "candidate": str(path),
        }
        print(name, answer[name], flush=True)
    return {
        "kind": "historical_demo_inner_panel_parity_not_ground_truth",
        "roi_xyxy": [0, 96, 1440, 770],
        "source_fingerprint_of_historical_run": q.get("metadata", {}).get("source_fingerprint"),
        "results": answer,
    }


def demo_or_rss(a, out):
    from kineticworld.cli import capture as rl
    from kineticworld.runtime.pipeline.profiles import apply_operating_profile

    os.environ.pop("RV_PROFILE", None)
    config = ROOT / "configs/kineticworld_av2_16g.yaml"
    rows = []
    for idx in range(3 if a.mode == "rss" else 1):
        cfg = rl.load_config(str(config), {"log_path": str(a.log), "speed": 1.0})
        profile = "matched" if a.mode == "rss" else a.profile
        cfg.pop("operating_profile", None)
        policy = "realtime_bounded" if a.mode == "rss" else a.policy
        cfg.update(
            {
                "max_ticks": a.ticks,
                "sync_geometry": policy == "offline_deterministic",
                "scheduler_policy": policy,
                "realtime": False,
                "spatial_world": True,
                "spatial_streaming": True,
                "lod_mode": "quality_preserving",
            }
        )
        if a.mode == "rss":
            cfg.update({"spatial_max_gpu_mb": 256, "spatial_max_cpu_mb": 768})
        if profile != "matched":
            cfg = apply_operating_profile(cfg, profile)
        cli = [
            "--config",
            str(config),
            "--log_path",
            str(a.log),
            "--headless",
            "--tour",
            "--name",
            f"{out.name}_{idx+1}",
        ]
        # Never delete pre-existing data. Temporary worlds are unique and only removed after
        # inspecting actual output; failed probes preserve their diagnostic world.
        wdir = out / f"world_{idx+1}"
        if a.mode == "rss" or a.save_world:
            cli += ["--save_world", str(wdir)]
        result = rl.run_session(rl.parse_args(cli), cfg)
        run = Path(result["run"])
        m = load(run / "metrics.json")
        row = {
            "run_dir": str(run),
            "runtime": minimal_runtime(m),
            "post_session": load(run / "p11_1_post_session.json"),
            "full_world_written": (wdir / "world_map.npz").is_file(),
        }
        if (
            m.get("harness", {}).get("ticks_delivered") != a.ticks
            or (a.mode == "rss" or a.save_world)
            and not row["full_world_written"]
        ):
            raise RuntimeError("incomplete demo or world probe")
        rows.append(row)
        atomic_json(out / "partial_runs.json", {"runs": rows})
        # Keep the first probe world; subsequent probe worlds are retained too, to prevent
        # deletion surprises. User can explicitly delete the unique diagnostic directories later.
    return {
        "runs": rows,
        "rss": strict_rss_series([r["post_session"] for r in rows]) if a.mode == "rss" else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["existing", "quick", "rss", "demo"], default="quick")
    ap.add_argument("--log", type=Path)
    ap.add_argument("--ticks", type=int)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--camera", default="ring_front_left")
    ap.add_argument(
        "--profile",
        choices=["matched", "maximum_quality", "balanced", "maximum_performance"],
        default="maximum_quality",
    )
    ap.add_argument(
        "--policy",
        choices=["realtime_bounded", "offline_deterministic"],
        default="offline_deterministic",
    )
    ap.add_argument(
        "--compare-baseline",
        dest="compare_p9",
        action="store_true",
        help="additional matched cases using a detached historical checkout",
    )
    ap.add_argument(
        "--baseline-ref", dest="p9_ref", default="139e40f4c1f1780513526c7bd42bc0fdd781e47f"
    )
    ap.add_argument("--save-world", action="store_true", help="demo only: retain complete map")
    a = ap.parse_args()
    if a.ticks is None:
        a.ticks = 319 if a.mode == "demo" else 80
    if a.mode != "existing" and (a.log is None or not a.log.is_dir()):
        ap.error("valid --log required")
    if a.log is not None:
        a.log = a.log.resolve()
    if a.ticks < 1 or a.every < 1 or (a.mode == "quick" and a.ticks < 15 + a.every):
        ap.error("invalid ticks/sample interval")
    if a.compare_p9 and a.mode != "quick":
        ap.error("--compare-baseline is only for quick")
    out = (
        ROOT
        / "runs"
        / ("p11_1_" + a.mode + "_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    )
    out.mkdir(parents=True, exist_ok=False)
    start_fp = fingerprint(ROOT)
    report = {
        "kind": "P11.1 diagnostic, NOT a P11 qualification",
        "source_fingerprint": start_fp,
        "mode": a.mode,
        "log": str(a.log) if a.log else None,
        "ticks": a.ticks,
    }
    atomic_json(out / "report.json", report)
    try:
        if a.mode == "existing":
            report["historical"] = existing(out)
        elif a.mode == "quick":
            report["cases"] = {}
            for name, pol in (("async", "realtime_bounded"), ("offline", "offline_deterministic")):
                report["cases"][name] = run_case(ROOT, a, out, name, pol, a.profile)
                atomic_json(out / "report.json", report)
            report["matched_target_comparison"] = paired_delta(
                report["cases"]["async"], report["cases"]["offline"]
            )
            if not report["matched_target_comparison"]["comparable"]:
                raise RuntimeError("async/offline sample identity differs")
            if a.compare_p9:
                # Historical checkout is never altered. Worker script lives in current repo;
                # imports are resolved from the selected old worktree, not the current engine.
                with tempfile.TemporaryDirectory(prefix="p11_1_p9_") as tmp:
                    wt = Path(tmp) / "checkout"
                    subprocess.run(
                        ["git", "worktree", "add", "--detach", str(wt), a.p9_ref],
                        cwd=ROOT,
                        check=True,
                    )
                    try:
                        report["cases"]["p9_matched"] = run_case(
                            wt, a, out, "p9_matched", "realtime_bounded", "matched"
                        )
                        report["cases"]["p11_matched"] = run_case(
                            ROOT, a, out, "p11_matched", "realtime_bounded", "matched"
                        )
                        report["p9_comparison"] = paired_delta(
                            report["cases"]["p9_matched"], report["cases"]["p11_matched"]
                        )
                        if not report["p9_comparison"]["comparable"]:
                            raise RuntimeError(
                                "Historical/current samples differ; no final-image comparison claimed"
                            )
                    finally:
                        subprocess.run(
                            ["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT, check=True
                        )
        else:
            report.update(demo_or_rss(a, out))
        if fingerprint(ROOT) != start_fp:
            raise RuntimeError("source changed during diagnostic")
        report["diagnostic_completed"] = True
    except BaseException as e:
        report["diagnostic_completed"] = False
        report["error"] = str(e)
        raise
    finally:
        atomic_json(out / "report.json", report)
        print("Evidence:", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
