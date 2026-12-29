#!/usr/bin/env python
"""render quality-07 Calibrated AV2 Held-Out-View Visual Quality & Depth Evaluation (No Target Leakage).

Evaluates reconstructed views against true AV2 held-out camera frames (genuinely withheld via
--hold_out ring_front_left so geometry, depth fusion, panorama, and Difix never observe them).
Computes full-frame, static-region, and dynamic-object PSNR/SSIM plus LiDAR depth L1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reality_view.data.av2_log import AV2Log  # noqa: E402

DEFAULT_LOG = Path(
    os.environ.get(
        "RV_TEST_LOG", "E:/Development/Datasets/av2/d5fa4d54-74ba-369c-a758-636441ad7f07"
    )
)
RUNS_DIR = ROOT / "runs"


def _psnr_ssim(
    pred_u8: np.ndarray, target_u8: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, float]:
    a = pred_u8.astype(np.float64) / 255.0
    b = target_u8.astype(np.float64) / 255.0
    if mask is not None:
        m = mask.astype(bool)
        if int(m.sum()) < 32:
            return float("nan"), float("nan")
        diff = a[m] - b[m]
    else:
        diff = a - b
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse <= 1e-12 else float(-10.0 * math.log10(mse))
    # Windowed SSIM on full image, then masked mean if requested
    c1, c2 = 0.01**2, 0.03**2
    ag = cv2.GaussianBlur(a, (11, 11), 1.5)
    bg = cv2.GaussianBlur(b, (11, 11), 1.5)
    ag2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - ag * ag
    bg2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - bg * bg
    ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - ag * bg
    ssim_map = ((2 * ag * bg + c1) * (2 * ab + c2)) / ((ag * ag + bg * bg + c1) * (ag2 + bg2 + c2))
    if mask is not None:
        ssim = float(np.mean(ssim_map[mask.astype(bool)]))
    else:
        ssim = float(np.mean(ssim_map))
    return round(psnr, 3), round(ssim, 4)


def _lidar_depth_gt(
    log: AV2Log, ts_ns: int, K: np.ndarray, T_wc: np.ndarray, W: int, H: int
) -> np.ndarray:
    """Project AV2 LiDAR sweep nearest ts_ns into held-out camera to build ground-truth sparse depth."""
    # Find nearest lidar sweep timestamp <= ts_ns + 50ms
    l_ts = int(min(log.lidar_ts, key=lambda x: abs(int(x) - ts_ns)))
    df = log.read_lidar(l_ts)
    if df is None or len(df) == 0:
        return np.zeros((H, W), dtype=np.float32)
    pts_ego = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    T_we = log.ego_poses.interp(l_ts)
    T_cw = np.linalg.inv(T_wc.astype(np.float64))
    pts_w = (T_we[:3, :3] @ pts_ego.T).T + T_we[:3, 3]
    pts_c = (T_cw[:3, :3] @ pts_w.T).T + T_cw[:3, 3]
    z = pts_c[:, 2]
    m = (z > 1.5) & (z < 100.0)
    pts_c = pts_c[m]
    z = z[m]
    u = np.round(K[0, 0] * (pts_c[:, 0] / z) + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * (pts_c[:, 1] / z) + K[1, 2]).astype(np.int32)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[inb], v[inb], z[inb].astype(np.float32)
    gt = np.full((H, W), np.inf, dtype=np.float32)
    order = np.argsort(-z)
    gt[v[order], u[order]] = z[order]
    gt[~np.isfinite(gt)] = 0.0
    return gt


def _dyn_box_mask(
    log: AV2Log, ts_ns: int, K: np.ndarray, T_wc: np.ndarray, W: int, H: int
) -> np.ndarray:
    """Project annotated moving vehicle 3D boxes onto held-out image plane to segment dynamic regions."""
    mask = np.zeros((H, W), dtype=bool)
    if log.annotations is None or len(log.annotations) == 0:
        return mask
    l_ts = int(min(log.lidar_ts, key=lambda x: abs(int(x) - ts_ns)))
    ann = log.annotations[log.annotations["timestamp_ns"] == l_ts]
    if len(ann) == 0:
        return mask
    T_we = log.ego_poses.interp(l_ts)
    T_cw = np.linalg.inv(T_wc.astype(np.float64))
    T_ce = T_cw @ T_we
    for _, row in ann.iterrows():
        cat = str(row.get("category", ""))
        if cat not in (
            "REGULAR_VEHICLE",
            "LARGE_VEHICLE",
            "BOX_TRUCK",
            "BUS",
            "TRUCK",
            "VEHICULAR_TRAILER",
        ):
            continue
        cx, cy, cz = float(row["tx_m"]), float(row["ty_m"]), float(row["tz_m"])
        l_, w_, h_ = (
            float(row["length_m"]) * 0.55,
            float(row["width_m"]) * 0.55,
            float(row["height_m"]) * 0.55,
        )
        qw, qx, qy, qz = float(row["qw"]), float(row["qx"]), float(row["qy"]), float(row["qz"])
        R = np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ]
        )
        corners_local = np.array(
            [[sx * l_, sy * w_, sz * h_] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        )
        corners_ego = (R @ corners_local.T).T + np.array([cx, cy, cz])
        corners_c = (T_ce[:3, :3] @ corners_ego.T).T + T_ce[:3, 3]
        if (corners_c[:, 2] < 1.0).all():
            continue
        vis = corners_c[corners_c[:, 2] > 0.5]
        if len(vis) < 2:
            continue
        u = K[0, 0] * (vis[:, 0] / vis[:, 2]) + K[0, 2]
        v = K[1, 1] * (vis[:, 1] / vis[:, 2]) + K[1, 2]
        u0, u1 = max(0, int(np.floor(u.min()))), min(W, int(np.ceil(u.max())))
        v0, v1 = max(0, int(np.floor(v.min()))), min(H, int(np.ceil(v.max())))
        if u1 > u0 and v1 > v0:
            mask[v0:v1, u0:u1] = True
    return mask


def evaluate_pairs(
    repo_root: Path,
    log_path: Path,
    max_ticks: int = 100,
    hold_cam: str = "ring_front_left",
    out_tag: str = "p11",
    cfg_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pairs_dir = Path(tempfile.mkdtemp(prefix=f"p11_pairs_{out_tag}_"))
    ov_json = json.dumps(cfg_overrides or {})
    code = f"""
import json, os, shutil, sys
from pathlib import Path
from importlib import import_module
modern = Path("src/reality_view/cli/capture.py").is_file()
sys.path.insert(0, str(Path("src" if modern else ".").resolve()))
rl = import_module("reality_view.cli.capture" if modern else "scripts.run_live")
log = r"{log_path}"
cfg = rl.load_config("configs/reality_view_av2_16g.yaml", {{"log_path": log, "speed": 1.0}})
cfg["max_ticks"] = {max_ticks}
cfg["spatial_streaming"] = True
cfg["spatial_world"] = True
cfg.update(json.loads({ov_json!r}))
args = rl.parse_args([
    "--config", "configs/reality_view_av2_16g.yaml",
    "--log_path", log,
    "--headless", "--no_record",
    "--hold_out", "{hold_cam}",
    "--view_cam", "{hold_cam}",
    "--pairs", r"{pairs_dir}",
    "--pairs_every", "10",
    "--pairs_from", "15",
    "--name", "_eval_{out_tag}",
])
m = rl.run_session(args, cfg)
shutil.rmtree(Path(m["run"]), ignore_errors=True)
"""
    env = os.environ.copy()
    env["RV_THERMAL"] = "0"
    p = subprocess.run(
        [sys.executable, "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True
    )
    if p.returncode != 0:
        raise RuntimeError(f"eval subprocess failed ({out_tag}): {p.stderr[-800:]}")

    log = AV2Log(log_path)
    full_psnrs, full_ssims = [], []
    stat_psnrs, stat_ssims = [], []
    dyn_psnrs, dyn_ssims = [], []
    depth_l1s = []
    ev_dir = RUNS_DIR / f"p11_visual_{out_tag}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    saved_samples = []

    try:
        jfiles = sorted(pairs_dir.glob("*.json"))
        for idx, jf in enumerate(jfiles):
            meta = json.loads(jf.read_text(encoding="utf-8"))
            stem = jf.with_suffix("")
            pred = cv2.imread(str(stem) + "_render.jpg")
            targ = cv2.imread(str(stem) + "_target.jpg")
            depth_q = np.load(str(stem) + "_depth.npy").astype(np.float32)
            if pred is None or targ is None:
                continue
            H, W = pred.shape[:2]
            pred_rgb = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)
            targ_rgb = cv2.cvtColor(targ, cv2.COLOR_BGR2RGB)
            K = np.asarray(meta["K"], dtype=np.float64)
            T_wc = np.asarray(meta["T_wc"], dtype=np.float64)
            ts_ns = int(meta["ts_ns"])
            dyn_mask = _dyn_box_mask(log, ts_ns, K, T_wc, W, H)
            stat_mask = ~dyn_mask

            fp, fs_ = _psnr_ssim(pred_rgb, targ_rgb)
            full_psnrs.append(fp)
            full_ssims.append(fs_)
            sp, ss = _psnr_ssim(pred_rgb, targ_rgb, stat_mask)
            if not math.isnan(sp):
                stat_psnrs.append(sp)
                stat_ssims.append(ss)
            dp, ds = _psnr_ssim(pred_rgb, targ_rgb, dyn_mask)
            if not math.isnan(dp):
                dyn_psnrs.append(dp)
                dyn_ssims.append(ds)

            d_full = cv2.resize(depth_q, (W, H), interpolation=cv2.INTER_NEAREST)
            gt_d = _lidar_depth_gt(log, ts_ns, K, T_wc, W, H)
            valid_d = (gt_d > 1.5) & (d_full > 0.5) & (d_full < 120.0)
            if int(valid_d.sum()) > 50:
                depth_l1s.append(float(np.mean(np.abs(d_full[valid_d] - gt_d[valid_d]))))

            if idx in (0, len(jfiles) // 2, len(jfiles) - 1):
                comp = np.hstack([pred, targ])
                out_p = ev_dir / f"heldout_tick{meta['tick']:03d}.jpg"
                cv2.imwrite(str(out_p), comp, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved_samples.append(str(out_p))
    finally:
        shutil.rmtree(pairs_dir, ignore_errors=True)

    return {
        "tag": out_tag,
        "held_out_cam": hold_cam,
        "n_frames": len(full_psnrs),
        "full_psnr_db": round(float(np.mean(full_psnrs)), 3) if full_psnrs else 0.0,
        "full_ssim": round(float(np.mean(full_ssims)), 4) if full_ssims else 0.0,
        "static_psnr_db": round(float(np.mean(stat_psnrs)), 3) if stat_psnrs else 0.0,
        "static_ssim": round(float(np.mean(stat_ssims)), 4) if stat_ssims else 0.0,
        "dynamic_psnr_db": round(float(np.mean(dyn_psnrs)), 3) if dyn_psnrs else 0.0,
        "dynamic_ssim": round(float(np.mean(dyn_ssims)), 4) if dyn_ssims else 0.0,
        "depth_l1_m": round(float(np.mean(depth_l1s)), 3) if depth_l1s else 0.0,
        "sample_comparisons": saved_samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_path", default=str(DEFAULT_LOG))
    ap.add_argument("--ticks", type=int, default=100)
    ap.add_argument("--hold_out", default="ring_front_left")
    ap.add_argument("--compare_baseline", action="store_true")
    ap.add_argument("--profile", default=None)
    args = ap.parse_args()
    log_path = Path(args.log_path).expanduser().resolve()
    out: dict[str, Any] = {"recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ov = {"operating_profile": args.profile} if args.profile else None

    if args.compare_baseline:
        wt_dir = Path(tempfile.gettempdir()) / "p9_baseline_eval_wt"
        if wt_dir.exists():
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_dir)],
                cwd=str(ROOT),
                capture_output=True,
            )
            shutil.rmtree(wt_dir, ignore_errors=True)
        subprocess.run(
            [
                "git",
                "worktree",
                "add",
                "--detach",
                str(wt_dir),
                "139e40f4c1f1780513526c7bd42bc0fdd781e47f",
            ],
            cwd=str(ROOT),
            check=True,
        )
        try:
            out["p9_baseline_heldout"] = evaluate_pairs(
                wt_dir, log_path, max_ticks=args.ticks, hold_cam=args.hold_out, out_tag="p9_base"
            )
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_dir)],
                cwd=str(ROOT),
                capture_output=True,
            )
            shutil.rmtree(wt_dir, ignore_errors=True)

    out["p11_heldout"] = evaluate_pairs(
        ROOT,
        log_path,
        max_ticks=args.ticks,
        hold_cam=args.hold_out,
        out_tag="p11",
        cfg_overrides=ov,
    )
    out_file = RUNS_DIR / "p11_visual_eval.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
