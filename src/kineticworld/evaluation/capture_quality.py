#!/usr/bin/env python
"""Isolated probe worker. Captures actual pre/post-refiner frames without HUD or target feedback.
Run as a subprocess against the selected checkout (including a historical dynamic reconstruction worktree).
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ticks", required=True, type=int)
    ap.add_argument("--every", default=5, type=int)
    ap.add_argument("--from-tick", default=15, type=int)
    ap.add_argument("--camera", default="ring_front_left")
    ap.add_argument(
        "--profile",
        choices=["matched", "maximum_quality", "balanced", "maximum_performance"],
        default="maximum_quality",
    )
    ap.add_argument(
        "--policy", choices=["realtime_bounded", "offline_deterministic"], required=True
    )
    a = ap.parse_args()
    repo, log, out = a.repo.resolve(), a.log.resolve(), a.out.resolve()
    if not log.is_dir() or a.every < 1 or a.from_tick < 0 or a.ticks < a.from_tick + a.every:
        ap.error("missing dataset or invalid sampling range")
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(repo)
    modern = (repo / "src/kineticworld/cli/capture.py").is_file()
    sys.path.insert(0, str(repo / "src" if modern else repo))
    os.environ.pop("RV_PROFILE", None)
    import cv2
    import numpy as np
    from importlib import import_module

    rl = import_module("kineticworld.cli.capture" if modern else "scripts.run_live")

    capture = out / "pairs"
    capture.mkdir()
    metadata = []
    pending = {}
    original_pair = rl.save_training_pair
    original_step = rl.FrameRecorder.step

    def write_png(name, rgb):
        arr = np.asarray(rgb)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
            raise RuntimeError(f"invalid RGB capture shape/dtype: {arr.shape} {arr.dtype}")
        if not cv2.imwrite(str(name), np.ascontiguousarray(arr[..., ::-1])):
            raise OSError(f"cannot write {name}")

    def pair(args, cfg, ctx, state, dev):
        # No shift/lift, no target feedback. Preserve original training pair semantics.
        if (
            args.view_cam != a.camera
            or args.hold_out != a.camera
            or args.pairs_shift != 0
            or args.pairs_lift != 0
        ):
            raise RuntimeError("held-out probe requires exact camera, no shifted/lifted target")
        pre, alpha, geom = original_pair(args, cfg, ctx, state, dev)
        tick = int(ctx.fs.tick_idx)
        prefix = capture / f"{tick:05d}"
        meta = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["cam"] != a.camera or int(meta["tick"]) != tick:
            raise RuntimeError("pair metadata/camera mismatch")
        source = ctx.fs_full.images[a.camera]
        target = cv2.resize(
            source,
            (ctx.W, int(round(ctx.view_scale * source.shape[0]))),
            interpolation=cv2.INTER_AREA,
        )[ctx.view_y0 : ctx.view_y0 + ctx.H]
        raw = (pre.detach().clamp(0, 1) * 255).byte().cpu().numpy()
        if target.shape != raw.shape or tick in pending:
            raise RuntimeError("misaligned or duplicated pair")
        write_png(str(prefix) + "_pre.png", raw)
        write_png(str(prefix) + "_target.png", target)
        pending[tick] = prefix
        return pre, alpha, geom

    def step(self, fs, img, hud, t0_ns, cam):
        tick = int(fs.tick_idx)
        if tick in pending:
            prefix = pending.pop(tick)
            write_png(str(prefix) + "_final.png", img)
            metadata.append(tick)
        return original_step(self, fs, img, hud, t0_ns, cam)

    rl.save_training_pair = pair
    rl.FrameRecorder.step = step
    try:
        config_path = repo / "configs/kineticworld_av2_16g.yaml"
        cfg = rl.load_config(str(config_path), {"log_path": str(log), "speed": 1.0})
        cfg.pop("operating_profile", None)
        cfg.update(
            {
                "max_ticks": a.ticks,
                "spatial_world": True,
                "spatial_streaming": True,
                "spatial_max_gpu_mb": 256,
                "spatial_max_cpu_mb": 768,
                "lod_mode": "quality_preserving",
                "sync_geometry": a.policy == "offline_deterministic",
                "scheduler_policy": a.policy,
                "realtime": False,
            }
        )
        if a.profile != "matched":
            apply_operating_profile = import_module(
                "kineticworld.runtime.pipeline.profiles" if modern else "rv.pipeline.profiles"
            ).apply_operating_profile
            cfg = apply_operating_profile(cfg, a.profile)
        cli = [
            "--config",
            str(config_path),
            "--log_path",
            str(log),
            "--headless",
            "--no_record",
            "--hold_out",
            a.camera,
            "--view_cam",
            a.camera,
            "--pairs",
            str(capture),
            "--pairs_every",
            str(a.every),
            "--pairs_from",
            str(a.from_tick),
            "--name",
            "p11_1_vis_" + out.parent.name + "_" + out.name,
        ]
        result = rl.run_session(rl.parse_args(cli), cfg)
    finally:
        rl.save_training_pair = original_pair
        rl.FrameRecorder.step = original_step
    run = Path(result["run"]).resolve()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    harness = metrics.get("harness", {})
    delivered = harness.get("ticks_delivered")
    if harness.get("ticks_dropped") != 0:
        raise RuntimeError(f"incomplete held-out run: dropped ticks: {harness}")
    expected = [t for t in range(a.ticks) if t >= a.from_tick and t % a.every == 0]
    if pending or metadata != expected or delivered != a.ticks:
        raise RuntimeError(
            f"incomplete capture: delivered={delivered}, actual={metadata}, expected={expected}, pending={list(pending)}"
        )
    (out / "worker.json").write_text(
        json.dumps(
            {
                "run_dir": str(run),
                "profile": a.profile,
                "policy": a.policy,
                "camera": a.camera,
                "ticks": a.ticks,
                "sample_ticks": metadata,
                "metrics": metrics,
                "effective_requested_overrides": {
                    "scheduler_policy": a.policy,
                    "sync_geometry": a.policy == "offline_deterministic",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("CAPTURE COMPLETE", out)


if __name__ == "__main__":
    main()
