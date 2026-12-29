#!/usr/bin/env python
"""Capture native worlds and strict held-out camera pairs on the local GPU."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import yaml

ROOT = Path(__file__).resolve().parents[3]
CAM = "ring_front_left"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ticks", type=int, default=80)
    p.add_argument("--world-only", action="store_true")
    p.add_argument("--pairs-only", action="store_true")
    p.add_argument("--pairs-every", type=int, default=2)
    p.add_argument(
        "--profile",
        choices=["maximum_quality", "balanced", "maximum_performance"],
        default="maximum_quality",
    )
    a = p.parse_args(argv)
    if a.ticks < 41 or a.pairs_every < 1 or (a.world_only and a.pairs_only):
        p.error(
            "at least 41 ticks and positive pair interval; select at most one of --world-only/--pairs-only"
        )
    log = a.log.resolve()
    if not (log / "calibration" / "intrinsics.feather").is_file():
        p.error(f"invalid AV2 log: {log}")
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8-sig"))
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mode = "pairs" if a.pairs_only else "world" if a.world_only else "all"
    token = uuid.uuid4().hex[:9]
    config = out / f"showcase_capture_{token}.yaml"
    cfg.update(
        log_path=str(log),
        max_ticks=a.ticks,
        spatial_world=True,
        spatial_streaming=True,
        sync_geometry=True,
        scheduler_policy="offline_deterministic",
        realtime=False,
        operating_profile=a.profile,
        lod_mode="quality_preserving" if a.profile == "maximum_quality" else "adaptive",
        continue_world=False,
    )
    # Leave the user's resolution and all geometry/appearance settings intact.
    config.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    env = os.environ.copy()
    # A shell profile override must not silently change the requested recording profile.
    env.pop("RV_PROFILE", None)
    env.pop("RV_OPERATING_PROFILE", None)
    evidence = {
        "config": str(config),
        "log": str(log),
        "requested_ticks": a.ticks,
        "profile": a.profile,
        "captures": {},
    }
    evidence_path = out / f"capture_{token}.json"

    def run(kind, flags):
        tag = f"showcase_{kind}_{token}"
        cmd = [
            sys.executable,
            str(ROOT / "src/reality_view/cli/capture.py"),
            "--config",
            str(config),
            "--log_path",
            str(log),
            "--headless",
            "--no_record",
            "--name",
            tag,
            *flags,
        ]
        print("===== " + kind.upper() + " CAPTURE =====", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        dirs = list((ROOT / "runs").glob("*" + tag))
        if len(dirs) != 1:
            raise RuntimeError(f"expected one metrics run, found {dirs}")
        metrics = dirs[0] / "metrics.json"
        if not metrics.is_file():
            raise RuntimeError(f"missing metrics: {metrics}")
        evidence["captures"][kind] = {"run": str(dirs[0]), "metrics": str(metrics)}
        evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    world = out / "world"
    pairs = out / "pairs"
    if mode != "pairs":
        if world.exists():
            raise RuntimeError(f"refusing to overwrite {world}")
        run("world", ["--save_world", str(world)])
        ticks = list((world / "ticks").glob("*.npz"))
        if len(ticks) != a.ticks or not (world / "dynamic" / "index.json").exists():
            raise RuntimeError(
                f"incomplete world: {len(ticks)}/{a.ticks} ticks or missing dynamic index"
            )
        evidence["captures"]["world"].update(world=str(world), ticks=len(ticks))
        evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    if mode != "world":
        if pairs.exists():
            raise RuntimeError(f"refusing to overwrite {pairs}")
        run(
            "heldout",
            [
                "--hold_out",
                CAM,
                "--view_cam",
                CAM,
                "--pairs",
                str(pairs),
                "--pairs_every",
                str(a.pairs_every),
                "--pairs_from",
                "20",
            ],
        )
        records = list(pairs.glob("*.json"))
        if not records:
            raise RuntimeError("no held-out pairs recorded")
        evidence["captures"]["heldout"].update(
            pairs=str(pairs), pair_count=len(records), camera=CAM
        )
        evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
