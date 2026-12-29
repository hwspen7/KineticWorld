"""runtime reliability-00H / runtime reliability-Backend Qualification Probe.

Verifies every GeometrySource, execution backend, and dataset path present on this host
without mocks, emitting strict binary status (1 = real runnable execution verified, 0 = blocked/unverified).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))


def _check_av2_log() -> Path | None:
    cand = os.environ.get("RV_TEST_LOG")
    if not cand:
        return None
    p = Path(cand).expanduser()
    return p if p.exists() else None


def qualify_all() -> dict[str, dict]:
    av2_log = _check_av2_log()
    results: dict[str, dict] = {}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Execution Backends
    try:
        from kineticworld.native import cuda_kernels

        lib = cuda_kernels.lib()
        ok = bool(torch.cuda.is_available() and lib is not None)
        results["native_cuda_backend"] = {
            "status": int(ok),
            "detail": f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
        }
    except Exception as exc:  # noqa: BLE001
        results["native_cuda_backend"] = {"status": 0, "blocker": str(exc)}

    try:
        from kineticworld.rendering.gaussian.raster_torch import render as render_torch
        from kineticworld.mapping.stream_map import Gaussians

        g = Gaussians(
            torch.tensor([[0.0, 0.0, 5.0]], device=dev),
            torch.ones(1, 3, device=dev),
            torch.tensor([0.1], device=dev),
        )
        K = torch.tensor([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], device=dev)
        T = torch.eye(4, device=dev)
        out = render_torch(g.xyz, g.rgb, g.radius, K, T, 64, 64)
        results["pytorch_fallback_backend"] = {
            "status": int(out.rgb.shape == (64, 64, 3)),
            "detail": f"device={dev}",
        }
    except Exception as exc:  # noqa: BLE001
        results["pytorch_fallback_backend"] = {"status": 0, "blocker": str(exc)}

    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    results["metal_mps_backend"] = {
        "status": 0 if not mps_ok else 1,
        "blocker": "Apple Silicon / Metal MPS unavailable on Windows host" if not mps_ok else "",
    }

    # 2. Dataset Playback
    if av2_log is not None:
        try:
            from kineticworld.data.harness import ReplayHarness

            h = ReplayHarness(str(av2_log), realtime=False, decode_scale=8, max_ticks=2)
            ticks = list(h)
            h.close()
            results["av2_playback"] = {
                "status": int(len(ticks) == 2),
                "detail": f"log={av2_log}, ticks={len(ticks)}",
            }
        except Exception as exc:  # noqa: BLE001
            results["av2_playback"] = {"status": 0, "blocker": str(exc)}
    else:
        results["av2_playback"] = {"status": 0, "blocker": "AV2 dataset directory missing"}

    results["pandaset_playback"] = {
        "status": 0,
        "blocker": "PandaSet raw dataset not present on host",
    }
    results["tesla_playback"] = {
        "status": 0,
        "blocker": "Tesla raw clips directory not present on host",
    }

    # 3. Geometry Sources (require real AV2 log)
    if av2_log is not None:
        from kineticworld.data.harness import ReplayHarness
        from kineticworld.runtime.pipeline.builders import build_geometry_source
        from kineticworld.runtime.system.run_dir import load_config

        cfg_base = load_config(
            str(ROOT / "configs" / "kineticworld_av2_16g.yaml"),
            {"log_path": str(av2_log), "max_ticks": 1, "decode_scale": 8},
        )

        def _probe_source(key: str, overrides: dict, n_ticks: int = 1):
            c = dict(cfg_base)
            c.update(overrides)
            h = ReplayHarness(str(av2_log), realtime=False, decode_scale=8, max_ticks=n_ticks)
            try:
                src = build_geometry_source(c, h, dev)
                pts_tot = 0
                ok_any = False
                for iv, fs_raw in enumerate(h, start=1):
                    fs = h.snapshot(fs_raw, input_version=iv)
                    upd = src.update(fs)
                    if upd is not None:
                        ok_any = True
                        pts_tot += len(upd[0])
                return {
                    "status": int(ok_any and pts_tot > 0),
                    "detail": f"points={pts_tot}, ticks={n_ticks}, source={src.name}",
                }
            except Exception as exc:  # noqa: BLE001
                return {"status": 0, "blocker": f"{type(exc).__name__}: {exc}"}
            finally:
                h.close()

        results["LidarOracleSource"] = _probe_source(
            "LidarOracleSource", {"geometry": "oracle"}, n_ticks=4
        )
        results["CameraOnlySource"] = _probe_source("CameraOnlySource", {"geometry": "camera"})
        results["DA3Source"] = _probe_source("DA3Source", {"geometry": "da3"})
        results["MapAnythingSource"] = _probe_source(
            "MapAnythingSource", {"geometry": "mapanything"}
        )
        ckpt_dir = ROOT / "checkpoints" / "geom.pt"
        if not ckpt_dir.exists():
            results["LearnedGeometrySource"] = {
                "status": 0,
                "blocker": f"Missing trained weights at {ckpt_dir}",
            }
        else:
            results["LearnedGeometrySource"] = _probe_source(
                "LearnedGeometrySource", {"geometry": "learned", "geom_ckpt": str(ckpt_dir)}
            )
    else:
        for k in (
            "LidarOracleSource",
            "CameraOnlySource",
            "DA3Source",
            "MapAnythingSource",
            "LearnedGeometrySource",
        ):
            results[k] = {"status": 0, "blocker": "AV2 dataset directory missing"}

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=str, default=None, help="Optional output JSON path")
    args = ap.parse_args()
    res = qualify_all()
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json:
        Path(args.json).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
