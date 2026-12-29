#!/usr/bin/env python
"""render quality staged local closure: real tests, short same-process probe, full soak.
Optionally run the complete version-matched qualification ONCE, using fresh soak.
Never mark mixed pre/post-patch measurements as a final qualification.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from reality_view.evaluation.quality_evidence import soak_checks
from reality_view.evaluation.qualify_runtime import _source_tree_fingerprint


def run(*args: str, env: dict[str, str]) -> None:
    print("+", sys.executable, *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument(
        "--full",
        action="store_true",
        help="After probe + soak, perform one complete same-source qualification",
    )
    ap.add_argument("--probe-segments", type=int, default=4)
    ap.add_argument("--soak-minutes", type=float, default=30.2)
    args = ap.parse_args()
    if args.probe_segments < 3 or args.soak_minutes < 30.0:
        ap.error("Need >=3 probe sessions and >=30-minute full soak")
    if not args.log.is_dir():
        ap.error("AV2 log directory not found")
    import torch
    from reality_view.native import cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.available(torch.device("cuda")):
        raise RuntimeError("Native CUDA not available; cannot qualify P11")
    env = {**os.environ, "RV_TEST_LOG": str(args.log.resolve()), "RV_THERMAL": "0"}
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    evidence_dir = runs / f"p11_closure_{stamp}"
    evidence_dir.mkdir(exist_ok=False)
    for name in (
        "p11_qualification_summary.json",
        "p11_performance_summary.json",
        "p11_quality_summary.json",
        "p11_soak_summary.json",
        "p11_test_evidence.json",
        "p11_scratch_probe_summary.json",
    ):
        old = runs / name
        if old.is_file():
            (evidence_dir / ("before_" + name)).write_bytes(old.read_bytes())
    fp = _source_tree_fingerprint()
    run("-m", "compileall", "-q", "src", "tests", env=env)
    xml = evidence_dir / "pytest.xml"
    run("-m", "pytest", "-v", "tests/", "--junitxml", str(xml), env=env)
    cases = ET.parse(xml).getroot().findall(".//testcase")
    passed = [
        c for c in cases if all(c.find(tag) is None for tag in ("skipped", "failure", "error"))
    ]
    required = {
        "test_p11_cuda_scratch_48_sessions_no_live_alloc_growth",
        "test_p11_cuda_raster_output_not_aliased_to_scratch",
    }
    if not required.issubset({c.get("name") for c in passed}):
        raise RuntimeError("Required real CUDA scratch tests did not pass")
    if (
        any(c.find("failure") is not None or c.find("error") is not None for c in cases)
        or not passed
    ):
        raise RuntimeError("Invalid or failing pytest evidence")
    test_evidence = {
        "exit_code": 0,
        "passed": len(passed),
        "skipped": len(cases) - len(passed),
        "source_fingerprint": fp,
        "junit_xml": str(xml),
    }
    (runs / "p11_test_evidence.json").write_text(
        json.dumps(test_evidence, indent=2), encoding="utf-8"
    )
    probe = evidence_dir / "probe.json"
    run(
        "src/reality_view/evaluation/qualify_quality.py",
        "--log",
        str(args.log),
        "--_cohort",
        "soak",
        "--_cohort_out",
        str(probe),
        "--probe_segments",
        str(args.probe_segments),
        env=env,
    )
    probe_data = json.loads(probe.read_text(encoding="utf-8"))
    pchecks = soak_checks(probe_data)
    if probe_data.get("source_fingerprint") != fp or not all(
        pchecks[k] for k in ("post_alloc_drift", "vram", "integrity")
    ):
        raise RuntimeError(f"Short probe failed: {pchecks}; do not run costly qualification")
    print("Short probe PASS; starting one continuous full soak.", flush=True)
    soak = evidence_dir / "soak.json"
    run(
        "src/reality_view/evaluation/qualify_quality.py",
        "--log",
        str(args.log),
        "--_cohort",
        "soak",
        "--_cohort_out",
        str(soak),
        "--soak_minutes",
        str(args.soak_minutes),
        env=env,
    )
    soak_data = json.loads(soak.read_text(encoding="utf-8"))
    checks = soak_checks(soak_data)
    if soak_data.get("source_fingerprint") != fp or not all(checks.values()):
        raise RuntimeError(f"P11-10 full soak failed: {checks}")
    if _source_tree_fingerprint() != fp:
        raise RuntimeError("Source changed during qualification")
    print("P11-10 full soak PASS; evidence:", evidence_dir, flush=True)
    if args.full:
        run(
            "src/reality_view/evaluation/qualify_quality.py",
            "--log",
            str(args.log),
            "--skip_soak",
            "--test_evidence",
            str(runs / "p11_test_evidence.json"),
            env=env,
        )
    else:
        print(
            "Full P11 qualification NOT claimed. Previous performance/visual evidence remains pre-patch.",
            "Run the full qualification once with --skip_soak --test_evidence runs/p11_test_evidence.json",
            "if a complete same-source final certification is required.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
