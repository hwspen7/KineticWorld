"""Download a user-selected public Argoverse 2 sensor log using s5cmd."""

import argparse
import shutil
import subprocess
import uuid
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log-id", required=True, type=uuid.UUID)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--with-stereo", action="store_true")
    a = p.parse_args(argv)
    binary = shutil.which("s5cmd")
    if not binary:
        p.error("s5cmd is required on PATH")
    dest = (a.output / str(a.log_id)).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--no-sign-request", "cp"]
    if not a.with_stereo:
        cmd += ["--exclude", "*stereo_front_*"]
    cmd += [f"s3://argoverse/datasets/av2/sensor/{a.split}/{a.log_id}/*", str(dest) + "/"]
    subprocess.run(cmd, check=True)
    print(f"Downloaded: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
