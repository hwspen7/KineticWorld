"""Additive render quality diagnostics. Never reinterpret or overwrite historical qualification gates."""

from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write in the same filesystem, then publish atomically.
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def append_post_session(path: Path, row: dict) -> None:
    # Separate sidecar: never rewrite old metrics or their non-finite/missing fields.
    atomic_json(Path(path), dict(row))


def fingerprint(repo: Path) -> str:
    h = hashlib.sha256()
    for sub in ("src", "tools", "configs"):
        for p in sorted((repo / sub).rglob("*")):
            if p.is_file() and p.suffix in (".py", ".yaml", ".yml", ".cu", ".cuh", ".cpp", ".h"):
                h.update(p.relative_to(repo).as_posix().encode() + b"\0")
                h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\n")
    return h.hexdigest()


def strict_rss_series(rows: list[dict]) -> dict:
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        return {"valid": False, "reason": "invalid RSS records"}
    vals = [r.get("rss_after_gc_mib") for r in rows]
    valid = len(rows) >= 3 and all(r.get("rss_valid") is True for r in rows)
    valid = valid and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in vals)
    if not valid:
        return {"valid": False, "reason": "at least three valid post-return RSS samples required"}
    drift = max(0.0, max(vals) - vals[0])
    return {
        "valid": True,
        "samples_mib": vals,
        "max_rise_mib": round(drift, 2),
        "last_minus_first_mib": round(vals[-1] - vals[0], 2),
        "within_256_mib_diagnostic": drift <= 256.0,
        "note": "post-return RSS (not legacy in-session RSS; this is diagnostic, not a gate override)",
    }


def same_samples(a: list[dict], b: list[dict]) -> bool:
    """Require the exact ordered held-out target, not a selective intersection."""

    def identity(row):
        if not isinstance(row, dict):
            return None
        tick, ts = row.get("tick"), row.get("ts_ns")
        cam, digest = row.get("cam"), row.get("target_sha256")
        geometry = row.get("camera_geometry_sha256")
        shape = row.get("shape")
        if type(tick) is not int or tick < 0 or type(ts) is not int or ts <= 0:
            return None
        if not isinstance(cam, str) or not cam:
            return None
        if any(
            not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h)
            for h in (digest, geometry)
        ):
            return None
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 3
            or any(type(x) is not int or x <= 0 for x in shape)
            or shape[-1] != 3
        ):
            return None
        return (tick, ts, cam, digest, geometry, tuple(shape))

    if not isinstance(a, list) or not isinstance(b, list) or not a or len(a) != len(b):
        return False
    aa, bb = list(map(identity, a)), list(map(identity, b))
    if None in aa or None in bb:
        return False
    return aa == bb and len({key[0] for key in aa}) == len(aa)
