"""Offline, geometry-aware camera planning. No points removed from rendering.

The camera support is a bounded deterministic sample of supported map regions.
Every camera is fitted to that support and the relevant recorded ego route.
4D camera planning may look ahead at checkpoint geometry to anticipate framing;
the actual scene renderer still uses the recorded checkpoint at each source tick.
"""

from __future__ import annotations
import math
import numpy as np

TAN_H = math.tan(math.radians(75) / 2)
ASPECT = 16 / 9
SAFE_X = 0.86
SAFE_Y = 0.84
MAX_POINTS = 80000


def _sample(xyz, limit=MAX_POINTS):
    xyz = np.asarray(xyz)
    if len(xyz) > limit:
        xyz = xyz[np.linspace(0, len(xyz) - 1, limit, dtype=np.int64)]
    return np.asarray(xyz, np.float64)


def composition_support(xyz, route):
    """Favor spatially supported structures; keep sparse contiguous road branches.
    Outlier filtering applies to camera fitting only, never to rendered geometry.
    """
    q = _sample(xyz)
    route = np.asarray(route, np.float64).reshape(-1, 3)
    q = q[np.isfinite(q).all(axis=1)]
    if not len(q):
        raise ValueError("Empty camera support")
    original = len(q)
    if len(q) >= 128:
        low, high = np.quantile(q, [0.005, 0.995], axis=0)
        # Broad guard, not a tight crop. A small number of remote floaters must
        # not dictate the view; legitimate side roads can extend past quantiles.
        span = np.maximum(high - low, [6.0, 6.0, 3.0])
        ample = np.maximum(0.65 * span, [12.0, 12.0, 5.0])
        g0, g1 = low - ample, high + ample
        if len(route):
            g0 = np.minimum(g0, route.min(axis=0) - ample)
            g1 = np.maximum(g1, route.max(axis=0) + ample)
        inside = q[np.all((q >= g0) & (q <= g1), axis=1)]
        if len(inside) >= 0.95 * original:
            q = inside
        if len(q) >= 1000:
            cell = max(1.5, min(6.0, float(max(span[:2])) / 45))
            ijk = np.floor(q / cell).astype(np.int64)
            cells, inv, counts = np.unique(ijk, axis=0, return_inverse=True, return_counts=True)
            # A singleton next to another occupied cell is spatial evidence,
            # not an isolated outlier. Protect thin but continuous structures.
            occupied = {tuple(c) for c in cells}
            keep = counts >= 2
            for i in np.flatnonzero(~keep):
                x, y, z = map(int, cells[i])
                keep[i] = any(
                    (x + a, y + b, z + c) in occupied
                    for a in (-1, 0, 1)
                    for b in (-1, 0, 1)
                    for c in (-1, 0, 1)
                    if (a, b, c) != (0, 0, 0)
                )
            supported = q[keep[inv]]
            if len(supported) >= 0.96 * len(q):
                q = supported
    if len(route):
        q = np.concatenate((q, route), axis=0)
    return q, {
        "sampled_map_points": original,
        "fit_support_points": len(q),
        "excluded_map_sample_points": original - (len(q) - len(route)),
        "route_points": len(route),
    }


def orientation(yaw, pitch):
    right = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    offset = np.array(
        [math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)]
    )
    forward = -offset
    down = np.cross(forward, right)
    return np.stack((right, down, forward), axis=1)


def ideal_target(q, yaw, pitch):
    R = orientation(yaw, pitch)
    origin = np.median(q, axis=0)
    projected = (q - origin) @ R
    # Center in the current camera basis (including the extent of depth).
    mid = (projected.min(axis=0) + projected.max(axis=0)) * 0.5
    return origin + R @ mid


def fit_distance(q, target, yaw, pitch):
    R = orientation(yaw, pitch)
    v = (q - np.asarray(target)) @ R
    needed = np.maximum.reduce(
        [
            abs(v[:, 0]) / (TAN_H * SAFE_X) - v[:, 2],
            abs(v[:, 1]) / (TAN_H / ASPECT * SAFE_Y) - v[:, 2],
            0.5 - v[:, 2],
        ]
    )
    # Extra 2% safety for native projected point radii.
    return max(5.0, float(needed.max()) * 1.02)


def framing_audit(q, camera):
    R = orientation(camera["yaw"], camera["pitch"])
    v = (q - np.asarray(camera["target"])) @ R
    z = v[:, 2] + camera["distance"]
    x = v[:, 0] / np.maximum(z, 0.001) / TAN_H
    y = v[:, 1] / np.maximum(z, 0.001) / (TAN_H / ASPECT)
    good = (z > 0.1) & (abs(x) <= 1) & (abs(y) <= 1)
    return {
        "support_inside_frame": round(float(good.mean()), 6),
        "support_width_fraction": round(float((x.max() - x.min()) * 0.5), 4),
        "support_height_fraction": round(float((y.max() - y.min()) * 0.5), 4),
        "safe_horizontal_margin": round(float((1 - np.max(abs(x))) * 0.5), 4),
        "safe_vertical_margin": round(float((1 - np.max(abs(y))) * 0.5), 4),
    }


def _smooth(x, rate, seconds):
    x = np.asarray(x, np.float64)
    if len(x) < 3:
        return x.copy()
    radius = min(len(x) - 1, max(1, int(math.ceil(rate * seconds))))
    t = np.arange(-radius, radius + 1, dtype=float)
    weight = np.exp(-0.5 * (t / max(1, radius / 2.5)) ** 2)
    weight /= weight.sum()
    if x.ndim == 1:
        return np.convolve(np.pad(x, (radius, radius), mode="edge"), weight, mode="valid")
    return np.column_stack([_smooth(x[:, i], rate, seconds) for i in range(x.shape[1])])


def safe_zoom(required, rate, max_log_speed=0.40):
    """A smooth upper envelope: never zoom inside any required fit.
    Offline anticipation allows easing out *before* a map checkpoint grows.
    """
    low = np.log(np.maximum(5.0, np.asarray(required, np.float64)))
    y = low.copy()
    step = max_log_speed / max(0.1, rate)
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] - step)
    for i in range(len(y) - 2, -1, -1):
        y[i] = max(y[i], y[i + 1] - step)
    smoothed = _smooth(y, rate, 0.32)
    # Constant offset preserves the smooth trajectory while ensuring containment.
    smoothed += max(0.0, float(np.max(low - smoothed)))
    return np.exp(smoothed)


def _plan(supports, orientations, rate, support_info):
    cache = {}
    targets = []
    for q, (a, p) in zip(supports, orientations):
        key = (id(q), float(a), float(p))
        if key not in cache:
            cache[key] = ideal_target(q, a, p)
        targets.append(cache[key])
    targets = np.array(targets)
    targets = _smooth(targets, rate, 0.65)
    required = [fit_distance(q, c, a, p) for q, c, (a, p) in zip(supports, targets, orientations)]
    distances = safe_zoom(required, rate)
    cameras = []
    for q, c, (a, p), d, info in zip(supports, targets, orientations, distances, support_info):
        camera = {"target": c.tolist(), "yaw": float(a), "pitch": float(p), "distance": float(d)}
        audit = framing_audit(q, camera)
        audit.update(info)
        if audit["support_inside_frame"] < 0.999999:
            raise RuntimeError("Camera fit escaped supported map")
        cameras.append((camera, audit))
    return cameras


def atlas_plan(xyz, route, heading, count, rate):
    q, info = composition_support(xyz, route)
    # Establish, reveal, settle. A restrained 28-degree sweep instead of
    # spinning a city map 360 degrees. Quintic easing gives zero endpoint speed.
    fraction = np.linspace(0, 1, count)
    t = np.clip((fraction - 0.08) / 0.84, 0, 1)
    ease = t * t * t * (10 + t * (-15 + 6 * t))
    yaw = heading + np.deg2rad(-10 + 28 * ease)
    pitch = np.deg2rad(83 - 27 * ease)
    return _plan([q] * count, list(zip(yaw, pitch)), rate, [info] * count)


def replay_plan(world, seq, heading, rate):
    """Group ticks by actual historical checkpoint, fit each once to that
    checkpoint and its observed ego path; use symmetric offline camera easing.
    No actual future geometry is inserted into the replay.
    """
    ids = [
        world.snapshot_ids[int(np.searchsorted(world.snapshot_ids, t.idx, side="right")) - 1]
        for t in seq
    ]
    groups = {}
    for ck, t in zip(ids, seq):
        groups.setdefault(ck, []).append(t)
    cache = {}
    for ck, ticks in groups.items():
        s, actual = world.static_at(ticks[0])
        if ck != actual:
            raise RuntimeError("Historical checkpoint mismatch")
        route = np.array([t.pose[:3, 3] for t in ticks])
        cache[ck] = composition_support(s.xyz, route)
        del s
    supports = [cache[k][0] for k in ids]
    info = [cache[k][1] for k in ids]
    # Stable oblique angle; only pan and dolly as the measured map grows.
    angles = [(heading + math.radians(8), math.radians(60))] * len(seq)
    return _plan(supports, angles, rate, info)
