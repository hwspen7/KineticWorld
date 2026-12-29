"""Native optical composition and comprehensive map tours.

Coverage is measured on the visible reference raster, not on all stored 3D
points. Overview cameras retain the geometry-aware support guarantee. Detail
shots do not mutate, filter, interpolate, or invent any source geometry.
"""

from __future__ import annotations

import math
import numpy as np

MAX_ZOOM = 8.0


def neutral_focus():
    return {"zoom": 1.0, "center": [0.5, 0.5]}


def _mask(depth):
    return np.isfinite(depth) & (depth > 0)


def _fit(bounds, limit=MAX_ZOOM):
    x0, y0, x1, y1 = bounds
    zoom = float(np.clip(min(0.8 / max(x1 - x0, 1e-6), 0.76 / max(y1 - y0, 1e-6)), 1, limit))
    half = 0.5 / zoom
    center = np.clip([(x0 + x1) / 2, (y0 + y1) / 2], half, 1 - half)
    return {"zoom": zoom, "center": center.tolist()}


def footprint_focus(depth):
    """Find a readable main view from the central 99% pixel-mass bounds."""
    mask = _mask(np.asarray(depth))
    h, w = mask.shape
    total = int(mask.sum())
    if total < 16:
        return dict(neutral_focus(), probe_width_fraction=0.0, probe_height_fraction=0.0)

    def bounds(counts):
        cum = np.cumsum(counts)
        return (
            float(np.searchsorted(cum, 0.005 * total) / len(counts)),
            float((np.searchsorted(cum, 0.995 * total) + 1) / len(counts)),
        )

    x0, x1 = bounds(mask.sum(axis=0))
    y0, y1 = bounds(mask.sum(axis=1))
    return dict(_fit((x0, y0, x1, y1)), probe_width_fraction=x1 - x0, probe_height_fraction=y1 - y0)


def focus_plan(count, rate, probe, *, extra_indices=()):
    """Smooth a core optical path; display the unzoomed overview as an inset."""
    if count < 1 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid focus timeline")
    step = max(1, int(round(rate * 0.8)))
    indices = sorted(
        {0, count - 1, *range(0, count, step), *[int(i) for i in extra_indices if 0 <= i < count]}
    )
    samples = [dict(frame=i, **footprint_focus(probe(i))) for i in indices]
    t = np.arange(count)
    raw = np.interp(t, indices, [math.log(s["zoom"]) for s in samples])
    z = raw.copy()
    delta = 0.65 / rate
    for i in range(1, count):
        z[i] = min(z[i], z[i - 1] + delta)
    for i in range(count - 2, -1, -1):
        z[i] = min(z[i], z[i + 1] + delta)

    def smooth(a):
        r = min(count - 1, max(1, int(round(rate * 0.25))))
        if r < 1:
            return a.copy()
        x = np.arange(-r, r + 1)
        weights = np.exp(-0.5 * (x / max(1.0, r / 2)) ** 2)
        weights /= weights.sum()
        return np.convolve(np.pad(a, (r, r), mode="edge"), weights, mode="valid")

    z = smooth(z)
    z = np.maximum(0.0, z - max(0.0, float(np.max(z - raw))))
    zoom = np.exp(z)
    center = np.column_stack(
        [smooth(np.interp(t, indices, [s["center"][k] for s in samples])) for k in range(2)]
    )
    half = 0.5 / zoom[:, None]
    center = np.clip(center, half, 1 - half)
    return [{"zoom": float(z), "center": c.tolist()} for z, c in zip(zoom, center)], samples


def focused_intrinsics(width, height, focus):
    """Reproject the original native scene, never resize/crop an old image."""
    scale = float(focus["zoom"])
    x, y = map(float, focus["center"])
    if not 1.0 <= scale <= MAX_ZOOM + 1e-6 or not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Invalid optical framing")
    focal = width / (2 * math.tan(math.radians(75) / 2)) * scale
    return np.array(
        [
            [focal, 0.0, width * (0.5 + scale * (0.5 - x))],
            [0.0, focal, height * (0.5 + scale * (0.5 - y))],
            [0.0, 0.0, 1.0],
        ],
        np.float64,
    )


def eased_focus(a, b, t):
    x = float(np.clip(t, 0, 1))
    u = x * x * x * (10 + x * (-15 + 6 * x))
    z = math.exp((1 - u) * math.log(a["zoom"]) + u * math.log(b["zoom"]))
    c = (1 - u) * np.asarray(a["center"]) + u * np.asarray(b["center"])
    c = np.clip(c, 0.5 / z, 1 - 0.5 / z)
    return {"zoom": z, "center": c.tolist()}


def detail_views(depth):
    """Visit every occupied cell in a 3x3 reference grid, in serpentine order.

    Each cell's visible bounds get an optical shot, including sparse cells.
    Coincident shots can be merged only if the resulting union still covers
    every visible reference pixel. All pixel coordinates refer to pixel centers.
    """
    mask = _mask(np.asarray(depth))
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("No visible map pixels for detail tour")
    xf = (xs + 0.5) / w
    yf = (ys + 0.5) / h
    full_bounds = (xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h)
    whole = _fit(full_bounds)
    views = []
    # If the entire visible map fits comfortably in one enlarged view, show
    # that first instead of needlessly slicing a small map into tiny pieces.
    if whole["zoom"] >= 1.4:
        views.append(whole)
    for row in range(3):
        for col in (range(3) if row % 2 == 0 else range(2, -1, -1)):
            idx = (np.minimum(2, (xf * 3).astype(int)) == col) & (
                np.minimum(2, (yf * 3).astype(int)) == row
            )
            if not idx.any():
                continue
            xx = xs[idx]
            yy = ys[idx]
            bounds = (xx.min() / w, yy.min() / h, (xx.max() + 1) / w, (yy.max() + 1) / h)
            limit = 2.5 if len(xx) < max(16, len(xs) * 0.002) else MAX_ZOOM
            v = _fit(bounds, limit)
            # Avoid repeated near-identical shots when the map occupies only a
            # small region. Retain a shot whenever it adds visible coverage or
            # materially magnifies a sufficiently populated patch.
            if not views or all(
                abs(math.log(v["zoom"] / p["zoom"])) > 0.25
                or np.linalg.norm(np.asarray(v["center"]) - p["center"]) > 0.09
                for p in views
            ):
                views.append(v)

    def visible(v):
        x, y = v["center"]
        half = 0.5 / v["zoom"]
        return (abs(xf - x) <= half + 1e-9) & (abs(yf - y) <= half + 1e-9)

    covered = np.zeros(len(xs), bool)
    for v in views:
        covered |= visible(v)
    # Conservative extra shot for any remaining boundary pixels. The reference
    # viewport is itself a valid fallback. This is not a claim about occluded 3D.
    if not covered.all():
        xx = xs[~covered]
        yy = ys[~covered]
        v = _fit((xx.min() / w, yy.min() / h, (xx.max() + 1) / w, (yy.max() + 1) / h))
        views.append(v)
        covered |= visible(v)
    if not covered.all():
        raise RuntimeError("Reference pixels escaped the detail route")
    return views, {
        "reference_visible_pixels": len(xs),
        "reference_visible_pixel_fraction_visited": float(covered.mean()),
        "detail_views": len(views),
        "max_detail_zoom": max(v["zoom"] for v in views),
        "scope": "visible pixels in the reference overview; not proof of every stored or occluded 3D point",
    }


def detail_tour(depth, rate, *, minimum_seconds=18.0):
    """Hold overview, visit the measured detail views, return to overview."""
    views, audit = detail_views(depth)
    wide = neutral_focus()
    nodes = [wide, *views, wide]
    segments = []
    for a, b in zip(nodes, nodes[1:]):
        travel = np.linalg.norm(np.asarray(a["center"]) - b["center"]) * max(a["zoom"], b["zoom"])
        change = abs(math.log(a["zoom"] / b["zoom"]))
        segments.append(max(1.8, min(5.0, 1.4 + 1.0 * travel + 0.7 * change)))
    # Spread the remaining duration across camera motion rather than filling
    # the entire video with identical static frames.
    total = 4.0 + len(views) * 0.8 + sum(segments)
    stretch = max(1.0, minimum_seconds / total)
    result = [("overview", wide)] * max(1, round(2 * rate * stretch))
    for i, (a, b, duration) in enumerate(zip(nodes, nodes[1:], segments)):
        n = max(2, round(duration * rate * stretch))
        result.extend(("tour", eased_focus(a, b, j / n)) for j in range(1, n + 1))
        if i < len(views):
            result.extend([("detail", b)] * max(1, round(0.8 * rate * stretch)))
    result.extend([("overview", wide)] * max(1, round(2 * rate * stretch)))
    audit.update(tour_frames=len(result), tour_duration_s=len(result) / rate)
    return result, audit


def historical_indices(count, rate, *, minimum_seconds=22.0):
    """Monotonic real-tick holds. Every source tick remains in the timeline."""
    if count < 1:
        raise ValueError("Empty history")
    n = max(count, int(math.ceil(rate * minimum_seconds)))
    return np.minimum(count - 1, (np.arange(n, dtype=np.int64) * count) // n).tolist()


def add_overview_inset(im, rgb, depth):
    """An actual same-time overview, not a screenshot of previous geometry."""
    from PIL import Image, ImageDraw

    w, h = im.size
    iw = round(w * 0.25)
    ih = round(h * 0.25)
    pad = max(8, round(w * 0.018))
    overview = Image.fromarray(rgb, "RGB").resize((iw, ih), Image.Resampling.LANCZOS)
    # Lower right is kept clear of the height legend/temporal caption.
    x = w - iw - pad
    occupied = _mask(depth)
    y = min((pad, h - ih - pad), key=lambda y: int(occupied[y : y + ih, x : x + iw].sum()))
    d = ImageDraw.Draw(im)
    d.rectangle((x - 2, y - 2, x + iw + 1, y + ih + 1), fill=(230, 230, 230))
    im.paste(overview, (x, y))


def focus_report(rows, samples):
    zooms = [r["focus"]["zoom"] for r in rows]
    before = [max(s["probe_width_fraction"], s["probe_height_fraction"]) for s in samples]
    rendered = [
        max(r["coverage"]["width_fraction"], r["coverage"]["height_fraction"]) for r in rows
    ]
    return {
        "probe_frames": len(samples),
        "overview_probe_median_core_long_axis": float(np.median(before)),
        "main_render_median_visible_long_axis": float(np.median(rendered)),
        "median_optical_zoom": float(np.median(zooms)),
        "max_optical_zoom": max(zooms),
        "scope": "main raster plus independent unzoomed overview inset during focused history",
    }
