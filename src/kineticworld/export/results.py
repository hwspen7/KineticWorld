"""Original capture archiving and offline derived visualization export.

No browser server, web renderer, scene-specific identifiers, or Modal requirement.
Original video/data are never re-encoded or rewritten.
"""

from __future__ import annotations
import argparse, hashlib, html, json, math, os, re, shutil, subprocess, sys, uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCHEMA = 1
FRAMING_REVISION = 5
REFRAME_MODES = ("Spatial_Atlas", "4D_Reconstruction")
LABELS = {
    "Cinematic_World": "Drive",
    "Spatial_Atlas": "Atlas",
    "Dynamic_Layers": "Dynamics",
    "4D_Reconstruction": "Evolution",
}
from kineticworld.paths import project_root

REPO = project_root()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def slug(name):
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name)).strip("_-")
    check(
        s
        and len(s) <= 100
        and s.upper()
        not in {
            "CON",
            "AUX",
            "NUL",
            "PRN",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        },
        "Invalid export name",
    )
    return s


def tree_files(root):
    root = Path(root).resolve()
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or getattr(p, "is_junction", lambda: False)():
            raise RuntimeError(f"Unexpected link inside capture: {p}")
        if p.is_file():
            yield p


def file_inventory(root):
    return [
        (p.relative_to(root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
        for p in tree_files(root)
    ]


@dataclass(frozen=True)
class Capture:
    name: str
    run: Path
    world: Path

    def checked(self):
        r = self.run.resolve()
        w = self.world.resolve()
        name = slug(self.name)
        check(
            (r / "demo.mp4").is_file()
            and (r / "config.yaml").is_file()
            and (r / "metrics.json").is_file(),
            f"Missing original demo.mp4, config.yaml, or metrics.json: {r}",
        )
        check(
            w.is_dir()
            and any((w / "ticks").glob("*.npz"))
            and any((w / "static").glob("*.npz"))
            and ((w / "world_map.npz").is_file() or (w / "manifest.json").is_file()),
            f"Incomplete recorded world: {w}",
        )
        if r.parent == w.parent and (r.parent / "download_manifest.json").is_file():
            for n in ("verified.json", "summary.json", "scene.json"):
                check(
                    (r.parent / n).is_file(), f"Incomplete downloaded capture receipt: {r.parent/n}"
                )
            m = json.loads((r.parent / "download_manifest.json").read_text(encoding="utf-8-sig"))
            for root, key in ((r, "run_files"), (w, "files")):
                for row in m[key]:
                    p = (root / row["path"]).resolve()
                    check(
                        p.is_relative_to(root)
                        and p.is_file()
                        and p.stat().st_size == int(row["bytes"]),
                        f"Download manifest file missing/changed: {p}",
                    )
        return Capture(name, r, w)


def discover(data):
    data = Path(data).resolve()
    check(data.is_dir(), f"Capture directory not found: {data}")
    if (data / "run").is_dir() and (data / "world").is_dir():
        return [Capture(data.name, data / "run", data / "world").checked()]
    captures = []
    for p in sorted(data.iterdir()):
        if (
            p.is_dir()
            and not p.name.startswith(".")
            and ((p / "run").exists() or (p / "world").exists())
        ):
            captures.append(Capture(p.name, p / "run", p / "world").checked())
    check(captures, "No capture directories containing run/ and world/ found")
    return captures


def transfer(src, dst, storage, stats):
    dst.parent.mkdir(parents=True, exist_ok=True)
    check(not dst.exists(), f"Refusing to overwrite {dst}")
    if storage == "auto":
        try:
            os.link(src, dst)
        except OSError:
            pass
        else:
            check(dst.samefile(src), "Hard link verification failed")
            stats["linked_files"] += 1
            stats["linked_bytes"] += src.stat().st_size
            return
    shutil.copy2(src, dst)
    check(
        src.stat().st_size == dst.stat().st_size and sha(src) == sha(dst),
        f"Copy verification failed: {src}",
    )
    stats["copied_files"] += 1
    stats["copied_bytes"] += src.stat().st_size


def archive_tree(src, dst, storage, stats):
    dst.mkdir(parents=True, exist_ok=False)
    for p in tree_files(src):
        transfer(p, dst / p.relative_to(src), storage, stats)


def media_info(path, expected=None):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    doc = json.loads(raw)
    check(bool(doc.get("streams")), f"No video stream: {path}")
    s = doc["streams"][0]
    f = int(s["nb_read_frames"])
    w = int(s["width"])
    h = int(s["height"])
    check(f > 0 and w > 0 and h > 0, f"Invalid video: {path}")
    duration = s.get("duration", doc.get("format", {}).get("duration"))
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        duration = None
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        duration = None
    out = {
        "codec": s.get("codec_name"),
        "width": w,
        "height": h,
        "frames": f,
        "fps": s.get("avg_frame_rate"),
        "duration_s": duration,
    }
    if expected is not None:
        check((w, h, f) == expected, f"Decoded size/frame count differs: {out} != {expected}")
    return out


def require_tools():
    check(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "ffmpeg and ffprobe must be available on PATH",
    )


def poster(video, path, info):
    seconds = info.get("duration_s")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if seconds and seconds > 0.2:
        cmd += ["-ss", str(seconds * 0.5)]
    cmd += ["-i", str(video), "-map", "0:v:0", "-frames:v", "1", "-threads", "1", str(path)]
    subprocess.run(cmd, check=True)
    with Image.open(path) as im:
        check(im.size == (info["width"], info["height"]), "Original poster size mismatch")


def record_asset(root, path, kind, info=None):
    p = root / path
    out = {"file": path, "kind": kind, "sha256": sha(p), "bytes": p.stat().st_size}
    if info:
        out.update(info)
    return out


def sampled(seq, n):
    if not n or len(seq) <= n:
        return list(seq)
    if n == 1:
        return [seq[len(seq) // 2]]
    ids = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return [seq[i] for i in ids]


def playback_fps(seq, full, override=None):
    if override is not None:
        return override
    if len(full) < 2:
        return 20.0
    d = np.diff([t.ns for t in full]) / 1e9
    dt = float(np.median(d))
    check(dt > 0 and math.isfinite(dt), "Invalid capture timestamps")
    duration = (full[-1].ns - full[0].ns) / 1e9 + dt
    return max(0.1, min(120.0, len(seq) / duration))


# Diagnostic exports use the existing native splat renderer, not image repair.
def height_colors(cloud, ground, engine):
    z = cloud.xyz[:, 2] - ground
    lo, hi = map(float, np.quantile(z[:: max(1, len(z) // 120000)], [0.02, 0.98]))
    hi = max(hi, lo + 1.0)
    colors = np.array(
        [[46, 84, 180], [37, 170, 210], [83, 199, 142], [246, 210, 84], [222, 81, 55]], np.float32
    )
    stops = np.linspace(lo, hi, len(colors))
    rgb = np.empty_like(cloud.rgb)
    for j in range(0, len(z), 500000):
        k = min(j + 500000, len(z))
        for i in range(3):
            rgb[j:k, i] = np.rint(np.interp(z[j:k], stops, colors[:, i])).astype(np.uint8)
    return engine.Cloud(cloud.xyz, rgb, cloud.radius), lo, hi, colors.astype(np.uint8)


def layer_color(cloud, engine, dynamic):
    base = np.array([251, 169, 67] if dynamic else [168, 179, 193], np.float32)
    rgb = np.empty_like(cloud.rgb)
    for j in range(0, len(rgb), 500000):
        k = min(j + 500000, len(rgb))
        l = cloud.rgb[j:k].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32) / 255
        rgb[j:k] = np.clip((0.48 + 0.52 * l[:, None]) * base, 0, 255).astype(np.uint8)
    return engine.Cloud(cloud.xyz, rgb, cloud.radius)


def camera_sample(xyz, limit=100000):
    # Used solely to choose a camera; every source point is still submitted.
    return np.asarray(xyz[:: max(1, math.ceil(len(xyz) / limit))], np.float64)


def map_heading(xyz, route):
    q = camera_sample(xyz)[:, :2]
    lo, hi = np.quantile(q, [0.02, 0.98], axis=0)
    q = q[np.all((q >= lo) & (q <= hi), axis=1)]
    if len(q) > 2:
        _, v = np.linalg.eigh(np.cov(q.T))
        axis = v[:, -1]
    else:
        axis = np.array([1.0, 0.0])
    if len(route) > 1 and np.dot(axis, route[-1, :2] - route[0, :2]) < 0:
        axis = -axis
    return math.atan2(axis[1], axis[0])


def camera_matrix(camera, engine):
    c = np.asarray(camera["target"], float)
    d = float(camera["distance"])
    a = float(camera["yaw"])
    p = float(camera["pitch"])
    # Yaw = horizontal image-right direction; pitch=90 is overhead.
    right = np.array([math.cos(a), math.sin(a), 0.0])
    horizontal = np.array([math.sin(a), -math.cos(a), 0.0])
    offset = horizontal * math.cos(p) + np.array([0, 0, math.sin(p)])
    up = np.cross(offset, right)
    return engine.look_at(c + d * offset, c, up=up)


def fit_map_camera(
    xyz, route, heading, engine, aerial=False, aspect=16 / 9, pitch=None, fit_quantile=0.98
):
    q = camera_sample(xyz)
    check(len(q) > 0, "Empty map camera input")
    route = np.asarray(route, dtype=float).reshape(-1, 3)
    center = np.median(q, axis=0)
    cam = {
        "target": center.tolist(),
        "distance": 1.0,
        "yaw": float(heading),
        "pitch": (
            float(pitch) if pitch is not None else (math.pi / 2 if aerial else math.radians(57))
        ),
    }
    R = camera_matrix(cam, engine)[:3, :3]
    c = (q - center) @ R
    lo, hi = np.quantile(c, [0.02, 0.98], axis=0)
    middle = (lo + hi) * 0.5
    center = center + R @ middle
    cam["target"] = center.tolist()
    c = (q - center) @ R
    th = math.tan(math.radians(75) / 2)
    tv = th / aspect

    def needed(a):
        return np.maximum.reduce(
            [
                abs(a[:, 0]) / (th * 0.80) - a[:, 2],
                abs(a[:, 1]) / (tv * 0.80) - a[:, 2],
                0.5 - a[:, 2],
            ]
        )

    distance = max(5.0, float(np.quantile(needed(c), fit_quantile)))
    if len(route):
        distance = max(distance, float(np.max(needed((route - center) @ R))))
    cam["distance"] = distance
    return cam


def blend_camera(previous, target, fraction):
    if previous is None:
        return dict(target)
    a = max(0.0, min(1.0, float(fraction)))
    return {
        **target,
        "target": (
            (1 - a) * np.array(previous["target"]) + a * np.array(target["target"])
        ).tolist(),
        "distance": (1 - a) * previous["distance"] + a * target["distance"],
    }


def coverage(depth):
    mask = np.isfinite(depth) & (depth > 0)
    h, w = mask.shape
    total = int(mask.sum())
    if not total:
        return {"width_fraction": 0.0, "height_fraction": 0.0, "occupied_fraction": 0.0}

    def span(counts):
        cumulative = np.cumsum(counts)
        lo, hi = np.searchsorted(cumulative, [0.01 * total, 0.99 * total])
        return round(float((hi - lo + 1) / len(counts)), 4)

    return {
        "width_fraction": span(mask.sum(axis=0)),
        "height_fraction": span(mask.sum(axis=1)),
        "occupied_fraction": round(total / (h * w), 4),
    }


def font(size):
    for path in ("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def caption(im, items):
    d = ImageDraw.Draw(im)
    w, h = im.size
    f = font(max(15, round(w / 72)))
    x = round(w * 0.018)
    y = round(h * 0.025)
    pad = max(6, w // 400)
    for txt, color in items:
        b = d.textbbox((0, 0), txt, font=f)
        hh = b[3] - b[1] + pad * 2
        d.rectangle((x, y, x + b[2] + pad * 2, y + hh), fill=(15, 17, 20))
        d.text((x + pad, y + pad - b[1]), txt, font=f, fill=color)
        y += hh + pad


def atlas_legend(im, lo, hi, colors):
    caption(im, [("Height relative to ego reference (m)", (242, 242, 242))])
    w, h = im.size
    d = ImageDraw.Draw(im)
    f = font(max(15, round(w / 95)))
    x = w // 48
    y = h - h // 14
    length = w // 4
    bar = max(8, h // 100)
    for i in range(length):
        f01 = i / max(1, length - 1)
        v = f01 * (len(colors) - 1)
        k = min(int(v), len(colors) - 2)
        c = tuple(map(int, np.rint(colors[k] * (1 - (v - k)) + colors[k + 1] * (v - k))))
        d.line((x + i, y, x + i, y + bar), fill=c)
    d.text((x, y + bar + 3), f"≤ {lo:.1f} m", fill="white", font=f)
    txt = f"≥ {hi:.1f} m"
    b = d.textbbox((0, 0), txt, font=f)
    d.text((x + length - b[2], y + bar + 3), txt, fill="white", font=f)


def summarize_camera_audit(rows):
    values = [r["framing_audit"] for r in rows]
    result = {
        "minimum_support_inside_frame": min(v["support_inside_frame"] for v in values),
        "minimum_horizontal_safe_margin": min(v["safe_horizontal_margin"] for v in values),
        "minimum_vertical_safe_margin": min(v["safe_vertical_margin"] for v in values),
        "median_long_axis_frame_fraction": float(
            np.median(
                [max(v["support_width_fraction"], v["support_height_fraction"]) for v in values]
            )
        ),
        "scope": "overview camera only: sampled spatially supported geometry and recorded ego route; focused viewport has its own raster coverage audit",
    }
    print(
        f"  OVERVIEW VERIFIED | fit support inside={result['minimum_support_inside_frame']:.1%} | "
        f"minimum margins X/Y={result['minimum_horizontal_safe_margin']:.1%}/{result['minimum_vertical_safe_margin']:.1%} | "
        f"median long-axis coverage={result['median_long_axis_frame_fraction']:.1%}",
        flush=True,
    )
    return result


def derive(root, world_path, width, frames, fps, engine=None, modes=None):
    if engine is None:
        from kineticworld.export import scene_renderer as engine
    from kineticworld.export.camera import atlas_plan, replay_plan
    from kineticworld.export.visual_focus import (
        add_overview_inset,
        detail_tour,
        eased_focus,
        focus_plan,
        focus_report,
        focused_intrinsics,
        historical_indices,
        neutral_focus,
    )

    world = engine.World(world_path)
    renderer = engine.Renderer("native")
    h = width * 9 // 16
    full = world.valid_ticks
    seq = sampled(full, frames)
    check(len(seq) > 0, "No recorded post-bootstrap frames")
    rate = playback_fps(seq, full, fps)
    ground = float(np.median([t.pose[2, 3] for t in full]))
    # Keep small validation exports short; normal captures get the full tour.
    comprehensive = len(seq) >= 30 and len(seq) / rate >= 3.0
    probe_w = min(width, 960)
    probe_h = probe_w * 9 // 16
    wide = neutral_focus()
    raw_final = world.final()
    check(len(raw_final) > 0, "Final static map empty")
    modes = set(LABELS) - {"Cinematic_World"} if modes is None else set(modes)
    heading = map_heading(raw_final.xyz, world.route)
    assets = {}

    def raster(parts, cam, focus=wide, w=width, height=h):
        return renderer.render(
            parts,
            camera_matrix(cam, engine),
            w,
            height,
            K=focused_intrinsics(w, height, focus),
            diagnostic=True,
        )

    if "Spatial_Atlas" in modes:
        atlas, lo, hi, colors = height_colors(raw_final, ground, engine)
        print("  Planning complete atlas overview and detail tour...", flush=True)
        tour_audit = None
        ref_rgb = None
        if comprehensive:
            orbit = atlas_plan(raw_final.xyz, world.route, heading, max(2, round(rate * 6)), rate)
            cam, audit = orbit[0]
            ref_rgb, ref_depth = raster([atlas], cam, w=probe_w, height=probe_h)
            tour, tour_audit = detail_tour(ref_depth, rate, minimum_seconds=24.0)
            shots = [(cam, audit, focus, phase) for phase, focus in tour]
            shots.extend((c, a, wide, "orbit") for c, a in orbit[1:])
            del ref_depth
        else:
            shots = [
                (c, a, wide, "overview")
                for c, a in atlas_plan(raw_final.xyz, world.route, heading, len(seq), rate)
            ]
        path = root / "Spatial_Atlas.mp4"
        writer = engine.Video(path, width, h, rate)
        rows = []
        visible = False
        saved_detail = False
        last_key = None
        im = None
        cov = None
        try:
            for j, (cam, audit, focus, phase) in enumerate(shots):
                key = (cam, focus, phase == "tour")
                if key != last_key:
                    rgb, depth = raster([atlas], cam, focus)
                    cov = coverage(depth)
                    visible |= bool(np.isfinite(depth).any())
                    im = Image.fromarray(rgb, "RGB")
                    atlas_legend(im, lo, hi, colors)
                    if ref_rgb is not None and phase == "tour" and focus["zoom"] > 1.08:
                        add_overview_inset(im, ref_rgb, depth)
                    last_key = key
                writer.write(im)
                if j == 0 or (phase == "detail" and not saved_detail):
                    im.save(root / "Spatial_Atlas.png")
                    saved_detail |= phase == "detail"
                rows.append(
                    {
                        "video_frame": j,
                        "playback_time_s": j / rate,
                        "camera": cam,
                        "static_points": len(atlas),
                        "coverage": cov,
                        "framing_audit": audit,
                        "focus": focus,
                        "phase": phase,
                        "overview_inset": ref_rgb is not None
                        and phase == "tour"
                        and focus["zoom"] > 1.08,
                    }
                )
                if j % 20 == 0:
                    print(f"  Spatial_Atlas: {j+1}/{len(shots)}", flush=True)
            check(visible, "No visible geometry in atlas video")
        except BaseException:
            writer.close(False)
            raise
        else:
            writer.close(True)
        decoded = media_info(path, (width, h, len(shots)))
        check(decoded["codec"] == "h264", "Derived output must be H.264")
        decoded.update(
            point_count=len(atlas),
            height_color_clip_m=[lo, hi],
            source="complete final static map; only native virtual camera moves",
            camera_planning="overview_and_coverage_tour",
            framing_revision=FRAMING_REVISION,
            poster="Spatial_Atlas.png",
            frames_file="Spatial_Atlas_frames.json",
            camera_audit=summarize_camera_audit(rows),
        )
        if tour_audit:
            decoded["detail_tour"] = tour_audit
            print("  ATLAS TOUR:", tour_audit, flush=True)
        assets["Spatial_Atlas"] = record_asset(root, path.name, "video", decoded)
        dump(root / "Spatial_Atlas_frames.json", rows)
        del atlas, rgb, depth, im, shots, ref_rgb
    del raw_final
    renderer.cache.clear()
    if hasattr(world, "_final"):
        world._final = None

    for mode in ("Dynamic_Layers", "4D_Reconstruction"):
        if mode not in modes:
            continue
        tour_audit = None
        probes = None
        final_ref = None
        if mode == "4D_Reconstruction":
            print(
                "  Planning chronological reconstruction and final checkpoint tour...", flush=True
            )
            planned = replay_plan(world, seq, heading, rate)
            if comprehensive:

                def probe_replay(i):
                    tick = seq[i]
                    s, _ = world.static_at(tick)
                    d = world.movers(tick.idx)
                    return raster([s, d], planned[i][0], w=probe_w, height=probe_h)[1]

                ck_indices = (
                    np.searchsorted(world.snapshot_ids, [t.idx for t in seq], side="right") - 1
                )
                changes = (np.flatnonzero(np.diff(ck_indices)) + 1).tolist()
                focused, probes = focus_plan(len(seq), rate, probe_replay, extra_indices=changes)
                # The first and last historical views are completely wide.
                # Hold actual ticks; do not synthesize vehicle motion or future geometry.
                edge = min(max(1, round(rate * 1.5)), max(1, (len(seq) - 1) // 2))
                focused = [
                    eased_focus(wide, f, min(1.0, i / edge, (len(seq) - 1 - i) / edge))
                    for i, f in enumerate(focused)
                ]
                indices = historical_indices(len(seq), rate, minimum_seconds=22.0)
                shots = [(i, focused[i], "history") for i in indices]
                last = seq[-1]
                s, _ = world.static_at(last)
                d = world.movers(last.idx)
                final_ref, ref_depth = raster([s, d], planned[-1][0], w=probe_w, height=probe_h)
                tour, tour_audit = detail_tour(ref_depth, rate, minimum_seconds=14.0)
                shots.extend((len(seq) - 1, f, phase) for phase, f in tour)
                del s, d, ref_depth
                renderer.cache.clear()
                for meth in ("snapshot", "movers"):
                    fn = getattr(world, meth, None)
                    if hasattr(fn, "cache_clear"):
                        fn.cache_clear()
            else:
                shots = [(i, wide, "history") for i in range(len(seq))]
        else:
            shots = [(i, wide, "history") for i in range(len(seq))]
        path = root / (mode + ".mp4")
        writer = engine.Video(path, width, h, rate)
        rows = []
        old = None
        colored = None
        visible = False
        last_key = None
        im = None
        cov = None
        saved_detail = False
        inset = False
        try:
            for j, (i, focus, phase) in enumerate(shots):
                tick = seq[i]
                s, ck = world.static_at(tick)
                d = world.movers(tick.idx)
                key = (i, focus, phase)
                if key != last_key:
                    if mode == "Dynamic_Layers":
                        if old != ck:
                            colored = layer_color(s, engine, False)
                            old = ck
                        parts = [colored, layer_color(d, engine, True)]
                        T = engine.chase(tick, angle=0.28, distance=18, height=9)
                        rgb, depth = renderer.render(parts, T, width, h, diagnostic=True)
                        del parts
                    else:
                        camera, audit = planned[i]
                        rgb, depth = raster([s, d], camera, focus)
                        cov = coverage(depth)
                    im = Image.fromarray(rgb, "RGB")
                    inset = False
                    if mode == "Dynamic_Layers":
                        caption(
                            im,
                            [
                                ("Static map", (185, 195, 208)),
                                ("Recorded dynamic + ego", (251, 169, 67)),
                            ],
                        )
                    else:
                        caption(
                            im,
                            [
                                (
                                    f"Recorded world   {((tick.ns-full[0].ns)/1e9):.2f} s   |   checkpoint {ck}",
                                    (245, 245, 245),
                                )
                            ],
                        )
                        if focus["zoom"] > 1.08 and phase in ("history", "tour"):
                            ref = (
                                final_ref
                                if phase != "history"
                                else raster([s, d], camera, w=probe_w, height=probe_h)[0]
                            )
                            add_overview_inset(im, ref, depth)
                            inset = True
                    check(im.size == (width, h), "Native output size mismatch")
                    visible |= bool(np.isfinite(depth).any())
                    last_key = key
                writer.write(im)
                if (
                    j == 0
                    or ((mode == "Dynamic_Layers" or not comprehensive) and j == len(shots) // 2)
                    or (phase == "detail" and not saved_detail)
                ):
                    im.save(root / (mode + ".png"))
                    saved_detail |= phase == "detail"
                row = {
                    "video_frame": j,
                    "playback_time_s": j / rate,
                    "tick": tick.idx,
                    "timestamp_ns": tick.ns,
                    "checkpoint": ck,
                    "static_points": len(s),
                    "dynamic_including_ego_points": len(d),
                }
                if mode == "4D_Reconstruction":
                    row.update(
                        camera=dict(camera),
                        coverage=cov,
                        framing_audit=audit,
                        focus=focus,
                        phase=phase,
                        overview_inset=inset,
                    )
                rows.append(row)
                if j % 20 == 0:
                    print(f"  {mode}: {j+1}/{len(shots)}", flush=True)
            check(visible, "No visual signal in output")
            if mode == "Dynamic_Layers":
                check(
                    any(r["dynamic_including_ego_points"] > 0 for r in rows),
                    "No recorded dynamic layer",
                )
        except BaseException:
            writer.close(False)
            raise
        else:
            writer.close(True)
        decoded = media_info(path, (width, h, len(shots)))
        check(decoded["codec"] == "h264", "Derived output must be H.264")
        decoded.update(
            source="recorded static checkpoints and per-tick dynamic geometry",
            source_fps=playback_fps(full, full),
            source_tick_count=len(full),
            sampled_tick_count=len(seq),
        )
        assets[mode] = record_asset(root, path.name, "video", decoded)
        if mode == "4D_Reconstruction":
            assets[mode].update(
                framing_revision=FRAMING_REVISION,
                camera_planning="history_and_coverage_tour",
                camera_audit=summarize_camera_audit(rows),
            )
            if comprehensive:
                history = [r for r in rows if r["phase"] == "history"]
                check(
                    list(dict.fromkeys(r["tick"] for r in history)) == [t.idx for t in seq],
                    "Historical tick lost or reordered",
                )
                assets[mode].update(
                    detail_tour=tour_audit,
                    history_frames=len(history),
                    history_duration_s=len(history) / rate,
                    display_focus=focus_report(history, probes),
                    final_tour_tick=seq[-1].idx,
                )
                print("  RECONSTRUCTION TOUR:", tour_audit, flush=True)
        assets[mode]["poster"] = mode + ".png"
        dump(root / (mode + "_frames.json"), rows)
        assets[mode]["frames_file"] = mode + "_frames.json"
        renderer.cache.clear()
    for meth in ("snapshot", "movers"):
        fn = getattr(world, meth, None)
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
    return assets


def receipts(capture):
    if capture.run.parent != capture.world.parent:
        return []
    return [
        capture.run.parent / n
        for n in ("scene.json", "summary.json", "download_manifest.json", "verified.json")
        if (capture.run.parent / n).is_file()
    ]


def fingerprint(capture, options):
    obj = {
        "run": file_inventory(capture.run),
        "world": file_inventory(capture.world),
        "original_sha256": sha(capture.run / "demo.mp4"),
        "options": options,
        "receipts": [(p.name, sha(p)) for p in receipts(capture)],
    }
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def verified_export(folder, fprint):
    p = folder / "export_manifest.json"
    check(p.is_file(), f"Existing output is not a completed export: {folder}")
    m = json.loads(p.read_text(encoding="utf-8"))
    check(
        m.get("status") == "complete" and m.get("fingerprint") == fprint,
        f"Existing output differs; choose a new name or output directory: {folder}",
    )
    for a in m["assets"].values():
        p = folder / a["file"]
        check(p.is_file() and sha(p) == a["sha256"], f"Existing output changed: {p}")
        for key in ("poster", "frames_file"):
            if a.get(key):
                p = folder / a[key]
                check(
                    p.is_file() and sha(p) == a[key + "_sha256"], f"Missing or changed sidecar: {p}"
                )
    for key in ("run", "world"):
        inventory = [
            (p.relative_to(folder / key).as_posix(), p.stat().st_size)
            for p in tree_files(folder / key)
        ]
        check(
            inventory == [tuple(x) for x in m["archive_inventory"][key]],
            f"Exported {key} archive missing or changed",
        )
    return m


def output_one(capture, out, width, frames, fps, storage, raw_only=False, derived=derive):
    c = capture.checked()
    out = Path(out).resolve()
    check(
        not out.is_relative_to(c.run) and not out.is_relative_to(c.world),
        "Output must be outside source run/world",
    )
    options = {
        "width": width,
        "frames": frames,
        "fps": fps,
        "raw_only": raw_only,
        "storage": storage,
        "schema": SCHEMA,
    }
    fprint = fingerprint(c, options)
    final = out / c.name
    if final.exists():
        m = verified_export(final, fprint)
        print(f"  ALREADY VERIFIED: {final.name}", flush=True)
        return m
    stage = out / f".partial_{c.name}_{uuid.uuid4().hex[:8]}"
    stage.mkdir(parents=True)
    stats = dict(linked_files=0, linked_bytes=0, copied_files=0, copied_bytes=0)
    print(f"===== EXPORT {c.name} =====", flush=True)
    try:
        archive_tree(c.run, stage / "run", storage, stats)
        archive_tree(c.world, stage / "world", storage, stats)
        for p in receipts(c):
            transfer(p, stage / p.name, storage, stats)
        original = stage / "Cinematic_World.mp4"
        transfer(stage / "run/demo.mp4", original, "auto", stats)
        info = media_info(original)
        check(sha(original) == sha(c.run / "demo.mp4"), "Original video hash mismatch")
        poster(original, stage / "Cinematic_World.png", info)
        assets = {"Cinematic_World": record_asset(stage, original.name, "video", info)}
        assets["Cinematic_World"].update(
            poster="Cinematic_World.png", source="untouched original run/demo.mp4"
        )
        if not raw_only:
            assets.update(derived(stage, stage / "world", width, frames, fps))
        for a in assets.values():
            for key in ("poster", "frames_file"):
                if a.get(key):
                    a[key + "_sha256"] = sha(stage / a[key])
        check(
            fingerprint(c, options) == fprint,
            "Source changed during export; stop and retry after capture completes",
        )
        inventory = {
            key: [
                [p.relative_to(stage / key).as_posix(), p.stat().st_size]
                for p in tree_files(stage / key)
            ]
            for key in ("run", "world")
        }
        manifest = {
            "schema": SCHEMA,
            "name": c.name,
            "status": "complete",
            "fingerprint": fprint,
            "source": {"run": str(c.run), "world": str(c.world)},
            "options": options,
            "original_video_unchanged": True,
            "assets": assets,
            "archive_inventory": inventory,
            "storage": stats,
        }
        dump(stage / "export_manifest.json", manifest)
        stage.rename(final)
        print(f"===== VERIFIED {final} =====", flush=True)
        return manifest
    except BaseException:
        print(f"INCOMPLETE: {stage} (retained; original sources unchanged)", flush=True)
        raise


def reframe_one(folder, derived=derive, force=False):
    folder = Path(folder).resolve()
    p = folder / "export_manifest.json"
    original = json.loads(p.read_text(encoding="utf-8"))
    m = verified_export(folder, original["fingerprint"])
    check(
        all(mode in m["assets"] for mode in REFRAME_MODES),
        "No derived atlas/replay; raw-only result",
    )
    if (
        not force
        and all(
            m["assets"][mode].get("framing_revision") == FRAMING_REVISION for mode in REFRAME_MODES
        )
        and m["assets"]["Spatial_Atlas"]["kind"] == "video"
    ):
        print("ALREADY REFRAMED:", folder.name)
        return m
    stage = folder.parent / (".reframe_" + folder.name + "_" + uuid.uuid4().hex[:8])
    stage.mkdir()
    opt = m["options"]
    fresh = derived(
        stage, folder / "world", opt["width"], opt["frames"], opt["fps"], modes=REFRAME_MODES
    )
    names = []
    old_names = []
    for mode in REFRAME_MODES:
        old = m["assets"][mode]
        old_names.extend(old[k] for k in ("file", "poster", "frames_file") if old.get(k))
        a = fresh[mode]
        check(a.get("framing_revision") == FRAMING_REVISION, "Missing new camera metadata")
        names.append(a["file"])
        for key in ("poster", "frames_file"):
            if a.get(key):
                names.append(a[key])
                a[key + "_sha256"] = sha(stage / a[key])
    names = list(dict.fromkeys(names))
    old_names = list(dict.fromkeys(old_names))
    for name in names:
        check(
            name in old_names or not (folder / name).exists(),
            f"Refusing to overwrite untracked file: {folder/name}",
        )
    # Validate existing files before moving any. Old assets are retained for rollback.
    verified_export(folder, m["fingerprint"])
    backup = folder.parent / (".previous_framing_" + folder.name + "_" + uuid.uuid4().hex[:8])
    backup.mkdir()
    moved = []
    installed = []
    try:
        for name in old_names + ["export_manifest.json"]:
            (folder / name).rename(backup / name)
            moved.append(name)
        for name in names:
            (stage / name).rename(folder / name)
            installed.append(name)
        m["assets"].update(fresh)
        dump(p, m)
        installed.append("export_manifest.json")
        verified_export(folder, m["fingerprint"])
    except BaseException:
        for name in installed:
            (folder / name).unlink(missing_ok=True)
        for name in reversed(moved):
            (backup / name).rename(folder / name)
        raise
    shutil.rmtree(stage)
    print("REFRAMED:", folder.name, "old assets:", backup, flush=True)
    return m


def preview(out, interactive_base="http://127.0.0.1:8767"):
    out = Path(out)
    cards = []
    modes = {
        "Cinematic_World": "rgb",
        "Spatial_Atlas": "atlas",
        "Dynamic_Layers": "layers",
        "4D_Reconstruction": "replay",
    }
    for folder in sorted(out.iterdir()):
        p = folder / "export_manifest.json"
        if not folder.is_dir() or folder.name.startswith(".") or not p.is_file():
            continue
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if m.get("status") != "complete" or m.get("schema") != SCHEMA:
            continue
        has_world = (folder / "world" / "ticks").is_dir()
        items = []
        for key, label in LABELS.items():
            a = m.get("assets", {}).get(key)
            if not a:
                continue
            src = quote(folder.name + "/" + a["file"])
            name = html.escape(label)
            if a["kind"] == "video":
                ps = a.get("poster")
                poster_attr = f' poster="{quote(folder.name + "/" + ps)}"' if ps else ""
                media = (
                    f'<video controls playsinline preload="none" src="{src}"{poster_attr}></video>'
                )
            else:
                media = f'<a href="{src}"><img loading="lazy" src="{src}" alt="{name}"></a>'
            explore = ""
            if has_world and key in modes:
                url = f'{interactive_base.rstrip("/")}/view?scene={quote(folder.name, safe="")}&mode={modes[key]}'
                explore = (
                    f'<a class="live" href="{html.escape(url, quote=True)}" '
                    f'aria-label="Explore {name}" title="Rotate, pan and zoom the native scene">Explore</a>'
                )
            items.append(
                f'<article>{media}<div><a href="{src}">{name}</a>{explore}</div></article>'
            )
        cards.append(
            f'<section><h2>{html.escape(m["name"].replace("_", " "))}</h2><div class="grid">{"".join(items)}</div></section>'
        )
    # Standalone videos remain usable from disk. Native Explore needs the local
    # viewer server; its gallery rewrites the links to the same HTTP origin.
    page = (
        """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KineticWorld</title>
<style>body{margin:30px auto;padding:0 20px;max-width:1500px;background:#101010;color:#eee;font:15px system-ui,sans-serif}h1{font-size:24px;margin:0 0 26px}h2{font-size:18px;font-weight:550;margin:28px 0 12px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}article{min-width:0;background:#191919;border:1px solid #333;border-radius:8px;overflow:hidden}video,img{display:block;width:100%;aspect-ratio:16/9;object-fit:contain;background:#000}article div{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 13px}a{color:#f5f5f5;text-decoration:none}a:hover{text-decoration:underline}a.live{font-size:13px;font-weight:550;color:#ddd;white-space:nowrap;padding:5px 10px;border:1px solid #404040;border-radius:5px}a.live:hover,a.live:focus-visible{color:#fff;background:#303030;border-color:#777;text-decoration:none}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style></head><body><h1>KineticWorld</h1>"""
        + ("".join(cards) if cards else "<p>No completed exports.</p>")
        + "</body></html>"
    )
    p = out / "index.html"
    tmp = out / "index.html.tmp"
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, p)
    return p


def native_capture(config, log, output, name, repo=REPO):
    """One original run, with recording enabled and full world saving."""
    if not Path(config).is_file():
        raise RuntimeError(f"Config missing: {config}")
    if not Path(log).is_dir():
        raise RuntimeError(f"Dataset log missing: {log}")
    tag = "export_" + uuid.uuid4().hex[:12]
    # Capture world directly in normal runs, independent of any existing result.
    world = repo / "runs" / f"{tag}_world"
    check(not world.exists(), "Capture world already exists")
    cmd = [
        sys.executable,
        str(repo / "src/kineticworld/cli/capture.py"),
        "--config",
        str(Path(config).resolve()),
        "--log_path",
        str(Path(log).resolve()),
        "--headless",
        "--name",
        tag,
        "--save_world",
        str(world),
    ]
    print("===== ORIGINAL RECONSTRUCTION =====", flush=True)
    subprocess.run(cmd, cwd=repo, check=True)
    dirs = [
        p for p in (repo / "runs").glob("*" + tag) if p.is_dir() and (p / "metrics.json").is_file()
    ]
    check(
        len(dirs) == 1,
        f"Expected one original run for {tag}; found {dirs}. Raw capture kept at {world}",
    )
    return Capture(name or Path(log).name, dirs[0], world).checked()


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Export original reconstruction and 4 offline showcase outputs"
    )
    sub = p.add_subparsers(dest="command", required=True)

    def common(parser):
        parser.add_argument(
            "--output", "--out", type=Path, required=True, help="One destination directory"
        )
        parser.add_argument(
            "--width",
            type=int,
            default=3840,
            help="Derived output width; original video is untouched",
        )
        parser.add_argument(
            "--frames",
            type=int,
            default=0,
            help="0: all recorded ticks; positive: at most this many",
        )
        parser.add_argument(
            "--fps", type=float, help="Optional constant output frame rate for derived videos"
        )
        parser.add_argument(
            "--storage",
            choices=["auto", "copy"],
            default="auto",
            help="Auto hard-links unchanged source files when possible; copy makes independent archives",
        )
        parser.add_argument(
            "--raw-only",
            action="store_true",
            help="Only archive original video, world, run, and preview; no GPU rendering",
        )

    one = sub.add_parser("existing", help="Export an existing run/world pair")
    common(one)
    one.add_argument("--run", type=Path, required=True)
    one.add_argument("--world", type=Path, required=True)
    one.add_argument("--name")
    batch = sub.add_parser("batch", help="Find all run/ + world/ capture folders")
    common(batch)
    batch.add_argument("--data", type=Path, required=True)
    cap = sub.add_parser("capture", help="Run the original reconstruction, then export")
    common(cap)
    cap.add_argument("--config", type=Path, required=True)
    cap.add_argument("--log-path", "--log", type=Path, required=True)
    cap.add_argument("--name")
    pre = sub.add_parser(
        "preview", help="Regenerate offline index.html from completed exports; no GPU"
    )
    pre.add_argument("--output", "--out", type=Path, required=True)
    ref = sub.add_parser(
        "reframe",
        help="Export new atlas orbit video and improved 4D replay using the archived world",
    )
    ref.add_argument("--output", "--out", type=Path, required=True)
    ref.add_argument("--scene", action="append")
    ref.add_argument("--force", action="store_true")
    view = sub.add_parser("view", help="Start the local gallery and native interactive renderer")
    view.add_argument("--output", "--out", type=Path, required=True)
    view.add_argument("--port", type=int, default=8767)
    view.add_argument("--open", action="store_true")
    a = p.parse_args(argv)
    out = a.output.resolve()
    try:
        if a.command == "preview":
            check(out.is_dir(), f"Export folder missing: {out}")
            print(preview(out))
            return 0
        if a.command == "view":
            from kineticworld.export.local_preview import serve

            return serve(out, a.port, open_browser=a.open)
        if a.command == "reframe":
            require_tools()
            check(out.is_dir(), f"Export folder missing: {out}")
            names = a.scene or [
                f.name
                for f in sorted(out.iterdir())
                if not f.name.startswith(".") and (f / "export_manifest.json").is_file()
            ]
            check(names, "No completed export folders")
            failures = []
            for name in dict.fromkeys(names):
                try:
                    check(slug(name) == name, "Invalid scene name")
                    reframe_one(out / name, force=a.force)
                except Exception as exc:
                    failures.append(name)
                    print(f"FAIL {name}: {exc}", file=sys.stderr)
            preview(out)
            return int(bool(failures))
        check(
            640 <= a.width <= 7680 and a.width % 32 == 0,
            "Width must be 640–7680 and a multiple of 32",
        )
        check(a.frames >= 0, "Frames must be zero or positive")
        check(a.fps is None or math.isfinite(a.fps) and 0.1 <= a.fps <= 120, "Invalid output FPS")
        require_tools()
        if a.command == "capture":
            # Do not rerun on an existing named result (explicit new name or use existing).
            n = slug(a.name or a.log_path.name)
            check(
                not (out / n).exists(),
                f"Capture result already exists: {out/n}; use existing or a new name",
            )
            sources = [native_capture(a.config, a.log_path, out, n)]
        elif a.command == "existing":
            sources = [Capture(a.name or a.run.name, a.run, a.world).checked()]
        else:
            sources = discover(a.data)
        check(len({c.name for c in sources}) == len(sources), "Duplicate capture names")
        for c in sources:
            check(
                not out.is_relative_to(c.run) and not out.is_relative_to(c.world),
                "Export directory overlaps original capture",
            )
        out.mkdir(parents=True, exist_ok=True)
        failures = []
        for c in sources:
            try:
                output_one(c, out, a.width, a.frames, a.fps, a.storage, a.raw_only)
            except Exception as e:
                failures.append({"capture": c.name, "error": f"{type(e).__name__}: {e}"})
                print(f"FAIL {c.name}: {e}", file=sys.stderr, flush=True)
            finally:
                preview(out)
        dump(
            out / "export_status.json",
            {
                "requested": [c.name for c in sources],
                "failed": failures,
                "all_complete": not failures,
            },
        )
        print("PREVIEW:", out / "index.html", flush=True)
        return 1 if failures else 0
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
