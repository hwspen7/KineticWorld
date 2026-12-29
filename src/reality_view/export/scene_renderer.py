"""Native offline scene rendering. RGB arrays are RGB, metric world poses are camera-to-world.
The native backend uses Reality View's real splat renderer. NumPy is explicitly a point-preview backend.
Historical displays use recorded frames/checkpoints, never a reveal of the final map.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

MODES = (
    "multi_camera",
    "fly_through",
    "world_orbit",
    "aerial",
    "novel_view",
    "bullet_time",
    "point_cloud",
    "progressive",
    "height_map",
    "depth",
    "bev",
    "decomposition",
    "trajectories",
    "replay_4d",
    "ground_truth",
    "quality_comparison",
)
CAMERAS = (
    "ring_front_left",
    "ring_side_left",
    "ring_front_right",
    "ring_side_right",
    "ring_rear_left",
    "ring_front_center",
    "ring_rear_right",
)
LANCZOS = Image.Resampling.LANCZOS


class EvidenceError(RuntimeError):
    """Required input evidence is missing or inconsistent."""


@dataclass(eq=False)
class Cloud:
    xyz: np.ndarray
    rgb: np.ndarray
    radius: np.ndarray

    def __post_init__(self):
        self.xyz = np.asarray(self.xyz, dtype=np.float32)
        self.rgb = np.asarray(self.rgb, dtype=np.uint8)
        self.radius = np.asarray(self.radius, dtype=np.float32).reshape(-1)
        if self.xyz.shape != (len(self.radius), 3) or self.rgb.shape != self.xyz.shape:
            raise EvidenceError("inconsistent cloud arrays")
        if (
            not np.isfinite(self.xyz).all()
            or not np.isfinite(self.radius).all()
            or (self.radius < 0).any()
        ):
            raise EvidenceError("invalid geometry")

    def __len__(self):
        return len(self.xyz)


EMPTY = Cloud(np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0))


def cloud_from(z):
    return Cloud(z["xyz"], z["rgb"], z["radius"])


def join(parts):
    parts = [p for p in parts if len(p)]
    if not parts:
        return EMPTY
    if len(parts) == 1:
        return parts[0]
    return Cloud(
        *(np.concatenate([getattr(p, k) for p in parts]) for k in ("xyz", "rgb", "radius"))
    )


@dataclass(frozen=True)
class Tick:
    idx: int
    ns: int
    pose: np.ndarray
    path: Path


class World:
    def __init__(self, root, tracks=None):
        self.root = Path(root).resolve()
        self.ticks = []
        for p in sorted((self.root / "ticks").glob("*.npz")):
            if not p.stem.isdigit():
                continue
            with np.load(p, allow_pickle=False) as z:
                pose = np.asarray(z["T_we"], np.float64)
                ns = int(z["tick_ts_ns"]) if "tick_ts_ns" in z else round(float(z["t"]) * 1e9)
                if "t_ref" in z and float(z["t_ref"]) > ns / 1e9 + 1e-6:
                    raise EvidenceError(f"future scene timestamp: {p}")
            if (
                pose.shape != (4, 4)
                or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3)
            ):
                raise EvidenceError(f"invalid ego transform: {p}")
            self.ticks.append(Tick(int(p.stem), ns, pose, p))
        self.ticks.sort(key=lambda t: t.idx)
        if not self.ticks or any(b.ns <= a.ns for a, b in zip(self.ticks, self.ticks[1:])):
            raise EvidenceError("missing or non-monotonic world/ticks records")
        self.by_idx = {t.idx: t for t in self.ticks}
        self.snapshot_paths = {
            int(p.stem): p for p in (self.root / "static").glob("*.npz") if p.stem.isdigit()
        }
        # Select real nonempty, recorded snapshots; initial empty bootstrap frames are not visual evidence.
        self.snapshot_ids = []
        for i in sorted(self.snapshot_paths):
            with np.load(self.snapshot_paths[i], allow_pickle=False) as z:
                if len(z["xyz"]):
                    self.snapshot_ids.append(i)
        if not self.snapshot_ids:
            raise EvidenceError(
                "no nonempty recorded static checkpoints; recapture with --save_world"
            )
        self.valid_ticks = [t for t in self.ticks if t.idx >= self.snapshot_ids[0]]
        if not self.valid_ticks:
            raise EvidenceError("no ticks with a preceding static checkpoint")
        self.track_file = Path(tracks) if tracks else None
        self._reader = None
        self._tracks = None
        self._final = None
        self._bounds = None
        self._committed = None
        self._committed_ns = None
        self.route = np.stack([t.pose[:3, 3] for t in self.valid_ticks])

    @lru_cache(maxsize=2)
    def snapshot(self, idx):
        with np.load(self.snapshot_paths[idx], allow_pickle=False) as z:
            return cloud_from(z)

    def static_at(self, tick):
        i = int(np.searchsorted(self.snapshot_ids, tick.idx, side="right")) - 1
        if i < 0:
            raise EvidenceError("requested frame precedes recorded static map")
        k = self.snapshot_ids[i]
        return self.snapshot(k), k

    @lru_cache(maxsize=2)
    def movers(self, idx):
        with np.load(self.by_idx[idx].path, allow_pickle=False) as z:
            return cloud_from(z)

    def final(self):
        if self._final is None:
            if (self.root / "manifest.json").is_file():
                from reality_view.mapping.spatial.persistence import (
                    PersistentWorldStore,
                    ChunkMetadata,
                )
                from reality_view.mapping.spatial.coords import local_to_world_np

                store = PersistentWorldStore(self.root)
                parts = []
                for md in store.read_manifest()["chunks"].values():
                    m = ChunkMetadata.from_dict(md)
                    if m.n_points:
                        p = store.read_chunk(m.key, expected_sha256=m.sha256)
                        parts.append(
                            Cloud(
                                local_to_world_np(
                                    p.local_xyz,
                                    np.asarray(m.origin, np.float64),
                                    out_dtype=np.float32,
                                ),
                                p.rgb,
                                p.radius,
                            )
                        )
                self._final = join(parts)
            else:
                p = self.root / "world_map.npz"
                if not p.exists():
                    raise EvidenceError("missing verified manifest or world_map.npz")
                with np.load(p, allow_pickle=False) as z:
                    self._final = cloud_from(z)
            if not len(self._final):
                raise EvidenceError("final world is empty")
        return self._final

    def bounds(self):
        if self._bounds is None:
            xyz = self.final().xyz
            self._bounds = (xyz.min(0).astype(float), xyz.max(0).astype(float))
        return self._bounds

    def reader(self):
        if self._reader is None:
            if not (self.root / "dynamic" / "index.json").is_file():
                raise EvidenceError("Dynamic index absent; capture a spatial dynamic world")
            from reality_view.reconstruction.dynamic.persistence import DynamicWorldReader

            self._reader = DynamicWorldReader(self.root, verify_checksums=True)
        return self._reader

    def committed_times(self):
        r = self.reader()
        if not r.supports_causal_historical_scene:
            raise EvidenceError("causal committed history unavailable")
        times = sorted(int(x["ts_ns"]) for x in r.index_body["static_history"]["snapshots"])
        if len(times) < 2:
            raise EvidenceError("not enough retained committed checkpoints")
        return times

    def committed_at(self, ns):
        # Use the reader's public historical reconstruction contract, never its final map at an earlier timestamp.
        if self._committed_ns != ns:
            scene = self.reader().reconstruct_scene_at(ns, mode="causal_recorded")
            self._committed = join([Cloud(*p) for p in scene["static_parts"]])
            if not len(self._committed):
                raise EvidenceError(f"empty causal committed checkpoint {ns}")
            self._committed_ns = ns
        return self._committed

    def tracks(self, output):
        if self._tracks is None:
            p = self.track_file
            if p is None:
                p = Path(output) / "trajectories_source.json"
                self.reader().export_trajectories_json(p)
            doc = json.loads(p.read_text(encoding="utf-8"))
            self._tracks = {}
            for oid, value in doc["objects"].items():
                rows = sorted(value["samples"], key=lambda s: int(s["ref_ts_ns"]))
                for s in rows:
                    if int(s["obs_ts_ns"]) > int(s["ref_ts_ns"]):
                        raise EvidenceError("trajectory contains observation after reference")
                    if not np.isfinite(np.asarray(s["pos"], float)).all() or len(s["pos"]) != 3:
                        raise EvidenceError("invalid recorded trajectory position")
                self._tracks[str(oid)] = rows
            if not any(self._tracks.values()):
                raise EvidenceError("no recorded object trajectories")
        return self._tracks


def fov(w, h, deg=75.0):
    f = w / (2 * math.tan(math.radians(deg) / 2))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = map(lambda x: np.asarray(x, np.float64), (eye, target, up))
    z = target - eye
    if np.linalg.norm(z) < 1e-8:
        raise EvidenceError("degenerate camera")
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(z, [1, 0, 0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = eye
    return T


def chase(tick, angle=0, distance=12, height=6):
    p, R = tick.pose[:3, 3], tick.pose[:3, :3]
    vec = R @ np.array([-distance * math.cos(angle), distance * math.sin(angle), height])
    target = p + R @ np.array([7.0, 0.0, 0.0])
    return look_at(p + vec, target)


def map_camera(world, fraction, aerial=False):
    # Fixed retrospective camera framing; geometry still comes from the historical checkpoint.
    lo, hi = world.bounds()
    center = (lo + hi) / 2
    extent = max(12.0, float(np.linalg.norm((hi - lo)[:2])))
    a = 2 * np.pi * fraction
    if aerial:
        # Vertical overhead view, with smoothly rotating image orientation.
        return look_at(
            center + [0, 0, extent * 1.10 + float(hi[2] - lo[2])],
            center,
            up=[math.cos(a), math.sin(a), 0],
        )
    r = max(22.0, extent * 0.78)
    return look_at(center + [r * math.cos(a), r * math.sin(a), extent * 0.50 + 8], center)


def project(xyz, T, K):
    p = (np.asarray(xyz, dtype=np.float64) - T[:3, 3]) @ T[:3, :3]
    z = p[:, 2]
    safe = np.where(z > 0.05, z, 1.0)
    uv = np.stack((K[0, 0] * p[:, 0] / safe + K[0, 2], K[1, 1] * p[:, 1] / safe + K[1, 2]), 1)
    return uv, z


def point_raster(parts, T, K, w, h):
    """True z-buffered projected point centers; no synthetic fill, no Gaussian quality claim."""
    rgb = np.full((h * w, 3), (16, 22, 30), np.uint8)
    depth = np.full(h * w, np.inf, np.float32)
    for c in parts:
        if not len(c):
            continue
        # Chunk independently to bound temporary projection memory.
        for start in range(0, len(c), 1_000_000):
            xyz = c.xyz[start : start + 1_000_000]
            uv, z = project(xyz, T, K)
            good = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            if not good.any():
                continue
            xy = uv[good].astype(np.int64)
            pix = xy[:, 1] * w + xy[:, 0]
            zz = z[good]
            col = c.rgb[start : start + len(xyz)][good]
            order = np.lexsort((zz, pix))
            unique = np.r_[True, pix[order][1:] != pix[order][:-1]]
            ix = order[unique]
            p = pix[ix]
            keep = zz[ix] < depth[p]
            depth[p[keep]] = zz[ix][keep]
            rgb[p[keep]] = col[ix][keep]
    return rgb.reshape(h, w, 3), depth.reshape(h, w)


class Renderer:
    def __init__(self, backend):
        self.backend = backend
        self.cache = []
        if backend == "native":
            import torch
            from reality_view.runtime.system.device import pick_device

            self.torch, self.device = torch, pick_device()
            if self.device.type != "cuda":
                raise EvidenceError(
                    "native showcase requires CUDA; use --backend points for CPU preview"
                )
            from reality_view.native import cuda_kernels

            if not cuda_kernels.available(self.device):
                raise EvidenceError(
                    "native CUDA splat extension unavailable; repair CUDA build or explicitly choose points"
                )
            print(f"Native CUDA splatting: {torch.cuda.get_device_name(self.device)}", flush=True)
        elif backend != "points":
            raise ValueError(backend)

    def _part(self, c):
        from types import SimpleNamespace

        for old, p in self.cache:
            if old is c:
                return p
        t = self.torch
        p = SimpleNamespace(
            xyz=t.as_tensor(c.xyz, device=self.device),
            rgb=t.as_tensor(c.rgb, device=self.device).float() / 255,
            radius=t.as_tensor(c.radius, device=self.device),
        )
        self.cache.append((c, p))
        if len(self.cache) > 2:
            self.cache.pop(0)
        return p

    def render(self, parts, T, w, h, K=None, diagnostic=False, ground=None):
        K = fov(w, h) if K is None else K
        if self.backend == "points":
            return point_raster(parts, T, K, w, h)
        from reality_view.rendering.gaussian.raster_metal import render_parts

        t = self.torch
        with t.inference_mode():
            p = [self._part(c) for c in parts if len(c)]
            if not p:
                return np.full((h, w, 3), (16, 22, 30), np.uint8), np.full(
                    (h, w), np.inf, np.float32
                )
            kt = t.tensor(K, device=self.device, dtype=t.float32)
            cw = t.tensor(np.linalg.inv(T), device=self.device, dtype=t.float32)
            out = render_parts(
                p,
                kt,
                cw,
                w,
                h,
                max_radius_px=max(3, round(8 * w / 1280)),
                fill_holes=0 if diagnostic else 2,
                near=0.1,
                count_visible=False,
            )
            if diagnostic:
                bg = t.tensor([0.06, 0.085, 0.12], device=self.device)
                img = out.rgb * out.alpha[..., None] + bg * (1 - out.alpha[..., None])
            else:
                from reality_view.rendering.composition.background import background

                bg = background(kt, T, float(ground if ground is not None else T[2, 3] - 6), h, w)
                img = out.rgb * out.alpha[..., None] + bg * (1 - out.alpha[..., None])
            depth = out.depth.detach().cpu().numpy().copy()
            depth[out.alpha.detach().cpu().numpy() < 0.01] = np.inf
            return (img.clamp(0, 1) * 255).byte().cpu().numpy(), depth


@lru_cache(maxsize=32)
def font(size, bold=False):
    names = ("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def image(arr):
    return Image.fromarray(np.asarray(arr, dtype=np.uint8), "RGB")


def cover(im, w, h):
    return ImageOps.fit(im, (w, h), method=LANCZOS)


def label(im, text, x, y, scale=1, black=False, bold=False):
    size = max(11, round(im.width * 0.014 * scale))
    d = ImageDraw.Draw(im)
    d.text(
        (int(x), int(y)), text, font=font(size, bold), fill=(0, 0, 0) if black else (237, 242, 247)
    )


def title(im, head, sub=""):
    # Diagnostic labels only; no title bar covers the actual 3D rendering.
    d = ImageDraw.Draw(im)
    fs = max(13, round(im.width * 0.016))
    d.text(
        (12, 10),
        head,
        font=font(fs, True),
        fill=(255, 255, 255),
        stroke_width=1,
        stroke_fill=(8, 12, 17),
    )
    if sub:
        d.text(
            (12, 14 + fs),
            sub,
            font=font(max(10, round(fs * 0.69))),
            fill=(255, 255, 255),
            stroke_width=1,
            stroke_fill=(8, 12, 17),
        )
    return im


def palette(values, lo, hi):
    q = np.clip((np.asarray(values) - lo) / max(1e-6, hi - lo), 0, 1)
    anchors = np.array(
        [[35, 50, 135], [25, 160, 205], [38, 203, 140], [251, 207, 70], [228, 58, 51]], float
    )
    x = q * 4
    i = np.minimum(x.astype(int), 3)
    a = (x - i)[..., None]
    return ((1 - a) * anchors[i] + a * anchors[i + 1]).astype(np.uint8)


def depth_image(d, far):
    ok = np.isfinite(d) & (d > 0)
    out = np.full((*d.shape, 3), (15, 20, 28), np.uint8)
    out[ok] = palette(np.log1p(d[ok]), 0, np.log1p(far))
    return image(out)


def normal_image(depth, K):
    h, w = depth.shape
    result = np.full((h, w, 3), (15, 20, 28), np.uint8)
    # Derive local camera-space normals via cross products of metric back-projected neighboring pixels.
    for start in range(1, h - 1, 128):
        stop = min(h - 1, start + 128)
        mid = depth[start:stop, 1:-1]
        l = depth[start:stop, :-2]
        r = depth[start:stop, 2:]
        u = depth[start - 1 : stop - 1, 1:-1]
        d = depth[start + 1 : stop + 1, 1:-1]
        valid = (
            np.isfinite(mid)
            & np.isfinite(l)
            & np.isfinite(r)
            & np.isfinite(u)
            & np.isfinite(d)
            & (mid > 0)
        )
        valid &= np.abs(np.where(valid, l, 0) - np.where(valid, r, 0)) < np.maximum(
            0.2, np.where(valid, mid, 0) * 0.05
        )
        valid &= np.abs(np.where(valid, u, 0) - np.where(valid, d, 0)) < np.maximum(
            0.2, np.where(valid, mid, 0) * 0.05
        )
        y, x = np.nonzero(valid)
        if not len(x):
            continue
        xx = x + 1
        yy = y + start

        def xyz(px, py):
            z = depth[py, px]
            return np.stack([(px - K[0, 2]) * z / K[0, 0], (py - K[1, 2]) * z / K[1, 1], z], 1)

        n = np.cross(xyz(xx + 1, yy) - xyz(xx - 1, yy), xyz(xx, yy + 1) - xyz(xx, yy - 1))
        nn = np.linalg.norm(n, axis=1)
        good = nn > 1e-9
        result[yy[good], xx[good]] = np.clip(
            (n[good] / nn[good, None] * 0.5 + 0.5) * 255, 0, 255
        ).astype(np.uint8)
    return image(result)


class Images:
    def __init__(self, root):
        if root is None:
            raise EvidenceError("multi-camera mode requires --log AV2_LOG")
        self.root = Path(root)
        self.ts = {}
        for c in CAMERAS:
            directory = self.root / "sensors" / "cameras" / c
            self.ts[c] = sorted(int(p.stem) for p in directory.glob("*.jpg") if p.stem.isdigit())
            if not self.ts[c]:
                raise EvidenceError(f"camera missing: {directory}")

    def anchor(self, ns):
        # Saved legacy timestamps are floating seconds; recover exact AV2 anchor within rounding error.
        ts = self.ts["ring_front_center"]
        k = int(np.searchsorted(ts, ns))
        candidates = ts[max(0, k - 1) : min(len(ts), k + 1)]
        nearest = min(candidates, key=lambda t: abs(t - ns))
        return nearest if abs(nearest - ns) <= 128 else ns

    def at(self, c, ns):
        ts = self.ts[c]
        k = int(np.searchsorted(ts, ns, side="right")) - 1
        if k < 0 or ns - ts[k] > 55_000_000:
            return None, None
        with Image.open(self.root / "sensors" / "cameras" / c / f"{ts[k]}.jpg") as im:
            return im.convert("RGB"), ts[k]


def u_layout(main, cameras, tick, static_n, dyn_n, w, h, t0):
    """Approved independent U tiles, pure black typography, native output size."""
    c = Image.new("RGB", (w, h), (70, 75, 78))
    x = w // 6
    y = h * 2 // 3
    ym = y // 2
    cells = [
        (0, 0, x, ym),
        (0, ym, x, y - ym),
        (w - x, 0, x, ym),
        (w - x, ym, x, y - ym),
        (0, y, w // 3, h - y),
        (w // 3, y, w // 3, h - y),
        (2 * (w // 3), y, w - 2 * (w // 3), h - y),
    ]
    c.paste(cover(main, w - 2 * x, y), (x, 0))
    valid = {}
    for cam, (cx, cy, cw, ch) in zip(CAMERAS, cells):
        im, ts = cameras.at(cam, cameras.anchor(tick.ns))
        valid[cam] = ts
        if im is not None:
            c.paste(cover(im, cw, ch), (cx, cy))
        label(
            c,
            cam.removeprefix("ring_").replace("_", " ").upper()
            + (" / NO SIGNAL" if im is None else ""),
            cx + max(5, w // 140),
            cy + max(4, w // 180),
            0.67,
            True,
            True,
        )
    label(c, "KINETIC WORLD", x + w // 80, h // 45, 1.25, True, True)
    info = f"{(tick.ns-t0)/1e9:.2f}s  |  {static_n/1e6:.2f}M STATIC  |  {dyn_n/1e6:.2f}M DYNAMIC"
    fs = max(10, round(w * 0.014 * 0.64))
    d = ImageDraw.Draw(c)
    d.text((w - x - w // 80, h // 40), info, font=font(fs, True), fill=(0, 0, 0), anchor="rt")
    return c, valid


def panel(images, names, w, h):
    c = Image.new("RGB", (w, h), (18, 23, 30))
    n = len(images)
    for i, (im, name) in enumerate(zip(images, names)):
        x = i * w // n
        xx = (i + 1) * w // n
        cw = xx - x
        tile = ImageOps.contain(im, (cw, h), LANCZOS)
        c.paste(tile, (x + (cw - tile.width) // 2, (h - tile.height) // 2))
        label(c, name, x + 8, 12, 0.72, False, True)
    return c


def ortho(parts, center, w, h, extent):
    # Orthographic BEV, highest surface wins (equivalent to vertical z-buffer).
    out = np.full((h * w, 3), (16, 23, 31), np.uint8)
    heights = np.full(h * w, -np.inf, np.float32)
    scale = min(w, h) / extent
    for c in parts:
        for begin in range(0, len(c), 1_000_000):
            xyz = c.xyz[begin : begin + 1_000_000]
            px = (xyz[:, 0] - center[0]) * scale + w / 2
            py = -(xyz[:, 1] - center[1]) * scale + h / 2
            m = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if not m.any():
                continue
            pix = py[m].astype(int) * w + px[m].astype(int)
            z = xyz[m, 2]
            col = c.rgb[begin : begin + len(xyz)][m]
            order = np.lexsort((-z, pix))
            o = order[np.r_[True, pix[order][1:] != pix[order][:-1]]]
            ids = pix[o]
            keep = z[o] > heights[ids]
            heights[ids[keep]] = z[o][keep]
            out[ids[keep]] = col[o][keep]
    return image(out.reshape(h, w, 3)), scale


def perspective_tracks(im, depth, tracks, ns, T, K):
    """World-space measured positions projected onto the current virtual camera.
    Line samples behind recorded geometry are hidden. No prediction or future samples.
    """
    d = ImageDraw.Draw(im)
    visible = 0

    def sample(p):
        uv, z = project(np.asarray([p]), T, K)
        x, y = uv[0]
        if z[0] <= 0.1 or x < 0 or y < 0 or x >= im.width or y >= im.height:
            return None
        if z[0] > depth[int(y), int(x)] + 1.5:
            return None
        return (float(x), float(y))

    for oid, rows in tracks.items():
        measured = [
            s
            for s in rows
            if s.get("state_kind") == "MEASURED"
            and ns - 4_000_000_000 <= int(s["ref_ts_ns"]) <= ns
            and int(s["obs_ts_ns"]) <= ns
        ]
        if not measured:
            continue
        col = tuple(map(int, palette(np.array([sum(map(ord, str(oid))) % 97]), 0, 97)[0]))
        points = [np.asarray(s["pos"], float) + [0, 0, 0.8] for s in measured]
        any_visible = False
        for j in range(1, len(points)):
            if int(measured[j]["ref_ts_ns"]) - int(measured[j - 1]["ref_ts_ns"]) > 500_000_000:
                continue
            last = None
            for f in np.linspace(
                0, 1, max(2, min(80, int(np.linalg.norm(points[j] - points[j - 1]) / 0.2) + 2))
            ):
                cur = sample(points[j - 1] * (1 - f) + points[j] * f)
                if cur is not None and last is not None:
                    d.line([last, cur], fill=col, width=max(2, im.width // 450))
                    any_visible = True
                last = cur
        p = sample(points[-1])
        if p is not None:
            x, y = p
            r = max(3, im.width // 200)
            d.ellipse((x - r, y - r, x + r, y + r), outline=col, width=2)
            d.text((x + r, y - r), str(oid), font=font(max(10, im.width // 110)), fill=col)
            any_visible = True
        visible += int(any_visible)
    return visible


@dataclass
class Pair:
    prefix: Path
    meta: dict
    target: Path
    render: Path


def read_pairs(root):
    if not root:
        raise EvidenceError("ground_truth requires --pairs from a real held-out run")
    result = []
    for m in sorted(Path(root).glob("*.json")):
        if not m.stem.isdigit():
            continue
        j = json.loads(m.read_text(encoding="utf-8"))
        cam = j.get("cam")
        hold = str(j.get("hold_out", "")).split(",")
        # No shifted/lifted render rewarping, no reference camera leaking into input.
        if (
            cam not in [x.strip() for x in hold]
            or not cam
            or j.get("shift", 0) != 0
            or j.get("lift", 0) != 0
        ):
            raise EvidenceError(f"not a strict held-out pair: {m}")
        if np.asarray(j.get("K")).shape != (3, 3) or np.asarray(j.get("T_wc")).shape != (4, 4):
            raise EvidenceError(f"missing calibrated evidence: {m}")
        pre = m.with_suffix("")
        target = Path(str(pre) + "_target.jpg")
        render = Path(str(pre) + "_render.jpg")
        if not target.exists() or not render.exists():
            raise EvidenceError(f"missing pair image {m}")
        result.append(Pair(pre, j, target, render))
    if not result:
        raise EvidenceError("no held-out pairs found")
    if len({(p.meta.get("log"), p.meta.get("cam")) for p in result}) != 1:
        raise EvidenceError("mixed pair sources")
    return result


def evenly(items, n):
    if not items:
        raise EvidenceError("empty source")
    return [
        items[min(len(items) - 1, round(i * (len(items) - 1) / max(n - 1, 1)))] for i in range(n)
    ]


class Video:
    """Atomic H.264 finalization; ffmpeg software encoder avoids Modal NVENC failure."""

    def __init__(self, path, w, h, fps):
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.stem + ".partial.mp4")
        self.w, self.h = w, h
        self.count = 0
        if shutil.which("ffmpeg"):
            self.cv = None
            self.proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{w}x{h}",
                    "-framerate",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.tmp),
                ],
                stdin=subprocess.PIPE,
            )
        else:
            import cv2

            self.proc = None
            self.cv = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not self.cv.isOpened():
                raise EvidenceError("no working video encoder; install ffmpeg")

    def write(self, im):
        arr = np.asarray(im.convert("RGB"), np.uint8)
        if arr.shape != (self.h, self.w, 3):
            raise EvidenceError("video frame size mismatch")
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(arr).tobytes())
        else:
            self.cv.write(np.ascontiguousarray(arr[..., ::-1]))
        self.count += 1

    def close(self, success):
        rc = 0
        if self.proc:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                rc = self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                rc = -1
        else:
            self.cv.release()
        if success and rc == 0 and self.count and self.tmp.exists() and self.tmp.stat().st_size:
            os.replace(self.tmp, self.path)
        else:
            self.tmp.unlink(missing_ok=True)
            if success:
                raise EvidenceError("video encoding failed or empty")


def verify_video(path, w, h, count):
    if shutil.which("ffprobe"):
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,nb_read_frames",
                "-of",
                "json",
                str(path),
            ]
        )
        s = json.loads(raw)["streams"][0]
        actual = (int(s["width"]), int(s["height"]), int(s["nb_read_frames"]))
    else:
        import cv2

        c = cv2.VideoCapture(str(path))
        valid = 0
        actual = (0, 0, 0)
        while True:
            ok, fr = c.read()
            if not ok:
                break
            valid += 1
            actual = (fr.shape[1], fr.shape[0], valid)
        c.release()
    if actual != (w, h, count):
        raise EvidenceError(f"decoded output {actual} != {(w,h,count)}")
    return {"width": w, "height": h, "decoded_frames": count}


class ShowcaseRenderer:
    def __init__(self, a):
        self.a = a
        self.w, self.h = a.width, a.width * 9 // 16
        self.world = World(a.world, a.tracks)
        self.r = Renderer(a.backend)
        self.cam = None
        self.out = Path(a.output)
        self.out.mkdir(parents=True, exist_ok=False)
        self.valid = self.world.valid_ticks
        self.center = (self.world.route[0] + self.world.route[-1]) / 2
        self.span = max(40.0, float(np.linalg.norm(np.ptp(self.world.route[:, :2], axis=0))) * 1.35)
        self._height_bounds = None
        self.quality_worlds = None

    def size(self):
        return self.w, self.h

    def render(self, parts, T, w=None, h=None, diag=False, ground=None):
        w = w or self.w
        h = h or self.h
        rgb, depth = self.r.render(parts, T, w, h, diagnostic=diag, ground=ground)
        return image(rgb), depth

    def frames(self, mode):
        a, W, H = self.a, self.w, self.h
        world = self.world
        N = a.frames or len(self.valid)
        seq = evenly(self.valid, N)
        if mode == "ground_truth":
            pairs = read_pairs(a.pairs)
            if a.log and Path(str(pairs[0].meta["log"])).name != Path(a.log).name:
                raise EvidenceError("held-out pairs belong to a different AV2 log")
            for p in evenly(pairs, N):
                with Image.open(p.target) as x, Image.open(p.render) as y:
                    x = x.convert("RGB")
                    y = y.convert("RGB")
                if x.size != y.size:
                    raise EvidenceError("held-out render/target pixel shape differs")
                ar = np.asarray(x, float)
                br = np.asarray(y, float)
                mse = float(np.mean((ar - br) ** 2))
                psnr = 99.0 if mse == 0 else 10 * math.log10(255**2 / mse)
                yield panel([x, y], ["HELD-OUT CAMERA", "RECONSTRUCTION"], W, H), {
                    "tick": int(p.meta["tick"]),
                    "camera": p.meta["cam"],
                    "ts_ns": int(p.meta["ts_ns"]),
                    "psnr_db": psnr,
                    "source": str(p.prefix),
                    "target_feedback": False,
                    "reconstruction_stage": "pre_refine",
                }
            return
        if mode == "progressive":
            if a.history == "committed":
                ids = world.committed_times()
                cap = world.reader().historical_capability()
                for ns in evenly(ids, N):
                    c = world.committed_at(ns)
                    im, _ = self.render([c], map_camera(world, 0.14), diag=False)
                    yield title(
                        im, "PROGRESSIVE RECONSTRUCTION", f"Committed history | {len(c):,} points"
                    ), {
                        "ts_ns": ns,
                        "static_points": len(c),
                        "history_scope": "committed_chunks",
                        "history_truncated": cap["history_truncated"],
                    }
            else:
                ids = [i for i in world.snapshot_ids if i in world.by_idx]
                if len(ids) < 2:
                    raise EvidenceError("progressive requires >=2 actual static checkpoints")
                for idx in evenly(ids, N):
                    c = world.snapshot(idx)
                    ts = world.by_idx[idx].ns
                    im, _ = self.render([c], map_camera(world, 0.14), ground=self.center[2] - 0.33)
                    yield title(
                        im,
                        "PROGRESSIVE RECONSTRUCTION",
                        f"Recorded active map | tick {idx} | {len(c):,} points",
                    ), {
                        "tick": idx,
                        "ts_ns": ts,
                        "static_points": len(c),
                        "history_scope": "recorded_active_static",
                    }
            return
        if mode == "multi_camera":
            self.cam = self.cam or Images(a.log)
        # Bullet time freezes the same recorded tick and same geometry arrays for every camera pose.
        freeze = self.valid[len(self.valid) // 2]
        if a.freeze_tick is not None:
            if a.freeze_tick not in world.by_idx or a.freeze_tick < world.snapshot_ids[0]:
                raise EvidenceError("freeze tick unavailable after bootstrap")
            freeze = world.by_idx[a.freeze_tick]
        if mode == "bullet_time":
            seq = [freeze] * N
        if mode == "height_map":
            final = world.final()
            z = final.xyz[:, 2]
            lo, hi = float(z.min()), float(z.max())
            col = np.empty_like(final.rgb)
            for j in range(0, len(z), 500_000):
                col[j : j + 500_000] = palette(z[j : j + 500_000], lo, hi)
            height_cloud = Cloud(final.xyz, col, final.radius)
        if mode in ("trajectories", "decomposition"):
            tracks = world.tracks(self.out)
        if mode == "quality_comparison" and a.quality_worlds:
            self.quality_worlds = [World(p) for p in a.quality_worlds]
        for i, tick in enumerate(seq):
            f = i / max(1, N - 1)
            s, k = world.static_at(tick)
            d = world.movers(tick.idx)
            parts = [s, d]
            T = chase(tick)
            g = float(tick.pose[2, 3] - 0.33)
            meta = {
                "tick": tick.idx,
                "ts_ns": tick.ns,
                "static_checkpoint": k,
                "static_points": len(s),
                "dynamic_including_ego_points": len(d),
                "geometry_source": "recorded_static_and_tick_movers",
            }
            if mode == "multi_camera":
                mw = W - 2 * (W // 6)
                mh = H * 2 // 3
                main, _ = self.render(parts, T, mw, mh, ground=g)
                im, cam_ts = u_layout(main, self.cam, tick, len(s), len(d), W, H, self.valid[0].ns)
                meta["camera_timestamps_ns"] = cam_ts
            elif mode == "fly_through":
                # Low forward flight along actual route; end rises to world-scale view.
                final = world.final()
                p = tick.pose[:3, 3]
                forward = tick.pose[:3, 0]
                climb = max(0.0, (f - 0.72) / 0.28)
                T = look_at(p - forward * 3 + [0, 0, 5 + climb * 38], p + forward * 22 + [0, 0, 1])
                im, _ = self.render([final], T, ground=g)
                meta["geometry_source"] = "retrospective_final_static"
            elif mode in ("world_orbit", "aerial"):
                T = map_camera(world, f, aerial=(mode == "aerial"))
                im, _ = self.render([world.final()], T, ground=self.center[2] - 0.33)
                meta["geometry_source"] = "retrospective_final_static"
            elif mode == "novel_view":
                T = chase(
                    tick,
                    angle=(-0.8 + 1.6 * f),
                    distance=10 + 6 * math.sin(math.pi * f),
                    height=4 + 3 * f,
                )
                im, _ = self.render(parts, T, ground=g)
            elif mode == "bullet_time":
                T = chase(tick, angle=2 * math.pi * f, distance=15, height=7)
                im, _ = self.render(parts, T, ground=g)
                im = title(im, "BULLET TIME", f"Frozen source tick {tick.idx}")
                meta["frozen"] = True
            elif mode == "point_cloud":
                T = map_camera(world, f)
                rgb, _ = point_raster([world.final()], T, fov(W, H), W, H)
                im = title(
                    image(rgb),
                    "GAUSSIAN CENTERS",
                    "Observed/reconstructed points | no image repair",
                )
                meta["geometry_source"] = "retrospective_final_static_centers"
            elif mode == "height_map":
                T = map_camera(world, f)
                im, _ = self.render([height_cloud], T, diag=True)
                im = title(im, "HEIGHT MAP", f"World Z range {lo:.1f} to {hi:.1f} m | blue to red")
                meta.update(
                    geometry_source="retrospective_final_static", height_min_m=lo, height_max_m=hi
                )
            elif mode == "depth":
                rgb, z = self.render(parts, T, diag=True)
                normal = normal_image(z, fov(W, H))
                im = panel(
                    [rgb, depth_image(z, a.depth_far), normal],
                    ["RGB", "METRIC DEPTH (m)", "DEPTH-DERIVED NORMALS"],
                    W,
                    H,
                )
                meta["finite_depth_pixels"] = int(np.isfinite(z).sum())
                meta["depth_range_m"] = [0, a.depth_far]
            elif mode == "bev":
                center = tick.pose[:3, 3]
                im, scale = ortho(parts, center, W, H, a.bev_extent)
                dr = ImageDraw.Draw(im)
                rr = max(3, W // 200)
                dr.ellipse(
                    (W // 2 - rr, H // 2 - rr, W // 2 + rr, H // 2 + rr),
                    outline=(255, 240, 120),
                    width=2,
                )
                dr.line((15, H - 20, 15 + 10 * scale, H - 20), fill=(255, 255, 255), width=2)
                label(im, "10 m", 15, H - 45, 0.65)
                im = title(im, "BIRD'S-EYE VIEW", f"{a.bev_extent:g} m orthographic scale")
            elif mode == "trajectories":
                T = chase(tick, angle=0.45, distance=20, height=15)
                im, z = self.render(parts, T, ground=g)
                meta["visible_tracks"] = perspective_tracks(im, z, tracks, tick.ns, T, fov(W, H))
                im = title(
                    im, "3D OBJECT TRAJECTORIES", "Measured history | projected from world XYZ"
                )
            elif mode == "decomposition":
                # Exact same camera, no target feedback, and dynamic layer includes persisted ego points.
                composed, z = self.render([s, d], T, W, H, diag=True)
                stat, _ = self.render([s], T, W, H, diag=True)
                dyn, dz = self.render([d], T, W, H, diag=True)
                motion = Image.new("RGB", (W, H), (16, 22, 30))
                visible = perspective_tracks(motion, z, tracks, tick.ns, T, fov(W, H))
                mask = image(
                    np.repeat((np.isfinite(dz) * 230).astype(np.uint8)[..., None], 3, axis=2)
                )
                im = Image.new("RGB", (W, H), (18, 23, 30))
                im.paste(
                    panel(
                        [composed, stat, dyn], ["COMPOSED", "STATIC", "DYNAMIC + EGO"], W, H // 2
                    ),
                    (0, 0),
                )
                im.paste(
                    panel(
                        [depth_image(z, a.depth_far), motion, mask],
                        ["METRIC DEPTH", "MEASURED MOTION TRAILS", "DYNAMIC + EGO MASK"],
                        W,
                        H - H // 2,
                    ),
                    (0, H // 2),
                )
                meta["visible_motion_tracks"] = visible
                meta["dynamic_mask_pixels"] = int(np.isfinite(dz).sum())
            elif mode == "replay_4d":
                T = chase(
                    tick,
                    angle=0.85 * math.sin(2 * math.pi * f),
                    height=6 + 2 * math.sin(math.pi * f),
                )
                im, _ = self.render(parts, T, ground=g)
                im = title(
                    im,
                    "4D WORLD REPLAY",
                    f"Recorded tick {tick.idx} | {(tick.ns-self.valid[0].ns)/1e9:.2f}s",
                )
                meta["replay_mode"] = "recorded_tick_movers_with_preceding_static_checkpoint"
            elif mode == "quality_comparison":
                ims = []
                crops = []
                names = []
                for qi, qw in enumerate(a.quality_widths):
                    qh = qw * 9 // 16
                    qparts = parts
                    if self.quality_worlds:
                        src = self.quality_worlds[qi]
                        if tick.idx not in src.by_idx:
                            raise EvidenceError("quality-world source missing matching tick")
                        qt = src.by_idx[tick.idx]
                        if abs(qt.ns - tick.ns) > 128 or not np.allclose(
                            qt.pose, tick.pose, atol=1e-4
                        ):
                            raise EvidenceError("quality-world timestamp/pose mismatch")
                        qs, _ = src.static_at(qt)
                        qparts = [qs, src.movers(qt.idx)]
                    m, _ = self.render(qparts, T, qw, qh, ground=g)
                    ims.append(m)
                    # Compare identical relative region, preserving genuine raster resolution.
                    crops.append(
                        m.crop((int(qw * 0.38), int(qh * 0.35), int(qw * 0.62), int(qh * 0.70)))
                    )
                    names.append(
                        f"{qw} x {qh}"
                        if not self.quality_worlds
                        else f"{a.quality_labels[qi]} | {qw} x {qh}"
                    )
                im = Image.new("RGB", (W, H), (18, 23, 30))
                top = panel(ims, names, W, H * 2 // 3)
                bot = panel(crops, ["SAME REGION"] * 3, W, H - H * 2 // 3)
                im.paste(top, (0, 0))
                im.paste(bot, (0, H * 2 // 3))
                meta["render_sizes"] = [[int(q), int(q * 9 // 16)] for q in a.quality_widths]
                meta["comparison"] = (
                    "same saved geometry and pose; actual raster resolution, not engine-profile speed"
                )
                if self.quality_worlds:
                    meta["comparison"] = (
                        "aligned independent captured worlds, same camera pose; not end-to-end engine metrics"
                    )
                    meta["quality_worlds"] = [str(q.root) for q in self.quality_worlds]
                    meta["quality_labels"] = a.quality_labels
            else:
                raise ValueError(mode)
            meta["camera_to_world"] = T.tolist()
            yield im, meta

    def run(self, modes):
        results = {}
        for mode in modes:
            print(f"[render] {mode}", flush=True)
            target = self.out / mode
            target.mkdir()
            writer = None
            rows = []
            try:
                for i, (im, meta) in enumerate(self.frames(mode)):
                    if im.size != (self.w, self.h):
                        raise EvidenceError("unexpected output dimensions")
                    if i == 0:
                        writer = Video(target / "demo.mp4", self.w, self.h, self.a.fps)
                        im.save(target / "first.png")
                    if i == max(0, (self.a.frames or len(self.valid)) // 2):
                        im.save(target / "middle.png")
                    meta["pixel_stddev"] = round(float(np.asarray(im)[::8, ::8].std()), 3)
                    writer.write(im)
                    rows.append(meta)
                    if i % 20 == 0:
                        print(f"  frame {i+1}", flush=True)
                if not rows:
                    raise EvidenceError("mode produced no frames")
                if not any(x["pixel_stddev"] > 3.0 for x in rows):
                    raise EvidenceError("uniform output; no visual signal")
                writer.close(True)
                writer = None
                verified = verify_video(target / "demo.mp4", self.w, self.h, len(rows))
                (target / "frames.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
                results[mode] = {"status": "OUTPUT_VERIFIED", "backend": self.a.backend, **verified}
                if mode == "trajectories" and not any(x.get("visible_tracks", 0) > 0 for x in rows):
                    raise EvidenceError("no recorded tracks visible in selected frames")
                if mode == "depth" and not any(x.get("finite_depth_pixels", 0) > 0 for x in rows):
                    raise EvidenceError("all output depth pixels invalid")
                if mode in ("bullet_time", "replay_4d", "decomposition") and not any(
                    x.get("dynamic_including_ego_points", 0) > 0 for x in rows
                ):
                    raise EvidenceError("dynamic layer empty")
                if mode == "multi_camera" and not all(
                    any(x["camera_timestamps_ns"].get(c) is not None for x in rows) for c in CAMERAS
                ):
                    raise EvidenceError("one or more camera streams absent throughout output")
            except Exception as exc:
                if writer:
                    try:
                        writer.close(False)
                    except Exception:
                        pass
                results[mode] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
                print("  FAIL:", results[mode]["error"], flush=True)
            finally:
                (self.out / "summary.json").write_text(
                    json.dumps(
                        {
                            "backend": self.a.backend,
                            "world": str(self.world.root),
                            "requested": list(modes),
                            "verified_outputs": sum(
                                v["status"] == "OUTPUT_VERIFIED" for v in results.values()
                            ),
                            "acceptance_pass": False,
                            "results": results,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        return 0 if all(v["status"] == "OUTPUT_VERIFIED" for v in results.values()) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--log", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--tracks", type=Path)
    p.add_argument("--preset", nargs="+", default=["all"], choices=["all", *MODES])
    p.add_argument("--resolution", choices=["720p", "1080p", "1440p", "4k"], default="1080p")
    p.add_argument("--width", type=int, help="explicit 16:9 width, multiple of 32")
    p.add_argument("--fps", type=float, default=20)
    p.add_argument("--frames", type=int)
    p.add_argument("--backend", choices=["native", "points"], default="native")
    p.add_argument("--history", choices=["active", "committed"], default="active")
    p.add_argument("--freeze-tick", type=int)
    p.add_argument("--depth-far", type=float, default=120)
    p.add_argument("--bev-extent", type=float, default=100)
    p.add_argument("--quality-widths", nargs=3, type=int, default=[1280, 2560, 3840])
    p.add_argument(
        "--quality-worlds",
        nargs=3,
        type=Path,
        help="optional 3 independent captured worlds at identical timestamps/poses",
    )
    p.add_argument("--quality-labels", nargs=3, default=["PERFORMANCE", "BALANCED", "QUALITY"])
    a = p.parse_args(argv)
    a.width = a.width or {"720p": 1280, "1080p": 1920, "1440p": 2560, "4k": 3840}[a.resolution]
    if a.width < 64 or a.width % 32 or any(q < 64 or q % 32 for q in a.quality_widths):
        p.error("widths must be multiples of 32 >=64 (even 16:9 output)")
    if not a.quality_worlds and a.quality_widths != sorted(set(a.quality_widths)):
        p.error(
            "three strictly increasing quality widths required for same-world resolution comparison"
        )
    if (
        (a.frames is not None and a.frames < 2)
        or not math.isfinite(a.fps)
        or a.fps <= 0
        or a.depth_far <= 0
        or a.bev_extent <= 0
    ):
        p.error("invalid frames/fps/range")
    modes = MODES if "all" in a.preset else tuple(dict.fromkeys(a.preset))
    return ShowcaseRenderer(a).run(modes)
