"""Resolution-aware live composite: KineticWorld (chase cam) + the 7 input cameras + HUD.

+-----------------------------+-------------+
|                             | front_left  |
|   KineticWorld 1440x810     | front_center|
|                             | front_right |
+------+------+------+--------+-------------+
| sideL| rearL| rearR| sideR  |    HUD      |
+------+------+------+--------+-------------+
"""

from __future__ import annotations

import cv2
import numpy as np

from kineticworld.data.harness import FrameSet
from kineticworld.rendering.viewers.grid_viewer import ACCENT, GREY, WARN, WHITE, _fit, _text

MAIN_W, MAIN_H = 1440, 810
SIDE_W, CELL_H = 480, 270
BOTTOM = ["ring_side_left", "ring_rear_left", "ring_rear_right", "ring_side_right"]
RIGHT = ["ring_front_left", "ring_front_center", "ring_front_right"]
# Tesla HW4 (6 cameras): same places in the layout
TESLA_RIGHT = ["left_pillar", "front", "right_pillar"]
TESLA_BOTTOM = ["left_repeater", "back", None, "right_repeater"]
# PandaSet (6 cameras)
PANDA_RIGHT = ["front_left_camera", "front_camera", "front_right_camera"]
PANDA_BOTTOM = ["left_camera", "back_camera", None, "right_camera"]


RECORDING_SIZES = ((1920, 1080), (2560, 1440), (3840, 2160))


def recording_size(cfg: dict) -> tuple[int, int]:
    """Keep legacy 1080p for smaller renders; automatically retain 1440p/4K."""
    explicit = cfg.get("record_wh")
    if explicit is not None:
        if not isinstance(explicit, (tuple, list)) or len(explicit) != 2:
            raise ValueError("record_wh must be [width, height]")
        size = tuple(explicit)
        if size not in RECORDING_SIZES or not all(type(v) is int for v in size):
            raise ValueError("record_wh must be 1920x1080, 2560x1440 or 3840x2160")
        if size != RECORDING_SIZES[0] and (
            int(cfg.get("render_w", 0)) < size[0] or int(cfg.get("render_h", 0)) < size[1]
        ):
            raise ValueError("record_wh above 1080p requires matching native render resolution")
        return size
    w, h = int(cfg.get("render_w", 0)), int(cfg.get("render_h", 0))
    return next(
        (size for size in reversed(RECORDING_SIZES) if w >= size[0] and h >= size[1]),
        RECORDING_SIZES[0],
    )


def _canvas(out_canvas):
    if out_canvas is None:
        return np.zeros((1080, 1920, 3), np.uint8)
    if (
        out_canvas.ndim != 3
        or out_canvas.shape[2] != 3
        or out_canvas.dtype != np.uint8
        or (out_canvas.shape[1], out_canvas.shape[0]) not in RECORDING_SIZES
    ):
        raise ValueError("unsupported recording canvas size or dtype")
    return out_canvas


def _scaled_text(img, text, pos, scale, color, thick, factor):
    _text(
        img,
        text,
        tuple(round(v * factor) for v in pos),
        scale * factor,
        color,
        max(1, round(thick * factor)),
    )


def _cam_cell_into(fs: FrameSet, cam: str, dst: np.ndarray, w: int, h: int, factor=1.0) -> None:
    if cam not in fs.images:
        dst.fill(0)
        _scaled_text(
            dst,
            f"{cam.replace('ring_', '').replace('_camera', '')}: no frame",
            (8, 20),
            0.5,
            WARN,
            1,
            factor,
        )
        return
    img = fs.images[cam]
    step = max(1, min(img.shape[0] // h, img.shape[1] // w))
    sub_src = np.ascontiguousarray(img[::step, ::step])
    ih, iw = sub_src.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    dst.fill(0)
    x, y = (w - nw) // 2, (h - nh) // 2
    sub = cv2.resize(sub_src, (nw, nh), interpolation=cv2.INTER_AREA)
    cv2.cvtColor(sub, cv2.COLOR_RGB2BGR, dst=dst[y : y + nh, x : x + nw])
    _scaled_text(
        dst, cam.replace("ring_", "").replace("_camera", ""), (8, 20), 0.5, ACCENT, 1, factor
    )


def _cam_cell(fs: FrameSet, cam: str, w: int, h: int, factor=1.0) -> np.ndarray:
    c = np.zeros((h, w, 3), np.uint8)
    _cam_cell_into(fs, cam, c, w, h, factor)
    return c


def _compose_u_shape(fs, main_bgr, hud, out_canvas=None):
    canvas = _canvas(out_canvas)
    factor = canvas.shape[1] / 1920

    def px(v):
        return round(v * factor)

    def label(img, text, pos, scale=0.6, thick=1):
        cv2.putText(
            img,
            text,
            tuple(px(v) for v in pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale * factor,
            (0, 0, 0),
            max(2, px(max(2, thick))),
            cv2.LINE_AA,
        )

    def cover(img, w, h):
        ih, iw = img.shape[:2]
        aspect = w / h
        if iw / ih > aspect:
            cw = max(1, int(ih * aspect))
            x = (iw - cw) // 2
            img = img[:, x : x + cw]
        else:
            ch = max(1, int(iw / aspect))
            y = (ih - ch) // 2
            img = img[y : y + ch, :]
        # Directly scale from the actual rendered frame/camera, never via a 1080p canvas.
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    def camera(cam, title, x, y, w, h):
        dst = canvas[px(y) : px(y + h), px(x) : px(x + w)]
        img = fs.images.get(cam)
        if img is None:
            dst.fill(40)
            title += " / NO SIGNAL"
        else:
            dst[:] = cover(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), dst.shape[1], dst.shape[0])
        label(dst, title, (14, 30), 0.70)

    main = canvas[: px(720), px(320) : px(1600)]
    main[:] = cover(main_bgr, main.shape[1], main.shape[0])
    camera("ring_front_left", "FRONT LEFT", 0, 0, 320, 360)
    camera("ring_side_left", "SIDE LEFT", 0, 360, 320, 360)
    camera("ring_front_right", "FRONT RIGHT", 1600, 0, 320, 360)
    camera("ring_side_right", "SIDE RIGHT", 1600, 360, 320, 360)
    camera("ring_rear_left", "REAR LEFT", 0, 720, 640, 360)
    camera("ring_front_center", "FRONT CENTER", 640, 720, 640, 360)
    camera("ring_rear_right", "REAR RIGHT", 1280, 720, 640, 360)
    label(main, "KINETIC WORLD", (24, 46), 1.15, 2)
    status = (
        f"{hud.get('t', 0):.2f}s  |  "
        f"{hud.get('n_static', 0)/1e6:.2f}M STATIC  |  "
        f"{hud.get('n_dynamic', 0)/1e6:.2f}M DYNAMIC"
    )
    tw = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.65 * factor, max(2, px(2)))[0][0]
    cv2.putText(
        main,
        status,
        (main.shape[1] - tw - px(24), px(44)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65 * factor,
        (0, 0, 0),
        max(2, px(2)),
        cv2.LINE_AA,
    )
    return canvas


def compose(
    fs: FrameSet,
    main_bgr: np.ndarray,
    hud: dict,
    layout: str = "grid",
    out_canvas: np.ndarray | None = None,
) -> np.ndarray:
    if layout == "u_shape":
        return _compose_u_shape(fs, main_bgr, hud, out_canvas)
    canvas = _canvas(out_canvas)
    H, W = canvas.shape[:2]
    factor = W / 1920

    def px(v):
        return round(v * factor)

    def text(img, value, pos, scale=0.5, color=WHITE, thick=1):
        _scaled_text(img, value, pos, scale, color, thick, factor)

    if layout == "cinema":
        cv2.resize(main_bgr, (W, H), dst=canvas, interpolation=cv2.INTER_LINEAR)
        front = (
            "ring_front_center"
            if "ring_front_center" in fs.images
            else next(iter(fs.images), "ring_front_center")
        )
        x0, x1, y0, y1 = W - px(294), W - px(24), px(24), px(382)
        _cam_cell_into(fs, front, canvas[y0:y1, x0:x1], x1 - x0, y1 - y0, factor)
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (240, 240, 240), max(1, px(1)))
        text(canvas, "KINETICWORLD", (32, 52), 1.0, WHITE, 2)
        text(canvas, f"t {hud['t']:5.2f}s   {hud['geometry']}", (32, 84), 0.5, GREY)
        return canvas

    mw, mh = px(MAIN_W), px(MAIN_H)
    cv2.resize(main_bgr, (mw, mh), dst=canvas[:mh, :mw], interpolation=cv2.INTER_LINEAR)
    text(canvas, "KINETICWORLD", (24, 44), 0.9, WHITE, 2)
    text(canvas, hud.get("geometry", ""), (24, 74), 0.5, GREY)
    tesla = "front" in fs.images
    right, bottom = (TESLA_RIGHT, TESLA_BOTTOM) if tesla else (RIGHT, BOTTOM)
    if "front_camera" in fs.images:
        right, bottom = PANDA_RIGHT, PANDA_BOTTOM
    if layout == "demo":
        text(
            canvas,
            f"live world model from {len(fs.images)} cameras  |  causal  |  follow camera",
            (24, MAIN_H - 16),
            0.5,
            GREY,
        )
    else:
        text(
            canvas,
            "a/d orbit  w/s height  z/x distance  t top-down  r reset  q quit",
            (24, MAIN_H - 16),
            0.45,
            GREY,
        )
    for i, cam in enumerate(right):
        dst = canvas[px(i * CELL_H) : px((i + 1) * CELL_H), mw:]
        _cam_cell_into(fs, cam, dst, dst.shape[1], dst.shape[0], factor)
    bw = MAIN_W // 4
    for i, cam in enumerate(bottom):
        dst = canvas[mh:, px(i * bw) : px((i + 1) * bw)]
        if cam is not None:
            _cam_cell_into(fs, cam, dst, dst.shape[1], dst.shape[0], factor)
        else:
            dst.fill(0)

    hud_img = canvas[mh:, mw:]
    hud_img.fill(12)
    lines = [
        f"tick {fs.tick_idx:4d}/{hud['num_ticks']}   t {hud['t']:5.2f}s",
        f"rate {hud['fps']:5.1f} Hz (target {hud['target_hz']:.0f})  dropped {hud['dropped']}",
        f"gaussians  static {hud['n_static'] / 1e3:6.0f}k  dyn {hud['n_dynamic'] / 1e3:4.1f}k",
    ] + [f"  {k:<10s}{v:6.1f} ms" for k, v in hud["stages"].items()]
    for i, line in enumerate(lines):
        text(
            hud_img,
            line,
            (12, 24 + 21 * i),
            0.47,
            WARN if "dropped" in line and hud["dropped"] else WHITE,
        )
    return canvas
