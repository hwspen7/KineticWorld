"""Recording resolution contracts; no AV2 log or GPU needed for these tests."""

from types import SimpleNamespace
import logging
import cv2
import numpy as np
import pytest

from reality_view.rendering.viewers.live_view import compose, recording_size
from reality_view.runtime.pipeline import recorder


def test_recording_size_policy():
    assert recording_size({}) == (1920, 1080)
    assert recording_size({"render_w": 1280, "render_h": 720}) == (1920, 1080)
    assert recording_size({"render_w": 2560, "render_h": 1440}) == (2560, 1440)
    assert recording_size({"render_w": 3840, "render_h": 2160}) == (3840, 2160)
    assert recording_size({"render_w": 3840, "render_h": 2160, "record_wh": [1920, 1080]}) == (
        1920,
        1080,
    )
    with pytest.raises(ValueError):
        recording_size({"render_w": 1280, "render_h": 720, "record_wh": [3840, 2160]})
    with pytest.raises(ValueError):
        recording_size({"record_wh": [3840, 1080]})


def fixture():
    cameras = [
        "ring_front_left",
        "ring_side_left",
        "ring_front_right",
        "ring_side_right",
        "ring_rear_left",
        "ring_front_center",
        "ring_rear_right",
    ]
    fs = SimpleNamespace(
        images={
            name: np.full((180, 320, 3), (40 + i, 80 + i, 120 + i), np.uint8)
            for i, name in enumerate(cameras)
        },
        tick_idx=1,
        tick_ts_ns=1000000000,
        dropped_before=0,
    )
    hud = dict(
        t=1.0,
        geometry="test",
        num_ticks=40,
        fps=20,
        target_hz=20,
        dropped=0,
        n_static=100,
        n_dynamic=20,
        stages={},
    )
    return fs, hud


@pytest.mark.parametrize("size", [(1920, 1080), (2560, 1440), (3840, 2160)])
@pytest.mark.parametrize("layout", ["u_shape", "grid", "demo", "cinema"])
def test_all_composites_use_recording_canvas(size, layout):
    w, h = size
    fs, hud = fixture()
    main = np.full((360, 640, 3), (33, 52, 100), np.uint8)
    buf = np.empty((h, w, 3), np.uint8)
    buf[:] = (199, 3, 241)
    frame = compose(fs, main, hud, layout, out_canvas=buf)
    assert frame is buf
    assert frame.shape == (h, w, 3)
    assert tuple(frame[h // 3, w // 2]) == (33, 52, 100)
    # No uninitialized / uncovered strips at layout boundaries.
    assert not np.any(np.all(frame == (199, 3, 241), axis=2))


def test_native_4k_u_shape_does_not_resize_a_1080p_composite():
    fs, hud = fixture()
    row = np.repeat((np.arange(3840) // 3 % 2).astype(np.uint8) * 255, 3)
    main = np.tile(row.reshape(1, 3840, 3), (2160, 1, 1))
    full = compose(fs, main, hud, "u_shape", out_canvas=np.empty((2160, 3840, 3), np.uint8))
    low = compose(fs, main, hud, "u_shape")
    direct = cv2.resize(main, (2560, 1440), interpolation=cv2.INTER_LINEAR)
    upscale = cv2.resize(low, (3840, 2160), interpolation=cv2.INTER_LINEAR)
    central = full[:1440, 640:3200]
    assert np.array_equal(central[200:300, 300:600], direct[200:300, 300:600])
    assert not np.array_equal(full[200:300, 940:1240], upscale[200:300, 940:1240])
    # The full 4K tile has seven independently composed camera views.
    for (x, y), i in zip(
        [
            (200, 300),
            (200, 1000),
            (3500, 300),
            (3500, 1000),
            (600, 1800),
            (1800, 1800),
            (3100, 1800),
        ],
        range(7),
    ):
        assert tuple(full[y, x]) == (120 + i, 80 + i, 40 + i)


def test_recorder_encoder_and_buffer_match_4k(tmp_path, monkeypatch):
    seen = {}

    class Writer:
        codec = "test"

        def __init__(self, path, fps, size):
            seen["size"] = size

        def write(self, frame):
            seen["frame_shape"] = frame.shape

        def release(self):
            pass

    monkeypatch.setattr(recorder, "VideoWriter", Writer)
    h = SimpleNamespace(tick_rate_hz=20, speed=1.0)
    prof = SimpleNamespace(add=lambda *a: None)
    cfg = dict(render_w=3840, render_h=2160, layout="u_shape")
    rec = recorder.FrameRecorder(tmp_path, cfg, h, True, False, prof, logging.getLogger(__name__))
    fs, hud = fixture()
    try:
        frame = rec._compose_and_write(fs, np.zeros((2160, 3840, 3), np.uint8), hud, 0)
        assert frame.shape == (2160, 3840, 3)
        assert all(buf.shape == frame.shape for buf in rec._canvas_pair)
        rec.encoding.result(timeout=10)
    finally:
        rec.close()
    assert seen == {"size": (3840, 2160), "frame_shape": (2160, 3840, 3)}
