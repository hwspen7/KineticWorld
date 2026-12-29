"""runtime reliability-09 adaptive runtime mode separation, hysteresis, output integrity, and Wave-10/12 CUDA kernel parity tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kineticworld.runtime.pipeline.adaptive import (
    AdaptiveConfig,
    AdaptiveLevel,
    AdaptiveRuntimeController,
    RuntimeControlMode,
)
from kineticworld.runtime.pipeline.lifecycle import RuntimeLifecycle
from kineticworld.runtime.pipeline.scheduler import DeadlineGeometryScheduler
from kineticworld.runtime.pipeline.scheduler import SchedulerConfig
from kineticworld.runtime.pipeline.telemetry import RuntimeTelemetry
from kineticworld.runtime.pipeline.versioning import SceneVersionManager


def test_quality_preserving_mode_never_degrades_or_throttles_refine():
    ctrl = AdaptiveRuntimeController(
        AdaptiveConfig.from_cfg(
            {
                "geometry_hz": 6.0,
                "adaptive_runtime": False,
                "max_geo_age_ms": 350.0,
            }
        )
    )
    assert ctrl.mode == RuntimeControlMode.QUALITY_PRESERVING
    for i in range(12):
        hz = ctrl.observe_tick(
            tick_ms=900.0,
            geo_age_ms=800.0,
            queue_util=1.0,
            timeouts=i,
            rejections=i,
            warmup_done=True,
            now_s=float(i),
        )
        assert hz == pytest.approx(6.0)
        assert ctrl.allow_refine(i, has_scene=True) is True
    assert ctrl.allow_refine(0, has_scene=False) is False
    s = ctrl.summary()
    assert s["mode"] == "quality_preserving"
    assert s["degrade_transitions"] == 0
    assert s["recover_transitions"] == 0


def test_realtime_adaptive_hysteresis_and_scheduler_integration():
    ctrl = AdaptiveRuntimeController(
        AdaptiveConfig.from_cfg(
            {
                "runtime_mode": "realtime_adaptive",
                "geometry_hz": 6.0,
                "adaptive_min_geometry_hz": 2.0,
                "adaptive_target_tick_ms": 150.0,
                "max_geo_age_ms": 300.0,
                "adaptive_escalate_ticks": 3,
                "adaptive_recover_ticks": 4,
                "adaptive_cooldown_s": 0.2,
            }
        )
    )
    assert ctrl.mode == RuntimeControlMode.REALTIME_ADAPTIVE
    # Brief 2-tick spike followed by healthy tick must NOT escalate due to escalate_ticks=3
    ctrl.observe_tick(
        tick_ms=400.0,
        geo_age_ms=400.0,
        queue_util=1.0,
        timeouts=0,
        rejections=0,
        warmup_done=True,
        now_s=1.0,
    )
    ctrl.observe_tick(
        tick_ms=400.0,
        geo_age_ms=400.0,
        queue_util=1.0,
        timeouts=0,
        rejections=0,
        warmup_done=True,
        now_s=1.1,
    )
    assert ctrl.summary()["level_final"] == AdaptiveLevel.NORMAL.value
    ctrl.observe_tick(
        tick_ms=80.0,
        geo_age_ms=100.0,
        queue_util=0.0,
        timeouts=0,
        rejections=0,
        warmup_done=True,
        now_s=1.5,
    )
    assert ctrl.summary()["level_final"] == AdaptiveLevel.NORMAL.value

    # 3 consecutive overloaded ticks trigger PRESSURE
    for ts in (2.0, 2.3, 2.6):
        ctrl.observe_tick(
            tick_ms=400.0,
            geo_age_ms=400.0,
            queue_util=1.0,
            timeouts=0,
            rejections=0,
            warmup_done=True,
            now_s=ts,
        )
    assert ctrl.summary()["level_final"] == AdaptiveLevel.PRESSURE.value
    assert ctrl.effective_geometry_hz < 6.0

    # Further sustained overload transitions to CONSERVATIVE
    for ts in (3.0, 3.3, 3.6):
        ctrl.observe_tick(
            tick_ms=500.0,
            geo_age_ms=500.0,
            queue_util=1.0,
            timeouts=1,
            rejections=0,
            warmup_done=True,
            now_s=ts,
        )
    assert ctrl.summary()["level_final"] == AdaptiveLevel.CONSERVATIVE.value
    assert ctrl.allow_refine(1, has_scene=True) is False
    assert ctrl.allow_refine(2, has_scene=True) is True

    # Sustained recovery steps back PRESSURE -> NORMAL
    for ts in (4.0, 4.3, 4.6, 4.9):
        ctrl.observe_tick(
            tick_ms=80.0,
            geo_age_ms=100.0,
            queue_util=0.0,
            timeouts=1,
            rejections=0,
            warmup_done=True,
            now_s=ts,
        )
    assert ctrl.summary()["level_final"] == AdaptiveLevel.PRESSURE.value
    for ts in (5.3, 5.6, 5.9, 6.2):
        ctrl.observe_tick(
            tick_ms=80.0,
            geo_age_ms=100.0,
            queue_util=0.0,
            timeouts=1,
            rejections=0,
            warmup_done=True,
            now_s=ts,
        )
    s = ctrl.summary()
    assert s["level_final"] == AdaptiveLevel.NORMAL.value
    assert s["effective_geometry_hz"] == pytest.approx(6.0)
    assert s["degrade_transitions"] == 2
    assert s["recover_transitions"] == 2


def test_valid_rendered_fps_excludes_black_and_empty_frames():
    tel = RuntimeTelemetry(requested_geo_hz=6.0, policy="realtime_bounded")
    # 3 empty / black frames, 2 valid frames
    tel.record_frame(
        None,
        0.0,
        False,
        0.05,
        succeeded=True,
        frame_valid=False,
        empty_scene=True,
        black_frame=True,
    )
    tel.record_frame(
        None,
        0.0,
        False,
        0.05,
        succeeded=True,
        frame_valid=False,
        empty_scene=True,
        black_frame=False,
    )
    tel.record_frame(
        100.0,
        100.0,
        False,
        0.05,
        succeeded=True,
        frame_valid=False,
        empty_scene=False,
        black_frame=True,
    )
    tel.record_frame(
        100.0,
        100.0,
        False,
        0.25,
        succeeded=True,
        frame_valid=True,
        empty_scene=False,
        black_frame=False,
    )
    tel.record_frame(
        120.0,
        120.0,
        False,
        0.25,
        succeeded=True,
        frame_valid=True,
        empty_scene=False,
        black_frame=False,
    )

    snap = tel.snapshot_dict(
        torch.device("cpu"),
        [0.05, 0.05, 0.05, 0.25, 0.25],
        version_stats={},
        lifecycle_stats={"state_final": "STOPPED"},
    )
    assert snap["counts"]["rendered_frames"] == 5
    assert snap["counts"]["valid_rendered_frames"] == 2
    assert snap["counts"]["invalid_empty_frames"] == 2
    assert snap["counts"]["invalid_black_frames"] == 2
    # Mean valid tick_dt is 0.25s -> 4.0 valid FPS (even though achieved includes 0.05s empty ticks = 7.69 FPS)
    assert snap["rates_hz"]["valid_rendered_fps"] == pytest.approx(4.0, rel=1e-2)
    assert snap["rates_hz"]["achieved_render_fps"] > snap["rates_hz"]["valid_rendered_fps"]


def test_p7_new_cuda_kernels_parity_vs_pytorch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from kineticworld.rendering.composition.fill import contact_shadows
    from kineticworld.reconstruction.gaussian.oracle import LidarOracleSource
    from kineticworld.reconstruction.gaussian.oracle_boxes import Boxes
    from kineticworld.mapping.stream_map import Gaussians
    from kineticworld.mapping.stream_map import StreamingGaussianMap

    dev = torch.device("cuda")
    torch.manual_seed(7)

    # 1. contact_shadows parity
    H, W = 360, 640
    depth = torch.where(
        torch.rand(H, W, device=dev) > 0.2,
        torch.rand(H, W, device=dev) * 30 + 2,
        torch.full((H, W), float("inf"), device=dev),
    )
    K = torch.tensor([[400.0, 0.0, 320.0], [0.0, 400.0, 180.0], [0.0, 0.0, 1.0]], device=dev)
    T_wc = torch.eye(4, device=dev)
    T_wc[2, 3] = 1.8
    boxes_d = {
        "c": torch.tensor([[10.0, 0.0, 0.7], [15.0, -3.0, 0.75]], device=dev),
        "R": torch.eye(3, device=dev).unsqueeze(0).expand(2, 3, 3).contiguous(),
        "half": torch.tensor([[2.2, 1.0, 0.7], [2.4, 1.0, 0.75]], device=dev),
    }
    os.environ["RV_NO_CUDA_KERNELS"] = "1"
    cs_ref = contact_shadows(depth, K, T_wc, 0.0, boxes_d)
    os.environ["RV_NO_CUDA_KERNELS"] = "0"
    cs_cu = contact_shadows(depth, K, T_wc, 0.0, boxes_d)
    assert (cs_ref - cs_cu).abs().max().item() < 1e-5

    # 2. densify 4-pass parity
    src = LidarOracleSource(None, dev, stride=2)
    D = torch.where(
        torch.rand(4, 96, 128, device=dev) > 0.85,
        torch.rand(4, 96, 128, device=dev) * 30 + 1,
        torch.full((4, 96, 128), 1e6, device=dev),
    )
    rz = torch.randn(4, 96, 128, device=dev) * 0.25
    rxy = torch.ones(4, 96, 128, device=dev) * 0.9
    ch = torch.full((4,), 1.6, device=dev)
    sky = torch.zeros(4, 96, 128, dtype=torch.bool, device=dev)
    os.environ["RV_NO_CUDA_KERNELS"] = "1"
    dn_ref = src._densify(D.clone(), rz, rxy, ch, sky)
    os.environ["RV_NO_CUDA_KERNELS"] = "0"
    dn_cu = src._densify(D.clone(), rz, rxy, ch, sky)
    assert (dn_ref - dn_cu).abs().max().item() < 1e-4

    # 3. label_zones + carve_free_space + sky_vote parity
    bx = Boxes(
        ["v0", "v1"],
        torch.tensor([False, False], device=dev),
        torch.tensor([[8.0, 1.0, 0.8], [14.0, -2.0, 0.9]], device=dev),
        torch.eye(3, device=dev).unsqueeze(0).expand(2, 3, 3).contiguous(),
        torch.tensor([[2.2, 1.0, 0.8], [2.4, 1.1, 0.9]], device=dev),
        torch.tensor([[5.0, 0.0, 0.0], [-2.0, 1.0, 0.0]], device=dev),
        10.0,
        torch.zeros(2, device=dev),
    )
    pts = torch.randn(10000, 3, device=dev) * 20.0
    t_abs = torch.full((10000,), 10.1, dtype=torch.float64, device=dev)
    os.environ["RV_NO_CUDA_KERNELS"] = "1"
    b1, sh1, so1 = bx.label_zones(pts, t_abs, body_margin=0.15, shadow_margin=0.7, soft_margin=1.5)
    os.environ["RV_NO_CUDA_KERNELS"] = "0"
    b2, sh2, so2 = bx.label_zones(pts, t_abs, body_margin=0.15, shadow_margin=0.7, soft_margin=1.5)
    assert torch.equal(b1, b2) and torch.equal(sh1, sh2) and torch.equal(so1, so2)

    m1 = StreamingGaussianMap(dev, voxel_m=0.1, fuse_min_obs=1, min_show=1)
    m2 = StreamingGaussianMap(dev, voxel_m=0.1, fuse_min_obs=1, min_show=1)
    g = Gaussians(
        torch.randn(20000, 3, device=dev) * 20.0,
        torch.rand(20000, 3, device=dev),
        torch.full((20000,), 0.1, device=dev),
    )
    m1.insert_static(g, 1.0)
    m2.insert_static(Gaussians(g.xyz.clone(), g.rgb.clone(), g.radius.clone()), 1.0)
    T_cw = torch.eye(4, device=dev).unsqueeze(0).repeat(4, 1, 1)
    K4 = K.unsqueeze(0).repeat(4, 1, 1)
    views = {
        "D": torch.rand(4, 180, 320, device=dev) * 35.0 + 2.0,
        "T_cw": T_cw,
        "K": K4,
        "sky": torch.rand(4, 180, 320, device=dev) > 0.75,
    }
    os.environ["RV_NO_CUDA_KERNELS"] = "1"
    c1 = m1.carve_free_space(views, confirm=1)
    s1 = m1.sky_vote(views, min_looks=1)
    os.environ["RV_NO_CUDA_KERNELS"] = "0"
    c2 = m2.carve_free_space(views, confirm=1)
    s2 = m2.sky_vote(views, min_looks=1)
    assert abs(c1 - c2) <= 1 and abs(s1 - s2) <= 1
