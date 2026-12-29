"""CPU-only unit tests for refactored pipeline interfaces, protocols, camera rig, and helpers."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import logging
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from reality_view.rendering.composition.fill import ground_fill
from reality_view.rendering.composition.vehicle_completion import VehicleCompletion
from reality_view.geometry.camera import look_at
from reality_view.geometry.camera import pixel_rays_torch
from reality_view.rendering.refinement.base import Refiner
from reality_view.rendering.refinement.base import blend_observed
from reality_view.runtime.pipeline import (
    AsyncGeoBuffer,
    CameraController,
    FrameContext,
    FrameGeometry,
    GeometryUpdater,
    PostRefiner,
    SceneAddons,
    SceneComposer,
    apply_drone_occlusion,
    drain_pending_geo,
    dump_offline_tick,
    finalize_run,
    save_training_pair,
    step_geo_scheduler,
)
from reality_view.runtime.pipeline.composer import RenderState
from reality_view.runtime.system.profiler import Profiler
from reality_view.reconstruction.gaussian.base import GeometrySource
from reality_view.reconstruction.gaussian.camera_source import CameraOnlySource
from reality_view.reconstruction.gaussian.oracle import LidarOracleSource
from reality_view.reconstruction.gaussian.oracle_boxes import Boxes
from reality_view.reconstruction.gaussian.oracle_ops import BIG
from reality_view.rendering.gaussian.raster_torch import RenderOut
from reality_view.mapping.stream_map import Gaussians
from reality_view.cli import capture as run_live

REPO = Path(__file__).resolve().parents[1]


def test_run_live_parse_args_defaults_and_all_21_flags():
    defaults = run_live.parse_args([])
    assert defaults.config == "configs/reality_view_av2.yaml"
    assert defaults.log_path is None
    assert defaults.speed is None
    assert defaults.headless is False
    assert defaults.no_record is False
    assert defaults.azimuth is None
    assert defaults.sway_deg == 0.0
    assert defaults.sway_period == 12.0
    assert defaults.orbit_dps == 0.0
    assert defaults.name == "live"
    assert defaults.save_world is None
    assert defaults.hold_out is None
    assert defaults.view_cam is None
    assert defaults.pairs is None
    assert defaults.pairs_every == 2
    assert defaults.pairs_shift == 0.0
    assert defaults.pairs_lift == 0.0
    assert defaults.pairs_from == 20
    assert defaults.dump is None
    assert defaults.drone is False
    assert defaults.tour is False
    assert len(vars(defaults)) == 21

    parsed = run_live.parse_args(
        [
            "--config",
            "configs/reality_view_av2_light.yaml",
            "--log_path",
            "/tmp/av2",
            "--speed",
            "1.5",
            "--headless",
            "--no_record",
            "--azimuth",
            "45.0",
            "--sway_deg",
            "15.0",
            "--sway_period",
            "10.0",
            "--orbit_dps",
            "20.0",
            "--name",
            "unit_test",
            "--save_world",
            "/tmp/world",
            "--hold_out",
            "ring_front_left",
            "--view_cam",
            "ring_front_left",
            "--pairs",
            "/tmp/pairs",
            "--pairs_every",
            "3",
            "--pairs_shift",
            "1.5",
            "--pairs_lift",
            "4.0",
            "--pairs_from",
            "10",
            "--dump",
            "/tmp/dump",
            "--drone",
            "--tour",
        ]
    )
    assert parsed.config == "configs/reality_view_av2_light.yaml"
    assert parsed.log_path == "/tmp/av2"
    assert parsed.speed == 1.5
    assert parsed.headless is True
    assert parsed.no_record is True
    assert parsed.azimuth == 45.0
    assert parsed.sway_deg == 15.0
    assert parsed.sway_period == 10.0
    assert parsed.orbit_dps == 20.0
    assert parsed.name == "unit_test"
    assert parsed.save_world == "/tmp/world"
    assert parsed.hold_out == "ring_front_left"
    assert parsed.view_cam == "ring_front_left"
    assert parsed.pairs == "/tmp/pairs"
    assert parsed.pairs_every == 3
    assert parsed.pairs_shift == 1.5
    assert parsed.pairs_lift == 4.0
    assert parsed.pairs_from == 10
    assert parsed.dump == "/tmp/dump"
    assert parsed.drone is True
    assert parsed.tour is True


def test_geometry_source_protocol_consistency():
    # Runtime check on a real lightweight source that requires no weights on disk
    cam_src = CameraOnlySource(torch.device("cpu"), fusion=None)
    assert isinstance(cam_src, GeometrySource)

    sources = [
        (
            "reality_view.reconstruction.gaussian.oracle",
            "LidarOracleSource",
            "src/reality_view/reconstruction/gaussian/oracle.py",
        ),
        (
            "reality_view.reconstruction.gaussian.da3_source",
            "DA3Source",
            "src/reality_view/reconstruction/gaussian/da3_source.py",
        ),
        (
            "reality_view.reconstruction.gaussian.mapanything_source",
            "MapAnythingSource",
            "src/reality_view/reconstruction/gaussian/mapanything_source.py",
        ),
        (
            "reality_view.reconstruction.gaussian.camera_source",
            "CameraOnlySource",
            "src/reality_view/reconstruction/gaussian/camera_source.py",
        ),
        (
            "reality_view.experimental.learned_source",
            "LearnedGeometrySource",
            "src/reality_view/experimental/learned_source.py",
        ),
    ]
    required_attrs = {"stride", "max_range", "shadow_margin", "last_views", "started_moving"}

    for mod_name, cls_name, rel_path in sources:
        cls = getattr(importlib.import_module(mod_name), cls_name)
        assert isinstance(getattr(cls, "name", None), str) and cls.name
        sig = inspect.signature(cls.update)
        assert list(sig.parameters)[:2] == ["self", "fs"], f"{cls_name}.update mismatch: {sig}"

        # Static AST verification of attributes assigned on `self` in __init__ (avoids weight downloads)
        tree = ast.parse((REPO / rel_path).read_text(encoding="utf-8"))
        cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        init_node = next(
            n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        assigned = set()

        def _collect_targets(tgt):
            if (
                isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "self"
            ):
                assigned.add(tgt.attr)
            elif isinstance(tgt, (ast.Tuple, ast.List)):
                for elt in tgt.elts:
                    _collect_targets(elt)

        for node in ast.walk(init_node):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    _collect_targets(tgt)
            elif isinstance(node, ast.AnnAssign):
                _collect_targets(node.target)
        missing = required_attrs - assigned
        assert not missing, f"{cls_name} missing GeometrySource attrs in __init__: {missing}"


def test_refiner_protocol_consistency():
    class _DummyRefiner:
        def __call__(
            self,
            img: torch.Tensor,
            observed: torch.Tensor | None = None,
            feather: int = 9,
            ref: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return img

    assert isinstance(_DummyRefiner(), Refiner)

    refiners = [
        ("reality_view.rendering.refinement.difix_refiner", "DifixRefiner"),
        ("reality_view.experimental.rv_fixer", "RVFixer"),
        ("reality_view.rendering.refinement.rv_fix", "RVFixRefiner"),
        ("reality_view.experimental.rv_repair", "RVRepairRefiner"),
        ("reality_view.experimental.diffusion_refine", "DiffusionRefiner"),
    ]
    for mod_name, cls_name in refiners:
        cls = getattr(importlib.import_module(mod_name), cls_name)
        sig = inspect.signature(cls.__call__)
        params = list(sig.parameters.values())
        assert [p.name for p in params] == [
            "self",
            "img",
            "observed",
            "feather",
            "ref",
        ], f"{cls_name}.__call__: {sig}"
        assert params[2].default is None, f"{cls_name}.__call__ observed must default to None"
        assert params[3].default == 9, f"{cls_name}.__call__ feather must default to 9"
        assert params[4].default is None, f"{cls_name}.__call__ ref must default to None"


def test_camera_controller_views_and_k_shape():
    dev = torch.device("cpu")
    cfg = {"render_w": 320, "render_h": 180, "hfov_deg": 75.0}
    T_we = np.eye(4, dtype=np.float64)
    g_xyz = torch.tensor([[5.0, 0.0, 1.0], [10.0, 2.0, 1.5]], dtype=torch.float32)

    # Default orbit + fixed azimuth
    args = run_live.parse_args(["--azimuth", "35.0"])
    ctrl = CameraController(args, cfg, dev)
    assert ctrl.K_t.shape == (3, 3)
    assert ctrl.K_t.dtype == torch.float32
    assert ctrl.cam.azimuth_deg == 35.0

    T_ego_cam, vs, vy0 = ctrl.compute_view(
        None, False, T_we, g_xyz, tt=1.0, duration_s=10.0, tick_rate_hz=20.0
    )
    assert T_ego_cam.shape == (4, 4)
    assert np.all(np.isfinite(T_ego_cam))
    assert np.allclose(T_ego_cam[3], [0.0, 0.0, 0.0, 1.0])
    assert vs is None and vy0 is None

    # Presets: sway, tour, orbit_dps, drone
    for cli in (
        ["--sway_deg", "20.0"],
        ["--tour"],
        ["--orbit_dps", "30.0"],
        ["--drone"],
    ):
        c = CameraController(run_live.parse_args(cli), cfg, dev)
        for tt in (0.5, 4.0, 8.0):
            T_ec, _, _ = c.compute_view(
                None, False, T_we, g_xyz, tt=tt, duration_s=10.0, tick_rate_hz=20.0
            )
            assert T_ec.shape == (4, 4)
            assert np.all(np.isfinite(T_ec))
            assert np.allclose(T_ec[:3, :3].T @ T_ec[:3, :3], np.eye(3), atol=1e-5)

    # Held-out real camera view updates K_t and T_ego_cam_real
    fs_full = SimpleNamespace(
        images={"cam0": np.zeros((240, 400, 3), dtype=np.uint8)},
        K={"cam0": np.array([[200.0, 0.0, 200.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])},
        T_world_ego_at_image={"cam0": np.eye(4)},
        T_ego_cam={"cam0": np.eye(4)},
    )
    ctrl_v = CameraController(run_live.parse_args(["--view_cam", "cam0"]), cfg, dev)
    T_ec, vs, vy0 = ctrl_v.compute_view(
        fs_full, True, T_we, g_xyz, tt=0.0, duration_s=10.0, tick_rate_hz=20.0
    )
    assert ctrl_v.K_t.shape == (3, 3)
    assert ctrl_v.T_ego_cam_real is not None
    assert vs == 320 / 400
    assert isinstance(vy0, int)
    assert np.allclose(T_ec, np.eye(4))


def test_pixel_rays_torch_center_offsets():
    K = torch.tensor([[100.0, 0.0, 50.0], [0.0, 200.0, 40.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    r0 = pixel_rays_torch(4, 6, K, center_offset=0.0)
    r5 = pixel_rays_torch(4, 6, K, center_offset=0.5)

    assert r0.shape == (4, 6, 3)
    assert r5.shape == (4, 6, 3)
    assert torch.allclose(r0[..., 2], torch.ones(4, 6))
    assert torch.allclose(r5[..., 2], torch.ones(4, 6))
    assert torch.allclose(r0[0, 0], torch.tensor([-0.5, -0.2, 1.0]))
    assert torch.allclose(r5[0, 0], torch.tensor([-0.495, -0.1975, 1.0]))
    diff = r5 - r0
    assert torch.allclose(diff[..., 0], torch.full((4, 6), 0.5 / 100.0))
    assert torch.allclose(diff[..., 1], torch.full((4, 6), 0.5 / 200.0))
    assert torch.allclose(diff[..., 2], torch.zeros(4, 6))


def test_blend_observed_none_and_masked():
    img = torch.zeros(24, 24, 3)
    out = torch.ones(24, 24, 3)

    res_none = blend_observed(img, out, observed=None)
    assert torch.equal(res_none, out)

    obs = torch.zeros(24, 24)
    obs[6:18, 6:18] = 1.0
    res = blend_observed(img, out, observed=obs, feather=5)
    assert res.shape == (24, 24, 3)
    # Deep inside the observed region keeps `img` (0.0); far outside keeps `out` (1.0)
    assert torch.allclose(res[10:14, 10:14], torch.zeros(4, 4, 3))
    assert torch.allclose(res[0:2, 0:2], torch.ones(2, 2, 3))
    # Seam pixels are strictly between 0 and 1
    assert torch.all((res >= 0.0) & (res <= 1.0))
    assert (res > 0.0).any() and (res < 1.0).any()


def test_pipeline_types_and_slim_signatures():
    addons = SceneAddons()
    assert addons.app_cache is None and addons.sky_pano is None
    assert len(inspect.signature(GeometryUpdater.__init__).parameters) == 10
    assert len(inspect.signature(SceneComposer.render_and_compose).parameters) == 9
    assert len(inspect.signature(PostRefiner.process).parameters) == 7
    assert len(inspect.signature(save_training_pair).parameters) == 5
    assert len(inspect.signature(dump_offline_tick).parameters) == 7
    assert FrameContext.__dataclass_fields__ and FrameGeometry.__dataclass_fields__
    assert AsyncGeoBuffer.__dataclass_fields__


def test_boxes_carve_mask_matches_two_label_calls():
    boxes = Boxes(
        uuids=["v1", "v2"],
        deformable=torch.tensor([False, False]),
        c=torch.tensor([[2.0, 0.0, 0.8], [15.0, -3.0, 0.8]]),
        R=torch.stack(
            [
                torch.eye(3),
                torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            ]
        ),
        half=torch.tensor([[2.0, 1.0, 0.8], [2.5, 1.0, 0.8]]),
        v=torch.tensor([[4.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
        t_ref=10.0,
    )
    t = 10.5
    p = torch.tensor(
        [
            [4.0, 0.0, 0.8],  # inside v1 body at t=10.5 (c=(4,0,0.8))
            [4.0, 0.0, -0.15],  # inside v1 ground/shadow zone only (-0.95 < -0.15 <= -0.8+0.12)
            [6.3, 0.0, 0.5],  # inside v1 shadow margin (0.7) horizontally
            [15.0, -2.0, 0.8],  # inside v2 body at t=10.5 (c=(15,-2,0.8))
            [15.0, -2.0, -0.15],  # inside v2 shadow zone
            [50.0, 50.0, 0.5],  # far away
        ],
        dtype=torch.float32,
    )
    t_seen = torch.tensor([9.0, 10.2, 8.0, 8.0, 10.1, 10.4], dtype=torch.float64)

    expected = (boxes.label(p, t, margin=0.15) >= 0) | (
        (boxes.label(p, t, margin=0.7, ground=True) >= 0) & (t_seen > t - 1.0)
    )
    got = boxes.carve_mask(p, t, t_seen=t_seen, body_margin=0.15, shadow_margin=0.7, recent_s=1.0)
    assert torch.equal(got, expected)

    expected_no_rec = boxes.label(p, t, margin=0.7, ground=True) >= 0
    got_no_rec = boxes.carve_mask(p, t, shadow_margin=0.7)
    assert torch.equal(got_no_rec, expected_no_rec)

    empty_p = torch.zeros(0, 3)
    assert boxes.carve_mask(empty_p, t).shape == (0,)


def test_post_refiner_allow_refine_false_skips_refiner(monkeypatch):
    monkeypatch.setenv("RV_PROF_GEO", "1")
    dev = torch.device("cpu")
    H, W = 16, 16
    calls = {"refine": 0, "app": 0}

    def _spy_refiner(img, observed=None, feather=9, ref=None):
        calls["refine"] += 1
        return torch.ones_like(img)

    class _SpyAppCache:
        def update(self, *args, **kwargs):
            calls["app"] += 1

    raw_img = torch.full((H, W, 3), 0.25)
    out = RenderOut(
        rgb=raw_img.clone(),
        alpha=torch.zeros(H, W),
        depth=torch.full((H, W), float("inf")),
        n_visible=0,
        n_fragments=0,
    )
    empty = torch.zeros(0, 3)
    geom = FrameGeometry(
        g=Gaussians(empty, empty, torch.zeros(0)),
        n_static=0,
        n_dyn=0,
        dyn_xyz=empty,
        mov_xyz_d=empty,
        mov_rgb_d=empty,
        mov_rad_d=torch.zeros(0),
        n_compl=0,
    )
    state = RenderState(
        img=raw_img.clone(),
        img_map=raw_img.clone(),
        out=out,
        alpha_map=out.alpha,
        depth_map=out.depth,
        real_sky=torch.zeros(H, W),
        observed=None,
        scene_xyz=empty,
        scene_rgb=empty,
        car_w=empty,
        car_rgb=empty,
        car_rad=torch.zeros(0),
        geom=geom,
    )
    ctx = FrameContext(
        fs=SimpleNamespace(tick_idx=0, images={}, T_ego_cam={}),
        fs_full=SimpleNamespace(images={}),
        t=0.0,
        t_ref=None,
        T_we=np.eye(4),
        T_ego_cam=np.eye(4),
        K_t=torch.eye(3),
        T_cw=torch.eye(4),
        W=W,
        H=H,
    )
    pr = PostRefiner(
        cfg={"refine": "difix", "refine_mode": "full"},
        dev=dev,
        source=SimpleNamespace(),
        prof=Profiler(),
        refiner=_spy_refiner,
        app_cache=_SpyAppCache(),
    )

    res_skip = pr.process(ctx, state, rlap=lambda _: None, allow_refine=False)
    assert calls["refine"] == 0
    assert calls["app"] == 0
    assert "refine" not in pr.prof.summary()
    assert torch.allclose(res_skip, raw_img)

    res_run = pr.process(ctx, state, rlap=lambda _: None, allow_refine=True)
    assert calls["refine"] == 1
    assert calls["app"] == 1
    assert torch.allclose(res_run, torch.ones_like(raw_img))


def test_finalize_run_cpu_metrics(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    harness = SimpleNamespace(
        log_id="test_log",
        tick_rate_hz=20.0,
        speed=1.0,
        stats=SimpleNamespace(
            ticks_dropped=0,
            ticks_total=5,
            summary=lambda: {"ticks_total": 5, "ticks_delivered": 5, "ticks_dropped": 0},
        ),
    )
    source = SimpleNamespace(name="test_source")
    prof = Profiler()
    prof.add("render", 12.5)
    finalize_run(
        run=run_dir,
        h=harness,
        dev=torch.device("cpu"),
        source=source,
        W=320,
        H=180,
        tick_wall=[0.05, 0.05],
        prof=prof,
        n_static=100,
        n_dyn=5,
        log=logging.getLogger("test_finalize"),
    )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["device"] == "cpu"
    assert metrics["gaussians_final"] == {"static": 100, "dynamic": 5}
    assert "cuda_memory_mib" not in metrics


def test_vehicle_completion_vectorized_smoke():
    dev = torch.device("cpu")
    vc = VehicleCompletion(dev)
    vc.underlay = True
    vc.true_colours = True
    boxes = {
        "c": torch.tensor([[2.0, 1.0, 0.8]]),
        "R": torch.eye(3)[None],
        "half": torch.tensor([[2.2, 0.95, 0.8]]),
        "v": torch.tensor([[0.0, 0.0, 0.0]]),
        "uuid": ["car_1"],
    }
    # Empty observation path
    vc.update(boxes, Gaussians(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0)), 0.0)
    assert len(vc.parts) > 0

    # Non-empty observation path with far points + nearby points
    near = torch.tensor([[2.0, 1.0, 0.8]]) + (torch.rand(60, 3) - 0.5) * torch.tensor(
        [3.0, 1.5, 1.0]
    )
    far = torch.tensor([[100.0, 100.0, 0.0]]).repeat(20, 1)
    xyz = torch.cat([near, far])
    obs = Gaussians(xyz, torch.full_like(xyz, 0.6), torch.full((len(xyz),), 0.03))
    vc.update(boxes, obs, 1.0)
    g = vc.gather(1.5)
    assert len(g) == len(vc.parts) > 0
    assert torch.isfinite(g.xyz).all() and torch.isfinite(g.rgb).all()


def test_ground_fill_exclude_prevents_dark_seed_and_falls_back():
    H, W = 32, 32
    K = torch.tensor([[60.0, 0.0, 16.0], [0.0, 60.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    T_wc_np = look_at(np.array([0.0, 0.0, 5.0]), np.array([10.0, 0.0, 0.0]))
    T_wc = torch.tensor(T_wc_np, dtype=torch.float32)
    ray = pixel_rays_torch(H, W, K)
    rw = ray @ T_wc[:3, :3].T
    d_ground = -5.0 / rw[..., 2].clamp(max=-1e-3)

    rgb = torch.full((H, W, 3), 0.5)
    alpha = torch.ones(H, W)
    depth = d_ground.clone()
    fallback = torch.full((H, W, 3), 0.4)

    # Dark excluded pixels (e.g. ego shadow/hood) + blind hole pixels + bright asphalt
    exclude = torch.zeros(H, W, dtype=torch.bool)
    exclude[16:28, 10:22] = True
    rgb[exclude] = 0.05

    hole = torch.zeros(H, W, dtype=torch.bool)
    hole[18:26, 22:30] = True
    alpha[hole] = 0.0
    depth[hole] = float("inf")

    filled = ground_fill(
        rgb, alpha, depth, K, T_wc, ground_z=0.0, fallback=fallback, exclude=exclude
    )
    assert float(filled[hole].mean()) >= 0.45
    assert torch.allclose(filled[exclude], torch.full_like(filled[exclude], 0.05))

    # All-excluded ground (tick 0 empty map): blind pixels fall back cleanly, excluded pixels stay untouched
    all_excl = torch.ones(H, W, dtype=torch.bool)
    all_excl[hole] = False
    tick0 = ground_fill(
        rgb, alpha, depth, K, T_wc, ground_z=0.0, fallback=fallback, exclude=all_excl
    )
    assert torch.allclose(tick0[hole], fallback[hole])
    assert torch.allclose(tick0[all_excl], rgb[all_excl])


def test_fit_glass_planes_skips_open_sky_above_roof():
    src = LidarOracleSource.__new__(LidarOracleSource)
    src.dev = torch.device("cpu")
    src.glass_planes = 0.5
    src.max_range = 80.0
    src.prof_cb = None

    GH, GW = 256, 256
    D = torch.full((1, GH, GW), BIG)
    sky = torch.zeros(1, GH, GW, dtype=torch.bool)
    # Open sky above roof (rows 0..48)
    sky[:, :48, :] = True
    # Building facade (rows 48..224, cols 32..224) at 10 m, with a glass window hole (rows 112..168, cols 100..156)
    D[:, 48:224, 32:224] = 10.0
    D[:, 112:168, 100:156] = BIG
    sky[:, 112:168, 100:156] = True

    ego = np.zeros((1, GH, GW), dtype=bool)
    cam_h = torch.tensor([1.5])
    rz = torch.full((1, GH, GW), 0.1)
    D_out, sky_out = src._fit_glass_planes(D, sky, ego, cam_h, rz)

    # Open sky above the roof must NOT be snapped into a floating facade plane
    assert bool((D_out[:, :44, 100:156] >= BIG).all())
    assert bool(sky_out[:, :44, 100:156].all())
    # Glass window enclosed below a wall frame MUST still be snapped onto the facade plane (~10 m)
    assert bool((D_out[:, 120:160, 108:148] < 15.0).all())
    assert bool((~sky_out[:, 120:160, 108:148]).all())


def test_occlusion_avoidance_and_near_hide():
    dev = torch.device("cpu")
    T_we = np.eye(4, dtype=np.float64)
    T_ego_cam = np.eye(4, dtype=np.float64)
    T_ego_cam[:3, 3] = [-12.0, 0.0, 5.5]

    pts = torch.tensor(
        [
            [-10.0, 0.0, 3.0],  # < 6.5 m from camera and high (> 1.0 m): hidden
            [-10.0, 0.0, 0.2],  # < 6.5 m from camera but on the ground (<= 1.0 m): kept
            [
                -4.0,
                0.0,
                2.0,
            ],  # in car->camera corridor, >= 6.5 m from camera: kept when corridor=False
            [20.0, 0.0, 5.0],  # far background: kept
        ],
        dtype=torch.float32,
    )
    g = Gaussians(pts, torch.ones_like(pts), torch.full((len(pts),), 0.05))
    g_out = apply_drone_occlusion(g, T_we, T_ego_cam, {"near_hide_m": 6.5}, dev, corridor=False)
    assert len(g_out) == 3
    assert torch.allclose(g_out.xyz, pts[1:])

    # CameraController with cam_avoid_occlusion=True + --tour pulls inward & up when blocked near eye
    cfg = {"render_w": 320, "render_h": 180, "hfov_deg": 75.0, "cam_avoid_occlusion": True}
    ctrl = CameraController(run_live.parse_args(["--tour"]), cfg, dev)
    blockers = torch.tensor([[-12.0, 0.0, 5.5]], dtype=torch.float32).repeat(120, 1)
    T_ec_blocked, _, _ = ctrl.compute_view(
        None, False, T_we, blockers, tt=0.0, duration_s=10.0, tick_rate_hz=20.0
    )
    assert ctrl.drone_scale < 1.0
    assert np.linalg.norm(T_ec_blocked[:2, 3]) < 12.0
    assert T_ec_blocked[2, 3] > 5.5


def test_async_geo_buffer_and_scheduler_non_blocking_and_lag_skip():
    class _Future:
        def __init__(self, res):
            self._done = False
            self._res = res

        def done(self):
            return self._done

        def result(self):
            return self._res

    class _Worker:
        def __init__(self, futures):
            self.futures = list(futures)
            self.calls = 0

        def submit(self, fn, *args):
            fut = self.futures[self.calls]
            self.calls += 1
            return fut

    snap0, snap1, snap2 = object(), object(), object()
    tex1 = object()
    gc1 = torch.tensor([0.3, 0.3, 0.3])
    fut1 = _Future((snap1, gc1, 1.0, tex1, 42.0))
    fut2 = _Future((snap2, None, 1.65, None, 10.0))
    worker = _Worker([fut1, fut2])
    prof = Profiler()
    buf = AsyncGeoBuffer(snap=snap0)
    cfg = {"geometry_hz": 10.0, "sync_geometry": False, "async_geo_max_lag_s": 0.5}
    updater = SimpleNamespace(run=lambda fs: None)

    # Tick 1 (t=1.0): submits fut1, does not block while fut1 is pending
    pending, last_geo_t = step_geo_scheduler(None, -1e9, 1.0, cfg, worker, updater, None, buf, prof)
    assert pending is fut1 and worker.calls == 1 and last_geo_t == 1.0
    assert buf.read() == (snap0, None, None, None)

    # Tick 2 (t=1.2): still pending within lag budget -> no skip, no new submit
    pending, last_geo_t = step_geo_scheduler(
        pending, last_geo_t, 1.2, cfg, worker, updater, None, buf, prof
    )
    assert pending is fut1 and worker.calls == 1
    assert buf.stats(enabled=True)["skipped"] == 0

    # Tick 3 (t=1.6): lag 0.6 > 0.5 -> increments skipped, does not queue fut2
    pending, last_geo_t = step_geo_scheduler(
        pending, last_geo_t, 1.6, cfg, worker, updater, None, buf, prof
    )
    assert pending is fut1 and worker.calls == 1
    assert buf.stats(enabled=True)["skipped"] == 1

    # Throttled poll within geo_interval (t=1.62) must not re-count the same lag period
    pending, last_geo_t = step_geo_scheduler(
        pending, last_geo_t, 1.62, cfg, worker, updater, None, buf, prof
    )
    assert pending is fut1 and worker.calls == 1
    assert buf.stats(enabled=True)["skipped"] == 1

    # Complete fut1 -> next tick (t=1.65) publishes snap1/t_ref=1.0 and submits fut2
    fut1._done = True
    pending, last_geo_t = step_geo_scheduler(
        pending, last_geo_t, 1.65, cfg, worker, updater, None, buf, prof
    )
    assert pending is fut2 and worker.calls == 2
    s_cur, t_cur, tref_cur, gc_cur = buf.read()
    assert s_cur is snap1 and t_cur is tex1 and tref_cur == 1.0 and torch.allclose(gc_cur, gc1)
    st = buf.stats(enabled=True)
    assert st["enabled"] is True and st["consumed"] == 1 and st["skipped"] == 1
    assert abs(st["age_max_ms"] - 650.0) < 1e-3
    assert prof.samples["geometry"] == [42.0]

    # Shutdown drain consumes pending future even if polled before done() flips
    pending = drain_pending_geo(pending, buf, prof=prof)
    assert pending is None
    assert buf.read()[0] is snap2
    assert buf.stats(enabled=True)["consumed"] == 2
    assert prof.samples["geometry"] == [42.0, 10.0]

    # sync_geometry=True consumes immediately and returns pending=None
    buf_sync = AsyncGeoBuffer(snap=snap0)
    fut_sync = _Future((snap1, None, 2.0, None, 15.0))
    p_sync, _ = step_geo_scheduler(
        None,
        -1e9,
        2.0,
        {"geometry_hz": 10.0, "sync_geometry": True},
        _Worker([fut_sync]),
        updater,
        None,
        buf_sync,
        prof,
    )
    assert (
        p_sync is None
        and buf_sync.read()[0] is snap1
        and buf_sync.stats(enabled=False)["consumed"] == 1
    )


def test_geometry_updater_io_lock_protects_sync():
    lock = threading.Lock()
    observed = {"locked_during_sync": False}

    def _sync():
        observed["locked_during_sync"] = lock.locked()

    updater = GeometryUpdater(
        source=SimpleNamespace(update=lambda fs: None),
        gmap=SimpleNamespace(),
        cfg={},
        dev=torch.device("cpu"),
        prof=Profiler(),
        sync=_sync,
        io_lock=lock,
    )
    updater.run(fs=None)
    assert observed["locked_during_sync"] is True
    assert not lock.locked()


def test_geometry_updater_geo_ms_excludes_lock_wait():
    lock = threading.Lock()
    entered = threading.Event()

    def _hold_lock():
        with lock:
            entered.set()
            time.sleep(0.08)

    t = threading.Thread(target=_hold_lock)
    t.start()
    entered.wait(timeout=2.0)

    updater = GeometryUpdater(
        source=SimpleNamespace(update=lambda fs: time.sleep(0.002)),
        gmap=SimpleNamespace(),
        cfg={},
        dev=torch.device("cpu"),
        prof=Profiler(),
        sync=lambda: None,
        io_lock=lock,
    )
    _, _, _, _, geo_ms = updater.run(fs=None)
    t.join(timeout=2.0)
    assert geo_ms < 40.0
    assert not lock.locked()


def test_finalize_run_async_geometry_stats_and_none_compat(tmp_path):
    run_none = tmp_path / "none"
    run_async = tmp_path / "async"
    run_none.mkdir()
    run_async.mkdir()
    harness = SimpleNamespace(
        log_id="test_log",
        tick_rate_hz=20.0,
        speed=1.0,
        stats=SimpleNamespace(
            ticks_dropped=0,
            ticks_total=5,
            summary=lambda: {"ticks_total": 5, "ticks_delivered": 5, "ticks_dropped": 0},
        ),
    )
    source = SimpleNamespace(name="test_source")
    log = logging.getLogger("test_finalize_async")

    finalize_run(
        run_none,
        harness,
        torch.device("cpu"),
        source,
        320,
        180,
        [0.05],
        Profiler(),
        10,
        2,
        log,
        async_stats=None,
    )
    m_none = json.loads((run_none / "metrics.json").read_text(encoding="utf-8"))
    assert "async_geometry" not in m_none

    astats = {"enabled": True, "consumed": 4, "skipped": 1, "age_max_ms": 125.5}
    finalize_run(
        run_async,
        harness,
        torch.device("cpu"),
        source,
        320,
        180,
        [0.05],
        Profiler(),
        10,
        2,
        log,
        async_stats=astats,
    )
    m_async = json.loads((run_async / "metrics.json").read_text(encoding="utf-8"))
    assert m_async["async_geometry"] == astats


def test_rv_legacy_lazy_imports():
    saved = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "reality_view.experimental" or k.startswith("reality_view.experimental.")
    }
    try:
        legacy = importlib.import_module("reality_view.experimental")
        assert not any(k.startswith("reality_view.experimental.") for k in sys.modules)
        expected = {
            "ContextPainter",
            "DiffusionRefiner",
            "LearnedGeometrySource",
            "MeanFlowPainter",
            "Painter",
            "PatchDiscriminator",
            "RVFixer",
            "RVRepair",
            "RVRepairRefiner",
            "Res",
        }
        assert set(legacy.__all__) == expected
        for name in expected:
            assert getattr(legacy, name) is not None
        try:
            getattr(legacy, "NoSuchLegacySymbol")
            assert False, "expected AttributeError"
        except AttributeError:
            pass
    finally:
        for k in list(sys.modules):
            if k == "reality_view.experimental" or k.startswith("reality_view.experimental."):
                sys.modules.pop(k, None)
        sys.modules.update(saved)
