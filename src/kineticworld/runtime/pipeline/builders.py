"""Config-driven factories for geometry sources, streaming map, refiners, and scene compositors."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from kineticworld.rendering.composition.ego_car import build_ego_car
from kineticworld.rendering.composition.projective_texture import TextureMemory
from kineticworld.runtime.pipeline.types import SceneAddons
from kineticworld.reconstruction.gaussian.oracle import LidarOracleSource
from kineticworld.mapping.stream_map import StreamingGaussianMap


def build_geometry_source(cfg: dict, harness, dev: torch.device):
    """Instantiate the configured causal geometry source."""
    geom = cfg.get("geometry", "oracle")
    if geom == "mapanything":
        from kineticworld.reconstruction.gaussian.mapanything_source import MapAnythingSource

        source = MapAnythingSource(
            dev,
            cfg.get("ma_model", "facebook/map-anything-apache"),
            n_past=cfg.get("ma_past", 1),
            past_every=cfg.get("ma_past_every", 1),
            max_range_m=cfg.get("max_range_m", 80.0),
        )
        source.change_detect = cfg.get("change_detect", False)
        return source

    if geom == "da3":
        from kineticworld.reconstruction.gaussian.da3_source import DA3Source

        source = DA3Source(
            dev,
            cfg.get("da3_model", "depth-anything/DA3NESTED-GIANT-LARGE"),
            stride=cfg.get("stride", 2),
            max_range_m=cfg.get("max_range_m", 60.0),
            n_past=cfg.get("da3_past", 2),
            past_every=cfg.get("da3_past_every", 1),
            res=cfg.get("da3_res", 504),
            segment=cfg.get("da3_segment", False),
            icp=cfg.get("da3_icp", False),
        )
        source.flat_road = cfg.get("flat_road", False)
        source.mover_memory = cfg.get("da3_mover_memory", 0)
        source.change_detect = cfg.get("change_detect", False)
        source.class_movers = cfg.get("da3_class_movers", True)
        source.edge_ratio = cfg.get("da3_edge_ratio", source.edge_ratio)
        source.conf_pct = cfg.get("da3_conf_pct", source.conf_pct)
        if cfg.get("tsdf", False):
            from kineticworld.reconstruction.gaussian.tsdf import RollingTSDF

            source.tsdf = RollingTSDF(
                dev,
                voxel=cfg.get("tsdf_voxel_m", 0.15),
                half_xy=cfg.get("tsdf_half_m", 60.0),
                min_w=cfg.get("tsdf_min_w", 0.5),
            )
        return source

    if geom == "camera":
        from kineticworld.reconstruction.depth.mono_fusion import MonoDepthFusion
        from kineticworld.reconstruction.gaussian.camera_source import CameraOnlySource

        fusion = MonoDepthFusion(dev, cfg["depth_fusion"], cfg.get("depth_fusion_long_side", 1036))
        return CameraOnlySource(
            dev, fusion, stride=cfg.get("stride", 2), max_range_m=cfg.get("max_range_m", 80.0)
        )

    if geom == "learned":
        from kineticworld.experimental.learned_source import LearnedGeometrySource

        return LearnedGeometrySource(
            dev, cfg["geometry_ckpt"], max_range_m=cfg.get("max_range_m", 80.0)
        )

    fusion = None
    if cfg.get("depth_fusion"):
        from kineticworld.reconstruction.depth.mono_fusion import MonoDepthFusion

        fusion = MonoDepthFusion(dev, cfg["depth_fusion"], cfg.get("depth_fusion_long_side", 1036))
    source = LidarOracleSource(
        harness,
        dev,
        max_range_m=cfg.get("max_range_m", 80.0),
        stride=cfg.get("stride", 4),
        fusion=fusion,
    )
    source.dense_movers = cfg.get("dense_movers", False)
    source.near_ground_m = cfg.get("near_ground_m", 0.0)
    source.harmonize = cfg.get("harmonize", False)
    source.harmonize_center = cfg.get("harmonize_center", False)
    source.harmonize_lum = cfg.get("harmonize_lum", False)
    source.edge_filter = float(cfg.get("depth_edge_filter", 0.0))
    source.glass_planes = float(cfg.get("glass_planes", 0.0))
    source.edge_filter_movers = bool(cfg.get("depth_edge_filter_movers", False))
    source.ego_body_mask = cfg.get("ego_body_mask", False)
    source.ego_shadow_pad = cfg.get("ego_shadow_pad_m", 0.0)
    source.ego_pad_fill = cfg.get("ego_pad_fill", 0.0)
    source.far_live_m = cfg.get("far_live_m", 0.0)
    source.far_ai_drop_m = cfg.get("far_ai_drop_m", 0.0)
    source.far_consensus_m = cfg.get("far_consensus_m", 0.0)
    source.far_consensus_hits = int(cfg.get("far_consensus_hits", 6))
    source.mover_soft_zone = cfg.get("mover_soft_zone_m", 0.0)
    source.sky_thin_filter = cfg.get("sky_thin_filter", False)
    source.occlusion_test = cfg.get("mover_occlusion_test", False)
    source.range_margin = cfg.get("mover_range_margin", 0.0)
    source.halo_filter = cfg.get("halo_filter", False)
    source.sky_from_depth = cfg.get("sky_from_depth", False)
    source.long_boxes = bool(cfg.get("completion_long_body", False))
    source.change_detect = cfg.get("change_detect", False)
    return source


def build_streaming_map(
    cfg: dict, dev: torch.device, save_world: bool = False
) -> StreamingGaussianMap:
    """Create and configure the GPU StreamingGaussianMap and its ObjectMemory."""
    gmap = StreamingGaussianMap(
        dev,
        voxel_m=cfg.get("voxel_m", 0.12),
        max_static=cfg.get("max_static", 2_000_000),
        max_range_m=cfg.get("map_range_m", 100.0),
        max_age_s=cfg.get("max_age_s", 30.0),
        fuse_min_obs=cfg.get("fuse_min_obs", 1),
        min_show=cfg.get("min_show", 1),
        symmetry=cfg.get("symmetry", False),
        keep=cfg.get("map_keep", "newest"),
        object_voxel_m=cfg.get("object_voxel_m", 0.06),
        color_fuse=cfg.get("color_fuse", False),
        min_neighbors=cfg.get("min_neighbors", 0),
        neighbor_cell_m=cfg.get("neighbor_cell_m", 0.25),
        object_refresh_m=cfg.get("object_refresh_m", 0.0),
    )
    gmap.shadow_free_ground = cfg.get("shadow_free_ground", False)
    gmap.ground_q_floor = float(cfg.get("ground_q_floor_m", 0.0))
    if save_world or cfg.get("world_archive", False):
        gmap.enable_archive()
    gmap.objects.keep_moving = cfg.get("object_keep_moving_s", 0.0)
    gmap.objects.keep_moving_min_len = float(cfg.get("object_keep_moving_min_len_m", 0.0))
    gmap.objects.keep_moving_long = float(cfg.get("object_keep_moving_long_s", 0.0))
    gmap.objects.keep_moving_long_len = float(cfg.get("object_keep_moving_long_len_m", 6.5))
    gmap.persist_s = cfg.get("persist_s", 0.0)
    gmap.lod = bool(cfg.get("map_lod", False))
    gmap.lod_max = int(cfg.get("map_lod_max", 6))
    gmap.freeze_m = cfg.get("map_freeze_m", 0.0)
    gmap.objects.ground_clear_m = cfg.get("object_ground_clear_m", 0.0)
    gmap.objects.fuzz_frac = cfg.get("object_fuzz_frac", 0.0)
    return gmap


def build_painter(cfg: dict, dev: torch.device):
    """Load optional U-Net painter checkpoint."""
    if not cfg.get("painter_ckpt"):
        return None
    from kineticworld.experimental.painter import Painter

    pc = Path(cfg["painter_ckpt"]).expanduser()
    pcfg = json.loads((pc.parent / "painter_cfg.json").read_text())
    painter = Painter(ch=tuple(pcfg["ch"])).to(dev)
    painter.load_state_dict(torch.load(pc, map_location=dev))
    return painter.eval().half()


def build_refiner(cfg: dict, dev: torch.device):
    """Instantiate the configured final repair pass (`refine`), or None."""
    kind = cfg.get("refine")
    if not kind:
        return None
    if kind == "difix":
        from kineticworld.rendering.refinement.difix_refiner import DifixRefiner

        rw, rh = cfg.get(
            "refine_wh", [cfg.get("render_w", 1440), (cfg.get("render_h", 810) + 15) // 16 * 16]
        )
        return DifixRefiner(dev, width=rw, height=rh)
    if kind == "rvfixer":
        from kineticworld.experimental.rv_fixer import RVFixer

        rw, rh = cfg.get("refine_wh", [1024, 576])
        return RVFixer(dev, cfg["rvfixer_lora"], width=rw, height=rh)
    if kind == "rvfix":
        from kineticworld.rendering.refinement.rv_fix import RVFixRefiner

        return RVFixRefiner(dev, cfg["rvfix_ckpt"])
    if kind == "rvrepair":
        from kineticworld.experimental.rv_repair import RVRepairRefiner

        return RVRepairRefiner(dev, cfg["rvrepair_ckpt"])
    from kineticworld.experimental.diffusion_refine import DiffusionRefiner

    return DiffusionRefiner(dev, kind, strength=cfg.get("refine_strength", 0.5))


def build_mover_fixer(cfg: dict, dev: torch.device):
    """Instantiate optional mover-specific RVFixer."""
    if not cfg.get("mover_fixer_lora"):
        return None
    from kineticworld.experimental.rv_fixer import RVFixer

    return RVFixer(dev, cfg["mover_fixer_lora"], *cfg.get("mover_fixer_wh", [1024, 576]))


def build_stabilizers(cfg: dict):
    """Create temporal history, final-frame stabilizer, and residual stabilizer."""
    temporal = None
    if cfg.get("temporal", False):
        from kineticworld.rendering.composition.temporal import TemporalHistory

        temporal = TemporalHistory(
            alpha=cfg.get("temporal_alpha", 0.85),
            alpha_observed=cfg.get("temporal_alpha_observed", 0.0),
        )
    stab = None
    if cfg.get("stabilize", False):
        from kineticworld.rendering.composition.temporal_stab import TemporalStabilizer

        stab = TemporalStabilizer(
            alpha=cfg.get("stab_alpha", 0.8),
            alpha_mover=cfg.get("stab_alpha_mover", 0.5),
            clamp_gamma=cfg.get("stab_gamma", 1.25),
            static_gamma=cfg.get("stab_static_gamma", 0.0),
            feedback=cfg.get("stab_feedback", 0.15),
            soft_alpha=cfg.get("stab_soft_alpha", 0.45),
            soft_gamma=cfg.get("stab_soft_gamma", 1.0),
        )
    res_stab = None
    refine_every = int(cfg.get("refine_every", 1))
    if refine_every > 1:
        from kineticworld.rendering.composition.temporal_stab import TemporalStabilizer as _TS

        res_stab = _TS(interp="bilinear")
    return temporal, stab, res_stab, refine_every


def build_scene_addons(cfg: dict, dev: torch.device, source) -> SceneAddons:
    """Create optional appearance cache, mosaic, sky panorama, vehicle completion, ego car, and texture memory."""
    app_cache = None
    if cfg.get("appearance_cache", False):
        from kineticworld.rendering.composition.appearance_cache import AppearanceCache

        app_cache = AppearanceCache(
            dev,
            cell_m=cfg.get("app_cell_m", 0.05),
            beta=cfg.get("app_beta", 0.3),
            strength=cfg.get("app_strength", 1.0),
            max_delta=cfg.get("app_max_delta", 0.1),
        )
    mosaic = None
    if cfg.get("ground_mosaic", False):
        from kineticworld.rendering.composition.ground_mosaic import GroundMosaic

        mosaic = GroundMosaic(
            dev, cell=cfg.get("mosaic_cell_m", 0.05), half=cfg.get("mosaic_half_m", 40.0)
        )
        mosaic.equalize = bool(cfg.get("mosaic_equalize", False))
        source.keep_view_colors = True
    sky_pano = None
    if cfg.get("sky_panorama", False):
        from kineticworld.rendering.composition.sky_panorama import SkyPanorama

        sky_pano = SkyPanorama(
            dev, el_min_deg=cfg.get("far_field_el_deg", 0.0), far_m=cfg.get("far_field_m", 60.0)
        )
    completion = None
    if cfg.get("vehicle_completion", False):
        from kineticworld.rendering.composition.vehicle_completion import VehicleCompletion

        completion = VehicleCompletion(dev)
        completion.underlay = bool(cfg.get("completion_underlay", False))
        completion.true_colours = bool(cfg.get("completion_true_colours", False))
        completion.paint_roof = bool(cfg.get("completion_paint_roof", False))
        completion.long_moving = bool(cfg.get("completion_long_moving", False))
        completion.long_body = bool(cfg.get("completion_long_body", False))
        completion.standin = bool(cfg.get("mover_standin", False))
        completion.live_texture = bool(cfg.get("standin_live_texture", False))
    car = build_ego_car(voxel=cfg.get("car_voxel_m", 0.025))
    car_xyz, car_rgb, car_rad = (torch.from_numpy(car[k]).to(dev) for k in ("xyz", "rgb", "radius"))
    ego_pbr = None
    if cfg.get("ego_car", "basic") == "pbr":
        from kineticworld.rendering.composition.ego_car_pbr import EgoCar

        ego_pbr = EgoCar(
            dev,
            paint=tuple(cfg.get("ego_paint", (0.60, 0.61, 0.63))),
            sky_tint=float(cfg.get("ego_sky_tint", 1.0)),
            light=float(cfg.get("ego_light", 1.45)),
        )
    tex_memory = (
        TextureMemory(cfg.get("texture_memory_slots", 6), cfg.get("texture_memory_interval_s", 0.5))
        if cfg.get("texture_memory", False)
        else None
    )
    return SceneAddons(
        app_cache=app_cache,
        mosaic=mosaic,
        sky_pano=sky_pano,
        completion=completion,
        ego_pbr=ego_pbr,
        car_xyz=car_xyz,
        car_rgb=car_rgb,
        car_rad=car_rad,
        tex_memory=tex_memory,
    )
