#!/usr/bin/env python
"""Live KineticWorld loop: harness -> causal input snapshot -> versioned scene runtime -> render -> display.

python src/kineticworld/cli/capture.py --config configs/kineticworld_av2.yaml             # window
python src/kineticworld/cli/capture.py --config configs/kineticworld_av2.yaml --headless  # mp4 + metrics only
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import logging
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kineticworld.data.harness import ReplayHarness  # noqa: E402
from kineticworld.geometry.se3 import se3_inv  # noqa: E402
from kineticworld.runtime.pipeline import (  # noqa: E402
    AdaptiveConfig,
    AdaptiveRuntimeController,
    CameraController,
    CausalEnforcer,
    CausalInputSnapshot,
    DeadlineGeometryScheduler,
    FaultCategory,
    FrameContext,
    FrameGeometry,
    FrameRecorder,
    AsyncWorldTickSaver,
    GeometryUpdater,
    PostRefiner,
    RuntimeLifecycle,
    RuntimeState,
    RuntimeTelemetry,
    SceneComposer,
    SceneSnapshot,
    SceneVersionManager,
    SchedulerConfig,
    SchedulerPolicy,
    build_geometry_source,
    build_mover_fixer,
    build_painter,
    build_refiner,
    build_scene_addons,
    build_stabilizers,
    build_streaming_map,
    classify_exception,
    dump_offline_tick,
    finalize_run,
    save_final_world,
    save_tick_world,
    save_training_pair,
)
from kineticworld.rendering.gaussian.raster_scratch import (
    clear_raster_scratch,
    raster_scratch_scope,
)  # noqa: E402
from kineticworld.runtime.system.device import pick_device  # noqa: E402
from kineticworld.runtime.system.gpu_arbiter import GPUArbiter  # noqa: E402
from kineticworld.runtime.system.profiler import Profiler  # noqa: E402
from kineticworld.runtime.system.run_dir import load_config, make_run_dir  # noqa: E402
from kineticworld.runtime.system.thermal import wait_cool  # noqa: E402
from kineticworld.runtime.system.worker import BoundedDaemonExecutor  # noqa: E402


class _AbandonedWorkerError(RuntimeError):
    """Raised when an unjoined blocked worker forces immediate process termination in main()."""


from kineticworld.mapping.stream_map import Gaussians  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kineticworld_av2.yaml")
    ap.add_argument("--log_path")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no_record", action="store_true")
    ap.add_argument("--azimuth", type=float, help="fixed orbit azimuth (headless demos)")
    ap.add_argument(
        "--sway_deg",
        type=float,
        default=0.0,
        help="follow cam swings +-sway_deg around the car (demo)",
    )
    ap.add_argument("--sway_period", type=float, default=12.0, help="seconds per sway cycle")
    ap.add_argument(
        "--orbit_dps", type=float, default=0.0, help="auto-orbit speed in deg/s (fly-around demos)"
    )
    ap.add_argument("--name", default="live", help="run directory suffix")
    ap.add_argument(
        "--save_world",
        help="save the 3D world for the interactive viewer (src/kineticworld/cli/view_world.py): per-tick movers + ego pose, the static map at the end",
    )
    ap.add_argument(
        "--hold_out",
        help="comma list of cameras withheld from the map (training pairs for our own fixer)",
    )
    ap.add_argument(
        "--view_cam",
        help="render from this real camera's pose / intrinsics instead of the follow camera",
    )
    ap.add_argument(
        "--pairs", help="with --view_cam: save (render before the fixer, real photo) pairs here"
    )
    ap.add_argument("--pairs_every", type=int, default=2)
    ap.add_argument(
        "--pairs_shift",
        type=float,
        default=0.0,
        help="with --view_cam and no --hold_out: render from the camera moved sideways by 1 m up to this many "
        "metres, then warp the render back into the real camera. The photo is then an exact target",
    )
    ap.add_argument(
        "--pairs_lift",
        type=float,
        default=0.0,
        help="like --pairs_shift, but the render camera is raised by 3 m up to this many metres, moved back and "
        "pitched down (a follow-camera view): the warped render has the thin, dotted look of surfaces "
        "seen from above",
    )
    ap.add_argument(
        "--pairs_from",
        type=int,
        default=20,
        help="first tick that saves a pair (the map needs a moment to fill)",
    )
    ap.add_argument(
        "--dump",
        help="save the pre-refine frame, depth, poses and boxes per tick (offline iteration)",
    )
    ap.add_argument(
        "--drone",
        action="store_true",
        help="slow cinematic drone shot around the car: one eased ~140 deg arc over the clip, rising, "
        "camera heading smoothed over seconds (turns never whip the view)",
    )
    ap.add_argument(
        "--tour",
        action="store_true",
        help="demo camera tour: follow from behind (swaying), full 360 orbit, then from the front looking back",
    )
    return ap.parse_args(argv)


def _prepare_frame_gaussians(
    snap,
    completion,
    t_eval: float,
    t: float,
    dev: torch.device,
    max_extrap_s: float | None = None,
    dynamic_only: bool = False,
) -> tuple[FrameGeometry, float, bool]:
    if dynamic_only and hasattr(snap, "gather_dynamic"):
        g, n_static, n_dyn = snap.gather_dynamic(t_eval, max_extrap_s=max_extrap_s)
        base_off = 0
    else:
        g, n_static, n_dyn = snap.gather(t_eval, max_extrap_s=max_extrap_s)
        base_off = n_static
    dyn_xyz = g.xyz[base_off : base_off + n_dyn]
    t_ref_scene = float(getattr(snap, "t_ref", t))
    pred_age_ms = (
        max(0.0, (float(t_eval) - t_ref_scene) * 1e3)
        if getattr(snap, "scene_version", 0) > 0
        else 0.0
    )
    clamped = bool(
        max_extrap_s is not None
        and max_extrap_s > 0.0
        and getattr(snap, "scene_version", 0) > 0
        and (float(t_eval) - t_ref_scene) > max_extrap_s
    )

    if bool(os.environ.get("RV_DBG_LAYER")):
        n_tr = len(snap.transient)
        rgb_d = g.rgb.clone()
        rgb_d[base_off : base_off + n_dyn - n_tr] = rgb_d[
            base_off : base_off + n_dyn - n_tr
        ] * 0.3 + torch.tensor([0.7, 0.0, 0.0], device=dev)
        rgb_d[base_off + n_dyn - n_tr : base_off + n_dyn] = rgb_d[
            base_off + n_dyn - n_tr : base_off + n_dyn
        ] * 0.3 + torch.tensor([0.0, 0.7, 0.0], device=dev)
        g = Gaussians(g.xyz, rgb_d, g.radius)

    comp = getattr(snap, "completion", None)
    if not hasattr(snap, "scene_version") and comp is None:
        comp = completion

    if comp is not None and getattr(comp, "si_boxes", None) is not None and n_dyn > 0:
        bc, bR, bh, bv = comp.si_boxes
        dp = g.xyz[base_off : base_off + n_dyn]
        dt_si = float(t - comp.t_ref)
        if max_extrap_s is not None and max_extrap_s > 0.0 and dt_si > max_extrap_s:
            dt_si = float(max_extrap_s)
            clamped = True
        inside = torch.zeros(dp.shape[0], dtype=torch.bool, device=dev)
        for k_ in range(bc.shape[0]):
            lc = (dp - (bc[k_] + bv[k_] * dt_si)) @ bR[k_]
            inside |= (lc.abs() <= bh[k_] * 1.25 + 0.4).all(1)
        if bool(inside.any()):
            if base_off == 0:
                kp = torch.cat([~inside, torch.ones(len(g) - n_dyn, dtype=torch.bool, device=dev)])
            else:
                kp = torch.cat(
                    [
                        torch.ones(base_off, dtype=torch.bool, device=dev),
                        ~inside,
                        torch.ones(len(g) - base_off - n_dyn, dtype=torch.bool, device=dev),
                    ]
                )
            g = Gaussians(g.xyz[kp], g.rgb[kp], g.radius[kp])
            n_dyn = int((~inside).sum())
            dyn_xyz = g.xyz[base_off : base_off + n_dyn]

    n_compl = 0
    if comp is not None:
        if hasattr(comp, "t_ref_ns"):
            pc, comp_age_ms, comp_clamped = comp.gather(t, max_extrap_s=max_extrap_s)
            pred_age_ms = max(pred_age_ms, comp_age_ms)
            clamped = clamped or comp_clamped
        else:
            pc = comp.gather(t)
        if bool(os.environ.get("RV_DBG_LAYER")):
            pc = Gaussians(
                pc.xyz, pc.rgb * 0.3 + torch.tensor([0.0, 0.0, 0.7], device=dev), pc.radius
            )
        g = Gaussians(
            torch.cat([g.xyz, pc.xyz]), torch.cat([g.rgb, pc.rgb]), torch.cat([g.radius, pc.radius])
        )
        n_compl = pc.xyz.shape[0]

    geom = FrameGeometry(
        g=g,
        n_static=n_static,
        n_dyn=n_dyn,
        dyn_xyz=dyn_xyz,
        mov_xyz_d=g.xyz[base_off:],
        mov_rgb_d=g.rgb[base_off:],
        mov_rad_d=g.radius[base_off:],
        n_compl=n_compl,
    )
    return geom, pred_age_ms, clamped


def run_session(args: argparse.Namespace, cfg: dict | None = None) -> dict:
    """Execute a session with an explicit render-scratch lifetime, even on failure."""
    from kineticworld.runtime.pipeline.telemetry import cpu_rss_current_mib
    from kineticworld.evaluation.focused_evidence import append_post_session

    before = cpu_rss_current_mib()
    threads_before = threading.active_count()
    with raster_scratch_scope():
        result = _run_session(args, cfg)
    # The inner frame and scratch scope have now exited. Keep the legacy in-session
    # telemetry untouched; measure the actual returned-session state separately.
    after_return = cpu_rss_current_mib()
    collected = gc.collect()
    after_gc = cpu_rss_current_mib()
    if result.get("run") and torch.cuda.is_initialized():
        allocated = round(torch.cuda.memory_allocated() / (1024**2), 2)
    else:
        allocated = None
    evidence = {
        "rss_before_mib": before,
        "rss_after_return_mib": after_return,
        "rss_after_gc_mib": after_gc,
        "rss_valid": min(before, after_return, after_gc) > 0,
        "threads_before": threads_before,
        "threads_after": threading.active_count(),
        "gc_collected": collected,
        "cuda_allocated_after_gc_mib": allocated,
    }
    append_post_session(Path(result["run"]) / "p11_1_post_session.json", evidence)
    result["p11_1_post_session"] = evidence
    return result


def _run_session(args: argparse.Namespace, cfg: dict | None = None) -> dict:
    """Execute a full causal & concurrent runtime session and return final summary dict."""
    cfg = (
        cfg
        if cfg is not None
        else load_config(args.config, {"log_path": args.log_path, "speed": args.speed})
    )
    prof_name = os.environ.get("RV_PROFILE") or cfg.get("operating_profile")
    if prof_name:
        from kineticworld.runtime.pipeline.profiles import apply_operating_profile

        cfg = apply_operating_profile(cfg, str(prof_name))
    run = make_run_dir(args.name, cfg)
    log = logging.getLogger("live")
    lifecycle = RuntimeLifecycle(log=log)
    dev = pick_device()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)
    sync = torch.mps.synchronize if dev.type == "mps" else None

    h = source = gmap = addons = recorder = worker = scheduler = world_saver = None
    refiner = mover_fixer = painter = composer = post_refiner = version_mgr = geo_updater = None
    prof = Profiler()
    sched_cfg = SchedulerConfig.from_cfg(cfg)
    adaptive_ctrl = AdaptiveRuntimeController(AdaptiveConfig.from_cfg(cfg))
    telemetry = RuntimeTelemetry(
        requested_geo_hz=sched_cfg.geometry_hz, policy=sched_cfg.policy.value
    )
    version_mgr: SceneVersionManager | None = None

    t0_ns, last_wall, tick_wall, n_static, n_dyn = None, None, [], 0, 0
    W, H = int(cfg.get("render_w", 720)), int(cfg.get("render_h", 405))
    last_tick_ns: int | None = None
    exit_reason = "normal_eof"
    failed_fatal = False
    render_stream = (
        torch.cuda.Stream(device=dev, priority=-1)
        if (
            dev.type == "cuda"
            and torch.cuda.is_available()
            and os.environ.get("RV_RENDER_STREAM", "1") == "1"
        )
        else None
    )

    result = {"run": str(run)}
    try:

        def _unjoined_worker() -> bool:
            return bool(scheduler is not None and getattr(scheduler, "shutdown_timed_out", False))

        if dev.type == "cuda" and torch.cuda.is_available():
            lifecycle.register_resource(
                "cuda_empty_cache",
                lambda: None if _unjoined_worker() else torch.cuda.empty_cache(),
            )
            # LIFO: after other resources drain, before the allocator cache flush.
            # The outer scope provides a second, unconditional exception-safe release.
            lifecycle.register_resource("raster_scratch", clear_raster_scratch)

        h = ReplayHarness(
            cfg["log_path"],
            rate_hz=cfg.get("rate_hz"),
            realtime=cfg.get("realtime", True),
            max_skew_ms=cfg.get("max_skew_ms", 55.0),
            decode_scale=cfg.get("decode_scale", 4),
            speed=cfg.get("speed", 1.0),
            max_ticks=cfg.get("max_ticks"),
            start_s=cfg.get("start_s", 0.0),
        )
        lifecycle.register_resource("harness", lambda: None if _unjoined_worker() else h.close())

        source = build_geometry_source(cfg, h, dev)
        gmap = build_streaming_map(cfg, dev, save_world=bool(args.save_world))
        lifecycle.register_resource(
            "map_archive", lambda: None if _unjoined_worker() else gmap.close_archive()
        )
        if cfg.get("spatial_world", False) or cfg.get("spatial_streaming", False):
            sw_dir = args.save_world or cfg.get("spatial_world_dir")
            gmap.attach_spatial_world(
                world_dir=sw_dir,
                chunk_size_m=float(cfg.get("chunk_size_m", 32.0)),
                max_gpu_bytes=int(cfg.get("spatial_max_gpu_mb", 768) * 1024 * 1024),
                max_cpu_bytes=int(cfg.get("spatial_max_cpu_mb", 1024) * 1024 * 1024),
                scene_id=str(cfg.get("scene_id", h.log_id)),
                continue_existing=bool(cfg.get("continue_world", False)),
            )
            lifecycle.register_resource(
                "spatial_residency",
                lambda: None if _unjoined_worker() else gmap.close_spatial(save_dirty=False),
            )
        if (
            args.save_world
            or cfg.get("save_dynamic_world", False)
            or (cfg.get("spatial_world", False) and cfg.get("save_chunked_world", False))
        ):
            from kineticworld.reconstruction.dynamic.persistence import DynamicWorldRecorder

            gmap.dynamic_recorder = DynamicWorldRecorder()
        source.map_ref = gmap

        cam_ctrl = CameraController(args, cfg, dev)
        W, H = cam_ctrl.W, cam_ctrl.H
        painter = build_painter(cfg, dev)
        refiner = build_refiner(cfg, dev)
        mover_fixer = build_mover_fixer(cfg, dev)
        temporal, stab, res_stab, refine_every = build_stabilizers(cfg)
        addons = build_scene_addons(cfg, dev, source)
        if gmap.residency_mgr is not None and cfg.get("spatial_streaming", False):
            from kineticworld.mapping.spatial.lod import LODSelector
            from kineticworld.mapping.spatial.streaming import ViewDrivenStreamer

            addons.streamer = ViewDrivenStreamer(
                gmap.spatial_map,
                gmap.residency_mgr,
                lod_selector=LODSelector(
                    lod1_dist_m=float(cfg.get("lod1_dist_m", 55.0)),
                    lod2_dist_m=float(cfg.get("lod2_dist_m", 120.0)),
                ),
                dev=dev,
            )
        dump_dir = Path(args.dump).expanduser() if args.dump else None
        if dump_dir is not None:
            dump_dir.mkdir(parents=True, exist_ok=True)

        log.info(
            f"device {dev}, log {h.log_id}, {h.num_ticks} ticks @ {h.tick_rate_hz:.1f} Hz, "
            f"render {W}x{H}, policy {sched_cfg.policy.value}, geometry: {source.name}"
        )
        if os.environ.get("RV_PROF_GEO"):
            source.prof_cb = lambda n_, ms_: prof.add("src_" + n_, ms_)

        io_lock = threading.Lock()
        gmap._mem_lock = io_lock
        gpu_arbiter = GPUArbiter(
            enabled=(
                dev.type == "cuda"
                and not bool(cfg.get("sync_geometry", True))
                and os.environ.get("RV_GPU_ARBITER", "1") == "1"
            ),
            sync_before_yield=(os.environ.get("RV_ARB_SYNC", "0") == "1"),
            max_yields_per_geo=int(os.environ.get("RV_ARB_MAX_YIELDS", "2")),
            min_slice_s=float(os.environ.get("RV_ARB_MIN_SLICE_MS", "150")) / 1000.0,
        )
        geo_updater = GeometryUpdater(
            source, gmap, cfg, dev, prof, sync, addons=addons, log=log, io_lock=io_lock
        )
        geo_updater.gpu_arbiter = gpu_arbiter
        composer = SceneComposer(cfg, dev, source, addons, painter=painter)
        post_refiner = PostRefiner(
            cfg,
            dev,
            source,
            prof,
            refiner=refiner,
            mover_fixer=mover_fixer,
            temporal=temporal,
            stab=stab,
            res_stab=res_stab,
            refine_every=refine_every,
            app_cache=addons.app_cache,
            log=log,
        )

        worker = BoundedDaemonExecutor(
            max_workers=sched_cfg.max_in_flight,
            max_pending=max(1, sched_cfg.max_queue_size + 1),
            name_prefix="rv_geo",
        )

        def _shutdown_worker_safe() -> None:
            timed_out = bool(
                scheduler is not None and getattr(scheduler, "shutdown_timed_out", False)
            )
            worker.shutdown(
                wait=not timed_out,
                cancel_futures=True,
                timeout_s=min(2.0, sched_cfg.shutdown_wait_s),
            )

        lifecycle.register_resource("geometry_worker", _shutdown_worker_safe)

        initial_spatial = (
            gmap.spatial_map.committed_snapshot(t_ref_ns=0)
            if getattr(gmap, "spatial_map", None) is not None
            else None
        )
        initial_dyn = (
            gmap.objects.build_dynamic_snapshot(
                scene_version=0, input_version=0, t_ref_ns=0, t_ref=0.0
            )
            if hasattr(getattr(gmap, "objects", None), "build_dynamic_snapshot")
            else None
        )
        initial_scene = SceneSnapshot(
            scene_version=0,
            input_version=0,
            tick_id=-1,
            t_ref_ns=0,
            t_ref=0.0,
            source_name=str(source.name),
            map_snap=gmap.snapshot(),
            completion=addons.completion.snapshot() if addons.completion is not None else None,
            sky_pano=addons.sky_pano.snapshot() if addons.sky_pano is not None else None,
            mosaic=addons.mosaic.snapshot() if addons.mosaic is not None else None,
            chunk_map_version=(
                int(initial_spatial.map_version) if initial_spatial is not None else 0
            ),
            spatial_scene=initial_spatial,
            dynamic_scene=initial_dyn,
        )
        version_mgr = SceneVersionManager(
            initial_scene,
            dev=dev,
            residency_mgr=getattr(gmap, "residency_mgr", None),
            dyn_registry=getattr(getattr(gmap, "objects", None), "registry", None),
        )
        enforcer = CausalEnforcer(
            max_extrapolation_s=sched_cfg.max_extrapolation_s,
            max_skew_ms=float(cfg.get("max_skew_ms", 55.0)),
        )
        scheduler = DeadlineGeometryScheduler(
            sched_cfg,
            worker,
            geo_updater,
            version_mgr,
            lifecycle,
            telemetry,
            prof=prof,
            enforcer=enforcer,
        )
        lifecycle.register_resource(
            "scheduler_drain",
            lambda: scheduler.drain_on_shutdown(render_tick_ns=last_tick_ns),
        )

        recorder = FrameRecorder(run, cfg, h, args.headless, args.no_record, prof, log)
        lifecycle.register_resource("recorder", recorder.close)
        world_saver = AsyncWorldTickSaver(args.save_world) if args.save_world else None
        lifecycle.register_resource(
            "world_tick_saver",
            lambda: None if world_saver is None else world_saver.close(wait=not _unjoined_worker()),
        )

        lifecycle.enter_warming_up("runtime_ready")
        if dev.type == "cuda":
            from kineticworld.native import cuda_boxes_ops, cuda_kernels, cuda_nhwc_gn

            cuda_kernels.lib()
            cuda_boxes_ops._load()
            cuda_nhwc_gn._load()
        prof_render = bool(os.environ.get("RV_PROF_GEO"))
        render_warmed = False
        last_gc_ver = 0

        for fs in h:
            if not lifecycle.can_accept_work():
                exit_reason = "lifecycle_stopped"
                break
            tw = wait_cool(log.info)
            if tw > 0:
                prof.add("thermal_wait", tw * 1e3)
            wall = time.perf_counter()
            tick_dt = (wall - last_wall) if last_wall is not None else None
            if tick_dt is not None:
                tick_wall.append(tick_dt)
            last_wall = wall

            fs_full = fs
            if args.hold_out:
                ho = set(args.hold_out.split(","))
                fs = dataclasses.replace(
                    fs,
                    **{
                        f_: {k_: v_ for k_, v_ in getattr(fs, f_).items() if k_ not in ho}
                        for f_ in (
                            "images",
                            "image_ts_ns",
                            "K",
                            "T_ego_cam",
                            "T_world_ego_at_image",
                        )
                    },
                )
            view_ok = bool(args.view_cam) and args.view_cam in fs_full.images
            t0_ns = t0_ns or fs.tick_ts_ns
            last_tick_ns = int(fs.tick_ts_ns)
            t = fs.tick_ts_ns / 1e9
            prof.add("decode", fs.decode_ms)
            telemetry.record_sensor_tick()

            causal_in = h.snapshot(
                fs, input_version=version_mgr.allocate_input_version(), lazy_geo_freeze=True
            )
            scheduler.step(causal_in, render_tick_ns=last_tick_ns)
            if not lifecycle.can_accept_work():
                exit_reason = "scheduler_fatal"
                failed_fatal = lifecycle.state == RuntimeState.FAILED
                break

            snap, lease = version_mgr.acquire_latest(dev)
            telemetry.record_render_attempt()
            stream_ctx = (
                torch.cuda.stream(render_stream)
                if render_stream is not None
                else contextlib.nullcontext()
            )
            with stream_ctx:
                with lease, gpu_arbiter.render_guard():
                    r_t = [time.perf_counter()]

                    def rlap(name: str) -> None:
                        if prof_render:
                            if dev.type == "cuda":
                                torch.cuda.current_stream(dev).synchronize()
                            now = time.perf_counter()
                            prof.add(name, (now - r_t[0]) * 1e3)
                            r_t[0] = now

                    try:
                        with prof.stage("render"):
                            T_we = fs.T_world_ego_at_tick
                            if snap.pose_correction is not None:
                                T_we = snap.pose_correction @ T_we

                            t_eval_ns = (
                                int(fs_full.image_ts_ns[args.view_cam]) if view_ok else last_tick_ns
                            )
                            if view_ok and t_eval_ns > last_tick_ns:
                                raise RuntimeError(
                                    f"held-out view_cam ts {t_eval_ns} > tick {last_tick_ns}"
                                )
                            t_eval = t_eval_ns / 1e9

                            sp_sc = getattr(snap, "spatial_scene", None)
                            has_spatial_stream = bool(
                                addons.streamer is not None
                                and cfg.get("spatial_streaming", False)
                                and sp_sc is not None
                                and len(getattr(sp_sc, "chunks", {})) > 0
                            )
                            geom, pred_age_ms, clamped = _prepare_frame_gaussians(
                                snap,
                                None,
                                t_eval,
                                t,
                                dev,
                                max_extrap_s=(
                                    sched_cfg.max_extrapolation_s
                                    if sched_cfg.max_extrapolation_s > 0
                                    else None
                                ),
                                dynamic_only=has_spatial_stream,
                            )
                            n_static, n_dyn = geom.n_static, geom.n_dyn
                            if clamped and lifecycle.state == RuntimeState.RUNNING:
                                lifecycle.enter_degraded("extrapolation_clamped")

                            geo_age_ms = (
                                float((last_tick_ns - snap.t_ref_ns) / 1e6)
                                if snap.scene_version > 0
                                else None
                            )
                            if geo_age_ms is not None:
                                prof.add("geo_age", geo_age_ms)

                            T_ego_cam, vs, vy0 = cam_ctrl.compute_view(
                                fs_full,
                                view_ok,
                                T_we,
                                (snap.static.xyz if has_spatial_stream else geom.g.xyz),
                                (fs.tick_ts_ns - t0_ns) / 1e9,
                                h.num_ticks / h.tick_rate_hz,
                                h.tick_rate_hz,
                            )
                            K_t = cam_ctrl.K_t
                            T_cw = torch.tensor(
                                se3_inv(T_we @ T_ego_cam), dtype=torch.float32, device=dev
                            )
                            ctx = FrameContext(
                                fs=fs,
                                fs_full=fs_full,
                                t=t,
                                t_ref=snap.t_ref if snap.scene_version > 0 else None,
                                T_we=T_we,
                                T_ego_cam=T_ego_cam,
                                K_t=K_t,
                                T_cw=T_cw,
                                W=W,
                                H=H,
                                view_ok=view_ok,
                                T_ego_cam_real=cam_ctrl.T_ego_cam_real,
                                view_scale=vs,
                                view_y0=vy0,
                                scene=snap,
                                causal_input=causal_in,
                                prediction_ts_ns=t_eval_ns,
                                prediction_age_ms=pred_age_ms,
                                extrapolation_clamped=clamped,
                                runtime_state=lifecycle.state.value,
                            )
                            rlap("r_gather_cam")

                            post_raster = (
                                (
                                    lambda car_w, car_rgb, car_rad: (
                                        world_saver.submit(
                                            fs.tick_idx,
                                            snap,
                                            geom.mov_xyz_d,
                                            geom.mov_rgb_d,
                                            geom.mov_rad_d,
                                            car_w,
                                            car_rgb,
                                            car_rad,
                                            T_we,
                                            t,
                                        )
                                        if world_saver is not None
                                        else save_tick_world(
                                            args.save_world,
                                            fs.tick_idx,
                                            snap,
                                            geom.mov_xyz_d,
                                            geom.mov_rgb_d,
                                            geom.mov_rad_d,
                                            car_w,
                                            car_rgb,
                                            car_rad,
                                            T_we,
                                            t,
                                        )
                                    )
                                )
                                if args.save_world
                                else None
                            )

                            state = composer.render_and_compose(
                                ctx,
                                snap,
                                geom,
                                snap.tex_views,
                                snap.ground_rgb,
                                rlap,
                                drone=args.drone,
                                post_raster_cb=post_raster,
                            )
                            if (
                                view_ok
                                and args.pairs
                                and fs.tick_idx % args.pairs_every == 0
                                and fs.tick_idx >= args.pairs_from
                            ):
                                state.img, state.alpha_map, state.out = save_training_pair(
                                    args, cfg, ctx, state, dev
                                )
                            img = post_refiner.process(
                                ctx,
                                state,
                                rlap,
                                dump_dir=dump_dir,
                                dump_cb=lambda *a: dump_offline_tick(
                                    *a, max_radius_px=cfg.get("max_radius_px", 5)
                                ),
                                allow_refine=adaptive_ctrl.allow_refine(
                                    fs.tick_idx, (n_static + n_dyn > 0)
                                ),
                            )
                            img_u8 = (img * 255).to(torch.uint8).cpu().numpy()
                            is_empty_scene = (n_static + n_dyn) <= 0
                            is_black_frame = not bool(img_u8.any())
                            telemetry.record_frame(
                                geo_age_ms,
                                pred_age_ms,
                                clamped,
                                tick_dt,
                                succeeded=True,
                                frame_valid=(not is_empty_scene and not is_black_frame),
                                empty_scene=is_empty_scene,
                                black_frame=is_black_frame,
                                scene_version=snap.scene_version,
                                used_interp=bool(
                                    getattr(post_refiner, "last_used_interpolation", False)
                                ),
                                sensor_to_display_ms=(time.perf_counter() - wall) * 1e3
                                + fs.decode_ms,
                            )
                    except Exception as exc:  # noqa: BLE001
                        telemetry.record_render_failure()
                        cat = classify_exception(exc)
                        ok = lifecycle.supervisor.record_fault(
                            cat, str(exc), tick_id=fs.tick_idx, dev=dev
                        )
                        if not ok:
                            lifecycle.fail(f"render fault: {exc}")
                            exit_reason = "render_fatal"
                            failed_fatal = True
                            break
                        lifecycle.enter_degraded(cat.value)
                        img_u8 = np.zeros((H, W, 3), dtype=np.uint8)

            hud = {
                "num_ticks": h.num_ticks,
                "t": (fs.tick_ts_ns - t0_ns) / 1e9,
                "fps": 1.0 / np.mean(tick_wall[-30:]) if tick_wall else 0.0,
                "target_hz": h.tick_rate_hz * h.speed,
                "dropped": h.stats.ticks_dropped,
                "n_static": n_static,
                "n_dynamic": n_dyn,
                "geometry": f"geometry: {source.name} [{lifecycle.state.value} v{snap.scene_version}]",
                "stages": {
                    k: prof.recent(k)
                    for k in ("decode", "geometry", "geo_age", "render", "compose")
                },
            }
            try:
                if not recorder.step(fs_full, img_u8, hud, t0_ns, cam_ctrl):
                    exit_reason = "user_quit"
                    break
            except Exception as exc:  # noqa: BLE001
                ok = lifecycle.supervisor.record_fault(
                    FaultCategory.RECORDER_ERROR, str(exc), tick_id=fs.tick_idx, dev=dev
                )
                if not ok:
                    lifecycle.fail(f"recorder fault: {exc}")
                    exit_reason = "recorder_fatal"
                    failed_fatal = True
                    break
                lifecycle.enter_degraded("recorder_error")

            tick_elapsed_ms = (time.perf_counter() - wall) * 1e3 + fs.decode_ms
            prof.add("tick_total", tick_elapsed_ms)
            if not render_warmed and snap.scene_version > 0 and (n_static + n_dyn > 0):
                render_warmed = True
                telemetry.mark_warmup_complete(fs.tick_idx, force=True)
                prof.mark_warmup_end(force=True)
            eff_hz = adaptive_ctrl.observe_tick(
                tick_ms=tick_elapsed_ms,
                geo_age_ms=(
                    float((last_tick_ns - snap.t_ref_ns) / 1e6) if snap.scene_version > 0 else None
                ),
                queue_util=float(
                    scheduler._queue_depth()
                    / max(1, sched_cfg.max_queue_size + sched_cfg.max_in_flight)
                ),
                timeouts=telemetry.timeouts,
                rejections=int(
                    version_mgr.stats().get("stale_rejected", 0)
                    + version_mgr.stats().get("budget_rejected", 0)
                ),
                warmup_done=render_warmed,
            )
            scheduler.set_effective_geometry_hz(eff_hz)
            if snap.scene_version - last_gc_ver >= 6:
                last_gc_ver = int(snap.scene_version)
                gc.collect(2)
            duty = float(os.environ.get("RV_DUTY", cfg.get("gpu_duty", 1.0)))
            if duty < 1.0:
                time.sleep((time.perf_counter() - wall) * (1.0 / duty - 1.0))

    except KeyboardInterrupt:
        exit_reason = "user_interrupt"
        log.info("KeyboardInterrupt received; shutting down cleanly.")
    except Exception as exc:  # noqa: BLE001
        failed_fatal = True
        exit_reason = f"exception:{type(exc).__name__}"
        lifecycle.fail(str(exc))
        log.exception("Unhandled runtime failure: %s", exc)
        raise
    finally:
        if scheduler is not None:
            try:
                scheduler.drain_on_shutdown(render_tick_ns=last_tick_ns)
            except Exception as exc:  # noqa: BLE001
                log.warning("Scheduler shutdown drain error: %s", exc)
            if getattr(scheduler, "shutdown_timed_out", False):
                failed_fatal = True
                exit_reason = "shutdown_worker_timeout"
        if world_saver is not None:
            try:
                world_saver.close(
                    wait=not (
                        scheduler is not None and getattr(scheduler, "shutdown_timed_out", False)
                    )
                )
            except Exception as exc:  # noqa: BLE001
                failed_fatal = True
                exit_reason = "world_tick_export_failed"
                lifecycle.supervisor.record_fault(
                    FaultCategory.IO_ERROR, f"world tick export error: {exc}", dev=dev
                )
                lifecycle.fail(f"world tick export failed: {exc}")
                log.error("Failed to flush per-tick world files: %s", exc)
        if (
            args.save_world
            and gmap is not None
            and not failed_fatal
            and lifecycle.state != RuntimeState.FAILED
        ):
            try:
                save_final_world(args.save_world, gmap, cfg, log)
                if getattr(gmap, "spatial_map", None) is not None:
                    gmap.close_spatial(save_dirty=False)
            except Exception as exc:  # noqa: BLE001
                failed_fatal = True
                exit_reason = "world_export_failed"
                lifecycle.supervisor.record_fault(
                    FaultCategory.IO_ERROR, f"world export error: {exc}", dev=dev
                )
                lifecycle.fail(f"world export failed: {exc}")
                log.error("Failed to save final world: %s", exc)
        elif (
            gmap is not None
            and not failed_fatal
            and lifecycle.state != RuntimeState.FAILED
            and getattr(gmap, "spatial_map", None) is not None
        ):
            try:
                gmap.close_spatial(save_dirty=True)
            except Exception as exc:  # noqa: BLE001
                failed_fatal = True
                exit_reason = "spatial_world_flush_failed"
                lifecycle.supervisor.record_fault(
                    FaultCategory.IO_ERROR, f"spatial world flush error: {exc}", dev=dev
                )
                lifecycle.fail(f"spatial world flush failed: {exc}")
                log.error("Failed to flush spatial world: %s", exc)
        if addons is not None and getattr(addons, "streamer", None) is not None:
            addons.streamer.clear_cache()

        lifecycle.shutdown(
            failed=(failed_fatal or lifecycle.state == RuntimeState.FAILED), reason=exit_reason
        )

        if h is not None and source is not None:
            vstats = version_mgr.stats() if version_mgr is not None else {}
            lstats = lifecycle.stats()
            sp_stats = gmap.spatial_stats() if gmap is not None else None
            if (
                addons is not None
                and getattr(addons, "streamer", None) is not None
                and sp_stats is not None
            ):
                sp_stats["streamer"] = addons.streamer.stats()
            total_map_pts = (
                int(sp_stats.get("points_total", len(gmap.static)))
                if sp_stats is not None
                else (int(len(gmap.static)) if gmap is not None else 0)
            )
            mem_pools: dict[str, Any] = {
                "retired_snapshots": int(vstats.get("retired_count", 0)),
                "active_static_points": int(n_static),
                "total_map_points": total_map_pts,
                "active_dynamic_points": int(n_dyn),
                "active_static_gpu_est_mib": round(
                    float(n_static * (12 + 6 + 4 + 8) / (1024 * 1024)), 2
                ),
            }
            if sp_stats is not None:
                mem_pools["live_chunks"] = int(sp_stats.get("chunks_live", 0))
                mem_pools["resident_gpu_chunks"] = int(
                    sp_stats.get("residency", {}).get("resident_gpu_chunks", 0)
                )
            if dev.type == "cuda" and torch.cuda.is_available():
                mem_pools["cuda_allocated_mib"] = round(
                    float(torch.cuda.memory_allocated(dev) / (1024 * 1024)), 1
                )
                mem_pools["cuda_reserved_mib"] = round(
                    float(torch.cuda.memory_reserved(dev) / (1024 * 1024)), 1
                )
            t_dict = telemetry.snapshot_dict(
                dev,
                tick_wall,
                vstats,
                lstats,
                prof=prof,
                adaptive_stats=adaptive_ctrl.summary(),
                memory_pools=mem_pools,
            )
            async_stats = {
                "enabled": sched_cfg.policy == SchedulerPolicy.REALTIME_BOUNDED,
                "consumed": int(vstats.get("consumed", 0)),
                "skipped": int(sum(t_dict.get("skip_reasons", {}).values())),
                "age_max_ms": round(
                    max(
                        float(vstats.get("age_max_ms", 0.0)),
                        float(t_dict["scene_timeline_ms"]["geo_age"]["max"]),
                    ),
                    2,
                ),
            }
            dyn_stats = None
            if (
                gmap is not None
                and getattr(getattr(gmap, "objects", None), "registry", None) is not None
            ):
                om_ = gmap.objects
                dyn_stats = {
                    "identity": om_.registry.stats(),
                    "nonrigid": om_.nonrigid.stats(),
                    "static_protector": gmap.static_protector.checkpoint(),
                    "rigid_points": len(om_.store),
                    "expired_predictions": int(om_.motion_tracker.expired_predictions),
                    "out_of_order_rejected": int(om_.motion_tracker.out_of_order_rejected),
                }
            finalize_run(
                run,
                h,
                dev,
                source,
                W,
                H,
                tick_wall,
                prof,
                n_static,
                n_dyn,
                log,
                async_stats=async_stats,
                runtime_telemetry=t_dict,
                spatial_stats=sp_stats,
                dynamic_stats=dyn_stats,
            )
            result = {
                "run": str(run),
                "p6_runtime": t_dict,
                "async_geometry": async_stats,
                "spatial_residency": sp_stats,
                "p9_dynamic": dyn_stats,
            }
        # Only release heavy objects if no isolated unjoined worker thread still references them
        is_failed = bool(
            failed_fatal or (lifecycle is not None and lifecycle.state == RuntimeState.FAILED)
        )
        fatal_reason = (
            (lifecycle.supervisor.fatal_reason or exit_reason)
            if lifecycle is not None
            else exit_reason
        )
        timed_out = bool(scheduler is not None and getattr(scheduler, "shutdown_timed_out", False))
        if not timed_out:
            if h is not None and hasattr(h, "close"):
                h.close()
            if refiner is not None and hasattr(refiner, "close"):
                refiner.close()
            if gmap is not None and hasattr(gmap, "clear"):
                gmap.clear()
            source = gmap = refiner = mover_fixer = painter = addons = composer = post_refiner = (
                version_mgr
            ) = None
            scheduler = geo_updater = lifecycle = recorder = world_saver = h = cam_ctrl = None
            gc.collect()
            gc.collect()
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(dev)
                if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                    torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.empty_cache()
    if is_failed:
        msg = f"Fatal runtime failure ({exit_reason}): {fatal_reason}"
        if timed_out:
            raise _AbandonedWorkerError(msg)
        raise RuntimeError(msg)
    return result


def main(argv: list[str] | None = None) -> None:
    import faulthandler

    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(
            signal.SIGUSR1, all_threads=True
        )  # `kill -USR1 <pid>`: print every thread's stack
    args = parse_args(argv)
    try:
        run_session(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except _AbandonedWorkerError as exc:
        logging.getLogger("live").error(
            "Terminating process immediately due to blocked worker thread: %s", exc
        )
        logging.shutdown()
        os._exit(1)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("live").error(
            "Terminating with non-zero exit due to runtime fault: %s", exc
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
