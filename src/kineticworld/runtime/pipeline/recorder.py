"""Recording, world saving, training-pair export, offline dumps, and metrics finalization."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from kineticworld.geometry.camera import closest_camera, crop_resize_image, pixel_rays_torch
from kineticworld.geometry.se3 import se3_inv
from kineticworld.runtime.pipeline.types import FrameContext
from kineticworld.runtime.system.run_dir import write_metrics
from kineticworld.runtime.system.video import VideoWriter
from kineticworld.rendering.gaussian.raster_metal import render
from kineticworld.rendering.viewers.live_view import compose, recording_size


def save_tick_world(
    save_world: str | Path,
    tick_idx: int,
    snap,
    mov_xyz_d: torch.Tensor,
    mov_rgb_d: torch.Tensor,
    mov_rad_d: torch.Tensor,
    car_w: torch.Tensor,
    car_rgb: torch.Tensor,
    car_rad: torch.Tensor,
    T_we: np.ndarray,
    t: float,
) -> None:
    """Save per-tick movers + own car and periodic static snapshots for world_viewer."""
    wd = Path(save_world).expanduser()
    (wd / "ticks").mkdir(parents=True, exist_ok=True)
    if tick_idx % 20 == 0:
        (wd / "static").mkdir(parents=True, exist_ok=True)
        st = snap.static
        np.savez(
            wd / "static" / f"{tick_idx:05d}.npz",
            xyz=st.xyz.cpu().numpy().astype(np.float32),
            rgb=(st.rgb.clamp(0, 1) * 255).byte().cpu().numpy(),
            radius=st.radius.cpu().numpy().astype(np.float16),
        )
    np.savez(
        wd / "ticks" / f"{tick_idx:05d}.npz",
        xyz=torch.cat([mov_xyz_d, car_w]).cpu().numpy().astype(np.float32),
        rgb=(torch.cat([mov_rgb_d, car_rgb]).clamp(0, 1) * 255).byte().cpu().numpy(),
        radius=torch.cat([mov_rad_d, car_rad]).cpu().numpy().astype(np.float16),
        T_we=np.asarray(T_we, np.float64),
        t=float(t),
        scene_version=int(getattr(snap, "scene_version", 0)),
        t_ref=float(getattr(snap, "t_ref", t)),
    )


class AsyncWorldTickSaver:
    """Bounded async `.npz` writer offloading world-viewer disk serialization off the render loop."""

    def __init__(
        self, save_world: str | Path, max_pending: int = 16, io_timeout_s: float = 30.0
    ) -> None:
        self.wd = Path(save_world).expanduser()
        (self.wd / "ticks").mkdir(parents=True, exist_ok=True)
        (self.wd / "static").mkdir(parents=True, exist_ok=True)
        self._sem = threading.Semaphore(max(1, int(max_pending)))
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kineticworld-world-tick")
        self._io_timeout_s = float(io_timeout_s)
        self._last_fut = None
        self._error: BaseException | None = None
        self._closed = False
        self._copy_stream = torch.cuda.Stream() if torch.cuda.is_available() else None

    def submit(
        self,
        tick_idx: int,
        snap,
        mov_xyz_d: torch.Tensor,
        mov_rgb_d: torch.Tensor,
        mov_rad_d: torch.Tensor,
        car_w: torch.Tensor,
        car_rgb: torch.Tensor,
        car_rad: torch.Tensor,
        T_we: np.ndarray,
        t: float,
    ) -> None:
        if self._error is not None:
            raise RuntimeError(f"world tick writer failed: {self._error}") from self._error
        if self._closed:
            return
        if not self._sem.acquire(timeout=self._io_timeout_s):
            raise TimeoutError("world tick writer queue backpressure timeout")

        # Quantize lightweight uint8/half tensors on active render stream, then run D2H copy on dedicated
        # copy stream so PyTorch default Stream 0 never implicitly serializes against _geo_stream / render_stream.
        m_xyz = mov_xyz_d.detach()
        m_rgb = (mov_rgb_d.detach().clamp(0, 1) * 255).byte()
        m_rad = mov_rad_d.detach().half()
        c_xyz = car_w.detach()
        c_rgb = (car_rgb.detach().clamp(0, 1) * 255).byte()
        c_rad = car_rad.detach().half()
        static_payload = None
        if tick_idx % 20 == 0:
            st = snap.static
            static_payload = (
                st.xyz.detach(),
                (st.rgb.detach().clamp(0, 1) * 255).byte(),
                st.radius.detach().half(),
            )
        ev = torch.cuda.Event() if (car_w.is_cuda and torch.cuda.is_available()) else None
        if ev is not None:
            ev.record(torch.cuda.current_stream(car_w.device))
        t_we_c = np.array(T_we, dtype=np.float64, copy=True)
        sc_ver = int(getattr(snap, "scene_version", 0))
        t_ref = float(getattr(snap, "t_ref", t))
        cstream = self._copy_stream

        def _write() -> None:
            try:
                if cstream is not None and torch.cuda.is_available():
                    with torch.cuda.stream(cstream):
                        if ev is not None:
                            cstream.wait_event(ev)
                        m_xyz_h = m_xyz.to("cpu", non_blocking=True)
                        c_xyz_h = c_xyz.to("cpu", non_blocking=True)
                        m_rgb_h = m_rgb.to("cpu", non_blocking=True)
                        c_rgb_h = c_rgb.to("cpu", non_blocking=True)
                        m_rad_h = m_rad.to("cpu", non_blocking=True)
                        c_rad_h = c_rad.to("cpu", non_blocking=True)
                        if static_payload is not None:
                            sx, sc, sr = static_payload
                            sx_h = sx.to("cpu", non_blocking=True)
                            sc_h = sc.to("cpu", non_blocking=True)
                            sr_h = sr.to("cpu", non_blocking=True)
                        else:
                            sx_h = sc_h = sr_h = None
                    cstream.synchronize()
                    xyz_c = np.concatenate(
                        [m_xyz_h.numpy().astype(np.float32), c_xyz_h.numpy().astype(np.float32)],
                        axis=0,
                    )
                    rgb_c = np.concatenate([m_rgb_h.numpy(), c_rgb_h.numpy()], axis=0)
                    rad_c = np.concatenate(
                        [m_rad_h.numpy().astype(np.float16), c_rad_h.numpy().astype(np.float16)],
                        axis=0,
                    )
                    if sx_h is not None:
                        np.savez(
                            self.wd / "static" / f"{tick_idx:05d}.npz",
                            xyz=sx_h.numpy().astype(np.float32),
                            rgb=sc_h.numpy(),
                            radius=sr_h.numpy().astype(np.float16),
                        )
                else:
                    xyz_c = np.concatenate(
                        [
                            m_xyz.cpu().numpy().astype(np.float32),
                            c_xyz.cpu().numpy().astype(np.float32),
                        ],
                        axis=0,
                    )
                    rgb_c = np.concatenate([m_rgb.cpu().numpy(), c_rgb.cpu().numpy()], axis=0)
                    rad_c = np.concatenate(
                        [
                            m_rad.cpu().numpy().astype(np.float16),
                            c_rad.cpu().numpy().astype(np.float16),
                        ],
                        axis=0,
                    )
                    if static_payload is not None:
                        sx, sc, sr = static_payload
                        np.savez(
                            self.wd / "static" / f"{tick_idx:05d}.npz",
                            xyz=sx.cpu().numpy().astype(np.float32),
                            rgb=sc.cpu().numpy(),
                            radius=sr.cpu().numpy().astype(np.float16),
                        )
                np.savez(
                    self.wd / "ticks" / f"{tick_idx:05d}.npz",
                    xyz=xyz_c,
                    rgb=rgb_c,
                    radius=rad_c,
                    T_we=t_we_c,
                    t=float(t),
                    scene_version=sc_ver,
                    t_ref=t_ref,
                )
            except BaseException as exc:  # noqa: BLE001
                self._error = exc
                raise
            finally:
                self._sem.release()

        self._last_fut = self._pool.submit(_write)

    def close(self, wait: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if wait and self._last_fut is not None:
                self._last_fut.result(timeout=self._io_timeout_s)
        finally:
            self._pool.shutdown(wait=wait, cancel_futures=not wait)
        if wait:
            # Last future and dedicated copy stream are no longer needed after a clean drain.
            self._last_fut = None
            self._copy_stream = None
        if self._error is not None:
            raise RuntimeError(f"world tick writer failed: {self._error}") from self._error


def save_final_world(save_world: str | Path, gmap, cfg: dict, log: logging.Logger) -> None:
    """Persist final visible static map and full archived drive map (`world_map.npz`)."""
    wd = Path(save_world).expanduser()
    wd.mkdir(parents=True, exist_ok=True)
    st = gmap.visible_static()
    static_tmp = wd / ".tmp_static.npz"
    np.savez(
        static_tmp,
        xyz=st.xyz.cpu().numpy().astype(np.float32),
        rgb=(st.rgb.clamp(0, 1) * 255).byte().cpu().numpy(),
        radius=st.radius.cpu().numpy().astype(np.float16),
        hfov_deg=float(cfg.get("hfov_deg", 75.0)),
        max_radius_px=int(cfg.get("max_radius_px", 5)),
        fill_holes=int(cfg.get("fill_holes", 2)),
        near=float(cfg.get("near_m", 2.0)),
    )
    os.replace(static_tmp, wd / "static.npz")
    log.info(f"world saved: {len(st)} static points -> {wd}")
    arc = gmap.archive_arrays()
    xyz_f = st.xyz.cpu().numpy().astype(np.float32)
    rgb_f = (st.rgb.clamp(0, 1) * 255).byte().cpu().numpy()
    rad_f = st.radius.cpu().numpy().astype(np.float16)
    if arc is not None and len(arc[0]):
        xyz_f, rgb_f, rad_f = (
            np.concatenate([a_, b_]) for a_, b_ in zip(arc, (xyz_f, rgb_f, rad_f))
        )
    world_tmp = wd / ".tmp_world_map.npz"
    np.savez(world_tmp, xyz=xyz_f, rgb=rgb_f, radius=rad_f)
    os.replace(world_tmp, wd / "world_map.npz")
    if getattr(gmap, "spatial_map", None) is not None or cfg.get("save_chunked_world", False):
        if getattr(gmap, "spatial_map", None) is None:
            gmap.attach_spatial_world(
                world_dir=str(wd),
                chunk_size_m=float(cfg.get("chunk_size_m", 32.0)),
                scene_id=str(cfg.get("scene_id", cfg.get("log_path", "world"))),
            )
            gmap.spatial_map.insert_world_points(
                xyz_f,
                rgb_f,
                rad_f,
                t_now=float(getattr(gmap, "_t_ins", 0.0)),
                build_lods=True,
            )
        dyn_meta = None
        dyn_rec = getattr(gmap, "dynamic_recorder", None)
        if dyn_rec is not None:
            if getattr(gmap, "spatial_map", None) is not None and hasattr(
                dyn_rec, "record_static_state"
            ):
                t_fin_ns = int(round(float(getattr(gmap, "_t_ins", 0.0)) * 1e9))
                if getattr(dyn_rec, "time_max_ns", None) is not None:
                    t_fin_ns = max(t_fin_ns, int(dyn_rec.time_max_ns))
                dyn_rec.record_static_state(t_fin_ns, gmap.spatial_map, force=True)
            from kineticworld.reconstruction.dynamic.persistence import DynamicWorldStore

            dyn_meta = DynamicWorldStore(wd).save_dynamic(
                dyn_rec,
                chunk_map=gmap.spatial_map,
                nonrigid_mgr=getattr(getattr(gmap, "objects", None), "nonrigid", None),
                next_obj_id=getattr(
                    getattr(getattr(gmap, "objects", None), "registry", None), "next_obj_id", None
                ),
            )
        if getattr(gmap, "residency_mgr", None) is not None:
            gmap.residency_mgr.flush_dirty_to_l3(build_lods=True)
        if getattr(gmap, "world_store", None) is not None:
            has_man = (
                getattr(gmap.world_store, "manifest_path", None) is not None
                and gmap.world_store.manifest_path.exists()
            )
            if getattr(gmap, "residency_mgr", None) is None or dyn_meta is not None or not has_man:
                keys_arg = (
                    [] if (getattr(gmap, "residency_mgr", None) is not None and has_man) else None
                )
                gmap.world_store.save_world(
                    gmap.spatial_map, keys=keys_arg, build_lods=True, dynamic_meta=dyn_meta
                )
    log.info(
        f"full map of the drive: {len(xyz_f)} points "
        f"({0 if arc is None else len(arc[0])} from the archive) -> {wd / 'world_map.npz'}"
    )


def save_training_pair(
    args,
    cfg: dict,
    ctx: FrameContext,
    state,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, object]:
    """Save held-out-camera `(render, target, ref, alpha, depth, json)` training pair."""
    vc = args.view_cam
    fs, fs_full = ctx.fs, ctx.fs_full
    W, H, K_t = ctx.W, ctx.H, ctx.K_t
    img, alpha_map, out = state.img, state.alpha_map, state.out
    pd = Path(args.pairs).expanduser()
    pd.mkdir(parents=True, exist_ok=True)
    ih = fs_full.images[vc].shape[0]
    ph = cv2.resize(
        fs_full.images[vc], (W, int(round(ctx.view_scale * ih))), interpolation=cv2.INTER_AREA
    )[ctx.view_y0 : ctx.view_y0 + H]
    if ph.shape[0] != H:
        return img, alpha_map, out

    st = str(pd / f"{fs.tick_idx:05d}")
    if args.pairs_shift > 0 or args.pairs_lift > 0:
        fin = torch.isfinite(out.depth) & (alpha_map > 0.5)
        d = torch.where(fin, out.depth, torch.full_like(out.depth, 300.0))
        ray = pixel_rays_torch(H, W, K_t)
        pc = (ray * d[..., None]).reshape(-1, 3)
        Twc = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float32, device=dev)
        T_cw_real = torch.tensor(
            se3_inv(ctx.T_we @ ctx.T_ego_cam_real), dtype=torch.float32, device=dev
        )
        wo = render(
            pc @ Twc[:3, :3].T + Twc[:3, 3],
            img.clamp(0, 1).reshape(-1, 3),
            (d / K_t[0, 0] * 0.75).reshape(-1),
            K_t,
            T_cw_real,
            W,
            H,
            max_radius_px=3,
            fill_holes=1,
            near=0.3,
        )
        wa = wo.alpha.clamp(0, 1)
        img = wo.rgb * wa[..., None] + img * (1 - wa[..., None])
        fa = render(
            pc[fin.reshape(-1)] @ Twc[:3, :3].T + Twc[:3, 3],
            torch.ones(int(fin.sum()), 3, device=dev),
            (d / K_t[0, 0] * 0.75).reshape(-1)[fin.reshape(-1)],
            K_t,
            T_cw_real,
            W,
            H,
            max_radius_px=3,
            fill_holes=1,
            near=0.3,
        )
        alpha_map = fa.alpha.clamp(0, 1)
        if args.pairs_lift > 0:
            img = torch.where(
                alpha_map[..., None] > 0.5,
                wo.rgb,
                torch.from_numpy(ph.copy()).to(dev).float() / 255,
            )
        out = type(out)(img, alpha_map, fa.depth, out.n_visible, out.n_fragments)

    cv2.imwrite(
        st + "_render.jpg",
        (img.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1],
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )
    cv2.imwrite(st + "_target.jpg", ph[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    rc = closest_camera(fs.images, fs.T_ego_cam, fs_full.T_ego_cam[vc][:3, 2])
    ref_crop = crop_resize_image(fs.images[rc], W, H)
    cv2.imwrite(st + "_ref.jpg", ref_crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(st + "_alpha.png", (alpha_map.clamp(0, 1) * 255).byte().cpu().numpy())
    np.save(
        st + "_depth.npy",
        F.interpolate(
            torch.where(torch.isfinite(out.depth), out.depth, torch.zeros_like(out.depth))[
                None, None
            ],
            scale_factor=0.25,
            mode="nearest",
        )[0, 0]
        .half()
        .cpu()
        .numpy(),
    )
    with open(st + ".json", "w") as fh:
        json.dump(
            {
                "tick": fs.tick_idx,
                "ts_ns": int(fs_full.image_ts_ns[vc]),
                "cam": vc,
                "hold_out": args.hold_out,
                "log": str(cfg.get("log_path")),
                "K": K_t.cpu().numpy().tolist(),
                "T_wc": (ctx.T_we @ ctx.T_ego_cam_real).tolist(),
                "shift": args.pairs_shift,
                "lift": args.pairs_lift,
                "scale": ctx.view_scale,
                "y0": ctx.view_y0,
            },
            fh,
        )
    return img, alpha_map, out


def dump_offline_tick(
    dump_dir: Path,
    ctx: FrameContext,
    img: torch.Tensor,
    state,
    ego_mask: torch.Tensor,
    vb_now: dict | None,
    max_radius_px: int = 5,
) -> None:
    """Save pre-refine render, depth, poses, and boxes for offline iteration (`--dump`)."""
    dev = img.device
    T_wc64 = torch.tensor(ctx.T_we @ ctx.T_ego_cam, dtype=torch.float64, device=dev)
    mm = render(
        torch.cat([state.mov_xyz_d, state.car_w]),
        torch.ones(state.mov_xyz_d.shape[0] + state.car_w.shape[0], 3, device=dev),
        torch.cat([state.mov_rad_d, state.car_rad]),
        ctx.K_t,
        ctx.T_cw,
        ctx.W,
        ctx.H,
        max_radius_px=max_radius_px,
        fill_holes=1,
        near=0.5,
    ).depth
    mover_px = torch.isfinite(mm) & (mm <= state.out.depth + 0.15)
    np.savez_compressed(
        dump_dir / f"{ctx.fs.tick_idx:05d}.npz",
        img=(img.clamp(0, 1) * 255).byte().cpu().numpy(),
        depth=state.out.depth.half().cpu().numpy(),
        T_wc=T_wc64.cpu().numpy(),
        K=ctx.K_t.cpu().numpy(),
        alpha=(state.alpha_map.clamp(0, 1) * 255).byte().cpu().numpy(),
        mover=mover_px.cpu().numpy(),
        T_ego_cam=ctx.T_ego_cam,
        t=ctx.t,
        ego=ego_mask.cpu().numpy(),
        **(
            {}
            if vb_now is None
            else {f"box_{k}": v_.cpu().numpy() for k, v_ in vb_now.items() if torch.is_tensor(v_)}
        ),
    )


class FrameRecorder:
    """Manages async HUD composition, periodic snapshots, video encoding, and OpenCV preview window."""

    def __init__(
        self, run: Path, cfg: dict, h, headless: bool, no_record: bool, prof, log: logging.Logger
    ):
        self.run = run
        self.cfg = cfg
        self.h = h
        self.headless = headless
        self.prof = prof
        self.writer = None
        self.output_size = recording_size(cfg)
        if not no_record:
            self.writer = VideoWriter(
                str(run / "demo.mp4"), h.tick_rate_hz * h.speed, self.output_size
            )
            log.info(
                f"video encoder: {self.writer.codec} | recording {self.output_size[0]}x{self.output_size[1]}"
            )
        if not headless:
            cv2.namedWindow("kineticworld", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("kineticworld", 1920, 1080)
        self.display_worker = ThreadPoolExecutor(max_workers=1)
        self.encode_worker = ThreadPoolExecutor(max_workers=1)
        self.composing = None
        self.encoding = None
        self.recording_failed = False
        self._pending_encode_exc: Exception | None = None
        self._closed = False
        self._io_timeout_s = float(cfg.get("recorder_timeout_s", 10.0))
        # Lazily allocate the two composite buffers only if a frame is displayed or encoded.
        # Headless engine-only sessions never consume a HUD canvas.
        self._canvas_pair = ()
        self._canvas_idx = 0
        self.log = log

    def _write_repeats(self, frame: np.ndarray, repeats: int) -> None:
        if self.writer is None or self.recording_failed:
            return
        try:
            for _ in range(repeats):
                self.writer.write(frame)
        except Exception as exc:  # noqa: BLE001
            self.recording_failed = True
            self._pending_encode_exc = exc
            self.log.warning("Video encoding fault isolated (recording disabled): %s", exc)

    def _compose_and_write(self, fs, img: np.ndarray, hud: dict, t0_ns: int) -> np.ndarray:
        t_start = time.perf_counter()
        if not self._canvas_pair:
            w, h = self.output_size
            self._canvas_pair = tuple(np.zeros((h, w, 3), np.uint8) for _ in range(2))
        buf = self._canvas_pair[self._canvas_idx]
        self._canvas_idx ^= 1
        frame = compose(
            fs,
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            hud,
            self.cfg.get("layout", "grid"),
            out_canvas=buf,
        )
        if frame.shape != (self.output_size[1], self.output_size[0], 3):
            raise RuntimeError(
                f"composed frame {frame.shape} does not match recording {self.output_size}"
            )
        self.prof.add("compose", (time.perf_counter() - t_start) * 1e3)
        snap_every = max(1, int(round(self.cfg.get("snapshot_every_s", 0.5) * self.h.tick_rate_hz)))
        if (not self.headless or self.writer is not None) and fs.tick_idx % snap_every == 0:
            (self.run / "snapshots").mkdir(exist_ok=True)
            cv2.imwrite(
                str(self.run / "snapshots" / f"{fs.tick_idx:05d}.jpg"),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
        if (
            self.writer is not None
            and not self.recording_failed
            and (fs.tick_ts_ns - (t0_ns or fs.tick_ts_ns)) / 1e9
            >= self.cfg.get("record_from_s", 0.0)
        ):
            if self.encoding is not None:
                self.encoding.result(timeout=self._io_timeout_s)
            self.encoding = self.encode_worker.submit(
                self._write_repeats, frame.copy(), 1 + fs.dropped_before
            )
        return frame

    def step(self, fs_full, img: np.ndarray, hud: dict, t0_ns: int, cam) -> bool:
        """Display the previous composed frame if any and submit the current one. Returns False to quit."""
        if self._pending_encode_exc is not None:
            exc = self._pending_encode_exc
            self._pending_encode_exc = None
            raise RuntimeError(f"video encode failure: {exc}") from exc
        # No video, window, snapshots, or consumer exists in an engine-only run.
        # Keep the normal output path unchanged, including injected writers in tests.
        if (
            self.headless
            and self.writer is None
            and self.composing is None
            and not self.recording_failed
        ):
            return True
        if self.composing is not None:
            frame = self.composing.result(timeout=self._io_timeout_s)
            if not self.headless:
                cv2.imshow("kineticworld", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return False
                cam.handle_key(key)
        self.composing = self.display_worker.submit(
            self._compose_and_write, fs_full, img, hud, t0_ns
        )
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        clean_compose = True
        clean_encode = True
        try:
            if self.composing is not None:
                self.composing.result(timeout=self._io_timeout_s)
        except Exception as exc:  # noqa: BLE001
            clean_compose = False
            self.log.warning("Display compose drain warning: %s", exc)
        try:
            if self.encoding is not None:
                self.encoding.result(timeout=self._io_timeout_s)
        except Exception as exc:  # noqa: BLE001
            clean_encode = False
            self.log.warning("Encode worker drain warning: %s", exc)
        self.display_worker.shutdown(wait=clean_compose, cancel_futures=not clean_compose)
        self.encode_worker.shutdown(wait=clean_encode, cancel_futures=not clean_encode)
        # Never release buffers that a timed-out worker may still be using.
        if clean_compose and clean_encode:
            self.composing = self.encoding = None
            self._canvas_pair = ()
        if self.writer is not None:
            try:
                self.writer.release()
            finally:
                self.writer = None
        if not self.headless:
            cv2.destroyAllWindows()


def finalize_run(
    run: Path,
    h,
    dev: torch.device,
    source,
    W: int,
    H: int,
    tick_wall: list[float],
    prof,
    n_static: int,
    n_dyn: int,
    log: logging.Logger,
    async_stats: dict | None = None,
    runtime_telemetry: dict | None = None,
    spatial_stats: dict | None = None,
    dynamic_stats: dict | None = None,
) -> None:
    """Write metrics.json and log run summary."""
    lat = prof.summary()
    metrics = {
        "log_id": h.log_id,
        "device": dev.type,
        "geometry": source.name,
        "render": [W, H],
        "tick_rate_hz": h.tick_rate_hz,
        "speed": h.speed,
        "achieved_rate_hz": float(1.0 / np.mean(tick_wall)) if tick_wall else 0.0,
        "harness": h.stats.summary(),
        "latency_ms": lat,
        "gaussians_final": {"static": n_static, "dynamic": n_dyn},
    }
    if async_stats is not None:
        metrics["async_geometry"] = dict(async_stats)
    if spatial_stats is not None:
        metrics["spatial_residency"] = dict(spatial_stats)
    if dynamic_stats is not None:
        metrics["p9_dynamic"] = dict(dynamic_stats)
    if dev.type == "cuda":
        mib = 1024 * 1024
        metrics["cuda_memory_mib"] = {
            "allocated": round(float(torch.cuda.max_memory_allocated(dev) / mib), 1),
            "reserved": round(float(torch.cuda.max_memory_reserved(dev) / mib), 1),
        }
    if runtime_telemetry is not None:
        metrics["p6_runtime"] = dict(runtime_telemetry)
    write_metrics(run, metrics)
    log.info(
        f"achieved {metrics['achieved_rate_hz']:.2f} Hz, "
        f"dropped {h.stats.ticks_dropped}/{h.stats.ticks_total}, "
        f"gaussians {n_static} static / {n_dyn} dynamic"
    )
    if "cuda_memory_mib" in metrics:
        cm = metrics["cuda_memory_mib"]
        log.info(
            f"  cuda_mem   allocated {cm['allocated']:6.1f} MiB  reserved {cm['reserved']:6.1f} MiB"
        )
    if async_stats is not None:
        log.info(
            f"  async_geo  enabled {async_stats.get('enabled', False)}  "
            f"consumed {async_stats.get('consumed', 0)}  skipped {async_stats.get('skipped', 0)}  "
            f"age_max {async_stats.get('age_max_ms', 0.0):.1f} ms"
        )
    if runtime_telemetry is not None:
        rt_r = runtime_telemetry.get("rates_hz", {})
        rt_c = runtime_telemetry.get("counts", {})
        rt_s = runtime_telemetry.get("lifecycle", {})
        rt_res = runtime_telemetry.get("resources", {})
        log.info(
            f"  p6_runtime state {rt_s.get('state_final', 'UNKNOWN')}  "
            f"pub_hz {rt_r.get('published_geometry_hz', 0.0):.2f}  "
            f"steady_fps {rt_r.get('steady_state_render_fps', 0.0):.2f}  "
            f"new_fps {rt_r.get('newly_rendered_scene_fps', 0.0):.2f}  "
            f"pose_fps {rt_r.get('pose_predicted_render_fps', 0.0):.2f}  "
            f"interp_fps {rt_r.get('interpolated_display_fps', 0.0):.2f}  "
            f"stale_rej {rt_c.get('stale_rejections', 0)}  "
            f"timeouts {rt_c.get('timeouts', 0)}  "
            f"degraded {rt_s.get('degraded_count', 0)}  "
            f"cpu_peak {rt_res.get('cpu_rss_peak_mib', 0.0):.1f} MiB"
        )
    for k, v in lat.items():
        log.info(f"  {k:<10s} p50 {v['p50']:6.1f}  p95 {v['p95']:6.1f}  max {v['max']:6.1f} ms")
    if getattr(source, "fused_hist", None):
        fh = source.fused_hist
        log.info(
            f"tsdf: fused depth used for {100 * np.mean(fh):.0f} % of valid pixels "
            f"(first {100 * fh[0]:.0f} %, last {100 * fh[-1]:.0f} %)"
        )
    if getattr(source, "cam_gain_eff", None) or getattr(source, "cam_gain", None):
        log.info(
            "camera gains: "
            + ", ".join(
                f"{c}: {[round(float(x), 3) for x in g]}" for c, g in source.cam_gain.items()
            )
        )
    log.info(f"run dir: {run}")
