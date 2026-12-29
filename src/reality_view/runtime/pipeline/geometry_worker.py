"""Geometry update worker: updates StreamingGaussianMap, auxiliary layers, and optional diagnostics."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from reality_view.rendering.composition.cleanup import ground_offset
from reality_view.rendering.composition.projective_texture import TextureViews
from reality_view.runtime.pipeline.causal import CausalEnforcer, CausalInputSnapshot
from reality_view.runtime.pipeline.snapshot import (
    SceneSnapshot,
    VehicleBoxesSnapshot,
    _freeze_last_views,
    validate_scene_snapshot,
)
from reality_view.runtime.pipeline.transaction import MapTransaction, TransactionConflictError
from reality_view.runtime.pipeline.types import SceneAddons
from reality_view.mapping.stream_map import Gaussians


class GeometryUpdater:
    """Runs causal geometry estimation and map updates (on worker thread or synchronously)."""

    def __init__(
        self,
        source,
        gmap,
        cfg: dict,
        dev: torch.device,
        prof,
        sync,
        addons: SceneAddons | None = None,
        log: logging.Logger | None = None,
        io_lock: threading.Lock | None = None,
    ):
        addons = addons or SceneAddons()
        self.source = source
        self.gmap = gmap
        self.cfg = cfg
        self.dev = dev
        self.prof = prof
        self.sync = sync
        self.sky_pano = addons.sky_pano
        self.mosaic = addons.mosaic
        self.completion = addons.completion
        self.tex_memory = addons.tex_memory
        self.log = log or logging.getLogger("live")
        self.io_lock = io_lock
        max_extrap = float(cfg.get("max_extrapolation_s", 0.5)) if cfg else 0.5
        self.enforcer = CausalEnforcer(max_extrapolation_s=max_extrap)
        self.last_report: dict | None = None
        self._txn_lock = threading.Lock()
        self._open_txns: dict[int, MapTransaction] = {}
        self._commit_count = 0
        self._rollback_count = 0
        self.gpu_arbiter = None
        self._geo_stream = (
            torch.cuda.Stream(device=dev, priority=0)
            if (
                dev.type == "cuda"
                and torch.cuda.is_available()
                and os.environ.get("RV_GEO_DEDICATED_STREAM", "1") == "1"
            )
            else None
        )

    def has_open_txn(self) -> bool:
        with self._txn_lock:
            return any(not txn.is_terminal() for txn in self._open_txns.values())

    def finalize_txn_for_input(self, input_version: int | None, accepted: bool) -> bool:
        """Finalize deferred MapTransaction outside SceneSnapshot, clearing all CoW checkpoints."""
        if input_version is None:
            return False
        with self._txn_lock:
            txn = self._open_txns.pop(int(input_version), None)
            if txn is None or txn.is_terminal():
                return False
            if accepted:
                try:
                    txn.commit()
                    self._commit_count += 1
                    return False
                except Exception:
                    self._rollback_count += 1
                    raise
            did_rb = txn.rollback()
            if did_rb:
                self._rollback_count += 1
            return did_rb

    def finalize_txn(self, txn: Any, accepted: bool) -> bool:
        """Backward-compatible wrapper finalizing by txn object or input_version int."""
        if isinstance(txn, int):
            return self.finalize_txn_for_input(txn, accepted=accepted)
        if isinstance(txn, MapTransaction):
            return self.finalize_txn_for_input(txn.input_version, accepted=accepted)
        if isinstance(txn, dict) and "input_version" in txn:
            return self.finalize_txn_for_input(txn["input_version"], accepted=accepted)
        return False

    @staticmethod
    def _validate_source_tensors(static, dyn_obs) -> None:
        if static is not None and len(static) > 0:
            if not (
                bool(torch.isfinite(static.xyz).all())
                and bool(torch.isfinite(static.rgb).all())
                and bool(torch.isfinite(static.radius).all())
            ):
                raise ValueError("GeometrySource emitted non-finite static Gaussians")
        if dyn_obs is not None:
            if isinstance(dyn_obs, tuple) and len(dyn_obs) >= 3:
                pw, rgb, rad = dyn_obs[:3]
                if len(pw) > 0 and not (
                    bool(torch.isfinite(pw).all())
                    and bool(torch.isfinite(rgb).all())
                    and bool(torch.isfinite(rad).all())
                ):
                    raise ValueError("GeometrySource emitted non-finite dynamic observations")
            elif getattr(dyn_obs, "xyz", None) is not None and len(dyn_obs) > 0:
                if not (
                    bool(torch.isfinite(dyn_obs.xyz).all())
                    and bool(torch.isfinite(dyn_obs.rgb).all())
                    and bool(torch.isfinite(dyn_obs.radius).all())
                ):
                    raise ValueError("GeometrySource emitted non-finite transient Gaussians")

    def _log_box_debug(self, fs, boxes, dyn_obs, ego: torch.Tensor, t_ref: float) -> None:
        if not (os.environ.get("RV_DBG_BOX") and len(boxes)):
            return
        d_ = (boxes.c - ego).norm(dim=1)
        k_ = int(torch.argmin(torch.where(boxes.v.norm(dim=1) > 2.0, d_, torch.full_like(d_, 1e9))))
        pw_, _, _, b_, to_ = dyn_obs
        m_ = b_ == k_
        fwd = boxes.v[k_] / boxes.v[k_].norm().clamp(min=1e-3)
        c_now = boxes.c[k_] + boxes.v[k_] * float(t_ref - boxes.t_ref)
        mem = self.gmap.objects.gather(t_ref)
        tid_ = self.gmap.objects.ids[boxes.uuids[k_]]
        mm = self.gmap.objects.tid == tid_
        self.log.info(
            f"[box] tick {fs.tick_idx} age {1e3 * (t_ref - boxes.t_ref):.0f} ms "
            f"speed {float(boxes.v[k_].norm()):.1f} n_obs {int(m_.sum())} "
            f"obs-along {float(((pw_[m_] - c_now) @ fwd).median()) if bool(m_.any()) else float('nan'):.2f} "
            f"obs_dt {1e3 * float((to_[m_].double() - t_ref).median()) if bool(m_.any()) else float('nan'):.0f} ms "
            f"mem-along {float(((mem.xyz[mm] - c_now) @ fwd).median()) if bool(mm.any()) else float('nan'):.2f} "
            f"n_mem {int(mm.sum())}"
        )

    def _dump_obj_debug(self, fs, boxes, dyn_obs, ego: torch.Tensor, t_ref: float) -> None:
        if not (os.environ.get("RV_DBG_OBJ") and fs.tick_idx % 5 == 0 and len(boxes)):
            return
        o_ = self.gmap.objects
        os.makedirs(os.environ["RV_DBG_OBJ"], exist_ok=True)
        pw_, rgb_, _, b_, to_ = dyn_obs
        np.savez(
            f"{os.environ['RV_DBG_OBJ']}/{fs.tick_idx:05d}.npz",
            local=o_.local.cpu().numpy(),
            tid=o_.tid.cpu().numpy(),
            t_seen=o_.t_seen.cpu().numpy(),
            rgb=o_.rgb.cpu().numpy(),
            uuids=np.array(boxes.uuids),
            btid=np.array([o_.ids[u] for u in boxes.uuids]),
            half=boxes.half.cpu().numpy(),
            c=boxes.c.cpu().numpy(),
            v=boxes.v.cpu().numpy(),
            R=boxes.R.cpu().numpy(),
            bt=boxes.t_ref,
            t_ref=t_ref,
            ego=ego.cpu().numpy(),
            obs_pw=pw_.cpu().numpy(),
            obs_b=b_.cpu().numpy(),
            obs_t=to_.cpu().numpy(),
            obs_rgb=rgb_.cpu().numpy(),
        )

    def _dump_bev_debug(self, fs, ego: torch.Tensor) -> None:
        if not (os.environ.get("RV_DBG_BEV") and fs.tick_idx % 20 == 0 and len(self.gmap.static)):
            return
        gmap, dev = self.gmap, self.dev
        gg = gmap.debug_gates()
        xy = ((gmap.static.xyz[:, :2] - ego[:2]) / 0.1 + 400).long()
        okb = (xy >= 0).all(1) & (xy < 800).all(1) & ((gmap.static.xyz[:, 2] - ego[2]).abs() < 0.6)
        bev = torch.zeros(800, 800, 3, device=dev)
        col_ = gmap.static.rgb.clone()
        col_[~gg["obs"]] = torch.tensor([1.0, 0.2, 0.2], device=dev)[[2, 1, 0]]
        col_[gg["obs"] & ~gg["persist"]] = torch.tensor([1.0, 0.0, 0.0], device=dev)
        col_[gg["obs"] & gg["persist"] & ~gg["dense"]] = torch.tensor([0.0, 1.0, 0.0], device=dev)
        zo = torch.argsort(gmap.static.xyz[okb, 2])
        bev[xy[okb][zo, 1], xy[okb][zo, 0]] = col_[okb][zo]
        Path(os.environ["RV_DBG_BEV"]).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            f"{os.environ['RV_DBG_BEV']}/bev_{fs.tick_idx:05d}.jpg",
            (bev.flip(0).cpu().numpy()[..., ::-1] * 255).astype(np.uint8),
        )
        print(f"bev lvl {torch.bincount(gmap._lvl_ok(), minlength=7).tolist()}", flush=True)
        print(
            f"bev {fs.tick_idx}: stored {len(gmap.static)} hidden obs {int((~gg['obs']).sum())} "
            f"persist {int((gg['obs'] & ~gg['persist']).sum())} "
            f"sparse {int((gg['obs'] & gg['persist'] & ~gg['dense']).sum())}",
            flush=True,
        )

    def run(self, fs, deferred_commit: bool = False):
        """Execute one single-writer causal MapTransaction cleanly separated from SceneSnapshot."""
        with self._txn_lock:
            stale_open = [k for k, t in self._open_txns.items() if not t.is_terminal()]
            if stale_open:
                raise TransactionConflictError(
                    f"Single-writer map protocol violation: previous txn(s) {stale_open} not finalized"
                )
            t_start = time.perf_counter()
            prof_geo = bool(os.environ.get("RV_PROF_GEO"))
            t_lap = [t_start]
            dev, gmap, source, cfg = self.dev, self.gmap, self.source, self.cfg
            causal_fs = None
            if fs is not None:
                causal_fs = (
                    fs
                    if isinstance(fs, CausalInputSnapshot)
                    else CausalInputSnapshot.from_frameset(fs)
                )
                if getattr(causal_fs, "causal_view", None) is not None:
                    causal_fs.causal_view.freeze_inputs(freeze_lidar=True)
                self.enforcer.validate_input(causal_fs)

            in_ver = int(causal_fs.input_version) if causal_fs is not None else -id(fs)
            tick_id = (
                int(causal_fs.tick_id) if causal_fs is not None else int(getattr(fs, "tick_idx", 0))
            )

            # Capture lightweight CoW checkpoints before any mutation
            gmap_ckpt = (
                gmap.begin_transaction()
                if hasattr(gmap, "begin_transaction")
                else (gmap.checkpoint() if hasattr(gmap, "checkpoint") else None)
            )
            src_ckpt = source.checkpoint() if hasattr(source, "checkpoint") else None
            src_go_fallback = float(getattr(source, "ground_off", 0.0))
            sky_ckpt = self.sky_pano.checkpoint() if hasattr(self.sky_pano, "checkpoint") else None
            mos_ckpt = self.mosaic.checkpoint() if hasattr(self.mosaic, "checkpoint") else None
            comp_ckpt = (
                self.completion.checkpoint() if hasattr(self.completion, "checkpoint") else None
            )
            tex_ckpt = (
                self.tex_memory.checkpoint() if hasattr(self.tex_memory, "checkpoint") else None
            )

            def _rollback_all() -> None:
                if src_ckpt is not None and hasattr(source, "restore"):
                    source.restore(src_ckpt)
                elif hasattr(source, "ground_off"):
                    source.ground_off = src_go_fallback
                if gmap_ckpt is not None and hasattr(gmap, "restore"):
                    if self.io_lock is not None:
                        with self.io_lock:
                            gmap.restore(gmap_ckpt)
                    else:
                        gmap.restore(gmap_ckpt)
                if sky_ckpt is not None and hasattr(self.sky_pano, "restore"):
                    self.sky_pano.restore(sky_ckpt)
                if mos_ckpt is not None and hasattr(self.mosaic, "restore"):
                    self.mosaic.restore(mos_ckpt)
                if comp_ckpt is not None and hasattr(self.completion, "restore"):
                    self.completion.restore(comp_ckpt)
                if tex_ckpt is not None and hasattr(self.tex_memory, "restore"):
                    self.tex_memory.restore(tex_ckpt)

            def _commit_all() -> None:
                if hasattr(gmap, "commit_transaction"):
                    gmap.commit_transaction()
                rec = getattr(gmap, "dynamic_recorder", None)
                if (
                    rec is not None
                    and snap is not None
                    and getattr(snap, "dynamic_scene", None) is not None
                ):
                    rec.record_snapshot(
                        snap.dynamic_scene,
                        store=getattr(getattr(gmap, "objects", None), "store", None),
                        spatial_map=getattr(gmap, "spatial_map", None),
                    )

            txn = MapTransaction(in_ver, tick_id, rollback_fn=_rollback_all, commit_fn=_commit_all)
            txn.mark_staged()

            def lap(name: str) -> None:
                arb = getattr(self, "gpu_arbiter", None)
                if arb is not None:
                    arb.checkpoint(dev)
                if prof_geo:
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    now = time.perf_counter()
                    self.prof.add("geo_" + name, (now - t_lap[0]) * 1e3)
                    t_lap[0] = now

            def _run_body():
                nonlocal map_snap, gc, t_ref, tex, t_ref_ns, lock_wait_s, gpu_sync_ms, snap_build_ms, snap, geo_ms
                t_lap[0] = time.perf_counter()
                upd = source.update(causal_fs if causal_fs is not None else fs)
                lap("source")
                if upd is not None:
                    static, dyn_obs, boxes, t_ref = upd
                    if causal_fs is not None:
                        t_ref_ns = self.enforcer.validate_source_output(
                            causal_fs, static, dyn_obs, boxes, float(t_ref)
                        )
                    else:
                        t_ref_ns = int(round(float(t_ref) * 1e9))
                    self._validate_source_tensors(static, dyn_obs)
                    fs_ref = causal_fs if causal_fs is not None else fs
                    ego = torch.tensor(
                        fs_ref.T_world_ego_at_tick[:3, 3], dtype=torch.float32, device=dev
                    )

                    def _apply_map_updates() -> None:
                        nonlocal map_snap, gc
                        if cfg.get("ground_from_map", False) and len(getattr(gmap, "static", ())):
                            o_ = ground_offset(gmap.static.xyz, fs_ref.T_world_ego_at_tick)
                            if o_ is not None:
                                prev_off = float(getattr(source, "ground_off", 0.0))
                                source.ground_off = (
                                    float(o_)
                                    if prev_off == 0.0
                                    else 0.7 * prev_off + 0.3 * float(o_)
                                )
                        if boxes is None:
                            gmap.carve_near(dyn_obs.xyz)
                            if getattr(source, "last_views", None) is not None:
                                n_carved = gmap.carve_free_space(
                                    source.last_views,
                                    confirm=cfg.get("carve_confirm", 2),
                                    ratio=cfg.get("carve_ratio", 0.96),
                                )
                                if os.environ.get("RV_DBG_CARVE"):
                                    self.log.info(
                                        f"free-space carve: {n_carved} removed, "
                                        f"ghost-pending {int((gmap.n_ghost > 0).sum())}, map {len(gmap.static)}"
                                    )
                            gmap.insert_static(static, t_ref)
                            gmap.set_transient(dyn_obs, t_now_ns=t_ref_ns)
                        else:
                            if len(boxes):
                                rec = cfg.get("carve_ground_recent_s")
                                if rec:
                                    rec_f = float(rec)
                                    gmap.carve(
                                        lambda xyz: boxes.carve_mask(
                                            xyz,
                                            t_ref,
                                            t_seen=gmap.t_seen,
                                            body_margin=0.15,
                                            shadow_margin=source.shadow_margin,
                                            recent_s=rec_f,
                                        )
                                    )
                                else:
                                    gmap.carve(
                                        lambda xyz: boxes.carve_mask(
                                            xyz, t_ref, shadow_margin=source.shadow_margin
                                        )
                                    )
                            lap("carve_boxes")
                            n_fs = gmap.carve_free_space(source.last_views)
                            if cfg.get("sky_vote", False):
                                gmap.sky_vote(source.last_views)
                            lap("carve_free")
                            if os.environ.get("RV_DBG_CARVE"):
                                self.log.info(
                                    f"[oracle] free-space carve {n_fs}, map {len(gmap.static)}"
                                )
                            build_sp_lods = bool(
                                cfg.get("adaptive_lod", False) or cfg.get("build_chunk_lods", False)
                            )
                            if getattr(source, "started_moving", None):
                                from reality_view.reconstruction.gaussian.oracle import (
                                    inside_any_box,
                                )

                                gmap.carve(lambda xyz: inside_any_box(xyz, source.started_moving))
                                if (
                                    getattr(gmap, "spatial_map", None) is not None
                                    and getattr(gmap, "static_protector", None) is not None
                                ):
                                    from reality_view.reconstruction.dynamic.separation import (
                                        SelectiveCarveEvent,
                                    )

                                    sm_poses = tuple(
                                        (
                                            np.asarray(c, dtype=np.float32),
                                            np.asarray(R, dtype=np.float32),
                                            np.asarray(h, dtype=np.float32),
                                        )
                                        for c, R, h in source.started_moving
                                    )
                                    sm_ev = SelectiveCarveEvent(
                                        obj_id=0,
                                        source_uid="started_moving",
                                        first_seen_ts_ns=max(0, int(t_ref_ns) - 60_000_000_000),
                                        move_start_ts_ns=int(t_ref_ns),
                                        poses_xyz_R_half=sm_poses,
                                        confidence=0.95,
                                        side_margin_m=0.20,
                                        floor_clear_m=0.14,
                                    )
                                    gmap.static_protector.apply_carve_events(
                                        gmap, [sm_ev], build_lods=build_sp_lods, carve_active=False
                                    )
                            n0 = len(gmap.static)
                            gmap.insert_static(
                                static, t_ref, ground_z=float(fs_ref.T_world_ego_at_tick[2, 3])
                            )
                            lap("insert")
                            n1 = len(gmap.static)
                            try:
                                gmap.update_objects(
                                    boxes,
                                    dyn_obs,
                                    t_ref,
                                    views=getattr(source, "last_views", None),
                                    ego_pos=ego.detach().cpu().numpy(),
                                    build_spatial_lods=build_sp_lods,
                                )
                            except TypeError:
                                gmap.update_objects(boxes, dyn_obs, t_ref)
                            self._log_box_debug(fs_ref, boxes, dyn_obs, ego, t_ref)
                            self._dump_obj_debug(fs_ref, boxes, dyn_obs, ego, t_ref)
                            if getattr(source, "change_detect", False):
                                lt = getattr(source, "last_transient", None)
                                lt_eff = (
                                    lt
                                    if lt is not None
                                    else Gaussians(
                                        torch.zeros(0, 3, device=dev),
                                        torch.zeros(0, 3, device=dev),
                                        torch.zeros(0, device=dev),
                                    )
                                )
                                try:
                                    gmap.set_transient(lt_eff, t_now_ns=t_ref_ns)
                                except TypeError:
                                    gmap.set_transient(lt_eff)
                            lap("objects")
                        gmap.cull(ego, t_ref)
                        if os.environ.get("RV_DBG_CARVE") and boxes is not None:
                            self.log.info(
                                f"[map] before insert {n0}, +{len(static)} obs -> {n1}, after cull {len(gmap.static)}"
                            )
                        lap("cull")
                        gc = gmap.ground_color(ego)
                        if getattr(gmap, "spatial_map", None) is not None and (
                            cfg.get("spatial_streaming", False) or cfg.get("spatial_world", False)
                        ):
                            gmap.sync_static_to_spatial(
                                g_delta=None,
                                t_now=t_ref,
                                build_lods=bool(
                                    cfg.get("adaptive_lod", False)
                                    or cfg.get("build_chunk_lods", False)
                                ),
                            )
                        map_snap = gmap.snapshot()
                        self._dump_bev_debug(fs_ref, ego)
                        lap("snapshot")

                    if self.io_lock is not None:
                        t_req = time.perf_counter()
                        with self.io_lock:
                            lock_wait_s += time.perf_counter() - t_req
                            prev_mem_lock = getattr(gmap, "_mem_lock", None)
                            gmap._mem_lock = None
                            try:
                                _apply_map_updates()
                            finally:
                                gmap._mem_lock = prev_mem_lock
                    else:
                        _apply_map_updates()

                    if self.sky_pano is not None:
                        self.sky_pano.update(
                            fs_ref,
                            getattr(source, "last_views", None),
                            gains=(
                                getattr(source, "cam_gain_eff", None)
                                or getattr(source, "cam_gain", None)
                            ),
                        )
                    if self.mosaic is not None:
                        self.mosaic.update(
                            getattr(source, "last_views", None),
                            float(fs_ref.T_world_ego_at_tick[2, 3]),
                            fs_ref.T_world_ego_at_tick[:3, 3],
                        )
                    lap("sky")
                    need_tex = bool(cfg.get("projective_texture", True))
                    g_tref = map_snap.gather(t_ref)[0] if need_tex else None
                    if (
                        self.completion is not None
                        and getattr(source, "vehicle_boxes", None) is not None
                    ):
                        vb0 = source.vehicle_boxes
                        tb0 = float(getattr(source, "vehicle_boxes_t", t_ref))
                        dt_vb, _ = self.enforcer.bound_extrapolation(
                            int(round(tb0 * 1e9)), t_ref_ns, allow_negative_skew_s=0.5
                        )
                        vb_adv = dict(vb0, c=vb0["c"] + vb0["v"] * float(dt_vb))
                        if g_tref is not None:
                            g_comp = g_tref
                            if (
                                g_tref.xyz.is_cuda
                                and len(g_tref.xyz) > 0
                                and len(vb_adv["c"]) > 0
                                and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1"
                            ):
                                from reality_view.native.cuda_boxes_ops import cuda_boxes_aabb_mask

                                near_m = cuda_boxes_aabb_mask(
                                    g_tref.xyz, vb_adv["c"], vb_adv["R"], vb_adv["half"], pad=1.5
                                )
                                if near_m is not None:
                                    n_idx = torch.nonzero(near_m, as_tuple=False).squeeze(1)
                                    g_comp = Gaussians(
                                        g_tref.xyz[n_idx], g_tref.rgb[n_idx], g_tref.radius[n_idx]
                                    )
                        else:
                            # Gather dynamic/transient without copying full 4M-pt static tensor first
                            dyn_only_g = (
                                map_snap.gather_dynamic(t_ref)[0]
                                if hasattr(map_snap, "gather_dynamic")
                                else None
                            )
                            st_g = map_snap.static
                            if (
                                st_g.xyz.is_cuda
                                and len(vb_adv["c"]) > 0
                                and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1"
                            ):
                                from reality_view.native.cuda_boxes_ops import cuda_boxes_aabb_mask

                                parts_xyz, parts_rgb, parts_rad = [], [], []
                                for sub_g in (
                                    (st_g, dyn_only_g)
                                    if dyn_only_g is not None
                                    else (map_snap.gather(t_ref)[0],)
                                ):
                                    if sub_g is None or len(sub_g.xyz) == 0:
                                        continue
                                    nm = cuda_boxes_aabb_mask(
                                        sub_g.xyz, vb_adv["c"], vb_adv["R"], vb_adv["half"], pad=1.5
                                    )
                                    if nm is not None:
                                        idx_s = torch.nonzero(nm, as_tuple=False).squeeze(1)
                                        if idx_s.numel() > 0:
                                            parts_xyz.append(sub_g.xyz[idx_s])
                                            parts_rgb.append(sub_g.rgb[idx_s])
                                            parts_rad.append(sub_g.radius[idx_s])
                                    else:
                                        parts_xyz.append(sub_g.xyz)
                                        parts_rgb.append(sub_g.rgb)
                                        parts_rad.append(sub_g.radius)
                                if parts_xyz:
                                    g_comp = Gaussians(
                                        torch.cat(parts_xyz),
                                        torch.cat(parts_rgb),
                                        torch.cat(parts_rad),
                                    )
                                else:
                                    z3 = torch.zeros((0, 3), dtype=torch.float32, device=dev)
                                    g_comp = Gaussians(
                                        z3,
                                        z3.clone(),
                                        torch.zeros((0,), dtype=torch.float32, device=dev),
                                    )
                            else:
                                g_tref = map_snap.gather(t_ref)[0]
                                g_comp = g_tref
                        self.completion.update(
                            vb_adv,
                            g_comp,
                            t_ref,
                            views=getattr(source, "last_views", None),
                        )
                    lap("completion")
                    if need_tex:
                        if g_tref is None:
                            g_tref = map_snap.gather(t_ref)[0]
                        tex = TextureViews.from_map(fs_ref, g_tref, dev)
                        if self.tex_memory is not None:
                            self.tex_memory.push(t_ref, tex)
                            tex = self.tex_memory.combined(t_ref, tex)

                if self.sync is not None:
                    if self.io_lock is not None:
                        t_req = time.perf_counter()
                        with self.io_lock:
                            lock_wait_s += time.perf_counter() - t_req
                            t_gs = time.perf_counter()
                            self.sync()
                            gpu_sync_ms = (time.perf_counter() - t_gs) * 1e3
                    else:
                        t_gs = time.perf_counter()
                        self.sync()
                        gpu_sync_ms = (time.perf_counter() - t_gs) * 1e3
                elif self._geo_stream is not None:
                    # Stream-local synchronize ensures all geo_stream tensors are ready without stalling render stream!
                    t_gs = time.perf_counter()
                    self._geo_stream.synchronize()
                    gpu_sync_ms = (time.perf_counter() - t_gs) * 1e3

                arb_delta_s = (
                    max(0.0, ((arb.geo_yield_wait_ms - arb_t0) / 1e3)) if arb is not None else 0.0
                )
                geo_ms = max(0.0, (time.perf_counter() - t_start - lock_wait_s - arb_delta_s) * 1e3)
                if map_snap is not None:
                    t_sb = time.perf_counter()
                    cuda_ev = None
                    if dev.type == "cuda" and torch.cuda.is_available():
                        cuda_ev = torch.cuda.Event()
                        cuda_ev.record(
                            self._geo_stream
                            if self._geo_stream is not None
                            else torch.cuda.current_stream(dev)
                        )
                    vb_raw = getattr(source, "vehicle_boxes", None)
                    raw_vb_t = getattr(source, "vehicle_boxes_t", None)
                    vb_t = float(t_ref if raw_vb_t is None else raw_vb_t)
                    vb_snap = VehicleBoxesSnapshot.from_dict(vb_raw, t_ref=vb_t)
                    raw_gains = getattr(source, "cam_gain_eff", None) or getattr(
                        source, "cam_gain", None
                    )
                    cam_gains = (
                        {c: g.detach().clone() for c, g in raw_gains.items()} if raw_gains else None
                    )
                    t_corr = getattr(source, "T_corr", None)
                    pose_corr = None
                    if t_corr is not None:
                        pose_corr = np.asarray(t_corr, dtype=np.float64).copy()
                        pose_corr.setflags(write=False)
                    snap_build_ms = (time.perf_counter() - t_sb) * 1e3
                    finish_wall_s = time.perf_counter()
                    sp_map = getattr(gmap, "spatial_map", None)
                    spatial_enabled = bool(
                        cfg.get("spatial_streaming", False) or cfg.get("spatial_world", False)
                    )
                    spatial_scene = (
                        sp_map.staging_snapshot(t_ref_ns=t_ref_ns)
                        if (sp_map is not None and spatial_enabled)
                        else None
                    )
                    dyn_scene = (
                        gmap.objects.build_dynamic_snapshot(
                            scene_version=0,
                            input_version=causal_fs.input_version if causal_fs is not None else 0,
                            t_ref_ns=t_ref_ns,
                            t_ref=float(t_ref),
                            symmetry=bool(cfg.get("symmetry", False)),
                            max_extrapolation_s=float(cfg.get("max_extrapolation_s", 0.5)),
                        )
                        if hasattr(getattr(gmap, "objects", None), "build_dynamic_snapshot")
                        else None
                    )
                    snap = SceneSnapshot(
                        scene_version=0,
                        input_version=causal_fs.input_version if causal_fs is not None else 0,
                        tick_id=tick_id,
                        t_ref_ns=t_ref_ns,
                        t_ref=float(t_ref),
                        source_name=str(getattr(source, "name", "unknown")),
                        map_snap=map_snap,
                        boxes=boxes,
                        vehicle_boxes=vb_snap,
                        completion=(
                            self.completion.snapshot() if self.completion is not None else None
                        ),
                        sky_pano=self.sky_pano.snapshot() if self.sky_pano is not None else None,
                        mosaic=self.mosaic.snapshot() if self.mosaic is not None else None,
                        ground_rgb=gc,
                        tex_views=tex,
                        tex_history_slots=(
                            len(self.tex_memory.slots) if self.tex_memory is not None else 0
                        ),
                        pose_correction=pose_corr,
                        cam_gains=cam_gains,
                        last_views=_freeze_last_views(getattr(source, "last_views", None)),
                        ground_off=float(getattr(source, "ground_off", 0.0)),
                        compute_ms=geo_ms,
                        lock_wait_ms=lock_wait_s * 1e3,
                        gpu_sync_ms=gpu_sync_ms,
                        build_ms=snap_build_ms,
                        cuda_ready_event=cuda_ev,
                        created_wall_s=finish_wall_s,
                        worker_start_wall_s=t_start,
                        worker_finish_wall_s=finish_wall_s,
                        chunk_map_version=(
                            int(spatial_scene.map_version)
                            if spatial_scene is not None
                            else int(getattr(sp_map, "version", 0))
                        ),
                        lod_mode=str(cfg.get("lod_mode", "quality_preserving")),
                        spatial_scene=spatial_scene,
                        dynamic_scene=dyn_scene,
                    )
                    hor_ns = causal_fs.horizon_ns if causal_fs is not None else None
                    self.enforcer.validate_scene_causality(snap, max_horizon_ns=hor_ns, gmap=gmap)
                    val_errs = validate_scene_snapshot(snap, max_horizon_ns=hor_ns)
                    if val_errs:
                        raise ValueError("snapshot validation failed: " + "; ".join(val_errs))
                    txn.mark_validated()

            try:
                snap = map_snap = gc = t_ref = tex = None
                t_ref_ns = 0
                lock_wait_s = 0.0
                arb_wait_s = 0.0
                gpu_sync_ms = 0.0
                snap_build_ms = 0.0
                geo_ms = 0.0
                arb = getattr(self, "gpu_arbiter", None)
                if arb is not None:
                    source._gpu_arbiter = arb
                    if getattr(source, "fusion", None) is not None:
                        source.fusion._gpu_arbiter = arb
                if arb is not None and arb.enabled and hasattr(source, "prepare_cpu"):
                    source.prepare_cpu(causal_fs if causal_fs is not None else fs)
                arb_t0 = arb.geo_yield_wait_ms if arb is not None else 0.0
                arb_ctx = arb.geo_slice() if arb is not None else contextlib.nullcontext()
                with arb_ctx:
                    if self._geo_stream is not None:
                        with torch.cuda.stream(self._geo_stream):
                            _run_body()
                    else:
                        _run_body()
                if arb is not None:
                    arb_wait_s = max(0.0, (arb.geo_yield_wait_ms - arb_t0) / 1e3)
                    lock_wait_s += arb_wait_s

                if snap is not None and deferred_commit:
                    self._open_txns[in_ver] = txn
                elif snap is not None:
                    txn.commit()
                    self._commit_count += 1
                else:
                    # Empty source update: cleanly roll back / finalize without leaving open txn
                    txn.rollback()
            except Exception:
                self._open_txns.pop(in_ver, None)
                if txn.rollback():
                    self._rollback_count += 1
                raise
            finally:
                # Explicitly clear local CoW ckpt refs once txn reaches terminal state so committed/aborted txns retain 0 refs.
                if txn.is_terminal():
                    gmap_ckpt = src_ckpt = sky_ckpt = mos_ckpt = comp_ckpt = tex_ckpt = None
            self.last_report = {
                "compute_ms": geo_ms,
                "lock_wait_ms": lock_wait_s * 1e3,
                "gpu_sync_ms": gpu_sync_ms,
                "snapshot_build_ms": snap_build_ms,
            }
            return snap, gc, t_ref, tex, geo_ms


def step_geo_scheduler(
    pending,
    last_geo_t: float,
    t: float,
    cfg: dict,
    worker,
    geo_updater,
    fs,
    geo_buf,
    prof,
):
    """Non-blocking double-buffered geometry scheduler with bounded lag protection."""
    if pending is not None and pending.done():
        ok, geo_ms, new_t_ref = geo_buf.publish(pending.result(), tick_t=t)
        prof.add("geometry", geo_ms)
        if ok and new_t_ref is not None:
            prof.add("geo_age", (t - new_t_ref) * 1e3)
        pending = None

    geo_interval = 1.0 / cfg.get("geometry_hz", 10) - 1e-3
    max_lag_s = float(cfg.get("async_geo_max_lag_s", 0.5))
    if pending is None and t - last_geo_t >= geo_interval:
        pending = worker.submit(geo_updater.run, fs)
        if cfg.get("sync_geometry", False):
            ok, geo_ms, new_t_ref = geo_buf.publish(pending.result(), tick_t=t)
            prof.add("geometry", geo_ms)
            if ok and new_t_ref is not None:
                prof.add("geo_age", (t - new_t_ref) * 1e3)
            pending = None
        last_geo_t = t
    elif pending is not None and (t - last_geo_t) > max_lag_s:
        geo_buf.record_skip(t=t, min_interval_s=geo_interval)
    return pending, last_geo_t


def drain_pending_geo(pending, geo_buf, prof=None):
    """Publish any remaining in-flight geometry result after worker shutdown."""
    if pending is None:
        return None
    ok, geo_ms, _ = geo_buf.publish(pending.result())
    if prof is not None and ok:
        prof.add("geometry", geo_ms)
    return None
