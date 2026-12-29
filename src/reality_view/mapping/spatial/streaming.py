"""spatial mapping-08: View-driven streaming coordinator (Camera Pose -> Spatial Query -> Residency -> LOD -> CUDA Render)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from reality_view.mapping.spatial.chunk import ChunkMetadata, SpatialChunkMap, SpatialSceneSnapshot
from reality_view.mapping.spatial.coords import ChunkKey
from reality_view.mapping.spatial.lod import LOD_HIGH, LODSelector
from reality_view.mapping.spatial.residency import HierarchicalResidencyManager
from reality_view.rendering.gaussian.raster_metal import render
from reality_view.mapping.stream_map import Gaussians


class StreamingConsistencyError(RuntimeError):
    """Raised when strict quality-preserving streaming cannot satisfy exact snapshot version guarantees."""


@dataclass(frozen=True)
class ChunkFrameSelection:
    """Consistent frame-level GPU chunk set bound to an exact map version and LOD plan."""

    map_version: int
    chunk_keys: tuple[ChunkKey, ...]
    chunk_versions: dict[ChunkKey, int]
    lod_levels: dict[ChunkKey, int]
    gaussians: Gaussians
    status_counts: dict[str, int]
    query_ms: float
    load_ms: float
    l1_pinned_keys: tuple[tuple[ChunkKey, int, int], ...] = field(default_factory=tuple)
    requested_lods: dict[ChunkKey, int] = field(default_factory=dict)
    missing_chunks: tuple[ChunkKey, ...] = field(default_factory=tuple)
    parts: tuple[Gaussians, ...] = field(default_factory=tuple)


class ViewDrivenStreamer:
    """Selects frustum/proximity chunks, enforces snapshot versions & bounded L1/L2/L3 streaming."""

    def __init__(
        self,
        chunk_map: SpatialChunkMap,
        residency: HierarchicalResidencyManager,
        lod_selector: LODSelector | None = None,
        dev: torch.device | None = None,
    ) -> None:
        self.chunk_map = chunk_map
        self.residency = residency
        self.lod_selector = lod_selector if lod_selector is not None else LODSelector()
        self.dev = dev if dev is not None else residency.dev
        self._lock = threading.Lock()
        self.frames_served: int = 0
        self.total_query_ms: float = 0.0
        self.total_load_ms: float = 0.0
        self.loading_misses_total: int = 0
        self.coarse_fallbacks_total: int = 0
        self.missing_chunks_total: int = 0
        self._last_cat_sig: tuple | None = None
        self._last_cat_g: Gaussians | None = None

    @staticmethod
    def _chunks_in_frustum_or_radius(
        chunks_meta: list[Any],
        K: np.ndarray,
        T_cw: np.ndarray,
        ego_xyz: np.ndarray,
        H: int,
        W: int,
        near: float,
        max_dist: float,
        ego_radius_m: float,
        pad_px: float = 24.0,
    ) -> list[tuple[Any, float]]:
        if not chunks_meta:
            return []
        bmins = np.array([m.bounds_min for m in chunks_meta], dtype=np.float64)
        bmaxs = np.array([m.bounds_max for m in chunks_meta], dtype=np.float64)
        M = len(chunks_meta)

        # Camera world position & distance to chunk AABBs
        T = np.asarray(T_cw, dtype=np.float64)
        R_cw = T[:3, :3]
        t_cw = T[:3, 3]
        cam_w = -(R_cw.T @ t_cw)
        clamped_cam = np.clip(cam_w[None, :], bmins, bmaxs)
        cam_d2 = np.sum((clamped_cam - cam_w[None, :]) ** 2, axis=1)

        # Ego proximity sphere (ensures surrounding road/mirror reflections stay loaded)
        ego_arr = np.asarray(ego_xyz, dtype=np.float64).reshape(3)
        clamped_ego = np.clip(ego_arr[None, :], bmins, bmaxs)
        ego_d2 = np.sum((clamped_ego - ego_arr[None, :]) ** 2, axis=1)
        near_ego = ego_d2 <= float(ego_radius_m) ** 2

        # Conservative 8-corner frustum test
        bx0, bx1 = bmins[:, 0], bmaxs[:, 0]
        by0, by1 = bmins[:, 1], bmaxs[:, 1]
        bz0, bz1 = bmins[:, 2], bmaxs[:, 2]
        cx = np.stack([bx0, bx1, bx0, bx1, bx0, bx1, bx0, bx1], axis=1)
        cy = np.stack([by0, by0, by1, by1, by0, by0, by1, by1], axis=1)
        cz = np.stack([bz0, bz0, bz0, bz0, bz1, bz1, bz1, bz1], axis=1)
        corners = np.stack([cx, cy, cz], axis=-1).reshape(-1, 3)
        q = (corners @ R_cw.T + t_cw[None, :]).reshape(M, 8, 3)
        z = q[..., 2]
        out_near = np.all(z <= float(near), axis=1)
        out_far = np.all(z >= float(max_dist), axis=1)
        all_pos = np.all(z > 1e-3, axis=1)
        zc = np.maximum(z, 1e-4)
        Km = np.asarray(K, dtype=np.float64)
        u = Km[0, 0] * (q[..., 0] / zc) + Km[0, 2]
        v = Km[1, 1] * (q[..., 1] / zc) + Km[1, 2]
        out_l = all_pos & np.all(u < -float(pad_px), axis=1)
        out_r = all_pos & np.all(u >= float(W) + float(pad_px), axis=1)
        out_t = all_pos & np.all(v < -float(pad_px), axis=1)
        out_b = all_pos & np.all(v >= float(H) + float(pad_px), axis=1)
        in_frustum = ~(out_near | out_far | out_l | out_r | out_t | out_b)

        keep_idx = np.nonzero(in_frustum | near_ego)[0]
        # Order nearest chunks first so L1 GPU budget keeps foreground geometry first!
        dists = np.sqrt(cam_d2[keep_idx])
        order = np.argsort(dists)
        return [(chunks_meta[int(keep_idx[i])], float(dists[i])) for i in order]

    def select_and_prepare(
        self,
        K: torch.Tensor | np.ndarray,
        T_cw: np.ndarray,
        ego_xyz: Sequence[float] | np.ndarray,
        W: int,
        H: int,
        near: float = 0.5,
        max_dist: float = 250.0,
        ego_radius_m: float = 32.0,
        runtime_mode: str = "quality_preserving",
        allow_blocking_load: bool = False,
        max_render_chunks: int | None = None,
        spatial_snapshot: SpatialSceneSnapshot | None = None,
        strict_snapshot: bool = False,
        extra_gaussians: Any = None,
        defer_concat: bool = False,
    ) -> ChunkFrameSelection:
        """Query visible chunks from an immutable spatial snapshot, select LODs, and return pinned GPU Gaussians."""
        t0 = time.perf_counter()
        K_np = K.detach().cpu().numpy() if torch.is_tensor(K) else np.asarray(K, dtype=np.float64)
        ego_np = np.asarray(ego_xyz, dtype=np.float64).reshape(3)

        if spatial_snapshot is not None:
            map_ver = int(spatial_snapshot.map_version)
            chunks_meta = [m for m in spatial_snapshot.chunks.values() if m.n_points > 0]
        elif strict_snapshot:
            raise StreamingConsistencyError(
                "missing committed SpatialSceneSnapshot in strict snapshot mode"
            )
        else:
            snap_view = self.chunk_map.committed_snapshot()
            map_ver = int(snap_view.map_version)
            chunks_meta = [m for m in snap_view.chunks.values() if m.n_points > 0]

        cand = self._chunks_in_frustum_or_radius(
            chunks_meta,
            K=K_np,
            T_cw=T_cw,
            ego_xyz=ego_np,
            H=H,
            W=W,
            near=near,
            max_dist=max_dist,
            ego_radius_m=ego_radius_m,
        )
        if max_render_chunks is not None and len(cand) > int(max_render_chunks):
            cand = cand[: int(max_render_chunks)]
        query_ms = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        self.residency.raise_if_errors()
        focal = float(K_np[0, 0]) if K_np.size >= 4 else 900.0
        res_stats = self.residency.stats()
        gpu_pressure = float(res_stats["l1_gpu_bytes"]) / max(
            1.0, float(res_stats["l1_gpu_budget_bytes"])
        )

        selected_keys: list[ChunkKey] = []
        chunk_versions: dict[ChunkKey, int] = {}
        lod_levels: dict[ChunkKey, int] = {}
        requested_lods: dict[ChunkKey, int] = {}
        missing_chunks: list[ChunkKey] = []
        pinned: list[tuple[ChunkKey, int, int]] = []
        xyz_parts: list[torch.Tensor] = []
        rgb_parts: list[torch.Tensor] = []
        rad_parts: list[torch.Tensor] = []
        missing_for_prefetch: list[ChunkKey] = []
        status_counts = {"ready_full": 0, "ready_coarse": 0, "loading": 0}
        is_quality_preserving = str(runtime_mode) == "quality_preserving"

        for meta, dist_m in cand:
            req_lod = self.lod_selector.select(
                meta.key,
                dist_m=dist_m,
                focal_px=focal,
                voxel_m=self.chunk_map.voxel_m,
                mode=runtime_mode,
                gpu_budget_pressure=gpu_pressure,
            )
            requested_lods[meta.key] = int(req_lod)
            exp_ver = int(meta.version)
            exp_sha = meta.sha256 or None
            ent = self.residency.try_get_chunk_gpu(
                meta.key,
                lod_level=req_lod,
                allow_load_cpu=allow_blocking_load,
                expected_version=exp_ver,
                expected_sha256=exp_sha,
                chunk_origin=meta.origin,
            )

            lod = int(req_lod)
            if is_quality_preserving:
                if ent is None:
                    # Quality-preserving mode performs bounded blocking recovery instead of silent omission or coarse LOD.
                    try:
                        ent = self.residency.try_get_chunk_gpu(
                            meta.key,
                            lod_level=req_lod,
                            allow_load_cpu=True,
                            expected_version=exp_ver,
                            expected_sha256=exp_sha,
                            chunk_origin=meta.origin,
                        )
                    except Exception as exc:
                        self.missing_chunks_total += 1
                        missing_chunks.append(meta.key)
                        raise StreamingConsistencyError(
                            f"quality_preserving chunk {meta.key.id_str} v{exp_ver} load failed: {exc}"
                        ) from exc
                if ent is None or ent.version != exp_ver:
                    self.residency.raise_if_errors()
                    self.missing_chunks_total += 1
                    missing_chunks.append(meta.key)
                    raise StreamingConsistencyError(
                        f"quality_preserving chunk {meta.key.id_str} v{exp_ver} (lod={req_lod}) unavailable"
                    )
                status_counts["ready_full" if lod == LOD_HIGH else "ready_coarse"] += 1
            else:
                if ent is None and not allow_blocking_load:
                    self.residency.raise_if_errors()
                    missing_for_prefetch.append(meta.key)
                    fallback_ent = None
                    for alt in (2, 1, 0):
                        if alt == req_lod:
                            continue
                        fallback_ent = self.residency.try_get_chunk_gpu(
                            meta.key,
                            lod_level=alt,
                            allow_load_cpu=False,
                            expected_version=exp_ver,
                            expected_sha256=exp_sha,
                            chunk_origin=meta.origin,
                        )
                        if fallback_ent is not None:
                            lod = int(alt)
                            break
                    if fallback_ent is not None and fallback_ent.version == exp_ver:
                        ent = fallback_ent
                        status_counts["ready_coarse"] += 1
                        self.coarse_fallbacks_total += 1
                    else:
                        status_counts["loading"] += 1
                        self.loading_misses_total += 1
                        self.missing_chunks_total += 1
                        missing_chunks.append(meta.key)
                        continue
                elif ent is not None and ent.version == exp_ver:
                    status_counts["ready_full" if lod == LOD_HIGH else "ready_coarse"] += 1
                else:
                    self.residency.raise_if_errors()
                    status_counts["loading"] += 1
                    self.loading_misses_total += 1
                    self.missing_chunks_total += 1
                    missing_chunks.append(meta.key)
                    continue

            pin_k = (meta.key, int(lod), int(ent.version))
            self.residency.pin_l1([pin_k])
            pinned.append(pin_k)
            selected_keys.append(meta.key)
            chunk_versions[meta.key] = int(ent.version)
            lod_levels[meta.key] = int(lod)
            xyz_parts.append(ent.xyz)
            rgb_parts.append(ent.rgb)
            rad_parts.append(ent.radius)

        if missing_for_prefetch:
            self.residency.request_prefetch(missing_for_prefetch)

        if extra_gaussians is not None and len(extra_gaussians) > 0:
            xyz_parts.append(extra_gaussians.xyz)
            rgb_parts.append(extra_gaussians.rgb)
            rad_parts.append(extra_gaussians.radius)

        parts_list: tuple[Gaussians, ...] = ()
        if defer_concat:
            parts_list = tuple(
                Gaussians(x, c, r) for x, c, r in zip(xyz_parts, rgb_parts, rad_parts)
            )
            z = torch.zeros((0, 3), dtype=torch.float32, device=self.dev)
            g = Gaussians(z, z.clone(), torch.zeros((0,), dtype=torch.float32, device=self.dev))
        elif xyz_parts:
            g = Gaussians(
                torch.cat(xyz_parts, dim=0),
                torch.cat(rgb_parts, dim=0),
                torch.cat(rad_parts, dim=0),
            )
        else:
            z = torch.zeros((0, 3), dtype=torch.float32, device=self.dev)
            g = Gaussians(z, z.clone(), torch.zeros((0,), dtype=torch.float32, device=self.dev))
        load_ms = (time.perf_counter() - t1) * 1e3

        with self._lock:
            self.frames_served += 1
            self.total_query_ms += query_ms
            self.total_load_ms += load_ms

        return ChunkFrameSelection(
            map_version=map_ver,
            chunk_keys=tuple(selected_keys),
            chunk_versions=chunk_versions,
            lod_levels=lod_levels,
            gaussians=g,
            status_counts=status_counts,
            query_ms=query_ms,
            load_ms=load_ms,
            l1_pinned_keys=tuple(pinned),
            requested_lods=requested_lods,
            missing_chunks=tuple(missing_chunks),
            parts=parts_list,
        )

    def clear_cache(self) -> None:
        with self._lock:
            self._last_cat_sig = None
            self._last_cat_g = None

    def release_view(self, selection: ChunkFrameSelection, render_done_event: Any = None) -> None:
        if selection.l1_pinned_keys:
            self.residency.unpin_l1(selection.l1_pinned_keys, render_done_event=render_done_event)

    @torch.no_grad()
    def render_view(
        self,
        K: torch.Tensor | np.ndarray,
        T_cw: np.ndarray,
        ego_xyz: Sequence[float] | np.ndarray,
        W: int,
        H: int,
        max_radius_px: int = 5,
        fill_holes: int = 1,
        near: float = 1.5,
        max_dist: float = 250.0,
        runtime_mode: str = "quality_preserving",
        allow_blocking_load: bool = True,
        spatial_snapshot: SpatialSceneSnapshot | None = None,
        strict_snapshot: bool = False,
    ) -> tuple[Any, ChunkFrameSelection]:
        """Full View-Driven Streaming path -> CUDA / Metal / Torch forward splat rasterization."""
        sel = self.select_and_prepare(
            K=K,
            T_cw=T_cw,
            ego_xyz=ego_xyz,
            W=W,
            H=H,
            near=near,
            max_dist=max_dist,
            runtime_mode=runtime_mode,
            allow_blocking_load=allow_blocking_load,
            spatial_snapshot=spatial_snapshot,
            strict_snapshot=strict_snapshot,
        )
        K_t = (
            K.to(self.dev, dtype=torch.float32)
            if torch.is_tensor(K)
            else torch.tensor(K, dtype=torch.float32, device=self.dev)
        )
        T_cw_t = (
            T_cw.to(self.dev, dtype=torch.float32)
            if torch.is_tensor(T_cw)
            else torch.tensor(T_cw, dtype=torch.float32, device=self.dev)
        )
        ev = None
        try:
            out = render(
                sel.gaussians.xyz,
                sel.gaussians.rgb,
                sel.gaussians.radius,
                K_t,
                T_cw_t,
                W,
                H,
                max_radius_px=max_radius_px,
                fill_holes=fill_holes,
                near=near,
            )
            if self.dev.type == "cuda" and torch.cuda.is_available():
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(self.dev))
        finally:
            self.release_view(sel, render_done_event=ev)
        return out, sel

    def stats(self) -> dict[str, Any]:
        with self._lock:
            n = max(1, self.frames_served)
            return {
                "frames_served": int(self.frames_served),
                "avg_query_ms": round(self.total_query_ms / n, 3),
                "avg_load_ms": round(self.total_load_ms / n, 3),
                "loading_misses_total": int(self.loading_misses_total),
                "coarse_fallbacks_total": int(self.coarse_fallbacks_total),
                "missing_chunks_total": int(self.missing_chunks_total),
            }
