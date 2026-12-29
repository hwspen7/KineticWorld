"""spatial mapping-01 / spatial mapping-05: Spatially chunked Gaussian map with CoW transactions, incremental fusion & pose-delta transform."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field, replace
import threading
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence
import zlib

import numpy as np
import torch

from kineticworld.mapping.spatial.confidence import (
    ChunkQualityStats,
    ObservationQuality,
    classify_observations_np,
    compute_chunk_quality_stats,
)
from kineticworld.mapping.spatial.coords import (
    ChunkKey,
    WorldOriginRef,
    chunk_bounds_np,
    chunk_origin_np,
    local_to_world_np,
    pack_chunk_ijk_torch,
    validate_or_align_world_ref,
    world_to_chunk_ijk_np,
    world_to_chunk_ijk_torch,
)
from kineticworld.mapping.spatial.lod import (
    LOD_HIGH,
    ChunkLODMetadata,
    ChunkLODTier,
    build_chunk_lods,
)


@dataclass(frozen=True)
class ChunkPayload:
    """Compact chunk-local Gaussian arrays (local_xyz float32 relative to float64 chunk origin)."""

    local_xyz: np.ndarray  # (N, 3) float32
    rgb: np.ndarray  # (N, 3) uint8
    radius: np.ndarray  # (N,) float16
    q: np.ndarray  # (N,) float16
    n_obs: np.ndarray  # (N,) float32
    t_seen: np.ndarray  # (N,) float64
    farflag: np.ndarray  # (N,) bool
    quality_kind: np.ndarray  # (N,) uint8 (ObservationQuality)
    confidence: np.ndarray  # (N,) float32 [0, 1]
    lods: dict[int, ChunkLODTier] | None = None

    def __len__(self) -> int:
        return int(self.local_xyz.shape[0])

    @classmethod
    def empty(cls) -> "ChunkPayload":
        return cls(
            local_xyz=np.zeros((0, 3), dtype=np.float32),
            rgb=np.zeros((0, 3), dtype=np.uint8),
            radius=np.zeros((0,), dtype=np.float16),
            q=np.zeros((0,), dtype=np.float16),
            n_obs=np.zeros((0,), dtype=np.float32),
            t_seen=np.zeros((0,), dtype=np.float64),
            farflag=np.zeros((0,), dtype=bool),
            quality_kind=np.zeros((0,), dtype=np.uint8),
            confidence=np.zeros((0,), dtype=np.float32),
            lods=None,
        )

    def memory_bytes(self) -> int:
        base = (
            self.local_xyz.nbytes
            + self.rgb.nbytes
            + self.radius.nbytes
            + self.q.nbytes
            + self.n_obs.nbytes
            + self.t_seen.nbytes
            + self.farflag.nbytes
            + self.quality_kind.nbytes
            + self.confidence.nbytes
        )
        if self.lods:
            for t in self.lods.values():
                base += t.local_xyz.nbytes + t.rgb.nbytes + t.radius.nbytes + t.confidence.nbytes
        return int(base)

    def _sig_fast(self) -> int:
        cached = getattr(self, "_cached_sig", None)
        if cached is not None:
            return cached
        h = zlib.crc32(np.ascontiguousarray(self.local_xyz).view(np.uint8))
        h = zlib.crc32(np.ascontiguousarray(self.rgb).view(np.uint8), h)
        h = zlib.crc32(np.ascontiguousarray(self.radius).view(np.uint8), h)
        object.__setattr__(self, "_cached_sig", int(h))
        return int(h)

    def matches_fast(self, local_xyz: np.ndarray, rgb_u8: np.ndarray, rad_f16: np.ndarray) -> bool:
        if (
            self.local_xyz.shape != local_xyz.shape
            or self.rgb.shape != rgb_u8.shape
            or self.radius.shape != rad_f16.shape
        ):
            return False
        if len(local_xyz) == 0:
            return True
        return (
            np.array_equal(self.local_xyz, local_xyz)
            and np.array_equal(self.rgb, rgb_u8)
            and np.array_equal(self.radius, rad_f16)
        )

    def compute_sha256(self) -> str:
        h = hashlib.sha256()
        for arr in (
            self.local_xyz,
            self.rgb,
            self.radius,
            self.q,
            self.n_obs,
            self.t_seen,
            self.farflag,
            self.quality_kind,
            self.confidence,
        ):
            h.update(arr.shape.__repr__().encode("ascii"))
            h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
        return h.hexdigest()

    def clone_arrays(self, keep_lods: bool = True) -> "ChunkPayload":
        lods_c = None
        if keep_lods and self.lods:
            lods_c = {
                lv: ChunkLODTier(
                    level=t.level,
                    local_xyz=t.local_xyz.copy(),
                    rgb=t.rgb.copy(),
                    radius=t.radius.copy(),
                    confidence=t.confidence.copy(),
                )
                for lv, t in self.lods.items()
            }
        return ChunkPayload(
            local_xyz=self.local_xyz.copy(),
            rgb=self.rgb.copy(),
            radius=self.radius.copy(),
            q=self.q.copy(),
            n_obs=self.n_obs.copy(),
            t_seen=self.t_seen.copy(),
            farflag=self.farflag.copy(),
            quality_kind=self.quality_kind.copy(),
            confidence=self.confidence.copy(),
            lods=lods_c,
        )


_C_NOBS_2 = np.array([2.0], dtype=np.float32)
_C_FAR_F = np.array([False], dtype=bool)
_C_QK_CONF = np.array([int(ObservationQuality.REAL_CONFIRMED)], dtype=np.uint8)
_C_CONF_85 = np.array([0.85], dtype=np.float32)
for _arr in (_C_NOBS_2, _C_FAR_F, _C_QK_CONF, _C_CONF_85):
    _arr.setflags(write=False)


def _const_view(scalar_arr: np.ndarray, n: int) -> np.ndarray:
    return np.broadcast_to(scalar_arr, (n,))


def _concat_chunk_payload(a: ChunkPayload, b: ChunkPayload) -> ChunkPayload:
    return _concat_chunk_payloads((a, b))


def _concat_chunk_payloads(parts: Sequence[ChunkPayload]) -> ChunkPayload:
    if len(parts) == 1:
        return parts[0]
    return ChunkPayload(
        local_xyz=np.ascontiguousarray(np.concatenate([p.local_xyz for p in parts], axis=0)),
        rgb=np.ascontiguousarray(np.concatenate([p.rgb for p in parts], axis=0)),
        radius=np.ascontiguousarray(np.concatenate([p.radius for p in parts], axis=0)),
        q=np.ascontiguousarray(np.concatenate([p.q for p in parts], axis=0)),
        n_obs=np.ascontiguousarray(np.concatenate([p.n_obs for p in parts], axis=0)),
        t_seen=np.ascontiguousarray(np.concatenate([p.t_seen for p in parts], axis=0)),
        farflag=np.ascontiguousarray(np.concatenate([p.farflag for p in parts], axis=0)),
        quality_kind=np.ascontiguousarray(np.concatenate([p.quality_kind for p in parts], axis=0)),
        confidence=np.ascontiguousarray(np.concatenate([p.confidence for p in parts], axis=0)),
        lods=None,
    )


def _arr_sig_fast(
    local_xyz: np.ndarray, rgb_u8: np.ndarray, rad_f16: np.ndarray
) -> tuple[int, int]:
    h = zlib.crc32(np.ascontiguousarray(local_xyz).view(np.uint8))
    h = zlib.crc32(np.ascontiguousarray(rgb_u8).view(np.uint8), h)
    h = zlib.crc32(np.ascontiguousarray(rad_f16).view(np.uint8), h)
    return (int(len(local_xyz)), int(h))


@dataclass(frozen=True)
class ChunkMetadata:
    """Immutable metadata descriptor for a single spatial chunk."""

    key: ChunkKey
    chunk_id: str
    origin: tuple[float, float, float]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    n_points: int
    version: int
    residency: str
    persisted: bool
    dirty: bool
    sha256: str
    byte_size: int
    quality: ChunkQualityStats
    lod_meta: ChunkLODMetadata

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": [self.key.cx, self.key.cy, self.key.cz],
            "chunk_id": self.chunk_id,
            "origin": list(self.origin),
            "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
            "n_points": int(self.n_points),
            "version": int(self.version),
            "residency": str(self.residency),
            "persisted": bool(self.persisted),
            "dirty": bool(self.dirty),
            "sha256": str(self.sha256),
            "byte_size": int(self.byte_size),
            "quality": self.quality.to_dict(),
            "lod_meta": self.lod_meta.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ChunkMetadata":
        kx, ky, kz = d["key"]
        return cls(
            key=ChunkKey(int(kx), int(ky), int(kz)),
            chunk_id=str(d["chunk_id"]),
            origin=tuple(float(v) for v in d["origin"]),
            bounds_min=tuple(float(v) for v in d["bounds_min"]),
            bounds_max=tuple(float(v) for v in d["bounds_max"]),
            n_points=int(d["n_points"]),
            version=int(d["version"]),
            residency=str(d.get("residency", "SSD_PERSISTED")),
            persisted=bool(d.get("persisted", True)),
            dirty=bool(d.get("dirty", False)),
            sha256=str(d["sha256"]),
            byte_size=int(d.get("byte_size", 0)),
            quality=ChunkQualityStats.from_dict(d.get("quality", {})),
            lod_meta=ChunkLODMetadata.from_dict(d.get("lod_meta", {})),
        )


@dataclass
class SpatialChunk:
    """In-memory handle owning chunk metadata and optional resident payload."""

    meta: ChunkMetadata
    payload: ChunkPayload | None = None
    _gpu_staged: Any = field(default=None, repr=False, compare=False)

    @property
    def key(self) -> ChunkKey:
        return self.meta.key

    @property
    def origin_np(self) -> np.ndarray:
        return np.asarray(self.meta.origin, dtype=np.float64)

    def ensure_lods(self, voxel_m: float) -> dict[int, ChunkLODTier] | None:
        if self.payload is None:
            return None
        if self.payload.lods is not None:
            return self.payload.lods
        lods = build_chunk_lods(
            self.payload.local_xyz,
            self.payload.rgb,
            self.payload.radius,
            self.payload.confidence,
            voxel_m=voxel_m,
        )
        self.payload = replace(self.payload, lods=lods)
        lm = ChunkLODMetadata(len(self.payload), len(lods[1].local_xyz), len(lods[2].local_xyz))
        self.meta = replace(self.meta, lod_meta=lm, byte_size=self.payload.memory_bytes())
        return lods

    def materialize_payload(
        self,
        chunk_size_m: float,
        fallback_gpu: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> ChunkPayload | None:
        """Materialize CPU ChunkPayload on demand from immutable GPU staged or L1 tensors."""
        if self.payload is not None:
            return self.payload
        src = self._gpu_staged if self._gpu_staged is not None else fallback_gpu
        if src is None:
            return None
        w_t, rgb_t, rad_t = src
        if rgb_t.dtype != torch.uint8:
            rgb_t = torch.clamp(torch.round(rgb_t.to(torch.float32) * 255.0), 0, 255).to(
                torch.uint8
            )
        if rad_t.dtype != torch.float16:
            rad_t = rad_t.to(torch.float16)
        origin = np.asarray(self.meta.origin, dtype=np.float64)
        if max(abs(origin[0]), abs(origin[1]), abs(origin[2])) < 1e5:
            loc_t = w_t.to(torch.float32) - torch.tensor(
                origin, dtype=torch.float32, device=w_t.device
            )
            loc_xyz = np.ascontiguousarray(loc_t.cpu().numpy())
        else:
            w_np = w_t.detach().cpu().numpy().astype(np.float64)
            loc_xyz = np.ascontiguousarray((w_np - origin[None, :]).astype(np.float32))
        rgb_np = np.ascontiguousarray(rgb_t.detach().cpu().numpy())
        rad_np = np.ascontiguousarray(rad_t.detach().cpu().numpy())
        n_k = int(len(loc_xyz))
        t_now = float(self.meta.quality.max_t_seen)
        t_seen_scalar = np.array([t_now], dtype=np.float64)
        t_seen_scalar.setflags(write=False)
        payload = ChunkPayload(
            local_xyz=loc_xyz,
            rgb=rgb_np,
            radius=rad_np,
            q=rad_np,
            n_obs=_const_view(_C_NOBS_2, n_k),
            t_seen=_const_view(t_seen_scalar, n_k),
            farflag=_const_view(_C_FAR_F, n_k),
            quality_kind=_const_view(_C_QK_CONF, n_k),
            confidence=_const_view(_C_CONF_85, n_k),
            lods=None,
        )
        self.payload = payload
        return payload


@dataclass(frozen=True)
class ChunkSnapshot:
    """Versioned immutable read handle to a single chunk at an exact LOD tier."""

    key: ChunkKey
    version: int
    lod_level: int
    origin: np.ndarray
    local_xyz: np.ndarray
    rgb: np.ndarray
    radius: np.ndarray
    quality_kind: np.ndarray | None = None
    confidence: np.ndarray | None = None


@dataclass(frozen=True)
class SpatialSceneSnapshot:
    """Immutable committed spatial map view bound to an exact SceneSnapshot version."""

    map_version: int
    world_ref: WorldOriginRef
    chunk_size_m: float
    voxel_m: float
    t_ref_ns: int
    chunks: Mapping[ChunkKey, ChunkMetadata]
    total_points: int
    max_t_seen_ns: int
    prior_max_t: Mapping[ChunkKey, float] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def from_chunks(
        cls,
        chunks: Mapping[ChunkKey, SpatialChunk],
        map_version: int,
        world_ref: WorldOriginRef,
        chunk_size_m: float,
        voxel_m: float,
        t_ref_ns: int = 0,
        prior_max_t: Mapping[ChunkKey, float] | None = None,
    ) -> "SpatialSceneSnapshot":
        meta_map: dict[ChunkKey, ChunkMetadata] = {}
        tot_pts = 0
        max_ts = 0
        for k, ch in chunks.items():
            m = ch.meta
            meta_map[k] = m
            tot_pts += int(m.n_points)
            if m.n_points > 0 and m.quality.max_t_seen > 0.0:
                ts_ns = int(round(float(m.quality.max_t_seen) * 1e9))
                if ts_ns > max_ts:
                    max_ts = ts_ns
        return cls(
            map_version=int(map_version),
            world_ref=world_ref,
            chunk_size_m=float(chunk_size_m),
            voxel_m=float(voxel_m),
            t_ref_ns=int(t_ref_ns),
            chunks=MappingProxyType(meta_map),
            total_points=int(tot_pts),
            max_t_seen_ns=int(max_ts),
            prior_max_t=(
                MappingProxyType(dict(prior_max_t)) if prior_max_t else MappingProxyType({})
            ),
        )


def fuse_chunk_payload(
    existing: ChunkPayload | None,
    new_local_xyz: np.ndarray,
    new_rgb_u8: np.ndarray,
    new_rad_f16: np.ndarray,
    new_q_f16: np.ndarray,
    new_t_seen: np.ndarray,
    new_farflag: np.ndarray,
    new_n_obs: np.ndarray | None,
    new_kind: np.ndarray | None,
    voxel_m: float,
    keep: str = "best",
    color_fuse: bool = True,
    ground_z: float | None = None,
    origin_z: float = 0.0,
) -> ChunkPayload:
    """Incrementally fuse incoming points with existing points inside a single chunk cleanly & overflow-free."""
    n_add = int(len(new_local_xyz))
    if n_add == 0:
        return ChunkPayload.empty() if existing is None else existing

    n_obs_add = (
        np.ones((n_add,), dtype=np.float32)
        if new_n_obs is None
        else np.asarray(new_n_obs, dtype=np.float32)
    )
    kind_add, conf_add = classify_observations_np(
        n_obs_add,
        farflag=new_farflag,
        t_seen=new_t_seen,
        quality_override=new_kind,
    )

    if existing is None or len(existing) == 0:
        all_xyz = np.asarray(new_local_xyz, dtype=np.float32)
        all_rgb = np.asarray(new_rgb_u8, dtype=np.uint8)
        all_rad = np.asarray(new_rad_f16, dtype=np.float16)
        all_q = np.asarray(new_q_f16, dtype=np.float16)
        all_t = np.asarray(new_t_seen, dtype=np.float64)
        all_nobs = n_obs_add
        all_far = np.asarray(new_farflag, dtype=bool)
        all_kind = kind_add
        all_conf = conf_add
        n_old = 0
    else:
        n_old = len(existing)
        all_xyz = np.concatenate(
            [existing.local_xyz, np.asarray(new_local_xyz, dtype=np.float32)], axis=0
        )
        all_rgb = np.concatenate([existing.rgb, np.asarray(new_rgb_u8, dtype=np.uint8)], axis=0)
        all_rad = np.concatenate(
            [existing.radius, np.asarray(new_rad_f16, dtype=np.float16)], axis=0
        )
        all_q = np.concatenate([existing.q, np.asarray(new_q_f16, dtype=np.float16)], axis=0)
        all_t = np.concatenate([existing.t_seen, np.asarray(new_t_seen, dtype=np.float64)], axis=0)
        all_nobs = np.concatenate([existing.n_obs, n_obs_add], axis=0)
        all_far = np.concatenate([existing.farflag, np.asarray(new_farflag, dtype=bool)], axis=0)
        all_kind = np.concatenate([existing.quality_kind, kind_add], axis=0)
        all_conf = np.concatenate([existing.confidence, conf_add], axis=0)

    n_tot = int(len(all_xyz))
    is_new = np.zeros(n_tot, dtype=bool)
    is_new[n_old:] = True

    # Chunk-local voxel keys using signed 21-bit offset per axis (no cross-chunk wrap or overflow!)
    ijk = np.floor(all_xyz.astype(np.float64) / float(voxel_m)).astype(np.int64)
    sh = np.clip(ijk + (1 << 20), 0, (1 << 21) - 1)
    keys = (sh[:, 0] << 42) | (sh[:, 1] << 21) | sh[:, 2]

    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    uniq_m = np.empty(n_tot, dtype=bool)
    uniq_m[0] = True
    uniq_m[1:] = ks[1:] != ks[:-1]
    starts = np.nonzero(uniq_m)[0]
    m = int(len(starts))
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n_tot
    counts = ends - starts

    # Fast vectorized single-winner selection across all voxels (zero Python voxel loops)
    winner_pos = ends - 1
    out_nobs = all_nobs[order[winner_pos]].copy()
    out_t = all_t[order[winner_pos]].copy()
    out_rgb = all_rgb[order[winner_pos]].copy()
    out_xyz = all_xyz[order[winner_pos]].copy()
    out_rad = all_rad[order[winner_pos]].copy()
    out_q = all_q[order[winner_pos]].copy()
    out_far = all_far[order[winner_pos]].copy()
    out_kind = all_kind[order[winner_pos]].copy()

    multi_mask = counts > 1
    if np.any(multi_mask):
        inv = np.cumsum(uniq_m) - 1
        dup_mask = multi_mask[inv]
        pts_c = order[dup_mask]
        inv_raw = inv[dup_mask]
        # Compress inv_raw to contiguous [0 .. mc-1]
        _, inv_c = np.unique(inv_raw, return_inverse=True)
        mc = int(np.sum(multi_mask))

        isn_c = is_new[pts_c]
        nobs_c = all_nobs[pts_c].astype(np.float32)
        t_c = all_t[pts_c]
        old_n_c = np.zeros((mc,), dtype=np.float32)
        np.add.at(old_n_c, inv_c[~isn_c], nobs_c[~isn_c])
        has_new_c = np.zeros((mc,), dtype=np.float32)
        if np.any(isn_c):
            np.maximum.at(has_new_c, inv_c[isn_c], 1.0)
        out_nobs[multi_mask] = old_n_c + has_new_c

        t_max_c = np.full((mc,), -1e9, dtype=np.float64)
        np.maximum.at(t_max_c, inv_c, t_c)
        out_t[multi_mask] = t_max_c

        qf_c = all_q[pts_c].astype(np.float64)
        kind_c = all_kind[pts_c]
        prov_real = (kind_c == int(ObservationQuality.REAL_CONFIRMED)) | (
            kind_c == int(ObservationQuality.REAL_SINGLE)
        )
        if keep == "best":
            sc = np.where(prov_real, 1e4, 0.0) - qf_c * 1e2 + isn_c.astype(np.float64) * 1e-3
            if ground_z is not None:
                wz = all_xyz[pts_c, 2].astype(np.float64) + float(origin_z)
                qmin_c = np.full((mc,), 1e9, dtype=np.float64)
                np.minimum.at(qmin_c, inv_c, qf_c)
                gmask = (
                    (wz > ground_z - 0.8)
                    & (wz < ground_z + 0.4)
                    & (qf_c <= np.maximum(qmin_c[inv_c] * 2.0, 0.01) + 1e-6)
                )
                if np.any(gmask):
                    lum = np.mean(all_rgb[pts_c].astype(np.float64), axis=1)
                    sc = np.where(gmask, 1e6 + lum + isn_c.astype(np.float64) * 1e-3, sc)
        else:
            sc = np.where(prov_real, 1e6, 0.0) + t_c * 1e2 + isn_c.astype(np.float64) * 1e-3

        max_sc_c = np.full((mc,), -1e30, dtype=np.float64)
        np.maximum.at(max_sc_c, inv_c, sc)
        win_cand = np.where(sc == max_sc_c[inv_c], pts_c, -1)
        win_idx_c = np.full((mc,), -1, dtype=np.int64)
        np.maximum.at(win_idx_c, inv_c, win_cand)
        win_idx_c = np.maximum(win_idx_c, 0)

        out_xyz[multi_mask] = all_xyz[win_idx_c]
        out_rad[multi_mask] = all_rad[win_idx_c]
        out_q[multi_mask] = all_q[win_idx_c]
        out_far[multi_mask] = all_far[win_idx_c]
        out_kind[multi_mask] = all_kind[win_idx_c]

        if color_fuse:
            win_real = (out_kind[multi_mask] == int(ObservationQuality.REAL_CONFIRMED)) | (
                out_kind[multi_mask] == int(ObservationQuality.REAL_SINGLE)
            )
            eligible = np.where(win_real[inv_c], prov_real, True)
            q_s = np.where(eligible, np.maximum(qf_c, 1e-4), 1e9)
            qmin_col = np.full((mc,), 1e9, dtype=np.float64)
            np.minimum.at(qmin_col, inv_c, q_s)
            w_c = np.where(
                eligible,
                ((qmin_col[inv_c] / np.maximum(q_s, 1e-4)) ** 2) * (q_s <= qmin_col[inv_c] * 1.5),
                0.0,
            )
            wsum_c = np.zeros((mc,), dtype=np.float64)
            np.add.at(wsum_c, inv_c, w_c)
            rgb_f = all_rgb[pts_c].astype(np.float64) * w_c[:, None]
            rgb_sum_c = np.zeros((mc, 3), dtype=np.float64)
            for ch in range(3):
                np.add.at(rgb_sum_c[:, ch], inv_c, rgb_f[:, ch])
            fb_rgb = all_rgb[win_idx_c].astype(np.float64)
            ok_w = wsum_c > 1e-6
            avg_rgb = np.where(ok_w[:, None], rgb_sum_c / np.maximum(wsum_c[:, None], 1e-6), fb_rgb)
            out_rgb[multi_mask] = np.clip(np.round(avg_rgb), 0, 255).astype(np.uint8)
        else:
            out_rgb[multi_mask] = all_rgb[win_idx_c]

    re_kind, re_conf = classify_observations_np(
        out_nobs,
        farflag=out_far,
        t_seen=out_t,
        quality_override=np.where(
            np.isin(
                out_kind,
                [
                    int(ObservationQuality.COMPLETED),
                    int(ObservationQuality.NEURAL_ENHANCED),
                    int(ObservationQuality.INFERRED_FILL),
                ],
            ),
            out_kind,
            0,
        ),
    )

    return ChunkPayload(
        local_xyz=np.ascontiguousarray(out_xyz, dtype=np.float32),
        rgb=np.ascontiguousarray(out_rgb, dtype=np.uint8),
        radius=np.ascontiguousarray(
            np.maximum(out_rad.astype(np.float32), float(voxel_m) * 0.8), dtype=np.float16
        ),
        q=np.ascontiguousarray(out_q, dtype=np.float16),
        n_obs=np.ascontiguousarray(out_nobs, dtype=np.float32),
        t_seen=np.ascontiguousarray(out_t, dtype=np.float64),
        farflag=np.ascontiguousarray(out_far, dtype=bool),
        quality_kind=np.ascontiguousarray(re_kind, dtype=np.uint8),
        confidence=np.ascontiguousarray(re_conf, dtype=np.float32),
        lods=None,
    )


class SpatialChunkMap:
    """Chunked 3D world map with incremental cross-boundary fusion, CoW rollback, LODs, and CRS checks."""

    def __init__(
        self,
        chunk_size_m: float = 32.0,
        voxel_m: float = 0.04,
        keep: str = "best",
        color_fuse: bool = True,
        world_ref: WorldOriginRef | None = None,
    ) -> None:
        self.chunk_size_m = float(chunk_size_m)
        self.voxel_m = float(voxel_m)
        self.keep = str(keep)
        self.color_fuse = bool(color_fuse)
        self.world_ref = world_ref if world_ref is not None else WorldOriginRef(scene_id="default")
        self._lock = threading.RLock()
        self.chunks: dict[ChunkKey, SpatialChunk] = {}
        self.version: int = 0
        self._committed_chunks: dict[ChunkKey, SpatialChunk] = {}
        self.committed_version: int = 0
        self._in_txn: bool = False
        self._txn_id: int | None = None
        self._txn_backup: dict[ChunkKey, SpatialChunk | None] = {}
        self._txn_touched: dict[ChunkKey, SpatialChunk] = {}
        self._txn_removed: set[ChunkKey] = set()
        self._txn_prev_version: int = 0
        self._archived_tails: dict[ChunkKey, tuple[ChunkPayload, ...]] = {}
        self._raw_archived_batches: list[
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                float,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
            ]
        ] = []
        self._live_sigs: dict[ChunkKey, tuple[int, int]] = {}
        self._gpu_live_sigs: dict[ChunkKey, tuple] = {}
        self._txn_archive_backup: dict[
            ChunkKey, tuple[tuple[ChunkPayload, ...] | None, tuple[int, int] | None, tuple | None]
        ] = {}
        self._txn_raw_arch_len: int = 0
        self._prior_max_t: dict[ChunkKey, float] = {}
        self._prior_frozen: bool = False
        self.residency_mgr: Any = None  # optional Level-1/2/3 ResidencyManager hook

    def freeze_preloaded_prior(self) -> None:
        """Record immutable pre-session max_t_seen bounds once after loading a continued world from SSD."""
        with self._lock:
            if not self._prior_frozen:
                self._prior_max_t = {
                    k: float(ch.meta.quality.max_t_seen)
                    for k, ch in self.chunks.items()
                    if float(ch.meta.quality.max_t_seen) > 0.0
                }
                self._prior_frozen = True

    def total_points(self) -> int:
        return sum(c.meta.n_points for c in self.chunks.values())

    def committed_chunks_view(self) -> dict[ChunkKey, SpatialChunk]:
        with self._lock:
            if (
                not self._in_txn
                and len(self._committed_chunks) != len(self.chunks)
                and self.version == 0
            ):
                self._committed_chunks = dict(self.chunks)
            return dict(self._committed_chunks)

    def committed_snapshot(self, t_ref_ns: int = 0) -> SpatialSceneSnapshot:
        with self._lock:
            if not self._in_txn:
                self._committed_chunks = dict(self.chunks)
                self.committed_version = self.version
            return SpatialSceneSnapshot.from_chunks(
                self._committed_chunks,
                map_version=self.committed_version,
                world_ref=self.world_ref,
                chunk_size_m=self.chunk_size_m,
                voxel_m=self.voxel_m,
                t_ref_ns=t_ref_ns,
                prior_max_t=self._prior_max_t,
            )

    def staging_snapshot(self, t_ref_ns: int = 0) -> SpatialSceneSnapshot:
        with self._lock:
            return SpatialSceneSnapshot.from_chunks(
                self.chunks,
                map_version=self.version,
                world_ref=self.world_ref,
                chunk_size_m=self.chunk_size_m,
                voxel_m=self.voxel_m,
                t_ref_ns=t_ref_ns,
                prior_max_t=self._prior_max_t,
            )

    def begin_transaction(self, txn_id: int = 0) -> None:
        with self._lock:
            if self._in_txn:
                raise RuntimeError(f"nested SpatialChunkMap transaction (active={self._txn_id})")
            # Ensure committed baseline mirrors any pre-transaction direct edits
            if (
                len(self._committed_chunks) != len(self.chunks)
                or self.committed_version != self.version
            ):
                self._committed_chunks = dict(self.chunks)
                self.committed_version = self.version
            self._in_txn = True
            self._txn_id = int(txn_id)
            self._txn_backup = {}
            self._txn_touched = {}
            self._txn_removed = set()
            self._txn_archive_backup = {}
            self._txn_raw_arch_len = len(self._raw_archived_batches)
            self._txn_prev_version = self.version

    def _save_backup(self, key: ChunkKey) -> None:
        if self._in_txn and key not in self._txn_backup:
            self._txn_backup[key] = self.chunks.get(key)

    def _save_archive_backup(self, key: ChunkKey) -> None:
        if self._in_txn and key not in self._txn_archive_backup:
            self._txn_archive_backup[key] = (
                self._archived_tails.get(key),
                self._live_sigs.get(key),
                self._gpu_live_sigs.get(key),
            )

    def _record_chunk_put(self, key: ChunkKey, ch: SpatialChunk) -> None:
        self._save_backup(key)
        self.chunks[key] = ch
        if self._in_txn:
            self._txn_removed.discard(key)
            self._txn_touched[key] = ch
        else:
            if self.residency_mgr is not None:
                self.residency_mgr.put_chunk_cpu(ch)
            self._committed_chunks[key] = ch

    def _record_chunk_del(self, key: ChunkKey) -> None:
        self._save_backup(key)
        existed = self.chunks.pop(key, None)
        if existed is None:
            return
        if self._in_txn:
            self._txn_touched.pop(key, None)
            self._txn_removed.add(key)
        else:
            if self.residency_mgr is not None and hasattr(self.residency_mgr, "remove_chunk"):
                self.residency_mgr.remove_chunk(key)
            self._committed_chunks.pop(key, None)

    def commit_transaction(self) -> int:
        with self._lock:
            if not self._in_txn:
                return 0
            n_touched = len(self._txn_backup)
            touched = dict(self._txn_touched)
            removed = set(self._txn_removed)
            for old_chunk in self._txn_backup.values():
                if old_chunk is not None and getattr(old_chunk, "_gpu_staged", None) is not None:
                    if (
                        old_chunk.payload is None
                        and self.residency_mgr is not None
                        and hasattr(self.residency_mgr, "retain_gpu_if_missing")
                    ):
                        self.residency_mgr.retain_gpu_if_missing(
                            old_chunk.key, old_chunk.meta.version, old_chunk._gpu_staged
                        )
                    old_chunk._gpu_staged = None
            if self.residency_mgr is not None and (touched or removed):
                if hasattr(self.residency_mgr, "apply_committed_changes"):
                    self.residency_mgr.apply_committed_changes(touched, removed)
                else:
                    for ch in touched.values():
                        self.residency_mgr.put_chunk_cpu(ch)
            self._committed_chunks = dict(self.chunks)
            self.committed_version = self.version
            self._in_txn = False
            self._txn_id = None
            self._txn_backup = {}
            self._txn_touched = {}
            self._txn_removed = set()
            self._txn_archive_backup = {}
            return n_touched

    def rollback_transaction(self) -> int:
        with self._lock:
            if not self._in_txn:
                return 0
            n_restored = len(self._txn_backup)
            for ch in self._txn_touched.values():
                if getattr(ch, "_gpu_staged", None) is not None:
                    ch._gpu_staged = None
            for key, old_chunk in self._txn_backup.items():
                if old_chunk is None:
                    self.chunks.pop(key, None)
                else:
                    self.chunks[key] = old_chunk
            for key, (old_tail, old_sig, old_gsig) in self._txn_archive_backup.items():
                if old_tail is None:
                    self._archived_tails.pop(key, None)
                else:
                    self._archived_tails[key] = old_tail
                if old_sig is None:
                    self._live_sigs.pop(key, None)
                else:
                    self._live_sigs[key] = old_sig
                if old_gsig is None:
                    self._gpu_live_sigs.pop(key, None)
                else:
                    self._gpu_live_sigs[key] = old_gsig
            if len(self._raw_archived_batches) > self._txn_raw_arch_len:
                del self._raw_archived_batches[self._txn_raw_arch_len :]
            self.version = self._txn_prev_version
            self._in_txn = False
            self._txn_id = None
            self._txn_backup = {}
            self._txn_touched = {}
            self._txn_removed = set()
            self._txn_archive_backup = {}
            return n_restored

    def _make_chunk(
        self,
        key: ChunkKey,
        payload: ChunkPayload,
        prev_version: int = 0,
        residency: str = "CPU_CACHE",
        persisted: bool = False,
        dirty: bool = True,
        build_lods: bool = False,
        compute_sha: bool = True,
        quality_stats: ChunkQualityStats | None = None,
    ) -> SpatialChunk:
        origin = chunk_origin_np(key, self.chunk_size_m)
        bmin, bmax = chunk_bounds_np(key, self.chunk_size_m)
        if build_lods and payload.lods is None:
            lods = build_chunk_lods(
                payload.local_xyz,
                payload.rgb,
                payload.radius,
                payload.confidence,
                voxel_m=self.voxel_m,
            )
            payload = replace(payload, lods=lods)
        lm = ChunkLODMetadata(
            n_lod0=len(payload),
            n_lod1=len(payload.lods[1].local_xyz) if payload.lods and 1 in payload.lods else 0,
            n_lod2=len(payload.lods[2].local_xyz) if payload.lods and 2 in payload.lods else 0,
        )
        qs = (
            quality_stats
            if quality_stats is not None
            else compute_chunk_quality_stats(
                payload.quality_kind, payload.confidence, payload.t_seen
            )
        )
        meta = ChunkMetadata(
            key=key,
            chunk_id=key.id_str,
            origin=(float(origin[0]), float(origin[1]), float(origin[2])),
            bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            n_points=len(payload),
            version=prev_version + 1,
            residency=residency,
            persisted=persisted,
            dirty=dirty,
            sha256=payload.compute_sha256() if compute_sha else "",
            byte_size=payload.memory_bytes(),
            quality=qs,
            lod_meta=lm,
        )
        return SpatialChunk(meta=meta, payload=payload)

    def _get_payload(self, key: ChunkKey, allow_ssd: bool = True) -> ChunkPayload | None:
        ch = self.chunks.get(key)
        if ch is None:
            return None
        if ch.payload is not None:
            return ch.payload
        fb_gpu = (
            self.residency_mgr.get_l1_gpu_tuple(key, ch.meta.version)
            if self.residency_mgr is not None and hasattr(self.residency_mgr, "get_l1_gpu_tuple")
            else None
        )
        mat = ch.materialize_payload(self.chunk_size_m, fallback_gpu=fb_gpu)
        if mat is not None:
            return mat
        if self.residency_mgr is not None:
            if not allow_ssd and hasattr(self.residency_mgr, "get_cached_cpu"):
                return self.residency_mgr.get_cached_cpu(key, version=ch.meta.version)
            if allow_ssd:
                return self.residency_mgr.acquire_chunk_cpu(
                    key, expected_sha256=ch.meta.sha256 or None
                )
        return None

    def materialize_all_pending(self) -> int:
        """Materialize CPU payloads for any live chunks held exclusively on GPU."""
        count = 0
        with self._lock:
            for key, ch in self.chunks.items():
                if ch.payload is None and (
                    ch._gpu_staged is not None or self.residency_mgr is not None
                ):
                    fb_gpu = (
                        self.residency_mgr.get_l1_gpu_tuple(key, ch.meta.version)
                        if self.residency_mgr is not None
                        and hasattr(self.residency_mgr, "get_l1_gpu_tuple")
                        else None
                    )
                    if ch.materialize_payload(self.chunk_size_m, fallback_gpu=fb_gpu) is not None:
                        count += 1
        return count

    def insert_world_points(
        self,
        world_xyz: np.ndarray | torch.Tensor,
        rgb: np.ndarray | torch.Tensor,
        radius: np.ndarray | torch.Tensor,
        t_now: float,
        q: np.ndarray | torch.Tensor | None = None,
        farflag: np.ndarray | torch.Tensor | None = None,
        n_obs: np.ndarray | torch.Tensor | None = None,
        quality_kind: np.ndarray | torch.Tensor | None = None,
        ground_z: float | None = None,
        build_lods: bool = False,
    ) -> list[ChunkKey]:
        """Deterministically partition points into owning chunks and fuse incrementally."""
        pts = (
            world_xyz.detach().cpu().numpy()
            if torch.is_tensor(world_xyz)
            else np.asarray(world_xyz)
        )
        n = int(len(pts))
        if n == 0:
            return []
        rgb_np = rgb.detach().cpu().numpy() if torch.is_tensor(rgb) else np.asarray(rgb)
        if rgb_np.dtype != np.uint8:
            rgb_u8 = np.clip(np.round(rgb_np.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        else:
            rgb_u8 = rgb_np
        rad_np = radius.detach().cpu().numpy() if torch.is_tensor(radius) else np.asarray(radius)
        rad_f16 = rad_np.astype(np.float16)
        if q is None:
            q_f16 = rad_f16
        else:
            q_np = q.detach().cpu().numpy() if torch.is_tensor(q) else np.asarray(q)
            q_f16 = q_np.astype(np.float16)
        if farflag is None:
            far_b = np.zeros((n,), dtype=bool)
        else:
            far_np = (
                farflag.detach().cpu().numpy() if torch.is_tensor(farflag) else np.asarray(farflag)
            )
            far_b = far_np.astype(bool)
        nobs_f = (
            None
            if n_obs is None
            else (
                n_obs.detach().cpu().numpy() if torch.is_tensor(n_obs) else np.asarray(n_obs)
            ).astype(np.float32)
        )
        kind_u8 = (
            None
            if quality_kind is None
            else (
                quality_kind.detach().cpu().numpy()
                if torch.is_tensor(quality_kind)
                else np.asarray(quality_kind)
            ).astype(np.uint8)
        )
        t_arr = np.full((n,), float(t_now), dtype=np.float64)

        cijk = world_to_chunk_ijk_np(pts, self.chunk_size_m)
        sh = np.clip(cijk + (1 << 20), 0, (1 << 21) - 1)
        ck_code = (sh[:, 0] << 42) | (sh[:, 1] << 21) | sh[:, 2]
        order = np.argsort(ck_code, kind="mergesort")
        ck_ord = ck_code[order]
        ijk_ord = cijk[order]
        uniq = np.empty(n, dtype=bool)
        uniq[0] = True
        uniq[1:] = ck_ord[1:] != ck_ord[:-1]
        starts = np.nonzero(uniq)[0]
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n

        touched: list[ChunkKey] = []
        pts64 = pts.astype(np.float64)
        for s, e in zip(starts.tolist(), ends.tolist()):
            idx = order[s:e]
            key = ChunkKey(int(ijk_ord[s, 0]), int(ijk_ord[s, 1]), int(ijk_ord[s, 2]))
            origin = chunk_origin_np(key, self.chunk_size_m)
            loc_xyz = (pts64[idx] - origin[None, :]).astype(np.float32)
            self._save_backup(key)
            old_ch = self.chunks.get(key)
            old_payload = self._get_payload(key)
            merged = fuse_chunk_payload(
                old_payload,
                loc_xyz,
                rgb_u8[idx],
                rad_f16[idx],
                q_f16[idx],
                t_arr[idx],
                far_b[idx],
                nobs_f[idx] if nobs_f is not None else None,
                kind_u8[idx] if kind_u8 is not None else None,
                voxel_m=self.voxel_m,
                keep=self.keep,
                color_fuse=self.color_fuse,
                ground_z=ground_z,
                origin_z=float(origin[2]),
            )
            prev_ver = old_ch.meta.version if old_ch is not None else 0
            new_ch = self._make_chunk(
                key,
                merged,
                prev_version=prev_ver,
                residency="CPU_CACHE",
                persisted=False,
                dirty=True,
                build_lods=build_lods,
            )
            self.chunks[key] = new_ch
            self._record_chunk_put(key, new_ch)
            touched.append(key)

        self.version += 1
        if not self._in_txn:
            self.committed_version = self.version
        return touched

    def _flush_raw_archived_batches_locked(self) -> set[ChunkKey]:
        if not self._raw_archived_batches:
            return set()
        batches = list(self._raw_archived_batches)
        self._raw_archived_batches.clear()
        touched_all: set[ChunkKey] = set()
        for pts_np, rgb_u8, rad_f16, t_now, q_f16, far_b, nobs_f32 in batches:
            n = int(len(pts_np))
            if n == 0:
                continue
            cijk = world_to_chunk_ijk_np(pts_np, self.chunk_size_m)
            sh = np.clip(cijk + (1 << 20), 0, (1 << 21) - 1)
            ck_code = (sh[:, 0] << 42) | (sh[:, 1] << 21) | sh[:, 2]
            order = np.argsort(ck_code, kind="mergesort")
            ck_ord = ck_code[order]
            pts_o = pts_np[order]
            rgb_o = rgb_u8[order]
            rad_o = rad_f16[order]
            q_o = rad_o if q_f16 is None else q_f16[order]
            far_o = np.zeros(n, dtype=bool) if far_b is None else far_b[order]
            nobs_o = np.full(n, 2.0, dtype=np.float32) if nobs_f32 is None else nobs_f32[order]
            uniq = np.empty(n, dtype=bool)
            uniq[0] = True
            uniq[1:] = ck_ord[1:] != ck_ord[:-1]
            starts_np = np.nonzero(uniq)[0]
            ends_np = np.empty_like(starts_np)
            ends_np[:-1] = starts_np[1:]
            ends_np[-1] = n
            for code_val, s, e in zip(
                ck_ord[starts_np].tolist(), starts_np.tolist(), ends_np.tolist()
            ):
                key = ChunkKey.from_packed_int64(int(code_val))
                self._save_archive_backup(key)
                origin = chunk_origin_np(key, self.chunk_size_m)
                loc_xyz = np.ascontiguousarray(
                    (pts_o[s:e].astype(np.float64) - origin[None, :]).astype(np.float32)
                )
                n_k = e - s
                t_arr = np.full((n_k,), float(t_now), dtype=np.float64)
                nobs_s = np.ascontiguousarray(nobs_o[s:e], dtype=np.float32)
                far_s = np.ascontiguousarray(far_o[s:e], dtype=bool)
                qk, qc = classify_observations_np(nobs_s, farflag=far_s, t_seen=t_arr)
                add_p = ChunkPayload(
                    local_xyz=loc_xyz,
                    rgb=np.ascontiguousarray(rgb_o[s:e], dtype=np.uint8),
                    radius=np.ascontiguousarray(rad_o[s:e], dtype=np.float16),
                    q=np.ascontiguousarray(q_o[s:e], dtype=np.float16),
                    n_obs=nobs_s,
                    t_seen=t_arr,
                    farflag=far_s,
                    quality_kind=qk,
                    confidence=qc,
                    lods=None,
                )
                prev_tail = self._archived_tails.get(key)
                self._archived_tails[key] = (
                    (add_p,) if prev_tail is None else (prev_tail + (add_p,))
                )
                touched_all.add(key)
        return touched_all

    def append_archived_world_points(
        self,
        world_xyz: np.ndarray | torch.Tensor,
        rgb: np.ndarray | torch.Tensor,
        radius: np.ndarray | torch.Tensor,
        t_now: float,
        q: np.ndarray | torch.Tensor | None = None,
        farflag: np.ndarray | torch.Tensor | None = None,
        n_obs: np.ndarray | torch.Tensor | None = None,
    ) -> set[ChunkKey]:
        """O(1)-CPU deferred append of culled confirmed points into transaction-safe archive batches."""
        n = int(len(world_xyz))
        if n == 0:
            return set()
        pts_np = (
            world_xyz.detach().cpu().numpy()
            if torch.is_tensor(world_xyz)
            else np.asarray(world_xyz, dtype=np.float32)
        )
        if torch.is_tensor(rgb):
            rgb_t = rgb.detach()
            if rgb_t.dtype != torch.uint8:
                rgb_t = torch.clamp(torch.round(rgb_t.to(torch.float32) * 255.0), 0, 255).to(
                    torch.uint8
                )
            rgb_u8 = rgb_t.cpu().numpy()
        else:
            rgb_a = np.asarray(rgb)
            rgb_u8 = (
                np.clip(np.round(rgb_a.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
                if rgb_a.dtype != np.uint8
                else rgb_a
            )
        rad_f16 = (
            radius.detach().to(torch.float16).cpu().numpy()
            if torch.is_tensor(radius)
            else np.asarray(radius, dtype=np.float16)
        )
        q_f16 = (
            q.detach().to(torch.float16).cpu().numpy()
            if torch.is_tensor(q)
            else (None if q is None else np.asarray(q, dtype=np.float16))
        )
        far_b = (
            farflag.detach().bool().cpu().numpy()
            if torch.is_tensor(farflag)
            else (None if farflag is None else np.asarray(farflag, dtype=bool))
        )
        nobs_f32 = (
            n_obs.detach().to(torch.float32).cpu().numpy()
            if torch.is_tensor(n_obs)
            else (None if n_obs is None else np.asarray(n_obs, dtype=np.float32))
        )
        with self._lock:
            self._raw_archived_batches.append(
                (pts_np, rgb_u8, rad_f16, float(t_now), q_f16, far_b, nobs_f32)
            )
        return set()

    def flush_archived_tails(self, build_lods: bool = False, compute_sha: bool = False) -> int:
        """Merge buffered archived batches & tail slices into SpatialChunkMap chunks for lossless world persistence."""
        self.materialize_all_pending()
        with self._lock:
            self._flush_raw_archived_batches_locked()
            if not self._archived_tails:
                return 0
            merged_n = 0
            for key, parts in list(self._archived_tails.items()):
                if not parts:
                    continue
                tail_p = _concat_chunk_payloads(parts)
                old_ch = self.chunks.get(key)
                prev_v = old_ch.meta.version if old_ch is not None else 0
                if old_ch is not None:
                    live_p = self._get_payload(key, allow_ssd=True)
                    combined = (
                        _concat_chunk_payloads((tail_p, live_p)) if live_p is not None else tail_p
                    )
                else:
                    combined = tail_p
                new_ch = self._make_chunk(
                    key,
                    combined,
                    prev_version=prev_v,
                    residency="CPU_CACHE",
                    persisted=False,
                    dirty=True,
                    build_lods=build_lods,
                    compute_sha=compute_sha,
                )
                self._record_chunk_put(key, new_ch)
                self._live_sigs.pop(key, None)
                self._gpu_live_sigs.pop(key, None)
                merged_n += 1
            self._archived_tails.clear()
            if merged_n > 0:
                self.version += 1
                if not self._in_txn:
                    self.committed_version = self.version
            return merged_n

    def replace_or_merge_visible_window(
        self,
        world_xyz: np.ndarray | torch.Tensor,
        rgb: np.ndarray | torch.Tensor,
        radius: np.ndarray | torch.Tensor,
        t_now: float,
        archived_chunks: set[ChunkKey] | None = None,
        live_keys: set[ChunkKey] | None = None,
        build_lods: bool = False,
        defer_sha: bool = True,
        newly_archived: set[ChunkKey] | None = None,
        defer_cpu: bool = False,
    ) -> list[ChunkKey]:
        """Fast GPU/CPU sync of `visible_static()` into SpatialChunkMap with unchanged-chunk version reuse.

        - Inside an active transaction (`self._in_txn`), updates stay isolated from `committed_snapshot()` and
          residency invalidations wait until `commit_transaction()`.
        - Unchanged chunks retain their exact version and L1/L2 residency entries without redundant uploads.
        """
        arch_set = archived_chunks if archived_chunks is not None else set()
        newly_arch = newly_archived if newly_archived is not None else set()
        n = int(len(world_xyz))
        with self._lock:
            if n == 0:
                if live_keys:
                    for dk in list(live_keys - arch_set):
                        if dk in self._archived_tails:
                            tail_p = _concat_chunk_payloads(self._archived_tails[dk])
                            old_ch = self.chunks.get(dk)
                            prev_v = old_ch.meta.version if old_ch is not None else 0
                            self._save_archive_backup(dk)
                            self._archived_tails[dk] = (tail_p,)
                            self._live_sigs.pop(dk, None)
                            self._gpu_live_sigs.pop(dk, None)
                            new_ch = self._make_chunk(
                                dk,
                                tail_p,
                                prev_version=prev_v,
                                build_lods=build_lods,
                                compute_sha=not defer_sha,
                            )
                            self._record_chunk_put(dk, new_ch)
                            arch_set.add(dk)
                        else:
                            self._record_chunk_del(dk)
                    live_keys.clear()
                    self.version += 1
                    if not self._in_txn:
                        self.committed_version = self.version
                return []

            used_gpu_bucket = False
            gpu_sigs: list[tuple] | None = None
            changed_keys_gpu: set[ChunkKey] | None = None
            gpu_has_local = False
            gpu_chunk_tensors: dict[ChunkKey, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            seg_keys: list[ChunkKey] | None = None
            gpu_chunk_cpu_deferred = False
            if torch.is_tensor(world_xyz) and world_xyz.is_cuda:
                cijk_t = world_to_chunk_ijk_torch(world_xyz, self.chunk_size_m)
                can_fast_local_gpu = world_xyz.dtype == torch.float32
                use_i32 = bool(can_fast_local_gpu and (cijk_t.abs() < 512).all().item())
                if use_i32:
                    c32 = cijk_t.to(torch.int32) + 512
                    codes_t = (c32[:, 0] << 20) | (c32[:, 1] << 10) | c32[:, 2]
                    both_ok = True
                else:
                    codes_t, valid_t = pack_chunk_ijk_torch(cijk_t)
                    both_ok = bool(
                        (
                            valid_t.all()
                            & (
                                (cijk_t.abs() < 2048).all()
                                if can_fast_local_gpu
                                else valid_t.new_ones(())
                            )
                        ).item()
                    )
                if both_ok:
                    codes_s, order_t = torch.sort(codes_t)
                    pts_s = world_xyz[order_t].to(torch.float32)
                    rgb_t = (
                        rgb
                        if torch.is_tensor(rgb)
                        else torch.as_tensor(rgb, device=world_xyz.device)
                    )
                    if rgb_t.dtype != torch.uint8:
                        rgb_t = torch.clamp(
                            torch.round(rgb_t.to(torch.float32) * 255.0), 0, 255
                        ).to(torch.uint8)
                    rgb_s = rgb_t[order_t]
                    rad_t = (
                        radius
                        if torch.is_tensor(radius)
                        else torch.as_tensor(radius, device=world_xyz.device)
                    )
                    rad_s = rad_t.to(torch.float16)[order_t]
                    u_codes_t, counts_t = torch.unique_consecutive(codes_s, return_counts=True)
                    starts_t = torch.zeros_like(counts_t)
                    if counts_t.numel() > 1:
                        starts_t[1:] = torch.cumsum(counts_t[:-1], 0)
                    sigs_t = None
                    if os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1":
                        from kineticworld.native.cuda_boxes_ops import cuda_chunk_segment_sigs

                        sigs_t = cuda_chunk_segment_sigs(pts_s, rgb_s, rad_s, starts_t, counts_t)
                    u_codes_np = u_codes_t.cpu().numpy()
                    counts_np = counts_t.cpu().numpy()
                    sigs_np = sigs_t.cpu().numpy() if sigs_t is not None else None
                    cijk_s = (c32[order_t] - 512) if use_i32 else cijk_t[order_t]
                    del order_t, u_codes_t, counts_t, codes_s, codes_t, starts_t, sigs_t
                    if can_fast_local_gpu:
                        sel_pts = pts_s - cijk_s.to(torch.float32) * float(self.chunk_size_m)
                        gpu_has_local = True
                    else:
                        sel_pts = pts_s
                    del cijk_s
                    k_seg = len(u_codes_np)
                    seg_keys = []
                    gpu_sigs = [] if sigs_np is not None else None
                    changed_keys_gpu = set() if sigs_np is not None else None
                    changed_pts_slices = [] if sigs_np is not None else None
                    changed_rgb_slices = [] if sigs_np is not None else None
                    changed_rad_slices = [] if sigs_np is not None else None
                    changed_cpu_ranges: dict[ChunkKey, tuple[int, int]] = {}
                    ch_off = 0
                    g_off = 0
                    for i in range(k_seg):
                        cv = int(u_codes_np[i])
                        k_i = (
                            ChunkKey(
                                ((cv >> 20) & 1023) - 512,
                                ((cv >> 10) & 1023) - 512,
                                (cv & 1023) - 512,
                            )
                            if use_i32
                            else ChunkKey.from_packed_int64(cv)
                        )
                        seg_keys.append(k_i)
                        n_i = int(counts_np[i])
                        gs_e = g_off + n_i
                        if sigs_np is not None:
                            gsig = (n_i, int(sigs_np[i, 0]), int(sigs_np[i, 1]))
                            gpu_sigs.append(gsig)
                            old_ch_i = self.chunks.get(k_i)
                            unchanged = (
                                old_ch_i is not None
                                and k_i not in newly_arch
                                and self._gpu_live_sigs.get(k_i) == gsig
                                and (
                                    not build_lods
                                    or old_ch_i.meta.lod_meta.n_lod1 > 0
                                    or old_ch_i.meta.n_points < 4
                                )
                            )
                            if not unchanged:
                                changed_keys_gpu.add(k_i)
                                c_sl = rgb_s[g_off:gs_e]
                                r_sl = rad_s[g_off:gs_e]
                                # _gpu_staged expects WORLD-frame xyz (residency L1 & materialize_payload subtract origin)
                                gpu_chunk_tensors[k_i] = (pts_s[g_off:gs_e], c_sl, r_sl)
                                changed_pts_slices.append(sel_pts[g_off:gs_e])
                                changed_rgb_slices.append(c_sl)
                                changed_rad_slices.append(r_sl)
                                changed_cpu_ranges[k_i] = (ch_off, ch_off + n_i)
                                ch_off += n_i
                        g_off = gs_e
                    if sigs_np is not None:
                        if ch_off > 0:
                            ch_pts_all = (
                                torch.cat(changed_pts_slices, dim=0)
                                if len(changed_pts_slices) > 1
                                else changed_pts_slices[0]
                            )
                            ch_rgb_all = (
                                torch.cat(changed_rgb_slices, dim=0)
                                if len(changed_rgb_slices) > 1
                                else changed_rgb_slices[0]
                            )
                            ch_rad_all = (
                                torch.cat(changed_rad_slices, dim=0)
                                if len(changed_rad_slices) > 1
                                else changed_rad_slices[0]
                            )
                            pts_cpu = ch_pts_all.cpu().numpy()
                            rgb_cpu = ch_rgb_all.cpu().numpy()
                            rad_cpu = ch_rad_all.cpu().numpy()
                            del ch_pts_all, ch_rgb_all, ch_rad_all
                        else:
                            pts_cpu = rgb_cpu = rad_cpu = None
                        del (
                            changed_pts_slices,
                            changed_rgb_slices,
                            changed_rad_slices,
                            sel_pts,
                            pts_s,
                        )
                        gpu_chunk_cpu_deferred = True
                    else:
                        pts_cpu = sel_pts.cpu().numpy()
                        rgb_cpu = rgb_s.cpu().numpy()
                        rad_cpu = rad_s.cpu().numpy()
                        del sel_pts, pts_s
                    del rgb_s, rad_s
                    used_gpu_bucket = True

            if not used_gpu_bucket:
                pts_np = (
                    world_xyz.detach().cpu().numpy()
                    if torch.is_tensor(world_xyz)
                    else np.asarray(world_xyz)
                )
                rgb_np = rgb.detach().cpu().numpy() if torch.is_tensor(rgb) else np.asarray(rgb)
                rgb_u8 = (
                    np.clip(np.round(rgb_np.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
                    if rgb_np.dtype != np.uint8
                    else rgb_np
                )
                rad_f16 = (
                    radius.detach().cpu().numpy() if torch.is_tensor(radius) else np.asarray(radius)
                ).astype(np.float16)
                cijk = world_to_chunk_ijk_np(pts_np, self.chunk_size_m)
                sh = np.clip(cijk + (1 << 20), 0, (1 << 21) - 1)
                ck_code = (sh[:, 0] << 42) | (sh[:, 1] << 21) | sh[:, 2]
                order = np.argsort(ck_code, kind="mergesort")
                ck_ord = ck_code[order]
                pts_cpu = np.ascontiguousarray(pts_np[order])
                rgb_cpu = np.ascontiguousarray(rgb_u8[order])
                rad_cpu = np.ascontiguousarray(rad_f16[order])
                uniq = np.empty(n, dtype=bool)
                uniq[0] = True
                uniq[1:] = ck_ord[1:] != ck_ord[:-1]
                starts_np = np.nonzero(uniq)[0]
                ends_np = np.empty_like(starts_np)
                ends_np[:-1] = starts_np[1:]
                ends_np[-1] = n
                u_codes_np = ck_ord[starts_np]
                counts_np = ends_np - starts_np

            touched: list[ChunkKey] = []
            touched_set: set[ChunkKey] = set()
            changed_any = False
            offset = 0
            t_seen_scalar = np.array([float(t_now)], dtype=np.float64)
            t_seen_scalar.setflags(write=False)
            gpu_chunk_cpu_deferred = locals().get("gpu_chunk_cpu_deferred", False)
            if seg_keys is None:
                seg_keys = [ChunkKey.from_packed_int64(int(cv)) for cv in u_codes_np.tolist()]
            for idx_seg, (key, cnt_val) in enumerate(zip(seg_keys, counts_np.tolist())):
                touched.append(key)
                touched_set.add(key)
                if changed_keys_gpu is not None and key not in changed_keys_gpu:
                    continue
                n_k = int(cnt_val)
                gsig_cur = gpu_sigs[idx_seg] if gpu_sigs is not None else None
                old_ch = self.chunks.get(key)
                prev_ver = old_ch.meta.version if old_ch is not None else 0

                need_ssd_merge = (
                    key in arch_set
                    and old_ch is not None
                    and key not in self._live_sigs
                    and key not in self._gpu_live_sigs
                    and key not in self._archived_tails
                )
                if (
                    gpu_chunk_cpu_deferred
                    and gsig_cur is not None
                    and not need_ssd_merge
                    and key not in newly_arch
                ):
                    if (
                        old_ch is not None
                        and self._gpu_live_sigs.get(key) == gsig_cur
                        and (
                            not build_lods
                            or old_ch.meta.lod_meta.n_lod1 > 0
                            or old_ch.meta.n_points < 4
                        )
                    ):
                        continue
                if gpu_chunk_cpu_deferred and key in changed_cpu_ranges:
                    s, e = changed_cpu_ranges[key]
                    pts_sub = pts_cpu[s:e]
                    rgb_sub = (
                        rgb_cpu[s:e]
                        if rgb_cpu[s:e].flags.c_contiguous
                        else np.ascontiguousarray(rgb_cpu[s:e], dtype=np.uint8)
                    )
                    rad_sub = (
                        rad_cpu[s:e]
                        if rad_cpu[s:e].flags.c_contiguous
                        else np.ascontiguousarray(rad_cpu[s:e], dtype=np.float16)
                    )
                    if gpu_has_local:
                        loc_xyz = (
                            pts_sub
                            if pts_sub.flags.c_contiguous
                            else np.ascontiguousarray(pts_sub, dtype=np.float32)
                        )
                    else:
                        origin = chunk_origin_np(key, self.chunk_size_m)
                        if abs(origin[0]) < 1e5 and abs(origin[1]) < 1e5 and abs(origin[2]) < 1e5:
                            loc_xyz = np.ascontiguousarray(
                                pts_sub - origin[None, :].astype(np.float32)
                            )
                        else:
                            loc_xyz = np.ascontiguousarray(
                                (pts_sub.astype(np.float64) - origin[None, :]).astype(np.float32)
                            )
                else:
                    s = offset
                    e = s + n_k
                    offset = e
                    # Skip per-chunk GPU re-checks only on chunks that actually changed
                    pts_sub = pts_cpu[s:e]
                    rgb_sub = (
                        rgb_cpu[s:e]
                        if rgb_cpu[s:e].flags.c_contiguous
                        else np.ascontiguousarray(rgb_cpu[s:e], dtype=np.uint8)
                    )
                    rad_sub = (
                        rad_cpu[s:e]
                        if rad_cpu[s:e].flags.c_contiguous
                        else np.ascontiguousarray(rad_cpu[s:e], dtype=np.float16)
                    )
                    if gpu_has_local:
                        loc_xyz = (
                            pts_sub
                            if pts_sub.flags.c_contiguous
                            else np.ascontiguousarray(pts_sub, dtype=np.float32)
                        )
                    else:
                        origin = chunk_origin_np(key, self.chunk_size_m)
                        if abs(origin[0]) < 1e5 and abs(origin[1]) < 1e5 and abs(origin[2]) < 1e5:
                            loc_xyz = np.ascontiguousarray(
                                pts_sub - origin[None, :].astype(np.float32)
                            )
                        else:
                            loc_xyz = np.ascontiguousarray(
                                (pts_sub.astype(np.float64) - origin[None, :]).astype(np.float32)
                            )
                if (
                    old_ch is not None
                    and key not in newly_arch
                    and n_k == old_ch.meta.n_points
                    and old_ch.payload is not None
                    and old_ch.payload.matches_fast(loc_xyz, rgb_sub, rad_sub)
                    and (
                        not build_lods
                        or old_ch.meta.lod_meta.n_lod1 > 0
                        or old_ch.meta.n_points < 4
                    )
                ):
                    continue
                live_sig = None

                if (
                    live_sig is not None
                    and old_ch is not None
                    and key not in newly_arch
                    and self._live_sigs.get(key) == live_sig
                    and (
                        not build_lods
                        or old_ch.meta.lod_meta.n_lod1 > 0
                        or old_ch.meta.n_points < 4
                    )
                ):
                    continue

                if (
                    gsig_cur is not None
                    and old_ch is not None
                    and self._gpu_live_sigs.get(key) == gsig_cur
                    and (
                        not build_lods
                        or old_ch.meta.lod_meta.n_lod1 > 0
                        or old_ch.meta.n_points < 4
                    )
                ):
                    continue

                live_p = ChunkPayload(
                    local_xyz=loc_xyz,
                    rgb=rgb_sub,
                    radius=rad_sub,
                    q=rad_sub,
                    n_obs=_const_view(_C_NOBS_2, n_k),
                    t_seen=_const_view(t_seen_scalar, n_k),
                    farflag=_const_view(_C_FAR_F, n_k),
                    quality_kind=_const_view(_C_QK_CONF, n_k),
                    confidence=_const_view(_C_CONF_85, n_k),
                    lods=None,
                )
                qs_fast: ChunkQualityStats | None = None
                if (
                    key in arch_set
                    and old_ch is not None
                    and key not in self._live_sigs
                    and key not in self._gpu_live_sigs
                    and key not in self._archived_tails
                ):
                    # Standalone / continue-world merge for pre-existing SSD chunk not yet in live cache
                    old_payload = self._get_payload(key, allow_ssd=True)
                    merged = fuse_chunk_payload(
                        old_payload,
                        loc_xyz,
                        rgb_sub,
                        rad_sub,
                        rad_sub,
                        np.full((n_k,), float(t_now), dtype=np.float64),
                        np.zeros((n_k,), dtype=bool),
                        np.full((n_k,), 2.0, dtype=np.float32),
                        np.full((n_k,), int(ObservationQuality.REAL_CONFIRMED), dtype=np.uint8),
                        voxel_m=self.voxel_m,
                        keep=self.keep,
                        color_fuse=self.color_fuse,
                    )
                    arch_set.discard(key)
                else:
                    merged = live_p
                    qs_fast = ChunkQualityStats(
                        total=n_k,
                        real_confirmed=n_k,
                        mean_confidence=0.85,
                        min_t_seen=float(t_now),
                        max_t_seen=float(t_now),
                    )

                new_ch = self._make_chunk(
                    key,
                    merged,
                    prev_version=prev_ver,
                    residency="CPU_CACHE",
                    persisted=False,
                    dirty=True,
                    build_lods=build_lods,
                    compute_sha=not defer_sha,
                    quality_stats=qs_fast,
                )
                if qs_fast is not None and key in gpu_chunk_tensors:
                    new_ch._gpu_staged = gpu_chunk_tensors[key]
                self._save_archive_backup(key)
                self._live_sigs[key] = live_sig if live_sig is not None else n_k
                if gsig_cur is not None:
                    self._gpu_live_sigs[key] = gsig_cur
                self._record_chunk_put(key, new_ch)
                changed_any = True

            # Materialize any chunks that left visible_static() completely and only live in `_archived_tails`
            left_visible = (
                newly_arch | (live_keys if live_keys is not None else set())
            ) - touched_set
            for ak in left_visible:
                if ak in self._archived_tails:
                    if ak in newly_arch or ak in self._live_sigs or ak in self._gpu_live_sigs:
                        old_ch = self.chunks.get(ak)
                        prev_ver = old_ch.meta.version if old_ch is not None else 0
                        tail_p = _concat_chunk_payloads(self._archived_tails[ak])
                        self._save_archive_backup(ak)
                        self._archived_tails[ak] = (tail_p,)
                        self._live_sigs.pop(ak, None)
                        self._gpu_live_sigs.pop(ak, None)
                        new_ch = self._make_chunk(
                            ak,
                            tail_p,
                            prev_version=prev_ver,
                            residency="CPU_CACHE",
                            persisted=False,
                            dirty=True,
                            build_lods=build_lods,
                            compute_sha=not defer_sha,
                        )
                        self._record_chunk_put(ak, new_ch)
                        changed_any = True
                    arch_set.add(ak)

            if live_keys is not None:
                for stale_k in list(live_keys - touched_set - arch_set):
                    self._save_archive_backup(stale_k)
                    self._live_sigs.pop(stale_k, None)
                    self._gpu_live_sigs.pop(stale_k, None)
                    self._record_chunk_del(stale_k)
                    changed_any = True
                live_keys.clear()
                live_keys.update(touched_set)
            if changed_any or not touched:
                self.version += 1
                if not self._in_txn:
                    self.committed_version = self.version
            return touched

    def carve_aabb(self, bmin: Sequence[float], bmax: Sequence[float]) -> int:
        """Remove points falling inside world AABB [bmin, bmax] across overlapping chunks only."""
        lo = np.asarray(bmin, dtype=np.float64)
        hi = np.asarray(bmax, dtype=np.float64)
        removed = 0
        with self._lock:
            for key in list(self.chunks.keys()):
                ch = self.chunks[key]
                cmin = np.asarray(ch.meta.bounds_min, dtype=np.float64)
                cmax = np.asarray(ch.meta.bounds_max, dtype=np.float64)
                if not np.all((cmax >= lo) & (cmin <= hi)):
                    continue
                p = self._get_payload(key, allow_ssd=True)
                if p is None or len(p) == 0:
                    continue
                w = local_to_world_np(p.local_xyz, ch.origin_np, out_dtype=np.float64)
                inside = np.all((w >= lo[None, :]) & (w <= hi[None, :]), axis=1)
                n_bad = int(np.sum(inside))
                if n_bad == 0:
                    continue
                removed += n_bad
                keep_m = ~inside
                if not np.any(keep_m):
                    self._record_chunk_del(key)
                else:
                    trimmed = ChunkPayload(
                        local_xyz=p.local_xyz[keep_m],
                        rgb=p.rgb[keep_m],
                        radius=p.radius[keep_m],
                        q=p.q[keep_m],
                        n_obs=p.n_obs[keep_m],
                        t_seen=p.t_seen[keep_m],
                        farflag=p.farflag[keep_m],
                        quality_kind=p.quality_kind[keep_m],
                        confidence=p.confidence[keep_m],
                        lods=None,
                    )
                    self._record_chunk_put(
                        key,
                        self._make_chunk(key, trimmed, prev_version=ch.meta.version, dirty=True),
                    )
            if removed:
                self.version += 1
                if not self._in_txn:
                    self.committed_version = self.version
        return removed

    def apply_pose_delta(
        self,
        T_delta: np.ndarray,
        region_center: Sequence[float] | None = None,
        region_radius_m: float | None = None,
    ) -> int:
        """Apply rigid SE(3) pose correction to affected chunks and re-bin across chunk boundaries cleanly."""
        T = np.asarray(T_delta, dtype=np.float64).reshape(4, 4)
        R = T[:3, :3]
        t = T[:3, 3]
        with self._lock:
            affected: list[ChunkKey] = []
            for key, ch in self.chunks.items():
                if region_center is not None and region_radius_m is not None:
                    c = np.asarray(region_center, dtype=np.float64)
                    cmin = np.asarray(ch.meta.bounds_min, dtype=np.float64)
                    cmax = np.asarray(ch.meta.bounds_max, dtype=np.float64)
                    clamped = np.clip(c, cmin, cmax)
                    if float(np.sum((clamped - c) ** 2)) > float(region_radius_m) ** 2:
                        continue
                affected.append(key)
            if not affected:
                return 0
            moved_pts = 0
            collected: list[tuple[np.ndarray, ChunkPayload]] = []
            for key in affected:
                ch = self.chunks.get(key)
                p = self._get_payload(key, allow_ssd=True)
                self._record_chunk_del(key)
                if ch is None or p is None or len(p) == 0:
                    continue
                w = local_to_world_np(p.local_xyz, ch.origin_np, out_dtype=np.float64)
                w_new = w @ R.T + t[None, :]
                moved_pts += len(p)
                collected.append((w_new, p))
            for w_new, p in collected:
                cijk = world_to_chunk_ijk_np(w_new, self.chunk_size_m)
                sh = np.clip(cijk + (1 << 20), 0, (1 << 21) - 1)
                ck_code = (sh[:, 0] << 42) | (sh[:, 1] << 21) | sh[:, 2]
                order = np.argsort(ck_code, kind="mergesort")
                ck_ord = ck_code[order]
                ijk_ord = cijk[order]
                n = len(w_new)
                uniq = np.empty(n, dtype=bool)
                uniq[0] = True
                uniq[1:] = ck_ord[1:] != ck_ord[:-1]
                starts = np.nonzero(uniq)[0]
                ends = np.empty_like(starts)
                ends[:-1] = starts[1:]
                ends[-1] = n
                for s, e in zip(starts.tolist(), ends.tolist()):
                    idx = order[s:e]
                    dk = ChunkKey(int(ijk_ord[s, 0]), int(ijk_ord[s, 1]), int(ijk_ord[s, 2]))
                    origin = chunk_origin_np(dk, self.chunk_size_m)
                    loc = (w_new[idx] - origin[None, :]).astype(np.float32)
                    old_ch = self.chunks.get(dk)
                    merged = fuse_chunk_payload(
                        self._get_payload(dk, allow_ssd=True) if old_ch is not None else None,
                        loc,
                        p.rgb[idx],
                        p.radius[idx],
                        p.q[idx],
                        p.t_seen[idx],
                        p.farflag[idx],
                        p.n_obs[idx],
                        p.quality_kind[idx],
                        voxel_m=self.voxel_m,
                        keep=self.keep,
                        color_fuse=self.color_fuse,
                    )
                    prev_ver = old_ch.meta.version if old_ch is not None else 0
                    self._record_chunk_put(
                        dk, self._make_chunk(dk, merged, prev_version=prev_ver, dirty=True)
                    )
            self.version += 1
            if not self._in_txn:
                self.committed_version = self.version
            return moved_pts

    def query_quality_stats(
        self, bmin: Sequence[float] | None = None, bmax: Sequence[float] | None = None
    ) -> ChunkQualityStats:
        """Aggregate ObservationQuality statistics across the whole map or an AABB region."""
        totals = np.zeros(8, dtype=np.int64)
        conf_sum = 0.0
        n_all = 0
        tmin, tmax = float("inf"), float("-inf")
        for ch in self.chunks.values():
            if bmin is not None and bmax is not None:
                cmin = np.asarray(ch.meta.bounds_min, dtype=np.float64)
                cmax = np.asarray(ch.meta.bounds_max, dtype=np.float64)
                if not np.all((cmax >= np.asarray(bmin)) & (cmin <= np.asarray(bmax))):
                    continue
            qs = ch.meta.quality
            if qs.total <= 0:
                continue
            totals[ObservationQuality.REAL_CONFIRMED] += qs.real_confirmed
            totals[ObservationQuality.REAL_SINGLE] += qs.real_single
            totals[ObservationQuality.AI_DEPTH] += qs.ai_depth
            totals[ObservationQuality.COMPLETED] += qs.completed
            totals[ObservationQuality.NEURAL_ENHANCED] += qs.neural_enhanced
            totals[ObservationQuality.INFERRED_FILL] += qs.inferred_fill
            totals[ObservationQuality.STALE] += qs.stale
            totals[ObservationQuality.UNKNOWN] += qs.unknown
            conf_sum += qs.mean_confidence * qs.total
            n_all += qs.total
            tmin = min(tmin, qs.min_t_seen)
            tmax = max(tmax, qs.max_t_seen)
        if n_all == 0:
            return ChunkQualityStats()
        return ChunkQualityStats(
            total=int(n_all),
            real_confirmed=int(totals[ObservationQuality.REAL_CONFIRMED]),
            real_single=int(totals[ObservationQuality.REAL_SINGLE]),
            ai_depth=int(totals[ObservationQuality.AI_DEPTH]),
            completed=int(totals[ObservationQuality.COMPLETED]),
            neural_enhanced=int(totals[ObservationQuality.NEURAL_ENHANCED]),
            inferred_fill=int(totals[ObservationQuality.INFERRED_FILL]),
            stale=int(totals[ObservationQuality.STALE]),
            unknown=int(totals[ObservationQuality.UNKNOWN]),
            mean_confidence=conf_sum / n_all,
            min_t_seen=0.0 if tmin == float("inf") else tmin,
            max_t_seen=0.0 if tmax == float("-inf") else tmax,
        )

    def merge_from(
        self,
        other: "SpatialChunkMap",
        T_dst_src: np.ndarray | None = None,
        build_lods: bool = False,
    ) -> int:
        """Safely merge another SpatialChunkMap into self only if CRS/alignment matches."""
        T = validate_or_align_world_ref(self.world_ref, other.world_ref, T_dst_src=T_dst_src)
        R, t = T[:3, :3], T[:3, 3]
        total_merged = 0
        for key, ch in other.chunks.items():
            p = other._get_payload(key)
            if p is None or len(p) == 0:
                continue
            w = local_to_world_np(p.local_xyz, ch.origin_np, out_dtype=np.float64)
            w_dst = w @ R.T + t[None, :]
            self.insert_world_points(
                w_dst,
                p.rgb,
                p.radius,
                t_now=float(np.max(p.t_seen)) if len(p.t_seen) else 0.0,
                q=p.q,
                farflag=p.farflag,
                n_obs=p.n_obs,
                quality_kind=p.quality_kind,
                build_lods=build_lods,
            )
            total_merged += len(p)
        return total_merged

    def gather_world_arrays(
        self, keys: Iterable[ChunkKey] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collect (xyz f32, rgb u8, rad f16) for selected chunks (avoid on 100M worlds unless streaming!)."""
        sel_keys = list(self.chunks.keys()) if keys is None else list(keys)
        xs, cs, rs = [], [], []
        for k in sel_keys:
            ch = self.chunks.get(k)
            if ch is None:
                continue
            p = self._get_payload(k)
            if p is None or len(p) == 0:
                continue
            xs.append(local_to_world_np(p.local_xyz, ch.origin_np, out_dtype=np.float32))
            cs.append(p.rgb)
            rs.append(p.radius)
        if not xs:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0,), dtype=np.float16),
            )
        return np.concatenate(xs, axis=0), np.concatenate(cs, axis=0), np.concatenate(rs, axis=0)
