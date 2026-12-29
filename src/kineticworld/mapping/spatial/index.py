"""spatial mapping-02: High-performance hierarchical chunk + sub-cell spatial index with brute-force reference verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

from kineticworld.mapping.spatial.coords import (
    ChunkKey,
    chunk_bounds_np,
    chunk_origin_np,
    world_to_chunk_ijk_np,
)

# ---------------------------------------------------------------------------
# Morton 3D encoders (21 bits per axis -> 63-bit Z-order curve key)
# ---------------------------------------------------------------------------


def _part1by2_np(n: np.ndarray) -> np.ndarray:
    n = n.astype(np.int64) & 0x1FFFFF
    n = (n | (n << 32)) & 0x1F00000000FFFF
    n = (n | (n << 16)) & 0x1F0000FF0000FF
    n = (n | (n << 8)) & 0x100F00F00F00F00F
    n = (n | (n << 4)) & 0x10C30C30C30C30C3
    n = (n | (n << 2)) & 0x1249249249249249
    return n


def morton3d_encode_np(ijk: np.ndarray, signed_bias: int = 1 << 20) -> np.ndarray:
    """Encode integer grid coordinates (N, 3) into 63-bit Morton Z-order keys (supports negative coords)."""
    s = np.clip(ijk.astype(np.int64) + signed_bias, 0, (1 << 21) - 1)
    return _part1by2_np(s[:, 0]) | (_part1by2_np(s[:, 1]) << 1) | (_part1by2_np(s[:, 2]) << 2)


def _part1by2_torch(n: torch.Tensor) -> torch.Tensor:
    n = n.to(torch.int64) & 0x1FFFFF
    n = (n | (n << 32)) & 0x1F00000000FFFF
    n = (n | (n << 16)) & 0x1F0000FF0000FF
    n = (n | (n << 8)) & 0x100F00F00F00F00F
    n = (n | (n << 4)) & 0x10C30C30C30C30C3
    n = (n | (n << 2)) & 0x1249249249249249
    return n


def morton3d_encode_torch(ijk: torch.Tensor, signed_bias: int = 1 << 20) -> torch.Tensor:
    s = torch.clamp(ijk.to(torch.int64) + signed_bias, 0, (1 << 21) - 1)
    return (
        _part1by2_torch(s[:, 0]) | (_part1by2_torch(s[:, 1]) << 1) | (_part1by2_torch(s[:, 2]) << 2)
    )


# ---------------------------------------------------------------------------
# Exact brute-force reference oracles (used to verify spatial index parity)
# ---------------------------------------------------------------------------


def brute_force_aabb(xyz: np.ndarray, bmin: Sequence[float], bmax: Sequence[float]) -> np.ndarray:
    lo = np.asarray(bmin, dtype=np.float64)
    hi = np.asarray(bmax, dtype=np.float64)
    p = np.asarray(xyz, dtype=np.float64)
    m = np.all((p >= lo[None, :]) & (p <= hi[None, :]), axis=1)
    return np.nonzero(m)[0].astype(np.int64)


def brute_force_radius(xyz: np.ndarray, center: Sequence[float], radius_m: float) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    p = np.asarray(xyz, dtype=np.float64)
    d2 = np.sum((p - c[None, :]) ** 2, axis=1)
    return np.nonzero(d2 <= float(radius_m) ** 2)[0].astype(np.int64)


def brute_force_frustum(
    xyz: np.ndarray,
    K: np.ndarray,
    T_cw: np.ndarray,
    H: int,
    W: int,
    near: float = 0.5,
    max_dist: float = 250.0,
    pad_px: float = 16.0,
) -> np.ndarray:
    p = np.asarray(xyz, dtype=np.float64)
    if len(p) == 0:
        return np.zeros((0,), dtype=np.int64)
    T = np.asarray(T_cw, dtype=np.float64)
    Km = np.asarray(K, dtype=np.float64)
    q = p @ T[:3, :3].T + T[:3, 3][None, :]
    z = q[:, 2]
    in_z = (z > float(near)) & (z < float(max_dist))
    zc = np.maximum(z, 1e-4)
    u = Km[0, 0] * (q[:, 0] / zc) + Km[0, 2]
    v = Km[1, 1] * (q[:, 1] / zc) + Km[1, 2]
    m = (
        in_z
        & (u >= -float(pad_px))
        & (u < float(W) + float(pad_px))
        & (v >= -float(pad_px))
        & (v < float(H) + float(pad_px))
    )
    return np.nonzero(m)[0].astype(np.int64)


def brute_force_neighbors(pts: np.ndarray, queries: np.ndarray, cell_m: float) -> np.ndarray:
    """Boolean mask of length len(queries): True where >=1 point of pts falls in query's 3x3x3 cell block."""
    if len(pts) == 0 or len(queries) == 0:
        return np.zeros((len(queries),), dtype=bool)
    p_ijk = np.floor(np.asarray(pts, dtype=np.float64) / float(cell_m)).astype(np.int64)
    q_ijk = np.floor(np.asarray(queries, dtype=np.float64) / float(cell_m)).astype(np.int64)
    # Exact Chebyshev distance <= 1 in cell coordinates
    diff = np.abs(q_ijk[:, None, :] - p_ijk[None, :, :])
    return np.any(np.max(diff, axis=2) <= 1, axis=1)


# ---------------------------------------------------------------------------
# GPU-accelerated voxel deduplication helper
# ---------------------------------------------------------------------------


def fast_gpu_voxel_dedup(
    xyz: torch.Tensor,
    voxel_m: float,
    scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized chunk-local/bounded-world voxel deduplication returning kept indices."""
    n = int(xyz.shape[0])
    if n == 0:
        return torch.zeros((0,), dtype=torch.long, device=xyz.device)
    ijk = torch.floor(xyz.to(torch.float64) / float(voxel_m)).to(torch.int64)
    sh = torch.clamp(ijk + (1 << 20), 0, (1 << 21) - 1)
    keys = (sh[:, 0] << 42) | (sh[:, 1] << 21) | sh[:, 2]
    if scores is None:
        ks, order = torch.sort(keys)
        _, counts = torch.unique_consecutive(ks, return_counts=True)
        return order[torch.cumsum(counts, 0) - 1]
    # Keep max score per unique key
    ks, order = torch.sort(keys)
    _, inv, counts = torch.unique_consecutive(ks, return_inverse=True, return_counts=True)
    last = order[torch.cumsum(counts, 0) - 1]
    multi = counts > 1
    if bool(multi.any()):
        dup = multi[inv]
        mc = int(multi.sum())
        pts_c = order[dup]
        inv_c = torch.unique_consecutive(inv[dup], return_inverse=True)[1]
        sc_c = scores[pts_c].float()
        max_sc = torch.full((mc,), -1e30, device=xyz.device).scatter_reduce_(0, inv_c, sc_c, "amax")
        cand = torch.where(sc_c == max_sc[inv_c], pts_c, torch.full_like(pts_c, -1))
        last[multi] = torch.full((mc,), -1, dtype=torch.long, device=xyz.device).scatter_reduce_(
            0, inv_c, cand, "amax"
        )
    return last


# ---------------------------------------------------------------------------
# Hierarchical Chunk + Sub-Cell CSR Spatial Index
# ---------------------------------------------------------------------------


@dataclass
class IndexedChunk:
    """Single spatial chunk sorted into sub-cells with O(1) CSR slice lookup."""

    key: ChunkKey
    origin: np.ndarray  # (3,) float64
    bmin: np.ndarray  # (3,) float64
    bmax: np.ndarray  # (3,) float64
    local_xyz: np.ndarray  # (N, 3) float32 sorted by sub-cell
    orig_indices: np.ndarray  # (N,) int64 mapping into source array if built from flat array
    cell_m: float
    grid_dim: int
    cell_codes: np.ndarray  # (M,) int32 unique sorted linear cell codes inside chunk
    cell_starts: np.ndarray  # (M,) int32
    cell_ends: np.ndarray  # (M,) int32


class ChunkSpatialIndex:
    """Two-level hierarchical spatial index (chunk AABBs + intra-chunk sorted sub-cell CSR)."""

    def __init__(self, chunk_size_m: float = 32.0, subcell_m: float = 2.0) -> None:
        self.chunk_size_m = float(chunk_size_m)
        self.subcell_m = float(subcell_m)
        self.grid_dim = max(1, int(round(self.chunk_size_m / self.subcell_m)))
        self.chunks: list[IndexedChunk] = []
        self._key_to_pos: dict[ChunkKey, int] = {}
        self._bmin_arr = np.zeros((0, 3), dtype=np.float64)
        self._bmax_arr = np.zeros((0, 3), dtype=np.float64)
        self.total_points: int = 0

    def _build_chunk_bucket(
        self,
        key: ChunkKey,
        local_xyz: np.ndarray,
        orig_indices: np.ndarray,
    ) -> IndexedChunk:
        origin = chunk_origin_np(key, self.chunk_size_m)
        bmin, bmax = chunk_bounds_np(key, self.chunk_size_m)
        n = int(len(local_xyz))
        if n == 0:
            return IndexedChunk(
                key=key,
                origin=origin,
                bmin=bmin,
                bmax=bmax,
                local_xyz=np.zeros((0, 3), dtype=np.float32),
                orig_indices=np.zeros((0,), dtype=np.int64),
                cell_m=self.subcell_m,
                grid_dim=self.grid_dim,
                cell_codes=np.zeros((0,), dtype=np.int32),
                cell_starts=np.zeros((0,), dtype=np.int32),
                cell_ends=np.zeros((0,), dtype=np.int32),
            )
        g = self.grid_dim
        sijk = np.clip(
            np.floor(local_xyz.astype(np.float64) / self.subcell_m).astype(np.int64), 0, g - 1
        )
        codes = (sijk[:, 0] * (g * g) + sijk[:, 1] * g + sijk[:, 2]).astype(np.int32)
        order = np.argsort(codes, kind="mergesort")
        c_ord = codes[order]
        xyz_ord = np.ascontiguousarray(local_xyz[order], dtype=np.float32)
        idx_ord = np.ascontiguousarray(orig_indices[order], dtype=np.int64)
        uniq = np.empty(n, dtype=bool)
        uniq[0] = True
        uniq[1:] = c_ord[1:] != c_ord[:-1]
        starts = np.nonzero(uniq)[0].astype(np.int32)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n
        return IndexedChunk(
            key=key,
            origin=origin,
            bmin=bmin,
            bmax=bmax,
            local_xyz=xyz_ord,
            orig_indices=idx_ord,
            cell_m=self.subcell_m,
            grid_dim=g,
            cell_codes=c_ord[starts],
            cell_starts=starts,
            cell_ends=ends,
        )

    def _rebuild_aabb_table(self) -> None:
        if not self.chunks:
            self._bmin_arr = np.zeros((0, 3), dtype=np.float64)
            self._bmax_arr = np.zeros((0, 3), dtype=np.float64)
            self.total_points = 0
            return
        self._bmin_arr = np.stack([c.bmin for c in self.chunks], axis=0)
        self._bmax_arr = np.stack([c.bmax for c in self.chunks], axis=0)
        self.total_points = sum(int(len(c.local_xyz)) for c in self.chunks)

    @classmethod
    def from_points(
        cls, world_xyz: np.ndarray, chunk_size_m: float = 32.0, subcell_m: float = 2.0
    ) -> "ChunkSpatialIndex":
        """Build two-level chunk + sub-cell CSR index over world points (N, 3)."""
        idx = cls(chunk_size_m=chunk_size_m, subcell_m=subcell_m)
        pts = np.asarray(world_xyz, dtype=np.float64)
        n = int(len(pts))
        if n == 0:
            return idx
        cijk = world_to_chunk_ijk_np(pts, chunk_size_m)
        # Lex-sort by (cx, cy, cz) using float64-exact integer coordinates (zero bit truncation)
        sh = np.clip(cijk + (1 << 20), 0, (1 << 21) - 1)
        ck_code = (sh[:, 0] << 42) | (sh[:, 1] << 21) | sh[:, 2]
        order = np.argsort(ck_code, kind="mergesort")
        ck_ord = ck_code[order]
        ijk_ord = cijk[order]
        pts_ord = pts[order]
        uniq = np.empty(n, dtype=bool)
        uniq[0] = True
        uniq[1:] = ck_ord[1:] != ck_ord[:-1]
        starts = np.nonzero(uniq)[0]
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n

        for s, e in zip(starts.tolist(), ends.tolist()):
            k = ChunkKey(int(ijk_ord[s, 0]), int(ijk_ord[s, 1]), int(ijk_ord[s, 2]))
            origin = chunk_origin_np(k, chunk_size_m)
            loc = (pts_ord[s:e] - origin[None, :]).astype(np.float32)
            bucket = idx._build_chunk_bucket(k, loc, order[s:e])
            idx._key_to_pos[k] = len(idx.chunks)
            idx.chunks.append(bucket)
        idx._rebuild_aabb_table()
        return idx

    def add_or_update_chunk(self, key: ChunkKey, local_xyz: np.ndarray) -> None:
        n = int(len(local_xyz))
        orig_idx = np.arange(n, dtype=np.int64)
        bucket = self._build_chunk_bucket(key, local_xyz, orig_idx)
        pos = self._key_to_pos.get(key)
        if pos is None:
            self._key_to_pos[key] = len(self.chunks)
            self.chunks.append(bucket)
        else:
            self.chunks[pos] = bucket
        self._rebuild_aabb_table()

    def remove_chunk(self, key: ChunkKey) -> None:
        pos = self._key_to_pos.pop(key, None)
        if pos is None:
            return
        last = len(self.chunks) - 1
        if pos != last:
            moved = self.chunks[last]
            self.chunks[pos] = moved
            self._key_to_pos[moved.key] = pos
        self.chunks.pop()
        self._rebuild_aabb_table()

    def lookup_chunk(self, key: ChunkKey) -> IndexedChunk | None:
        pos = self._key_to_pos.get(key)
        return None if pos is None else self.chunks[pos]

    def query_chunks_aabb(self, bmin: Sequence[float], bmax: Sequence[float]) -> list[int]:
        if not self.chunks:
            return []
        lo = np.asarray(bmin, dtype=np.float64)
        hi = np.asarray(bmax, dtype=np.float64)
        hit = np.all((self._bmax_arr >= lo[None, :]) & (self._bmin_arr <= hi[None, :]), axis=1)
        return np.nonzero(hit)[0].tolist()

    def _slice_subcell_box(
        self, ch: IndexedChunk, lo_w: np.ndarray, hi_w: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return candidate (world_or_local_xyz, orig_indices) only from sub-cells overlapping [lo_w, hi_w]."""
        if len(ch.local_xyz) == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        lo_l = np.floor((lo_w - ch.origin) / ch.cell_m).astype(np.int64)
        hi_l = np.floor((hi_w - ch.origin) / ch.cell_m).astype(np.int64)
        g = ch.grid_dim
        x0, y0, z0 = int(max(0, lo_l[0])), int(max(0, lo_l[1])), int(max(0, lo_l[2]))
        x1, y1, z1 = int(min(g - 1, hi_l[0])), int(min(g - 1, hi_l[1])), int(min(g - 1, hi_l[2]))
        if x0 > x1 or y0 > y1 or z0 > z1:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        xs = np.arange(x0, x1 + 1, dtype=np.int32)
        ys = np.arange(y0, y1 + 1, dtype=np.int32)
        zs = np.arange(z0, z1 + 1, dtype=np.int32)
        q_codes = (xs[:, None, None] * (g * g) + ys[None, :, None] * g + zs[None, None, :]).ravel()
        pos = np.searchsorted(ch.cell_codes, q_codes)
        valid = pos < len(ch.cell_codes)
        pos_v = pos[valid]
        matched = pos_v[ch.cell_codes[pos_v] == q_codes[valid]]
        if len(matched) == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        pts_parts = [ch.local_xyz[ch.cell_starts[m] : ch.cell_ends[m]] for m in matched]
        idx_parts = [ch.orig_indices[ch.cell_starts[m] : ch.cell_ends[m]] for m in matched]
        return np.concatenate(pts_parts, axis=0), np.concatenate(idx_parts, axis=0)

    def query_aabb(self, bmin: Sequence[float], bmax: Sequence[float]) -> np.ndarray:
        """Return exact matching source point indices inside [bmin, bmax] (100% parity with brute_force_aabb)."""
        lo = np.asarray(bmin, dtype=np.float64)
        hi = np.asarray(bmax, dtype=np.float64)
        cids = self.query_chunks_aabb(lo, hi)
        if not cids:
            return np.zeros((0,), dtype=np.int64)
        out: list[np.ndarray] = []
        for cid in cids:
            ch = self.chunks[cid]
            if len(ch.local_xyz) == 0:
                continue
            # Strictly interior chunks accept 100% of points in O(1) slice!
            if np.all(ch.bmin >= lo) and np.all(ch.bmax <= hi):
                out.append(ch.orig_indices)
                continue
            loc_sub, idx_sub = self._slice_subcell_box(ch, lo, hi)
            if len(loc_sub) == 0:
                continue
            w = loc_sub.astype(np.float64) + ch.origin[None, :]
            m = np.all((w >= lo[None, :]) & (w <= hi[None, :]), axis=1)
            if np.any(m):
                out.append(idx_sub[m])
        return np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.int64)

    def query_radius(self, center: Sequence[float], radius_m: float) -> np.ndarray:
        """Return exact source indices within Euclidean radius_m (100% parity with brute_force_radius)."""
        if not self.chunks or radius_m < 0.0:
            return np.zeros((0,), dtype=np.int64)
        c = np.asarray(center, dtype=np.float64)
        r = float(radius_m)
        r2 = r * r
        # Distance squared from center to closest point on each chunk AABB
        clamped = np.clip(c[None, :], self._bmin_arr, self._bmax_arr)
        d2_min = np.sum((clamped - c[None, :]) ** 2, axis=1)
        cids = np.nonzero(d2_min <= r2)[0]
        if len(cids) == 0:
            return np.zeros((0,), dtype=np.int64)
        lo = c - r
        hi = c + r
        out: list[np.ndarray] = []
        for cid in cids.tolist():
            ch = self.chunks[cid]
            if len(ch.local_xyz) == 0:
                continue
            # Farthest corner test for interior chunk fast path
            far = np.maximum(np.abs(c - ch.bmin), np.abs(c - ch.bmax))
            if float(np.sum(far * far)) <= r2:
                out.append(ch.orig_indices)
                continue
            loc_sub, idx_sub = self._slice_subcell_box(ch, lo, hi)
            if len(loc_sub) == 0:
                continue
            w = loc_sub.astype(np.float64) + ch.origin[None, :]
            if len(w) == 0:
                continue
            m = np.sum((w - c[None, :]) ** 2, axis=1) <= r2
            if np.any(m):
                out.append(idx_sub[m])
        return np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.int64)

    def query_chunks_frustum(
        self,
        K: np.ndarray,
        T_cw: np.ndarray,
        H: int,
        W: int,
        near: float = 0.5,
        max_dist: float = 250.0,
        pad_px: float = 16.0,
    ) -> list[int]:
        """Conservative chunk frustum culling against 8 chunk AABB corners."""
        if not self.chunks:
            return []
        M = len(self.chunks)
        T = np.asarray(T_cw, dtype=np.float64)
        Km = np.asarray(K, dtype=np.float64)
        # Build 8 corners per chunk: (M, 8, 3)
        bx0, bx1 = self._bmin_arr[:, 0], self._bmax_arr[:, 0]
        by0, by1 = self._bmin_arr[:, 1], self._bmax_arr[:, 1]
        bz0, bz1 = self._bmin_arr[:, 2], self._bmax_arr[:, 2]
        cx = np.stack([bx0, bx1, bx0, bx1, bx0, bx1, bx0, bx1], axis=1)
        cy = np.stack([by0, by0, by1, by1, by0, by0, by1, by1], axis=1)
        cz = np.stack([bz0, bz0, bz0, bz0, bz1, bz1, bz1, bz1], axis=1)
        corners = np.stack([cx, cy, cz], axis=-1).reshape(-1, 3)
        q = (corners @ T[:3, :3].T + T[:3, 3][None, :]).reshape(M, 8, 3)
        z = q[..., 2]
        # Reject if all 8 corners <= near or all >= max_dist
        out_near = np.all(z <= float(near), axis=1)
        out_far = np.all(z >= float(max_dist), axis=1)
        # Half-space plane checks in camera coordinates avoid division sign flip behind near plane!
        # Left plane:  fx*x + cx*z >= -pad_px * z  -> fx*x + (cx + pad_px)*z < 0 when in front
        # Strictly positive z-corner check for lateral planes only when all corners have z > 0, else conservative keep
        all_pos = np.all(z > 1e-3, axis=1)
        zc = np.maximum(z, 1e-4)
        u = Km[0, 0] * (q[..., 0] / zc) + Km[0, 2]
        v = Km[1, 1] * (q[..., 1] / zc) + Km[1, 2]
        out_l = all_pos & np.all(u < -float(pad_px), axis=1)
        out_r = all_pos & np.all(u >= float(W) + float(pad_px), axis=1)
        out_t = all_pos & np.all(v < -float(pad_px), axis=1)
        out_b = all_pos & np.all(v >= float(H) + float(pad_px), axis=1)
        vis = ~(out_near | out_far | out_l | out_r | out_t | out_b)
        return np.nonzero(vis)[0].tolist()

    def query_frustum(
        self,
        K: np.ndarray,
        T_cw: np.ndarray,
        H: int,
        W: int,
        near: float = 0.5,
        max_dist: float = 250.0,
        pad_px: float = 16.0,
    ) -> np.ndarray:
        cids = self.query_chunks_frustum(K, T_cw, H, W, near=near, max_dist=max_dist, pad_px=pad_px)
        if not cids:
            return np.zeros((0,), dtype=np.int64)
        T = np.asarray(T_cw, dtype=np.float64)
        Km = np.asarray(K, dtype=np.float64)
        out: list[np.ndarray] = []
        for cid in cids:
            ch = self.chunks[cid]
            if len(ch.local_xyz) == 0:
                continue
            w = ch.local_xyz.astype(np.float64) + ch.origin[None, :]
            q = w @ T[:3, :3].T + T[:3, 3][None, :]
            z = q[:, 2]
            zc = np.maximum(z, 1e-4)
            u = Km[0, 0] * (q[:, 0] / zc) + Km[0, 2]
            v = Km[1, 1] * (q[:, 1] / zc) + Km[1, 2]
            m = (
                (z > float(near))
                & (z < float(max_dist))
                & (u >= -float(pad_px))
                & (u < float(W) + float(pad_px))
                & (v >= -float(pad_px))
                & (v < float(H) + float(pad_px))
            )
            if np.any(m):
                out.append(ch.orig_indices[m])
        return np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.int64)

    def query_neighbors(self, queries: np.ndarray, cell_m: float) -> np.ndarray:
        """Exact 3x3x3 cell-block neighbor membership test matching brute_force_neighbors."""
        q_pts = np.asarray(queries, dtype=np.float64)
        nq = int(len(q_pts))
        if nq == 0 or not self.chunks or self.total_points == 0:
            return np.zeros((nq,), dtype=bool)
        cm = float(cell_m)
        # Collect occupied cell keys from only chunks overlapping query bounds expanded by 1.5*cell
        qmin = np.min(q_pts, axis=0) - cm * 1.5
        qmax = np.max(q_pts, axis=0) + cm * 1.5
        cids = self.query_chunks_aabb(qmin, qmax)
        if not cids:
            return np.zeros((nq,), dtype=bool)
        # Encode integer 3D cells via signed 20-bit per axis (safe across +/- 500k * cell_m)
        keys_parts: list[np.ndarray] = []
        for cid in cids:
            ch = self.chunks[cid]
            loc_sub, _ = self._slice_subcell_box(ch, qmin, qmax)
            if len(loc_sub) == 0:
                continue
            w = loc_sub.astype(np.float64) + ch.origin[None, :]
            ijk = np.floor(w / cm).astype(np.int64)
            sh = np.clip(ijk + (1 << 19), 1, (1 << 20) - 2)
            k = (sh[:, 0] << 40) | (sh[:, 1] << 20) | sh[:, 2]
            keys_parts.append(k)
        if not keys_parts:
            return np.zeros((nq,), dtype=bool)
        occ = np.unique(np.concatenate(keys_parts))
        q_ijk = np.floor(q_pts / cm).astype(np.int64)
        q_sh = np.clip(q_ijk + (1 << 19), 1, (1 << 20) - 2)
        qk = (q_sh[:, 0] << 40) | (q_sh[:, 1] << 20) | q_sh[:, 2]
        offs = np.array(
            [
                (dx << 40) + (dy << 20) + dz
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ],
            dtype=np.int64,
        )
        cand = qk[:, None] + offs[None, :]
        pos = np.searchsorted(occ, cand)
        pos_c = np.minimum(pos, len(occ) - 1)
        return np.any(occ[pos_c] == cand, axis=1)
