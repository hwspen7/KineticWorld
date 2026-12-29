"""spatial mapping-01 / spatial mapping-09: Deterministic 3D spatial chunk coordinates, overflow-safe keys, and world CRS frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
import torch

# 21-bit signed axis range after biasing by 2^20: supports [-1_048_576, +1_048_575] chunks per axis
# (~ +/- 33,554 km at 32 m chunk size) without 64-bit collision or truncation.
CHUNK_AXIS_BITS = 21
CHUNK_AXIS_BIAS = 1 << (CHUNK_AXIS_BITS - 1)
CHUNK_AXIS_MIN = -CHUNK_AXIS_BIAS
CHUNK_AXIS_MAX = (1 << CHUNK_AXIS_BITS) - 1 - CHUNK_AXIS_BIAS


@dataclass(frozen=True)
class ChunkKey:
    """Deterministic integer 3D spatial chunk identifier supporting positive and negative coordinates."""

    cx: int
    cy: int
    cz: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "cx", int(self.cx))
        object.__setattr__(self, "cy", int(self.cy))
        object.__setattr__(self, "cz", int(self.cz))

    @property
    def id_str(self) -> str:
        return f"c_{self.cx}_{self.cy}_{self.cz}"

    def packed_int64(self) -> int:
        """Return collision-free 63-bit integer key if within signed 21-bit range, else raise OverflowError."""
        if not (
            CHUNK_AXIS_MIN <= self.cx <= CHUNK_AXIS_MAX
            and CHUNK_AXIS_MIN <= self.cy <= CHUNK_AXIS_MAX
            and CHUNK_AXIS_MIN <= self.cz <= CHUNK_AXIS_MAX
        ):
            raise OverflowError(
                f"ChunkKey {self} exceeds 21-bit signed range [{CHUNK_AXIS_MIN}, {CHUNK_AXIS_MAX}]"
            )
        bx = self.cx + CHUNK_AXIS_BIAS
        by = self.cy + CHUNK_AXIS_BIAS
        bz = self.cz + CHUNK_AXIS_BIAS
        return (bx << (2 * CHUNK_AXIS_BITS)) | (by << CHUNK_AXIS_BITS) | bz

    @classmethod
    def from_packed_int64(cls, code: int) -> "ChunkKey":
        mask = (1 << CHUNK_AXIS_BITS) - 1
        bx = (int(code) >> (2 * CHUNK_AXIS_BITS)) & mask
        by = (int(code) >> CHUNK_AXIS_BITS) & mask
        bz = int(code) & mask
        return cls(bx - CHUNK_AXIS_BIAS, by - CHUNK_AXIS_BIAS, bz - CHUNK_AXIS_BIAS)


def world_to_chunk_ijk_np(xyz: np.ndarray, chunk_size_m: float) -> np.ndarray:
    """Compute float64-exact signed integer chunk coordinates (N, 3) from world xyz without truncation bugs."""
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim == 1:
        return np.floor(pts / float(chunk_size_m)).astype(np.int64)
    return np.floor(pts / float(chunk_size_m)).astype(np.int64)


def world_to_chunk_ijk_torch(xyz: torch.Tensor, chunk_size_m: float) -> torch.Tensor:
    """Compute exact signed integer chunk coordinates (N, 3) on tensor device."""
    cs = float(chunk_size_m)
    if xyz.dtype == torch.float64 or cs not in (8.0, 16.0, 32.0, 64.0, 128.0):
        return torch.floor(xyz.to(torch.float64) / cs).to(torch.int64)
    # Power-of-two chunk sizes are exponent-exact in float32 division, avoiding a 100+ MB float64 temp alloc on Ada/GPU.
    return torch.floor(xyz / cs).to(torch.int64)


def pack_chunk_ijk_torch(ijk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack (N, 3) int64 chunk indices into int64 codes and return an overflow mask (True where valid)."""
    valid = (
        (ijk[:, 0] >= CHUNK_AXIS_MIN)
        & (ijk[:, 0] <= CHUNK_AXIS_MAX)
        & (ijk[:, 1] >= CHUNK_AXIS_MIN)
        & (ijk[:, 1] <= CHUNK_AXIS_MAX)
        & (ijk[:, 2] >= CHUNK_AXIS_MIN)
        & (ijk[:, 2] <= CHUNK_AXIS_MAX)
    )
    shifted = ijk.clamp(CHUNK_AXIS_MIN, CHUNK_AXIS_MAX) + CHUNK_AXIS_BIAS
    codes = (
        (shifted[:, 0] << (2 * CHUNK_AXIS_BITS))
        | (shifted[:, 1] << CHUNK_AXIS_BITS)
        | shifted[:, 2]
    )
    return codes, valid


def world_to_chunk_key(xyz: Iterable[float], chunk_size_m: float) -> ChunkKey:
    ijk = world_to_chunk_ijk_np(np.asarray(list(xyz), dtype=np.float64), chunk_size_m)
    return ChunkKey(int(ijk[0]), int(ijk[1]), int(ijk[2]))


def chunk_origin_np(key: ChunkKey, chunk_size_m: float) -> np.ndarray:
    cs = float(chunk_size_m)
    return np.array([key.cx * cs, key.cy * cs, key.cz * cs], dtype=np.float64)


def chunk_bounds_np(key: ChunkKey, chunk_size_m: float) -> Tuple[np.ndarray, np.ndarray]:
    bmin = chunk_origin_np(key, chunk_size_m)
    bmax = bmin + float(chunk_size_m)
    return bmin, bmax


def world_to_local_np(xyz: np.ndarray, key: ChunkKey, chunk_size_m: float) -> np.ndarray:
    origin = chunk_origin_np(key, chunk_size_m)
    return (np.asarray(xyz, dtype=np.float64) - origin[None, :]).astype(np.float32)


def local_to_world_np(
    local_xyz: np.ndarray, origin: np.ndarray, out_dtype: np.dtype = np.float32
) -> np.ndarray:
    w = local_xyz.astype(np.float64) + np.asarray(origin, dtype=np.float64)[None, :]
    return w.astype(out_dtype)


def local_to_world_torch(
    local_xyz: torch.Tensor, origin: np.ndarray | torch.Tensor
) -> torch.Tensor:
    if len(local_xyz) == 0:
        return local_xyz
    orig_t = (
        origin.to(device=local_xyz.device, dtype=torch.float64)
        if torch.is_tensor(origin)
        else torch.tensor(origin, device=local_xyz.device, dtype=torch.float64)
    )
    return (local_xyz.to(torch.float64) + orig_t[None, :]).to(local_xyz.dtype)


class SceneCRSIncompatibleError(ValueError):
    """Raised when merging incompatible world coordinate references without an explicit rigid transform."""


@dataclass(frozen=True)
class WorldOriginRef:
    """Explicit spatial coordinate reference for single- or multi-session scene alignment."""

    scene_id: str
    crs_name: str = "av2_local_metric"
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    T_world_ref: tuple[tuple[float, ...], ...] = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )

    @classmethod
    def from_matrix(
        cls, scene_id: str, crs_name: str = "av2_local_metric", T: np.ndarray | None = None
    ) -> "WorldOriginRef":
        mat = (
            np.eye(4, dtype=np.float64)
            if T is None
            else np.asarray(T, dtype=np.float64).reshape(4, 4)
        )
        return cls(
            scene_id=str(scene_id),
            crs_name=str(crs_name),
            origin_xyz=(float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3])),
            T_world_ref=tuple(tuple(float(v) for v in row) for row in mat),
        )

    def matrix(self) -> np.ndarray:
        return np.asarray(self.T_world_ref, dtype=np.float64)

    def to_dict(self) -> dict:
        return {
            "scene_id": self.scene_id,
            "crs_name": self.crs_name,
            "origin_xyz": list(self.origin_xyz),
            "T_world_ref": [list(r) for r in self.T_world_ref],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WorldOriginRef":
        return cls(
            scene_id=str(d["scene_id"]),
            crs_name=str(d.get("crs_name", "av2_local_metric")),
            origin_xyz=tuple(float(x) for x in d.get("origin_xyz", (0.0, 0.0, 0.0))),
            T_world_ref=tuple(
                tuple(float(x) for x in r) for r in d.get("T_world_ref", np.eye(4).tolist())
            ),
        )


def validate_or_align_world_ref(
    dst: WorldOriginRef,
    src: WorldOriginRef,
    T_dst_src: np.ndarray | None = None,
) -> np.ndarray:
    """Verify two worlds share the same frame or compute an explicit rigid alignment matrix T_dst_src."""
    if T_dst_src is not None:
        mat = np.asarray(T_dst_src, dtype=np.float64)
        if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
            raise SceneCRSIncompatibleError(f"invalid rigid transform shape={mat.shape}")
        return mat
    if dst.scene_id != src.scene_id or dst.crs_name != src.crs_name:
        raise SceneCRSIncompatibleError(
            f"cannot merge scene {src.scene_id!r} ({src.crs_name}) into {dst.scene_id!r} ({dst.crs_name}) "
            "without an explicit rigid transform"
        )
    d_mat, s_mat = dst.matrix(), src.matrix()
    if not np.allclose(d_mat, s_mat, atol=1e-4):
        return np.linalg.inv(d_mat) @ s_mat
    return np.eye(4, dtype=np.float64)
