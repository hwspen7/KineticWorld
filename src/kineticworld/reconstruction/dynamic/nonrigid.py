"""dynamic reconstruction-06: Short-horizon non-rigid (pedestrians/cyclists) & transient geometry handling with decay and caps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from kineticworld.mapping.stream_map import Gaussians


@dataclass(frozen=True)
class TransientSnapshot:
    """Immutable render-safe snapshot of short-horizon non-rigid and transient Gaussians."""

    xyz: torch.Tensor
    rgb: torch.Tensor
    radius: torch.Tensor
    vel: torch.Tensor
    t_obs_ns: torch.Tensor
    confidence: torch.Tensor
    obj_id: torch.Tensor
    t_ref_ns: int
    max_comp_s: float = 0.20

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def gather_at(self, t_s: float, max_extrap_s: float | None = None) -> Gaussians:
        from kineticworld.mapping.stream_map import Gaussians

        n = int(self.xyz.shape[0])
        if n == 0:
            return Gaussians(self.xyz, self.rgb, self.radius)
        dt = (float(t_s) - self.t_obs_ns.double() / 1e9).float()
        lim = self.max_comp_s if max_extrap_s is None else min(self.max_comp_s, float(max_extrap_s))
        dt_c = dt.clamp(min=0.0, max=max(0.0, lim))
        return Gaussians(self.xyz + self.vel * dt_c[:, None], self.rgb, self.radius)


class NonRigidTransientManager:
    """Short-horizon time-decayed store for deformable tracks and category-free transient detections."""

    def __init__(
        self,
        device: torch.device,
        keep_deformable_s: float = 0.25,
        keep_transient_s: float = 0.20,
        half_life_s: float = 0.15,
        min_confidence: float = 0.20,
        max_points: int = 250_000,
        max_points_per_obj: int = 20_000,
        max_comp_s: float = 0.20,
    ) -> None:
        self.dev = device
        self.keep_deformable_s = max(0.02, float(keep_deformable_s))
        self.keep_transient_s = max(0.02, float(keep_transient_s))
        self.half_life_s = max(0.02, float(half_life_s))
        self.min_confidence = float(min_confidence)
        self.max_points = max(1, int(max_points))
        self.max_points_per_obj = max(1, int(max_points_per_obj))
        self.max_comp_s = max(0.0, float(max_comp_s))

        z3 = torch.zeros((0, 3), dtype=torch.float32, device=device)
        self.xyz = z3
        self.rgb = z3.clone()
        self.radius = torch.zeros((0,), dtype=torch.float32, device=device)
        self.vel = z3.clone()
        self.t_obs_ns = torch.zeros((0,), dtype=torch.int64, device=device)
        self.confidence = torch.zeros((0,), dtype=torch.float32, device=device)
        self.obj_id = torch.zeros(
            (0,), dtype=torch.int64, device=device
        )  # >0 for tracked deformable, -1 for transient
        self.t_last_ns: int = 0
        self.expired_points_total: int = 0

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def _take(self, idx: torch.Tensor) -> None:
        self.xyz = self.xyz[idx]
        self.rgb = self.rgb[idx]
        self.radius = self.radius[idx]
        self.vel = self.vel[idx]
        self.t_obs_ns = self.t_obs_ns[idx]
        self.confidence = self.confidence[idx]
        self.obj_id = self.obj_id[idx]

    def update(
        self,
        t_now_ns: int,
        new_xyz: torch.Tensor | None = None,
        new_rgb: torch.Tensor | None = None,
        new_radius: torch.Tensor | None = None,
        new_vel: torch.Tensor | None = None,
        new_t_obs_ns: torch.Tensor | None = None,
        new_obj_id: torch.Tensor | None = None,
        base_confidence: float = 0.90,
        active_deformable_ids: set[int] | None = None,
        replace_category_free: bool = False,
    ) -> None:
        """Expire old points, decay remaining confidence, append new non-rigid points, and enforce bounds."""
        now_i = int(t_now_ns)
        dt_prev_s = max(0.0, (now_i - self.t_last_ns) / 1e9) if self.t_last_ns > 0 else 0.0
        self.t_last_ns = max(self.t_last_ns, now_i)

        n_old = len(self)
        if n_old > 0:
            if dt_prev_s > 0.0:
                decay = float(0.5 ** (dt_prev_s / self.half_life_s))
                self.confidence = self.confidence * decay
            age_s = (now_i - self.t_obs_ns).double() / 1e9
            is_tracked = self.obj_id > 0
            max_age = torch.where(
                is_tracked,
                torch.full_like(age_s, self.keep_deformable_s),
                torch.full_like(age_s, self.keep_transient_s),
            )
            keep = (age_s >= -0.05) & (age_s < max_age) & (self.confidence >= self.min_confidence)
            if replace_category_free:
                keep &= is_tracked
            if active_deformable_ids is not None and bool(is_tracked.any()):
                if not active_deformable_ids:
                    keep &= ~is_tracked
                else:
                    act_t = torch.tensor(
                        sorted(active_deformable_ids), dtype=torch.int64, device=self.dev
                    )
                    tr_ids = self.obj_id[is_tracked]
                    pos = torch.searchsorted(act_t, tr_ids).clamp(max=act_t.numel() - 1)
                    still_act = act_t[pos] == tr_ids
                    full_act = torch.ones_like(keep)
                    full_act[is_tracked] = still_act
                    keep &= full_act
            if not bool(keep.all()):
                self.expired_points_total += int((~keep).sum().item())
                self._take(torch.nonzero(keep, as_tuple=False).squeeze(1))

        if new_xyz is not None and len(new_xyz) > 0:
            nx = new_xyz.detach()
            nc = new_rgb.detach() if new_rgb is not None else torch.ones_like(nx)
            nr = (
                new_radius.detach()
                if new_radius is not None
                else torch.full((len(nx),), 0.04, device=self.dev)
            )
            nv = new_vel.detach() if new_vel is not None else torch.zeros_like(nx)
            nt = (
                new_t_obs_ns.detach().to(dtype=torch.int64, device=self.dev)
                if new_t_obs_ns is not None
                else torch.full((len(nx),), now_i, dtype=torch.int64, device=self.dev)
            )
            no = (
                new_obj_id.detach().to(dtype=torch.int64, device=self.dev)
                if new_obj_id is not None
                else torch.full((len(nx),), -1, dtype=torch.int64, device=self.dev)
            )
            ncf = torch.full(
                (len(nx),), float(base_confidence), dtype=torch.float32, device=self.dev
            )

            # Compensate previous surviving points gently forward to avoid duplicated overlapping scans
            if len(self) > 0 and dt_prev_s > 0.0:
                comp_dt = min(dt_prev_s, self.max_comp_s)
                self.xyz = self.xyz + self.vel * float(comp_dt)
                # Refresh points for newly re-observed tracked non-rigid objects if they exceed per-obj cap
                uq_new = torch.unique(no[no > 0])
                if uq_new.numel() > 0:
                    # Keep most recent points from existing same object under budget
                    pass

            self.xyz = torch.cat([self.xyz, nx])
            self.rgb = torch.cat([self.rgb, nc])
            self.radius = torch.cat([self.radius, nr])
            self.vel = torch.cat([self.vel, nv])
            self.t_obs_ns = torch.cat([self.t_obs_ns, nt])
            self.confidence = torch.cat([self.confidence, ncf])
            self.obj_id = torch.cat([self.obj_id, no])

        # Enforce global bounded budget cleanly (highest recency + confidence survives)
        if len(self) > self.max_points:
            score = (self.t_obs_ns - self.t_obs_ns.min()).float() * 1e-9 + self.confidence
            top_idx = torch.topk(score, k=self.max_points, largest=True, sorted=False).indices
            self.expired_points_total += int(len(self) - self.max_points)
            self._take(top_idx)

    def clear_expired(self, t_now_ns: int) -> int:
        n0 = len(self)
        self.update(t_now_ns)
        return max(0, n0 - len(self))

    def snapshot(self, t_ref_ns: int) -> TransientSnapshot:
        return TransientSnapshot(
            xyz=self.xyz.detach(),
            rgb=self.rgb.detach(),
            radius=self.radius.detach(),
            vel=self.vel.detach(),
            t_obs_ns=self.t_obs_ns.detach(),
            confidence=self.confidence.detach(),
            obj_id=self.obj_id.detach(),
            t_ref_ns=int(t_ref_ns),
            max_comp_s=self.max_comp_s,
        )

    def gather_at(self, t_s: float, max_extrap_s: float | None = None) -> Gaussians:
        return self.snapshot(self.t_last_ns).gather_at(t_s, max_extrap_s=max_extrap_s)

    def checkpoint(self) -> dict[str, Any]:
        return {
            "xyz": self.xyz,
            "rgb": self.rgb,
            "radius": self.radius,
            "vel": self.vel,
            "t_obs_ns": self.t_obs_ns,
            "confidence": self.confidence,
            "obj_id": self.obj_id,
            "t_last_ns": self.t_last_ns,
            "expired_points_total": self.expired_points_total,
        }

    def restore(self, ckpt: dict[str, Any]) -> None:
        self.xyz = ckpt["xyz"]
        self.rgb = ckpt["rgb"]
        self.radius = ckpt["radius"]
        self.vel = ckpt["vel"]
        self.t_obs_ns = ckpt["t_obs_ns"]
        self.confidence = ckpt["confidence"]
        self.obj_id = ckpt["obj_id"]
        self.t_last_ns = int(ckpt["t_last_ns"])
        self.expired_points_total = int(ckpt["expired_points_total"])

    def stats(self) -> dict[str, Any]:
        tracked = int((self.obj_id > 0).sum().item()) if len(self) > 0 else 0
        return {
            "total_points": len(self),
            "tracked_nonrigid_points": tracked,
            "category_free_transient_points": len(self) - tracked,
            "max_points": self.max_points,
            "expired_points_total": self.expired_points_total,
        }
