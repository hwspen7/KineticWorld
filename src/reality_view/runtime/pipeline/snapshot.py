"""runtime-02: Unified immutable scene snapshot and component sub-snapshots.

Captures a consistent, point-in-time view of static/dynamic Gaussians, vehicle boxes,
vehicle completion, sky panorama, ground mosaic, projective textures, camera gains, and
pose correction using Copy-on-Write / shared immutable tensor handles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from reality_view.mapping.stream_map import Gaussians, MapSnapshot, _objects_at


@dataclass(frozen=True)
class VehicleBoxesSnapshot:
    """Immutable snapshot of vehicle boxes at `t_ref` with bounded causal advection."""

    uuids: tuple[str, ...]
    c: torch.Tensor
    R: torch.Tensor
    half: torch.Tensor
    v: torch.Tensor
    t_ref: float
    t_ref_ns: int
    w: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.c.shape[0])

    @classmethod
    def from_dict(cls, d: dict | None, t_ref: float | None = None) -> "VehicleBoxesSnapshot | None":
        if d is None or len(d["c"]) == 0:
            return None
        tr = float(d.get("t_ref", 0.0 if t_ref is None else t_ref))
        tr_ns = int(round(tr * 1e9))
        return cls(
            uuids=tuple(d.get("uuid") or ()),
            c=d["c"].detach(),
            R=d["R"].detach(),
            half=d["half"].detach(),
            v=d["v"].detach(),
            t_ref=tr,
            t_ref_ns=tr_ns,
            w=d["w"].detach() if d.get("w") is not None else None,
        )

    def at_time(
        self,
        t: float,
        max_extrap_s: float | None = None,
        allow_negative_skew_s: float = 0.25,
    ) -> tuple[dict[str, Any], float, bool]:
        """Advect boxes safely to `t`, clamping forward extrapolation if `max_extrap_s` is set."""
        dt_raw = float(t - self.t_ref)
        clamped = False
        dt = dt_raw
        if dt < -allow_negative_skew_s:
            dt = -allow_negative_skew_s
            clamped = True
        if max_extrap_s is not None and max_extrap_s > 0.0 and dt > max_extrap_s:
            dt = float(max_extrap_s)
            clamped = True
        out = {
            "c": self.c + self.v * dt,
            "R": self.R,
            "half": self.half,
            "v": self.v,
            "uuid": self.uuids,
            "t_ref": self.t_ref,
        }
        if self.w is not None:
            out["w"] = self.w
        return out, max(0.0, dt_raw * 1e3), clamped


@dataclass(frozen=True)
class CompletionSnapshot:
    """Immutable snapshot of VehicleCompletion output for consistent render-thread gathering."""

    parts: Gaussians
    vel: torch.Tensor
    t_ref: float
    t_ref_ns: int
    si_boxes: tuple[torch.Tensor, ...] | None = None
    provenance: str = "completed_underlay"
    observed_only: bool = False

    def __len__(self) -> int:
        return len(self.parts)

    def gather(self, t: float, max_extrap_s: float | None = None) -> tuple[Gaussians, float, bool]:
        if len(self.parts) == 0:
            return self.parts, 0.0, False
        dt_raw = float(t - self.t_ref)
        clamped = False
        dt = dt_raw
        if max_extrap_s is not None and max_extrap_s > 0.0 and dt > max_extrap_s:
            dt = float(max_extrap_s)
            clamped = True
        g = Gaussians(self.parts.xyz + self.vel * dt, self.parts.rgb, self.parts.radius)
        return g, max(0.0, dt_raw * 1e3), clamped


@dataclass(frozen=True)
class SkyPanoramaSnapshot:
    """Immutable read-only view of SkyPanorama GPU textures."""

    filled: torch.Tensor | None
    filled_f: torch.Tensor | None
    cover: torch.Tensor | None
    el0: float
    far_el: float
    w: int
    h: int
    dev: torch.device

    def _grid(self, d: torch.Tensor) -> torch.Tensor:
        az = torch.atan2(d[..., 1], d[..., 0])
        el = torch.asin(d[..., 2].clamp(-1, 1)).clamp(min=self.el0)
        return torch.stack(
            [az / math.pi, (1 - (el - self.el0) / (math.pi / 2 - self.el0)) * 2 - 1], -1
        )

    def lookup(self, d: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
        pano = self.filled
        if pano is None:
            return fallback.expand(d.shape[0], 3)
        grid = self._grid(d)[None, None]
        out = F.grid_sample(
            pano.permute(2, 0, 1)[None],
            grid,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )
        return out[0, :, 0].T

    @torch.no_grad()
    def render(
        self,
        K: torch.Tensor,
        T_wc: np.ndarray,
        H: int,
        W: int,
        fallback: torch.Tensor,
        force: bool = False,
    ) -> torch.Tensor:
        col = self.filled
        if col is None:
            return fallback
        from reality_view.geometry.camera import pixel_rays_torch

        Rt = torch.tensor(T_wc[:3, :3], dtype=torch.float32, device=self.dev)
        ray = pixel_rays_torch(H, W, K)
        d = F.normalize(ray @ Rt.T, dim=-1)
        grid = self._grid(d)[None]
        has_far = self.el0 < 0 and self.filled_f is not None and self.cover is not None
        cov: torch.Tensor | None = None
        if has_far:
            packed = torch.cat(
                [col.permute(2, 0, 1), self.filled_f.permute(2, 0, 1), self.cover[None]], dim=0
            )[None]
            samp = F.grid_sample(
                packed, grid, mode="bilinear", align_corners=False, padding_mode="border"
            )[0]
            sky = samp[:3].permute(1, 2, 0)
            far = samp[3:6].permute(1, 2, 0)
            cov = samp[6]
            sky = far * cov[..., None] + sky * (1 - cov[..., None])
        else:
            sky = F.grid_sample(
                col.permute(2, 0, 1)[None],
                grid,
                mode="bilinear",
                align_corners=False,
                padding_mode="border",
            )[0].permute(1, 2, 0)
        if force:
            return sky
        if self.el0 < 0 and self.cover is not None:
            if cov is None:
                cov = F.grid_sample(
                    self.cover[None, None],
                    grid,
                    mode="bilinear",
                    align_corners=False,
                    padding_mode="border",
                )[0, 0]
            el = torch.asin(d[..., 2].clamp(-1, 1))
            band = ((el - self.el0) / math.radians(1.5)).clamp(0, 1)
            above = (d[..., 2] / 0.04).clamp(0, 1)
            a = torch.maximum(above, cov * band)
        else:
            a = (d[..., 2] > 0).float() * (d[..., 2] / 0.04).clamp(0, 1)
        return sky * a[..., None] + fallback * (1 - a[..., None])


@dataclass(frozen=True)
class GroundMosaicSnapshot:
    """Immutable read-only view of GroundMosaic GPU textures."""

    filled: torch.Tensor | None
    cover: torch.Tensor | None
    origin: tuple[float, float] | None
    cell: float
    n: int
    dev: torch.device

    @torch.no_grad()
    def render(
        self,
        K: torch.Tensor,
        T_wc: np.ndarray,
        H: int,
        W: int,
        ground_z: float,
        max_d: float = 60.0,
    ):
        if self.filled is None or self.origin is None or self.cover is None:
            z = torch.zeros(H, W, device=self.dev)
            return torch.zeros(H, W, 3, device=self.dev), z.bool(), z
        from reality_view.geometry.camera import pixel_rays_torch

        Tw = torch.tensor(T_wc, dtype=torch.float64, device=self.dev)
        ray = pixel_rays_torch(H, W, K)
        rw = ray @ Tw[:3, :3].float().T
        cam = Tw[:3, 3]
        t = (ground_z - float(cam[2])) / rw[..., 2].clamp(max=-1e-4)
        px = (cam[0] - self.origin[0]).float() + rw[..., 0] * t
        py = (cam[1] - self.origin[1]).float() + rw[..., 1] * t
        size = self.n * self.cell
        grid = torch.stack([py / size * 2 - 1, px / size * 2 - 1], -1)[None]
        packed = torch.cat([self.filled.permute(2, 0, 1), self.cover[None]], dim=0)[None]
        samp = F.grid_sample(packed, grid, mode="bilinear", align_corners=False)[0]
        col = samp[:3].permute(1, 2, 0)
        cov = samp[3]
        valid = (
            (rw[..., 2] < -1e-3)
            & (t < max_d)
            & (cov > 0.5)
            & (px >= 0)
            & (py >= 0)
            & (px < size)
            & (py < size)
        )
        return col.clamp(0, 1), valid, t


def _freeze_last_views(lv: dict | None) -> Mapping[str, Any] | None:
    if lv is None:
        return None
    out = {}
    for k, v in lv.items():
        if torch.is_tensor(v):
            out[k] = v.detach()
        else:
            out[k] = v
    return MappingProxyType(out)


@dataclass(frozen=True)
class SceneSnapshot:
    """Unified, versioned, immutable scene state handed cleanly from geometry updates to renderers."""

    scene_version: int
    input_version: int
    tick_id: int
    t_ref_ns: int
    t_ref: float
    source_name: str
    map_snap: MapSnapshot
    valid: bool = True
    degraded: bool = False
    confidence: float = 1.0
    boxes: Any = None
    vehicle_boxes: VehicleBoxesSnapshot | None = None
    completion: CompletionSnapshot | None = None
    sky_pano: SkyPanoramaSnapshot | None = None
    mosaic: GroundMosaicSnapshot | None = None
    ground_rgb: torch.Tensor | None = None
    tex_views: Any = None
    tex_history_slots: int = 0
    pose_correction: np.ndarray | None = None
    cam_gains: Mapping[str, torch.Tensor] | None = None
    last_views: Mapping[str, Any] | None = None
    ground_off: float = 0.0
    compute_ms: float = 0.0
    lock_wait_ms: float = 0.0
    gpu_sync_ms: float = 0.0
    build_ms: float = 0.0
    cuda_ready_event: Any = field(default=None, compare=False, repr=False)
    created_wall_s: float = 0.0
    worker_start_wall_s: float = 0.0
    worker_finish_wall_s: float = 0.0
    extrapolation_clamped: bool = False
    chunk_map_version: int = 0
    lod_mode: str = "quality_preserving"
    spatial_stats: Mapping[str, Any] | None = None
    spatial_scene: Any = None
    dynamic_scene: Any = None

    # Backward-compatible MapSnapshot properties for legacy helpers (save_tick_world, _update_ground_z)
    @property
    def static(self) -> Gaussians:
        return self.map_snap.static

    @property
    def objects(self) -> tuple:
        return self.map_snap.objects

    @property
    def transient(self) -> Gaussians:
        return self.map_snap.transient

    def _gather_nonstatic(self, t: float, max_extrap_s: float | None = None) -> Gaussians:
        loc, rgb, rad, tid, c, R, v, t_ref_obj, w = self.map_snap.objects
        if len(loc) == 0:
            return self.map_snap.transient
        dt = (t - t_ref_obj[tid]).float()
        if max_extrap_s is not None:
            dt = dt.clamp(max=float(max_extrap_s))
        centre = c[tid] + v[tid] * dt[:, None]
        Rt = R[tid]
        if w is not None:
            a = w[tid] * dt
            ca, sa = torch.cos(a), torch.sin(a)
            o, z = torch.ones_like(a), torch.zeros_like(a)
            Rz = torch.stack([ca, -sa, z, sa, ca, z, z, z, o], 1).view(-1, 3, 3)
            Rt = Rz @ Rt
        obj_only = Gaussians(torch.einsum("nij,nj->ni", Rt, loc) + centre, rgb, rad)
        tr = self.map_snap.transient
        if len(tr) == 0:
            return obj_only
        return Gaussians(
            torch.cat([obj_only.xyz, tr.xyz]),
            torch.cat([obj_only.rgb, tr.rgb]),
            torch.cat([obj_only.radius, tr.radius]),
        )

    def gather_dynamic(
        self, t: float, max_extrap_s: float | None = None
    ) -> tuple[Gaussians, int, int]:
        """Gather only dynamic/transient Gaussians without copying static points (for spatial_streaming)."""
        if self.dynamic_scene is not None:
            obj_g, _n_obs, _n_comp, _clamped = self.dynamic_scene.gather_at(
                t, max_extrap_s=max_extrap_s
            )
            return obj_g, len(self.map_snap.static), len(obj_g)
        obj_g = self._gather_nonstatic(t, max_extrap_s=max_extrap_s)
        return obj_g, len(self.map_snap.static), len(obj_g)

    def gather(self, t: float, max_extrap_s: float | None = None) -> tuple[Gaussians, int, int]:
        if self.dynamic_scene is not None:
            obj_g, _n_obs, _n_comp, _clamped = self.dynamic_scene.gather_at(
                t, max_extrap_s=max_extrap_s
            )
            st = self.map_snap.static
            all_g = Gaussians(
                torch.cat([st.xyz, obj_g.xyz]),
                torch.cat([st.rgb, obj_g.rgb]),
                torch.cat([st.radius, obj_g.radius]),
            )
            return all_g, len(st), len(obj_g)
        if max_extrap_s is None:
            return self.map_snap.gather(t)
        obj_g = self._gather_nonstatic(t, max_extrap_s=max_extrap_s)
        st = self.map_snap.static
        all_g = Gaussians(
            torch.cat([st.xyz, obj_g.xyz]),
            torch.cat([st.rgb, obj_g.rgb]),
            torch.cat([st.radius, obj_g.radius]),
        )
        return all_g, len(st), len(obj_g)


def _check_gaussians(name: str, g: Any, errs: list[str]) -> None:
    if g is None:
        errs.append(f"{name} is None")
        return
    n = g.xyz.shape[0]
    if g.xyz.ndim != 2 or g.xyz.shape[1] != 3:
        errs.append(f"{name}.xyz invalid shape {tuple(g.xyz.shape)}")
    if g.rgb.shape != (n, 3):
        errs.append(f"{name}.rgb shape {tuple(g.rgb.shape)} != ({n}, 3)")
    if g.radius.shape != (n,):
        errs.append(f"{name}.radius shape {tuple(g.radius.shape)} != ({n},)")
    if n > 0:
        fin_ok = (
            torch.isfinite(g.xyz).all()
            & torch.isfinite(g.rgb).all()
            & torch.isfinite(g.radius).all()
        )
        if not bool(fin_ok.item()):
            if not bool(torch.isfinite(g.xyz).all()):
                errs.append(f"{name}.xyz contains non-finite values")
            if not bool(torch.isfinite(g.rgb).all()):
                errs.append(f"{name}.rgb contains non-finite values")
            if not bool(torch.isfinite(g.radius).all()):
                errs.append(f"{name}.radius contains non-finite values")


def validate_scene_snapshot(snap: SceneSnapshot, max_horizon_ns: int | None = None) -> list[str]:
    """Run structural, causal timestamp, and numeric finiteness validation prior to atomic commit."""
    errs: list[str] = []
    if snap.scene_version < 0:
        errs.append(f"negative scene_version {snap.scene_version}")
    if snap.input_version < 0:
        errs.append(f"negative input_version {snap.input_version}")
    if snap.t_ref_ns < 0:
        errs.append(f"negative t_ref_ns {snap.t_ref_ns}")
    if not math.isfinite(float(snap.t_ref)):
        errs.append(f"non-finite t_ref {snap.t_ref}")
    if max_horizon_ns is not None and int(snap.t_ref_ns) > int(max_horizon_ns):
        errs.append(f"scene t_ref_ns {snap.t_ref_ns} > causal horizon {int(max_horizon_ns)}")
    if snap.map_snap is None:
        errs.append("map_snap is None")
        return errs

    _check_gaussians("map_snap.static", snap.map_snap.static, errs)
    _check_gaussians("map_snap.transient", snap.map_snap.transient, errs)

    objs = snap.map_snap.objects
    if not isinstance(objs, tuple) or len(objs) < 8:
        errs.append("map_snap.objects malformed tuple")
    else:
        loc, rgb, rad, tid, c, R, v, t_ref_o = objs[:8]
        n = loc.shape[0]
        if rgb.shape != (n, 3) or rad.shape != (n,) or tid.shape != (n,):
            errs.append("map_snap.objects point tensor shape mismatch")
        if n > 0 and not (bool(torch.isfinite(loc).all()) and bool(torch.isfinite(rgb).all())):
            errs.append("map_snap.objects points contain non-finite values")
        if not (
            bool(torch.isfinite(c).all())
            and bool(torch.isfinite(R).all())
            and bool(torch.isfinite(v).all())
        ):
            errs.append("map_snap.objects pose/vel contain non-finite values")
        if not bool(torch.isfinite(t_ref_o).all()):
            errs.append("map_snap.objects t_ref contains non-finite values")

    if snap.completion is not None:
        _check_gaussians("completion.parts", snap.completion.parts, errs)
        if snap.completion.vel.shape != (len(snap.completion.parts), 3):
            errs.append("completion.vel shape mismatch")
        elif len(snap.completion.parts) > 0 and not bool(torch.isfinite(snap.completion.vel).all()):
            errs.append("completion.vel non-finite")
        if (
            len(snap.completion.parts) > 0
            and int(snap.completion.t_ref_ns) > int(snap.t_ref_ns) + 2_000
        ):
            errs.append(
                f"completion.t_ref_ns {snap.completion.t_ref_ns} > scene t_ref_ns {snap.t_ref_ns}"
            )

    if snap.vehicle_boxes is not None:
        vb = snap.vehicle_boxes
        if not (
            bool(torch.isfinite(vb.c).all())
            and bool(torch.isfinite(vb.R).all())
            and bool(torch.isfinite(vb.v).all())
        ):
            errs.append("vehicle_boxes contains non-finite values")
        if int(vb.t_ref_ns) > int(snap.t_ref_ns) + 2_000:
            errs.append(f"vehicle_boxes.t_ref_ns {vb.t_ref_ns} > scene t_ref_ns {snap.t_ref_ns}")

    if isinstance(objs, tuple) and len(objs) >= 8 and len(objs[0]) > 0 and objs[7].numel() > 0:
        max_obj_t = float(objs[7][objs[3]].max().item())
        if max_obj_t > float(snap.t_ref) + 2e-6:
            errs.append(f"map_snap.objects t_ref {max_obj_t:.6f} > scene t_ref {snap.t_ref:.6f}")

    if snap.last_views is not None and snap.last_views.get("t_cam") is not None:
        tc_max = float(snap.last_views["t_cam"].max().item())
        if tc_max > float(snap.t_ref) + 2e-6:
            errs.append(f"last_views.t_cam {tc_max:.6f} > scene t_ref {snap.t_ref:.6f}")

    if snap.ground_rgb is not None and not bool(torch.isfinite(snap.ground_rgb).all()):
        errs.append("ground_rgb contains non-finite values")

    if snap.pose_correction is not None:
        if snap.pose_correction.shape != (4, 4) or not np.all(np.isfinite(snap.pose_correction)):
            errs.append("pose_correction invalid or non-finite")

    if snap.spatial_scene is not None:
        ss = snap.spatial_scene
        if int(getattr(ss, "map_version", -1)) < 0:
            errs.append("spatial_scene negative map_version")
        ss_t = getattr(ss, "t_ref_ns", None)
        if ss_t is not None and int(ss_t) > int(snap.t_ref_ns) + 2_000:
            errs.append(f"spatial_scene t_ref_ns {ss_t} > scene t_ref_ns {snap.t_ref_ns}")
        chunks_map = getattr(ss, "chunks", {})
        prior_map = getattr(ss, "prior_max_t", None) or {}
        bound_s = (max_horizon_ns / 1e9 if max_horizon_ns is not None else float(snap.t_ref)) + 2e-6
        for ck, cm in chunks_map.items():
            if int(getattr(cm, "n_points", 0)) < 0:
                errs.append(f"spatial chunk {ck} negative n_points")
            if int(getattr(cm, "version", 0)) < 0:
                errs.append(f"spatial chunk {ck} negative version")
            q_obj = getattr(cm, "quality", None)
            mt = float(getattr(q_obj, "max_t_seen", getattr(cm, "max_t_seen", 0.0)))
            eff_bound = bound_s
            if ck in prior_map:
                eff_bound = max(eff_bound, float(prior_map[ck]) + 2e-6)
            if not math.isfinite(mt):
                errs.append(f"spatial chunk {ck} non-finite max_t_seen")
            elif mt > eff_bound:
                errs.append(
                    f"spatial chunk {ck} max_t_seen {mt:.6f} > causal bound {eff_bound:.6f}"
                )

    if snap.dynamic_scene is not None:
        from reality_view.reconstruction.dynamic.snapshot import validate_dynamic_scene_snapshot

        errs.extend(
            validate_dynamic_scene_snapshot(
                snap.dynamic_scene, snap.t_ref_ns, max_horizon_ns=max_horizon_ns
            )
        )

    return errs
