"""dynamic reconstruction-05: Object visibility, multi-view occlusion ordering, reappearance windows, and uncertainty-aware association."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import torch


class VisibilityState(str, Enum):
    OBSERVED = "OBSERVED"
    PARTIAL_OCCLUDED = "PARTIAL_OCCLUDED"
    FULL_OCCLUDED = "FULL_OCCLUDED"
    UNCERTAIN = "UNCERTAIN"
    DEPARTED = "DEPARTED"
    EXPIRED = "EXPIRED"


@dataclass(frozen=True)
class ObjectVisibilityRecord:
    obj_id: int
    state: VisibilityState
    visible_cameras: tuple[str, ...]
    projected_coverage: float
    occluding_obj_ids: tuple[int, ...]
    occlusion_duration_s: float
    visibility_confidence: float
    should_render: bool
    should_keep_geometry: bool


def _box_corners_world(c: np.ndarray, R: np.ndarray, half: np.ndarray) -> np.ndarray:
    signs = np.array(
        [
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, -1],
            [1, 1, 1],
            [0, 0, 0],
        ],
        dtype=np.float32,
    )
    return (signs * half[None, :]) @ R.T + c[None, :]


class OcclusionEvaluator:
    """Distinguishes observed, partial/full occlusion, departure, and prediction expiry across camera views."""

    def __init__(
        self,
        max_render_occlusion_s: float = 0.85,
        max_retain_geometry_s: float = 3.0,
        depart_range_m: float = 85.0,
        depth_occ_margin_m: float = 0.55,
    ) -> None:
        self.max_render_occlusion_s = max(0.05, float(max_render_occlusion_s))
        self.max_retain_geometry_s = max(self.max_render_occlusion_s, float(max_retain_geometry_s))
        self.depart_range_m = float(depart_range_m)
        self.depth_occ_margin_m = float(depth_occ_margin_m)
        self._occ_since_ns: dict[int, int] = {}
        self._last_vis_conf: dict[int, float] = {}

    def checkpoint(self) -> dict[str, Any]:
        return {
            "_occ_since_ns": dict(self._occ_since_ns),
            "_last_vis_conf": dict(self._last_vis_conf),
        }

    def restore(self, ckpt: dict[str, Any]) -> None:
        self._occ_since_ns = dict(ckpt["_occ_since_ns"])
        self._last_vis_conf = dict(ckpt["_last_vis_conf"])

    def evaluate(
        self,
        objects: list[dict[str, Any]],
        views: dict[str, Any] | None,
        ego_pos: np.ndarray,
        t_now_ns: int,
    ) -> dict[int, ObjectVisibilityRecord]:
        """Evaluate visibility & depth-ordered inter-object occlusion for every tracked object."""
        now_i = int(t_now_ns)
        out: dict[int, ObjectVisibilityRecord] = {}
        if not objects:
            return out

        # Project all objects once into available camera views to establish screen-space rect & depth order.
        has_views = (
            views is not None
            and views.get("T_cw") is not None
            and views.get("K") is not None
            and views.get("D") is not None
        )
        if has_views:
            D = views["D"]
            T_cw = (
                views["T_cw"].detach().cpu().numpy()
                if torch.is_tensor(views["T_cw"])
                else np.asarray(views["T_cw"])
            )
            Ks = (
                views["K"].detach().cpu().numpy()
                if torch.is_tensor(views["K"])
                else np.asarray(views["K"])
            )
            D_np = D.detach().cpu().numpy() if torch.is_tensor(D) else np.asarray(D)
            C, GH, GW = D_np.shape
        else:
            C = GH = GW = 0
            T_cw = Ks = D_np = None

        # Precompute per-camera projected rects `(u0, v0, u1, v1, z_min, z_max)` per object for inter-object checks
        proj_rects: dict[int, list[tuple[int, float, float, float, float, float, float]]] = {
            int(o["obj_id"]): [] for o in objects
        }
        depth_vis_frac: dict[int, float] = {}
        vis_cams_map: dict[int, list[str]] = {int(o["obj_id"]): [] for o in objects}

        for obj in objects:
            oid = int(obj["obj_id"])
            c = np.asarray(obj["pos"], dtype=np.float32)
            R = np.asarray(obj["R"], dtype=np.float32)
            half = np.asarray(obj["half"], dtype=np.float32)
            if not has_views:
                depth_vis_frac[oid] = 1.0 if obj.get("observed_in_tick", False) else 0.0
                continue

            corners = _box_corners_world(c, R, half)
            best_frac = 0.0
            for ci in range(C):
                pc = corners @ T_cw[ci, :3, :3].T + T_cw[ci, :3, 3]
                if not np.any(pc[:, 2] > 0.4):
                    continue
                pos_z = pc[:, 2] > 0.4
                zc = pc[pos_z, 2]
                u = Ks[ci, 0, 0] * pc[pos_z, 0] / zc + Ks[ci, 0, 2]
                v = Ks[ci, 1, 1] * pc[pos_z, 1] / zc + Ks[ci, 1, 2]
                in_img = (u >= 0) & (u < GW) & (v >= 0) & (v < GH)
                if not np.any(in_img):
                    continue
                vis_cams_map[oid].append(f"cam_{ci}")
                u_in, v_in, z_in = u[in_img], v[in_img], zc[in_img]
                proj_rects[oid].append(
                    (
                        ci,
                        float(u_in.min()),
                        float(v_in.min()),
                        float(u_in.max()),
                        float(v_in.max()),
                        float(z_in.min()),
                        float(z_in.max()),
                    )
                )
                ui = np.clip(np.round(u_in).astype(np.int64), 0, GW - 1)
                vi = np.clip(np.round(v_in).astype(np.int64), 0, GH - 1)
                d_cam = D_np[ci, vi, ui]
                # A corner is unoccluded if D is empty (<=0 or very far) OR within margin of box depth
                unocc = (d_cam <= 0.1) | (d_cam >= 1e5) | (d_cam >= z_in - self.depth_occ_margin_m)
                frac = float(unocc.mean())
                if frac > best_frac:
                    best_frac = frac
            depth_vis_frac[oid] = best_frac

        # Pairwise inter-object occlusion attribution in projected camera rects
        for obj in objects:
            oid = int(obj["obj_id"])
            observed_now = bool(obj.get("observed_in_tick", False))
            obs_ts_ns = int(obj.get("obs_ts_ns", now_i))
            dist_ego = float(
                np.linalg.norm(np.asarray(obj["pos"], dtype=np.float32)[:2] - ego_pos[:2])
            )
            in_frustum = len(vis_cams_map[oid]) > 0 or (
                not has_views and dist_ego <= self.depart_range_m
            )

            occluders: set[int] = set()
            for ci, u0, v0, u1, v1, zmin, _zmax in proj_rects[oid]:
                area = max(1.0, (u1 - u0) * (v1 - v0))
                for other in objects:
                    other_id = int(other["obj_id"])
                    if other_id == oid:
                        continue
                    for oci, ou0, ov0, ou1, ov1, _ozmin, ozmax in proj_rects[other_id]:
                        if oci != ci or ozmax >= zmin:
                            continue
                        iw = max(0.0, min(u1, ou1) - max(u0, ou0))
                        ih = max(0.0, min(v1, ov1) - max(v0, ov0))
                        if (iw * ih) / area > 0.15:
                            occluders.add(other_id)

            frac = depth_vis_frac.get(oid, 1.0 if observed_now else 0.0)
            age_s = max(0.0, (now_i - obs_ts_ns) / 1e9)

            if observed_now and (not has_views or frac >= 0.45 or not in_frustum):
                self._occ_since_ns.pop(oid, None)
                state = (
                    VisibilityState.OBSERVED
                    if (frac >= 0.7 or not occluders)
                    else VisibilityState.PARTIAL_OCCLUDED
                )
                conf = min(1.0, 0.7 + 0.3 * max(0.5, frac))
                occ_dur = 0.0
                should_render = True
                should_keep = True
            elif observed_now and occluders and frac > 0.05:
                self._occ_since_ns.pop(oid, None)
                state = VisibilityState.PARTIAL_OCCLUDED
                conf = max(0.35, frac)
                occ_dur = 0.0
                should_render = True
                should_keep = True
            else:
                since = self._occ_since_ns.setdefault(oid, obs_ts_ns)
                occ_dur = max(age_s, (now_i - since) / 1e9)
                is_deformable = bool(obj.get("deformable", False))
                render_limit = (
                    min(0.25, self.max_render_occlusion_s)
                    if is_deformable
                    else self.max_render_occlusion_s
                )
                retain_limit = (
                    min(0.5, self.max_retain_geometry_s)
                    if is_deformable
                    else self.max_retain_geometry_s
                )

                if not in_frustum and dist_ego > self.depart_range_m:
                    state = (
                        VisibilityState.EXPIRED
                        if occ_dur > retain_limit
                        else VisibilityState.DEPARTED
                    )
                    conf = max(0.0, 0.4 * math.exp(-occ_dur))
                    should_render = False
                    should_keep = occ_dur <= retain_limit
                elif occ_dur <= render_limit:
                    state = (
                        VisibilityState.FULL_OCCLUDED
                        if (in_frustum or occluders)
                        else VisibilityState.UNCERTAIN
                    )
                    conf = max(0.15, 0.8 * math.exp(-1.5 * occ_dur / render_limit))
                    should_render = True
                    should_keep = True
                elif occ_dur <= retain_limit:
                    # Past bounded render horizon: stop rendering phantom extrapolated pose, keep canonical mesh for recovery
                    state = (
                        VisibilityState.DEPARTED
                        if not in_frustum
                        else VisibilityState.FULL_OCCLUDED
                    )
                    conf = 0.1
                    should_render = False
                    should_keep = True
                else:
                    state = VisibilityState.EXPIRED
                    conf = 0.0
                    should_render = False
                    should_keep = False

            self._last_vis_conf[oid] = conf
            out[oid] = ObjectVisibilityRecord(
                obj_id=oid,
                state=state,
                visible_cameras=tuple(vis_cams_map[oid]),
                projected_coverage=float(frac),
                occluding_obj_ids=tuple(sorted(occluders)),
                occlusion_duration_s=float(occ_dur),
                visibility_confidence=float(conf),
                should_render=bool(should_render),
                should_keep_geometry=bool(should_keep),
            )
        return out

    @staticmethod
    def uncertainty_aware_associate(
        predicted_tracks: list[tuple[int, np.ndarray, float]],
        detections: list[np.ndarray],
        gate_sigma: float = 3.0,
        ambiguity_ratio: float = 1.6,
    ) -> tuple[dict[int, int], list[int]]:
        """Associate unlabeled detections only when unambiguous (rejects crossing-trajectory merges).

        `predicted_tracks`: `[(obj_id, pred_pos, pos_std_m), ...]`.
        Returns `(det_idx -> obj_id, unmatched_det_indices)`.
        """
        matches: dict[int, int] = {}
        unmatched: list[int] = []
        used_oids: set[int] = set()
        for di, det_pos in enumerate(detections):
            cands: list[tuple[float, int]] = []
            for oid, p_pred, std_m in predicted_tracks:
                if oid in used_oids:
                    continue
                d = float(
                    np.linalg.norm(
                        np.asarray(det_pos, dtype=np.float64) - np.asarray(p_pred, dtype=np.float64)
                    )
                )
                gate = gate_sigma * max(0.35, float(std_m))
                if d <= gate:
                    cands.append((d / max(0.25, float(std_m)), oid))
            if not cands:
                unmatched.append(di)
                continue
            cands.sort(key=lambda x: x[0])
            if (
                len(cands) > 1
                and cands[1][0] < cands[0][0] * ambiguity_ratio
                and (cands[1][0] - cands[0][0]) < 1.2
            ):
                # Ambiguous crossing trajectories: reject merge and force fresh identity cleanly
                unmatched.append(di)
                continue
            oid_best = cands[0][1]
            matches[di] = oid_best
            used_oids.add(oid_best)
        return matches, unmatched
