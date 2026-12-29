"""runtime-01 & runtime-04: Immutable causal input snapshots and runtime causality enforcement.

Every geometry task (sync or async) consumes an immutable, versioned `CausalInputSnapshot`
bound to an explicit integer nanosecond horizon (`horizon_ns <= tick_ts_ns`). Background
workers never read mutable shared ReplayHarness clock state.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd

from kineticworld.data.harness import FutureFrameAccess
from kineticworld.geometry.se3 import (
    is_bytes_backed_readonly as _is_bytes_backed_readonly,
    seal_immutable_array,
)


class CausalViolationError(FutureFrameAccess):
    """Raised or caught when sensor, pose, output, or prediction timestamps violate causality."""


def _ro_array(arr: np.ndarray) -> np.ndarray:
    """Return a truly immutable array isolated from caller aliases and `setflags(write=True)`."""
    return seal_immutable_array(arr)


def _ns_close_le(ts_ns: int, horizon_ns: int, tol_ns: int = 1_000) -> bool:
    return int(ts_ns) <= int(horizon_ns) + int(tol_ns)


class CausalDataView:
    """Thread-safe, immutable-horizon accessor over log poses, LiDAR sweeps, and annotations.

    Unlike `ReplayHarness.clock`, `horizon_ns` is frozen for the lifetime of one input snapshot,
    so async workers delayed behind main-loop ticks can never observe future data.
    """

    def __init__(
        self,
        log: Any,
        horizon_ns: int,
        lidar_ts_ns: int | None = None,
        annotation_ts_ns: tuple[int, ...] = (),
        io_lock: threading.Lock | None = None,
        lidar_cache: dict[int, pd.DataFrame] | None = None,
        ann_ts_all: np.ndarray | None = None,
        lazy: bool = False,
    ) -> None:
        self._meta_locked = False
        self._log = log
        self._horizon_ns = int(horizon_ns)
        self._lidar_ts_ns = int(lidar_ts_ns) if lidar_ts_ns is not None else None
        self._ann_ts_list = tuple(int(t) for t in annotation_ts_ns)
        self._io_lock = io_lock
        self._lidar_cache = lidar_cache
        self._ann_ts_all = _ro_array(ann_ts_all) if ann_ts_all is not None else None
        self._lock = threading.Lock()
        self.max_read_ns: int = -1
        self.n_reads: int = 0
        self._frozen_ann: dict[int, pd.DataFrame] = {}
        self._frozen_lidar: tuple[int, pd.DataFrame] | None = None
        self._frozen_ego: dict[int, np.ndarray] = {}
        self._meta_locked = True
        if not lazy:
            self._freeze_annotations_sync()

    @property
    def horizon_ns(self) -> int:
        return self._horizon_ns

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_meta_locked", False) and name in (
            "horizon_ns",
            "_horizon_ns",
            "_lidar_ts_ns",
            "_ann_ts_list",
            "_ann_ts_all",
            "_log",
            "_meta_locked",
        ):
            raise AttributeError(
                f"CausalDataView attribute '{name}' is immutable after initialization"
            )
        super().__setattr__(name, value)

    def _freeze_annotations_sync(self) -> None:
        if self._log is None or not self._ann_ts_list:
            return
        if self._io_lock is not None:
            with self._io_lock:
                self._freeze_annotations_inner()
        else:
            self._freeze_annotations_inner()

    def _freeze_annotations_inner(self) -> None:
        ann = getattr(self._log, "annotations", None)
        if ann is None:
            return
        for ts in self._ann_ts_list:
            if int(ts) <= self._horizon_ns and ts not in self._frozen_ann:
                sub = ann[ann.timestamp_ns == ts]
                self._frozen_ann[ts] = sub.copy(deep=True)

    def freeze_inputs(self, freeze_lidar: bool = True) -> None:
        """Eagerly freeze LiDAR & annotations so subsequent caller/log mutations cannot alter this snapshot."""
        self._freeze_annotations_sync()
        if freeze_lidar and self._log is not None and self._frozen_lidar is None:
            self._load_frozen_lidar()

    def check(self, ts_ns: int, what: str) -> None:
        ts = int(ts_ns)
        if ts < 0:
            raise CausalViolationError(f"{what} @ {ts} has negative timestamp")
        if ts > self.horizon_ns:
            raise CausalViolationError(
                f"{what} @ {ts} exceeds immutable causal horizon {self.horizon_ns} "
                f"(+{(ts - self.horizon_ns) / 1e6:.3f} ms in the future)"
            )
        with self._lock:
            if ts > self.max_read_ns:
                self.max_read_ns = ts
            self.n_reads += 1

    def ego_pose(self, ts_ns: int) -> np.ndarray:
        ts = int(ts_ns)
        self.check(ts, "ego_pose")
        if self._log is None:
            raise CausalViolationError("ego_pose requested without bound log")
        with self._lock:
            cached = self._frozen_ego.get(ts)
            if cached is not None:
                return cached
        T = self._log.ego_poses.interp(ts, horizon_ns=self.horizon_ns)
        ro = _ro_array(T)
        with self._lock:
            if len(self._frozen_ego) < 32:
                self._frozen_ego[ts] = ro
        return ro

    def _load_frozen_lidar(self) -> tuple[int, pd.DataFrame] | None:
        if self._log is None:
            return None
        ts = self._lidar_ts_ns
        if ts is None:
            lidar_ts = getattr(self._log, "lidar_ts", None)
            if lidar_ts is None or len(lidar_ts) == 0:
                return None
            i = int(np.searchsorted(lidar_ts, self.horizon_ns, side="right")) - 1
            if i < 0:
                return None
            ts = int(lidar_ts[i])
        self.check(ts, "lidar")
        with self._lock:
            if self._frozen_lidar is not None and self._frozen_lidar[0] == ts:
                return self._frozen_lidar
        if self._lidar_cache is not None and self._io_lock is not None:
            with self._io_lock:
                df = self._lidar_cache.get(ts)
                if df is None:
                    df = self._log.read_lidar(ts).copy(deep=True)
                    if len(self._lidar_cache) >= 16:
                        oldest = next(iter(self._lidar_cache))
                        self._lidar_cache.pop(oldest, None)
                    self._lidar_cache[ts] = df
                df = df.copy(deep=True)
        elif self._io_lock is not None:
            with self._io_lock:
                df = self._log.read_lidar(ts).copy(deep=True)
        else:
            df = self._log.read_lidar(ts).copy(deep=True)
        with self._lock:
            self._frozen_lidar = (ts, df)
        return self._frozen_lidar

    def latest_lidar(self) -> tuple[int, pd.DataFrame] | None:
        res = self._load_frozen_lidar()
        if res is None:
            return None
        ts, df = res
        return ts, df.copy(deep=True)

    def recent_annotations(self, n: int = 2) -> list[tuple[int, pd.DataFrame]]:
        if self._log is None:
            return []
        ann = getattr(self._log, "annotations", None)
        if ann is None and not self._frozen_ann:
            return []
        if self._ann_ts_list and n <= len(self._ann_ts_list):
            ts_seq = self._ann_ts_list[:n]
        else:
            ts_all = self._ann_ts_all
            if ts_all is None:
                ts_all = np.unique(ann.timestamp_ns.values)
            i = int(np.searchsorted(ts_all, self.horizon_ns, side="right"))
            ts_seq = tuple(int(ts) for ts in ts_all[max(i - n, 0) : i][::-1])
        out: list[tuple[int, pd.DataFrame]] = []
        for ts in ts_seq:
            self.check(ts, "annotations")
            with self._lock:
                sub = self._frozen_ann.get(ts)
            if sub is None and ann is not None:
                if self._io_lock is not None:
                    with self._io_lock:
                        cur_ann = getattr(self._log, "annotations", None)
                        sub = (
                            cur_ann[cur_ann.timestamp_ns == ts].copy(deep=True)
                            if cur_ann is not None
                            else None
                        )
                else:
                    sub = ann[ann.timestamp_ns == ts].copy(deep=True)
                if sub is not None:
                    with self._lock:
                        if len(self._frozen_ann) < 32:
                            self._frozen_ann[ts] = sub
            if sub is not None:
                out.append((ts, sub.copy(deep=True)))
        return out


@dataclass(frozen=True)
class CausalInputSnapshot:
    """Immutable, versioned causal input snapshot passed to sync or async geometry updates."""

    input_version: int
    tick_id: int
    tick_ts_ns: int
    horizon_ns: int
    images: Mapping[str, np.ndarray]
    image_ts_ns: Mapping[str, int]
    K: Mapping[str, np.ndarray]
    T_ego_cam: Mapping[str, np.ndarray]
    T_world_ego_at_image: Mapping[str, np.ndarray]
    T_world_ego_at_tick: np.ndarray
    skew_ms: Mapping[str, float]
    missing: tuple[str, ...]
    sensor_valid: Mapping[str, bool]
    max_skew_ms: float = 55.0
    lidar_ts_ns: int | None = None
    annotation_ts_ns: tuple[int, ...] = ()
    dropped_before: int = 0
    decode_ms: float = 0.0
    created_wall_s: float = field(default_factory=time.perf_counter)
    causal_view: CausalDataView | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        for map_attr in ("images", "K", "T_ego_cam", "T_world_ego_at_image"):
            m = getattr(self, map_attr)
            if not isinstance(m, MappingProxyType) or any(
                not _is_bytes_backed_readonly(v) for v in m.values()
            ):
                object.__setattr__(
                    self, map_attr, MappingProxyType({k: _ro_array(v) for k, v in m.items()})
                )
        if not _is_bytes_backed_readonly(self.T_world_ego_at_tick):
            object.__setattr__(self, "T_world_ego_at_tick", _ro_array(self.T_world_ego_at_tick))
        for map_attr in ("image_ts_ns", "skew_ms", "sensor_valid"):
            m = getattr(self, map_attr)
            if not isinstance(m, MappingProxyType):
                object.__setattr__(self, map_attr, MappingProxyType(dict(m)))

    @property
    def tick_idx(self) -> int:
        return self.tick_id

    @property
    def t_sec(self) -> float:
        return self.tick_ts_ns / 1e9

    def ego_pose(self, ts_ns: int) -> np.ndarray:
        if self.causal_view is None:
            if int(ts_ns) > self.horizon_ns:
                raise CausalViolationError(f"ego_pose @ {ts_ns} > horizon {self.horizon_ns}")
            return self.T_world_ego_at_tick
        return self.causal_view.ego_pose(ts_ns)

    def latest_lidar(self) -> tuple[int, pd.DataFrame] | None:
        if self.causal_view is None:
            return None
        return self.causal_view.latest_lidar()

    def recent_annotations(self, n: int = 2) -> list[tuple[int, pd.DataFrame]]:
        if self.causal_view is None:
            return []
        return self.causal_view.recent_annotations(n)

    def validate(self) -> None:
        if self.input_version <= 0:
            raise CausalViolationError(f"invalid input_version={self.input_version}")
        if self.tick_ts_ns < 0 or self.horizon_ns < 0:
            raise CausalViolationError(
                f"negative timestamp boundary tick={self.tick_ts_ns} horizon={self.horizon_ns}"
            )
        if self.horizon_ns > self.tick_ts_ns:
            raise CausalViolationError(
                f"horizon_ns {self.horizon_ns} exceeds tick_ts_ns {self.tick_ts_ns}"
            )
        if self.causal_view is not None and int(self.causal_view.horizon_ns) != int(
            self.horizon_ns
        ):
            raise CausalViolationError(
                f"causal_view.horizon_ns {self.causal_view.horizon_ns} != snapshot.horizon_ns {self.horizon_ns}"
            )
        if not np.all(np.isfinite(self.T_world_ego_at_tick)):
            raise CausalViolationError("non-finite T_world_ego_at_tick")
        for cam, ts in self.image_ts_ns.items():
            ts_i = int(ts)
            if ts_i < 0:
                raise CausalViolationError(f"camera {cam} has negative timestamp {ts_i}")
            if ts_i > self.horizon_ns:
                raise CausalViolationError(
                    f"camera {cam} timestamp {ts_i} exceeds causal horizon {self.horizon_ns}"
                )
            sk = (self.tick_ts_ns - ts_i) / 1e6
            if sk < -1e-6:
                raise CausalViolationError(f"camera {cam} has negative skew {sk:.3f} ms")
            if self.max_skew_ms > 0 and sk > self.max_skew_ms + 1e-3:
                raise CausalViolationError(
                    f"camera {cam} skew {sk:.3f} ms exceeds max_skew_ms {self.max_skew_ms}"
                )
            if cam not in self.images:
                raise CausalViolationError(f"camera {cam} missing pixel array")
            if not np.all(np.isfinite(self.K[cam])) or not np.all(np.isfinite(self.T_ego_cam[cam])):
                raise CausalViolationError(f"camera {cam} has non-finite calibration")
            if not np.all(np.isfinite(self.T_world_ego_at_image[cam])):
                raise CausalViolationError(f"camera {cam} has non-finite ego pose")
        if self.lidar_ts_ns is not None and (
            int(self.lidar_ts_ns) < 0 or int(self.lidar_ts_ns) > self.horizon_ns
        ):
            raise CausalViolationError(
                f"lidar_ts_ns {self.lidar_ts_ns} outside [0, {self.horizon_ns}]"
            )
        for ats in self.annotation_ts_ns:
            if int(ats) < 0 or int(ats) > self.horizon_ns:
                raise CausalViolationError(f"annotation_ts_ns {ats} outside [0, {self.horizon_ns}]")

    @classmethod
    def from_frameset(
        cls,
        fs: Any,
        harness: Any = None,
        input_version: int = 1,
        max_skew_ms: float | None = None,
        horizon_ns: int | None = None,
        wall_s: float | None = None,
        lazy_geo_freeze: bool = False,
    ) -> "CausalInputSnapshot":
        if isinstance(fs, CausalInputSnapshot):
            return fs
        tick_ts = int(fs.tick_ts_ns)
        hor = tick_ts if horizon_ns is None else int(horizon_ns)
        if hor > tick_ts:
            raise CausalViolationError(f"horizon_ns {hor} > tick_ts_ns {tick_ts}")

        imgs = MappingProxyType({c: _ro_array(v) for c, v in fs.images.items()})
        img_ts = MappingProxyType({c: int(ts) for c, ts in fs.image_ts_ns.items()})
        ks = MappingProxyType({c: _ro_array(v) for c, v in fs.K.items()})
        t_ec = MappingProxyType({c: _ro_array(v) for c, v in fs.T_ego_cam.items()})
        t_wei = MappingProxyType({c: _ro_array(v) for c, v in fs.T_world_ego_at_image.items()})
        t_wet = _ro_array(fs.T_world_ego_at_tick)
        skew = MappingProxyType({c: float(v) for c, v in getattr(fs, "skew_ms", {}).items()})
        missing = tuple(getattr(fs, "missing", ()))

        lidar_ts_ns: int | None = None
        ann_ts_ns: tuple[int, ...] = ()
        cview: CausalDataView | None = getattr(fs, "causal_view", None)
        if harness is not None:
            if max_skew_ms is None:
                max_skew_ms = float(getattr(harness, "max_skew_ns", 55_000_000) / 1e6)
            log_obj = getattr(harness, "_log", None)
            if cview is None and log_obj is not None:
                cview = (
                    harness.causal_view(hor, lazy=lazy_geo_freeze)
                    if lazy_geo_freeze
                    else harness.causal_view(hor)
                )
            if cview is not None:
                lidar_ts_ns = cview._lidar_ts_ns
                ann_ts_ns = cview._ann_ts_list
        if cview is not None:
            if not lazy_geo_freeze:
                cview.freeze_inputs(freeze_lidar=True)
            lidar_ts_ns = cview._lidar_ts_ns
            ann_ts_ns = cview._ann_ts_list

        sensor_valid: dict[str, bool] = {}
        cams_all = set(imgs) | set(missing)
        if harness is not None and hasattr(harness, "cameras"):
            cams_all |= set(harness.cameras)
        for c in sorted(cams_all):
            sensor_valid[c] = (c in imgs) and (c not in missing)
        sensor_valid["lidar"] = lidar_ts_ns is not None
        sensor_valid["annotations"] = len(ann_ts_ns) > 0

        snap = cls(
            input_version=int(input_version),
            tick_id=int(getattr(fs, "tick_idx", getattr(fs, "tick_id", 0))),
            tick_ts_ns=tick_ts,
            horizon_ns=hor,
            images=imgs,
            image_ts_ns=img_ts,
            K=ks,
            T_ego_cam=t_ec,
            T_world_ego_at_image=t_wei,
            T_world_ego_at_tick=t_wet,
            skew_ms=skew,
            missing=missing,
            sensor_valid=MappingProxyType(sensor_valid),
            max_skew_ms=55.0 if max_skew_ms is None else float(max_skew_ms),
            lidar_ts_ns=lidar_ts_ns,
            annotation_ts_ns=ann_ts_ns,
            dropped_before=int(getattr(fs, "dropped_before", 0)),
            decode_ms=float(getattr(fs, "decode_ms", 0.0)),
            created_wall_s=time.perf_counter() if wall_s is None else float(wall_s),
            causal_view=cview,
        )
        snap.validate()
        return snap


class CausalEnforcer:
    """Validates input snapshots, source outputs, and bounded dynamic extrapolation."""

    def __init__(self, max_extrapolation_s: float = 0.5, max_skew_ms: float = 55.0):
        self.max_extrapolation_s = max(0.0, float(max_extrapolation_s))
        self.max_skew_ms = float(max_skew_ms)

    def validate_input(self, snap: CausalInputSnapshot) -> None:
        snap.validate()
        if snap.causal_view is not None:
            if snap.causal_view.horizon_ns > snap.horizon_ns:
                raise CausalViolationError(
                    f"causal_view horizon {snap.causal_view.horizon_ns} > snapshot horizon {snap.horizon_ns}"
                )
            if snap.causal_view.max_read_ns > snap.horizon_ns:
                raise CausalViolationError(
                    f"causal_view read future timestamp {snap.causal_view.max_read_ns} > {snap.horizon_ns}"
                )

    def validate_source_output(
        self,
        snap: CausalInputSnapshot,
        static: Any,
        dyn_obs: Any,
        boxes: Any,
        t_ref: float,
    ) -> int:
        if not np.isfinite(float(t_ref)):
            raise CausalViolationError(f"GeometrySource returned non-finite t_ref={t_ref}")
        if float(t_ref) == snap.t_sec:
            t_ref_ns = snap.tick_ts_ns
        else:
            t_ref_ns = int(round(float(t_ref) * 1e9))
            # Allow 2 us tolerance strictly for float64 ULP round-trip on 1e17 ns epoch timestamps,
            # while catching any genuine future tick leakage.
            if not _ns_close_le(t_ref_ns, snap.horizon_ns, tol_ns=2_000):
                raise CausalViolationError(
                    f"GeometrySource output t_ref={t_ref} ({t_ref_ns} ns) exceeds causal horizon {snap.horizon_ns} ns"
                )
            t_ref_ns = min(t_ref_ns, snap.horizon_ns)
        if snap.causal_view is not None and snap.causal_view.max_read_ns > snap.horizon_ns:
            raise CausalViolationError(
                f"GeometrySource accessed future sensor data {snap.causal_view.max_read_ns} > {snap.horizon_ns}"
            )
        if boxes is not None and getattr(boxes, "t_ref", None) is not None:
            bt = float(boxes.t_ref)
            if not np.isfinite(bt):
                raise CausalViolationError("non-finite boxes.t_ref")
            bt_ns = int(round(bt * 1e9))
            if not _ns_close_le(bt_ns, snap.horizon_ns, tol_ns=2_000):
                raise CausalViolationError(
                    f"boxes.t_ref ({bt_ns} ns) exceeds horizon {snap.horizon_ns} ns"
                )
        return t_ref_ns

    def validate_scene_causality(
        self, scene: Any, max_horizon_ns: int | None = None, gmap: Any = None
    ) -> None:
        """Verify causal ordering across scene, map points, dynamic tracks, sub-snapshots, and camera views."""
        t_ref_ns = int(getattr(scene, "t_ref_ns", -1))
        t_ref = float(getattr(scene, "t_ref", float("nan")))
        if t_ref_ns < 0 or not np.isfinite(t_ref):
            raise CausalViolationError(
                f"invalid scene temporal anchor t_ref_ns={t_ref_ns}, t_ref={t_ref}"
            )
        if max_horizon_ns is not None and not _ns_close_le(
            t_ref_ns, int(max_horizon_ns), tol_ns=2_000
        ):
            raise CausalViolationError(
                f"scene t_ref_ns {t_ref_ns} exceeds causal horizon {int(max_horizon_ns)}"
            )
        bound_s = (max_horizon_ns / 1e9 if max_horizon_ns is not None else t_ref) + 2e-6
        if (
            gmap is not None
            and getattr(gmap, "t_seen", None) is not None
            and gmap.t_seen.numel() > 0
        ):
            ts_max = float(gmap.t_seen.max().item())
            if ts_max > bound_s:
                raise CausalViolationError(
                    f"gmap.t_seen {ts_max:.6f} exceeds causal bound {bound_s:.6f}"
                )
        vb = getattr(scene, "vehicle_boxes", None)
        if vb is not None and int(vb.t_ref_ns) > t_ref_ns + 2_000:
            raise CausalViolationError(
                f"vehicle_boxes.t_ref_ns {vb.t_ref_ns} > scene t_ref_ns {t_ref_ns}"
            )
        comp = getattr(scene, "completion", None)
        if comp is not None and len(comp.parts) > 0 and int(comp.t_ref_ns) > t_ref_ns + 2_000:
            raise CausalViolationError(
                f"completion.t_ref_ns {comp.t_ref_ns} > scene t_ref_ns {t_ref_ns}"
            )
        ms = getattr(scene, "map_snap", None)
        if ms is not None and getattr(ms, "objects", None) is not None and len(ms.objects) >= 8:
            loc, _, _, tid, _, _, _, t_ref_obj = ms.objects[:8]
            if len(loc) > 0 and t_ref_obj.numel() > 0:
                max_obj_t = float(t_ref_obj[tid].max().item())
                if max_obj_t > t_ref + 2e-6:
                    raise CausalViolationError(
                        f"object t_ref {max_obj_t:.6f} > scene t_ref {t_ref:.6f}"
                    )
        lv = getattr(scene, "last_views", None)
        if lv is not None and "t_cam" in lv and lv["t_cam"] is not None:
            tc_max = float(lv["t_cam"].max().item())
            if tc_max > t_ref + 2e-6:
                raise CausalViolationError(
                    f"last_views.t_cam {tc_max:.6f} > scene t_ref {t_ref:.6f}"
                )
        ss = getattr(scene, "spatial_scene", None)
        if ss is not None:
            ss_t = getattr(ss, "t_ref_ns", None)
            if ss_t is not None and int(ss_t) > t_ref_ns + 2_000:
                raise CausalViolationError(
                    f"spatial_scene.t_ref_ns {ss_t} > scene t_ref_ns {t_ref_ns}"
                )
            prior_map = getattr(ss, "prior_max_t", None) or {}
            for ck, cm in getattr(ss, "chunks", {}).items():
                q_obj = getattr(cm, "quality", None)
                mt = float(getattr(q_obj, "max_t_seen", getattr(cm, "max_t_seen", 0.0)))
                eff_bound = bound_s
                if ck in prior_map:
                    eff_bound = max(eff_bound, float(prior_map[ck]) + 2e-6)
                if mt > eff_bound:
                    raise CausalViolationError(
                        f"spatial chunk {ck} max_t_seen {mt:.6f} exceeds causal bound {eff_bound:.6f}"
                    )
        ds = getattr(scene, "dynamic_scene", None)
        if ds is not None:
            from kineticworld.reconstruction.dynamic.snapshot import validate_dynamic_scene_snapshot

            dyn_errs = validate_dynamic_scene_snapshot(ds, t_ref_ns, max_horizon_ns=max_horizon_ns)
            if dyn_errs:
                raise CausalViolationError("; ".join(dyn_errs))

    def bound_extrapolation(
        self,
        observation_ts_ns: int,
        prediction_ts_ns: int,
        allow_negative_skew_s: float = 0.0,
    ) -> tuple[float, bool]:
        """Return bounded `(dt_s, was_clamped)` separating observation time from prediction time."""
        dt_s = (int(prediction_ts_ns) - int(observation_ts_ns)) / 1e9
        min_dt = -max(0.0, float(allow_negative_skew_s)) - 1e-4
        if dt_s < min_dt:
            raise CausalViolationError(
                f"prediction_ts_ns {prediction_ts_ns} precedes observation_ts_ns {observation_ts_ns} by {-dt_s * 1e3:.2f} ms"
            )
        if self.max_extrapolation_s > 0.0 and dt_s > self.max_extrapolation_s:
            return self.max_extrapolation_s, True
        return dt_s, False
