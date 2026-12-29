"""dynamic reconstruction-02: Causal object motion estimation, bounded CTRV/CTRA prediction, and uncertainty tracking."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class MotionStateKind(str, Enum):
    MEASURED = "MEASURED"
    PREDICTED = "PREDICTED"
    STATIONARY = "STATIONARY"
    EXPIRED = "EXPIRED"


def wrap_angle_rad(a: float) -> float:
    return float(math.atan2(math.sin(a), math.cos(a)))


def rot_to_yaw_np(R: np.ndarray) -> float:
    return float(math.atan2(float(R[1, 0]), float(R[0, 0])))


def yaw_to_rot_np(yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _rotate_z_delta(R_base: np.ndarray, d_yaw: float) -> np.ndarray:
    if abs(d_yaw) < 1e-9:
        return R_base.astype(np.float32, copy=True)
    return (yaw_to_rot_np(d_yaw) @ R_base.astype(np.float32)).astype(np.float32)


def _step_ctrv_pos(
    pos: np.ndarray,
    vel: np.ndarray,
    yaw_rate: float,
    acc: np.ndarray,
    dt: float,
    apply_braking_clamp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate position & linear velocity over `dt` using exact CTRV turn step + clamped acceleration."""
    if dt <= 0.0:
        return pos.astype(np.float64, copy=True), vel.astype(np.float64, copy=True)

    v_eff = vel.astype(np.float64, copy=True)
    a_eff = acc.astype(np.float64, copy=True)
    if apply_braking_clamp:
        # Stop cleanly at zero velocity when braking rather than predicting spurious backward motion
        speed = float(np.linalg.norm(v_eff[:2]))
        if speed > 1e-4 and float(np.dot(v_eff[:2], a_eff[:2])) < 0.0:
            decel = -float(np.dot(v_eff[:2], a_eff[:2])) / speed
            if decel > 1e-3:
                t_stop = speed / decel
                if dt >= t_stop:
                    dt_acc = t_stop
                    v_mid = 0.5 * v_eff
                    p_new = pos.astype(np.float64) + v_mid * dt_acc
                    return p_new, np.zeros(3, dtype=np.float64)
        v_end = v_eff + a_eff * dt
        v_avg = v_eff + 0.5 * a_eff * dt
    else:
        v_end = v_eff
        v_avg = v_eff

    w = float(yaw_rate)
    if abs(w) < 1e-3:
        p_new = pos.astype(np.float64) + v_avg * dt
    else:
        # Rotate planar velocity vector around world z over [0, dt]
        th = w * dt
        c_t = math.sin(th) / w
        s_t = (1.0 - math.cos(th)) / w
        vx, vy, vz = float(v_avg[0]), float(v_avg[1]), float(v_avg[2])
        dx = c_t * vx - s_t * vy
        dy = s_t * vx + c_t * vy
        dz = vz * dt
        p_new = pos.astype(np.float64) + np.array([dx, dy, dz], dtype=np.float64)
        cw, sw = math.cos(th), math.sin(th)
        v_end = np.array(
            [
                cw * float(v_end[0]) - sw * float(v_end[1]),
                sw * float(v_end[0]) + cw * float(v_end[1]),
                float(v_end[2]),
            ],
            dtype=np.float64,
        )
    return p_new, v_end


@dataclass(frozen=True)
class ObjectMotionState:
    """Immutable kinematic snapshot of one dynamic object (separates measured vs predicted state)."""

    obj_id: int
    obs_ts_ns: int
    ref_ts_ns: int
    pos: tuple[float, float, float]
    yaw_rad: float
    R_flat: tuple[float, ...]  # row-major 3x3 float32 box->world
    half_extents: tuple[float, float, float]
    vel: tuple[float, float, float]
    yaw_rate: float
    acc: tuple[float, float, float]
    state_kind: MotionStateKind
    pos_std_m: float
    yaw_std_rad: float
    vel_std_mps: float
    confidence: float
    horizon_s: float
    source_mode: str = "oracle_assisted"
    has_measured_vel: bool = False
    has_measured_yaw: bool = True
    has_measured_acc: bool = False

    def rot_matrix(self) -> np.ndarray:
        return np.array(self.R_flat, dtype=np.float32).reshape(3, 3)

    def pos_np(self) -> np.ndarray:
        return np.array(self.pos, dtype=np.float32)

    def vel_np(self) -> np.ndarray:
        return np.array(self.vel, dtype=np.float32)

    def half_np(self) -> np.ndarray:
        return np.array(self.half_extents, dtype=np.float32)


@dataclass
class _TrackKinematics:
    obj_id: int
    obs_ts_ns: int
    pos: np.ndarray  # float64 (3,)
    yaw_rad: float
    R: np.ndarray  # float32 (3, 3)
    half: np.ndarray  # float32 (3,)
    vel: np.ndarray  # float64 (3,)
    yaw_rate: float
    acc: np.ndarray  # float64 (3,)
    state_kind: MotionStateKind
    pos_std_m: float
    yaw_std_rad: float
    vel_std_mps: float
    confidence: float
    source_mode: str
    has_measured_vel: bool
    has_measured_yaw: bool
    has_measured_acc: bool
    obs_count: int
    stationary_anchor_xy: np.ndarray
    history: deque[ObjectMotionState]

    def clone(self) -> "_TrackKinematics":
        return _TrackKinematics(
            obj_id=self.obj_id,
            obs_ts_ns=self.obs_ts_ns,
            pos=self.pos.copy(),
            yaw_rad=self.yaw_rad,
            R=self.R.copy(),
            half=self.half.copy(),
            vel=self.vel.copy(),
            yaw_rate=self.yaw_rate,
            acc=self.acc.copy(),
            state_kind=self.state_kind,
            pos_std_m=self.pos_std_m,
            yaw_std_rad=self.yaw_std_rad,
            vel_std_mps=self.vel_std_mps,
            confidence=self.confidence,
            source_mode=self.source_mode,
            has_measured_vel=self.has_measured_vel,
            has_measured_yaw=self.has_measured_yaw,
            has_measured_acc=self.has_measured_acc,
            obs_count=self.obs_count,
            stationary_anchor_xy=self.stationary_anchor_xy.copy(),
            history=deque(self.history, maxlen=self.history.maxlen),
        )


class CausalMotionTracker:
    """Strict causal kinematic filter (CV/CTRV/braking) with uncertainty growth & bounded prediction."""

    def __init__(
        self,
        max_prediction_s: float = 0.5,
        stationary_speed_mps: float = 0.20,
        stationary_disp_m: float = 0.25,
        max_speed_mps: float = 45.0,
        max_accel_mps2: float = 12.0,
        max_yaw_rate_rps: float = 3.0,
        history_len: int = 256,
        reject_out_of_order: bool = True,
    ) -> None:
        self.max_prediction_s = max(0.05, float(max_prediction_s))
        self.stationary_speed_mps = float(stationary_speed_mps)
        self.stationary_disp_m = float(stationary_disp_m)
        self.max_speed_mps = float(max_speed_mps)
        self.max_accel_mps2 = float(max_accel_mps2)
        self.max_yaw_rate_rps = float(max_yaw_rate_rps)
        self.history_len = max(8, int(history_len))
        self.reject_out_of_order = bool(reject_out_of_order)
        self._tracks: dict[int, _TrackKinematics] = {}
        self.out_of_order_rejected: int = 0
        self.expired_predictions: int = 0

    def update(
        self,
        obj_id: int,
        obs_ts_ns: int,
        pos: np.ndarray,
        R: np.ndarray | None = None,
        half_extents: np.ndarray | None = None,
        meas_vel: np.ndarray | None = None,
        meas_yaw_rate: float | None = None,
        source_mode: str = "oracle_assisted",
        obs_confidence: float = 0.95,
    ) -> ObjectMotionState:
        """Update kinematic filter causally using ONLY observation at `obs_ts_ns` and earlier state."""
        oid = int(obj_id)
        ts_i = int(obs_ts_ns)
        if ts_i < 0:
            raise ValueError(f"negative observation timestamp {ts_i}")
        p_m = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p_m)):
            raise ValueError(f"non-finite object position for obj_id={oid}")
        R_m = (
            np.eye(3, dtype=np.float32)
            if R is None
            else np.asarray(R, dtype=np.float32).reshape(3, 3)
        )
        has_yaw = R is not None
        yaw_m = rot_to_yaw_np(R_m) if has_yaw else 0.0
        half_m = (
            np.array([2.2, 1.0, 0.8], dtype=np.float32)
            if half_extents is None
            else np.asarray(half_extents, dtype=np.float32).reshape(3)
        )
        v_meas_ok = meas_vel is not None and bool(np.all(np.isfinite(meas_vel)))
        v_m = (
            np.asarray(meas_vel, dtype=np.float64).reshape(3)
            if v_meas_ok
            else np.zeros(3, dtype=np.float64)
        )
        w_meas_ok = meas_yaw_rate is not None and bool(math.isfinite(float(meas_yaw_rate)))
        w_m = float(meas_yaw_rate) if w_meas_ok else 0.0

        prev = self._tracks.get(oid)
        if prev is None:
            speed0 = float(np.linalg.norm(v_m[:2])) if v_meas_ok else 0.0
            st_kind = (
                MotionStateKind.STATIONARY
                if speed0 < self.stationary_speed_mps
                else MotionStateKind.MEASURED
            )
            v0 = (
                np.clip(v_m, -self.max_speed_mps, self.max_speed_mps)
                if v_meas_ok
                else np.zeros(3, dtype=np.float64)
            )
            w0 = (
                float(np.clip(w_m, -self.max_yaw_rate_rps, self.max_yaw_rate_rps))
                if (w_meas_ok and abs(w_m) >= 0.03)
                else 0.0
            )
            tk = _TrackKinematics(
                obj_id=oid,
                obs_ts_ns=ts_i,
                pos=p_m,
                yaw_rad=yaw_m,
                R=R_m,
                half=half_m,
                vel=v0,
                yaw_rate=w0,
                acc=np.zeros(3, dtype=np.float64),
                state_kind=st_kind,
                pos_std_m=0.06,
                yaw_std_rad=0.03 if has_yaw else 0.5,
                vel_std_mps=0.25 if v_meas_ok else 1.5,
                confidence=float(np.clip(obs_confidence, 0.05, 1.0)),
                source_mode=str(source_mode),
                has_measured_vel=v_meas_ok,
                has_measured_yaw=has_yaw,
                has_measured_acc=False,
                obs_count=1,
                stationary_anchor_xy=p_m[:2].copy(),
                history=deque(maxlen=self.history_len),
            )
            st = self._make_state(tk, tk.obs_ts_ns, tk.pos, tk.R, tk.vel, tk.yaw_rad, tk.state_kind)
            tk.history.append(st)
            self._tracks[oid] = tk
            return st

        if ts_i < prev.obs_ts_ns:
            self.out_of_order_rejected += 1
            if self.reject_out_of_order:
                from kineticworld.runtime.pipeline.causal import CausalViolationError

                raise CausalViolationError(
                    f"out-of-order motion observation for obj_id={oid}: {ts_i} < {prev.obs_ts_ns}"
                )
            return prev.history[-1]

        dt = (ts_i - prev.obs_ts_ns) / 1e9
        if dt < 1e-5:
            # Same-timestamp update: blend cleanly without singular division
            p_new = 0.5 * prev.pos + 0.5 * p_m
            v_new = v_m if v_meas_ok else prev.vel
            w_new = w_m if w_meas_ok else prev.yaw_rate
            tk = prev.clone()
            tk.pos = p_new
            tk.R = R_m if has_yaw else prev.R
            tk.yaw_rad = yaw_m if has_yaw else prev.yaw_rad
            tk.half = 0.5 * prev.half + 0.5 * half_m
            tk.vel = v_new
            tk.yaw_rate = w_new
            tk.has_measured_vel = prev.has_measured_vel or v_meas_ok
            tk.has_measured_yaw = prev.has_measured_yaw or has_yaw
            st = self._make_state(tk, ts_i, tk.pos, tk.R, tk.vel, tk.yaw_rad, tk.state_kind)
            if tk.history:
                tk.history[-1] = st
            self._tracks[oid] = tk
            return st

        # 1. Causal kinematic prediction from prev -> ts_i
        p_pred, v_pred = _step_ctrv_pos(
            prev.pos, prev.vel, prev.yaw_rate, prev.acc, dt, apply_braking_clamp=True
        )
        yaw_pred = wrap_angle_rad(prev.yaw_rad + prev.yaw_rate * dt)

        # 2. Alpha-beta-gamma filtered correction bounded cleanly for irregular dt
        dt_eff = max(0.02, min(dt, 1.5))
        disp_v = (p_m - prev.pos) / dt_eff
        alpha = 0.72 if dt_eff <= 0.15 else 0.85
        p_filt = p_pred + alpha * (p_m - p_pred)

        if has_yaw:
            dyaw_inn = wrap_angle_rad(yaw_m - yaw_pred)
            yaw_filt = wrap_angle_rad(yaw_pred + alpha * dyaw_inn)
            dyaw_obs = wrap_angle_rad(yaw_m - prev.yaw_rad)
            w_obs = dyaw_obs / dt_eff
            if w_meas_ok:
                w_target = 0.5 * w_m + 0.5 * w_obs
            else:
                w_target = w_obs
            w_filt = 0.65 * w_target + 0.35 * prev.yaw_rate
            if abs(w_filt) < 0.03:
                w_filt = 0.0
            w_filt = float(np.clip(w_filt, -self.max_yaw_rate_rps, self.max_yaw_rate_rps))
            R_filt = R_m
        else:
            yaw_filt = yaw_pred
            w_filt = prev.yaw_rate * 0.9
            R_filt = _rotate_z_delta(prev.R, yaw_filt - prev.yaw_rad)

        if v_meas_ok:
            v_target = 0.6 * v_m + 0.4 * disp_v
            v_filt = 0.65 * v_target + 0.35 * v_pred
            vel_std = 0.20 + 0.15 * float(np.linalg.norm(v_m - disp_v))
        else:
            beta = 0.60 if prev.obs_count >= 2 else 0.85
            v_filt = v_pred + beta * (disp_v - v_pred)
            vel_std = 0.45 + 0.35 * float(np.linalg.norm(disp_v - v_pred))
        v_norm = float(np.linalg.norm(v_filt))
        if v_norm > self.max_speed_mps:
            v_filt = v_filt * (self.max_speed_mps / v_norm)

        # Acceleration supported when consecutive valid updates fall inside a coherent dynamic window
        has_acc = False
        acc_filt = np.zeros(3, dtype=np.float64)
        if prev.obs_count >= 2 and 0.03 <= dt <= 0.60:
            raw_acc = (v_filt - prev.vel) / dt
            an = float(np.linalg.norm(raw_acc))
            if an > self.max_accel_mps2:
                raw_acc = raw_acc * (self.max_accel_mps2 / an)
            acc_filt = 0.55 * raw_acc + 0.45 * prev.acc
            has_acc = True

        # Stationary detection prevents resting jitter from creeping
        anchor_disp = float(np.linalg.norm(p_filt[:2] - prev.stationary_anchor_xy))
        speed_xy = float(np.linalg.norm(v_filt[:2]))
        if (
            speed_xy < self.stationary_speed_mps
            and anchor_disp < self.stationary_disp_m
            and abs(w_filt) < 0.05
        ):
            st_kind = MotionStateKind.STATIONARY
            v_filt = np.zeros(3, dtype=np.float64)
            acc_filt = np.zeros(3, dtype=np.float64)
            w_filt = 0.0
            has_acc = False
            anchor_xy = 0.8 * prev.stationary_anchor_xy + 0.2 * p_filt[:2]
        else:
            st_kind = MotionStateKind.MEASURED
            anchor_xy = p_filt[:2].copy()

        inn_err = float(np.linalg.norm(p_m - p_pred))
        pos_std = max(0.03, min(1.5, 0.5 * prev.pos_std_m + 0.25 * inn_err + 0.02))
        yaw_std = (
            max(0.015, min(0.8, 0.6 * prev.yaw_std_rad + 0.01))
            if has_yaw
            else min(1.0, prev.yaw_std_rad + 0.05 * dt)
        )

        tk = _TrackKinematics(
            obj_id=oid,
            obs_ts_ns=ts_i,
            pos=p_filt,
            yaw_rad=yaw_filt,
            R=R_filt,
            half=0.5 * prev.half + 0.5 * half_m,
            vel=v_filt,
            yaw_rate=w_filt,
            acc=acc_filt,
            state_kind=st_kind,
            pos_std_m=pos_std,
            yaw_std_rad=yaw_std,
            vel_std_mps=min(5.0, vel_std),
            confidence=float(np.clip(0.6 * prev.confidence + 0.4 * obs_confidence, 0.1, 1.0)),
            source_mode=str(source_mode),
            has_measured_vel=v_meas_ok,
            has_measured_yaw=has_yaw,
            has_measured_acc=has_acc,
            obs_count=prev.obs_count + 1,
            stationary_anchor_xy=anchor_xy,
            history=prev.history,
        )
        st = self._make_state(tk, ts_i, tk.pos, tk.R, tk.vel, tk.yaw_rad, tk.state_kind)
        tk.history.append(st)
        self._tracks[oid] = tk
        return st

    def _make_state(
        self,
        tk: _TrackKinematics,
        ref_ts_ns: int,
        pos: np.ndarray,
        R: np.ndarray,
        vel: np.ndarray,
        yaw_rad: float,
        kind: MotionStateKind,
        pos_std_m: float | None = None,
        yaw_std_rad: float | None = None,
        conf: float | None = None,
    ) -> ObjectMotionState:
        horizon_s = max(0.0, (int(ref_ts_ns) - int(tk.obs_ts_ns)) / 1e9)
        return ObjectMotionState(
            obj_id=tk.obj_id,
            obs_ts_ns=int(tk.obs_ts_ns),
            ref_ts_ns=int(ref_ts_ns),
            pos=(float(pos[0]), float(pos[1]), float(pos[2])),
            yaw_rad=float(yaw_rad),
            R_flat=tuple(float(x) for x in R.reshape(-1)),
            half_extents=(float(tk.half[0]), float(tk.half[1]), float(tk.half[2])),
            vel=(float(vel[0]), float(vel[1]), float(vel[2])),
            yaw_rate=float(tk.yaw_rate),
            acc=(float(tk.acc[0]), float(tk.acc[1]), float(tk.acc[2])),
            state_kind=kind,
            pos_std_m=float(tk.pos_std_m if pos_std_m is None else pos_std_m),
            yaw_std_rad=float(tk.yaw_std_rad if yaw_std_rad is None else yaw_std_rad),
            vel_std_mps=float(tk.vel_std_mps),
            confidence=float(tk.confidence if conf is None else conf),
            horizon_s=horizon_s,
            source_mode=tk.source_mode,
            has_measured_vel=tk.has_measured_vel,
            has_measured_yaw=tk.has_measured_yaw,
            has_measured_acc=tk.has_measured_acc,
        )

    def predict_at(
        self,
        obj_id: int,
        query_ts_ns: int,
        max_prediction_s: float | None = None,
        allow_negative_skew_s: float = 0.05,
    ) -> ObjectMotionState | None:
        """Predict causal state at `query_ts_ns` using ONLY observations with `obs_ts_ns <= query_ts_ns`."""
        tk = self._tracks.get(int(obj_id))
        if tk is None:
            return None
        q_ns = int(query_ts_ns)
        # If querying an earlier timestamp inside recorded causal history, pick latest state <= q_ns
        if q_ns < tk.obs_ts_ns:
            dt_back = (tk.obs_ts_ns - q_ns) / 1e9
            if dt_back > allow_negative_skew_s:
                hist_before = [h for h in tk.history if h.obs_ts_ns <= q_ns]
                if not hist_before:
                    from kineticworld.runtime.pipeline.causal import CausalViolationError

                    raise CausalViolationError(
                        f"predict_at({obj_id}, {q_ns}) precedes earliest causal observation {tk.obs_ts_ns}"
                    )
                base_h = hist_before[-1]
                dt_h = (q_ns - base_h.obs_ts_ns) / 1e9
                max_p = (
                    self.max_prediction_s if max_prediction_s is None else float(max_prediction_s)
                )
                expired = dt_h > max_p
                dt_eff = min(dt_h, max_p)
                p_h, v_h = _step_ctrv_pos(
                    base_h.pos_np(),
                    base_h.vel_np(),
                    base_h.yaw_rate,
                    np.array(base_h.acc, dtype=np.float64),
                    dt_eff,
                )
                dyaw = base_h.yaw_rate * dt_eff
                R_h = _rotate_z_delta(base_h.rot_matrix(), dyaw)
                return ObjectMotionState(
                    obj_id=base_h.obj_id,
                    obs_ts_ns=base_h.obs_ts_ns,
                    ref_ts_ns=q_ns,
                    pos=(float(p_h[0]), float(p_h[1]), float(p_h[2])),
                    yaw_rad=wrap_angle_rad(base_h.yaw_rad + dyaw),
                    R_flat=tuple(float(x) for x in R_h.reshape(-1)),
                    half_extents=base_h.half_extents,
                    vel=(float(v_h[0]), float(v_h[1]), float(v_h[2])),
                    yaw_rate=base_h.yaw_rate,
                    acc=base_h.acc,
                    state_kind=(
                        MotionStateKind.EXPIRED
                        if expired
                        else (
                            MotionStateKind.STATIONARY
                            if base_h.state_kind == MotionStateKind.STATIONARY
                            else MotionStateKind.PREDICTED
                        )
                    ),
                    pos_std_m=base_h.pos_std_m + base_h.vel_std_mps * dt_h,
                    yaw_std_rad=base_h.yaw_std_rad + 0.1 * dt_h,
                    vel_std_mps=base_h.vel_std_mps,
                    confidence=base_h.confidence * math.exp(-max(0.0, dt_h - max_p)),
                    horizon_s=dt_h,
                    source_mode=base_h.source_mode,
                    has_measured_vel=base_h.has_measured_vel,
                    has_measured_yaw=base_h.has_measured_yaw,
                    has_measured_acc=base_h.has_measured_acc,
                )
            return tk.history[-1]

        dt = (q_ns - tk.obs_ts_ns) / 1e9
        if dt <= 1e-6:
            return tk.history[-1]

        max_p = self.max_prediction_s if max_prediction_s is None else float(max_prediction_s)
        expired = dt > max_p
        if expired:
            self.expired_predictions += 1
        dt_eff = min(dt, max_p) if max_p > 0.0 else dt

        if tk.state_kind == MotionStateKind.STATIONARY:
            kind = MotionStateKind.EXPIRED if expired else MotionStateKind.STATIONARY
            pos_std = tk.pos_std_m + 0.05 * dt
            yaw_std = tk.yaw_std_rad + 0.02 * dt
            conf = tk.confidence * (math.exp(-(dt - max_p)) if expired else 1.0)
            return self._make_state(
                tk, q_ns, tk.pos, tk.R, tk.vel, tk.yaw_rad, kind, pos_std, yaw_std, conf
            )

        p_new, v_new = _step_ctrv_pos(
            tk.pos, tk.vel, tk.yaw_rate, tk.acc, dt_eff, apply_braking_clamp=True
        )
        dyaw = tk.yaw_rate * dt_eff
        R_new = _rotate_z_delta(tk.R, dyaw)
        yaw_new = wrap_angle_rad(tk.yaw_rad + dyaw)
        pos_std = (
            tk.pos_std_m
            + tk.vel_std_mps * dt
            + 0.5 * (1.5 if tk.has_measured_acc else 2.5) * (dt**2)
        )
        yaw_std = tk.yaw_std_rad + 0.25 * dt
        conf = tk.confidence * math.exp(-0.5 * max(0.0, dt - 0.1))
        if expired:
            conf *= math.exp(-(dt - max_p))
        kind = MotionStateKind.EXPIRED if expired else MotionStateKind.PREDICTED
        return self._make_state(
            tk, q_ns, p_new, R_new, v_new, yaw_new, kind, pos_std, yaw_std, conf
        )

    def pose_at_for_fusion(
        self, obj_id: int, obs_ts_ns: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Causal smoothed pose `(c, R)` at exact observation time for motion-compensated fusion."""
        tk = self._tracks.get(int(obj_id))
        if tk is None:
            return None
        q_ns = int(obs_ts_ns)
        # Use causal history <= obs_ts_ns (zero future leakage)
        best = None
        for h in reversed(tk.history):
            if h.obs_ts_ns <= q_ns:
                best = h
                break
        if best is None:
            return tk.pos.astype(np.float32), tk.R.astype(np.float32)
        dt = (q_ns - best.obs_ts_ns) / 1e9
        if abs(dt) <= 1e-4:
            return best.pos_np(), best.rot_matrix()
        dt_eff = max(-0.08, min(dt, self.max_prediction_s))
        p_c, _ = _step_ctrv_pos(
            best.pos_np(), best.vel_np(), best.yaw_rate, np.array(best.acc), dt_eff
        )
        R_c = _rotate_z_delta(best.rot_matrix(), best.yaw_rate * dt_eff)
        return p_c.astype(np.float32), R_c

    def remove(self, obj_id: int) -> None:
        self._tracks.pop(int(obj_id), None)

    def latest_state(self, obj_id: int) -> ObjectMotionState | None:
        tk = self._tracks.get(int(obj_id))
        return None if (tk is None or not tk.history) else tk.history[-1]

    def history_for(self, obj_id: int) -> tuple[ObjectMotionState, ...]:
        tk = self._tracks.get(int(obj_id))
        return () if tk is None else tuple(tk.history)

    def checkpoint(self) -> dict[str, Any]:
        return {
            "tracks": {oid: tk.clone() for oid, tk in self._tracks.items()},
            "out_of_order_rejected": self.out_of_order_rejected,
            "expired_predictions": self.expired_predictions,
        }

    def restore(self, ckpt: dict[str, Any]) -> None:
        self._tracks = {oid: tk.clone() for oid, tk in ckpt["tracks"].items()}
        self.out_of_order_rejected = int(ckpt["out_of_order_rejected"])
        self.expired_predictions = int(ckpt["expired_predictions"])
