"""runtime reliability-09: Adaptive runtime & performance control with strict mode separation.

Strictly distinguishes between:
- `quality_preserving`: Fixed quality-preserving execution for lossless benchmarking.
  Never reduces geometry cadence, resolution, map scale, or neural refinement frequency.
- `realtime_adaptive`: Bounded hysteresis-controlled adaptive scheduling under sustained
  load, preserving strict causal bounds while preventing overload oscillation.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RuntimeControlMode(str, Enum):
    QUALITY_PRESERVING = "quality_preserving"
    REALTIME_ADAPTIVE = "realtime_adaptive"


class AdaptiveLevel(str, Enum):
    NORMAL = "normal"
    PRESSURE = "pressure"
    CONSERVATIVE = "conservative"


@dataclass
class AdaptiveConfig:
    mode: RuntimeControlMode = RuntimeControlMode.QUALITY_PRESERVING
    base_geometry_hz: float = 6.0
    min_geometry_hz: float = 1.5
    target_tick_ms: float = 200.0
    max_geo_lag_ms: float = 350.0
    escalate_ticks: int = 4
    recover_ticks: int = 8
    cooldown_s: float = 0.5

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "AdaptiveConfig":
        raw_mode = cfg.get("runtime_mode")
        if raw_mode is not None:
            mode = RuntimeControlMode(str(raw_mode))
        elif bool(cfg.get("adaptive_runtime", False)):
            mode = RuntimeControlMode.REALTIME_ADAPTIVE
        else:
            mode = RuntimeControlMode.QUALITY_PRESERVING
        base_hz = max(0.1, float(cfg.get("geometry_hz", 10.0)))
        lag_ms = float(
            cfg.get("max_geo_age_ms", float(cfg.get("async_geo_max_lag_s", 0.35)) * 1000.0)
        )
        return cls(
            mode=mode,
            base_geometry_hz=base_hz,
            min_geometry_hz=max(0.5, min(base_hz, float(cfg.get("adaptive_min_geometry_hz", 1.5)))),
            target_tick_ms=max(
                10.0, float(cfg.get("adaptive_target_tick_ms", 1000.0 / max(base_hz, 5.0)))
            ),
            max_geo_lag_ms=max(50.0, lag_ms),
            escalate_ticks=max(2, int(cfg.get("adaptive_escalate_ticks", 4))),
            recover_ticks=max(2, int(cfg.get("adaptive_recover_ticks", 8))),
            cooldown_s=max(0.0, float(cfg.get("adaptive_cooldown_s", 0.5))),
        )


class AdaptiveRuntimeController:
    """Thread-safe runtime reliability-09 runtime mode and hysteresis controller."""

    def __init__(self, config: AdaptiveConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._level = AdaptiveLevel.NORMAL
        self._effective_geo_hz = float(config.base_geometry_hz)
        self._escalate_streak = 0
        self._recover_streak = 0
        self._last_transition_s: float | None = None
        self.degrade_transitions = 0
        self.recover_transitions = 0
        self.transitions: list[dict[str, Any]] = []
        self._last_timeout_count = 0
        self._last_reject_count = 0

    @property
    def mode(self) -> RuntimeControlMode:
        return self.config.mode

    @property
    def effective_geometry_hz(self) -> float:
        with self._lock:
            return self._effective_geo_hz

    def allow_refine(self, tick_idx: int, has_scene: bool) -> bool:
        """Determine whether neural refinement runs this tick without lowering quality in quality_preserving."""
        if not has_scene:
            return False
        if self.config.mode == RuntimeControlMode.QUALITY_PRESERVING:
            return True
        with self._lock:
            if self._level == AdaptiveLevel.CONSERVATIVE:
                return (int(tick_idx) % 2) == 0
            return True

    def observe_tick(
        self,
        *,
        tick_ms: float | None,
        geo_age_ms: float | None,
        queue_util: float,
        timeouts: int,
        rejections: int,
        warmup_done: bool,
        now_s: float | None = None,
    ) -> float:
        """Observe one tick and return the updated effective geometry Hz with hysteresis."""
        now = time.perf_counter() if now_s is None else float(now_s)
        with self._lock:
            if self.config.mode == RuntimeControlMode.QUALITY_PRESERVING:
                # Strict quality-preserving mode never alters cadence or degrades reconstruction.
                self._level = AdaptiveLevel.NORMAL
                self._effective_geo_hz = float(self.config.base_geometry_hz)
                return self._effective_geo_hz

            if not warmup_done:
                self._escalate_streak = 0
                self._recover_streak = 0
                self._last_timeout_count = int(timeouts)
                self._last_reject_count = int(rejections)
                return self._effective_geo_hz

            new_to = int(timeouts) > self._last_timeout_count
            new_rej = int(rejections) > self._last_reject_count
            self._last_timeout_count = int(timeouts)
            self._last_reject_count = int(rejections)

            overloaded = bool(
                new_to
                or new_rej
                or queue_util >= 1.0
                or (tick_ms is not None and tick_ms > self.config.target_tick_ms * 1.25)
                or (geo_age_ms is not None and geo_age_ms > self.config.max_geo_lag_ms)
            )
            healthy = bool(
                not overloaded
                and queue_util < 0.85
                and (tick_ms is None or tick_ms <= self.config.target_tick_ms)
                and (geo_age_ms is None or geo_age_ms <= self.config.max_geo_lag_ms * 0.8)
            )

            if overloaded:
                self._escalate_streak += 1
                self._recover_streak = 0
            elif healthy:
                self._recover_streak += 1
                self._escalate_streak = 0
            else:
                self._escalate_streak = 0
                self._recover_streak = 0

            can_switch = (self._last_transition_s is None) or (
                (now - self._last_transition_s) >= self.config.cooldown_s
            )
            if can_switch and self._escalate_streak >= self.config.escalate_ticks:
                prev = self._level
                nxt = (
                    AdaptiveLevel.PRESSURE
                    if prev == AdaptiveLevel.NORMAL
                    else AdaptiveLevel.CONSERVATIVE
                )
                if nxt != prev:
                    self._apply_level(nxt, reason="overload_hysteresis", now_s=now)
                self._escalate_streak = 0
            elif can_switch and self._recover_streak >= self.config.recover_ticks:
                prev = self._level
                nxt = (
                    AdaptiveLevel.PRESSURE
                    if prev == AdaptiveLevel.CONSERVATIVE
                    else AdaptiveLevel.NORMAL
                )
                if nxt != prev:
                    self._apply_level(nxt, reason="recovery_hysteresis", now_s=now)
                self._recover_streak = 0

            return self._effective_geo_hz

    def _apply_level(self, target: AdaptiveLevel, reason: str, now_s: float) -> None:
        prev = self._level
        order = {AdaptiveLevel.NORMAL: 0, AdaptiveLevel.PRESSURE: 1, AdaptiveLevel.CONSERVATIVE: 2}
        if order[target] > order[prev]:
            self.degrade_transitions += 1
        elif order[target] < order[prev]:
            self.recover_transitions += 1
        self._level = target
        base = float(self.config.base_geometry_hz)
        lo = float(self.config.min_geometry_hz)
        if target == AdaptiveLevel.NORMAL:
            self._effective_geo_hz = base
        elif target == AdaptiveLevel.PRESSURE:
            self._effective_geo_hz = max(lo, round(base * 0.7, 3))
        else:
            self._effective_geo_hz = max(lo, round(base * 0.45, 3))
        self._last_transition_s = now_s
        if len(self.transitions) < 64:
            self.transitions.append(
                {
                    "from": prev.value,
                    "to": target.value,
                    "reason": reason,
                    "effective_geometry_hz": self._effective_geo_hz,
                }
            )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.config.mode.value,
                "level_final": self._level.value,
                "base_geometry_hz": float(self.config.base_geometry_hz),
                "effective_geometry_hz": float(self._effective_geo_hz),
                "min_geometry_hz": float(self.config.min_geometry_hz),
                "degrade_transitions": self.degrade_transitions,
                "recover_transitions": self.recover_transitions,
                "hysteresis": {
                    "escalate_ticks": self.config.escalate_ticks,
                    "recover_ticks": self.config.recover_ticks,
                    "cooldown_s": self.config.cooldown_s,
                },
                "transitions": list(self.transitions),
            }
