"""runtime-08: Real event-based runtime telemetry with distinct wall and scene-time axes."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


def _query_win_rss_mib(peak: bool = True) -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            fn = psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(pmc), pmc.cb):
            val = pmc.PeakWorkingSetSize if peak else pmc.WorkingSetSize
            return round(float(val) / (1024 * 1024), 1)
    return 0.0


def cpu_rss_current_mib() -> float:
    """Query current process working-set / RSS in MiB."""
    try:
        if sys.platform == "win32":
            return _query_win_rss_mib(peak=False)
        with open("/proc/self/statm", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return round(float(pages * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024), 1)
    except Exception:
        return 0.0


def cpu_rss_peak_mib() -> float:
    """Query true OS process peak working-set / RSS in MiB (Windows & POSIX)."""
    try:
        if sys.platform == "win32":
            return _query_win_rss_mib(peak=True)
        else:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports KiB, macOS reports bytes
            denom = 1024 * 1024 if sys.platform == "darwin" else 1024
            return round(float(ru) / denom, 1)
    except Exception:
        pass
    return 0.0


def _dist(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


@dataclass
class RuntimeTelemetry:
    """Thread-safe collector for runtime-08 rates, latencies, ages, queues, and resource peaks."""

    requested_geo_hz: float = 0.0
    policy: str = "realtime_bounded"
    start_wall_s: float = field(default_factory=time.perf_counter)
    warmup_end_wall_s: float | None = None
    steady_start_tick: int | None = None
    warmup_ms: float = 0.0

    # Counts (runtime reliability-00F strictly reconcilable across pipeline stages)
    geo_requested: int = 0
    geo_triggers: int = 0
    geo_queued: int = 0
    geo_queued_dispatched: int = 0
    geo_submitted: int = 0
    geo_started: int = 0
    geo_executed: int = 0
    geo_published: int = 0
    geo_rejected: int = 0
    geo_empty: int = 0
    geo_failed: int = 0
    geo_cancelled: int = 0
    geo_abandoned: int = 0
    geo_queue_discarded: int = 0
    render_attempted: int = 0
    render_succeeded: int = 0
    render_failed: int = 0
    rendered_frames: int = 0
    valid_rendered_frames: int = 0
    invalid_empty_frames: int = 0
    invalid_black_frames: int = 0
    sensor_ticks_received: int = 0
    dyn_obs_committed: int = 0
    newly_rendered_scene_frames: int = 0
    pose_predicted_render_frames: int = 0
    interpolated_display_frames: int = 0
    _last_rendered_scene_ver: int = 0
    timeouts: int = 0
    warmup_timeouts: int = 0
    superseded_inputs: int = 0
    queue_peak_depth: int = 0
    max_samples: int = 8192

    skip_reasons: dict[str, int] = field(default_factory=dict)

    # Bounded wall-clock latency samples (ms)
    input_latency_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    queue_delay_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    compute_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    lock_wait_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    gpu_sync_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    snapshot_build_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    publish_delay_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    e2e_latency_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    sensor_to_display_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))

    # Bounded scene-timeline ages (ms) - strictly separate from wall latencies
    frame_geo_age_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    prediction_age_ms: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    prediction_clamped_frames: int = 0

    # Per-frame wall durations (bounded)
    steady_tick_wall_s: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    valid_tick_wall_s: deque[float] = field(default_factory=lambda: deque(maxlen=8192))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark_warmup_complete(self, tick_id: int, force: bool = False) -> None:
        with self._lock:
            if force or self.warmup_end_wall_s is None:
                now = time.perf_counter()
                self.warmup_end_wall_s = now
                self.steady_start_tick = int(tick_id)
                self.warmup_ms = max(0.0, (now - self.start_wall_s) * 1e3)
                if force:
                    self.steady_tick_wall_s.clear()

    def record_request(self) -> None:
        with self._lock:
            self.geo_requested += 1

    def record_trigger(self) -> None:
        with self._lock:
            self.geo_triggers += 1

    def record_queued(self, queue_depth: int) -> None:
        with self._lock:
            self.geo_queued += 1
            if queue_depth > self.queue_peak_depth:
                self.queue_peak_depth = int(queue_depth)

    def record_queue_dispatched(self) -> None:
        with self._lock:
            self.geo_queued_dispatched += 1

    def record_queue_discarded(self, count: int = 1) -> None:
        with self._lock:
            self.geo_queue_discarded += int(count)

    def record_submit(self, queue_depth: int) -> None:
        with self._lock:
            self.geo_submitted += 1
            if queue_depth > self.queue_peak_depth:
                self.queue_peak_depth = int(queue_depth)

    def record_started(self, count: int = 1) -> None:
        with self._lock:
            self.geo_started += int(count)

    def record_queue_depth(self, depth: int) -> None:
        with self._lock:
            if depth > self.queue_peak_depth:
                self.queue_peak_depth = int(depth)

    def record_skip(self, reason: str, count: int = 1) -> None:
        with self._lock:
            self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + int(count)

    def record_superseded(self) -> None:
        with self._lock:
            self.superseded_inputs += 1
            self.skip_reasons["superseded"] = self.skip_reasons.get("superseded", 0) + 1

    def record_timeout(self, warmup: bool = False) -> None:
        with self._lock:
            self.timeouts += 1
            if warmup:
                self.warmup_timeouts += 1

    def record_failed(self) -> None:
        with self._lock:
            self.geo_failed += 1

    def record_cancelled(self, count: int = 1) -> None:
        with self._lock:
            self.geo_cancelled += int(count)

    def record_abandoned(self, count: int = 1) -> None:
        with self._lock:
            self.geo_abandoned += int(count)

    def record_executed(
        self,
        input_latency_ms: float,
        queue_delay_ms: float,
        compute_ms: float,
        lock_wait_ms: float,
        gpu_sync_ms: float,
        snapshot_build_ms: float,
        publish_delay_ms: float,
        published: bool,
        rejected: bool = False,
        empty: bool = False,
        e2e_latency_ms: float | None = None,
    ) -> None:
        with self._lock:
            self.geo_executed += 1
            if published:
                self.geo_published += 1
            elif rejected:
                self.geo_rejected += 1
            elif empty:
                self.geo_empty += 1
            self.input_latency_ms.append(float(input_latency_ms))
            self.queue_delay_ms.append(float(queue_delay_ms))
            self.compute_ms.append(float(compute_ms))
            self.lock_wait_ms.append(float(lock_wait_ms))
            self.gpu_sync_ms.append(float(gpu_sync_ms))
            self.snapshot_build_ms.append(float(snapshot_build_ms))
            self.publish_delay_ms.append(float(publish_delay_ms))
            e2e_val = (
                float(e2e_latency_ms)
                if e2e_latency_ms is not None
                else float(
                    input_latency_ms + queue_delay_ms + compute_ms + lock_wait_ms + publish_delay_ms
                )
            )
            self.e2e_latency_ms.append(e2e_val)

    def record_sensor_tick(self) -> None:
        with self._lock:
            self.sensor_ticks_received += 1

    def record_dyn_obs(self, count: int = 1) -> None:
        with self._lock:
            self.dyn_obs_committed += int(count)

    def record_render_attempt(self) -> None:
        with self._lock:
            self.render_attempted += 1

    def record_render_failure(self) -> None:
        with self._lock:
            self.render_failed += 1

    def record_frame(
        self,
        geo_age_ms: float | None,
        prediction_age_ms: float,
        clamped: bool,
        tick_dt_s: float | None,
        succeeded: bool = True,
        frame_valid: bool | None = None,
        empty_scene: bool = False,
        black_frame: bool = False,
        scene_version: int | None = None,
        used_interp: bool = False,
        sensor_to_display_ms: float | None = None,
    ) -> None:
        with self._lock:
            is_valid = (
                bool(succeeded and (not empty_scene) and (not black_frame))
                if frame_valid is None
                else bool(frame_valid and succeeded)
            )
            if succeeded:
                self.render_succeeded += 1
                self.rendered_frames = self.render_succeeded
                if self.render_attempted < self.render_succeeded + self.render_failed:
                    self.render_attempted = self.render_succeeded + self.render_failed
                if is_valid:
                    self.valid_rendered_frames += 1
                    if tick_dt_s is not None and tick_dt_s > 0:
                        self.valid_tick_wall_s.append(float(tick_dt_s))
                else:
                    if empty_scene:
                        self.invalid_empty_frames += 1
                    if black_frame:
                        self.invalid_black_frames += 1
                if used_interp:
                    self.interpolated_display_frames += 1
                if scene_version is not None and int(scene_version) > self._last_rendered_scene_ver:
                    self._last_rendered_scene_ver = int(scene_version)
                    self.newly_rendered_scene_frames += 1
                elif is_valid:
                    self.pose_predicted_render_frames += 1
            if sensor_to_display_ms is not None:
                self.sensor_to_display_ms.append(float(sensor_to_display_ms))
            if geo_age_ms is not None:
                self.frame_geo_age_ms.append(float(geo_age_ms))
            self.prediction_age_ms.append(float(prediction_age_ms))
            if clamped:
                self.prediction_clamped_frames += 1
            if self.warmup_end_wall_s is not None and tick_dt_s is not None and tick_dt_s > 0:
                self.steady_tick_wall_s.append(float(tick_dt_s))

    def snapshot_dict(
        self,
        dev: torch.device,
        tick_wall: list[float],
        version_stats: dict[str, Any],
        lifecycle_stats: dict[str, Any],
        prof: Any = None,
        adaptive_stats: dict[str, Any] | None = None,
        memory_pools: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.perf_counter()
        elapsed_s = max(now - self.start_wall_s, 1e-6)
        steady_elapsed_s = (
            max(now - self.warmup_end_wall_s, 1e-6)
            if self.warmup_end_wall_s is not None
            else elapsed_s
        )
        loop_elapsed_s = max(float(sum(tick_wall)), 1e-6) if tick_wall else elapsed_s
        with self._lock:
            achieved_fps = (
                float(1.0 / np.mean(tick_wall)) if tick_wall else (self.rendered_frames / elapsed_s)
            )
            steady_fps = (
                float(1.0 / np.mean(self.steady_tick_wall_s))
                if self.steady_tick_wall_s
                else achieved_fps
            )
            if self.valid_rendered_frames <= 0:
                valid_fps = 0.0
            elif self.valid_tick_wall_s:
                valid_fps = float(1.0 / np.mean(self.valid_tick_wall_s))
            else:
                valid_fps = float(self.valid_rendered_frames / elapsed_s)
            cuda_mem = None
            if dev.type == "cuda" and torch.cuda.is_available():
                mib = 1024 * 1024
                cuda_mem = {
                    "allocated": round(float(torch.cuda.max_memory_allocated(dev) / mib), 1),
                    "reserved": round(float(torch.cuda.max_memory_reserved(dev) / mib), 1),
                }
            data: dict[str, Any] = {
                "policy": self.policy,
                "elapsed_wall_s": round(elapsed_s, 3),
                "warmup_ms": round(self.warmup_ms, 2),
                "steady_state_elapsed_s": round(steady_elapsed_s, 3),
                "rates_hz": {
                    "requested_geometry_hz": round(self.requested_geo_hz, 3),
                    "submitted_geometry_hz": round(self.geo_submitted / elapsed_s, 3),
                    "executed_geometry_hz": round(self.geo_executed / elapsed_s, 3),
                    "published_geometry_hz": round(self.geo_published / elapsed_s, 3),
                    "achieved_render_fps": round(achieved_fps, 3),
                    "steady_state_render_fps": round(steady_fps, 3),
                    "valid_rendered_fps": round(valid_fps, 3),
                    "sensor_input_hz": round(
                        (self.sensor_ticks_received or self.rendered_frames) / loop_elapsed_s, 3
                    ),
                    "geo_update_hz": round(self.geo_published / elapsed_s, 3),
                    "dyn_obs_hz": round(self.dyn_obs_committed / elapsed_s, 3),
                    "newly_rendered_scene_fps": round(
                        self.newly_rendered_scene_frames / loop_elapsed_s, 3
                    ),
                    "pose_predicted_render_fps": round(
                        self.pose_predicted_render_frames / loop_elapsed_s, 3
                    ),
                    "interpolated_display_fps": round(
                        self.interpolated_display_frames / loop_elapsed_s, 3
                    ),
                    "display_fps": round(achieved_fps, 3),
                    "e2e_throughput_hz": round(achieved_fps, 3),
                },
                "counts": {
                    "render_attempted": self.render_attempted,
                    "render_succeeded": self.render_succeeded,
                    "render_failed": self.render_failed,
                    "rendered_frames": self.rendered_frames,
                    "valid_rendered_frames": self.valid_rendered_frames,
                    "invalid_empty_frames": self.invalid_empty_frames,
                    "invalid_black_frames": self.invalid_black_frames,
                    "newly_rendered_scene_frames": self.newly_rendered_scene_frames,
                    "pose_predicted_render_frames": self.pose_predicted_render_frames,
                    "interpolated_display_frames": self.interpolated_display_frames,
                    "geo_requested": self.geo_requested,
                    "geo_triggers": self.geo_triggers,
                    "geo_queued": self.geo_queued,
                    "geo_queued_dispatched": self.geo_queued_dispatched,
                    "geo_queue_discarded": self.geo_queue_discarded,
                    "geo_submitted": self.geo_submitted,
                    "geo_started": self.geo_started,
                    "geo_executed": self.geo_executed,
                    "geo_published": self.geo_published,
                    "geo_rejected": self.geo_rejected,
                    "geo_empty": self.geo_empty,
                    "geo_failed": self.geo_failed,
                    "geo_cancelled": self.geo_cancelled,
                    "geo_abandoned": self.geo_abandoned,
                    "geo_in_flight": max(
                        0,
                        self.geo_submitted
                        - (
                            self.geo_executed
                            + self.geo_failed
                            + self.geo_cancelled
                            + self.geo_abandoned
                        ),
                    ),
                    "timeouts": self.timeouts,
                    "warmup_timeouts": self.warmup_timeouts,
                    "superseded_inputs": self.superseded_inputs,
                    "stale_rejections": int(version_stats.get("stale_rejected", 0)),
                    "out_of_order_rejections": int(version_stats.get("out_of_order_rejected", 0)),
                    "duplicate_rejections": int(version_stats.get("duplicate_rejected", 0)),
                    "validation_rejections": int(version_stats.get("validation_rejected", 0)),
                    "budget_rejections": int(version_stats.get("budget_rejected", 0)),
                    "causal_rejections": int(version_stats.get("causal_rejected", 0)),
                    "retired_rejections": int(version_stats.get("retired_rejected", 0)),
                    "queue_peak_depth": self.queue_peak_depth,
                    "prediction_clamped_frames": self.prediction_clamped_frames,
                    "conservation_ok": bool(
                        (
                            self.geo_executed
                            + self.geo_failed
                            + self.geo_cancelled
                            + self.geo_abandoned
                        )
                        <= self.geo_submitted
                        and self.geo_executed
                        == (self.geo_published + self.geo_rejected + self.geo_empty)
                        and self.render_attempted == (self.render_succeeded + self.render_failed)
                    ),
                },
                "skip_reasons": dict(self.skip_reasons),
                "wall_latency_ms": {
                    "input_latency": _dist(self.input_latency_ms),
                    "queue_delay": _dist(self.queue_delay_ms),
                    "compute": _dist(self.compute_ms),
                    "lock_wait": _dist(self.lock_wait_ms),
                    "gpu_sync": _dist(self.gpu_sync_ms),
                    "snapshot_build": _dist(self.snapshot_build_ms),
                    "publish_delay": _dist(self.publish_delay_ms),
                    "end_to_end": _dist(self.e2e_latency_ms),
                    "sensor_to_display": _dist(self.sensor_to_display_ms),
                },
                "scene_timeline_ms": {
                    "geo_age": _dist(self.frame_geo_age_ms),
                    "prediction_age": _dist(self.prediction_age_ms),
                    "scene_age_ms": _dist(self.frame_geo_age_ms)["p50"],
                    "prediction_age_ms": _dist(self.prediction_age_ms)["p50"],
                    "sensor_to_display_ms": _dist(self.sensor_to_display_ms)["p50"],
                },
                "versioning": dict(version_stats),
                "lifecycle": dict(lifecycle_stats),
                "resources": {
                    "cpu_rss_current_mib": cpu_rss_current_mib(),
                    "cpu_rss_peak_mib": cpu_rss_peak_mib(),
                    "cuda_memory_mib": cuda_mem,
                    "memory_pools_mib": dict(memory_pools) if memory_pools is not None else {},
                },
            }
            if prof is not None and hasattr(prof, "steady_state_summary"):
                data["steady_state_stages_ms"] = prof.steady_state_summary()
            if adaptive_stats is not None:
                data["runtime_control"] = dict(adaptive_stats)
            return data
