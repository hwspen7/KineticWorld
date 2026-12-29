"""runtime-05 & runtime-06: Deadline-aware geometry scheduler with bounded backpressure & flow control."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import inspect
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

from reality_view.runtime.pipeline.causal import CausalEnforcer, CausalInputSnapshot
from reality_view.runtime.pipeline.lifecycle import (
    FaultCategory,
    RuntimeLifecycle,
    RuntimeState,
    classify_exception,
)
from reality_view.runtime.pipeline.telemetry import RuntimeTelemetry
from reality_view.runtime.pipeline.versioning import SceneVersionManager


class SchedulerPolicy(str, Enum):
    OFFLINE_DETERMINISTIC = "offline_deterministic"
    REALTIME_BOUNDED = "realtime_bounded"


@dataclass(frozen=True)
class SchedulerConfig:
    policy: SchedulerPolicy
    geometry_hz: float
    max_queue_size: int = 1
    max_in_flight: int = 1
    geo_budget_ms: float = 0.0
    queue_budget_ms: float = 0.0
    e2e_budget_ms: float = 0.0
    warmup_budget_ms: float = 0.0
    max_geo_age_ms: float = 350.0
    max_extrapolation_s: float = 0.5
    overload_threshold: int = 3
    shutdown_wait_s: float = 25.0
    wait_warmup_sync: bool = False
    requested_max_in_flight: int = 1

    def __post_init__(self) -> None:
        # runtime reliability-00A: Shared StreamingGaussianMap / SceneAddons support strictly single-writer
        # transactions; clamp max_in_flight=1 to prohibit unsafe concurrent mutations.
        req = max(1, int(self.max_in_flight))
        object.__setattr__(self, "requested_max_in_flight", req)
        if req > 1:
            object.__setattr__(self, "max_in_flight", 1)

    @classmethod
    def from_cfg(cls, cfg: dict) -> "SchedulerConfig":
        sync_geo = bool(cfg.get("sync_geometry", False))
        pol_raw = cfg.get("scheduler_policy")
        if pol_raw:
            policy = SchedulerPolicy(pol_raw)
        else:
            policy = (
                SchedulerPolicy.OFFLINE_DETERMINISTIC
                if sync_geo
                else SchedulerPolicy.REALTIME_BOUNDED
            )
        max_lag_s = float(cfg.get("async_geo_max_lag_s", 0.35))
        max_age_ms = float(cfg.get("max_geo_age_ms", max_lag_s * 1000.0))
        req_inflight = max(1, int(cfg.get("geo_max_in_flight", 1)))
        return cls(
            policy=policy,
            geometry_hz=float(cfg.get("geometry_hz", 10.0)),
            max_queue_size=max(1, int(cfg.get("geo_queue_size", 1))),
            max_in_flight=req_inflight,
            geo_budget_ms=max(0.0, float(cfg.get("geo_budget_ms", 0.0))),
            queue_budget_ms=max(
                0.0, float(cfg.get("geo_queue_budget_ms", cfg.get("queue_budget_ms", 0.0)))
            ),
            e2e_budget_ms=max(
                0.0, float(cfg.get("geo_e2e_budget_ms", cfg.get("e2e_budget_ms", 0.0)))
            ),
            warmup_budget_ms=max(
                0.0, float(cfg.get("geo_warmup_budget_ms", cfg.get("warmup_budget_ms", 0.0)))
            ),
            max_geo_age_ms=max(0.0, max_age_ms),
            max_extrapolation_s=max(0.0, float(cfg.get("max_extrapolation_s", 0.5))),
            overload_threshold=max(1, int(cfg.get("overload_skip_threshold", 3))),
            shutdown_wait_s=max(0.5, float(cfg.get("geo_shutdown_wait_s", 25.0))),
            wait_warmup_sync=bool(cfg.get("wait_warmup_sync", not cfg.get("realtime", True))),
            requested_max_in_flight=req_inflight,
        )


@dataclass
class _InFlightTask:
    input_snapshot: CausalInputSnapshot
    future: Any
    submit_wall_s: float
    finish_wall_s: float = 0.0
    stale_marked: bool = False
    timed_out_marked: bool = False
    timeout_warmup: bool = False
    abandoned_marked: bool = False


class DeadlineGeometryScheduler:
    """Bounded-queue, deadline-aware geometry task coordinator for sync & async runtime."""

    def __init__(
        self,
        config: SchedulerConfig,
        worker: Any,
        geo_updater: Any,
        version_mgr: SceneVersionManager,
        lifecycle: RuntimeLifecycle,
        telemetry: RuntimeTelemetry,
        prof: Any = None,
        enforcer: CausalEnforcer | None = None,
    ) -> None:
        self.config = config
        self.worker = worker
        self.geo_updater = geo_updater
        self.version_mgr = version_mgr
        self.lifecycle = lifecycle
        self.telemetry = telemetry
        self.prof = prof
        self.enforcer = enforcer or CausalEnforcer(max_extrapolation_s=config.max_extrapolation_s)

        self._lock = threading.Lock()
        self._in_flight: list[_InFlightTask] = []
        self._queued: deque[CausalInputSnapshot] = deque()
        self._last_trigger_t: float = -1e9
        self._last_submitted_input_version: int = 0
        self._last_skip_t: float = -1e9
        self._consecutive_skips: int = 0
        self._overloaded: bool = False
        self._effective_geo_hz: float | None = None
        self.shutdown_timed_out: bool = False
        self.unjoined_tasks: list[_InFlightTask] = []
        try:
            self._supports_deferred = (
                "deferred_commit" in inspect.signature(self.geo_updater.run).parameters
            )
        except (TypeError, ValueError):
            self._supports_deferred = False

    def _has_active_writer(self) -> bool:
        if len(self._in_flight) >= self.config.max_in_flight:
            return True
        has_open = getattr(self.geo_updater, "has_open_txn", None)
        return bool(callable(has_open) and has_open())

    def set_effective_geometry_hz(self, hz: float) -> None:
        with self._lock:
            self._effective_geo_hz = max(0.1, float(hz))

    def _geo_interval(self) -> float:
        hz = (
            self._effective_geo_hz
            if self._effective_geo_hz is not None
            else self.config.geometry_hz
        )
        return 1.0 / max(hz, 1e-6)

    def _queue_depth(self) -> int:
        return len(self._in_flight) + len(self._queued)

    def _push_queued(self, snap: CausalInputSnapshot) -> None:
        cap = max(1, int(self.config.max_queue_size))
        if self._queued and snap.input_version <= self._queued[-1].input_version:
            self.telemetry.record_skip("duplicate_input")
            return
        while len(self._queued) >= cap:
            self._queued.popleft()
            self.telemetry.record_superseded()
            self.telemetry.record_queue_discarded(1)
        if getattr(snap, "causal_view", None) is not None:
            snap.causal_view.freeze_inputs(freeze_lidar=True)
        self._queued.append(snap)
        self.telemetry.record_queued(self._queue_depth())

    def _record_skip_throttled(self, t_s: float, reason: str) -> bool:
        iv = self._geo_interval()
        if (t_s - self._last_skip_t) < iv - 1e-6:
            return False
        self._last_skip_t = float(t_s)
        self.telemetry.record_skip(reason)
        self._consecutive_skips += 1
        if self._consecutive_skips >= self.config.overload_threshold and not self._overloaded:
            self._overloaded = True
            self.lifecycle.enter_degraded("scheduler_overloaded")
        return True

    def _finalize_candidate_txn(
        self, cand: Any, accepted: bool, input_version: int | None = None
    ) -> None:
        if input_version is None and cand is not None:
            iv = int(getattr(cand, "input_version", 0) or 0)
            input_version = iv if iv > 0 else None
        if input_version is not None and hasattr(self.geo_updater, "finalize_txn_for_input"):
            try:
                self.geo_updater.finalize_txn_for_input(input_version, accepted=accepted)
                return
            except Exception as exc:  # noqa: BLE001
                self.lifecycle.supervisor.record_fault(
                    FaultCategory.MAP_ERROR,
                    f"txn finalize error: {exc}",
                    dev=getattr(self.geo_updater, "dev", None),
                )
                return
        txn = getattr(cand, "txn", None)
        if txn is not None and hasattr(self.geo_updater, "finalize_txn"):
            try:
                self.geo_updater.finalize_txn(txn, accepted=accepted)
            except Exception as exc:  # noqa: BLE001
                self.lifecycle.supervisor.record_fault(
                    FaultCategory.MAP_ERROR,
                    f"txn finalize error: {exc}",
                    dev=getattr(self.geo_updater, "dev", None),
                )

    def _pre_commit_callback(self, input_version: int):
        fin = getattr(self.geo_updater, "finalize_txn_for_input", None)
        if not callable(fin) or input_version <= 0:
            return None

        def _commit() -> None:
            fin(input_version, accepted=True)

        return _commit

    def _consume_future(
        self,
        task: _InFlightTask,
        render_tick_ns: int,
        now_wall_s: float,
        wait: bool = False,
        wait_timeout_s: float | None = None,
    ) -> None:
        if not wait and not task.future.done():
            return
        try:
            res = task.future.result(timeout=wait_timeout_s if wait else None)
        except TimeoutError as exc:
            if wait and wait_timeout_s is not None and not task.future.done():
                is_warm_drain = self.version_mgr.read_latest().scene_version == 0
                if not task.timed_out_marked:
                    task.timed_out_marked = True
                    task.timeout_warmup = is_warm_drain
                    self.telemetry.record_timeout(warmup=is_warm_drain)
                if not task.abandoned_marked:
                    task.abandoned_marked = True
                    self.telemetry.record_abandoned(1)
                self.shutdown_timed_out = True
                self.unjoined_tasks.append(task)
                ok = self.lifecycle.supervisor.record_fault(
                    FaultCategory.TIMEOUT,
                    f"worker drain timeout ({exc})",
                    tick_id=task.input_snapshot.tick_id,
                    dev=getattr(self.geo_updater, "dev", None),
                )
                if ok:
                    self.lifecycle.enter_degraded("worker_timeout")
                else:
                    self.lifecycle.fail("worker drain timeout exceeded")
                return
            self.telemetry.record_failed()
            self._finalize_candidate_txn(
                None, accepted=False, input_version=task.input_snapshot.input_version
            )
            is_warm_to = self.version_mgr.read_latest().scene_version == 0
            if not task.timed_out_marked:
                task.timed_out_marked = True
                task.timeout_warmup = is_warm_to
                self.telemetry.record_timeout(warmup=is_warm_to)
            ok = self.lifecycle.supervisor.record_fault(
                FaultCategory.TIMEOUT,
                str(exc),
                tick_id=task.input_snapshot.tick_id,
                dev=getattr(self.geo_updater, "dev", None),
            )
            if ok:
                self.lifecycle.enter_degraded(FaultCategory.TIMEOUT.value)
            else:
                self.lifecycle.fail(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self.telemetry.record_failed()
            self._finalize_candidate_txn(
                None, accepted=False, input_version=task.input_snapshot.input_version
            )
            cat = classify_exception(exc)
            ok = self.lifecycle.supervisor.record_fault(
                cat,
                str(exc),
                tick_id=task.input_snapshot.tick_id,
                dev=getattr(self.geo_updater, "dev", None),
            )
            if ok:
                self.lifecycle.enter_degraded(cat.value)
            else:
                self.lifecycle.fail(str(exc))
            return

        actual_done_wall_s = task.finish_wall_s if task.finish_wall_s > 0.0 else time.perf_counter()

        if res is None:
            self._finalize_candidate_txn(
                None, accepted=False, input_version=task.input_snapshot.input_version
            )
            self.telemetry.record_executed(
                input_latency_ms=max(
                    0.0, (task.submit_wall_s - task.input_snapshot.created_wall_s) * 1e3
                ),
                queue_delay_ms=0.0,
                compute_ms=0.0,
                lock_wait_ms=0.0,
                gpu_sync_ms=0.0,
                snapshot_build_ms=0.0,
                publish_delay_ms=0.0,
                published=False,
                rejected=False,
                empty=True,
                e2e_latency_ms=max(
                    0.0, (actual_done_wall_s - task.input_snapshot.created_wall_s) * 1e3
                ),
            )
            return

        # Support both rich WorkerReport and legacy 5-tuple results
        if hasattr(res, "scene_snapshot"):
            cand = res.scene_snapshot
            compute_ms = float(res.compute_ms)
            start_wall_s = float(res.start_wall_s)
            finish_wall_s = float(res.finish_wall_s) or actual_done_wall_s
            lock_wait_ms = float(res.lock_wait_ms)
            gpu_sync_ms = float(res.gpu_sync_ms)
            snap_build_ms = float(res.snapshot_build_ms)
        else:
            snap, gc, t_ref, tex, geo_ms = res
            compute_ms = float(geo_ms)
            if snap is not None and hasattr(snap, "map_snap"):
                cand = snap
                start_wall_s = float(
                    getattr(cand, "worker_start_wall_s", 0.0) or task.submit_wall_s
                )
                finish_wall_s = float(
                    getattr(cand, "worker_finish_wall_s", 0.0) or actual_done_wall_s
                )
                lock_wait_ms = float(getattr(cand, "lock_wait_ms", 0.0))
                gpu_sync_ms = float(getattr(cand, "gpu_sync_ms", 0.0))
                snap_build_ms = float(getattr(cand, "build_ms", 0.0))
            else:
                start_wall_s = task.submit_wall_s
                finish_wall_s = actual_done_wall_s
                lock_wait_ms = 0.0
                gpu_sync_ms = 0.0
                snap_build_ms = 0.0
                cand = None
                if snap is not None:
                    from reality_view.runtime.pipeline.snapshot import SceneSnapshot

                    t_ref_ns = (
                        task.input_snapshot.tick_ts_ns
                        if t_ref is None
                        else int(round(float(t_ref) * 1e9))
                    )
                    cand = SceneSnapshot(
                        scene_version=0,
                        input_version=task.input_snapshot.input_version,
                        tick_id=task.input_snapshot.tick_id,
                        t_ref_ns=t_ref_ns,
                        t_ref=float(t_ref or task.input_snapshot.t_sec),
                        source_name="legacy_tuple",
                        map_snap=snap,
                        ground_rgb=gc,
                        tex_views=tex,
                        compute_ms=compute_ms,
                    )

        if cand is None:
            self._finalize_candidate_txn(
                None, accepted=False, input_version=task.input_snapshot.input_version
            )
            self.telemetry.record_executed(
                input_latency_ms=max(
                    0.0, (task.submit_wall_s - task.input_snapshot.created_wall_s) * 1e3
                ),
                queue_delay_ms=max(0.0, (start_wall_s - task.submit_wall_s) * 1e3),
                compute_ms=compute_ms,
                lock_wait_ms=lock_wait_ms,
                gpu_sync_ms=gpu_sync_ms,
                snapshot_build_ms=snap_build_ms,
                publish_delay_ms=0.0,
                published=False,
                rejected=False,
                empty=True,
                e2e_latency_ms=max(
                    0.0, (actual_done_wall_s - task.input_snapshot.created_wall_s) * 1e3
                ),
            )
            return

        cur_ver = self.version_mgr.read_latest().scene_version
        is_warmup = cur_ver == 0
        # runtime reliability-00C: Evaluate deadlines against true monotonic completion time independent of poll cadence.
        queue_delay_ms = max(0.0, (start_wall_s - task.submit_wall_s) * 1e3)
        wall_exec_ms = max(compute_ms, (finish_wall_s - start_wall_s) * 1e3)
        pre_pub_e2e_ms = max(0.0, (finish_wall_s - task.input_snapshot.created_wall_s) * 1e3)

        budget_ms_limit: float | None = None
        over_budget = False
        if is_warmup:
            if self.config.warmup_budget_ms > 0.0:
                budget_ms_limit = self.config.warmup_budget_ms
                if wall_exec_ms > self.config.warmup_budget_ms or task.timed_out_marked:
                    over_budget = True
        else:
            if self.config.geo_budget_ms > 0.0:
                budget_ms_limit = self.config.geo_budget_ms
                if wall_exec_ms > self.config.geo_budget_ms or task.timed_out_marked:
                    over_budget = True
            if self.config.queue_budget_ms > 0.0 and queue_delay_ms > self.config.queue_budget_ms:
                over_budget = True
                budget_ms_limit = budget_ms_limit or compute_ms or 1.0
            if self.config.e2e_budget_ms > 0.0 and pre_pub_e2e_ms > self.config.e2e_budget_ms:
                over_budget = True
                budget_ms_limit = budget_ms_limit or compute_ms or 1.0

        if over_budget:
            if budget_ms_limit is None or budget_ms_limit <= 0.0:
                budget_ms_limit = max(0.1, compute_ms)
            forced_ms = max(wall_exec_ms, budget_ms_limit + 1e-3, getattr(cand, "compute_ms", 0.0))
            if forced_ms != getattr(cand, "compute_ms", 0.0):
                cand = dataclasses.replace(cand, compute_ms=forced_ms)
            if not task.timed_out_marked:
                task.timed_out_marked = True
                task.timeout_warmup = is_warmup
                self.telemetry.record_timeout(warmup=is_warmup)

        max_age = (
            None
            if (self.config.policy == SchedulerPolicy.OFFLINE_DETERMINISTIC or is_warmup)
            else self.config.max_geo_age_ms
        )

        pub_start = time.perf_counter()
        decision = self.version_mgr.try_publish(
            cand,
            render_tick_ns=render_tick_ns,
            max_age_ms=max_age,
            budget_ms=budget_ms_limit,
            max_horizon_ns=task.input_snapshot.horizon_ns,
            pre_commit_fn=self._pre_commit_callback(task.input_snapshot.input_version),
        )
        if not decision.accepted:
            self._finalize_candidate_txn(
                cand, accepted=False, input_version=task.input_snapshot.input_version
            )

        now_pub = time.perf_counter()
        pub_delay_ms = (
            (now_pub - finish_wall_s) * 1e3 if finish_wall_s > 0 else (now_pub - pub_start) * 1e3
        )
        input_lat_ms = max(0.0, (task.submit_wall_s - task.input_snapshot.created_wall_s) * 1e3)
        e2e_ms = max(0.0, (now_pub - task.input_snapshot.created_wall_s) * 1e3)

        self.telemetry.record_executed(
            input_latency_ms=input_lat_ms,
            queue_delay_ms=queue_delay_ms,
            compute_ms=compute_ms,
            lock_wait_ms=lock_wait_ms,
            gpu_sync_ms=gpu_sync_ms,
            snapshot_build_ms=snap_build_ms,
            publish_delay_ms=max(0.0, pub_delay_ms),
            published=decision.accepted,
            rejected=not decision.accepted,
            empty=False,
            e2e_latency_ms=e2e_ms,
        )
        if self.prof is not None:
            self.prof.add("geometry", compute_ms)

        if decision.accepted:
            self._consecutive_skips = 0
            self._overloaded = False
            if (
                getattr(cand, "dynamic_scene", None) is not None
                and len(getattr(cand.dynamic_scene, "objects", ())) > 0
            ):
                self.telemetry.record_dyn_obs(1)
            elif getattr(cand, "boxes", None) is not None and len(cand.boxes) > 0:
                self.telemetry.record_dyn_obs(1)
            self.telemetry.mark_warmup_complete(task.input_snapshot.tick_id)
            if self.prof is not None and hasattr(self.prof, "mark_warmup_end"):
                self.prof.mark_warmup_end()
            if (
                self.config.policy == SchedulerPolicy.REALTIME_BOUNDED
                and self.config.max_geo_age_ms > 0.0
                and decision.age_ms is not None
                and decision.age_ms > self.config.max_geo_age_ms
            ):
                self.lifecycle.enter_degraded("warmup_geometry_aged")
            else:
                self.lifecycle.enter_running("fresh_scene_published")
        else:
            if decision.reason == "budget_exceeded":
                if not task.timed_out_marked:
                    task.timed_out_marked = True
                    task.timeout_warmup = is_warmup
                    self.telemetry.record_timeout(warmup=is_warmup)
                self._consecutive_skips += 1
                self.lifecycle.enter_degraded("budget_exceeded")
            elif decision.reason == "stale_age":
                self._consecutive_skips += 1
                self.lifecycle.enter_degraded("stale_geometry")
            elif decision.reason == "retired_pool_full":
                self._consecutive_skips += 1
                self.lifecycle.enter_degraded("retired_pool_full")
            elif decision.reason in ("validation_failed", "causal_violation", "commit_failed"):
                cat = (
                    FaultCategory.CAUSAL_VIOLATION
                    if decision.reason == "causal_violation"
                    else (
                        FaultCategory.MAP_ERROR
                        if decision.reason == "commit_failed"
                        else FaultCategory.VALIDATION_ERROR
                    )
                )
                ok = self.lifecycle.supervisor.record_fault(
                    cat,
                    "; ".join(decision.errors) or f"snapshot {decision.reason}",
                    tick_id=task.input_snapshot.tick_id,
                    dev=getattr(self.geo_updater, "dev", None),
                )
                if ok:
                    self.lifecycle.enter_degraded(decision.reason)
                else:
                    self.lifecycle.fail(f"repeated snapshot {decision.reason}")

    def _run_tracked(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        self.telemetry.record_started(1)
        return fn(*args, **kwargs)

    def _submit_snapshot(self, snap: CausalInputSnapshot, now_wall_s: float) -> None:
        if self._has_active_writer():
            self.telemetry.record_skip("writer_busy")
            return
        self.enforcer.validate_input(snap)
        if snap.input_version <= self._last_submitted_input_version:
            self.telemetry.record_skip("duplicate_input")
            return
        if getattr(snap, "causal_view", None) is not None:
            snap.causal_view.freeze_inputs(freeze_lidar=True)
        self._last_submitted_input_version = snap.input_version
        self._last_trigger_t = snap.t_sec
        if self._supports_deferred:
            fut = self.worker.submit(
                self._run_tracked, self.geo_updater.run, snap, deferred_commit=True
            )
        else:
            fut = self.worker.submit(self._run_tracked, self.geo_updater.run, snap)
        task = _InFlightTask(input_snapshot=snap, future=fut, submit_wall_s=now_wall_s)
        if hasattr(fut, "add_done_callback"):
            fut.add_done_callback(
                lambda _f, t=task: setattr(t, "finish_wall_s", time.perf_counter())
            )
        self._in_flight.append(task)
        self.telemetry.record_submit(self._queue_depth())

    def step(self, input_snapshot: CausalInputSnapshot, render_tick_ns: int | None = None) -> None:
        """Advance scheduler by one tick, polling completion and enforcing bounded flow control."""
        t_tick_ns = int(input_snapshot.tick_ts_ns if render_tick_ns is None else render_tick_ns)
        t_s = input_snapshot.t_sec
        now_wall = time.perf_counter()

        # 1. Poll any in-flight tasks and retire/commit finished ones
        still_running: list[_InFlightTask] = []
        for task in self._in_flight:
            if task.future.done():
                self._consume_future(task, t_tick_ns, now_wall, wait=False)
            else:
                elapsed_ms = (now_wall - task.submit_wall_s) * 1e3
                cur_v = self.version_mgr.read_latest().scene_version
                active_budget_ms = (
                    self.config.warmup_budget_ms if cur_v == 0 else self.config.geo_budget_ms
                )
                if (
                    active_budget_ms > 0.0
                    and elapsed_ms > active_budget_ms
                    and not task.timed_out_marked
                ):
                    task.timed_out_marked = True
                    task.timeout_warmup = cur_v == 0
                    self.telemetry.record_timeout(warmup=(cur_v == 0))
                    self.lifecycle.enter_degraded(
                        "warmup_timeout" if cur_v == 0 else "task_timeout"
                    )
                scene_lag_ms = (t_tick_ns - task.input_snapshot.tick_ts_ns) / 1e6
                if (
                    self.config.policy == SchedulerPolicy.REALTIME_BOUNDED
                    and self.config.max_geo_age_ms > 0.0
                    and scene_lag_ms > self.config.max_geo_age_ms
                    and not task.stale_marked
                ):
                    task.stale_marked = True
                    self.lifecycle.enter_degraded("geometry_lag_exceeded")
                still_running.append(task)
        self._in_flight = still_running

        if not self.lifecycle.can_accept_work():
            self.telemetry.record_skip("stopping")
            return

        # 2. If a queued latest-wins input exists and capacity just freed up, dispatch it or swap if current tick also due
        due = (self._last_trigger_t < -1e8) or (
            t_s - self._last_trigger_t >= self._geo_interval() - 1e-4
        )
        if due:
            self.telemetry.record_request()

        if self.config.policy == SchedulerPolicy.OFFLINE_DETERMINISTIC:
            if due:
                self.telemetry.record_trigger()
                for task in list(self._in_flight):
                    self._consume_future(task, t_tick_ns, time.perf_counter(), wait=True)
                self._in_flight.clear()
                if not self.lifecycle.can_accept_work():
                    return
                self._submit_snapshot(input_snapshot, time.perf_counter())
                for task in list(self._in_flight):
                    self._consume_future(task, t_tick_ns, time.perf_counter(), wait=True)
                self._in_flight.clear()
            return

        # REALTIME_BOUNDED policy (single-writer guarded)
        if due:
            self.telemetry.record_trigger()
            if not self._has_active_writer():
                chosen = input_snapshot
                if self._queued:
                    newest_q = self._queued[-1]
                    if newest_q.input_version > chosen.input_version:
                        chosen = newest_q
                        self._queued.pop()
                        self.telemetry.record_queue_dispatched()
                    else:
                        while len(self._queued) > 0:
                            self._queued.popleft()
                            self.telemetry.record_superseded()
                            self.telemetry.record_queue_discarded(1)
                self._submit_snapshot(chosen, now_wall)
                # In non-realtime warmup before the very first geometry scene has committed,
                # complete the cold-start model warmup synchronously so short clips do not burn
                # past all ticks rendering empty black frames before steady-state async begins.
                if (
                    self.config.wait_warmup_sync
                    and self.version_mgr.read_latest().scene_version == 0
                    and self._in_flight
                ):
                    for task in list(self._in_flight):
                        w_to = (
                            (self.config.warmup_budget_ms / 1e3)
                            if self.config.warmup_budget_ms > 0.0
                            else None
                        )
                        self._consume_future(
                            task, t_tick_ns, time.perf_counter(), wait=True, wait_timeout_s=w_to
                        )
                    self._in_flight.clear()
            else:
                # Bounded latest-wins queue of capacity `max_queue_size`
                self._push_queued(input_snapshot)
                self.telemetry.record_queue_depth(self._queue_depth())
                active_t = (
                    self._in_flight[-1].input_snapshot.t_sec
                    if self._in_flight
                    else input_snapshot.t_sec
                )
                lag_ms = (t_s - active_t) * 1e3
                if self.config.max_geo_age_ms > 0.0 and lag_ms > self.config.max_geo_age_ms:
                    self._record_skip_throttled(t_s, "lag_budget")
                else:
                    self._record_skip_throttled(t_s, "in_flight")
        elif not self._has_active_writer() and self._queued:
            # Worker finished and a buffered waiting input exists: dispatch without waiting for next trigger
            queued = self._queued.popleft()
            self.telemetry.record_queue_dispatched()
            self._submit_snapshot(queued, now_wall)

        # 3. Frame-level freshness check on currently published scene snapshot
        cur = self.version_mgr.read_latest()
        if (
            self.lifecycle.state == RuntimeState.RUNNING
            and cur.scene_version > 0
            and self.config.max_geo_age_ms > 0.0
            and (t_tick_ns - cur.t_ref_ns) / 1e6 > self.config.max_geo_age_ms
        ):
            self.lifecycle.enter_degraded("published_scene_stale")

    def drain_on_shutdown(self, render_tick_ns: int | None = None) -> None:
        """Boundedly finish in-flight work on exit without blocking past shutdown_wait_s."""
        if self._queued:
            # Unsubmitted queued inputs were never sent to the executor; do not confuse with cancelled submitted tasks.
            self.telemetry.record_queue_discarded(len(self._queued))
            self._queued.clear()

        deadline = time.perf_counter() + self.config.shutdown_wait_s
        for idx, task in enumerate(list(self._in_flight)):
            rem = deadline - time.perf_counter()
            if rem <= 0.0 and not task.future.done():
                if hasattr(task.future, "cancel") and task.future.cancel():
                    self.telemetry.record_cancelled(1)
                    continue
                rem = 0.001
            t_ns = (
                task.input_snapshot.tick_ts_ns
                if render_tick_ns is None
                else max(int(render_tick_ns), task.input_snapshot.tick_ts_ns)
            )
            try:
                self._consume_future(
                    task, t_ns, time.perf_counter(), wait=True, wait_timeout_s=max(0.001, rem)
                )
            except Exception as exc:  # noqa: BLE001
                self.lifecycle.supervisor.record_fault(
                    FaultCategory.WORKER_ERROR,
                    f"drain error: {exc}",
                    tick_id=task.input_snapshot.tick_id,
                )
            if self.shutdown_timed_out:
                for tail in self._in_flight[idx + 1 :]:
                    if hasattr(tail.future, "cancel") and tail.future.cancel():
                        self.telemetry.record_cancelled(1)
                    elif not tail.abandoned_marked:
                        tail.abandoned_marked = True
                        self.telemetry.record_abandoned(1)
                        self.unjoined_tasks.append(tail)
                break
        self._in_flight.clear()
        self.version_mgr.gc_retired(wait=not self.shutdown_timed_out)
