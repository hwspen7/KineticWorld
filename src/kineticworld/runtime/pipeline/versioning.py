"""runtime-03: Atomic scene version management, validation gates, and GPU-aware snapshot leases."""

from __future__ import annotations

import dataclasses
import threading
from dataclasses import dataclass, field
from typing import Any

import torch

from kineticworld.runtime.pipeline.snapshot import SceneSnapshot, validate_scene_snapshot


@dataclass
class _SnapshotEntry:
    snapshot: SceneSnapshot | None
    readers: int = 0
    retired: bool = False
    pending_events: list[Any] = field(default_factory=list)
    # stream_id -> (latest_seq, ev): populated ONLY when record order on that stream is strictly known
    event_streams: dict[int, tuple[int, Any]] = field(default_factory=dict, repr=False)
    event_meta: dict[int, tuple[int, int | None]] = field(default_factory=dict, repr=False)
    errored_event_ids: set[int] = field(default_factory=set, repr=False)


class CudaEventError(RuntimeError):
    """Raised when querying or synchronizing a CUDA Event fails."""


@dataclass(frozen=True)
class PublishDecision:
    accepted: bool
    reason: str
    scene_version: int
    age_ms: float | None = None
    errors: tuple[str, ...] = ()


class SnapshotLease:
    """Scoped reader handle keeping an immutable SceneSnapshot valid across CPU & GPU execution."""

    def __init__(
        self, manager: "SceneVersionManager", entry: _SnapshotEntry, dev: torch.device | None = None
    ):
        self._mgr = manager
        self._entry = entry
        self._dev = dev
        self._released = False

    @property
    def snapshot(self) -> SceneSnapshot:
        return self._entry.snapshot

    def wait_ready(self, dev: torch.device | None = None) -> float:
        """Make the current GPU stream wait for worker-side tensor production event (if any)."""
        target_dev = dev or self._dev
        ev = self._entry.snapshot.cuda_ready_event
        if ev is not None:
            try:
                if ev.query():
                    self._mgr._clear_entry_ready_event(self._entry)
                    return 0.0
            except Exception as exc:
                self._mgr._record_event_error(f"ready_event.query failed: {exc}")
                raise CudaEventError(f"CUDA ready_event.query failed: {exc}") from exc
            if target_dev is not None and target_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream(target_dev).wait_event(ev)
        return 0.0

    def release(self, dev: torch.device | None = None) -> None:
        if self._released:
            return
        self._released = True
        target_dev = dev or self._dev
        ev = None
        stream_id = 0
        event_seq: int | None = None
        if target_dev is not None and target_dev.type == "cuda" and torch.cuda.is_available():
            ev, stream_id, event_seq = self._mgr.record_stream_event(target_dev)
        self._mgr._release_entry(self._entry, ev, stream_id=stream_id, event_seq=event_seq)

    def __enter__(self) -> SceneSnapshot:
        self.wait_ready()
        return self._entry.snapshot

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class SceneVersionManager:
    """Thread-safe atomic versioned scene manager with validation and GPU retirement."""

    def __init__(
        self,
        initial_snapshot: SceneSnapshot,
        dev: torch.device | None = None,
        max_retired: int = 64,
        max_pending_events_per_entry: int = 32,
        residency_mgr: Any = None,
        dyn_registry: Any = None,
    ):
        self.dev = dev
        self._residency_mgr = residency_mgr
        self._dyn_registry = dyn_registry
        self._lock = threading.Lock()
        self._stream_rec_lock = threading.Lock()
        self._stream_seq: dict[int, int] = {}
        self._max_retired = max(1, int(max_retired))
        self._max_pending_events = max(1, int(max_pending_events_per_entry))
        self._input_seq = int(initial_snapshot.input_version)
        self._scene_seq = int(initial_snapshot.scene_version)
        self._max_published_input_version = int(initial_snapshot.input_version)
        self._max_published_t_ref_ns = (
            int(initial_snapshot.t_ref_ns) if initial_snapshot.scene_version > 0 else -1
        )
        self._current = _SnapshotEntry(snapshot=initial_snapshot)
        self._retired: list[_SnapshotEntry] = []
        if self._residency_mgr is not None and initial_snapshot.spatial_scene is not None:
            self._residency_mgr.pin_snapshot(initial_snapshot.spatial_scene)
        if (
            self._dyn_registry is not None
            and getattr(initial_snapshot, "dynamic_scene", None) is not None
        ):
            self._dyn_registry.pin_slot_gens(initial_snapshot.dynamic_scene.pinned_slot_gens)

        self.ground_rgb = initial_snapshot.ground_rgb
        self.consumed: int = 0
        self.stale_rejected: int = 0
        self.out_of_order_rejected: int = 0
        self.duplicate_rejected: int = 0
        self.validation_rejected: int = 0
        self.budget_rejected: int = 0
        self.causal_rejected: int = 0
        self.retired_rejected: int = 0
        self.active_leases: int = 0
        self.age_max_ms: float = 0.0
        self.retired_freed: int = 0
        self.cuda_events_reclaimed: int = 0
        self.cuda_events_out_of_order_dropped: int = 0
        self.cuda_event_errors: int = 0
        self.cuda_event_last_error: str | None = None

    def record_stream_event(self, dev: torch.device) -> tuple[Any, int, int]:
        """Atomically record a CUDA event on dev's current stream together with its FIFO stream sequence."""
        with self._stream_rec_lock:
            st = torch.cuda.current_stream(dev)
            stream_id = int(getattr(st, "cuda_stream", 0) or 0)
            seq = self._stream_seq.get(stream_id, 0) + 1
            self._stream_seq[stream_id] = seq
            ev = torch.cuda.Event()
            ev.record(st)
            return ev, stream_id, seq

    def allocate_stream_seq(self, stream_id: int) -> int:
        with self._stream_rec_lock:
            seq = self._stream_seq.get(int(stream_id), 0) + 1
            self._stream_seq[int(stream_id)] = seq
            return seq

    def _record_event_error_locked(self, msg: str) -> None:
        self.cuda_event_errors += 1
        self.cuda_event_last_error = str(msg)

    def _record_event_error(self, msg: str) -> None:
        with self._lock:
            self._record_event_error_locked(msg)

    def _clear_entry_ready_event_locked(self, entry: _SnapshotEntry) -> None:
        ev = entry.snapshot.cuda_ready_event
        if ev is None:
            return
        try:
            done = bool(ev.query())
        except Exception as exc:
            # Never treat a failing CUDA event query as completed.
            self._record_event_error_locked(f"ready_event.query failed: {exc}")
            return
        if done:
            entry.snapshot = dataclasses.replace(entry.snapshot, cuda_ready_event=None)
            self.cuda_events_reclaimed += 1

    def _clear_entry_ready_event(self, entry: _SnapshotEntry) -> None:
        with self._lock:
            self._clear_entry_ready_event_locked(entry)

    def allocate_input_version(self) -> int:
        with self._lock:
            self._input_seq += 1
            return self._input_seq

    def read_latest(self) -> SceneSnapshot:
        with self._lock:
            return self._current.snapshot

    def acquire_latest(
        self, dev: torch.device | None = None
    ) -> tuple[SceneSnapshot, SnapshotLease]:
        target_dev = dev or self.dev
        with self._lock:
            self._entry_gpu_done_locked(self._current, wait=False)
            self._gc_retired_locked(wait=False)
            entry = self._current
            entry.readers += 1
            self.active_leases += 1
            return entry.snapshot, SnapshotLease(self, entry, dev=target_dev)

    def _append_entry_event_locked(
        self,
        entry: _SnapshotEntry,
        ev: Any,
        stream_id: int = 0,
        event_seq: int | None = None,
    ) -> None:
        if ev is None:
            return
        # On a known CUDA stream (stream_id != 0) WITH an explicit record-time sequence number (`event_seq`),
        # FIFO stream semantics prove an event with a larger seq executes after an older healthy event on the
        # same stream. If callbacks arrive out of order (older seq arrives after newer seq), never overwrite the
        # newer uncompleted event. If order cannot be proven (event_seq is None or stream_id == 0), keep all.
        if stream_id != 0 and event_seq is not None and stream_id in entry.event_streams:
            prev_seq, prev_ev = entry.event_streams[stream_id]
            prev_id = id(prev_ev)
            prev_live = any(id(x) == prev_id for x in entry.pending_events) and (
                prev_id not in entry.errored_event_ids
            )
            if prev_live:
                if int(event_seq) <= int(prev_seq):
                    # Out-of-order late arrival of an older event: keep the newer `prev_ev`.
                    self.cuda_events_reclaimed += 1
                    self.cuda_events_out_of_order_dropped += 1
                    self._entry_gpu_done_locked(entry, wait=False)
                    return
                # Newer ordered event strictly happens-after `prev_ev`: coalesce the older one.
                entry.pending_events = [x for x in entry.pending_events if id(x) != prev_id]
                entry.event_meta.pop(prev_id, None)
                self.cuda_events_reclaimed += 1

        ev_id = id(ev)
        entry.pending_events.append(ev)
        entry.event_meta[ev_id] = (int(stream_id), event_seq)
        if stream_id != 0 and event_seq is not None:
            entry.event_streams[stream_id] = (int(event_seq), ev)

        # Prune completed events immediately, then enforce hard capacity without silently dropping errored events
        # or synchronizing an errored marker before valid ones.
        self._entry_gpu_done_locked(entry, wait=False)
        while len(entry.pending_events) > self._max_pending_events:
            idx_cand = next(
                (
                    i
                    for i, x in enumerate(entry.pending_events)
                    if id(x) not in entry.errored_event_ids
                ),
                None,
            )
            if idx_cand is None:
                raise CudaEventError("CUDA event failure prevented event retirement")
            oldest = entry.pending_events[idx_cand]
            oid = id(oldest)
            try:
                if not oldest.query():
                    oldest.synchronize()
                entry.pending_events.pop(idx_cand)
                entry.event_meta.pop(oid, None)
                self._prune_stream_ref_locked(entry, oid)
                self.cuda_events_reclaimed += 1
            except Exception as exc:
                entry.errored_event_ids.add(oid)
                self._prune_stream_ref_locked(entry, oid)
                self._record_event_error_locked(f"event cap synchronize failed: {exc}")
                if len(entry.pending_events) > self._max_pending_events * 2:
                    raise CudaEventError(
                        f"CUDA event failure prevented event retirement: {exc}"
                    ) from exc
                break

    @staticmethod
    def _prune_stream_ref_locked(entry: _SnapshotEntry, ev_id: int) -> None:
        to_del = [sid for sid, (_seq, ref) in entry.event_streams.items() if id(ref) == ev_id]
        for sid in to_del:
            entry.event_streams.pop(sid, None)

    def _release_entry(
        self,
        entry: _SnapshotEntry,
        render_done_event: Any = None,
        stream_id: int = 0,
        event_seq: int | None = None,
    ) -> None:
        with self._lock:
            entry.readers = max(0, entry.readers - 1)
            self.active_leases = max(0, self.active_leases - 1)
            self._append_entry_event_locked(
                entry, render_done_event, stream_id=stream_id, event_seq=event_seq
            )
            self._entry_gpu_done_locked(self._current, wait=False)
            self._gc_retired_locked(wait=False)

    def _entry_gpu_done_locked(self, entry: _SnapshotEntry, wait: bool) -> bool:
        ready_ok = True
        if entry.snapshot.cuda_ready_event is not None:
            ev0 = entry.snapshot.cuda_ready_event
            try:
                if wait:
                    ev0.synchronize()
                    done0 = True
                else:
                    done0 = bool(ev0.query())
            except Exception as exc:
                self._record_event_error_locked(f"cuda_ready_event failed: {exc}")
                done0 = False
                ready_ok = False
                if wait:
                    raise CudaEventError(f"CUDA ready_event synchronize failed: {exc}") from exc
            if done0:
                entry.snapshot = dataclasses.replace(entry.snapshot, cuda_ready_event=None)
                self.cuda_events_reclaimed += 1
            else:
                ready_ok = False

        if not entry.pending_events:
            entry.event_streams.clear()
            entry.event_meta.clear()
            return ready_ok

        still_running: list[Any] = []
        errored = False
        first_exc: Exception | None = None
        for ev in entry.pending_events:
            eid = id(ev)
            try:
                if wait:
                    ev.synchronize()
                    entry.errored_event_ids.discard(eid)
                    entry.event_meta.pop(eid, None)
                    self.cuda_events_reclaimed += 1
                elif ev.query():
                    entry.errored_event_ids.discard(eid)
                    entry.event_meta.pop(eid, None)
                    self.cuda_events_reclaimed += 1
                else:
                    still_running.append(ev)
            except Exception as exc:
                self._record_event_error_locked(f"pending_event failed: {exc}")
                entry.errored_event_ids.add(eid)
                self._prune_stream_ref_locked(entry, eid)
                errored = True
                still_running.append(ev)
                if first_exc is None:
                    first_exc = exc
        entry.pending_events = still_running
        live_ids = {id(e) for e in still_running}
        entry.event_streams = {
            sid: (seq, ref)
            for sid, (seq, ref) in entry.event_streams.items()
            if id(ref) in live_ids and id(ref) not in entry.errored_event_ids
        }
        entry.errored_event_ids = {eid for eid in entry.errored_event_ids if eid in live_ids}
        if wait and first_exc is not None:
            raise CudaEventError(
                f"CUDA pending_event synchronize failed: {first_exc}"
            ) from first_exc
        return ready_ok and (not errored) and len(still_running) == 0

    def _gc_retired_locked(self, wait: bool = False) -> int:
        kept: list[_SnapshotEntry] = []
        for entry in self._retired:
            done = self._entry_gpu_done_locked(entry, wait=wait)
            if entry.readers == 0 and done:
                self.retired_freed += 1
                if (
                    self._residency_mgr is not None
                    and entry.snapshot is not None
                    and entry.snapshot.spatial_scene is not None
                ):
                    self._residency_mgr.unpin_snapshot(entry.snapshot.spatial_scene)
                if (
                    self._dyn_registry is not None
                    and entry.snapshot is not None
                    and getattr(entry.snapshot, "dynamic_scene", None) is not None
                ):
                    self._dyn_registry.unpin_slot_gens(
                        entry.snapshot.dynamic_scene.pinned_slot_gens
                    )
                entry.pending_events.clear()
                entry.event_streams.clear()
                entry.event_meta.clear()
                entry.errored_event_ids.clear()
                entry.snapshot = None
            else:
                kept.append(entry)
        self._retired = kept
        return len(self._retired)

    def gc_retired(self, wait: bool = False) -> int:
        with self._lock:
            return self._gc_retired_locked(wait=wait)

    def try_publish(
        self,
        candidate: SceneSnapshot | None,
        render_tick_ns: int | None = None,
        max_age_ms: float | None = None,
        budget_ms: float | None = None,
        max_horizon_ns: int | None = None,
        pre_commit_fn: Any = None,
    ) -> PublishDecision:
        if candidate is None:
            return PublishDecision(False, "empty_candidate", self.read_latest().scene_version)

        errs = validate_scene_snapshot(candidate, max_horizon_ns=max_horizon_ns)
        if errs:
            with self._lock:
                is_causal = any("horizon" in e or "t_ref" in e or "t_cam" in e for e in errs)
                if is_causal:
                    self.causal_rejected += 1
                    reason = "causal_violation"
                else:
                    self.validation_rejected += 1
                    reason = "validation_failed"
                cur_v = self._current.snapshot.scene_version
            return PublishDecision(False, reason, cur_v, errors=tuple(errs))

        age_ms: float | None = None
        if render_tick_ns is not None and candidate.t_ref_ns >= 0:
            age_ms = float((int(render_tick_ns) - int(candidate.t_ref_ns)) / 1e6)
            if age_ms < -0.1:
                with self._lock:
                    self.causal_rejected += 1
                    cur_v = self._current.snapshot.scene_version
                return PublishDecision(
                    False,
                    "causal_violation",
                    cur_v,
                    age_ms=age_ms,
                    errors=(
                        f"candidate t_ref_ns {candidate.t_ref_ns} > render_tick_ns {render_tick_ns}",
                    ),
                )

        with self._lock:
            self._clear_entry_ready_event_locked(self._current)
            cur_v = self._current.snapshot.scene_version
            if candidate.input_version > 0:
                if candidate.input_version == self._max_published_input_version:
                    self.duplicate_rejected += 1
                    return PublishDecision(False, "duplicate_input", cur_v, age_ms=age_ms)
                if candidate.input_version < self._max_published_input_version:
                    self.out_of_order_rejected += 1
                    return PublishDecision(False, "out_of_order", cur_v, age_ms=age_ms)
            if (
                self._max_published_t_ref_ns >= 0
                and candidate.t_ref_ns < self._max_published_t_ref_ns
            ):
                self.out_of_order_rejected += 1
                return PublishDecision(False, "out_of_order", cur_v, age_ms=age_ms)

            if (
                budget_ms is not None
                and budget_ms > 0.0
                and candidate.compute_ms > float(budget_ms)
            ):
                self.budget_rejected += 1
                return PublishDecision(False, "budget_exceeded", cur_v, age_ms=age_ms)

            if (
                max_age_ms is not None
                and max_age_ms > 0.0
                and age_ms is not None
                and age_ms > float(max_age_ms)
            ):
                self.stale_rejected += 1
                return PublishDecision(False, "stale_age", cur_v, age_ms=age_ms)

            self._gc_retired_locked(wait=False)
            if len(self._retired) >= self._max_retired:
                self.retired_rejected += 1
                return PublishDecision(
                    False,
                    "retired_pool_full",
                    cur_v,
                    age_ms=age_ms,
                    errors=(f"retired pool full ({len(self._retired)}/{self._max_retired})",),
                )

            if pre_commit_fn is not None:
                try:
                    pre_commit_fn()
                except Exception as exc:  # noqa: BLE001
                    self.validation_rejected += 1
                    return PublishDecision(
                        False,
                        "commit_failed",
                        cur_v,
                        age_ms=age_ms,
                        errors=(f"transaction commit failed: {exc}",),
                    )

            # Atomic ground_rgb EMA + monotonic version assignment
            gc = candidate.ground_rgb
            if gc is not None:
                self.ground_rgb = (
                    gc if self.ground_rgb is None else 0.9 * self.ground_rgb + 0.1 * gc
                )
            merged_gc = self.ground_rgb

            self._scene_seq += 1
            new_ver = self._scene_seq
            committed = dataclasses.replace(
                candidate,
                scene_version=new_ver,
                ground_rgb=merged_gc,
                valid=True,
            )

            old_entry = self._current
            old_entry.retired = True
            self._retired.append(old_entry)
            self._current = _SnapshotEntry(snapshot=committed)
            if self._residency_mgr is not None and committed.spatial_scene is not None:
                self._residency_mgr.pin_snapshot(committed.spatial_scene)
            if (
                self._dyn_registry is not None
                and getattr(committed, "dynamic_scene", None) is not None
            ):
                self._dyn_registry.pin_slot_gens(committed.dynamic_scene.pinned_slot_gens)
            if committed.input_version > 0:
                self._max_published_input_version = committed.input_version
            self._max_published_t_ref_ns = committed.t_ref_ns
            self.consumed += 1
            if age_ms is not None:
                self.age_max_ms = max(self.age_max_ms, float(age_ms))
            self._gc_retired_locked(wait=False)
            return PublishDecision(True, "committed", new_ver, age_ms=age_ms)

    @staticmethod
    def _count_entry_events(entry: _SnapshotEntry) -> int:
        return len(entry.pending_events) + (1 if entry.snapshot.cuda_ready_event is not None else 0)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._entry_gpu_done_locked(self._current, wait=False)
            self._gc_retired_locked(wait=False)
            cur_ev = self._count_entry_events(self._current)
            ret_ev = sum(self._count_entry_events(e) for e in self._retired)
            return {
                "scene_version": int(self._current.snapshot.scene_version),
                "input_version": int(self._current.snapshot.input_version),
                "consumed": int(self.consumed),
                "stale_rejected": int(self.stale_rejected),
                "out_of_order_rejected": int(self.out_of_order_rejected),
                "duplicate_rejected": int(self.duplicate_rejected),
                "validation_rejected": int(self.validation_rejected),
                "budget_rejected": int(self.budget_rejected),
                "causal_rejected": int(self.causal_rejected),
                "retired_rejected": int(self.retired_rejected),
                "active_leases": int(self.active_leases),
                "current_pending_events": int(cur_ev),
                "retired_pending_events": int(ret_ev),
                "pending_cuda_events": int(cur_ev + ret_ev),
                "cuda_events_reclaimed": int(self.cuda_events_reclaimed),
                "cuda_events_out_of_order_dropped": int(self.cuda_events_out_of_order_dropped),
                "cuda_event_errors": int(self.cuda_event_errors),
                "cuda_event_last_error": self.cuda_event_last_error,
                "age_max_ms": round(float(self.age_max_ms), 2),
                "retired_pending": len(self._retired),
                "retired_freed": int(self.retired_freed),
            }
