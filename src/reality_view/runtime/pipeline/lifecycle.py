"""runtime-07 & runtime-10: Runtime lifecycle state machine, fault isolation/recovery, and resource registry."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import torch


class RuntimeState(str, Enum):
    INITIALIZING = "INITIALIZING"
    WARMING_UP = "WARMING_UP"
    RUNNING = "RUNNING"
    DEGRADED = "DEGRADED"
    RECOVERING = "RECOVERING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


class FaultCategory(str, Enum):
    INIT_ERROR = "init_error"
    SOURCE_ERROR = "source_error"
    MAP_ERROR = "map_error"
    SNAPSHOT_ERROR = "snapshot_error"
    VALIDATION_ERROR = "validation_error"
    WORKER_ERROR = "worker_error"
    TIMEOUT = "timeout"
    MISSING_SENSOR = "missing_sensor"
    INVALID_NUMERIC = "invalid_numeric"
    CUDA_OOM = "cuda_oom"
    CUDA_FATAL = "cuda_fatal"
    RECORDER_ERROR = "recorder_error"
    CAUSAL_VIOLATION = "causal_violation"


_UNRECOVERABLE_CUDA_SUBSTRINGS = (
    "device-side assert",
    "illegal memory access",
    "unspecified launch failure",
    "an illegal instruction",
    "hardware stack error",
    "ecc error",
    "cuda error: invalid device context",
    "cuda error: unknown error",
    "misaligned address",
)


def is_unrecoverable_cuda_error(exc: BaseException) -> bool:
    """Distinguish fatal CUDA context faults from transient recoverable OOM errors."""
    msg = str(exc).lower()
    if any(tok in msg for tok in _UNRECOVERABLE_CUDA_SUBSTRINGS):
        return True
    if "cuda error" in msg and "out of memory" not in msg:
        return True
    return False


def classify_exception(exc: BaseException) -> FaultCategory:
    if is_unrecoverable_cuda_error(exc):
        return FaultCategory.CUDA_FATAL
    if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
        return FaultCategory.CUDA_OOM
    if (
        "causal" in exc.__class__.__name__.lower()
        or "futureframeaccess" in exc.__class__.__name__.lower()
    ):
        return FaultCategory.CAUSAL_VIOLATION
    if isinstance(exc, TimeoutError):
        return FaultCategory.TIMEOUT
    return FaultCategory.SOURCE_ERROR


@dataclass(frozen=True)
class FaultRecord:
    wall_s: float
    tick_id: int
    category: FaultCategory
    message: str
    recoverable: bool


@dataclass
class FaultSupervisor:
    """Bounded fault isolator: preserves last valid scene and rejects unrecoverable contexts."""

    max_recovery_attempts: int = 5
    max_consecutive_failures: int = 3
    max_fault_history: int = 256
    log: logging.Logger = field(default_factory=lambda: logging.getLogger("live"))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    faults: deque[FaultRecord] = field(default_factory=lambda: deque(maxlen=256))
    total_faults: int = 0
    consecutive_failures: int = 0
    recovery_attempts: int = 0
    recovery_successes: int = 0
    recovery_failures: int = 0
    fatal_reason: str | None = None

    def __post_init__(self) -> None:
        self.faults = deque(self.faults, maxlen=max(8, int(self.max_fault_history)))

    def record_fault(
        self,
        category: FaultCategory,
        message: str,
        tick_id: int = -1,
        dev: torch.device | None = None,
        recoverable_hint: bool = True,
    ) -> bool:
        """Record a fault and attempt bounded cleanup. Returns True if execution may continue degraded."""
        fatal = (category == FaultCategory.CUDA_FATAL) or (not recoverable_hint)
        with self._lock:
            self.consecutive_failures += 1
            if not fatal and self.consecutive_failures > self.max_consecutive_failures:
                fatal = True
            if not fatal and self.recovery_attempts >= self.max_recovery_attempts:
                fatal = True
            rec = FaultRecord(
                wall_s=time.perf_counter(),
                tick_id=int(tick_id),
                category=category,
                message=str(message),
                recoverable=not fatal,
            )
            self.total_faults += 1
            self.faults.append(rec)
            if fatal:
                self.recovery_failures += 1
                self.fatal_reason = f"{category.value}: {message}"
                self.log.error(
                    "FATAL runtime fault at tick %s (%s): %s", tick_id, category.value, message
                )
                return False

            self.recovery_attempts += 1
            self.log.warning(
                "Isolated %s at tick %s (attempt %d/%d): %s",
                category.value,
                tick_id,
                self.recovery_attempts,
                self.max_recovery_attempts,
                message,
            )

        if (
            category == FaultCategory.CUDA_OOM
            and dev is not None
            and dev.type == "cuda"
            and torch.cuda.is_available()
        ):
            try:
                torch.cuda.empty_cache()
            except Exception as ce:  # noqa: BLE001
                with self._lock:
                    self.recovery_failures += 1
                    self.fatal_reason = f"cuda_oom_cleanup_failed: {ce}"
                return False
        return True

    def mark_recovered(self) -> None:
        with self._lock:
            if self.consecutive_failures > 0:
                self.recovery_successes += 1
            self.consecutive_failures = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "fault_count": self.total_faults,
                "fault_history_retained": len(self.faults),
                "consecutive_failures": self.consecutive_failures,
                "recovery_attempts": self.recovery_attempts,
                "recovery_successes": self.recovery_successes,
                "recovery_failures": self.recovery_failures,
                "fatal_reason": self.fatal_reason,
                "recent_faults": [
                    {
                        "tick": f.tick_id,
                        "category": f.category.value,
                        "recoverable": f.recoverable,
                        "message": f.message[:200],
                    }
                    for f in list(self.faults)[-8:]
                ],
            }


class RuntimeLifecycle:
    """Explicit state machine & idempotent LIFO resource manager for runtime-10."""

    def __init__(
        self,
        log: logging.Logger | None = None,
        supervisor: FaultSupervisor | None = None,
        max_transitions: int = 256,
    ):
        self.log = log or logging.getLogger("live")
        self.supervisor = supervisor or FaultSupervisor(log=self.log)
        self._lock = threading.Lock()
        self.state = RuntimeState.INITIALIZING
        self.transitions: deque[tuple[str, str, float, str]] = deque(
            maxlen=max(16, int(max_transitions))
        )
        self.transition_count: int = 0
        self._resources: list[tuple[str, Callable[[], Any]]] = []
        self._closed_resources: set[str] = set()
        self._shutdown_done = False

        self.degraded_count: int = 0
        self.degraded_reasons: dict[str, int] = {}
        self._degraded_since: float | None = None
        self.degraded_duration_ms: float = 0.0

    def transition(self, target: RuntimeState, reason: str = "") -> None:
        now = time.perf_counter()
        with self._lock:
            prev = self.state
            if prev == target:
                return
            if prev in (RuntimeState.STOPPED, RuntimeState.FAILED):
                return
            if (
                prev == RuntimeState.DEGRADED
                and target != RuntimeState.DEGRADED
                and self._degraded_since is not None
            ):
                self.degraded_duration_ms += max(0.0, (now - self._degraded_since) * 1e3)
                self._degraded_since = None
            if target == RuntimeState.DEGRADED and prev != RuntimeState.DEGRADED:
                self.degraded_count += 1
                self._degraded_since = now
                if reason:
                    self.degraded_reasons[reason] = self.degraded_reasons.get(reason, 0) + 1
            self.state = target
            self.transition_count += 1
            self.transitions.append((prev.value, target.value, now, reason))
            self.log.info(
                "lifecycle: %s -> %s%s", prev.value, target.value, f" ({reason})" if reason else ""
            )

    def enter_warming_up(self, reason: str = "startup") -> None:
        self.transition(RuntimeState.WARMING_UP, reason)

    def enter_running(self, reason: str = "healthy") -> None:
        with self._lock:
            prev = self.state
        if prev in (RuntimeState.DEGRADED, RuntimeState.RECOVERING):
            self.supervisor.mark_recovered()
        self.transition(RuntimeState.RUNNING, reason)

    def enter_degraded(self, reason: str) -> None:
        self.transition(RuntimeState.DEGRADED, reason)

    def enter_recovering(self, reason: str) -> None:
        self.transition(RuntimeState.RECOVERING, reason)

    def fail(self, reason: str) -> None:
        with self._lock:
            if not self.supervisor.fatal_reason:
                self.supervisor.fatal_reason = reason
        self.transition(RuntimeState.FAILED, reason)

    def can_accept_work(self) -> bool:
        with self._lock:
            return self.state not in (
                RuntimeState.STOPPING,
                RuntimeState.STOPPED,
                RuntimeState.FAILED,
            )

    def register_resource(self, name: str, close_fn: Callable[[], Any]) -> None:
        with self._lock:
            if any(n == name for n, _ in self._resources):
                return
            self._resources.append((name, close_fn))

    def shutdown(self, failed: bool = False, reason: str = "normal_exit") -> None:
        """Idempotently close all registered resources in LIFO order."""
        with self._lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            items = list(reversed(self._resources))
        self.transition(RuntimeState.STOPPING, reason)

        for name, fn in items:
            with self._lock:
                if name in self._closed_resources:
                    continue
                self._closed_resources.add(name)
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self.log.warning("Error closing resource %s: %s", name, exc)

        final_state = (
            RuntimeState.FAILED
            if (failed or self.supervisor.fatal_reason is not None)
            else RuntimeState.STOPPED
        )
        with self._lock:
            if self._degraded_since is not None:
                self.degraded_duration_ms += max(
                    0.0, (time.perf_counter() - self._degraded_since) * 1e3
                )
                self._degraded_since = None
            prev = self.state
            self.state = final_state
            self.transition_count += 1
            self.transitions.append((prev.value, final_state.value, time.perf_counter(), reason))
            self.log.info("lifecycle: %s -> %s (%s)", prev.value, final_state.value, reason)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            dur = self.degraded_duration_ms
            if self._degraded_since is not None:
                dur += max(0.0, (time.perf_counter() - self._degraded_since) * 1e3)
            return {
                "state_final": self.state.value,
                "degraded_count": self.degraded_count,
                "degraded_duration_ms": round(dur, 2),
                "degraded_reasons": dict(self.degraded_reasons),
                "transition_count": self.transition_count,
                "transitions": [
                    {"from": a, "to": b, "reason": r} for a, b, _, r in list(self.transitions)[-24:]
                ],
                "faults": self.supervisor.stats(),
            }
