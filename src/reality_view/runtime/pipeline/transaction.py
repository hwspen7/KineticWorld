"""runtime reliability-00A & runtime reliability-00B: Explicit atomic map transaction state machine separated from SceneSnapshot.

Prevents cross-transaction interleaving on shared mutable geometry/map/addon state and ensures
published SceneSnapshot instances hold zero transaction closures or retained checkpoint tensors.
"""

from __future__ import annotations

import itertools
import threading
from enum import Enum
from typing import Any, Callable


class TransactionState(str, Enum):
    CREATED = "CREATED"
    STAGED = "STAGED"
    VALIDATED = "VALIDATED"
    COMMITTED = "COMMITTED"
    ROLLED_BACK = "ROLLED_BACK"
    ABORTED = "ABORTED"


class TransactionError(RuntimeError):
    """Raised on illegal transaction state transitions or commit failures."""


class TransactionConflictError(TransactionError):
    """Raised when a second single-writer map transaction begins before the previous terminates."""


_TXN_COUNTER = itertools.count(1)


class MapTransaction:
    """Bounded, single-use transactional handle holding CoW checkpoints outside SceneSnapshot."""

    def __init__(
        self,
        input_version: int,
        tick_id: int,
        rollback_fn: Callable[[], None],
        commit_fn: Callable[[], None],
    ) -> None:
        self.txn_id: int = next(_TXN_COUNTER)
        self.input_version: int = int(input_version)
        self.tick_id: int = int(tick_id)
        self.state: TransactionState = TransactionState.CREATED
        self._lock = threading.Lock()
        self._rollback_fn: Callable[[], None] | None = rollback_fn
        self._commit_fn: Callable[[], None] | None = commit_fn

    def mark_staged(self) -> None:
        with self._lock:
            if self.state != TransactionState.CREATED:
                raise TransactionError(
                    f"txn {self.txn_id}: cannot mark_staged from {self.state.value}"
                )
            self.state = TransactionState.STAGED

    def mark_validated(self) -> None:
        with self._lock:
            if self.state not in (TransactionState.CREATED, TransactionState.STAGED):
                raise TransactionError(
                    f"txn {self.txn_id}: cannot mark_validated from {self.state.value}"
                )
            self.state = TransactionState.VALIDATED

    def is_terminal(self) -> bool:
        with self._lock:
            return self.state in (
                TransactionState.COMMITTED,
                TransactionState.ROLLED_BACK,
                TransactionState.ABORTED,
            )

    def _clear_refs_locked(self) -> None:
        """Drop all captured closures & CoW checkpoint tensor references immediately."""
        self._rollback_fn = None
        self._commit_fn = None

    def commit(self) -> bool:
        """Atomically commit staged changes; automatically rolls back if commit raises."""
        with self._lock:
            if self.state == TransactionState.COMMITTED:
                return False
            if self.state in (TransactionState.ROLLED_BACK, TransactionState.ABORTED):
                raise TransactionError(f"txn {self.txn_id}: cannot commit from {self.state.value}")
            commit_fn = self._commit_fn
            rollback_fn = self._rollback_fn
            try:
                if commit_fn is not None:
                    commit_fn()
                self.state = TransactionState.COMMITTED
                self._clear_refs_locked()
                return True
            except Exception as exc:
                self.state = TransactionState.ABORTED
                try:
                    if rollback_fn is not None:
                        rollback_fn()
                    self.state = TransactionState.ROLLED_BACK
                finally:
                    self._clear_refs_locked()
                raise TransactionError(f"txn {self.txn_id}: commit failed ({exc})") from exc

    def rollback(self) -> bool:
        """Idempotently restore pre-transaction CoW state and drop all references."""
        with self._lock:
            if self.state == TransactionState.COMMITTED:
                raise TransactionError(f"txn {self.txn_id}: cannot roll back committed transaction")
            if self.state == TransactionState.ROLLED_BACK:
                self._clear_refs_locked()
                return False
            rollback_fn = self._rollback_fn
            try:
                if rollback_fn is not None:
                    rollback_fn()
            finally:
                self.state = TransactionState.ROLLED_BACK
                self._clear_refs_locked()
            return True
