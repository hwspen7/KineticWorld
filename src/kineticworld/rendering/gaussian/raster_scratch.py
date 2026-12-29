"""Explicit, bounded raster scratch ownership for one synchronous render session.

No process-long tensor cache. A render outside a session owns temporary scratch
for that call only. Within a session, reuse one allocation on its owning thread
and stream; a key change replaces rather than accumulates allocations.
"""

from __future__ import annotations

from contextlib import contextmanager
from threading import local
from typing import Any, Callable, Iterator

_LOCAL = local()


class RasterScratchScope:
    def __init__(self) -> None:
        self._key: tuple | None = None
        self._buffers: tuple | None = None

    def get(self, key: tuple, allocate: Callable[[], tuple]) -> tuple:
        if self._buffers is None or self._key != key:
            # Drop the old owner's references even if allocation raises.
            self.clear()
            buffers = allocate()
            self._key, self._buffers = key, buffers
        return self._buffers

    def clear(self) -> None:
        self._buffers = None
        self._key = None


@contextmanager
def raster_scratch_scope() -> Iterator[RasterScratchScope]:
    """Install a fresh cache on this thread, restoring any outer scope on exit."""
    previous = getattr(_LOCAL, "scope", None)
    scope = RasterScratchScope()
    _LOCAL.scope = scope
    try:
        yield scope
    finally:
        scope.clear()
        if previous is None:
            del _LOCAL.scope
        else:
            _LOCAL.scope = previous


def get_raster_scratch(key: tuple, allocate: Callable[[], tuple]) -> tuple:
    scope = getattr(_LOCAL, "scope", None)
    return allocate() if scope is None else scope.get(key, allocate)


def clear_raster_scratch() -> None:
    """Release current session's references without touching other threads."""
    scope = getattr(_LOCAL, "scope", None)
    if scope is not None:
        scope.clear()
