"""Common protocol for causal geometry sources feeding StreamingGaussianMap."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from kineticworld.data.harness import FrameSet


@runtime_checkable
class GeometrySource(Protocol):
    """Contract shared by LiDAR-oracle and camera-only geometry sources."""

    name: str
    stride: int
    max_range: float
    shadow_margin: float
    last_views: dict[str, Any] | None
    started_moving: list[Any]

    def update(self, fs: FrameSet) -> tuple[Any, Any, Any, float] | None:
        """Process one causal FrameSet and return `(static, dyn_obs, boxes, t_ref)` or `None`."""
        ...
