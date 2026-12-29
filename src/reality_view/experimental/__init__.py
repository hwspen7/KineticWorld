"""Archived experimental geometry sources and generators (preserved for backward compatibility)."""

from __future__ import annotations

import importlib

_EXPORTS: dict[str, tuple[str, str]] = {
    "ContextPainter": ("reality_view.experimental.context_painter", "ContextPainter"),
    "DiffusionRefiner": ("reality_view.experimental.diffusion_refine", "DiffusionRefiner"),
    "LearnedGeometrySource": ("reality_view.experimental.learned_source", "LearnedGeometrySource"),
    "MeanFlowPainter": ("reality_view.experimental.meanflow_painter", "MeanFlowPainter"),
    "Painter": ("reality_view.experimental.painter", "Painter"),
    "PatchDiscriminator": ("reality_view.experimental.painter", "PatchDiscriminator"),
    "RVFixer": ("reality_view.experimental.rv_fixer", "RVFixer"),
    "RVRepair": ("reality_view.experimental.rv_repair", "RVRepair"),
    "RVRepairRefiner": ("reality_view.experimental.rv_repair", "RVRepairRefiner"),
    "Res": ("reality_view.experimental.painter", "Res"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    val = getattr(importlib.import_module(mod_name), attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(__all__)
