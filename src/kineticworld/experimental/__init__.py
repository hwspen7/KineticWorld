"""Archived experimental geometry sources and generators (preserved for backward compatibility)."""

from __future__ import annotations

import importlib

_EXPORTS: dict[str, tuple[str, str]] = {
    "ContextPainter": ("kineticworld.experimental.context_painter", "ContextPainter"),
    "DiffusionRefiner": ("kineticworld.experimental.diffusion_refine", "DiffusionRefiner"),
    "LearnedGeometrySource": ("kineticworld.experimental.learned_source", "LearnedGeometrySource"),
    "MeanFlowPainter": ("kineticworld.experimental.meanflow_painter", "MeanFlowPainter"),
    "Painter": ("kineticworld.experimental.painter", "Painter"),
    "PatchDiscriminator": ("kineticworld.experimental.painter", "PatchDiscriminator"),
    "RVFixer": ("kineticworld.experimental.rv_fixer", "RVFixer"),
    "RVRepair": ("kineticworld.experimental.rv_repair", "RVRepair"),
    "RVRepairRefiner": ("kineticworld.experimental.rv_repair", "RVRepairRefiner"),
    "Res": ("kineticworld.experimental.painter", "Res"),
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
