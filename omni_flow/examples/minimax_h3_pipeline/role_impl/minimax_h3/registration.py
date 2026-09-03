# SPDX-License-Identifier: Apache-2.0
"""Explicit MiniMax H3 registration; no import-time global mutation."""

from __future__ import annotations

from pathlib import Path

from omni_flow.compute_flow.diffusion_v2.models.adapter import ModelManifest
from omni_flow.compute_flow.diffusion_v2.registry import DiffusionRegistry
from .adapter import MiniMaxH3Adapter


def register_minimax_h3(
    registry: DiffusionRegistry, model_root: str | Path
) -> ModelManifest:
    if not isinstance(registry, DiffusionRegistry):
        raise TypeError("registry must be DiffusionRegistry")
    adapter = MiniMaxH3Adapter(model_root)
    registry.register_model(
        adapter.manifest.model_id,
        adapter.manifest.model_revision,
        lambda: adapter,
    )
    return adapter.manifest


__all__ = ("register_minimax_h3",)
