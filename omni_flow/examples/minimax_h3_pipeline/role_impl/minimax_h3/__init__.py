# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 model integration for diffusion V2."""

from .adapter import (
    H3_AUDIO_SAMPLE_RATE,
    H3_FPS,
    H3_MODEL_ID,
    H3RequestError,
    MiniMaxH3Adapter,
    build_h3_program,
    h3_operation_catalog,
)
from .checkpoint import (
    H3CheckpointError,
    H3CheckpointInventory,
    H3ComponentInventory,
    inventory_summary,
)
from .registration import register_minimax_h3
from .layout import H3LayoutError, H3PackedLayout, build_fl2va_layout
from .pipeline import H3DecodedResult, H3EndToEndPipeline, mux_h3_mp4
from .runtime import (
    H3GenerateSpec,
    H3GenerationRuntime,
    H3LatentResult,
    H3NativeModelDenoiser,
    H3RuntimeError,
    H3TextCondition,
    H3VisualCondition,
)

__all__ = (
    "H3_AUDIO_SAMPLE_RATE",
    "H3_FPS",
    "H3_MODEL_ID",
    "H3CheckpointError",
    "H3CheckpointInventory",
    "H3ComponentInventory",
    "H3RequestError",
    "H3DecodedResult",
    "H3EndToEndPipeline",
    "H3GenerateSpec",
    "H3GenerationRuntime",
    "H3LatentResult",
    "H3LayoutError",
    "H3NativeModelDenoiser",
    "H3PackedLayout",
    "H3RuntimeError",
    "H3TextCondition",
    "H3VisualCondition",
    "MiniMaxH3Adapter",
    "build_h3_program",
    "h3_operation_catalog",
    "inventory_summary",
    "build_fl2va_layout",
    "mux_h3_mp4",
    "register_minimax_h3",
)
