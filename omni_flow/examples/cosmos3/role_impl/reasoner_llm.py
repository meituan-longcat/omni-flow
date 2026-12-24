"""Cosmos3 multimodal Reasoner on Compute Flow's standard AR decoder."""

from __future__ import annotations


import os

os.environ.setdefault(
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "omni_flow.examples.cosmos3.role_impl.modeling",
)

from omni_flow.compute_flow.encoder.vision_encoder.base import (
    IMAGE_GRID_THW_KEY,
    VIDEO_GRID_THW_KEY,
)
from omni_flow.compute_flow.llm.multimodal_schema import MultimodalMropeLlmBackend


class Cosmos3ReasonerBackend(MultimodalMropeLlmBackend):
    """Reuse join/mRoPE hooks while keeping Reasoner history and KV isolated."""

    MROPE_POSITIONS_KEY = "qwen3_vl_mrope_positions"
    MROPE_DECODE_BASE_KEY = "qwen3_vl_mrope_decode_base"
    PACKED_DEEPSTACK_KEY = "input_deepstack_embeds"
    CONTROL_KEYS = (IMAGE_GRID_THW_KEY, VIDEO_GRID_THW_KEY)
    SPLIT_DEEPSTACK_LAYERS = False
    POSITION_SERVICE_MODULE = "omni_qwen3_vl_input_native"


__all__ = ["Cosmos3ReasonerBackend"]
