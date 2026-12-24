"""Qwen4 SGLang backend hooks for external ViT embeddings and 3D mRoPE axes."""

from __future__ import annotations

from omni_flow.compute_flow.llm.multimodal_schema import (
    DEFAULT_DEEPSTACK_EMBEDS_KEY,
    DEFAULT_IMAGE_GRID_THW_KEY,
    DEFAULT_VIDEO_GRID_THW_KEY,
    MultimodalMropeLlmBackend,
)
from omni_flow.compute_flow.llm.request_schema import register_sglang_model_package

_MODEL_PACKAGE = "omni_flow.examples.qwen4.role_impl.modeling"
_MODEL_ARCH = "OmniQwen4SplitForConditionalGeneration"
register_sglang_model_package(_MODEL_PACKAGE, arch=_MODEL_ARCH)


class Qwen4SglangBackend(MultimodalMropeLlmBackend):
    """Disaggregated Prefill/Decode SGLang backend for Qwen4-35B-A3B."""

    MROPE_POSITIONS_KEY = "qwen3_vl_mrope_positions"
    MROPE_DECODE_BASE_KEY = "qwen3_vl_mrope_decode_base"
    PACKED_DEEPSTACK_KEY = DEFAULT_DEEPSTACK_EMBEDS_KEY
    CONTROL_KEYS = (DEFAULT_IMAGE_GRID_THW_KEY, DEFAULT_VIDEO_GRID_THW_KEY)
    SPLIT_DEEPSTACK_LAYERS = False
    POSITION_SERVICE_MODULE = "omni_qwen3_vl_input_native"


__all__ = ["Qwen4SglangBackend"]
