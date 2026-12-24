"""Qwen3-VL SGLang backend hooks for deepstack and 3D mRoPE history axes."""

from __future__ import annotations



from omni_flow.compute_flow.llm.multimodal_schema import MultimodalMropeLlmBackend
from omni_flow.compute_flow.llm.request_schema import register_sglang_model_package
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import (
    DEEPSTACK_EMBEDS_KEY,
    IMAGE_GRID_THW_KEY,
    VIDEO_GRID_THW_KEY,
)
from omni_flow.examples.qwen3_vl.role_impl.request_inputs import (
    MROPE_DECODE_BASE_KEY,
    MROPE_POSITIONS_KEY,
)

_MODEL_PACKAGE = "omni_flow.examples.qwen3_vl.role_impl.modeling"
_MODEL_ARCH = "OmniQwen3VLSplitForConditionalGeneration"
register_sglang_model_package(_MODEL_PACKAGE, arch=_MODEL_ARCH)


class Qwen3VLSglangBackend(MultimodalMropeLlmBackend):
    """Add grouped external-ViT tensors to RequestCache and join assembly."""

    MROPE_POSITIONS_KEY = MROPE_POSITIONS_KEY
    MROPE_DECODE_BASE_KEY = MROPE_DECODE_BASE_KEY
    PACKED_DEEPSTACK_KEY = DEEPSTACK_EMBEDS_KEY
    CONTROL_KEYS = (IMAGE_GRID_THW_KEY, VIDEO_GRID_THW_KEY)
    SPLIT_DEEPSTACK_LAYERS = False
    POSITION_SERVICE_MODULE = "omni_qwen3_vl_input_native"


__all__ = ["Qwen3VLSglangBackend"]
