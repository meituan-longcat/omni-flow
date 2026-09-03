"""Shared vision encoder roles, batching contracts, and model hooks."""

from .base import VisionEncoderBatch, VisionEncoderHook, VisionEncoderResult
from .registry import (
    create_vision_encoder_hook,
    load_vision_encoder_hook_class,
    register_vision_encoder_hook,
)

__all__ = [
    "VisionEncoderBatch",
    "VisionEncoderHook",
    "VisionEncoderResult",
    "create_vision_encoder_hook",
    "load_vision_encoder_hook_class",
    "register_vision_encoder_hook",
]
