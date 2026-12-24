"""Registry and dotted-path loader for external vision encoder hooks."""

from __future__ import annotations

from omni_flow.compute_flow.utils.hook_registry import HookRegistry

from .base import VisionEncoderHook

_REGISTRY = HookRegistry(
    VisionEncoderHook,
    "vision encoder",
    unknown_hint="configure backend_params.hook_class for an external model",
)
_HOOKS = _REGISTRY._hooks

register_vision_encoder_hook = _REGISTRY.register
load_vision_encoder_hook_class = _REGISTRY.load_class
create_vision_encoder_hook = _REGISTRY.create

__all__ = [
    "create_vision_encoder_hook",
    "load_vision_encoder_hook_class",
    "register_vision_encoder_hook",
]
