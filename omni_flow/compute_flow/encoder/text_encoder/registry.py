"""Registry and dotted-path loading for text encoder hooks."""

from __future__ import annotations

from omni_flow.compute_flow.utils.hook_registry import HookRegistry

from .base import TextEncoderHook

_REGISTRY = HookRegistry(TextEncoderHook, "text encoder")
_HOOKS = _REGISTRY._hooks

register_text_encoder_hook = _REGISTRY.register
create_text_encoder_hook = _REGISTRY.create

__all__ = ["create_text_encoder_hook", "register_text_encoder_hook"]
