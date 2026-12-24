"""Explicit registry for model-specific audio decoder hooks."""

from __future__ import annotations

from omni_flow.compute_flow.utils.hook_registry import HookRegistry

from .base import AudioDecoderHook

_REGISTRY = HookRegistry(
    AudioDecoderHook,
    "audio decoder",
    normalize_hyphens=False,
)
_HOOKS = _REGISTRY._hooks

register_audio_decoder_hook = _REGISTRY.register
create_audio_decoder_hook = _REGISTRY.create
registered_audio_decoder_hooks = _REGISTRY.registered

__all__ = [
    "create_audio_decoder_hook",
    "register_audio_decoder_hook",
    "registered_audio_decoder_hooks",
]
