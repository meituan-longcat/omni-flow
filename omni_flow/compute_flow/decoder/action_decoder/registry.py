"""Explicit registry for model-specific action-decoder hooks."""

from __future__ import annotations

from omni_flow.compute_flow.utils.hook_registry import HookRegistry

from .base import ActionDecoderHook

_REGISTRY = HookRegistry(
    ActionDecoderHook,
    "action decoder",
    normalize_hyphens=False,
)
_HOOKS = _REGISTRY._hooks

register_action_decoder_hook = _REGISTRY.register
create_action_decoder_hook = _REGISTRY.create
registered_action_decoder_hooks = _REGISTRY.registered

__all__ = [
    "create_action_decoder_hook",
    "register_action_decoder_hook",
    "registered_action_decoder_hooks",
]
