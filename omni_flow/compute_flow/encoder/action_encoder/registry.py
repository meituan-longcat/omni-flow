"""Registry and dotted-path loader for action encoder hooks."""

from __future__ import annotations

from omni_flow.compute_flow.utils.hook_registry import HookRegistry

from .base import ActionEncoderHook

_REGISTRY = HookRegistry(ActionEncoderHook, "action encoder")
_HOOKS = _REGISTRY._hooks

register_action_encoder_hook = _REGISTRY.register
load_action_encoder_hook_class = _REGISTRY.load_class
create_action_encoder_hook = _REGISTRY.create

__all__ = [
    "create_action_encoder_hook",
    "load_action_encoder_hook_class",
    "register_action_encoder_hook",
]
