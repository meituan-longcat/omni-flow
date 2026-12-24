"""Registry and class-path loader for audio encoder hooks."""

from __future__ import annotations

from omni_flow.compute_flow.utils.hook_registry import HookRegistry

from .base import AudioEncoderHook

_REGISTRY = HookRegistry(
    AudioEncoderHook,
    "audio encoder",
    normalize_hyphens=False,
    unknown_hint="configure backend_params.hook_class with a fully qualified adapter class path",
    subclass_verb="inherit",
)
_HOOKS = _REGISTRY._hooks

register_audio_encoder_hook = _REGISTRY.register
create_audio_encoder_hook = _REGISTRY.create

__all__ = ["create_audio_encoder_hook", "register_audio_encoder_hook"]
