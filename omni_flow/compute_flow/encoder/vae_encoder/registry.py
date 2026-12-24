"""Registry and dotted-path loading for VAE encoder hooks."""

from __future__ import annotations

from omni_flow.compute_flow.utils.hook_registry import HookRegistry

from .base import VaeEncoderHook

_REGISTRY = HookRegistry(VaeEncoderHook, "VAE encoder")
_HOOKS = _REGISTRY._hooks

register_vae_encoder_hook = _REGISTRY.register
create_vae_encoder_hook = _REGISTRY.create

__all__ = ["create_vae_encoder_hook", "register_vae_encoder_hook"]
