"""Registry and dotted-path loading for VAE encoder hooks."""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Type

from .base import VaeEncoderHook

_HOOKS: Dict[str, Type[VaeEncoderHook]] = {}


def register_vae_encoder_hook(
    *names: str,
) -> Callable[[Type[VaeEncoderHook]], Type[VaeEncoderHook]]:
    def decorator(cls: Type[VaeEncoderHook]) -> Type[VaeEncoderHook]:
        for name in names:
            key = name.strip().lower().replace("-", "_")
            if not key:
                raise ValueError("VAE encoder hook name cannot be empty")
            previous = _HOOKS.get(key)
            if previous is not None and previous is not cls:
                raise ValueError(f"VAE encoder hook {key!r} is already registered")
            _HOOKS[key] = cls
        return cls

    return decorator


def _load_hook_class(class_path: str) -> Type[VaeEncoderHook]:
    module_name, separator, class_name = str(class_path).rpartition(".")
    if not separator or not module_name or not class_name:
        raise ValueError(
            f"VAE encoder hook_class must be a dotted class path, got {class_path!r}"
        )
    module = importlib.import_module(module_name)
    try:
        cls = getattr(module, class_name)
    except AttributeError as exc:
        raise ValueError(
            f"VAE encoder hook class {class_name!r} was not found in {module_name!r}"
        ) from exc
    if not isinstance(cls, type) or not issubclass(cls, VaeEncoderHook):
        raise TypeError(
            f"VAE encoder hook_class {class_path!r} must subclass VaeEncoderHook"
        )
    return cls


def create_vae_encoder_hook(
    name: str | None,
    *args,
    hook_class: str | Type[VaeEncoderHook] | None = None,
    **kwargs,
) -> VaeEncoderHook:
    if hook_class is not None:
        cls = _load_hook_class(hook_class) if isinstance(hook_class, str) else hook_class
        if not isinstance(cls, type) or not issubclass(cls, VaeEncoderHook):
            raise TypeError("hook_class must inherit VaeEncoderHook")
    else:
        key = str(name or "").strip().lower().replace("-", "_")
        try:
            cls = _HOOKS[key]
        except KeyError as exc:
            raise ValueError(
                f"unknown VAE encoder hook {name!r}; available={sorted(_HOOKS)}"
            ) from exc
    return cls(*args, **kwargs)
