"""Registry and dotted-path loading for text encoder hooks."""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Type

from .base import TextEncoderHook

_HOOKS: Dict[str, Type[TextEncoderHook]] = {}


def register_text_encoder_hook(
    *names: str,
) -> Callable[[Type[TextEncoderHook]], Type[TextEncoderHook]]:
    def decorator(cls: Type[TextEncoderHook]) -> Type[TextEncoderHook]:
        for name in names:
            key = name.strip().lower().replace("-", "_")
            if not key:
                raise ValueError("text encoder hook name cannot be empty")
            previous = _HOOKS.get(key)
            if previous is not None and previous is not cls:
                raise ValueError(f"text encoder hook {key!r} is already registered")
            _HOOKS[key] = cls
        return cls

    return decorator


def _load_hook_class(class_path: str) -> Type[TextEncoderHook]:
    module_name, separator, class_name = str(class_path).rpartition(".")
    if not separator:
        raise ValueError(
            f"text encoder hook_class must be a dotted path, got {class_path!r}"
        )
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if not isinstance(cls, type) or not issubclass(cls, TextEncoderHook):
        raise TypeError(
            f"text encoder hook_class {class_path!r} must subclass TextEncoderHook"
        )
    return cls


def create_text_encoder_hook(
    name: str | None,
    *args,
    hook_class: str | Type[TextEncoderHook] | None = None,
    **kwargs,
) -> TextEncoderHook:
    if hook_class is not None:
        cls = _load_hook_class(hook_class) if isinstance(hook_class, str) else hook_class
        if not isinstance(cls, type) or not issubclass(cls, TextEncoderHook):
            raise TypeError("hook_class must inherit TextEncoderHook")
    else:
        key = str(name or "").strip().lower().replace("-", "_")
        try:
            cls = _HOOKS[key]
        except KeyError as exc:
            raise ValueError(
                f"unknown text encoder hook {name!r}; available={sorted(_HOOKS)}"
            ) from exc
    return cls(*args, **kwargs)


__all__ = ["create_text_encoder_hook", "register_text_encoder_hook"]
