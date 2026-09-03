"""Registry and dotted-path loader for action encoder hooks."""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Type

from .base import ActionEncoderHook

_HOOKS: Dict[str, Type[ActionEncoderHook]] = {}


def register_action_encoder_hook(
    *names: str,
) -> Callable[[Type[ActionEncoderHook]], Type[ActionEncoderHook]]:
    def decorator(cls: Type[ActionEncoderHook]) -> Type[ActionEncoderHook]:
        if not issubclass(cls, ActionEncoderHook):
            raise TypeError(
                "registered action encoder hook must extend ActionEncoderHook"
            )
        for name in names:
            key = name.strip().lower().replace("-", "_")
            if not key:
                raise ValueError("action encoder hook name cannot be empty")
            previous = _HOOKS.get(key)
            if previous is not None and previous is not cls:
                raise ValueError(f"action encoder hook {key!r} is already registered")
            _HOOKS[key] = cls
        return cls

    return decorator


def load_action_encoder_hook_class(class_path: str) -> Type[ActionEncoderHook]:
    module_name, separator, class_name = str(class_path).rpartition(".")
    if not separator:
        raise ValueError("action encoder hook_class must be a dotted class path")
    cls = getattr(importlib.import_module(module_name), class_name)
    if not isinstance(cls, type) or not issubclass(cls, ActionEncoderHook):
        raise TypeError(f"{class_path!r} is not an ActionEncoderHook class")
    return cls


def create_action_encoder_hook(
    name: str | None, *args, hook_class: str | None = None, **kwargs
) -> ActionEncoderHook:
    if hook_class:
        cls = load_action_encoder_hook_class(hook_class)
    else:
        key = str(name or "").strip().lower().replace("-", "_")
        try:
            cls = _HOOKS[key]
        except KeyError as exc:
            raise ValueError(
                f"unknown action encoder hook {name!r}; available={sorted(_HOOKS)}"
            ) from exc
    return cls(*args, **kwargs)


__all__ = [
    "create_action_encoder_hook",
    "load_action_encoder_hook_class",
    "register_action_encoder_hook",
]
