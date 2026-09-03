"""Explicit registry for model-specific action-decoder hooks."""

from __future__ import annotations

from importlib import import_module
from typing import Callable, Dict, Type

from .base import ActionDecoderHook

_HOOKS: Dict[str, Type[ActionDecoderHook]] = {}


def register_action_decoder_hook(
    *names: str,
) -> Callable[[Type[ActionDecoderHook]], Type[ActionDecoderHook]]:
    def decorator(cls: Type[ActionDecoderHook]) -> Type[ActionDecoderHook]:
        if not issubclass(cls, ActionDecoderHook):
            raise TypeError("registered action decoder hook must extend ActionDecoderHook")
        for name in names:
            key = name.strip().lower()
            if not key:
                raise ValueError("action decoder hook name cannot be empty")
            previous = _HOOKS.get(key)
            if previous is not None and previous is not cls:
                raise ValueError(f"action decoder hook {key!r} is already registered")
            _HOOKS[key] = cls
        return cls

    return decorator


def _load_hook_class(path: str) -> Type[ActionDecoderHook]:
    module_name, separator, class_name = path.rpartition(".")
    if not separator:
        raise ValueError("action_decoder_hook_class must be a dotted class path")
    cls = getattr(import_module(module_name), class_name)
    if not isinstance(cls, type) or not issubclass(cls, ActionDecoderHook):
        raise TypeError(f"{path!r} is not an ActionDecoderHook class")
    return cls


def create_action_decoder_hook(
    name: str,
    *,
    hook_class: str | None = None,
    **kwargs,
) -> ActionDecoderHook:
    if hook_class:
        cls = _load_hook_class(hook_class)
    else:
        key = name.strip().lower()
        try:
            cls = _HOOKS[key]
        except KeyError as exc:
            raise ValueError(
                f"unknown action decoder hook {name!r}; available={sorted(_HOOKS)}"
            ) from exc
    return cls(**kwargs)


def registered_action_decoder_hooks() -> tuple[str, ...]:
    return tuple(sorted(_HOOKS))


__all__ = [
    "create_action_decoder_hook",
    "register_action_decoder_hook",
    "registered_action_decoder_hooks",
]
