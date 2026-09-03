"""Registry and dotted-path loader for external vision encoder hooks."""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Type

from .base import VisionEncoderHook

_HOOKS: Dict[str, Type[VisionEncoderHook]] = {}


def register_vision_encoder_hook(
    *names: str,
) -> Callable[[Type[VisionEncoderHook]], Type[VisionEncoderHook]]:
    def decorator(cls: Type[VisionEncoderHook]) -> Type[VisionEncoderHook]:
        for name in names:
            key = name.strip().lower().replace("-", "_")
            if not key:
                raise ValueError("vision encoder hook name cannot be empty")
            previous = _HOOKS.get(key)
            if previous is not None and previous is not cls:
                raise ValueError(f"vision encoder hook {key!r} is already registered")
            _HOOKS[key] = cls
        return cls

    return decorator


def load_vision_encoder_hook_class(class_path: str) -> Type[VisionEncoderHook]:
    """Load an example/application hook without coupling it to compute_flow."""

    module_name, separator, class_name = str(class_path).rpartition(".")
    if not separator or not module_name or not class_name:
        raise ValueError(
            "vision encoder hook_class must be a dotted class path, got "
            f"{class_path!r}"
        )
    module = importlib.import_module(module_name)
    try:
        cls = getattr(module, class_name)
    except AttributeError as exc:
        raise ValueError(
            f"vision encoder hook class {class_name!r} was not found in "
            f"{module_name!r}"
        ) from exc
    if not isinstance(cls, type) or not issubclass(cls, VisionEncoderHook):
        raise TypeError(
            f"vision encoder hook_class {class_path!r} must subclass "
            "VisionEncoderHook"
        )
    return cls


def create_vision_encoder_hook(
    name: str | None, *args, hook_class: str | None = None, **kwargs
) -> VisionEncoderHook:
    if hook_class:
        cls = load_vision_encoder_hook_class(hook_class)
    else:
        key = str(name or "").strip().lower().replace("-", "_")
        try:
            cls = _HOOKS[key]
        except KeyError as exc:
            raise ValueError(
                f"unknown vision encoder hook {name!r}; available={sorted(_HOOKS)}; "
                "configure backend_params.hook_class for an external model"
            ) from exc
    return cls(*args, **kwargs)
