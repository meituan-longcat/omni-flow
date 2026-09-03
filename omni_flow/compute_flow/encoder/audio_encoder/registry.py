"""Registry and class-path loader for audio encoder hooks."""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Type

from .base import AudioEncoderHook

_HOOKS: Dict[str, Type[AudioEncoderHook]] = {}


def register_audio_encoder_hook(
    *names: str,
) -> Callable[[Type[AudioEncoderHook]], Type[AudioEncoderHook]]:
    def decorator(cls: Type[AudioEncoderHook]) -> Type[AudioEncoderHook]:
        for name in names:
            key = name.strip().lower()
            if not key:
                raise ValueError("audio encoder hook name cannot be empty")
            previous = _HOOKS.get(key)
            if previous is not None and previous is not cls:
                raise ValueError(f"audio encoder hook {key!r} is already registered")
            _HOOKS[key] = cls
        return cls

    return decorator


def _load_hook_class(class_path: str) -> Type[AudioEncoderHook]:
    """Load an adapter without making the compute layer depend on models."""

    module_name, separator, class_name = class_path.rpartition(".")
    if not separator or not module_name or not class_name:
        raise ValueError(
            "audio encoder hook_class must be a fully qualified class path, "
            f"got {class_path!r}"
        )
    module = importlib.import_module(module_name)
    try:
        cls = getattr(module, class_name)
    except AttributeError as exc:
        raise ValueError(
            f"audio encoder hook class {class_name!r} does not exist in "
            f"module {module_name!r}"
        ) from exc
    if not isinstance(cls, type) or not issubclass(cls, AudioEncoderHook):
        raise TypeError(
            f"audio encoder hook_class {class_path!r} must inherit "
            "AudioEncoderHook"
        )
    return cls


def create_audio_encoder_hook(
    name: str | None,
    *args,
    hook_class: str | Type[AudioEncoderHook] | None = None,
    **kwargs,
) -> AudioEncoderHook:
    """Construct a registered hook or an explicitly configured hook class.

    Framework integrations should prefer ``hook_class`` so importing this
    module never imports a concrete model package. Decorator registration is
    retained for applications that explicitly import their adapter modules.
    """

    if hook_class is not None:
        cls = (
            _load_hook_class(hook_class)
            if isinstance(hook_class, str)
            else hook_class
        )
        if not isinstance(cls, type) or not issubclass(cls, AudioEncoderHook):
            raise TypeError("hook_class must inherit AudioEncoderHook")
    else:
        key = (name or "").strip().lower()
        try:
            cls = _HOOKS[key]
        except KeyError as exc:
            raise ValueError(
                f"unknown audio encoder hook {name!r}; available={sorted(_HOOKS)}; "
                "configure backend_params.hook_class with a fully qualified "
                "adapter class path"
            ) from exc
    return cls(*args, **kwargs)
