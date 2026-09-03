"""Explicit registry for model-specific audio decoder hooks."""

from __future__ import annotations

from typing import Callable, Dict, Type

from .base import AudioDecoderHook

_HOOKS: Dict[str, Type[AudioDecoderHook]] = {}


def register_audio_decoder_hook(
    *names: str,
) -> Callable[[Type[AudioDecoderHook]], Type[AudioDecoderHook]]:
    def decorator(cls: Type[AudioDecoderHook]) -> Type[AudioDecoderHook]:
        for name in names:
            key = name.strip().lower()
            if not key:
                raise ValueError("audio decoder hook name cannot be empty")
            previous = _HOOKS.get(key)
            if previous is not None and previous is not cls:
                raise ValueError(f"audio decoder hook {key!r} is already registered")
            _HOOKS[key] = cls
        return cls

    return decorator


def create_audio_decoder_hook(name: str, *args, **kwargs) -> AudioDecoderHook:
    key = name.strip().lower()
    try:
        cls = _HOOKS[key]
    except KeyError as exc:
        raise ValueError(
            f"unknown audio decoder hook {name!r}; available={sorted(_HOOKS)}"
        ) from exc
    return cls(*args, **kwargs)


def registered_audio_decoder_hooks() -> tuple[str, ...]:
    return tuple(sorted(_HOOKS))
