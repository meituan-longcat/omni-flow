"""Shared generic registry and dotted-path loader for compute-flow hooks."""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Generic, Type, TypeVar

HookT = TypeVar("HookT")


class HookRegistry(Generic[HookT]):
    """Name registry + dotted-path loader for one encoder/decoder hook family."""

    def __init__(
        self,
        base_cls: Type[HookT],
        kind: str,
        *,
        normalize_hyphens: bool = True,
        unknown_hint: str = "",
        subclass_verb: str = "subclass",
    ) -> None:
        self._base_cls = base_cls
        self._kind = kind
        self._normalize_hyphens = bool(normalize_hyphens)
        self._unknown_hint = unknown_hint
        self._subclass_verb = subclass_verb
        self._hooks: Dict[str, Type[HookT]] = {}

    def _normalize_key(self, name: str | None) -> str:
        key = str(name or "").strip().lower()
        if self._normalize_hyphens:
            key = key.replace("-", "_")
        return key

    def register(self, *names: str) -> Callable[[Type[HookT]], Type[HookT]]:
        def decorator(cls: Type[HookT]) -> Type[HookT]:
            if not isinstance(cls, type) or not issubclass(cls, self._base_cls):
                raise TypeError(
                    f"registered {self._kind} hook must extend {self._base_cls.__name__}"
                )
            for name in names:
                key = self._normalize_key(name)
                if not key:
                    raise ValueError(f"{self._kind} hook name cannot be empty")
                previous = self._hooks.get(key)
                if previous is not None and previous is not cls:
                    raise ValueError(
                        f"{self._kind} hook {key!r} is already registered"
                    )
                self._hooks[key] = cls
            return cls

        return decorator

    def load_class(self, class_path: str) -> Type[HookT]:
        """Load a hook class from a dotted path without coupling to models."""

        module_name, separator, class_name = str(class_path).rpartition(".")
        if not separator or not module_name or not class_name:
            raise ValueError(
                f"{self._kind} hook_class must be a dotted class path, got {class_path!r}"
            )
        module = importlib.import_module(module_name)
        try:
            cls = getattr(module, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"{self._kind} hook class {class_name!r} was not found in {module_name!r}"
            ) from exc
        if not isinstance(cls, type) or not issubclass(cls, self._base_cls):
            raise TypeError(
                f"{self._kind} hook_class {class_path!r} must {self._subclass_verb} "
                f"{self._base_cls.__name__}"
            )
        return cls

    def resolve(
        self,
        name: str | None,
        *,
        hook_class: str | Type[HookT] | None = None,
    ) -> Type[HookT]:
        if hook_class is not None and hook_class != "":
            cls = (
                self.load_class(hook_class)
                if isinstance(hook_class, str)
                else hook_class
            )
            if not isinstance(cls, type) or not issubclass(cls, self._base_cls):
                raise TypeError(
                    f"hook_class must inherit {self._base_cls.__name__}"
                )
            return cls
        key = self._normalize_key(name)
        try:
            return self._hooks[key]
        except KeyError as exc:
            suffix = f"; {self._unknown_hint}" if self._unknown_hint else ""
            raise ValueError(
                f"unknown {self._kind} hook {name!r}; "
                f"available={sorted(self._hooks)}{suffix}"
            ) from exc

    def create(
        self,
        name: str | None,
        *args,
        hook_class: str | Type[HookT] | None = None,
        **kwargs,
    ) -> HookT:
        cls = self.resolve(name, hook_class=hook_class)
        return cls(*args, **kwargs)

    def registered(self) -> tuple[str, ...]:
        return tuple(sorted(self._hooks))


__all__ = ["HookRegistry"]
