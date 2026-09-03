# SPDX-License-Identifier: Apache-2.0
"""Explicit attention backend capabilities and deterministic selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..artifacts import normalize_dtype


class AttentionRegistryError(RuntimeError):
    """Raised when no registered attention backend satisfies a request."""


@dataclass(frozen=True, slots=True)
class AttentionBackendSpec:
    backend_id: str
    priority: int
    layouts: tuple[str, ...]
    dtypes: tuple[str, ...]
    paged_kv: bool
    arbitrary_mask: bool
    optimized: bool

    def __post_init__(self) -> None:
        if (
            not isinstance(self.backend_id, str)
            or not self.backend_id
            or any(char.isspace() for char in self.backend_id)
        ):
            raise AttentionRegistryError("backend_id must be a non-empty token")
        if (
            isinstance(self.priority, bool)
            or not isinstance(self.priority, int)
            or self.priority < 0
        ):
            raise AttentionRegistryError("priority must be non-negative")
        layouts = tuple(self.layouts)
        if not layouts or not all(isinstance(item, str) and item for item in layouts):
            raise AttentionRegistryError("layouts must be non-empty")
        if len(set(layouts)) != len(layouts):
            raise AttentionRegistryError("layouts contains duplicates")
        object.__setattr__(self, "layouts", tuple(sorted(layouts)))
        dtypes = tuple(normalize_dtype(item) for item in self.dtypes)
        if not dtypes or len(set(dtypes)) != len(dtypes):
            raise AttentionRegistryError("dtypes must be non-empty and unique")
        object.__setattr__(self, "dtypes", tuple(sorted(dtypes)))
        for name in ("paged_kv", "arbitrary_mask", "optimized"):
            if not isinstance(getattr(self, name), bool):
                raise AttentionRegistryError(f"{name} must be a bool")

    def supports(
        self,
        *,
        layout_id: str,
        dtype: str,
        paged_kv: bool,
        arbitrary_mask: bool,
    ) -> bool:
        return (
            layout_id in self.layouts
            and normalize_dtype(dtype) in self.dtypes
            and (not paged_kv or self.paged_kv)
            and (not arbitrary_mask or self.arbitrary_mask)
        )


class AttentionBackendRegistry:
    def __init__(self) -> None:
        self._entries: dict[
            str, tuple[AttentionBackendSpec, Callable[..., object]]
        ] = {}

    def register(
        self, spec: AttentionBackendSpec, implementation: Callable[..., object]
    ) -> None:
        if not isinstance(spec, AttentionBackendSpec):
            raise AttentionRegistryError("spec must be AttentionBackendSpec")
        if not callable(implementation):
            raise AttentionRegistryError("implementation must be callable")
        if spec.backend_id in self._entries:
            raise AttentionRegistryError(
                f"attention backend {spec.backend_id!r} is already registered"
            )
        self._entries[spec.backend_id] = (spec, implementation)

    def select(
        self,
        *,
        layout_id: str,
        dtype: str,
        paged_kv: bool = False,
        arbitrary_mask: bool = False,
        preferred: Sequence[str] = (),
    ) -> tuple[AttentionBackendSpec, Callable[..., object]]:
        preferred = tuple(preferred)
        unknown = set(preferred) - set(self._entries)
        if unknown:
            raise AttentionRegistryError(
                f"preferred attention backends are not registered: {sorted(unknown)!r}"
            )
        rank = {backend_id: index for index, backend_id in enumerate(preferred)}
        candidates = [
            entry
            for entry in self._entries.values()
            if entry[0].supports(
                layout_id=layout_id,
                dtype=dtype,
                paged_kv=paged_kv,
                arbitrary_mask=arbitrary_mask,
            )
        ]
        if not candidates:
            raise AttentionRegistryError(
                "no attention backend satisfies layout/dtype/page/mask capabilities"
            )
        candidates.sort(
            key=lambda entry: (
                rank.get(entry[0].backend_id, len(rank)),
                -entry[0].priority,
                entry[0].backend_id,
            )
        )
        return candidates[0]


__all__ = (
    "AttentionBackendRegistry",
    "AttentionBackendSpec",
    "AttentionRegistryError",
)
