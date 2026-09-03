# SPDX-License-Identifier: Apache-2.0
"""Semantic prefix identity separated from source layout and local residency."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

from ..artifacts import normalize_dtype
from ..contracts import PrefixCacheRef, token_ids_digest
from ..identity import stable_digest


class PrefixBindingError(ValueError):
    """Raised when prefix semantics cannot bind to a KV layout."""


_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise PrefixBindingError(f"{name} must be a non-empty token")
    return value


def _digest(value: object, name: str) -> str:
    if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
        raise PrefixBindingError(f"{name} must be a BLAKE2b-256 digest")
    return value


def _positive(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PrefixBindingError(f"{name} must be positive")
    return value


@dataclass(frozen=True, slots=True)
class KVLayoutSpec:
    layout_id: str
    binding_alias: str
    component_identity_digest: str
    local_layout_digest: str
    semantic_attention_digest: str
    dtype: str
    kv_dtype: str
    page_size: int
    layer_count: int
    kv_heads: int
    head_dim: int
    quantization_identity: str
    commit_rule_version: str
    component_names: tuple[str, ...]
    reshardable_source_layouts: tuple[str, ...] = ()
    historical_kv_timestep_invariant: bool = False

    def __post_init__(self) -> None:
        for name in (
            "layout_id",
            "binding_alias",
            "quantization_identity",
            "commit_rule_version",
        ):
            _token(getattr(self, name), name)
        for name in (
            "component_identity_digest",
            "local_layout_digest",
            "semantic_attention_digest",
        ):
            _digest(getattr(self, name), name)
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        object.__setattr__(self, "kv_dtype", normalize_dtype(self.kv_dtype))
        for name in ("page_size", "layer_count", "kv_heads", "head_dim"):
            _positive(getattr(self, name), name)
        names = tuple(self.component_names)
        if not names or not all(isinstance(item, str) and item for item in names):
            raise PrefixBindingError("component_names must be non-empty")
        if len(set(names)) != len(names):
            raise PrefixBindingError("component_names contains duplicates")
        object.__setattr__(self, "component_names", tuple(sorted(names)))
        sources = tuple(self.reshardable_source_layouts)
        for value in sources:
            _digest(value, "reshardable_source_layouts[]")
        if len(set(sources)) != len(sources):
            raise PrefixBindingError("reshardable_source_layouts contains duplicates")
        if self.local_layout_digest in sources:
            raise PrefixBindingError(
                "local layout must not be repeated as a reshard source"
            )
        object.__setattr__(self, "reshardable_source_layouts", tuple(sorted(sources)))
        if not isinstance(self.historical_kv_timestep_invariant, bool):
            raise PrefixBindingError("historical_kv_timestep_invariant must be a bool")

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/kv-layout",
            self.layout_id,
            self.binding_alias,
            self.component_identity_digest,
            self.local_layout_digest,
            self.semantic_attention_digest,
            self.dtype,
            self.kv_dtype,
            self.page_size,
            self.layer_count,
            self.kv_heads,
            self.head_dim,
            self.quantization_identity,
            self.commit_rule_version,
            self.component_names,
            self.reshardable_source_layouts,
            self.historical_kv_timestep_invariant,
        )


class PrefixResolutionMode(str, Enum):
    LOCAL = "local"
    RESHARD = "reshard"


@dataclass(frozen=True, slots=True)
class PrefixPageChain:
    prefix_ref: PrefixCacheRef
    content_page_ids: tuple[int, ...]
    resolution_mode: PrefixResolutionMode

    def __post_init__(self) -> None:
        if not isinstance(self.prefix_ref, PrefixCacheRef):
            raise PrefixBindingError("prefix_ref must be PrefixCacheRef")
        page_ids = tuple(self.content_page_ids)
        if not page_ids or not all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for value in page_ids
        ):
            raise PrefixBindingError("content_page_ids must be non-negative integers")
        expected = math.ceil(self.prefix_ref.prefix_length / self.prefix_ref.page_size)
        if len(page_ids) != expected:
            raise PrefixBindingError(
                f"prefix page count mismatch: actual={len(page_ids)} expected={expected}"
            )
        object.__setattr__(self, "content_page_ids", page_ids)
        if not isinstance(self.resolution_mode, PrefixResolutionMode):
            object.__setattr__(
                self, "resolution_mode", PrefixResolutionMode(self.resolution_mode)
            )

    @property
    def full_page_ids(self) -> tuple[int, ...]:
        return self.content_page_ids[
            : self.prefix_ref.prefix_length // self.prefix_ref.page_size
        ]

    @property
    def partial_page_id(self) -> int | None:
        if self.prefix_ref.prefix_length % self.prefix_ref.page_size == 0:
            return None
        return self.content_page_ids[-1]

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/prefix-page-chain",
            self.prefix_ref.digest,
            self.content_page_ids,
            self.resolution_mode,
        )


def resolve_prefix_layout(
    prefix_ref: PrefixCacheRef,
    layout: KVLayoutSpec,
) -> PrefixResolutionMode:
    if prefix_ref.page_size != layout.page_size:
        raise PrefixBindingError("prefix page size does not match registered KV layout")
    if prefix_ref.semantic_layout_digest != layout.semantic_attention_digest:
        raise PrefixBindingError("prefix attention semantics are incompatible")
    if prefix_ref.component_identity_digest != layout.component_identity_digest:
        raise PrefixBindingError("prefix component identity is incompatible")
    if prefix_ref.quantization_identity != layout.quantization_identity:
        raise PrefixBindingError("prefix KV quantization identity is incompatible")
    if prefix_ref.commit_rule_version != layout.commit_rule_version:
        raise PrefixBindingError("prefix canonical commit rule is incompatible")
    if prefix_ref.source_layout_digest == layout.local_layout_digest:
        return PrefixResolutionMode.LOCAL
    if prefix_ref.source_layout_digest in layout.reshardable_source_layouts:
        return PrefixResolutionMode.RESHARD
    raise PrefixBindingError("prefix source layout cannot be resharded locally")


PageIdDeriver = Callable[[Sequence[int], int], Sequence[int]]


def derive_prefix_page_chain(
    prefix_ref: PrefixCacheRef,
    layout: KVLayoutSpec,
    token_ids: Sequence[int],
    derive_page_ids: PageIdDeriver,
) -> PrefixPageChain:
    rows = tuple(token_ids)
    if len(rows) != prefix_ref.prefix_length or not all(
        isinstance(value, int) and not isinstance(value, bool) for value in rows
    ):
        raise PrefixBindingError("prefix token IDs must exactly match prefix_length")
    if token_ids_digest(rows) != prefix_ref.prefix_token_ids_digest:
        raise PrefixBindingError("prefix token IDs do not match semantic identity")
    if not callable(derive_page_ids):
        raise PrefixBindingError("derive_page_ids must be callable")
    mode = resolve_prefix_layout(prefix_ref, layout)
    page_ids = tuple(derive_page_ids(rows, prefix_ref.page_size))
    return PrefixPageChain(prefix_ref, page_ids, mode)


__all__ = (
    "KVLayoutSpec",
    "PageIdDeriver",
    "PrefixBindingError",
    "PrefixPageChain",
    "PrefixResolutionMode",
    "derive_prefix_page_chain",
    "resolve_prefix_layout",
)
