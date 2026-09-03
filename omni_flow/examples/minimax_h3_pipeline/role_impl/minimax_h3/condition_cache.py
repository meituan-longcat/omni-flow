# SPDX-License-Identifier: Apache-2.0
"""Bounded content-addressed cache for deterministic H3 condition encodes."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Mapping, Protocol, Sequence, TypeVar
from urllib.parse import unquote, urlparse

import torch


_CACHE_SCHEMA = b"minimax-h3-condition-v3\0"
_REFERENCE_CACHE_SCHEMA = b"minimax-h3-reference-v1\0"


def _local_content_digest(uri: str) -> bytes | None:
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        path = Path(unquote(parsed.path)).expanduser().resolve()
    elif not parsed.scheme:
        path = Path(uri).expanduser().resolve()
    else:
        # Remote resources can change independently between digest and decode.
        # They remain correct by bypassing this process-local cache.
        return None
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"reference media changed while hashing: {path}")
    return digest.digest()


def condition_cache_keys(
    *,
    variant: str,
    prompt: str,
    references: Sequence[Mapping[str, Any]],
) -> tuple[str | None, str | None]:
    """Return full-condition and media-only keys from one content scan."""

    media_digest = hashlib.sha256(_REFERENCE_CACHE_SCHEMA)
    media_digest.update(variant.encode("utf-8"))
    for item in references:
        kind = str(item.get("type", item.get("kind", "")))
        uri = item.get("uri")
        if kind not in {"image", "video", "audio"} or not isinstance(uri, str):
            return None, None
        content = _local_content_digest(uri)
        if content is None:
            return None, None
        media_digest.update(b"\0")
        media_digest.update(kind.encode("ascii"))
        media_digest.update(b"\0")
        media_digest.update(content)
    media_key = media_digest.hexdigest()
    full_digest = hashlib.sha256(_CACHE_SCHEMA)
    full_digest.update(variant.encode("utf-8"))
    full_digest.update(b"\0")
    full_digest.update(prompt.encode("utf-8"))
    full_digest.update(b"\0")
    full_digest.update(media_key.encode("ascii"))
    return full_digest.hexdigest(), media_key


def condition_cache_key(
    *,
    variant: str,
    prompt: str,
    references: Sequence[Mapping[str, Any]],
) -> str | None:
    """Return a stable full-condition key, or ``None`` for remote URIs."""

    return condition_cache_keys(variant=variant, prompt=prompt, references=references)[
        0
    ]


def reference_cache_key(
    *,
    variant: str,
    references: Sequence[Mapping[str, Any]],
) -> str | None:
    """Return a prompt-independent key for encoded reference media."""

    return condition_cache_keys(variant=variant, prompt="", references=references)[1]


@dataclass(frozen=True, slots=True)
class H3CachedCondition:
    text_embeddings: torch.Tensor
    text_tags: torch.Tensor
    video_rows: torch.Tensor
    audio_rows: torch.Tensor
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        tensors = (
            self.text_embeddings,
            self.text_tags,
            self.video_rows,
            self.audio_rows,
        )
        if any(
            not isinstance(value, torch.Tensor) or value.device.type != "cpu"
            for value in tensors
        ):
            raise ValueError("cached H3 conditions must be CPU tensors")

    @property
    def nbytes(self) -> int:
        return sum(
            value.numel() * value.element_size()
            for value in (
                self.text_embeddings,
                self.text_tags,
                self.video_rows,
                self.audio_rows,
            )
        )


@dataclass(frozen=True, slots=True)
class H3CachedReference:
    video_rows: torch.Tensor
    audio_rows: torch.Tensor
    blocks: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, torch.Tensor) or value.device.type != "cpu"
            for value in (self.video_rows, self.audio_rows)
        ):
            raise ValueError("cached H3 references must be CPU tensors")

    @property
    def nbytes(self) -> int:
        return sum(
            value.numel() * value.element_size()
            for value in (self.video_rows, self.audio_rows)
        )


class _CacheValue(Protocol):
    @property
    def nbytes(self) -> int: ...


_ValueT = TypeVar("_ValueT", bound=_CacheValue)


class _BoundedCache(Generic[_ValueT]):
    """Thread-safe LRU with explicit entry and byte budgets."""

    def __init__(self, *, max_entries: int, max_bytes: int) -> None:
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("cache budgets cannot be negative")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, _ValueT] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str | None) -> _ValueT | None:
        if key is None or not self.max_entries or not self.max_bytes:
            return None
        with self._lock:
            value = self._entries.get(key)
            if value is not None:
                self._entries.move_to_end(key)
            return value

    def put(self, key: str | None, value: _ValueT) -> bool:
        if (
            key is None
            or not self.max_entries
            or not self.max_bytes
            or value.nbytes > self.max_bytes
        ):
            return False
        with self._lock:
            replaced = self._entries.pop(key, None)
            if replaced is not None:
                self._bytes -= replaced.nbytes
            self._entries[key] = value
            self._bytes += value.nbytes
            while len(self._entries) > self.max_entries or self._bytes > self.max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._bytes -= evicted.nbytes
        return True

    @property
    def resident_bytes(self) -> int:
        with self._lock:
            return self._bytes


class H3ConditionCache(_BoundedCache[H3CachedCondition]):
    """Bounded cache for prompt plus media condition tensors."""


class H3ReferenceCache(_BoundedCache[H3CachedReference]):
    """Bounded cache for prompt-independent reference latent tensors."""


__all__ = (
    "H3CachedCondition",
    "H3CachedReference",
    "H3ConditionCache",
    "H3ReferenceCache",
    "condition_cache_key",
    "condition_cache_keys",
    "reference_cache_key",
)
