# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral segment visibility for full, causal and chunk attention."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..identity import FrozenParams, stable_digest


class AttentionLayoutError(ValueError):
    """Raised when segment visibility is ambiguous or future-leaking."""


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise AttentionLayoutError(f"{name} must be a non-empty token")
    return value


class WithinSegmentVisibility(str, Enum):
    NONE = "none"
    CAUSAL = "causal"
    FULL = "full"


@dataclass(frozen=True, slots=True)
class AttentionSegment:
    segment_id: str
    role: str
    length: int
    query: bool
    visible_segments: tuple[str, ...]
    within_segment: WithinSegmentVisibility
    position_offset: int = 0
    atomic: bool = False
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _token(self.segment_id, "segment_id")
        object.__setattr__(self, "role", _token(self.role, "role").lower())
        if (
            isinstance(self.length, bool)
            or not isinstance(self.length, int)
            or self.length <= 0
        ):
            raise AttentionLayoutError("segment length must be positive")
        if not isinstance(self.query, bool) or not isinstance(self.atomic, bool):
            raise AttentionLayoutError("query and atomic must be bools")
        visible = tuple(self.visible_segments)
        if not all(isinstance(item, str) and item for item in visible):
            raise AttentionLayoutError("visible_segments entries must be non-empty")
        if len(set(visible)) != len(visible):
            raise AttentionLayoutError("visible_segments contains duplicates")
        object.__setattr__(self, "visible_segments", visible)
        if not isinstance(self.within_segment, WithinSegmentVisibility):
            object.__setattr__(
                self,
                "within_segment",
                WithinSegmentVisibility(self.within_segment),
            )
        if not self.query and self.within_segment is not WithinSegmentVisibility.NONE:
            raise AttentionLayoutError("non-query segment requires within_segment=none")
        if self.query and self.within_segment is WithinSegmentVisibility.NONE:
            raise AttentionLayoutError(
                "query segment requires within-segment visibility"
            )
        if self.atomic and self.within_segment is not WithinSegmentVisibility.FULL:
            raise AttentionLayoutError(
                "atomic segment requires full internal visibility"
            )
        if (
            isinstance(self.position_offset, bool)
            or not isinstance(self.position_offset, int)
            or self.position_offset < 0
        ):
            raise AttentionLayoutError("position_offset must be non-negative")
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    def to_dict(self) -> dict[str, object]:
        return {
            "segment_id": self.segment_id,
            "role": self.role,
            "length": self.length,
            "query": self.query,
            "visible_segments": list(self.visible_segments),
            "within_segment": self.within_segment.value,
            "position_offset": self.position_offset,
            "atomic": self.atomic,
            "metadata": self.metadata.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class AttentionLayout:
    layout_id: str
    mask_version: str
    position_scheme: str
    segments: tuple[AttentionSegment, ...]
    allow_future_segment_visibility: bool = False
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _token(self.layout_id, "layout_id")
        _token(self.mask_version, "mask_version")
        _token(self.position_scheme, "position_scheme")
        segments = tuple(self.segments)
        if not segments or not all(
            isinstance(item, AttentionSegment) for item in segments
        ):
            raise AttentionLayoutError("segments must contain AttentionSegment")
        ids = tuple(item.segment_id for item in segments)
        if len(set(ids)) != len(ids):
            raise AttentionLayoutError("segments contains duplicate segment_id")
        if not any(item.query for item in segments):
            raise AttentionLayoutError("layout requires at least one query segment")
        if not isinstance(self.allow_future_segment_visibility, bool):
            raise AttentionLayoutError("allow_future_segment_visibility must be a bool")
        order = {segment_id: index for index, segment_id in enumerate(ids)}
        for index, segment in enumerate(segments):
            unknown = set(segment.visible_segments) - set(ids)
            if unknown:
                raise AttentionLayoutError(
                    f"segment {segment.segment_id!r} sees unknown segments: {sorted(unknown)!r}"
                )
            if segment.query and segment.segment_id not in segment.visible_segments:
                raise AttentionLayoutError(
                    "query segment must include itself in visibility"
                )
            if not self.allow_future_segment_visibility and any(
                order[target] > index for target in segment.visible_segments
            ):
                raise AttentionLayoutError(
                    f"segment {segment.segment_id!r} can see a future segment"
                )
        object.__setattr__(self, "segments", segments)
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/attention-layout", self.to_dict())

    @property
    def total_tokens(self) -> int:
        return sum(item.length for item in self.segments)

    @property
    def query_tokens(self) -> int:
        return sum(item.length for item in self.segments if item.query)

    @property
    def atomic_ranges(self) -> tuple[tuple[int, int], ...]:
        result: list[tuple[int, int]] = []
        offset = 0
        for segment in self.segments:
            if segment.atomic:
                result.append((offset, offset + segment.length))
            offset += segment.length
        return tuple(result)

    def visible(self, query_token: int, key_token: int) -> bool:
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (query_token, key_token)
        ):
            raise AttentionLayoutError("token indexes must be integers")
        if (
            not 0 <= query_token < self.total_tokens
            or not 0 <= key_token < self.total_tokens
        ):
            raise AttentionLayoutError("token index is outside attention layout")
        query_segment, query_local = self._locate(query_token)
        key_segment, key_local = self._locate(key_token)
        if (
            not query_segment.query
            or key_segment.segment_id not in query_segment.visible_segments
        ):
            return False
        if key_segment.segment_id != query_segment.segment_id:
            return True
        if query_segment.within_segment is WithinSegmentVisibility.FULL:
            return True
        return key_local <= query_local

    def _locate(self, token: int) -> tuple[AttentionSegment, int]:
        offset = 0
        for segment in self.segments:
            if token < offset + segment.length:
                return segment, token - offset
            offset += segment.length
        raise AttentionLayoutError("token index is outside attention layout")

    def to_dict(self) -> dict[str, object]:
        return {
            "layout_id": self.layout_id,
            "mask_version": self.mask_version,
            "position_scheme": self.position_scheme,
            "segments": [item.to_dict() for item in self.segments],
            "allow_future_segment_visibility": self.allow_future_segment_visibility,
            "metadata": self.metadata.to_dict(),
        }


def block_causal_layout(
    *,
    condition_tokens: int,
    history_tokens: int,
    current_tokens: int,
    current_within: WithinSegmentVisibility = WithinSegmentVisibility.FULL,
    position_offset: int = 0,
) -> AttentionLayout:
    values = (condition_tokens, history_tokens, current_tokens)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in values
    ):
        raise AttentionLayoutError("block-causal lengths must be non-negative integers")
    if current_tokens == 0:
        raise AttentionLayoutError("block-causal layout requires current tokens")
    segments: list[AttentionSegment] = []
    visible: list[str] = []
    if condition_tokens:
        segments.append(
            AttentionSegment(
                "condition",
                "condition",
                condition_tokens,
                False,
                (),
                WithinSegmentVisibility.NONE,
            )
        )
        visible.append("condition")
    if history_tokens:
        segments.append(
            AttentionSegment(
                "history",
                "history",
                history_tokens,
                False,
                (),
                WithinSegmentVisibility.NONE,
            )
        )
        visible.append("history")
    visible.append("current")
    segments.append(
        AttentionSegment(
            "current",
            "current_chunk",
            current_tokens,
            True,
            tuple(visible),
            current_within,
            position_offset=position_offset,
            atomic=current_within is WithinSegmentVisibility.FULL,
        )
    )
    return AttentionLayout(
        "block_causal",
        "block_causal/v1",
        "absolute",
        tuple(segments),
    )


__all__ = (
    "AttentionLayout",
    "AttentionLayoutError",
    "AttentionSegment",
    "WithinSegmentVisibility",
    "block_causal_layout",
)
