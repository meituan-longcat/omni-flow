# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 packed row layout owned by the example runtime.

The layout is deliberately a value object.  It contains no model, scheduler,
process group, or mutable request state and can therefore be validated before
admission and reused by eager and optimized attention backends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .math import H3ShapePlan


class H3LayoutError(ValueError):
    """Raised when a packed H3 sequence cannot be represented safely."""


@dataclass(frozen=True, slots=True)
class H3PackedLayout:
    sequence_length: int
    used_length: int
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    video_update_mask: torch.Tensor
    audio_update_mask: torch.Tensor
    token_tags: torch.Tensor
    position_ids: torch.Tensor
    document_ids: torch.Tensor

    def __post_init__(self) -> None:
        if self.sequence_length <= 0 or self.used_length <= 0:
            raise H3LayoutError("packed lengths must be positive")
        if self.used_length > self.sequence_length or self.sequence_length % 64:
            raise H3LayoutError("packed sequence must be 64-row aligned")
        tensors = (
            self.video_indices,
            self.audio_indices,
            self.text_indices,
            self.video_update_mask,
            self.audio_update_mask,
            self.token_tags,
            self.position_ids,
            self.document_ids,
        )
        if not all(isinstance(value, torch.Tensor) for value in tensors):
            raise H3LayoutError("packed layout fields must be tensors")
        if self.token_tags.shape != (self.sequence_length,):
            raise H3LayoutError("token_tags must cover the padded sequence")
        if self.position_ids.shape != (self.sequence_length, 3):
            raise H3LayoutError("position_ids must have shape [sequence,3]")
        if self.document_ids.shape != (self.sequence_length,):
            raise H3LayoutError("document_ids must cover the padded sequence")
        if self.video_update_mask.shape != self.video_indices.shape:
            raise H3LayoutError("video update mask must cover all video rows")
        if self.audio_update_mask.shape != self.audio_indices.shape:
            raise H3LayoutError("audio update mask must cover all audio rows")


@dataclass(frozen=True, slots=True)
class H3ReferenceBlock:
    """One Ref2VA condition in the canonical execution plan.

    An image owns one visual latent plane, standalone audio owns audio rows,
    and a video may own both streams.  Keeping this metadata independent of
    the encoded tensors makes layout planning cheap and deterministic.
    """

    kind: str
    latent_t: int = 0
    latent_h: int = 0
    latent_w: int = 0
    audio_t: int = 0

    def __post_init__(self) -> None:
        if self.kind not in {"image", "audio", "video"}:
            raise H3LayoutError(f"unsupported Ref2VA reference kind: {self.kind!r}")
        values = (self.latent_t, self.latent_h, self.latent_w, self.audio_t)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise H3LayoutError("reference latent dimensions must be integers")
        if any(value < 0 for value in values):
            raise H3LayoutError("reference latent dimensions cannot be negative")
        has_visual = self.kind in {"image", "video"}
        if has_visual:
            if self.latent_t <= 0 or self.latent_h <= 0 or self.latent_w <= 0:
                raise H3LayoutError("visual reference dimensions must be positive")
            if self.latent_h % 2 or self.latent_w % 2:
                raise H3LayoutError("visual reference H/W must be divisible by two")
            if self.kind == "image" and self.latent_t != 1:
                raise H3LayoutError("image references must contain one latent frame")
        elif any((self.latent_t, self.latent_h, self.latent_w)):
            raise H3LayoutError("audio-only references cannot declare visual geometry")
        if self.kind == "audio" and self.audio_t <= 0:
            raise H3LayoutError("audio references require a positive latent length")

    @property
    def visual_rows(self) -> int:
        return self.latent_t * (self.latent_h // 2) * (self.latent_w // 2)

    @property
    def audio_rows(self) -> int:
        return 2 * self.audio_t


_POSITION_INTERPOLATION = 32.0
_TEMPORAL_GROUP = 5
_PIXEL_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_TEMPORAL_RESCALE = 5.0 / 3.0


def _spatial_axis(length: int, patch: int, sqrt_area: float) -> torch.Tensor:
    """Return the checkpoint's aspect-ratio-aware spatial RoPE coordinates."""

    count = length // patch
    if count <= 0:
        raise H3LayoutError("invalid spatial patch grid")
    ratio = float(length) / sqrt_area
    left = (1.0 - ratio) * 0.5
    right = left + ratio
    # The released model was trained with endpoint-exclusive coordinates and
    # a fixed interpolation factor.  Cell-centre coordinates are not
    # equivalent here: they change every layer's 3D rotary phase.
    values = np.linspace(left, right, count, endpoint=False, dtype=np.float64)
    return torch.from_numpy(values * _POSITION_INTERPOLATION)


def _temporal_spans(length: int) -> torch.Tensor:
    if length <= 0:
        raise H3LayoutError("temporal latent length must be positive")
    return torch.tensor(
        [
            _TEMPORAL_RESCALE
            * _PIXEL_FRAMES_PER_LATENT[index % _TEMPORAL_GROUP]
            for index in range(length)
        ],
        dtype=torch.float64,
    )


def _temporal_axis(length: int, origin: float) -> torch.Tensor:
    spans = _temporal_spans(length)
    return origin + torch.cat(
        (torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0))
    )


def build_fl2va_layout(
    shape: H3ShapePlan,
    *,
    text_tags: torch.Tensor,
    keyframe_indices: tuple[int, ...] = (),
) -> H3PackedLayout:
    """Build the T2VA/FL2VA dense packed sequence.

    Keyframes are complete latent spatial planes inserted ahead of target
    audio/video rows.  Only the first and last pixel frame are legal anchors.
    Padding is a separate attention document and is never visible to used rows.
    """

    if not isinstance(shape, H3ShapePlan):
        raise H3LayoutError("shape must be H3ShapePlan")
    if not isinstance(text_tags, torch.Tensor) or text_tags.ndim != 1:
        raise H3LayoutError("text_tags must be rank one")
    if text_tags.dtype != torch.long or text_tags.numel() <= 0:
        raise H3LayoutError("text_tags must be non-empty int64")
    keyframes = tuple(int(value) for value in keyframe_indices)
    legal = {0, shape.frames - 1}
    if len(keyframes) > 2 or len(set(keyframes)) != len(keyframes):
        raise H3LayoutError("FL2VA accepts at most two distinct keyframes")
    if any(value not in legal for value in keyframes):
        raise H3LayoutError("FL2VA keyframes must be first and/or last frame")

    text_rows = int(text_tags.numel())
    spatial_rows = (shape.video_latent_h // 2) * (shape.video_latent_w // 2)
    condition_rows = len(keyframes) * spatial_rows
    audio_rows = shape.audio_tokens
    target_video_rows = shape.video_tokens
    used = text_rows + condition_rows + audio_rows + target_video_rows
    sequence = int(math.ceil(used / 64) * 64)

    text_start = 0
    condition_start = text_rows
    audio_start = condition_start + condition_rows
    target_start = audio_start + audio_rows
    if condition_rows:
        video_indices = torch.cat(
            (
                torch.arange(condition_start, audio_start),
                torch.arange(target_start, target_start + target_video_rows),
            )
        )
    else:
        video_indices = torch.arange(target_start, target_start + target_video_rows)
    audio_indices = torch.arange(audio_start, audio_start + audio_rows)
    text_indices = torch.arange(text_start, text_rows)
    video_update = torch.zeros(video_indices.numel(), dtype=torch.bool)
    video_update[condition_rows:] = True
    audio_update = torch.ones(audio_rows, dtype=torch.bool)

    tags = torch.full((sequence,), -1, dtype=torch.long)
    tags[text_indices] = text_tags
    tags[video_indices] = 0
    tags[audio_indices] = 2

    positions = torch.zeros((sequence, 3), dtype=torch.float64)
    positions[text_indices, 0] = torch.arange(text_rows, dtype=torch.float64)
    sqrt_area = math.sqrt(shape.video_latent_h * shape.video_latent_w)
    h_axis = _spatial_axis(shape.video_latent_h, 2, sqrt_area)
    w_axis = _spatial_axis(shape.video_latent_w, 2, sqrt_area)
    hh, ww = torch.meshgrid(h_axis, w_axis, indexing="ij")
    spatial = torch.stack((hh.flatten(), ww.flatten()), dim=-1)
    target_t = _temporal_axis(shape.video_latent_t, float(text_rows))
    target_grid = torch.empty((shape.video_latent_t, spatial_rows, 3), dtype=torch.float64)
    target_grid[..., 0] = target_t[:, None]
    target_grid[..., 1:] = spatial[None]
    positions[target_start : target_start + target_video_rows] = target_grid.reshape(-1, 3)
    for index, pixel_frame in enumerate(keyframes):
        start = condition_start + index * spatial_rows
        # A last-frame condition is anchored at the last pixel-frame span,
        # not at the origin of the last latent token.
        temporal = (
            float(text_rows)
            if pixel_frame == 0
            else float(text_rows)
            + float(_temporal_spans(shape.video_latent_t).sum())
            - _TEMPORAL_RESCALE
        )
        positions[start : start + spatial_rows, 0] = temporal
        positions[start : start + spatial_rows, 1:] = spatial
    audio_steps = shape.audio_latent_t
    audio_time = text_rows + torch.arange(audio_steps, dtype=torch.float64)
    positions[audio_indices, 0] = audio_time.repeat(2)
    positions[audio_indices[:audio_steps], 2] = w_axis[0]
    positions[audio_indices[audio_steps:], 2] = w_axis[-1]

    # A compact document vector is lowered to cu_seqlens or a backend mask.
    # Never materialize an O(sequence^2) boolean tensor at admission time.
    documents = torch.zeros(sequence, dtype=torch.int32)
    documents[used:] = 1
    return H3PackedLayout(
        sequence,
        used,
        video_indices.long(),
        audio_indices.long(),
        text_indices.long(),
        video_update,
        audio_update,
        tags,
        positions,
        documents,
    )


def _visual_grid(block: H3ReferenceBlock, origin: float) -> torch.Tensor:
    sqrt_area = math.sqrt(block.latent_h * block.latent_w)
    h_axis = _spatial_axis(block.latent_h, 2, sqrt_area)
    w_axis = _spatial_axis(block.latent_w, 2, sqrt_area)
    hh, ww = torch.meshgrid(h_axis, w_axis, indexing="ij")
    spatial = torch.stack((hh.flatten(), ww.flatten()), dim=-1)
    result = torch.empty(
        (block.latent_t, spatial.shape[0], 3), dtype=torch.float64
    )
    result[..., 0] = _temporal_axis(block.latent_t, origin)[:, None]
    result[..., 1:] = spatial[None]
    return result.reshape(-1, 3)


def _visual_span(block: H3ReferenceBlock) -> float:
    return float(_temporal_spans(block.latent_t).sum())


def build_ref2va_layout(
    shape: H3ShapePlan,
    *,
    text_tags: torch.Tensor,
    references: tuple[H3ReferenceBlock, ...],
) -> H3PackedLayout:
    """Build Ref2VA's ordered heterogeneous reference layout.

    The packed sequence is ``text, references..., target audio, target video``.
    Reference video/audio rows are immutable; only target rows participate in
    Euler updates.  A video and its embedded audio share one temporal origin.
    """

    if not isinstance(shape, H3ShapePlan):
        raise H3LayoutError("shape must be H3ShapePlan")
    if not isinstance(text_tags, torch.Tensor) or text_tags.ndim != 1:
        raise H3LayoutError("text_tags must be rank one")
    if text_tags.dtype != torch.long or text_tags.numel() <= 0:
        raise H3LayoutError("text_tags must be non-empty int64")
    references = tuple(references)
    if not references or not all(isinstance(item, H3ReferenceBlock) for item in references):
        raise H3LayoutError("Ref2VA requires typed reference blocks")
    if not any(item.visual_rows for item in references):
        raise H3LayoutError("Ref2VA requires an image or video reference")

    text_rows = int(text_tags.numel())
    ref_visual_rows = sum(item.visual_rows for item in references)
    ref_audio_rows = sum(item.audio_rows for item in references)
    used = (
        text_rows
        + ref_visual_rows
        + ref_audio_rows
        + shape.audio_tokens
        + shape.video_tokens
    )
    sequence = int(math.ceil(used / 64) * 64)
    tags = torch.full((sequence,), -1, dtype=torch.long)
    positions = torch.zeros((sequence, 3), dtype=torch.float64)
    documents = torch.zeros(sequence, dtype=torch.int32)
    documents[used:] = 1

    text_indices = torch.arange(text_rows, dtype=torch.long)
    tags[text_indices] = text_tags
    positions[text_indices, 0] = torch.arange(text_rows, dtype=torch.float64)

    cursor = text_rows
    temporal_origin = float(text_rows)
    visual_parts: list[torch.Tensor] = []
    audio_parts: list[torch.Tensor] = []
    for block in references:
        if block.audio_rows:
            indices = torch.arange(cursor, cursor + block.audio_rows, dtype=torch.long)
            audio_parts.append(indices)
            tags[indices] = 2
            time = temporal_origin + torch.arange(block.audio_t, dtype=torch.float64)
            positions[indices, 0] = time.repeat(2)
            if block.visual_rows:
                sqrt_area = math.sqrt(block.latent_h * block.latent_w)
                w_axis = _spatial_axis(block.latent_w, 2, sqrt_area)
                positions[indices[: block.audio_t], 2] = w_axis[0]
                positions[indices[block.audio_t :], 2] = w_axis[-1]
            cursor += block.audio_rows
        if block.visual_rows:
            indices = torch.arange(cursor, cursor + block.visual_rows, dtype=torch.long)
            visual_parts.append(indices)
            tags[indices] = 0
            positions[indices] = _visual_grid(block, temporal_origin)
            cursor += block.visual_rows
        if block.kind == "image":
            temporal_origin += 1.0
        elif block.kind == "audio":
            temporal_origin += float(block.audio_t)
        else:
            temporal_origin += max(float(block.audio_t), _visual_span(block))

    target_audio_indices = torch.arange(
        cursor, cursor + shape.audio_tokens, dtype=torch.long
    )
    cursor += shape.audio_tokens
    target_video_indices = torch.arange(
        cursor, cursor + shape.video_tokens, dtype=torch.long
    )
    cursor += shape.video_tokens
    if cursor != used:
        raise AssertionError("Ref2VA layout accounting mismatch")

    tags[target_audio_indices] = 2
    tags[target_video_indices] = 0
    target_audio_time = temporal_origin + torch.arange(
        shape.audio_latent_t, dtype=torch.float64
    )
    positions[target_audio_indices, 0] = target_audio_time.repeat(2)
    target_sqrt_area = math.sqrt(shape.video_latent_h * shape.video_latent_w)
    target_w_axis = _spatial_axis(
        shape.video_latent_w, 2, target_sqrt_area
    )
    positions[target_audio_indices[: shape.audio_latent_t], 2] = target_w_axis[0]
    positions[target_audio_indices[shape.audio_latent_t :], 2] = target_w_axis[-1]
    target_block = H3ReferenceBlock(
        "video",
        latent_t=shape.video_latent_t,
        latent_h=shape.video_latent_h,
        latent_w=shape.video_latent_w,
    )
    positions[target_video_indices] = _visual_grid(target_block, temporal_origin)

    video_indices = torch.cat((*visual_parts, target_video_indices))
    audio_indices = torch.cat((*audio_parts, target_audio_indices))
    video_update = torch.zeros(video_indices.numel(), dtype=torch.bool)
    video_update[ref_visual_rows:] = True
    audio_update = torch.zeros(audio_indices.numel(), dtype=torch.bool)
    audio_update[ref_audio_rows:] = True
    return H3PackedLayout(
        sequence,
        used,
        video_indices,
        audio_indices,
        text_indices,
        video_update,
        audio_update,
        tags,
        positions,
        documents,
    )


__all__ = (
    "H3LayoutError",
    "H3PackedLayout",
    "H3ReferenceBlock",
    "build_fl2va_layout",
    "build_ref2va_layout",
)
