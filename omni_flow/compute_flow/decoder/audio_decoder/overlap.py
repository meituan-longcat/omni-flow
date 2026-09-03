"""Reusable trimming and streaming overlap/crossfade helpers."""

from __future__ import annotations

import math

import torch


def crossfade(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    samples: int | None = None,
    equal_power: bool = False,
) -> torch.Tensor:
    """Blend the end of ``left`` with the start of ``right`` on the last axis."""

    if left.shape[:-1] != right.shape[:-1]:
        raise ValueError("crossfade inputs must have identical leading dimensions")
    overlap = min(left.shape[-1], right.shape[-1]) if samples is None else samples
    if overlap < 0:
        raise ValueError("samples must be >= 0")
    overlap = min(overlap, left.shape[-1], right.shape[-1])
    if overlap == 0:
        return torch.cat((left, right), dim=-1)
    position = torch.linspace(
        0.0, 1.0, overlap, device=left.device, dtype=left.dtype
    )
    if equal_power:
        fade_out = torch.cos(position * (math.pi / 2))
        fade_in = torch.sin(position * (math.pi / 2))
    else:
        fade_out = 1.0 - position
        fade_in = position
    shape = (1,) * (left.ndim - 1) + (overlap,)
    blended = left[..., -overlap:] * fade_out.reshape(shape)
    blended = blended + right[..., :overlap] * fade_in.reshape(shape)
    return torch.cat((left[..., :-overlap], blended, right[..., overlap:]), dim=-1)


def trim_left_context(
    pcm: torch.Tensor,
    *,
    context_frames: int,
    hop_length: int,
    expected_samples: int | None = None,
) -> torch.Tensor:
    """Remove codec left context and optionally cap the exact output length."""

    if context_frames < 0 or hop_length <= 0:
        raise ValueError("context_frames must be >= 0 and hop_length must be > 0")
    start = context_frames * hop_length
    result = pcm[..., start:]
    if expected_samples is not None:
        if expected_samples < 0:
            raise ValueError("expected_samples must be >= 0")
        result = result[..., :expected_samples]
    return result


class StreamingOverlapBuffer:
    """Hold one overlap tail and emit stable PCM as windows arrive."""

    def __init__(self, overlap_samples: int, *, equal_power: bool = False) -> None:
        if overlap_samples < 0:
            raise ValueError("overlap_samples must be >= 0")
        self.overlap_samples = overlap_samples
        self.equal_power = equal_power
        self._tail: torch.Tensor | None = None

    @property
    def pending_samples(self) -> int:
        return 0 if self._tail is None else self._tail.shape[-1]

    def push(self, pcm: torch.Tensor, *, final: bool = False) -> torch.Tensor:
        if pcm.ndim < 1:
            raise ValueError("PCM tensor must have at least one dimension")
        combined = pcm
        if self._tail is not None:
            combined = crossfade(
                self._tail,
                pcm,
                samples=self.overlap_samples,
                equal_power=self.equal_power,
            )
        if final or self.overlap_samples == 0:
            self._tail = None
            return combined
        keep = min(self.overlap_samples, combined.shape[-1])
        if keep == combined.shape[-1]:
            self._tail = combined
            return combined[..., :0]
        self._tail = combined[..., -keep:]
        return combined[..., :-keep]

    def flush(self) -> torch.Tensor | None:
        tail, self._tail = self._tail, None
        return tail

    def clear(self) -> None:
        self._tail = None
