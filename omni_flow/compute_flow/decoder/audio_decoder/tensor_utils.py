"""Tensor normalization helpers shared by model-specific decoder hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def codes_codebook_first(
    value: Any,
    *,
    expected_codebooks: int,
    allow_semantic_row: bool = False,
) -> torch.Tensor:
    """Normalize ``[T, C]`` or ``[C, T]`` codes to CPU ``[C, T]``."""

    codes = torch.as_tensor(value, dtype=torch.long)
    if codes.ndim == 3 and codes.shape[0] == 1:
        codes = codes.squeeze(0)
    if codes.ndim != 2:
        raise ValueError(f"codec tokens must be rank 2, got {tuple(codes.shape)}")
    widths = {expected_codebooks}
    if allow_semantic_row:
        widths.add(expected_codebooks + 1)
    if codes.shape[0] not in widths and codes.shape[1] in widths:
        codes = codes.transpose(0, 1)
    if codes.shape[0] not in widths:
        raise ValueError(
            f"expected {sorted(widths)} codec rows, got {tuple(codes.shape)}"
        )
    return codes.detach().to(device="cpu", dtype=torch.long).contiguous()


def pcm_tensor(value: Any) -> torch.Tensor:
    """Normalize tensor/ndarray/list waveform to contiguous mono float PCM."""

    pcm = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    pcm = pcm.detach().float()
    while pcm.ndim > 1 and pcm.shape[0] == 1:
        pcm = pcm.squeeze(0)
    return pcm.reshape(-1)


@dataclass
class SlidingCodeWindow:
    """Request-owned causal left-context buffer for codebook-first [C, T] codes."""

    left_context_frames: int = 0
    retained: torch.Tensor | None = None
    total_frames: int = 0

    @property
    def context_frames(self) -> int:
        if self.retained is None or self.left_context_frames <= 0:
            return 0
        return min(int(self.retained.shape[1]), self.left_context_frames)

    @property
    def retained_codes(self) -> list[torch.Tensor]:
        return [] if self.retained is None else [self.retained]

    def build_window(self, current: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Return ``(window, context_frames)`` without mutating retained state."""

        retained = self.retained
        if retained is None or self.left_context_frames <= 0:
            return current, 0
        if retained.shape[1] > self.left_context_frames:
            retained = retained[:, -self.left_context_frames :]
        return torch.cat((retained, current), dim=1), int(retained.shape[1])

    def commit(self, current: torch.Tensor) -> None:
        """Advance state after a chunk completes."""

        self.total_frames += int(current.shape[1])
        if self.left_context_frames <= 0:
            self.retained = None
            return
        full = (
            current
            if self.retained is None
            else torch.cat((self.retained, current), dim=1)
        )
        self.retained = full[:, -self.left_context_frames :].contiguous()

    def clear(self) -> None:
        self.retained = None


def codec_graph_key(
    model_family: str,
    *,
    num_codebooks: int,
    batch_size: int,
    frames: int,
    dtype: torch.dtype,
):
    """Build the canonical audio-codec graph bucket key."""
    from omni_flow.compute_flow.decoder.graph import DecoderGraphBucket

    return DecoderGraphBucket(
        model_family,
        "audio_codec",
        batch_size,
        variant=(num_codebooks, frames, str(dtype)),
    )


def build_codec_graph_capture_specs(
    *,
    model_family: str,
    num_codebooks: int,
    device: torch.device,
    batch_sizes,
    frame_sizes,
    max_batch_size: int,
    dtype: torch.dtype = torch.long,
    tensor_name: str = "codes",
):
    """Build static ``[B, C, T]`` graph-capture specs for any accelerator device."""

    if device.type == "cpu":
        return ()
    from omni_flow.compute_flow.decoder.graph import DecoderGraphBucket
    from omni_flow.compute_flow.decoder.audio_decoder.base import AudioDecoderGraphSpec

    specs = []
    for batch_size in batch_sizes:
        if batch_size < 1 or batch_size > max_batch_size:
            continue
        for frames in frame_sizes:
            if frames < 1:
                continue
            codes = torch.zeros(
                batch_size,
                num_codebooks,
                frames,
                dtype=dtype,
                device=device,
            )
            key = codec_graph_key(
                model_family,
                num_codebooks=num_codebooks,
                batch_size=batch_size,
                frames=frames,
                dtype=codes.dtype,
            )
            specs.append(AudioDecoderGraphSpec(key, {tensor_name: codes}))
    return tuple(specs)
