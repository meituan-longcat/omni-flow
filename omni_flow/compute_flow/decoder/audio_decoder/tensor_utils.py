"""Tensor normalization helpers shared by model-specific decoder hooks."""

from __future__ import annotations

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
