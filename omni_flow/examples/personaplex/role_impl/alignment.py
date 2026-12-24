"""Moshi two-row history and Mimi acoustic delay alignment.

One live frame occupies one temporal/KV position.  User and model codes are
separate fields on that position; they are never concatenated into two token
positions.  Acoustic codebook 0 is synchronous while codebooks 1..7 are
delayed by one frame.
"""

from __future__ import annotations

import torch


def code_row(value: torch.Tensor, *, width: int = 8, name: str = "codes") -> torch.Tensor:
    # Mimi must own the codec row instead of retaining a borrowed transport
    # slot. Moshi's cross-frame alignment state lives in the native service.
    value = torch.as_tensor(value, dtype=torch.long).detach().cpu()
    if value.numel() != width:
        raise ValueError(f"{name} must contain exactly {width} codes")
    return value.reshape(width).clone().contiguous()


__all__ = ["code_row"]
