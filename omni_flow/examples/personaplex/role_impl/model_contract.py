"""Contract required from the SGLang-side PersonaPlex model package.

Keeping this module free of SGLang imports lets unit tests validate model hook
outputs without starting an engine.  A model ``sample`` implementation should
return these tensors through RequestCache for every sampled live position.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from .protocol import (
    AUDIO_CODES_KEY,
    CODEBOOKS,
    MODEL_CODES_KEY,
    USER_CODES_KEY,
)


def validate_sample_tensors(
    values: Mapping[str, Any], *, batch_size: int, hidden_size: int
) -> None:
    expected = {
        USER_CODES_KEY: (batch_size, CODEBOOKS),
        MODEL_CODES_KEY: (batch_size, CODEBOOKS),
        AUDIO_CODES_KEY: (batch_size, CODEBOOKS),
        "history_input_embs": (batch_size, hidden_size),
    }
    for name, shape in expected.items():
        tensor = values.get(name)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"sample output {name!r} must be a torch.Tensor")
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"sample output {name!r} has shape {tuple(tensor.shape)}, "
                f"expected {shape}"
            )
    hashes = values.get("history_input_hash_ids")
    if not isinstance(hashes, torch.Tensor):
        raise TypeError("sample output 'history_input_hash_ids' must be a torch.Tensor")
    if hashes.numel() != batch_size:
        raise ValueError(
            "sample output 'history_input_hash_ids' must contain one value per row"
        )


__all__ = ["validate_sample_tensors"]
