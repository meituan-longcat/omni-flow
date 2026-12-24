# SPDX-License-Identifier: Apache-2.0
"""Base model contract shared by encoder and decoder implementations."""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Optional

import torch
import torch.nn as nn

from .parallel import TensorParallelContext
from .backend import tensor_parallel_context
from .weights import load_named_weights


class ParallelModule(nn.Module):
    """An ``nn.Module`` carrying an explicit tensor-parallel context.

    Subclasses still own model-specific key renames, fused-weight transforms
    and architecture semantics.  The base class supplies the common shard-aware
    copy path without tying encoder/decoder definitions to a serving backend.
    """

    def __init__(self, *, context: Optional[TensorParallelContext] = None) -> None:
        super().__init__()
        self.tp_context = tensor_parallel_context(context)

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]] | Mapping[str, torch.Tensor],
        *,
        strict: bool = True,
        name_mapper: Optional[Callable[[str], Optional[str]]] = None,
    ) -> set[str]:
        return load_named_weights(
            self,
            weights,
            strict=strict,
            name_mapper=name_mapper,
        )


__all__ = ["ParallelModule"]
