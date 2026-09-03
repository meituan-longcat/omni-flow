# SPDX-License-Identifier: Apache-2.0
"""Lazy, optional bridge from SGLang to the backend-neutral model utilities.

Keep imports in this module so importing ``utils.modeling`` never makes SGLang
a dependency of encoder/decoder model definitions.
"""

from __future__ import annotations

import importlib
from typing import Type

import torch.nn as nn

from .parallel import TensorParallelContext

_LAYER_MODULES = {
    "ColumnParallelLinear": "sglang.srt.layers.linear",
    "MergedColumnParallelLinear": "sglang.srt.layers.linear",
    "QKVParallelLinear": "sglang.srt.layers.linear",
    "ReplicatedLinear": "sglang.srt.layers.linear",
    "RowParallelLinear": "sglang.srt.layers.linear",
    "VocabParallelEmbedding": "sglang.srt.layers.vocab_parallel_embedding",
    "ParallelLMHead": "sglang.srt.layers.vocab_parallel_embedding",
}


def get_layer(name: str) -> Type[nn.Module]:
    """Resolve a supported SGLang fused layer without eager SGLang imports."""
    try:
        module_name = _LAYER_MODULES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported SGLang layer: {name}") from exc
    module = importlib.import_module(module_name)
    return getattr(module, name)


def tensor_parallel_context() -> TensorParallelContext:
    """Adapt SGLang's initialized TP group to the generic context."""
    parallel_state = importlib.import_module("sglang.srt.distributed.parallel_state")
    group = parallel_state.get_tp_group()
    return TensorParallelContext(
        world_size=int(group.world_size),
        rank=int(group.rank_in_group),
        process_group=getattr(group, "device_group", None),
    )


__all__ = ["get_layer", "tensor_parallel_context"]
