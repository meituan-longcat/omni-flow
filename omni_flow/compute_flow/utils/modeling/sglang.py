# SPDX-License-Identifier: Apache-2.0
"""SGLang implementation of the common numerical model contracts.

All SGLang basic-layer imports are resolved here. Engine ownership and resource
lifetimes remain outside this mapping; standalone towers bind explicit groups.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Type

import torch.nn as nn

from omni_flow.compute_flow.utils.modeling.backend import NumericalModelBackend
from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext

_LAYER_MODULES = {
    "RMSNorm": "sglang.srt.layers.layernorm",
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


class SglangModelBackend(NumericalModelBackend):
    """SGLang numerical components with explicitly owned parallel handles.

    Encoder/decoder groups are supplied by their deployment adapter. They do
    not require an SRT Engine or mutation of its process-global TP singleton.
    Runtime-coupled paged-attention models bind SRT layer globals once in their
    dedicated compute process; those globals must never be temporarily swapped.
    """
    name = 'sglang'

    @staticmethod
    def shared_weights_default():
        # The .21 legacy get_global_server_args accessor deliberately raises;
        # use the resolved policy leaf and retain the prior request-cache default.
        from sglang.srt.runtime_context import get_context
        try:
            return bool(get_context().config_leaf("enable_request_cache"))
        except ValueError:
            return False  # Standalone numerical construction has no SRT runtime.

    def layer(self, operation):
        return get_layer(operation)


MODEL_BACKEND = SglangModelBackend()




def linear_partition(context):
    """Lower an explicit shared TP context without consulting SRT global groups."""
    from sglang.srt.layers.linear import LinearPartition
    return LinearPartition(context.rank, context.world_size)


def packed_prefill_available(device):
    """Dependency availability only; never select a serving engine."""
    if device.type != "cuda":
        return False
    try:
        return all(importlib.util.find_spec(name) is not None for name in ("triton", "sglang"))
    except (ImportError, ValueError):
        return False


def packed_prefill_attention(query, key, value, starts, lengths, max_length, *, causal):
    """Return packed attention output using SGLang's current kernel call ABI.

    Inputs and sequence metadata are prepared by the shared attention contract.
    The adapter owns the output-buffer convention and tensor-device launch guard.
    """
    import torch
    from sglang.kernels.ops.attention.prefill_attention import context_attention_fwd
    with torch.cuda.device(query.device):
        output = torch.empty_like(query)
        context_attention_fwd(query, key, value, output, starts, lengths,
                              max_length, is_causal=causal)
    return output
