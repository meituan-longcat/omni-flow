# SPDX-License-Identifier: Apache-2.0
"""Narrow facade over the installed SGLang layer API used by TTS models."""

from __future__ import annotations

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.communicator import LayerCommunicator, LayerScatterModes
from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.moe.utils import RoutingMethodType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.rotary_embedding import MRotaryEmbedding, get_rope
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding


__all__ = [
    "AttentionType",
    "FusedMoE",
    "LayerCommunicator",
    "LayerScatterModes",
    "MergedColumnParallelLinear",
    "MRotaryEmbedding",
    "QKVParallelLinear",
    "QuantizationConfig",
    "RadixAttention",
    "ReplicatedLinear",
    "RMSNorm",
    "RoutingMethodType",
    "RowParallelLinear",
    "SiluAndMul",
    "StandardTopKOutput",
    "TopK",
    "VocabParallelEmbedding",
    "get_attention_tp_rank",
    "get_attention_tp_size",
    "get_layer_id",
    "get_moe_a2a_backend",
    "get_moe_impl_class",
    "get_rope",
    "should_use_flashinfer_cutlass_moe_fp4_allgather",
]
