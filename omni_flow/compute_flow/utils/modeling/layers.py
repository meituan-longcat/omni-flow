# SPDX-License-Identifier: Apache-2.0
"""SGLang tensor APIs with explicitly bound parallel groups."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .parallel import TensorParallelContext
from .weights import mark_parameter_shard
from .backend import tensor_parallel_context
from .sglang import get_layer, linear_partition

_SglangRMSNorm = get_layer("RMSNorm")
_SglangColumnParallelLinear = get_layer("ColumnParallelLinear")
_SglangRowParallelLinear = get_layer("RowParallelLinear")
_SglangVocabParallelEmbedding = get_layer("VocabParallelEmbedding")


def _device_scope(device):
    return torch.device(device) if device is not None else nullcontext()


def _context(value: Optional[TensorParallelContext]) -> TensorParallelContext:
    return tensor_parallel_context(value)


def rms_norm(
    hidden_states: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    *,
    eps_outside_sqrt: bool = False,
    cast_weight_fp32: bool = False,
    cast_normalized_before_weight: bool = False,
) -> torch.Tensor:
    """Native RMSNorm primitive for uncommon numerical/checkpoint variants."""

    input_dtype = hidden_states.dtype
    fp32_states = hidden_states.float()
    variance = fp32_states.pow(2).mean(dim=-1, keepdim=True)
    if eps_outside_sqrt:
        normalized = fp32_states / (torch.sqrt(variance) + eps)
    else:
        normalized = fp32_states * torch.rsqrt(variance + eps)
    if weight is None:
        return normalized.to(input_dtype)
    if cast_weight_fp32:
        return (weight.float() * normalized).to(input_dtype)
    if cast_normalized_before_weight:
        # Llama-family reference implementations round the normalized value
        # back to the activation dtype before applying the learned weight.
        # This is observably different from a mixed BF16/FP32 multiply for
        # high-dynamic-range multimodal residual streams.
        return weight * normalized.to(input_dtype)
    return (weight * normalized).to(input_dtype)


def _prepare_rms_norm_inputs(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    post_residual_addition: Optional[torch.Tensor],
    hidden_size: int,
) -> tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Size,
]:
    """Flatten ``[..., hidden]`` inputs for two-dimensional fused kernels."""

    if hidden_states.ndim == 0:
        raise ValueError("RMSNorm requires at least one tensor dimension")
    if hidden_states.shape[-1] != hidden_size:
        raise ValueError(
            f"Expected hidden_size to be {hidden_size}, but found: "
            f"{hidden_states.shape[-1]}"
        )

    original_shape = hidden_states.shape

    def flatten_optional(
        value: Optional[torch.Tensor], name: str
    ) -> Optional[torch.Tensor]:
        if value is None:
            return None
        try:
            value = value.expand(original_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"{name} must be broadcastable to shape {tuple(original_shape)}, "
                f"but found: {tuple(value.shape)}"
            ) from exc
        return value.reshape(-1, hidden_size).contiguous()

    flattened_residual = flatten_optional(residual, "residual")
    return (
        hidden_states.reshape(-1, hidden_size).contiguous(),
        flattened_residual,
        (
            flatten_optional(post_residual_addition, "post_residual_addition")
            if flattened_residual is not None
            else None
        ),
        original_shape,
    )


def _restore_rms_norm_shape(output, shape: torch.Size):
    if isinstance(output, tuple):
        return tuple(value.reshape(shape) for value in output)
    return output.reshape(shape)


def _requires_native_rms_norm(hidden_states: torch.Tensor) -> bool:
    """Whether a platform-fused RMSNorm is unsuitable for this input."""

    return hidden_states.device.type == "cpu" or hidden_states.dtype not in (
        torch.float16,
        torch.bfloat16,
    )



class RMSNorm(_SglangRMSNorm):
    """Stable RMSNorm API using SGLang kernels."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
        *,
        device=None,
        dtype=None,
        cast_weight_fp32: bool = False,
        eps_outside_sqrt: bool = False,
    ) -> None:
        super().__init__(
            hidden_size,
            eps=eps,
            has_weight=elementwise_affine,
            weight_dtype=dtype,
        )
        self.hidden_size = hidden_size
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.cast_weight_fp32 = cast_weight_fp32
        self.eps_outside_sqrt = eps_outside_sqrt
        if elementwise_affine:
            self.weight = nn.Parameter(self.weight.to(device=device, dtype=dtype))
        else:
            # SGLang keeps the no-affine identity weight as a plain tensor.
            # Register it as a non-persistent buffer so Module.to() moves it
            # with the layer without adding a key to compatible checkpoints.
            weight = self.weight.to(device=device, dtype=dtype)
            del self.weight
            self.register_buffer("weight", weight, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ):
        (
            flattened,
            flattened_residual,
            flattened_post_residual,
            original_shape,
        ) = _prepare_rms_norm_inputs(
            hidden_states,
            residual,
            post_residual_addition,
            self.hidden_size,
        )

        if not self.eps_outside_sqrt and not self.cast_weight_fp32:
            # Fused residual kernels require a common activation dtype. Keep
            # mixed residual semantics in the selected engine's native path.
            mixed_residual = any(value is not None and value.dtype != hidden_states.dtype
                                 for value in (residual, post_residual_addition))
            if _requires_native_rms_norm(hidden_states) or mixed_residual:
                output = super().forward_native(
                    flattened,
                    flattened_residual,
                    flattened_post_residual,
                )
            else:
                output = super().forward(
                    flattened,
                    flattened_residual,
                    flattened_post_residual,
                )
            return _restore_rms_norm_shape(output, original_shape)

        input_dtype = hidden_states.dtype
        if flattened_residual is not None:
            merged = flattened.float() + flattened_residual.float()
            if flattened_post_residual is not None:
                merged = merged + flattened_post_residual.float()
            flattened_residual = merged.to(input_dtype)
            flattened = merged
        output = rms_norm(
            flattened,
            self.weight,
            self.variance_epsilon,
            eps_outside_sqrt=self.eps_outside_sqrt,
            cast_weight_fp32=self.cast_weight_fp32,
        ).to(input_dtype)
        result = (
            output
            if flattened_residual is None
            else (output, flattened_residual)
        )
        return _restore_rms_norm_shape(result, original_shape)

class ColumnParallelLinear(_SglangColumnParallelLinear):
    """Linear whose output features are split across TP ranks."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        context: Optional[TensorParallelContext] = None,
        gather_output: bool = False,
        output_parts: Sequence[int] = (),
        device=None,
        dtype=None,
    ) -> None:
        self.context = _context(context)
        self.in_features = in_features
        self.out_features = out_features
        parts = tuple(output_parts)
        if parts and sum(parts) != out_features:
            raise ValueError("output_parts must sum to out_features")
        sizes = parts or (out_features,)
        if any(size % self.context.world_size for size in sizes):
            raise ValueError("every output partition must be divisible by TP size")
        self.local_out_features = sum(size // self.context.world_size for size in sizes)
        self.output_parts = parts
        self.output_sizes = list(sizes)
        with _device_scope(device):
            super().__init__(in_features, out_features, bias=bias,
                gather_output=False, params_dtype=dtype, output_sizes=list(sizes),
                parallel_group=linear_partition(self.context))
        self.gather_output = gather_output
        mark_parameter_shard(self.weight, dim=0, context=self.context, parts=parts)
        if self.bias is not None:
            mark_parameter_shard(self.bias, dim=0, context=self.context, parts=parts)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.quant_method.apply(self, inputs, self.bias)
        if self.gather_output:
            output = self.context.all_gather(output, dim=-1)
            if self.output_parts and self.context.enabled:
                # Gather produces rank-major packed shards; callers expect
                # checkpoint part order (all Q, then all K, then all V).
                rank_parts = [part.split(
                    [size // self.context.world_size for size in self.output_parts],
                    dim=-1) for part in output.split(self.local_out_features, dim=-1)]
                output = torch.cat([rank_parts[rank][part]
                    for part in range(len(self.output_parts))
                    for rank in range(self.context.world_size)], dim=-1)
        return output


class RowParallelLinear(_SglangRowParallelLinear):
    """Linear whose input features are split across TP ranks."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        context: Optional[TensorParallelContext] = None,
        input_is_parallel: bool = False,
        reduce_results: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        self.context = _context(context)
        if in_features % self.context.world_size:
            raise ValueError("in_features must be divisible by TP size")
        self.in_features = in_features
        self.local_in_features = in_features // self.context.world_size
        self.out_features = out_features
        with _device_scope(device):
            super().__init__(in_features, out_features, bias=bias,
                input_is_parallel=input_is_parallel, reduce_results=reduce_results,
                params_dtype=dtype,
                parallel_group=linear_partition(self.context))
        mark_parameter_shard(self.weight, dim=1, context=self.context)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Preserve the fused bias epilogue for TP=1. For TP>1 the public
        # contract adds bias after reduction; SRT's global group is not used.
        if self.context.world_size == 1:
            return self.quant_method.apply(self, inputs, self.bias)
        local_inputs = (
            inputs if self.input_is_parallel else self.context.split(inputs, dim=-1)
        )
        output = self.quant_method.apply(self, local_inputs, None)
        if self.reduce_results:
            output = self.context.all_reduce(output)
            if self.bias is not None:
                output = output + self.bias
        elif self.bias is not None:
            raise RuntimeError("bias requires reduce_results=True")
        return output


class VocabParallelEmbedding(_SglangVocabParallelEmbedding):
    """Embedding table split on vocabulary rows with all-reduced outputs."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        context: Optional[TensorParallelContext] = None,
        padding_idx: Optional[int] = None,
        device=None,
        dtype=None,
    ) -> None:
        self.context = _context(context)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padded_num_embeddings = (
            (num_embeddings + self.context.world_size - 1)
            // self.context.world_size
            * self.context.world_size
        )
        self.local_num_embeddings = (
            self.padded_num_embeddings // self.context.world_size
        )
        self.vocab_start = self.context.rank * self.local_num_embeddings
        self.vocab_end = self.vocab_start + self.local_num_embeddings
        self.padding_idx = padding_idx
        # SGLang constructs the final local parameter. Explicit collectives
        # below allow standalone towers without the SRT global TP singleton.
        with _device_scope(device):
            super().__init__(self.local_num_embeddings, embedding_dim,
                params_dtype=dtype, padding_size=1, enable_tp=False)
        self.num_embeddings = num_embeddings
        # Padded vocab needs a specialized loader, installed below.
        mark_parameter_shard(self.weight, dim=0, context=self.context)
        self.weight._omni_flow_vocab_size = num_embeddings
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outside = (inputs < self.vocab_start) | (inputs >= self.vocab_end)
        local = (inputs - self.vocab_start).masked_fill(outside, 0)
        output = self.quant_method.embedding(self, local)
        output = output.masked_fill(outside.unsqueeze(-1), 0)
        return self.context.all_reduce(output)


class ParallelLMHead(VocabParallelEmbedding):
    """Vocabulary-sharded output projection for generic model definitions.

    Unlike serving-runtime LM heads whose weight is consumed by a separate
    sampler, this module has a normal forward.  It returns local padded logits
    by default or gathers and trims them to ``num_embeddings`` when requested.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        *,
        context: Optional[TensorParallelContext] = None,
        gather_output: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            num_embeddings,
            embedding_dim,
            context=context,
            device=device,
            dtype=dtype,
        )
        self.gather_output = gather_output
        if bias:
            self.bias = nn.Parameter(
                torch.zeros(self.local_num_embeddings, device=device, dtype=dtype)
            )
            mark_parameter_shard(self.bias, dim=0, context=self.context)
            self.bias._omni_flow_vocab_size = num_embeddings
        else:
            self.register_parameter("bias", None)

    def tie_weights(self, embedding: VocabParallelEmbedding) -> "ParallelLMHead":
        """Share the rank-local parameter object with a compatible embedding."""
        if self.num_embeddings != embedding.num_embeddings:
            raise ValueError("LM head and embedding vocabulary sizes differ")
        if self.embedding_dim != embedding.embedding_dim:
            raise ValueError("LM head and embedding dimensions differ")
        if self.context != embedding.context:
            raise ValueError("LM head and embedding TP contexts differ")
        self.weight = embedding.weight
        return self

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.quant_method.apply(self, hidden_states, self.bias)
        if self.gather_output:
            logits = self.context.all_gather(logits, dim=-1)
            logits = logits[..., : self.num_embeddings]
        return logits


__all__ = [
    "ColumnParallelLinear",
    "ParallelLMHead",
    "RMSNorm",
    "rms_norm",
    "RowParallelLinear",
    "VocabParallelEmbedding",
]
