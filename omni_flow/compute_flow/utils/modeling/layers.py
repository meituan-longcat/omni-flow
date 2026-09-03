# SPDX-License-Identifier: Apache-2.0
"""Small inference-oriented tensor-parallel PyTorch modules."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .parallel import TensorParallelContext
from .weights import mark_parameter_shard

try:
    from sglang.srt.layers.layernorm import RMSNorm as _SGLangRMSNorm
except (ImportError, OSError):
    _SGLangRMSNorm = None


def _context(value: Optional[TensorParallelContext]) -> TensorParallelContext:
    return value if value is not None else TensorParallelContext()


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
    """Whether SGLang's platform-fused RMSNorm is unsuitable for this input."""

    return hidden_states.device.type == "cpu" or hidden_states.dtype not in (
        torch.float16,
        torch.bfloat16,
    )


if _SGLangRMSNorm is not None:

    class RMSNorm(_SGLangRMSNorm):
        """Stable RMSNorm API backed by SGLang platform-fused kernels."""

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
                if _requires_native_rms_norm(hidden_states):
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

else:

    class RMSNorm(nn.Module):
        """Version-independent native fallback when SGLang is unavailable."""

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
            super().__init__()
            if elementwise_affine:
                self.weight = nn.Parameter(
                    torch.ones(hidden_size, device=device, dtype=dtype)
                )
            else:
                self.register_parameter("weight", None)
            self.variance_epsilon = eps
            self.hidden_size = hidden_size
            self.eps = eps
            self.elementwise_affine = elementwise_affine
            self.cast_weight_fp32 = cast_weight_fp32
            self.eps_outside_sqrt = eps_outside_sqrt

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


class ColumnParallelLinear(nn.Module):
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
        super().__init__()
        self.context = _context(context)
        self.in_features = in_features
        self.out_features = out_features
        self.gather_output = gather_output
        parts = tuple(output_parts)
        if parts and sum(parts) != out_features:
            raise ValueError("output_parts must sum to out_features")
        sizes = parts or (out_features,)
        if any(size % self.context.world_size for size in sizes):
            raise ValueError("every output partition must be divisible by TP size")
        self.local_out_features = sum(size // self.context.world_size for size in sizes)
        factory = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(
            torch.empty(self.local_out_features, in_features, **factory)
        )
        mark_parameter_shard(self.weight, dim=0, context=self.context, parts=parts)
        if bias:
            self.bias = nn.Parameter(torch.empty(self.local_out_features, **factory))
            mark_parameter_shard(self.bias, dim=0, context=self.context, parts=parts)
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = F.linear(inputs, self.weight, self.bias)
        if self.gather_output:
            output = self.context.all_gather(output, dim=-1)
        return output


class RowParallelLinear(nn.Module):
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
        super().__init__()
        self.context = _context(context)
        if in_features % self.context.world_size:
            raise ValueError("in_features must be divisible by TP size")
        self.in_features = in_features
        self.local_in_features = in_features // self.context.world_size
        self.out_features = out_features
        self.input_is_parallel = input_is_parallel
        self.reduce_results = reduce_results
        factory = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(
            torch.empty(out_features, self.local_in_features, **factory)
        )
        mark_parameter_shard(self.weight, dim=1, context=self.context)
        self.bias = nn.Parameter(torch.empty(out_features, **factory)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # With TP=1 this is exactly an nn.Linear. Keep bias in F.linear so the
        # CUDA GEMM epilogue and BF16 rounding match the UniViTAR reference;
        # adding bias as a separate operation produces measurable layer-wise
        # drift even though it is mathematically equivalent.
        if self.context.world_size == 1:
            return F.linear(inputs, self.weight, self.bias)

        local_inputs = (
            inputs if self.input_is_parallel else self.context.split(inputs, dim=-1)
        )
        if self.context.world_size == 1 and self.reduce_results:
            # Match an ordinary nn.Linear exactly when no TP reduction exists.
            # Splitting the bias into a second BF16 add is mathematically
            # equivalent but changes checkpoint-reference rounding.
            return F.linear(local_inputs, self.weight, self.bias)
        output = F.linear(local_inputs, self.weight, None)
        if self.reduce_results:
            output = self.context.all_reduce(output)
            if self.bias is not None:
                output = output + self.bias
        elif self.bias is not None:
            raise RuntimeError("bias requires reduce_results=True")
        return output


class VocabParallelEmbedding(nn.Module):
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
        super().__init__()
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
        self.weight = nn.Parameter(
            torch.empty(
                self.local_num_embeddings,
                embedding_dim,
                device=device,
                dtype=dtype,
            )
        )
        # Padded vocab needs a specialized loader, installed below.
        mark_parameter_shard(self.weight, dim=0, context=self.context)
        self.weight._omni_flow_vocab_size = num_embeddings
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outside = (inputs < self.vocab_start) | (inputs >= self.vocab_end)
        local = (inputs - self.vocab_start).masked_fill(outside, 0)
        output = F.embedding(local, self.weight)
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
        logits = F.linear(hidden_states, self.weight, self.bias)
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
