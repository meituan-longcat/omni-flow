# SPDX-License-Identifier: Apache-2.0
"""Native MiniMax H3 packed Transformer leaf.

This is model code only: it owns no scheduler, request queue, process group,
cache allocator, or output transport.  Its parameter names intentionally match
the modular checkpoint so the generic loader can bind it without a remap.
"""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import tensor_parallel_context

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from omni_flow.compute_flow.utils.modeling.attention import create_attention_backend
from omni_flow.compute_flow.utils.modeling.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext
from omni_flow.compute_flow.diffusion.backbone.protocol import (
    BackboneForwardPlan,
    ForwardRowPlan,
)
from omni_flow.compute_flow.diffusion.backends.torch.cache_dit_state import (
    TorchCacheDitState,
)
from omni_flow.compute_flow.diffusion.parallel.sp import (
    SequenceParallelMode,
    gather_sequence_shards,
    normalize_sp_mode,
    sequence_parallel_attention,
)
from omni_flow.compute_flow.diffusion.runtime.state import ArtifactValue


class H3NativeModelError(ValueError):
    pass


# Compatibility name for existing H3 callers.  State ownership and the
# TP/SP-convergent decision implementation live in diffusion_v2.
H3CacheDitState = TorchCacheDitState


@dataclass(frozen=True, slots=True)
class H3NativeConfig:
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    hidden_size: int = 5376
    num_layers: int = 50
    num_refiner_layers: int = 2
    ffn_dim: int = 14336
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        integer_fields = (
            "num_attention_heads",
            "attention_head_dim",
            "hidden_size",
            "num_layers",
            "num_refiner_layers",
            "ffn_dim",
            "in_channels",
            "audio_in_channels",
            "text_dim",
            "freq_dim",
            "time_embed_hidden_dim",
            "time_embed_dim",
            "rope_freq_dim",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise H3NativeModelError(f"{name} must be positive")
        if self.patch_size != (1, 2, 2):
            raise H3NativeModelError("native H3 currently supports patch_size=(1,2,2)")
        if 2 * 3 * self.rope_freq_dim > self.attention_head_dim:
            raise H3NativeModelError("rotary width exceeds attention head dimension")


@dataclass(frozen=True, slots=True)
class H3NativeOutput:
    video: torch.Tensor
    audio: torch.Tensor


@dataclass(frozen=True, slots=True)
class H3PackedForwardInput:
    """Tensor payload produced by the model-local pack operation."""

    video: torch.Tensor
    audio: torch.Tensor
    text: torch.Tensor
    timestep: torch.Tensor
    timestep_indices: torch.Tensor
    token_tags: torch.Tensor
    position_ids: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    attention_mask: torch.Tensor | None = None
    encoded_text: torch.Tensor | None = None
    rotary: tuple[torch.Tensor, torch.Tensor] | None = None
    encoded_video_condition: torch.Tensor | None = None
    encoded_audio_condition: torch.Tensor | None = None
    cache_state: H3CacheDitState | None = None
    step_index: int = 0
    force_cache_refresh: bool = False
    batch_key: str | None = None
    batch_token_count: int | None = None
    metadata_prevalidated: bool = False
    sequence_lengths: tuple[int, ...] = ()
    batch_row_key: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "video",
            "audio",
            "text",
            "timestep",
            "timestep_indices",
            "token_tags",
            "position_ids",
            "video_indices",
            "audio_indices",
            "text_indices",
        ):
            if not isinstance(getattr(self, name), torch.Tensor):
                raise H3NativeModelError(f"{name} must be a tensor")
        if self.attention_mask is not None and not isinstance(
            self.attention_mask, torch.Tensor
        ):
            raise H3NativeModelError("attention_mask must be a tensor")
        if self.encoded_text is not None and not isinstance(
            self.encoded_text, torch.Tensor
        ):
            raise H3NativeModelError("encoded_text must be a tensor")
        if self.rotary is not None and (
            not isinstance(self.rotary, tuple)
            or len(self.rotary) != 2
            or not all(isinstance(value, torch.Tensor) for value in self.rotary)
        ):
            raise H3NativeModelError("rotary must be a cosine/sine tensor pair")
        for name in ("encoded_video_condition", "encoded_audio_condition"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, torch.Tensor):
                raise H3NativeModelError(f"{name} must be a tensor")
        if self.cache_state is not None and not isinstance(
            self.cache_state, H3CacheDitState
        ):
            raise H3NativeModelError("cache_state must be H3CacheDitState")
        if (
            isinstance(self.step_index, bool)
            or not isinstance(self.step_index, int)
            or self.step_index < 0
        ):
            raise H3NativeModelError("step_index must be non-negative")
        if not isinstance(self.force_cache_refresh, bool):
            raise H3NativeModelError("force_cache_refresh must be a boolean")
        if self.batch_key is not None and (
            not isinstance(self.batch_key, str) or not self.batch_key
        ):
            raise H3NativeModelError("batch_key must be a non-empty string")
        if self.batch_token_count is not None and (
            isinstance(self.batch_token_count, bool)
            or not isinstance(self.batch_token_count, int)
            or self.batch_token_count <= 0
        ):
            raise H3NativeModelError("batch_token_count must be positive")
        if not isinstance(self.metadata_prevalidated, bool):
            raise H3NativeModelError("metadata_prevalidated must be a boolean")
        lengths = tuple(self.sequence_lengths)
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in lengths
        ):
            raise H3NativeModelError("sequence_lengths must contain positive integers")
        if lengths and sum(lengths) != self.position_ids.shape[0]:
            raise H3NativeModelError(
                "sequence_lengths must cover the packed position rows"
            )
        object.__setattr__(self, "sequence_lengths", lengths)
        if self.batch_row_key is not None and (
            not isinstance(self.batch_row_key, str) or not self.batch_row_key
        ):
            raise H3NativeModelError("batch_row_key must be a non-empty string")


@dataclass(frozen=True, slots=True)
class H3SequencePartition:
    """Contiguous query shard used by SP without padding model rows."""

    global_length: int
    start: int
    end: int
    lengths: tuple[int, ...]

    @property
    def local_length(self) -> int:
        return self.end - self.start

    @property
    def padded_length(self) -> int:
        return max(self.lengths)


def sequence_partition(
    length: int, context: TensorParallelContext
) -> H3SequencePartition:
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        raise H3NativeModelError("sequence length must be positive")
    base, remainder = divmod(length, context.world_size)
    lengths = tuple(base + int(rank < remainder) for rank in range(context.world_size))
    start = sum(lengths[: context.rank])
    return H3SequencePartition(length, start, start + lengths[context.rank], lengths)


class H3RotaryEmbedding(nn.Module):
    def __init__(self, frequency_dim: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, 2 * frequency_dim, 2, dtype=torch.float32)
                / (2 * frequency_dim)
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim != 2 or position_ids.shape[1] != 3:
            raise H3NativeModelError("position_ids must have shape [sequence,3]")
        angles = position_ids.float().unsqueeze(-1) * self.inv_freq.reshape(1, 1, -1)
        angles = torch.cat(tuple(angles.unbind(dim=1)), dim=-1)
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()


def _apply_rotary(
    value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_width = cos.shape[-1]
    rotated, passthrough = value[..., :rotary_width], value[..., rotary_width:]
    first, second = rotated.chunk(2, dim=-1)
    half_rotated = torch.cat((-second, first), dim=-1)
    cos = cos.to(value.dtype)[None, :, None, :]
    sin = sin.to(value.dtype)[None, :, None, :]
    return torch.cat((rotated * cos + half_rotated * sin, passthrough), dim=-1)


class H3Attention(nn.Module):
    def __init__(
        self,
        config: H3NativeConfig,
        tp_context: TensorParallelContext | None = None,
        *,
        attention_backend: str = "sdpa",
        sequence_parallel: bool = False,
        sequence_context: TensorParallelContext | None = None,
        sequence_parallel_mode: SequenceParallelMode | str = SequenceParallelMode.ALL_GATHER,
    ) -> None:
        super().__init__()
        self.tp_context = tensor_parallel_context(tp_context)
        if config.num_attention_heads % self.tp_context.world_size:
            raise H3NativeModelError(
                "attention heads must be divisible by tensor parallel size"
            )
        inner = config.num_attention_heads * config.attention_head_dim
        self.heads = config.num_attention_heads // self.tp_context.world_size
        self.head_dim = config.attention_head_dim
        self.attention_backend_name = str(attention_backend).strip().lower()
        if not self.attention_backend_name:
            raise H3NativeModelError("attention_backend must be non-empty")
        self.sequence_parallel = bool(sequence_parallel)
        self.sequence_context = sequence_context or TensorParallelContext()
        self.sequence_parallel_mode = normalize_sp_mode(sequence_parallel_mode)
        if (
            self.sequence_parallel
            and self.sequence_parallel_mode is SequenceParallelMode.ULYSSES
            and self.heads % self.sequence_context.world_size
        ):
            raise H3NativeModelError(
                "Ulysses requires TP-local attention heads divisible by SP size"
            )
        self._attention_backend: Any | None = None
        if self.sequence_parallel and self.attention_backend_name not in {
            "auto",
            "sdpa",
        }:
            raise H3NativeModelError(
                "sequence-parallel H3 currently requires attention_backend=sdpa or auto"
            )
        self.to_q = ColumnParallelLinear(
            config.hidden_size, inner, bias=False, context=self.tp_context
        )
        self.to_k = ColumnParallelLinear(
            config.hidden_size, inner, bias=False, context=self.tp_context
        )
        self.to_v = ColumnParallelLinear(
            config.hidden_size, inner, bias=False, context=self.tp_context
        )
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.qk_norm_eps)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.qk_norm_eps)
        self.to_out = nn.ModuleList(
            [
                RowParallelLinear(
                    inner,
                    config.hidden_size,
                    bias=False,
                    context=self.tp_context,
                    input_is_parallel=True,
                ),
                nn.Dropout(0.0),
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        partition: H3SequencePartition | None = None,
        sequence_lengths: tuple[int, ...] = (),
    ) -> torch.Tensor:
        batch, global_sequence, _ = hidden_states.shape
        projected_states = (
            hidden_states[:, partition.start : partition.end]
            if partition is not None
            else hidden_states
        )
        sequence = projected_states.shape[1]
        target = (batch, sequence, self.heads, self.head_dim)
        query = self.norm_q(self.to_q(projected_states).reshape(target))
        key = self.norm_k(self.to_k(projected_states).reshape(target))
        value = self.to_v(projected_states).reshape(target)
        if rotary is not None:
            local_rotary = (
                tuple(value[partition.start : partition.end] for value in rotary)
                if partition is not None
                else rotary
            )
            query = _apply_rotary(query, *local_rotary)
            key = _apply_rotary(key, *local_rotary)
        if partition is not None:
            if attention_mask is not None:
                raise H3NativeModelError(
                    "sequence-parallel H3 does not accept an explicit attention mask"
                )
            lengths = sequence_lengths or (global_sequence,)
            attended = sequence_parallel_attention(
                query,
                key,
                value,
                mode=self.sequence_parallel_mode,
                partition=partition,
                context=self.sequence_context,
                sequence_lengths=lengths,
            )
            attended = gather_sequence_shards(
                attended, partition=partition, context=self.sequence_context
            )
            sequence = global_sequence
        else:
            if self._attention_backend is None:
                self._attention_backend = create_attention_backend(
                    self.attention_backend_name, device=query.device
                )
            lengths = sequence_lengths or (sequence,) * batch
            if sum(lengths) != batch * sequence:
                raise H3NativeModelError(
                    "attention sequence_lengths do not cover the physical tokens"
                )
            if attention_mask is None and self._attention_backend.name != "sdpa":
                flat_query = query.reshape(batch * sequence, self.heads, self.head_dim)
                flat_key = key.reshape(batch * sequence, self.heads, self.head_dim)
                flat_value = value.reshape(batch * sequence, self.heads, self.head_dim)
                attended = self._attention_backend.forward(
                    flat_query,
                    flat_key,
                    flat_value,
                    lengths,
                    causal=False,
                    scale=self.head_dim**-0.5,
                ).reshape(batch, sequence, self.heads, self.head_dim)
            elif sequence_lengths and len(sequence_lengths) > 1:
                if attention_mask is not None:
                    raise H3NativeModelError(
                        "variable packed attention does not accept an external mask"
                    )
                flat_query = query.reshape(-1, self.heads, self.head_dim)
                flat_key = key.reshape(-1, self.heads, self.head_dim)
                flat_value = value.reshape(-1, self.heads, self.head_dim)
                offset = 0
                segments = []
                for length in sequence_lengths:
                    stop = offset + length
                    segments.append(
                        F.scaled_dot_product_attention(
                            flat_query[offset:stop].transpose(0, 1)[None],
                            flat_key[offset:stop].transpose(0, 1)[None],
                            flat_value[offset:stop].transpose(0, 1)[None],
                            dropout_p=0.0,
                            is_causal=False,
                        )[0].transpose(0, 1)
                    )
                    offset = stop
                attended = torch.cat(segments, dim=0).reshape(
                    batch, sequence, self.heads, self.head_dim
                )
            else:
                attended = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    attn_mask=attention_mask,
                    dropout_p=0.0,
                    is_causal=False,
                ).transpose(1, 2)
        attended = attended.reshape(batch, sequence, -1)
        return self.to_out[1](self.to_out[0](attended))


def _gather_sequence_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    partition: H3SequencePartition,
    context: TensorParallelContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gather variable contiguous K/V shards for local-query attention."""

    if not context.enabled:
        return key, value
    import torch.distributed as dist

    local_length = key.shape[1]
    if local_length != partition.local_length or value.shape[1] != local_length:
        raise H3NativeModelError("sequence-parallel K/V shard length mismatch")
    combined = torch.stack((key, value), dim=0)
    if local_length < partition.padded_length:
        combined = F.pad(
            combined,
            (0, 0, 0, 0, 0, partition.padded_length - local_length),
        )
    parts = [torch.empty_like(combined) for _ in partition.lengths]
    dist.all_gather(parts, combined.contiguous(), group=context.process_group)
    gathered = torch.cat(
        tuple(item[:, :, :length] for item, length in zip(parts, partition.lengths)),
        dim=2,
    )
    return gathered[0], gathered[1]


def _gather_sequence_tensor(
    value: torch.Tensor,
    *,
    partition: H3SequencePartition,
    context: TensorParallelContext,
) -> torch.Tensor:
    if not context.enabled:
        return value
    import torch.distributed as dist

    if value.shape[1] != partition.local_length:
        raise H3NativeModelError("sequence-parallel output shard length mismatch")
    if partition.local_length < partition.padded_length:
        value = F.pad(
            value,
            (0, 0, 0, 0, 0, partition.padded_length - partition.local_length),
        )
    parts = [torch.empty_like(value) for _ in partition.lengths]
    dist.all_gather(parts, value.contiguous(), group=context.process_group)
    return torch.cat(
        tuple(item[:, :length] for item, length in zip(parts, partition.lengths)),
        dim=1,
    )


class H3SwiGLU(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_dim: int,
        tp_context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__()
        self.tp_context = tensor_parallel_context(tp_context)
        if ffn_dim % self.tp_context.world_size:
            raise H3NativeModelError(
                "FFN width must be divisible by tensor parallel size"
            )
        self.local_ffn_dim = ffn_dim // self.tp_context.world_size
        self.proj = ColumnParallelLinear(
            hidden_size,
            2 * ffn_dim,
            bias=False,
            context=self.tp_context,
            output_parts=(ffn_dim, ffn_dim),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values, gates = self.proj(hidden_states).split(self.local_ffn_dim, dim=-1)
        return values * F.silu(gates)


class H3FeedForward(nn.Module):
    def __init__(
        self,
        config: H3NativeConfig,
        tp_context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__()
        context = tensor_parallel_context(tp_context)
        self.net = nn.ModuleList(
            [
                H3SwiGLU(config.hidden_size, config.ffn_dim, context),
                nn.Dropout(0.0),
                RowParallelLinear(
                    config.ffn_dim,
                    config.hidden_size,
                    bias=False,
                    context=context,
                    input_is_parallel=True,
                ),
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.net:
            hidden_states = layer(hidden_states)
        return hidden_states


class H3TokenRefinerBlock(nn.Module):
    def __init__(
        self,
        config: H3NativeConfig,
        tp_context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = H3Attention(config, tp_context)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ff = H3FeedForward(config, tp_context)

    def forward(
        self,
        hidden_states: torch.Tensor,
        sequence_lengths: tuple[int, ...] = (),
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), sequence_lengths=sequence_lengths
        )
        return hidden_states + self.ff(self.norm2(hidden_states))


class H3TokenRefiner(nn.Module):
    def __init__(
        self,
        config: H3NativeConfig,
        tp_context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            [
                H3TokenRefinerBlock(config, tp_context)
                for _ in range(config.num_refiner_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(config.hidden_size, eps=config.final_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        sequence_lengths: tuple[int, ...] = (),
    ) -> torch.Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states, sequence_lengths)
        return self.final_norm(hidden_states)


class _AdaLNProjection(nn.Module):
    def __init__(
        self,
        config: H3NativeConfig,
        tp_context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__()
        self.linear = ColumnParallelLinear(
            config.time_embed_dim,
            18 * config.hidden_size,
            bias=True,
            context=tp_context,
            gather_output=True,
        )
        self.hidden_size = config.hidden_size

    def forward(self, time_embedding: torch.Tensor) -> tuple[torch.Tensor, ...]:
        projected = self.linear(F.silu(time_embedding).to(self.linear.weight.dtype))
        return projected.reshape(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class H3TransformerBlock(nn.Module):
    def __init__(
        self,
        config: H3NativeConfig,
        tp_context: TensorParallelContext | None = None,
        *,
        attention_backend: str = "sdpa",
        sequence_parallel: bool = False,
        sequence_context: TensorParallelContext | None = None,
        sequence_parallel_mode: SequenceParallelMode | str = SequenceParallelMode.ALL_GATHER,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = H3Attention(
            config,
            tp_context,
            attention_backend=attention_backend,
            sequence_parallel=sequence_parallel,
            sequence_context=sequence_context,
            sequence_parallel_mode=sequence_parallel_mode,
        )
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ff = H3FeedForward(config, tp_context)
        self.adaln_proj = _AdaLNProjection(config, tp_context)

    def forward(
        self,
        hidden_states: torch.Tensor,
        time_embedding: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        partition: H3SequencePartition | None = None,
        sequence_lengths: tuple[int, ...] = (),
    ) -> torch.Tensor:
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = (
            self.adaln_proj(time_embedding)
        )
        normalized = self.norm1(hidden_states)
        normalized = (
            normalized * (1 + scale_attn[adaln_indices]) + shift_attn[adaln_indices]
        )
        hidden_states = hidden_states + gate_attn[adaln_indices] * self.attn(
            normalized, rotary, attention_mask, partition, sequence_lengths
        )
        normalized = self.norm2(hidden_states)
        normalized = (
            normalized * (1 + scale_ffn[adaln_indices]) + shift_ffn[adaln_indices]
        )
        return hidden_states + gate_ffn[adaln_indices] * self.ff(normalized)


class H3TimestepEmbedding(nn.Module):
    def __init__(self, config: H3NativeConfig) -> None:
        super().__init__()
        self.frequency_dim = config.freq_dim
        self.linear_1 = nn.Linear(
            config.freq_dim, config.time_embed_hidden_dim, bias=True
        )
        self.linear_2 = nn.Linear(
            config.time_embed_hidden_dim, config.time_embed_dim, bias=True
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half = self.frequency_dim // 2
        exponent = (
            -math.log(10_000.0)
            * torch.arange(half, device=timestep.device, dtype=torch.float32)
            / half
        )
        angles = timestep.float().reshape(-1, 1) * torch.exp(exponent).reshape(1, -1)
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        embedding = self.linear_1(embedding.to(self.linear_1.weight.dtype))
        return self.linear_2(F.silu(embedding))


class H3OutputNorm(nn.Module):
    def __init__(
        self,
        config: H3NativeConfig,
        tp_context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.final_norm_eps)
        self.linear = ColumnParallelLinear(
            config.time_embed_dim,
            2 * config.hidden_size,
            bias=True,
            context=tp_context,
            gather_output=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        time_embedding: torch.Tensor,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        shift, scale = self.linear(
            F.silu(time_embedding).to(self.linear.weight.dtype)
        ).chunk(2, dim=-1)
        normalized = self.norm(hidden_states)
        return normalized * (1 + scale[timestep_indices]) + shift[timestep_indices]


class MiniMaxH3NativeTransformer(nn.Module):
    """Checkpoint-exact H3 leaf with TP operators selected at construction."""

    def __init__(
        self,
        config: H3NativeConfig | None = None,
        *,
        tp_context: TensorParallelContext | None = None,
        attention_backend: str = "sdpa",
        sequence_parallel: bool = False,
        sequence_parallel_context: TensorParallelContext | None = None,
        sequence_parallel_mode: SequenceParallelMode | str = SequenceParallelMode.ALL_GATHER,
    ) -> None:
        super().__init__()
        self.config = config or H3NativeConfig()
        self.tp_context = tensor_parallel_context(tp_context)
        self.sequence_parallel = bool(sequence_parallel)
        self.sequence_parallel_context = (
            sequence_parallel_context or TensorParallelContext()
        )
        self.sequence_parallel_mode = normalize_sp_mode(sequence_parallel_mode)
        if self.sequence_parallel and not self.sequence_parallel_context.enabled:
            raise H3NativeModelError(
                "sequence_parallel requires a distributed SP process group"
            )
        self.attention_backend = str(attention_backend).strip().lower()
        self.resolved_attention_backend: str | None = None
        config = self.config
        video_width = config.in_channels * math.prod(config.patch_size)
        self.proj_in = nn.Linear(video_width, config.hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(
            config.audio_in_channels, config.hidden_size, bias=True
        )
        self.context_embedder = nn.Linear(
            config.text_dim, config.hidden_size, bias=True
        )
        self.time_embedder = H3TimestepEmbedding(config)
        self.rope = H3RotaryEmbedding(config.rope_freq_dim, config.rope_theta)
        self.token_refiner = H3TokenRefiner(config, self.tp_context)
        self.transformer_blocks = nn.ModuleList(
            [
                H3TransformerBlock(
                    config,
                    self.tp_context,
                    attention_backend=self.attention_backend,
                    sequence_parallel=self.sequence_parallel,
                    sequence_context=self.sequence_parallel_context,
                    sequence_parallel_mode=self.sequence_parallel_mode,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.norm_out = H3OutputNorm(config, self.tp_context)
        self.proj_out = nn.Linear(config.hidden_size, video_width, bias=True)
        self.audio_proj_out = nn.Linear(
            config.hidden_size, config.audio_in_channels, bias=True
        )
        self.layer_offload_controller: Any | None = None
        self.module_offload_controller: Any | None = None

    @staticmethod
    def _validate_indices(
        name: str, value: torch.Tensor, *, sequence: int, upper_bound: int
    ) -> torch.Tensor:
        if value.ndim != 1 or value.dtype != torch.long:
            raise H3NativeModelError(f"{name} must be a rank-1 int64 tensor")
        if value.numel() and (value.min() < 0 or value.max() >= upper_bound):
            raise H3NativeModelError(f"{name} is out of bounds")
        if name in {"video_indices", "audio_indices", "text_indices"} and value.numel():
            if value.unique().numel() != value.numel() or value.max() >= sequence:
                raise H3NativeModelError(
                    f"{name} must contain unique sequence positions"
                )
        return value

    def encode_text(
        self,
        encoder_hidden_states: torch.Tensor,
        sequence_lengths: tuple[int, ...] = (),
    ) -> torch.Tensor:
        """Project and refine an invariant condition exactly once per request."""

        if (
            encoder_hidden_states.ndim != 3
            or encoder_hidden_states.shape[-1] != self.config.text_dim
        ):
            raise H3NativeModelError(
                "encoder_hidden_states must have shape [batch,text,text_dim]"
            )
        text_rows = self.context_embedder(
            encoder_hidden_states.to(self.context_embedder.weight.dtype)
        )
        return self.token_refiner(text_rows, sequence_lengths)

    def prepare_rotary(
        self, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rope(position_ids)

    def encode_media_conditions(
        self, video: torch.Tensor, audio: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        encoded_video = (
            self.proj_in(video.to(self.proj_in.weight.dtype))
            if video.shape[1]
            else None
        )
        encoded_audio = (
            self.audio_proj_in(audio.to(self.audio_proj_in.weight.dtype))
            if audio.shape[1]
            else None
        )
        return encoded_video, encoded_audio

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        encoded_text: torch.Tensor | None = None,
        rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
        encoded_video_condition: torch.Tensor | None = None,
        encoded_audio_condition: torch.Tensor | None = None,
        cache_state: H3CacheDitState | None = None,
        step_index: int = 0,
        force_cache_refresh: bool = False,
        metadata_prevalidated: bool = False,
        sequence_lengths: tuple[int, ...] = (),
    ) -> H3NativeOutput:
        if (
            hidden_states.ndim != 3
            or audio_hidden_states.ndim != 3
            or encoder_hidden_states.ndim != 3
        ):
            raise H3NativeModelError("H3 modality inputs must be rank-3")
        batch = hidden_states.shape[0]
        if (
            audio_hidden_states.shape[0] != batch
            or encoder_hidden_states.shape[0] != batch
        ):
            raise H3NativeModelError("H3 modality batch dimensions must match")
        sequence = position_ids.shape[0]
        sequence_lengths = tuple(sequence_lengths)
        if sequence_lengths:
            if batch != 1 or sum(sequence_lengths) != sequence:
                raise H3NativeModelError(
                    "variable sequence_lengths require one concatenated physical row"
                )
        if not metadata_prevalidated:
            timestep_indices = self._validate_indices(
                "timestep_indices",
                timestep_indices,
                sequence=sequence,
                upper_bound=timestep.numel(),
            )
            token_tags = self._validate_indices(
                "token_tags",
                token_tags.clamp(min=0),
                sequence=sequence,
                upper_bound=3,
            )
            video_indices = self._validate_indices(
                "video_indices", video_indices, sequence=sequence, upper_bound=sequence
            )
            audio_indices = self._validate_indices(
                "audio_indices", audio_indices, sequence=sequence, upper_bound=sequence
            )
            text_indices = self._validate_indices(
                "text_indices", text_indices, sequence=sequence, upper_bound=sequence
            )
        if timestep_indices.numel() != sequence or token_tags.numel() != sequence:
            raise H3NativeModelError("row metadata must cover the packed sequence")
        if (
            hidden_states.shape[1] != video_indices.numel()
            or audio_hidden_states.shape[1] != audio_indices.numel()
            or encoder_hidden_states.shape[1] != text_indices.numel()
        ):
            raise H3NativeModelError("modality row counts do not match packed indices")
        if not metadata_prevalidated:
            all_indices = torch.cat((video_indices, audio_indices, text_indices))
            if (
                all_indices.numel() != sequence
                or all_indices.unique().numel() != sequence
            ):
                raise H3NativeModelError(
                    "modality indices must partition the packed sequence"
                )

        if encoded_text is None:
            text_sequence_lengths: tuple[int, ...] = ()
            if sequence_lengths:
                counts = []
                start = 0
                for length in sequence_lengths:
                    stop = start + length
                    counts.append(
                        int(((text_indices >= start) & (text_indices < stop)).sum())
                    )
                    start = stop
                if any(count <= 0 for count in counts):
                    raise H3NativeModelError(
                        "every packed H3 document requires text rows"
                    )
                text_sequence_lengths = tuple(counts)
            text_rows = self.encode_text(
                encoder_hidden_states,
                sequence_lengths=text_sequence_lengths,
            )
        else:
            expected = (batch, text_indices.numel(), self.config.hidden_size)
            if tuple(encoded_text.shape) != expected:
                raise H3NativeModelError(
                    f"encoded_text shape {tuple(encoded_text.shape)} != {expected}"
                )
            if encoded_text.device != hidden_states.device:
                raise H3NativeModelError("encoded_text must be on the model device")
            text_rows = encoded_text
        partition = (
            sequence_partition(sequence, self.sequence_parallel_context)
            if self.sequence_parallel
            else None
        )
        video_rows = self._project_rows(
            hidden_states, self.proj_in, encoded_video_condition, "video"
        )
        audio_rows = self._project_rows(
            audio_hidden_states,
            self.audio_proj_in,
            encoded_audio_condition,
            "audio",
        )
        packed = torch.zeros(
            (batch, sequence, self.config.hidden_size),
            device=hidden_states.device,
            dtype=text_rows.dtype,
        )
        packed[:, video_indices] = video_rows.to(packed.dtype)
        packed[:, audio_indices] = audio_rows.to(packed.dtype)
        packed[:, text_indices] = text_rows
        time_embedding = self.time_embedder(timestep)
        adaln_indices = timestep_indices * 3 + token_tags.clamp(min=0)
        if rotary is None:
            rotary = self.rope(position_ids)
        elif any(
            value.shape[0] != sequence or value.device != packed.device
            for value in rotary
        ):
            raise H3NativeModelError(
                "precomputed rotary tensors do not match the packed sequence"
            )
        probe: torch.Tensor | None = None
        skipped = False
        if cache_state is not None and not (
            0 < cache_state.front_block_count < len(self.transformer_blocks)
        ):
            raise H3NativeModelError(
                "Cache-DiT front blocks must be a strict transformer prefix"
            )
        for block_index, block in enumerate(self.transformer_blocks):

            def run_block() -> torch.Tensor:
                return block(
                    packed,
                    time_embedding,
                    adaln_indices,
                    rotary,
                    attention_mask,
                    partition,
                    sequence_lengths,
                )

            packed = (
                run_block()
                if self.layer_offload_controller is None
                else self.layer_offload_controller.execute(block_index, run_block)
            )
            if (
                cache_state is not None
                and block_index + 1 == cache_state.front_block_count
            ):
                probe = packed
                if cache_state.should_skip(
                    probe,
                    step_index=step_index,
                    force_refresh=force_cache_refresh,
                    context=(
                        self.sequence_parallel_context
                        if self.sequence_parallel
                        else self.tp_context
                    ),
                ):
                    packed = cache_state.reuse(probe)
                    skipped = True
                    break
        if cache_state is not None and not skipped:
            assert probe is not None
            cache_state.publish(probe, packed)
        packed = self.norm_out(packed, time_embedding, timestep_indices)
        video = self.proj_out(packed.to(self.proj_out.weight.dtype))[:, video_indices]
        audio = self.audio_proj_out(packed.to(self.audio_proj_out.weight.dtype))[
            :, audio_indices
        ]
        return H3NativeOutput(video.float(), audio.float())

    def _project_rows(
        self,
        values: torch.Tensor,
        projection: nn.Module,
        encoded_prefix: torch.Tensor | None,
        name: str,
    ) -> torch.Tensor:
        if encoded_prefix is None:
            return projection(values.to(projection.weight.dtype))
        if (
            encoded_prefix.ndim != 3
            or encoded_prefix.shape[0] != values.shape[0]
            or encoded_prefix.shape[2] != self.config.hidden_size
            or encoded_prefix.shape[1] > values.shape[1]
            or encoded_prefix.device != values.device
        ):
            raise H3NativeModelError(
                f"encoded_{name}_condition has an incompatible shape/device"
            )
        tail = values[:, encoded_prefix.shape[1] :]
        encoded_tail = (
            projection(tail.to(projection.weight.dtype))
            if tail.shape[1]
            else tail.new_empty((tail.shape[0], 0, self.config.hidden_size))
        )
        return torch.cat((encoded_prefix, encoded_tail), dim=1)


class H3NativeDenoiserLeaf:
    """Bind the native module to the backend-neutral leaf handler ABI."""

    def __init__(self, model: MiniMaxH3NativeTransformer) -> None:
        if not isinstance(model, MiniMaxH3NativeTransformer):
            raise H3NativeModelError("denoiser leaf requires the native H3 model")
        self.model = model

    def __call__(
        self, row: ForwardRowPlan, plan: BackboneForwardPlan
    ) -> tuple[ArtifactValue, ...]:
        by_name = {item.spec.name: item.value for item in row.inputs}
        try:
            packed = by_name["joint.packed"]
        except KeyError as exc:
            raise H3NativeModelError("denoiser row is missing joint.packed") from exc
        if not isinstance(packed, H3PackedForwardInput):
            raise H3NativeModelError("joint.packed must contain H3PackedForwardInput")
        with torch.inference_mode():
            output = self.model(
                packed.video,
                packed.audio,
                packed.text,
                packed.timestep,
                packed.timestep_indices,
                packed.token_tags,
                packed.position_ids,
                packed.video_indices,
                packed.audio_indices,
                packed.text_indices,
                packed.attention_mask,
                packed.encoded_text,
                packed.rotary,
                packed.encoded_video_condition,
                packed.encoded_audio_condition,
                packed.cache_state,
                packed.step_index,
                packed.force_cache_refresh,
                packed.metadata_prevalidated,
                packed.sequence_lengths,
            )
        specs = {item.name: item for item in plan.operation.outputs}
        try:
            video_spec = specs["video.noise"]
            audio_spec = specs["audio.noise"]
        except KeyError as exc:
            raise H3NativeModelError(
                "denoiser operation has an incompatible output ABI"
            ) from exc
        return (
            ArtifactValue(video_spec, output.video),
            ArtifactValue(audio_spec, output.audio),
        )


def configure_h3_compile(
    model: MiniMaxH3NativeTransformer,
    *,
    mode: str,
    fallback_policy: str = "error",
) -> MiniMaxH3NativeTransformer:
    """Apply regional compilation after weight loading and identity binding."""

    if not isinstance(model, MiniMaxH3NativeTransformer):
        raise H3NativeModelError("compile target must be MiniMaxH3NativeTransformer")
    mode = str(mode).strip().lower()
    fallback_policy = str(fallback_policy).strip().lower()
    if mode not in {"eager", "regional"}:
        raise H3NativeModelError("H3 compile mode must be eager or regional")
    if fallback_policy not in {"error", "eager"}:
        raise H3NativeModelError("compile fallback_policy must be error or eager")
    parameter = next(model.parameters(), None)
    if parameter is None or parameter.device.type == "meta":
        raise H3NativeModelError("H3 attention/compile setup requires loaded weights")
    for block in model.transformer_blocks:
        attention = block.attn
        if not attention.sequence_parallel and attention._attention_backend is None:
            attention._attention_backend = create_attention_backend(
                attention.attention_backend_name, device=parameter.device
            )
    model.resolved_attention_backend = (
        "sdpa"
        if model.sequence_parallel
        else model.transformer_blocks[0].attn._attention_backend.name
    )
    if mode == "eager":
        return model
    distributed = model.tp_context.enabled or model.sequence_parallel_context.enabled
    if distributed and fallback_policy == "eager":
        raise H3NativeModelError(
            "distributed regional compile requires fallback_policy=error so ranks "
            "cannot diverge around collectives"
        )
    try:
        from omni_flow.compute_flow.utils.compile import (
            RegionalCompiledModule,
        )

        compiled = [
            RegionalCompiledModule(block, fallback_policy=fallback_policy)
            for block in model.transformer_blocks
        ]
    except (RuntimeError, TypeError, AttributeError):
        if fallback_policy == "eager":
            return model
        raise
    model.transformer_blocks = nn.ModuleList(compiled)
    return model


__all__ = (
    "H3CacheDitState",
    "H3NativeConfig",
    "H3NativeDenoiserLeaf",
    "H3NativeModelError",
    "H3NativeOutput",
    "H3PackedForwardInput",
    "H3SequencePartition",
    "MiniMaxH3NativeTransformer",
    "configure_h3_compile",
    "sequence_partition",
)
