"""Local TP model definitions for MiniCPM-o 4.5 encoder towers."""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import tensor_parallel_context

import math
from typing import Sequence

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_flow.compute_flow.utils.modeling import (
    ColumnParallelLinear,
    ParallelModule,
    ParallelPackedAttention,
    RowParallelLinear,
    TensorParallelContext,
)


def _activation(name: str):
    if str(name).lower() in {"gelu", "gelu_python"}:
        return F.gelu
    if str(name).lower() in {"gelu_new", "gelu_pytorch_tanh"}:
        return lambda value: F.gelu(value, approximate="tanh")
    if str(name).lower() in {"silu", "swish"}:
        return F.silu
    raise ValueError(f"unsupported MiniCPM encoder activation {name!r}")


class MiniCPMWhisperAttention(ParallelPackedAttention):
    """TP Whisper projections with MiniCPM's blockwise 4-D attention mask."""

    def __init__(self, config, *, context=None, device=None, dtype=None):
        super().__init__(
            hidden_size=int(config.d_model),
            num_heads=int(config.encoder_attention_heads),
            context=context,
            attention_backend="sdpa",
            qkv_bias=True,
            proj_bias=True,
            device=device,
            dtype=dtype,
        )
        with torch.no_grad():
            self.qkv.bias.narrow(0, self.local_query_size, self.local_kv_size).zero_()

    def forward(self, hidden_states, attention_mask):
        batch, tokens, _ = hidden_states.shape
        query, key, value = self.project_qkv(
            hidden_states.reshape(-1, self.hidden_size)
        )
        query = query.reshape(
            batch, tokens, self.local_num_heads, self.head_dim
        ).transpose(1, 2)
        key = key.reshape(
            batch, tokens, self.local_num_kv_heads, self.head_dim
        ).transpose(1, 2)
        value = value.reshape(
            batch, tokens, self.local_num_kv_heads, self.head_dim
        ).transpose(1, 2)
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        output = output.transpose(1, 2).reshape(batch * tokens, self.local_query_size)
        return self.proj(output).reshape(batch, tokens, self.hidden_size)


class MiniCPMWhisperLayer(nn.Module):
    def __init__(self, config, *, context=None, device=None, dtype=None):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        hidden = int(config.d_model)
        self.self_attn = MiniCPMWhisperAttention(config, context=context, **factory)
        self.self_attn_layer_norm = nn.LayerNorm(hidden, **factory)
        self.fc1 = ColumnParallelLinear(
            hidden,
            int(config.encoder_ffn_dim),
            context=context,
            **factory,
        )
        self.fc2 = RowParallelLinear(
            int(config.encoder_ffn_dim),
            hidden,
            context=context,
            input_is_parallel=True,
            **factory,
        )
        self.final_layer_norm = nn.LayerNorm(hidden, **factory)
        self.activation = _activation(config.activation_function)

    def forward(self, hidden_states, attention_mask):
        residual = hidden_states
        hidden_states = self.self_attn(
            self.self_attn_layer_norm(hidden_states), attention_mask
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.fc2(
            self.activation(self.fc1(self.final_layer_norm(hidden_states)))
        )
        return residual + hidden_states


class MiniCPMWhisperEncoder(ParallelModule):
    def __init__(self, config, *, context=None, device=None, dtype=None):
        super().__init__(context=context)
        self.config = config
        factory = {"device": device, "dtype": dtype}
        hidden = int(config.d_model)
        self.conv1 = nn.Conv1d(
            int(config.num_mel_bins), hidden, 3, padding=1, **factory
        )
        self.conv2 = nn.Conv1d(hidden, hidden, 3, stride=2, padding=1, **factory)
        self.embed_positions = nn.Embedding(
            int(config.max_source_positions), hidden, **factory
        )
        self.layers = nn.ModuleList(
            [
                MiniCPMWhisperLayer(config, context=self.tp_context, **factory)
                for _ in range(int(config.encoder_layers))
            ]
        )
        self.layer_norm = nn.LayerNorm(hidden, **factory)
        self._transformer = self.forward_transformer

    def install_transformer(self, forward) -> None:
        if not callable(forward):
            raise TypeError("MiniCPM audio transformer must be callable")
        self._transformer = forward

    def forward_transformer(self, hidden, attention_mask):
        for layer in self.layers:
            hidden = layer(hidden, attention_mask)
        return self.layer_norm(hidden)

    def forward(self, input_features, attention_mask):
        hidden = F.gelu(self.conv1(input_features))
        hidden = F.gelu(self.conv2(hidden)).transpose(1, 2)
        positions = self.embed_positions.weight[: hidden.shape[1]]
        hidden = hidden + positions
        return self._transformer(hidden, attention_mask)


class MiniCPMAudioProjector(ParallelModule):
    def __init__(self, in_dim, out_dim, *, context=None, device=None, dtype=None):
        super().__init__(context=context)
        self.linear1 = ColumnParallelLinear(
            in_dim, out_dim, context=self.tp_context, device=device, dtype=dtype
        )
        self.linear2 = RowParallelLinear(
            out_dim,
            out_dim,
            context=self.tp_context,
            input_is_parallel=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, hidden_states):
        return self.linear2(F.relu(self.linear1(hidden_states)))


def _sincos_2d(embed_dim: int, height: int, width: int) -> torch.Tensor:
    if embed_dim % 4:
        raise ValueError("2-D sin/cos embedding dimension must be divisible by 4")
    grid_h, grid_w = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    omega = 1.0 / (
        10000 ** (np.arange(embed_dim // 4, dtype=np.float32) / (embed_dim / 4.0))
    )
    values = []
    for grid in (grid_h, grid_w):
        phase = np.einsum("hw,d->hwd", grid, omega)
        values.extend((np.sin(phase), np.cos(phase)))
    return torch.from_numpy(np.concatenate(values, axis=-1)).float()


def _expand_sincos_2d(
    position_table: torch.Tensor,
    embed_dim: int,
    required_height: int,
    required_width: int,
) -> torch.Tensor:
    """Grow MiniCPM's non-persistent 2-D position cache when an image needs it.

    The official MiniCPM-o resampler expands its default 70x70 cache on demand.
    Keeping a fixed table silently truncates one axis for larger aspect ratios;
    the later reshape or addition then fails for the whole dynamically batched
    vision request.
    """

    current_height, current_width = map(int, position_table.shape[:2])
    height = max(current_height, int(required_height))
    width = max(current_width, int(required_width))
    if (height, width) == (current_height, current_width):
        return position_table
    return _sincos_2d(embed_dim, height, width).to(
        device=position_table.device,
        dtype=position_table.dtype,
    )


class MiniCPMCrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, *, context=None, device=None, dtype=None):
        super().__init__()
        self.context = tensor_parallel_context(context)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.local_heads = self.num_heads // self.context.world_size
        self.local_dim = self.local_heads * self.head_dim
        self.qkv = ColumnParallelLinear(
            self.embed_dim,
            3 * self.embed_dim,
            context=self.context,
            output_parts=(self.embed_dim,) * 3,
            device=device,
            dtype=dtype,
        )
        self.proj = RowParallelLinear(
            self.embed_dim,
            self.embed_dim,
            context=self.context,
            input_is_parallel=True,
            device=device,
            dtype=dtype,
        )

    def _part(self, hidden_states, index):
        start = index * self.local_dim
        return F.linear(
            hidden_states,
            self.qkv.weight[start : start + self.local_dim],
            self.qkv.bias[start : start + self.local_dim],
        )

    def forward(self, query, key, value, key_padding_mask):
        query = query.transpose(0, 1)
        key, value = key.transpose(0, 1), value.transpose(0, 1)
        batch, query_tokens, _ = query.shape
        key_tokens = key.shape[1]
        q = (
            self._part(query, 0)
            .view(batch, query_tokens, self.local_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self._part(key, 1)
            .view(batch, key_tokens, self.local_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self._part(value, 2)
            .view(batch, key_tokens, self.local_heads, self.head_dim)
            .transpose(1, 2)
        )
        allowed = (~key_padding_mask)[:, None, None, :]
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        output = output.transpose(1, 2).reshape(batch * query_tokens, self.local_dim)
        output = self.proj(output).view(batch, query_tokens, self.embed_dim)
        return output.transpose(0, 1)


class MiniCPMResampler(ParallelModule):
    def __init__(
        self,
        num_queries,
        embed_dim,
        num_heads,
        *,
        kv_dim,
        context=None,
        max_size=(70, 70),
        device=None,
        dtype=None,
    ):
        super().__init__(context=context)
        self.num_queries = int(num_queries)
        self.embed_dim = int(embed_dim)
        self.max_size = tuple(max_size)
        factory = {"device": device, "dtype": dtype}
        self.query = nn.Parameter(torch.zeros(self.num_queries, embed_dim, **factory))
        self.kv_proj = (
            RowParallelLinear(
                kv_dim, embed_dim, bias=False, context=self.tp_context, **factory
            )
            if kv_dim != embed_dim
            else nn.Identity()
        )
        self.attn = MiniCPMCrossAttention(
            embed_dim,
            num_heads,
            context=self.tp_context,
            **factory,
        )
        self.ln_q = nn.LayerNorm(embed_dim, eps=1e-6, **factory)
        self.ln_kv = nn.LayerNorm(embed_dim, eps=1e-6, **factory)
        self.ln_post = nn.LayerNorm(embed_dim, eps=1e-6, **factory)
        self.proj = RowParallelLinear(
            embed_dim,
            embed_dim,
            bias=False,
            context=self.tp_context,
            **factory,
        )
        self.register_buffer(
            "pos_embed",
            _sincos_2d(embed_dim, *self.max_size).to(device=device),
            persistent=False,
        )

    def forward(self, hidden_states, target_sizes):
        batch = hidden_states.shape[0]
        lengths = target_sizes[:, 0] * target_sizes[:, 1]
        max_length = int(lengths.max())
        required_height, required_width = (
            int(value) for value in target_sizes.amax(dim=0).tolist()
        )
        self.pos_embed = _expand_sincos_2d(
            self.pos_embed,
            self.embed_dim,
            required_height,
            required_width,
        )
        self.max_size = tuple(map(int, self.pos_embed.shape[:2]))
        positions = []
        for height, width in target_sizes.tolist():
            positions.append(
                self.pos_embed[:height, :width].reshape(height * width, -1)
            )
        positions = nn.utils.rnn.pad_sequence(positions, batch_first=True).to(
            dtype=hidden_states.dtype
        )
        key_mask = (
            torch.arange(max_length, device=hidden_states.device)[None]
            >= lengths[:, None]
        )
        key_value = self.ln_kv(self.kv_proj(hidden_states)).transpose(0, 1)
        query = self.ln_q(self.query).unsqueeze(1).expand(-1, batch, -1)
        output = self.attn(
            query,
            key_value + positions.transpose(0, 1),
            key_value,
            key_mask,
        ).transpose(0, 1)
        return self.proj(self.ln_post(output))


class MiniCPMSiglipAttention(ParallelPackedAttention):
    def __init__(
        self, config, *, context=None, attention_backend="sdpa", device=None, dtype=None
    ):
        super().__init__(
            hidden_size=int(config.hidden_size),
            num_heads=int(config.num_attention_heads),
            context=context,
            attention_backend=attention_backend,
            qkv_bias=True,
            proj_bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, hidden_states, sequence_lengths: Sequence[int]):
        batch, _, hidden = hidden_states.shape
        packed = torch.cat(
            [
                hidden_states[index, :length]
                for index, length in enumerate(sequence_lengths)
            ]
        )
        packed = super().forward(packed, sequence_lengths)
        output = hidden_states.new_zeros(hidden_states.shape)
        offset = 0
        for index, length in enumerate(sequence_lengths):
            output[index, :length] = packed[offset : offset + length]
            offset += length
        return output


class MiniCPMSiglipMLP(nn.Module):
    def __init__(self, config, *, context=None, device=None, dtype=None):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            context=context,
            device=device,
            dtype=dtype,
        )
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            context=context,
            input_is_parallel=True,
            device=device,
            dtype=dtype,
        )
        self.activation = _activation(config.hidden_act)

    def forward(self, hidden_states):
        return self.fc2(self.activation(self.fc1(hidden_states)))


class MiniCPMSiglipLayer(nn.Module):
    def __init__(
        self, config, *, context=None, attention_backend="sdpa", device=None, dtype=None
    ):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.self_attn = MiniCPMSiglipAttention(
            config,
            context=context,
            attention_backend=attention_backend,
            **factory,
        )
        self.layer_norm1 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, **factory
        )
        self.mlp = MiniCPMSiglipMLP(config, context=context, **factory)
        self.layer_norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, **factory
        )

    def forward(
        self, hidden_states, attention_mask=None, output_attentions=False, **kwargs
    ):
        del output_attentions, kwargs
        if attention_mask is None:
            sequence_lengths = (hidden_states.shape[1],) * hidden_states.shape[0]
        else:
            sequence_lengths = tuple(
                int(value)
                for value in (attention_mask[:, 0, 0, :] == 0).sum(-1).tolist()
            )
        hidden_states = hidden_states + self.self_attn(
            self.layer_norm1(hidden_states), sequence_lengths
        )
        return (hidden_states + self.mlp(self.layer_norm2(hidden_states)),)


def parallelize_siglip_tower(
    tower,
    config,
    *,
    context: TensorParallelContext,
    attention_backend: str,
    device=None,
    dtype=None,
):
    """Replace only the official NaViT transformer's dense block stack."""

    count = len(tower.encoder.layers)
    tower.encoder.layers = nn.ModuleList(
        [
            MiniCPMSiglipLayer(
                config,
                context=context,
                attention_backend=attention_backend,
                device=device,
                dtype=dtype,
            )
            for _ in range(count)
        ]
    )
    return tower


__all__ = [
    "MiniCPMAudioProjector",
    "MiniCPMResampler",
    "MiniCPMWhisperEncoder",
    "parallelize_siglip_tower",
]
