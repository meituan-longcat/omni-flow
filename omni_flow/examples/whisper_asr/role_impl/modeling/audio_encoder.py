# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel Whisper encoder used by the split ASR pipeline."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_flow.compute_flow.utils.modeling import (
    ColumnParallelLinear,
    PackedSequenceInput,
    ParallelModule,
    ParallelPackedAttention,
    RowParallelLinear,
    TensorParallelContext,
    materialize_packed_sequence_metadata,
)


class WhisperEncoderOutput(NamedTuple):
    last_hidden_state: torch.Tensor


def _activation(name: str):
    normalized = str(name).lower()
    if normalized in ("gelu", "gelu_python"):
        return F.gelu
    if normalized in ("gelu_new", "gelu_fast", "gelu_pytorch_tanh"):
        return lambda value: F.gelu(value, approximate="tanh")
    if normalized in ("silu", "swish"):
        return F.silu
    if normalized == "relu":
        return F.relu
    raise ValueError(f"unsupported Whisper activation {name!r}")


class WhisperEncoderAttention(ParallelPackedAttention):
    """Whisper's query-prescaling convention over the common packed kernel."""

    def __init__(self, config, *, context, attention_backend, device, dtype) -> None:
        super().__init__(
            hidden_size=int(config.d_model),
            num_heads=int(config.encoder_attention_heads),
            context=context,
            attention_backend=attention_backend,
            attention_scale=1.0,
            qkv_bias=True,
            proj_bias=True,
            device=device,
            dtype=dtype,
        )
        self.query_scale = self.head_dim**-0.5
        # Official Whisper checkpoints omit K bias while retaining Q/V bias.
        with torch.no_grad():
            self.qkv.bias.narrow(0, self.local_query_size, self.local_kv_size).zero_()

    def forward(
        self, hidden_states: torch.Tensor, sequence_lengths: PackedSequenceInput
    ) -> torch.Tensor:
        return super().forward(
            hidden_states,
            sequence_lengths,
            query_key_transform=lambda query, key: (
                query * self.query_scale,
                key,
            ),
        )


class WhisperEncoderLayer(nn.Module):
    def __init__(self, config, *, context, attention_backend, device, dtype) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        hidden_size = int(config.d_model)
        self.self_attn = WhisperEncoderAttention(
            config,
            context=context,
            attention_backend=attention_backend,
            device=device,
            dtype=dtype,
        )
        self.self_attn_layer_norm = nn.LayerNorm(hidden_size, **factory)
        self.fc1 = ColumnParallelLinear(
            hidden_size,
            int(config.encoder_ffn_dim),
            context=context,
            device=device,
            dtype=dtype,
        )
        self.fc2 = RowParallelLinear(
            int(config.encoder_ffn_dim),
            hidden_size,
            context=context,
            input_is_parallel=True,
            device=device,
            dtype=dtype,
        )
        self.final_layer_norm = nn.LayerNorm(hidden_size, **factory)
        self.activation = _activation(config.activation_function)

    def forward(
        self, hidden_states: torch.Tensor, sequence_lengths: PackedSequenceInput
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = residual + self.self_attn(hidden_states, sequence_lengths)

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc2(self.activation(self.fc1(hidden_states)))
        hidden_states = residual + hidden_states
        if hidden_states.dtype == torch.float16:
            limit = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = hidden_states.clamp(min=-limit, max=limit)
        return hidden_states


class ParallelWhisperEncoder(ParallelModule):
    def __init__(
        self,
        config,
        *,
        context: TensorParallelContext | None = None,
        attention_backend: str = "sdpa",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(context=context)
        self.config = config
        factory = {"device": device, "dtype": dtype}
        hidden_size = int(config.d_model)
        self.max_source_positions = int(config.max_source_positions)
        self.conv1 = nn.Conv1d(
            int(config.num_mel_bins), hidden_size, kernel_size=3, padding=1, **factory
        )
        self.conv2 = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=3,
            stride=2,
            padding=1,
            **factory,
        )
        self.embed_positions = nn.Embedding(
            self.max_source_positions, hidden_size, **factory
        )
        self.embed_positions.requires_grad_(False)
        self.layers = nn.ModuleList(
            [
                WhisperEncoderLayer(
                    config,
                    context=self.tp_context,
                    attention_backend=attention_backend,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(int(config.encoder_layers))
            ]
        )
        self.layer_norm = nn.LayerNorm(hidden_size, **factory)

    def forward(
        self,
        input_features: torch.Tensor,
        sequence_metadata: PackedSequenceInput | None = None,
    ) -> WhisperEncoderOutput:
        expected = (
            self.max_source_positions
            * int(self.conv1.stride[0])
            * int(self.conv2.stride[0])
        )
        if input_features.shape[-1] != expected:
            raise ValueError(
                f"Whisper expects {expected} mel frames, got "
                f"{input_features.shape[-1]}"
            )
        hidden_states = F.gelu(self.conv1(input_features))
        hidden_states = F.gelu(self.conv2(hidden_states)).permute(0, 2, 1)
        positions = self.embed_positions.weight.unsqueeze(0)
        hidden_states = hidden_states + positions
        batch_size, sequence_length, hidden_size = hidden_states.shape
        if sequence_metadata is None:
            sequence_metadata = (sequence_length,) * batch_size
        sequence_metadata = materialize_packed_sequence_metadata(
            sequence_metadata,
            token_count=batch_size * sequence_length,
            device=hidden_states.device,
        )
        hidden_states = hidden_states.reshape(-1, hidden_size)
        for layer in self.layers:
            hidden_states = layer(hidden_states, sequence_metadata)
        hidden_states = self.layer_norm(hidden_states)
        return WhisperEncoderOutput(
            hidden_states.reshape(batch_size, sequence_length, hidden_size)
        )


__all__ = ["ParallelWhisperEncoder", "WhisperEncoderOutput"]
