# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral tensor-parallel Qwen3-ASR audio tower."""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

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


class Qwen3ASRAudioEncoderOutput(NamedTuple):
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
    raise ValueError(f"unsupported Qwen3-ASR audio activation {name!r}")


def _output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
    remainder = input_lengths % 100
    features = (remainder - 1) // 2 + 1
    return ((features - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length: int, channels: int, *, device=None) -> None:
        super().__init__()
        if channels % 2:
            raise ValueError("sinusoidal position embedding requires even channels")
        increment = math.log(10000.0) / (channels // 2 - 1)
        inverse = torch.exp(
            -increment * torch.arange(channels // 2, dtype=torch.float32, device=device)
        )
        scaled = torch.arange(length, device=device)[:, None] * inverse[None, :]
        self.register_buffer(
            "positional_embedding",
            torch.cat((scaled.sin(), scaled.cos()), dim=1),
            persistent=False,
        )


class Qwen3ASRAudioAttention(ParallelPackedAttention):
    def __init__(self, config, *, context, attention_backend, device, dtype) -> None:
        super().__init__(
            hidden_size=int(config.d_model),
            num_heads=int(config.encoder_attention_heads),
            context=context,
            attention_backend=attention_backend,
            qkv_bias=True,
            proj_bias=True,
            device=device,
            dtype=dtype,
        )


class Qwen3ASRAudioEncoderLayer(nn.Module):
    def __init__(self, config, *, context, attention_backend, device, dtype) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        hidden_size = int(config.d_model)
        self.self_attn = Qwen3ASRAudioAttention(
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
        self, hidden_states: torch.Tensor, sequence_lengths: Sequence[int]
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


class Qwen3ASRAudioEncoder(ParallelModule):
    """Qwen3-ASR CNN + packed Transformer + output projector."""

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
        downsample_size = int(config.downsample_hidden_size)
        self.n_window = int(config.n_window)
        self.n_window_infer = int(config.n_window_infer)
        self.conv_chunksize = int(config.conv_chunksize)

        self.positional_embedding = SinusoidsPositionEmbedding(
            int(config.max_source_positions), hidden_size, device=device
        )
        self.layers = nn.ModuleList(
            [
                Qwen3ASRAudioEncoderLayer(
                    config,
                    context=self.tp_context,
                    attention_backend=attention_backend,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(int(config.encoder_layers))
            ]
        )
        self.ln_post = nn.LayerNorm(hidden_size, **factory)
        self.conv2d1 = nn.Conv2d(1, downsample_size, 3, 2, padding=1, **factory)
        self.conv2d2 = nn.Conv2d(
            downsample_size, downsample_size, 3, 2, padding=1, **factory
        )
        self.conv2d3 = nn.Conv2d(
            downsample_size, downsample_size, 3, 2, padding=1, **factory
        )
        frequency_size = (((int(config.num_mel_bins) + 1) // 2 + 1) // 2 + 1) // 2
        self.conv_out = RowParallelLinear(
            downsample_size * frequency_size,
            hidden_size,
            bias=False,
            context=self.tp_context,
            device=device,
            dtype=dtype,
        )
        self.proj1 = ColumnParallelLinear(
            hidden_size,
            hidden_size,
            context=self.tp_context,
            device=device,
            dtype=dtype,
        )
        self.proj2 = RowParallelLinear(
            hidden_size,
            int(config.output_dim),
            context=self.tp_context,
            input_is_parallel=True,
            device=device,
            dtype=dtype,
        )
        self.activation = _activation(config.activation_function)
        self._packed_transformer = self.forward_packed_transformer

    def install_packed_transformer(self, forward) -> None:
        """Install an eager or compiled packed Transformer implementation."""

        if not callable(forward):
            raise TypeError("packed audio transformer must be callable")
        self._packed_transformer = forward

    def forward_packed_transformer(
        self, hidden_states: torch.Tensor, sequence_lengths: tuple[int, ...]
    ) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, sequence_lengths)
        hidden_states = self.ln_post(hidden_states)
        return self.proj2(self.activation(self.proj1(hidden_states)))

    def _sequence_lengths(
        self,
        aftercnn_lens: torch.Tensor,
        padded_window: int,
    ) -> tuple[int, ...]:
        window = padded_window * (self.n_window_infer // (self.n_window * 2))
        lengths: list[int] = []
        for total in aftercnn_lens.tolist():
            lengths.extend([window] * (int(total) // window))
            remainder = int(total) % window
            if remainder:
                lengths.append(remainder)
        return tuple(lengths)

    def forward(
        self,
        input_features: torch.Tensor,
        *,
        feature_lens: torch.Tensor,
    ) -> Qwen3ASRAudioEncoderOutput:
        aftercnn_lens = _output_lengths(feature_lens)
        chunk_count = torch.ceil(feature_lens / (self.n_window * 2)).long()
        chunk_lengths = torch.full(
            (int(chunk_count.sum()),),
            self.n_window * 2,
            dtype=torch.long,
            device=feature_lens.device,
        )
        tail_indices = F.pad(chunk_count, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_indices] = feature_lens % (self.n_window * 2)
        chunk_lengths[chunk_lengths == 0] = self.n_window * 2

        chunks = input_features.T.split(chunk_lengths.tolist(), dim=0)
        padded_features = nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(
            1, 2
        )
        lengths_after_cnn = _output_lengths(chunk_lengths)
        mask_after_cnn = nn.utils.rnn.pad_sequence(
            [
                torch.ones(int(length), dtype=torch.bool, device=input_features.device)
                for length in lengths_after_cnn.tolist()
            ],
            batch_first=True,
        )

        convolution_input = padded_features.unsqueeze(1)
        convolution_outputs = []
        for chunk in convolution_input.split(self.conv_chunksize, dim=0):
            chunk = F.gelu(self.conv2d1(chunk))
            chunk = F.gelu(self.conv2d2(chunk))
            convolution_outputs.append(F.gelu(self.conv2d3(chunk)))
        embeddings = torch.cat(convolution_outputs, dim=0)
        batch, channels, frequency, time = embeddings.shape
        embeddings = (
            embeddings.permute(0, 3, 1, 2)
            .contiguous()
            .view(batch, time, channels * frequency)
        )
        embeddings = self.conv_out(embeddings)
        positions = self.positional_embedding.positional_embedding[
            : embeddings.shape[1]
        ].to(dtype=embeddings.dtype)
        embeddings = embeddings + positions.unsqueeze(0)
        hidden_states = embeddings[mask_after_cnn]
        sequence_lengths = self._sequence_lengths(
            aftercnn_lens, int(mask_after_cnn.shape[-1])
        )
        if sum(sequence_lengths) != hidden_states.shape[0]:
            raise RuntimeError(
                "Qwen3-ASR packed sequence lengths do not match CNN output"
            )

        hidden_states = self._packed_transformer(hidden_states, sequence_lengths)
        return Qwen3ASRAudioEncoderOutput(hidden_states)


__all__ = ["Qwen3ASRAudioEncoder", "Qwen3ASRAudioEncoderOutput"]
