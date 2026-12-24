# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral tensor-parallel Qwen3-ASR audio tower."""

from __future__ import annotations

import math
import os
from time import perf_counter
from omni_flow.utils import logging

logger = logging.getLogger(__name__)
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
from omni_flow.compute_flow.utils.cuda_graph import BucketedSequenceCUDAGraphRunner
from omni_flow.compute_flow.utils.modeling.attention import (
    materialize_packed_sequence_metadata,
    use_packed_sequence_metadata,
)

DEFAULT_TRANSFORMER_GRAPH_BUCKETS: tuple[int, ...] = (
    128,
    256,
    512,
    1024,
    2048,
    3072,
    4096,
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


def _output_length_int(length: int) -> int:
    remainder = length % 100
    features = (remainder - 1) // 2 + 1
    return ((features - 1) // 2 + 1 - 1) // 2 + 1 + (length // 100) * 13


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
        self, hidden_states: torch.Tensor, sequence_lengths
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
        self._transformer_graph_runner: BucketedSequenceCUDAGraphRunner | None = None
        self._use_channels_last = False

    def install_packed_transformer(self, forward) -> None:
        """Install an eager or compiled packed Transformer implementation."""

        if not callable(forward):
            raise TypeError("packed audio transformer must be callable")
        self._packed_transformer = forward

    def enable_runtime_optimizations(
        self,
        *,
        enable_cuda_graph: bool = True,
        graph_buckets: Sequence[int] = DEFAULT_TRANSFORMER_GRAPH_BUCKETS,
        use_channels_last: bool = True,
        warmup_conv_batches: Sequence[int] = (1, 8, 64, 192),
    ) -> tuple[int, ...]:
        """Warm up Conv2d kernels and capture bucketed Transformer CUDA graphs."""
        param = next(self.parameters())
        if param.device.type == "cpu":
            return ()
        device = param.device
        from omni_flow.compute_flow.utils.device import get_device_backend

        backend = get_device_backend(device)
        if not backend.is_available():
            return ()
        dtype = param.dtype
        if use_channels_last:
            self.conv2d1.to(memory_format=torch.channels_last)
            self.conv2d2.to(memory_format=torch.channels_last)
            self.conv2d3.to(memory_format=torch.channels_last)
            self._use_channels_last = True
        mel_bins = int(self.config.num_mel_bins)
        chunk_frames = self.n_window * 2
        with backend.device_context(device), torch.inference_mode():
            for n_chunks in warmup_conv_batches:
                n_chunks = min(int(n_chunks), self.conv_chunksize)
                if n_chunks <= 0:
                    continue
                probe = torch.zeros(
                    (n_chunks, 1, mel_bins, chunk_frames), device=device, dtype=dtype
                )
                if self._use_channels_last:
                    probe = probe.to(memory_format=torch.channels_last)
                probe = F.gelu(self.conv2d1(probe))
                probe = F.gelu(self.conv2d2(probe))
                _ = F.gelu(self.conv2d3(probe))
            backend.synchronize(device)
        if not enable_cuda_graph:
            return ()
        per_chunk_tokens = int(
            _output_lengths(torch.tensor([self.n_window * 2], dtype=torch.long)).item()
        )
        max_window = per_chunk_tokens * (self.n_window_infer // (self.n_window * 2))
        runner = BucketedSequenceCUDAGraphRunner(
            forward_fn=lambda hidden, meta, _extras: self._run_transformer_layers(hidden, meta),
            buckets=graph_buckets,
            hidden_dim=int(self.config.d_model),
            device=device,
            dtype=dtype,
            max_segment_len=max_window,
            max_segments=128,
            warmup_steps=3,
            log_prefix="audio_encoder.cuda_graph",
        )
        captured = runner.warmup_and_capture()
        if captured:
            self._transformer_graph_runner = runner
        return captured

    def _run_transformer_layers(
        self, hidden_states: torch.Tensor, sequence_lengths
    ) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, sequence_lengths)
        hidden_states = self.ln_post(hidden_states)
        return self.proj2(self.activation(self.proj1(hidden_states)))

    def forward_packed_transformer(
        self, hidden_states: torch.Tensor, sequence_lengths: tuple[int, ...]
    ) -> torch.Tensor:
        runner = self._transformer_graph_runner
        if runner is not None:
            graphed = runner.replay(hidden_states, sequence_lengths)
            if graphed is not None:
                return graphed
        metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=int(hidden_states.shape[0]),
            device=hidden_states.device,
        )
        with use_packed_sequence_metadata(metadata):
            return self._run_transformer_layers(hidden_states, metadata)

    def _sequence_lengths(
        self,
        aftercnn_lens: torch.Tensor | Sequence[int],
        padded_window: int,
    ) -> tuple[int, ...]:
        window = padded_window * (self.n_window_infer // (self.n_window * 2))
        values = (
            aftercnn_lens.tolist()
            if isinstance(aftercnn_lens, torch.Tensor)
            else aftercnn_lens
        )
        lengths: list[int] = []
        for total in values:
            total_int = int(total)
            lengths.extend([window] * (total_int // window))
            remainder = total_int % window
            if remainder:
                lengths.append(remainder)
        return tuple(lengths)

    def _get_host_int64_staging(self, name: str, size: int, is_cuda: bool) -> torch.Tensor:
        buf = getattr(self, name, None)
        if buf is None or buf.numel() < size:
            cap = max(size, 4096)
            with torch.inference_mode(False):
                buf = torch.empty(
                    cap, dtype=torch.long, device="cpu", pin_memory=is_cuda
                )
            setattr(self, name, buf)
        return buf

    def _pack_chunks_vectorized(
        self,
        input_features: torch.Tensor,
        chunk_lengths_list: list[int],
    ) -> torch.Tensor:
        num_chunks = len(chunk_lengths_list)
        max_chunk = max(chunk_lengths_list)
        mel_bins = int(input_features.shape[0])
        total_frames = int(input_features.shape[1])
        if total_frames == num_chunks * max_chunk and all(
            cl == max_chunk for cl in chunk_lengths_list
        ):
            return (
                input_features.view(mel_bins, num_chunks, max_chunk)
                .permute(1, 0, 2)
                .contiguous()
            )
        dst_indices_list: list[int] = []
        for c_idx, c_len in enumerate(chunk_lengths_list):
            base = c_idx * max_chunk
            dst_indices_list.extend(range(base, base + c_len))
        if input_features.is_cuda:
            host_buf = self._get_host_int64_staging(
                "_omni_chunk_dst_pin", total_frames, True
            )
            host_view = host_buf[:total_frames]
            host_view.copy_(torch.tensor(dst_indices_list, dtype=torch.long))
            dst_idx = host_view.to(device=input_features.device, non_blocking=True)
        else:
            dst_idx = torch.tensor(
                dst_indices_list, dtype=torch.long, device=input_features.device
            )
        padded_flat = input_features.new_zeros((num_chunks * max_chunk, mel_bins))
        padded_flat.index_copy_(0, dst_idx, input_features.T)
        return (
            padded_flat.view(num_chunks, max_chunk, mel_bins)
            .transpose(1, 2)
            .contiguous()
        )

    def _gather_valid_cnn_outputs(
        self,
        embeddings: torch.Tensor,
        lengths_after_cnn_list: list[int],
    ) -> torch.Tensor:
        num_chunks, time_dim, hidden_dim = embeddings.shape
        total_tokens = sum(lengths_after_cnn_list)
        if total_tokens == num_chunks * time_dim:
            return embeddings.reshape(total_tokens, hidden_dim)
        valid_indices_list: list[int] = []
        for c_idx, c_len in enumerate(lengths_after_cnn_list):
            base = c_idx * time_dim
            valid_indices_list.extend(range(base, base + c_len))
        if embeddings.is_cuda:
            host_buf = self._get_host_int64_staging(
                "_omni_valid_idx_pin", total_tokens, True
            )
            host_view = host_buf[:total_tokens]
            host_view.copy_(torch.tensor(valid_indices_list, dtype=torch.long))
            valid_idx = host_view.to(device=embeddings.device, non_blocking=True)
        else:
            valid_idx = torch.tensor(
                valid_indices_list, dtype=torch.long, device=embeddings.device
            )
        return embeddings.reshape(num_chunks * time_dim, hidden_dim).index_select(
            0, valid_idx
        )

    def forward(
        self,
        input_features: torch.Tensor,
        *,
        feature_lens: torch.Tensor,
        feature_lens_cpu: torch.Tensor | Sequence[int] | None = None,
    ) -> Qwen3ASRAudioEncoderOutput:
        trace = os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1"
        began = perf_counter() if trace else 0.0
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if trace and input_features.is_cuda else []
        if events:
            events[0].record()
        vectorized_pack = os.environ.get(
            "OMNI_FLOW_AUDIO_VECTORIZED_PACK", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        if vectorized_pack:
            if feature_lens_cpu is not None:
                lens_list = [
                    int(val)
                    for val in (
                        feature_lens_cpu.tolist()
                        if isinstance(feature_lens_cpu, torch.Tensor)
                        else feature_lens_cpu
                    )
                ]
            else:
                lens_list = [int(val) for val in feature_lens.tolist()]
            chunk_window = self.n_window * 2
            aftercnn_lens_list = [_output_length_int(length) for length in lens_list]
            chunk_lengths_list: list[int] = []
            for length in lens_list:
                full_chunks, rem = divmod(length, chunk_window)
                if full_chunks:
                    chunk_lengths_list.extend([chunk_window] * full_chunks)
                if rem or full_chunks == 0:
                    chunk_lengths_list.append(rem if rem else chunk_window)
            lengths_after_cnn_list = [
                _output_length_int(cl) for cl in chunk_lengths_list
            ]
            padded_features = self._pack_chunks_vectorized(
                input_features, chunk_lengths_list
            )
            padded_window_out = max(lengths_after_cnn_list)
            mask_after_cnn = None
        else:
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
            padded_window_out = int(mask_after_cnn.shape[-1])

        prepared = perf_counter() if trace else 0.0
        if events:
            events[1].record()
        convolution_input = padded_features.unsqueeze(1)
        if self._use_channels_last and convolution_input.is_cuda:
            convolution_input = convolution_input.to(memory_format=torch.channels_last)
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
        if vectorized_pack:
            hidden_states = self._gather_valid_cnn_outputs(
                embeddings, lengths_after_cnn_list
            )
            sequence_lengths = self._sequence_lengths(
                aftercnn_lens_list, padded_window_out
            )
        else:
            hidden_states = embeddings[mask_after_cnn]
            sequence_lengths = self._sequence_lengths(
                aftercnn_lens, padded_window_out
            )
        if sum(sequence_lengths) != hidden_states.shape[0]:
            raise RuntimeError(
                "Qwen3-ASR packed sequence lengths do not match CNN output"
            )

        convolution_done = perf_counter() if trace else 0.0
        if events:
            events[2].record()
        hidden_states = self._packed_transformer(hidden_states, sequence_lengths)
        submitted = perf_counter() if trace else 0.0
        if events:
            events[3].record()
            events[3].synchronize()
        if trace:
            finished = perf_counter()
            device_ms = [events[i].elapsed_time(events[i + 1]) for i in range(3)] if events else []
            logger.info("[ttft.asr.encoder.compute] begin_mono=%.9f end_mono=%.9f prepare_ms=%.3f cnn_pack_ms=%.3f transformer_submit_ms=%.3f drain_ms=%.3f device_intervals_ms=%s sequence_lengths=%s", began, finished, (prepared-began)*1000, (convolution_done-prepared)*1000, (submitted-convolution_done)*1000, (finished-submitted)*1000, device_ms, sequence_lengths)
        return Qwen3ASRAudioEncoderOutput(hidden_states)


__all__ = ["Qwen3ASRAudioEncoder", "Qwen3ASRAudioEncoderOutput"]
