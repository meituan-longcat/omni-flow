# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming Mimi codec for PersonaPlex (moshi-free).

Frame-clocked duplex needs a codec that encodes/decodes exactly one 80 ms frame
per call with state carried across the conversation. The ``moshi`` package
provided that; this module removes the dependency by combining:

- **transformers ``MimiModel``** (``kyutai/mimi`` — the same checkpoint family
  PersonaPlex ships) for the quantizer and every SEANet conv weight. Its
  streaming support only covers the encoder convs, so conv streaming is done
  here instead, uniformly.
- **Our own streaming wrappers** mirroring the Moshi reference semantics (MIT),
  verified against recorded reference outputs:
  * ``Conv1d``: left-context carry of ``effective_kernel - stride`` samples,
    zero-initialized at stream start (``pad_mode="constant"``).
  * ``ConvTranspose1d``: overlap-add tail carry of ``kernel - stride`` output
    samples, with the double-counted bias subtracted on merge.
  * transformer: the encoder/decoder transformers use a 250-position sliding
    context over a ring KV with absolute-offset RoPE. Hugging Face's cache path
    diverges once the window engages (position 250), so the transformers are
    reimplemented here on the same ring-KV design as
    ``personaplex_temporal.py`` and loaded directly from the PersonaPlex
    checkpoint's fused layout (LayerNorm + per-layer LayerScale + GELU FFN).

All per-stream state is ``[B, ...]`` with per-row reset (``reset_slot``), so the
codec composes with elastic slot recycling in batched duplex serving.
"""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import tensor_parallel_context

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_flow.compute_flow.utils.modeling import (
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelContext,
    load_parameter,
)

from .streaming_temporal import (
    _apply_rope,
    _RingKV,
)

from omni_flow.examples.personaplex.role_impl.protocol import (
    CODEBOOKS,
    FRAME_SAMPLES as FRAME_SIZE,
)


def _map_moshi_codec_weights(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Map bundled Moshi codec keys to ``transformers.MimiModel`` keys."""

    mapped: dict[str, torch.Tensor] = {}
    transformer_prefixes = ("encoder_transformer.", "decoder_transformer.")
    for name, tensor in state_dict.items():
        if name.startswith(transformer_prefixes):
            continue

        if name.startswith("encoder.model."):
            target = name.replace("encoder.model.", "encoder.layers.", 1)
            target = target.replace(".conv.conv.", ".conv.")
        elif name.startswith("decoder.model."):
            target = name.replace("decoder.model.", "decoder.layers.", 1)
            target = target.replace(".convtr.convtr.", ".conv.")
            target = target.replace(".conv.conv.", ".conv.")
        elif name.startswith("downsample.conv.conv.conv."):
            target = name.replace("downsample.conv.conv.conv.", "downsample.conv.", 1)
        elif name.startswith("upsample.convtr.convtr.convtr."):
            target = name.replace("upsample.convtr.convtr.convtr.", "upsample.conv.", 1)
        elif name.startswith("quantizer.rvq_first."):
            target = name.replace(
                "quantizer.rvq_first.",
                "quantizer.semantic_residual_vector_quantizer.",
                1,
            )
        elif name.startswith("quantizer.rvq_rest."):
            target = name.replace(
                "quantizer.rvq_rest.",
                "quantizer.acoustic_residual_vector_quantizer.",
                1,
            )
        else:
            raise KeyError(f"unrecognized PersonaPlex Mimi checkpoint key: {name}")

        target = target.replace(".vq.layers.", ".layers.")
        target = target.replace("._codebook._initialized", ".codebook.initialized")
        target = target.replace("._codebook.cluster_usage", ".codebook.cluster_usage")
        target = target.replace("._codebook.embedding_sum", ".codebook.embed_sum")
        mapped[target] = tensor
    return mapped


class _StreamConv1d:
    """Moshi ``RawStreamingConv1d``: causal left-context carry per call.

    ``pad_mode`` controls the stream-start left padding: SEANet convs use zeros
    (``constant``); the down/upsample resamplers use ``replicate`` (the first
    real sample), marked per row so elastic slot recycling re-primes correctly.
    """

    def __init__(self, conv: nn.Conv1d, pad_mode: str = "constant") -> None:
        self.conv = conv
        self.kernel = (conv.kernel_size[0] - 1) * conv.dilation[0] + 1
        self.stride = conv.stride[0]
        self.pad_mode = pad_mode
        self.prev: torch.Tensor | None = None
        self._fresh: torch.Tensor | None = None

    def reset(self, batch_size: int, device, dtype) -> None:
        pad = self.kernel - self.stride
        self.prev = torch.zeros(
            batch_size, self.conv.in_channels, pad, device=device, dtype=dtype
        )
        self._fresh = torch.ones(batch_size, dtype=torch.bool, device=device)

    def reset_slot(self, b: int) -> None:
        self.prev[b].zero_()
        self._fresh[b] = True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_mode == "replicate":
            pad = self.prev.shape[-1]
            edge = x[..., 0:1].expand(-1, -1, pad)
            fresh = self._fresh.to(x.device).view(-1, 1, 1)
            self.prev.copy_(torch.where(fresh, edge.to(self.prev.dtype), self.prev))
        self._fresh[:] = False
        x = torch.cat([self.prev, x], dim=-1)
        t = x.shape[-1]
        num_frames = max(0, (t - self.kernel) // self.stride + 1)
        self.prev.copy_(x[..., num_frames * self.stride :])
        if num_frames == 0:
            return x.new_zeros(x.shape[0], self.conv.out_channels, 0)
        return self.conv(x[..., : (num_frames - 1) * self.stride + self.kernel])


class _StreamConvTr1d:
    """Moshi ``RawStreamingConvTranspose1d``: overlap-add tail carry per call."""

    def __init__(self, conv: nn.ConvTranspose1d) -> None:
        self.conv = conv
        self.kernel = conv.kernel_size[0]
        self.stride = conv.stride[0]
        self.partial: torch.Tensor | None = None

    def reset(self, batch_size: int, device, dtype) -> None:
        self.partial = torch.zeros(
            batch_size,
            self.conv.out_channels,
            self.kernel - self.stride,
            device=device,
            dtype=dtype,
        )
        self._fresh = torch.ones(batch_size, dtype=torch.bool, device=device)

    def reset_slot(self, b: int) -> None:
        self.partial[b].zero_()
        self._fresh[b] = True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        length = out.shape[-1]
        tail = self.kernel - self.stride
        pt = self.partial.shape[-1]
        merge = self.partial.clone()
        if self.conv.bias is not None:
            # The carried tail already includes the bias; the fresh output adds
            # it again, so subtract one copy -- except on a row's very first
            # frame, where the carry is zeros by construction.
            merge = merge - self.conv.bias[:, None]
            merge = torch.where(
                self._fresh.view(-1, 1, 1), torch.zeros_like(merge), merge
            )
            self._fresh[:] = False
        out[..., :pt] += merge
        self.partial.copy_(out[..., length - tail :])
        return out[..., : length - tail]


class _MimiTransformerLayer(nn.Module):
    """Moshi mimi transformer layer: LayerNorm, LayerScale, GELU FFN, no biases."""

    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        ffn: int = 2048,
        *,
        context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__()
        self.context = tensor_parallel_context(context)
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if num_heads % self.context.world_size:
            raise ValueError("Mimi attention heads must be divisible by TP size")
        self.local_heads = num_heads // self.context.world_size
        self.qkv = ColumnParallelLinear(
            dim,
            3 * dim,
            bias=False,
            context=self.context,
            output_parts=(dim, dim, dim),
        )
        self.proj = RowParallelLinear(
            dim,
            dim,
            bias=False,
            context=self.context,
            input_is_parallel=True,
        )
        self.fc1 = ColumnParallelLinear(dim, ffn, bias=False, context=self.context)
        self.fc2 = RowParallelLinear(
            ffn,
            dim,
            bias=False,
            context=self.context,
            input_is_parallel=True,
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.scale1 = nn.Parameter(torch.empty(dim))
        self.scale2 = nn.Parameter(torch.empty(dim))

    def forward(
        self, x: torch.Tensor, kv: _RingKV, offset: torch.Tensor, context: int
    ) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        qkv = qkv.view(B, T, 3, self.local_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = _apply_rope(q, k, offset)
        keys, values, pos_k = kv.complete(k, v)
        pos_k = pos_k.view(pos_k.shape[0], 1, pos_k.shape[1])
        pos_q = offset + torch.arange(T, device=q.device, dtype=torch.long).view(
            1, -1, 1
        )
        delta = pos_q - pos_k
        attn_bias = (pos_k >= 0) & (delta >= 0) & (delta < context)
        attn = F.scaled_dot_product_attention(
            q, keys, values, attn_bias.unsqueeze(1), dropout_p=0.0
        )
        attn = attn.transpose(1, 2).reshape(B, T, self.local_heads * self.head_dim)
        x = x + self.scale1 * self.proj(attn)
        h = self.norm2(x)
        h = self.fc2(F.gelu(self.fc1(h)))
        return x + self.scale2 * h


class _MimiStreamingTransformer(nn.Module):
    """The 8-layer mimi encoder/decoder transformer as a stateful stepper."""

    def __init__(
        self,
        num_layers: int = 8,
        dim: int = 512,
        num_heads: int = 8,
        context: int = 250,
        *,
        tp_context=None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.context = context
        self.tp_context = tensor_parallel_context(tp_context)
        self.layers = nn.ModuleList(
            [
                _MimiTransformerLayer(dim, num_heads, context=self.tp_context)
                for _ in range(num_layers)
            ]
        )
        self._kv: list[_RingKV] | None = None
        self._offset: torch.Tensor | None = None

    def streaming_init(self, batch_size: int) -> None:
        p = next(self.parameters())
        heads = self.layers[0].local_heads
        hd = self.layers[0].head_dim
        self._kv = [
            _RingKV(batch_size, heads, hd, self.context, p.device, p.dtype)
            for _ in self.layers
        ]
        self._offset = torch.zeros(1, device=p.device, dtype=torch.long)

    def reset_streaming(self) -> None:
        for kv in self._kv:
            kv.reset()
        self._offset.zero_()

    def reset_slot(self, b: int) -> None:
        for kv in self._kv:
            kv.reset_slot(b)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``[B, T, dim]`` (T = positions this frame, typically 2)."""
        for layer, kv in zip(self.layers, self._kv):
            x = layer(x, kv, self._offset, self.context)
        self._offset.add_(x.shape[1])
        return x

    def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str) -> int:
        loaded = 0
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                base = f"{prefix}.transformer.layers.{i}"
                pairs = [
                    (layer.qkv.weight, f"{base}.self_attn.in_proj_weight"),
                    (layer.proj.weight, f"{base}.self_attn.out_proj.weight"),
                    (layer.fc1.weight, f"{base}.linear1.weight"),
                    (layer.fc2.weight, f"{base}.linear2.weight"),
                    (layer.norm1.weight, f"{base}.norm1.weight"),
                    (layer.norm1.bias, f"{base}.norm1.bias"),
                    (layer.norm2.weight, f"{base}.norm2.weight"),
                    (layer.norm2.bias, f"{base}.norm2.bias"),
                    (layer.scale1, f"{base}.layer_scale_1.scale"),
                    (layer.scale2, f"{base}.layer_scale_2.scale"),
                ]
                for param, name in pairs:
                    value = state_dict[name]
                    if param.ndim == value.ndim:
                        load_parameter(param, value)
                    else:
                        param.data.copy_(value.reshape(param.shape).to(param.dtype))
                    loaded += 1
        return loaded


def _walk_seanet(layers) -> list[tuple[str, object]]:
    """Wrap a Hugging Face Mimi SEANet layer list with streaming conv state."""
    stages: list[tuple[str, object]] = []
    for layer in layers:
        kind = type(layer).__name__
        if kind == "MimiConv1d":
            stages.append(("conv", _StreamConv1d(layer.conv)))
        elif kind == "MimiConvTranspose1d":
            stages.append(("convtr", _StreamConvTr1d(layer.conv)))
        elif kind == "ELU":
            stages.append(("act", layer))
        elif kind == "MimiResnetBlock":
            block = (
                layer.block[0],
                _StreamConv1d(layer.block[1].conv),
                layer.block[2],
                _StreamConv1d(layer.block[3].conv),
            )
            stages.append(("res", block))
        else:  # pragma: no cover - unexpected layer type
            raise ValueError(f"unhandled Mimi SEANet layer: {kind}")
    return stages


class PersonaPlexMimiCodec(nn.Module):
    """Streaming Mimi encode/decode at one 80 ms frame per call (moshi-free)."""

    def __init__(
        self,
        checkpoint: str | None = None,
        device: str = "cuda",
        *,
        load_weights: bool = True,
        tp_context: TensorParallelContext | None = None,
        component: str = "full",
    ) -> None:
        super().__init__()
        from transformers import MimiConfig, MimiModel

        self.device = torch.device(device)
        self.tp_context = tensor_parallel_context(tp_context)
        if component not in {"full", "encoder", "decoder"}:
            raise ValueError(f"unsupported Mimi component {component!r}")
        self.component = component

        # The PersonaPlex repo ships the reference mimi checkpoint in the moshi
        # fused layout. Build the matching Transformers graph locally, then load
        # every codec tensor from that bundled checkpoint. Only the two HF
        # transformer stacks remain absent because the streaming implementations
        # below replace them with the checkpoint's fused QKV layout.
        self.model = MimiModel(MimiConfig())
        # The fused streaming transformers below replace these unloaded HF
        # stacks. Drop their randomly initialized weights before moving Mimi to
        # the target device.
        del self.model.encoder_transformer, self.model.decoder_transformer
        if component == "decoder":
            del self.model.encoder, self.model.downsample
        if component == "encoder":
            del self.model.decoder, self.model.upsample
        if component != "decoder":
            self.encoder_transformer = _MimiStreamingTransformer(
                tp_context=self.tp_context
            )
            self._encoder_transformer_step = self.encoder_transformer.step
        if component != "encoder":
            self.decoder_transformer = _MimiStreamingTransformer(
                tp_context=self.tp_context
            )
            self._decoder_transformer_step = self.decoder_transformer.step

        m = self.model
        self._enc_stages = (
            _walk_seanet(m.encoder.layers) if component != "decoder" else ()
        )
        self._downsample = (
            _StreamConv1d(m.downsample.conv, pad_mode="replicate")
            if component != "decoder"
            else None
        )
        self._upsample = (
            _StreamConvTr1d(m.upsample.conv)
            if component != "encoder"
            else None
        )
        self._dec_stages = (
            _walk_seanet(m.decoder.layers) if component != "encoder" else ()
        )
        self._batch_size: int | None = None
        if load_weights:
            if checkpoint is None:
                raise FileNotFoundError(
                    "PersonaPlex Mimi requires a local checkpoint path; "
                    "automatic model downloads are disabled"
                )
            self.load_checkpoint(checkpoint)
            self.prepare_device()

    def load_checkpoint(self, checkpoint: str) -> None:
        """Load PersonaPlex's fused codec checkpoint into local/TP modules."""

        from safetensors.torch import load_file

        state = load_file(checkpoint, device="cpu")
        if self.component != "full":
            shared = ("quantizer.",)
            branch = (
                ("encoder.model.", "downsample.", "encoder_transformer.")
                if self.component == "encoder"
                else ("decoder.model.", "upsample.", "decoder_transformer.")
            )
            state = {
                name: value
                for name, value in state.items()
                if name.startswith(shared + branch)
            }
        incompatible = self.model.load_state_dict(
            _map_moshi_codec_weights(state), strict=False
        )
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "PersonaPlex Mimi checkpoint did not exactly cover the codec: "
                f"missing={sorted(incompatible.missing_keys)}, "
                f"unexpected={sorted(incompatible.unexpected_keys)}"
            )
        n_enc = (
            self.encoder_transformer.load_weights(state, "encoder_transformer")
            if self.component != "decoder"
            else 0
        )
        n_dec = (
            self.decoder_transformer.load_weights(state, "decoder_transformer")
            if self.component != "encoder"
            else 0
        )
        expected = (
            80 if self.component != "decoder" else 0,
            80 if self.component != "encoder" else 0,
        )
        if (n_enc, n_dec) != expected:
            raise RuntimeError(
                f"Mimi transformer load count mismatch: {(n_enc, n_dec)} != {expected}"
            )

    def prepare_device(self) -> None:
        """Move the complete codec to its target device after managed loading."""

        self.to(self.device).eval().requires_grad_(False)
        self.dtype = next(self.model.parameters()).dtype

    # -- streaming state ------------------------------------------------------

    def _conv_states(self):
        for _, stage in (*self._enc_stages, *self._dec_stages):
            if isinstance(stage, (_StreamConv1d, _StreamConvTr1d)):
                yield stage
            elif isinstance(stage, tuple):
                yield stage[1]
                yield stage[3]
        if self._downsample is not None:
            yield self._downsample
        if self._upsample is not None:
            yield self._upsample

    def streaming_init(self, batch_size: int) -> None:
        self._batch_size = batch_size
        for s in self._conv_states():
            s.reset(batch_size, self.device, self.dtype)
        if hasattr(self, "encoder_transformer"):
            self.encoder_transformer.streaming_init(batch_size)
        if hasattr(self, "decoder_transformer"):
            self.decoder_transformer.streaming_init(batch_size)

    def reset_streaming(self) -> None:
        assert self._batch_size is not None
        for state in self._conv_states():
            for b in range(self._batch_size):
                state.reset_slot(b)
        if hasattr(self, "encoder_transformer"):
            self.encoder_transformer.reset_streaming()
        if hasattr(self, "decoder_transformer"):
            self.decoder_transformer.reset_streaming()

    def reset_slot(self, b: int) -> None:
        for s in self._conv_states():
            s.reset_slot(b)
        if hasattr(self, "encoder_transformer"):
            self.encoder_transformer.reset_slot(b)
        if hasattr(self, "decoder_transformer"):
            self.decoder_transformer.reset_slot(b)

    @staticmethod
    def _clone_ring(kv: _RingKV) -> _RingKV:
        clone = _RingKV(
            int(kv.cache.shape[1]),
            int(kv.cache.shape[2]),
            int(kv.cache.shape[4]),
            int(kv.capacity),
            kv.cache.device,
            kv.cache.dtype,
        )
        clone.cache.copy_(kv.cache)
        clone.end_offset.copy_(kv.end_offset)
        clone.start_offset.copy_(kv.start_offset)
        return clone

    def capture_streaming_state(self, *, copy: bool = False) -> dict[str, object]:
        """Capture state references, or values for a fixed-address graph slot."""
        conv = []
        for state in self._conv_states():
            if isinstance(state, _StreamConv1d):
                values = (state.prev, state._fresh)
                row = (
                    ("conv", *(item.clone() for item in values))
                    if copy
                    else ("conv", *values)
                )
            else:
                values = (state.partial, state._fresh)
                row = (
                    ("convtr", *(item.clone() for item in values))
                    if copy
                    else ("convtr", *values)
                )
            conv.append(row)
        bundle = {
            "batch_size": self._batch_size,
            "conv": conv,
        }
        if hasattr(self, "encoder_transformer"):
            bundle["encoder_kv"] = (
                [self._clone_ring(kv) for kv in self.encoder_transformer._kv]
                if copy else self.encoder_transformer._kv
            )
            bundle["encoder_offset"] = (
                self.encoder_transformer._offset.clone()
                if copy else self.encoder_transformer._offset
            )
        if hasattr(self, "decoder_transformer"):
            bundle["decoder_kv"] = (
                [self._clone_ring(kv) for kv in self.decoder_transformer._kv]
                if copy else self.decoder_transformer._kv
            )
            bundle["decoder_offset"] = (
                self.decoder_transformer._offset.clone()
                if copy else self.decoder_transformer._offset
            )
        return bundle

    def restore_streaming_state(
        self, bundle: dict[str, object], *, copy: bool = False
    ) -> None:
        states = list(self._conv_states())
        saved = bundle["conv"]
        if len(states) != len(saved):
            raise RuntimeError("PersonaPlex Mimi state layout changed")
        for state, row in zip(states, saved):
            kind, value, fresh = row
            if copy:
                target = state.prev if kind == "conv" else state.partial
                target.copy_(value)
                state._fresh.copy_(fresh)
            elif kind == "conv":
                state.prev, state._fresh = value, fresh
            else:
                state.partial, state._fresh = value, fresh
        self._batch_size = int(bundle["batch_size"])
        if hasattr(self, "encoder_transformer"):
            if copy:
                for target, source in zip(
                    self.encoder_transformer._kv, bundle["encoder_kv"]
                ):
                    target.cache.copy_(source.cache)
                    target.end_offset.copy_(source.end_offset)
                    target.start_offset.copy_(source.start_offset)
                self.encoder_transformer._offset.copy_(bundle["encoder_offset"])
            else:
                self.encoder_transformer._kv = bundle["encoder_kv"]
                self.encoder_transformer._offset = bundle["encoder_offset"]
        if hasattr(self, "decoder_transformer"):
            if copy:
                for target, source in zip(
                    self.decoder_transformer._kv, bundle["decoder_kv"]
                ):
                    target.cache.copy_(source.cache)
                    target.end_offset.copy_(source.end_offset)
                    target.start_offset.copy_(source.start_offset)
                self.decoder_transformer._offset.copy_(bundle["decoder_offset"])
            else:
                self.decoder_transformer._kv = bundle["decoder_kv"]
                self.decoder_transformer._offset = bundle["decoder_offset"]

    # -- per-frame codec -------------------------------------------------------

    def install_encoder_transformer_step(self, step) -> None:
        """Install an eager or compiled encoder transformer step."""

        if self.component == "decoder":
            raise RuntimeError("decoder-only Mimi has no encoder transformer")
        if not callable(step):
            raise TypeError("encoder transformer step must be callable")
        self._encoder_transformer_step = step

    def install_decoder_transformer_step(self, step) -> None:
        """Install an eager or compiled transformer step implementation."""

        if self.component == "encoder":
            raise RuntimeError("encoder-only Mimi has no decoder transformer")
        if not callable(step):
            raise TypeError("decoder transformer step must be callable")
        self._decoder_transformer_step = step

    @staticmethod
    def _run_stages(x: torch.Tensor, stages) -> torch.Tensor:
        for kind, stage in stages:
            if kind == "res":
                act0, conv1, act2, conv3 = stage
                x = x + conv3(act2(conv1(act0(x))))
            else:
                x = stage(x)
        return x

    @torch.no_grad()
    def encode_frame(self, pcm: torch.Tensor) -> torch.Tensor:
        """``[B, frame_size]`` float PCM -> ``[B, 8]`` codes."""
        if self.component == "decoder":
            raise RuntimeError("decoder-only Mimi does not expose encode_frame")
        x = pcm.to(self.device, self.dtype).view(-1, 1, FRAME_SIZE)
        x = self._run_stages(x, self._enc_stages)
        x = self._encoder_transformer_step(x.transpose(1, 2)).transpose(1, 2)
        x = self._downsample(x)
        codes = self.model.quantizer.encode(x)  # [Q, B, T]
        return codes[:CODEBOOKS, :, 0].transpose(0, 1).contiguous()

    @torch.no_grad()
    def decode_frame(self, codes: torch.Tensor) -> torch.Tensor:
        """``[B, 8]`` codes -> ``[B, frame_size]`` float PCM."""
        if self.component == "encoder":
            raise RuntimeError("encoder-only Mimi does not expose decode_frame")
        emb = self.model.quantizer.decode(codes.to(self.device).view(-1, CODEBOOKS, 1))
        return self.decode_embedding(emb)

    @torch.no_grad()
    def decode_embedding(self, emb: torch.Tensor) -> torch.Tensor:
        """Decode a pre-quantized ``[B, channels, 1]`` frame.

        Keeping the Transformers residual-quantizer lookup outside this region
        avoids its per-call scalar allocation during CUDA Graph capture.
        """
        if self.component == "encoder":
            raise RuntimeError("encoder-only Mimi does not expose decode_embedding")
        emb = self._upsample(emb)
        emb = self._decoder_transformer_step(emb.transpose(1, 2)).transpose(1, 2)
        x = self._run_stages(emb, self._dec_stages)
        return x[:, 0, :]

    @torch.no_grad()
    def decode_frames(self, codes: torch.Tensor) -> torch.Tensor:
        """``[B, 8, F]`` codes -> ``[B, F * frame_size]`` float PCM."""
        if self.component == "encoder":
            raise RuntimeError("encoder-only Mimi does not expose decode_frames")
        emb = self.model.quantizer.decode(codes.to(self.device))
        emb = self._upsample(emb)
        emb = self._decoder_transformer_step(emb.transpose(1, 2)).transpose(1, 2)
        x = self._run_stages(emb, self._dec_stages)
        return x[:, 0, :]
