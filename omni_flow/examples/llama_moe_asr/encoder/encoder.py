"""DFSMN / LLaMA-style Transformer 音频编码器（推理用）。

迁移来源: ``mllm-infer-asr/mllminfer/src/processors/llama_moe_asr/encoder.py``。
三种 encoder 只提供批量推理接口，统一返回
``AudioEncoderModelOutput([B,T,D], [B,T])``。attention mask 约定为
``True=valid``；模型参数名不变，可直接 strict load 推理 checkpoint。

公开类
------
- ``AudioDFSMNConfig`` / ``AudioDFSMNEncoder`` — DFSMN 编码器
- ``AudioTransformerConfig`` / ``AudioTransformerEncoder`` — LLaMA 风格 Transformer 编码器
  （RMSNorm + RoPE + GQA + SwiGLU；推理时双向 attention）
"""

import math
from collections import OrderedDict
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from omni_flow.compute_flow.utils.modeling import (
    ColumnParallelLinear,
    ParallelPackedAttention,
    PackedSequenceInput,
    RMSNorm,
    RowParallelLinear,
    TensorParallelContext,
    materialize_packed_sequence_metadata,
)


class AudioEncoderModelOutput(NamedTuple):
    """Batch-preserving output shared by all Llama-MoE audio encoders.

    ``attention_mask`` uses ``True`` for valid encoder tokens.
    """

    last_hidden_state: Tensor
    attention_mask: Tensor


def _validate_attention_mask(attention_mask: Tensor, input_features: Tensor) -> Tensor:
    if attention_mask.ndim != 2:
        raise ValueError(
            "audio attention_mask must have shape [batch, time], "
            f"got {tuple(attention_mask.shape)}"
        )
    expected = tuple(input_features.shape[:2])
    if tuple(attention_mask.shape) != expected:
        raise ValueError(
            f"audio attention_mask shape must be {expected}, "
            f"got {tuple(attention_mask.shape)}"
        )
    return attention_mask.to(device=input_features.device, dtype=torch.bool)


# ---------------------------------------------------------------------------
# DFSMN
# ---------------------------------------------------------------------------


class FSMNLayer(nn.Module):
    """DEEP-FSMN layer with depthwise Conv1d memory + residual FFN."""

    def __init__(
        self,
        hidden_size,
        input_size,
        left_kernel_size,
        right_kernel_size,
        dilation=1,
        activation=None,
        dropout=0.0,
        context=None,
    ):
        super().__init__()

        self.memory_ln = nn.LayerNorm(input_size)
        self.memory = nn.Conv1d(
            input_size,
            input_size,
            kernel_size=left_kernel_size + right_kernel_size + 1,
            padding=0,
            stride=1,
            dilation=dilation,
            groups=input_size,
            bias=False,
        )
        self.ffn = nn.Sequential(
            *[
                nn.LayerNorm(input_size),
                ColumnParallelLinear(
                    input_size, hidden_size, context=context
                ),
                activation,
                RowParallelLinear(
                    hidden_size,
                    input_size,
                    context=context,
                    input_is_parallel=True,
                ),
            ]
        )
        self.dropout = nn.Dropout(dropout)

        self.left_kernel_size = left_kernel_size
        self.right_kernel_size = right_kernel_size
        self.dilation = dilation

    def forward(self, input_feat):
        residual = input_feat
        memory_input = self.memory_ln(input_feat).transpose(1, 2).contiguous()
        pad_input_fea = F.pad(
            memory_input,
            (
                self.left_kernel_size * self.dilation,
                self.right_kernel_size * self.dilation,
                0,
                0,
            ),
        )
        memory_out = self.memory(pad_input_fea).transpose(1, 2).contiguous()
        memory_out = self.dropout(memory_out) + residual

        residual = memory_out
        fc_output = self.ffn(memory_out)
        return fc_output + residual


class AudioDFSMNConfig:
    def __init__(self, **kwargs):
        self.input_size = kwargs.get("input_size", 1200)
        self.hidden_size = kwargs.get("hidden_size", 6144)
        self.proj_size = kwargs.get("proj_size", 1536)
        self.nlayer = kwargs.get("nlayer", 22)
        self.ndnn = kwargs.get("ndnn", 2)
        self.num_right_layers = kwargs.get("num_right_layers", 6)
        self.left_order = kwargs.get("left_order", 10)
        self.right_order = kwargs.get("right_order", 1)
        self.left_stride = kwargs.get("left_stride", 1)
        self.activation = kwargs.get("activation", "relu6")
        self.dropout = kwargs.get("dropout", 0.1)


class AudioDFSMNEncoder(nn.Module):
    """FSMN-based acoustic encoder (推理版本)。"""

    def __init__(
        self,
        config: AudioDFSMNConfig,
        *,
        context: TensorParallelContext | None = None,
    ):
        super().__init__()
        self.config = config
        self.context = context or TensorParallelContext()

        if config.activation == "relu6":
            self.activation = nn.ReLU6(inplace=True)
        elif config.activation == "relu2":
            self.activation = nn.Hardtanh(min_val=0, max_val=2, inplace=True)
        else:
            self.activation = nn.ReLU(inplace=True)

        self.ffn = nn.Sequential(
            *[
                ColumnParallelLinear(
                    config.input_size,
                    config.hidden_size,
                    context=self.context,
                ),
                self.activation,
                RowParallelLinear(
                    config.hidden_size,
                    config.proj_size,
                    bias=False,
                    context=self.context,
                    input_is_parallel=True,
                ),
            ]
        )

        self.fsmn_layers = nn.ModuleList(
            [
                FSMNLayer(
                    config.hidden_size,
                    config.proj_size,
                    config.left_order,
                    (
                        0
                        if i < (config.nlayer - config.num_right_layers)
                        else config.right_order
                    ),
                    config.left_stride,
                    activation=self.activation,
                    dropout=config.dropout,
                    context=self.context,
                )
                for i in range(config.nlayer)
            ]
        )

        if config.ndnn > 0:
            dnns = [
                RowParallelLinear(
                    config.proj_size,
                    config.hidden_size,
                    context=self.context,
                ),
                self.activation,
            ]
            for _ in range(config.ndnn - 1):
                dnns.extend(
                    [
                        RowParallelLinear(
                            config.hidden_size,
                            config.hidden_size,
                            context=self.context,
                        ),
                        self.activation,
                    ]
                )
        else:
            dnns = []
        self.dnn = nn.Sequential(*dnns)

    @property
    def output_embedding_dim(self):
        return (
            self.config.proj_size if self.config.ndnn == 0 else self.config.hidden_size
        )

    def forward(self, input_features, attention_mask):
        attention_mask = _validate_attention_mask(attention_mask, input_features)
        xs = self.ffn(input_features)
        for fsmn_layer in self.fsmn_layers:
            xs = xs * attention_mask.unsqueeze(-1)
            xs = fsmn_layer(xs)
        xs = xs * attention_mask.unsqueeze(-1)
        hidden_states = self.dnn(xs)
        return AudioEncoderModelOutput(hidden_states, attention_mask)


# ---------------------------------------------------------------------------
# LLaMA-style Transformer audio encoder（推理版本，非因果 attention）
# ---------------------------------------------------------------------------


class AudioTransformerConfig:
    def __init__(self, **kwargs):
        self.input_size = kwargs.get("input_size", 1200)
        self.hidden_size = kwargs.get("hidden_size", 1536)
        self.ffn_hidden_size = kwargs.get("ffn_hidden_size", 6144)
        self.num_attention_heads = kwargs.get("num_attention_heads", 16)
        self.num_query_groups = kwargs.get("num_query_groups", 8)
        self.nlayer = kwargs.get("nlayer", 22)
        self.dropout = kwargs.get("dropout", 0.0)
        self.layernorm_epsilon = kwargs.get("layernorm_epsilon", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1000000.0)
        self.attention_backend = kwargs.get("attention_backend", "sdpa")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_heads(self):
        return self.num_query_groups


class _RMSNorm(nn.Module):
    """Wrap inner RMSNorm into ``self.m`` for checkpoint name compatibility."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.m = RMSNorm(hidden_size, eps=eps)

    def forward(self, x):
        return self.m(x)


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(x, cos, sin):
    return (x * cos) + (_rotate_half(x) * sin)


class AudioTransformerLayer(nn.Module):
    def __init__(
        self,
        config: AudioTransformerConfig,
        *,
        context: TensorParallelContext | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        context = context or TensorParallelContext()
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_kv_heads
        head_dim = config.head_dim
        ffn_hidden_size = config.ffn_hidden_size

        self.input_layernorm = _RMSNorm(hidden_size, eps=config.layernorm_epsilon)
        self.self_attn = ParallelPackedAttention(
            hidden_size,
            num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            context=context,
            attention_backend=config.attention_backend,
            qkv_bias=False,
            proj_bias=False,
            device=device,
            dtype=dtype,
        )
        self.post_attention_layernorm = _RMSNorm(
            hidden_size, eps=config.layernorm_epsilon
        )
        self.gate_up_proj = ColumnParallelLinear(
            hidden_size,
            2 * ffn_hidden_size,
            bias=False,
            context=context,
            output_parts=(ffn_hidden_size, ffn_hidden_size),
            device=device,
            dtype=dtype,
        )
        self.down_proj = RowParallelLinear(
            ffn_hidden_size,
            hidden_size,
            bias=False,
            context=context,
            input_is_parallel=True,
            device=device,
            dtype=dtype,
        )
        self.dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        )

    def forward(self, hidden_states, sequence_lengths, cos, sin):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_output = self.self_attn(
            hidden_states,
            sequence_lengths,
            query_key_transform=lambda query, key: (
                _apply_rotary_pos_emb(query, cos, sin),
                _apply_rotary_pos_emb(key, cos, sin),
            ),
        )
        attn_output = self.dropout(attn_output)
        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        gate_up = self.gate_up_proj(hidden_states)
        gate, up = gate_up.chunk(2, dim=-1)
        ffn_output = self.down_proj(F.silu(gate) * up)
        ffn_output = self.dropout(ffn_output)
        hidden_states = residual + ffn_output

        return hidden_states


class AudioTransformerEncoder(nn.Module):
    """LLaMA-style Transformer encoder for audio (inference)。"""

    def __init__(
        self,
        config: AudioTransformerConfig,
        *,
        context: TensorParallelContext | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.config = config
        self.context = context or TensorParallelContext()
        self.input_proj = RowParallelLinear(
            config.input_size,
            config.hidden_size,
            bias=False,
            context=self.context,
            device=device,
            dtype=dtype,
        )
        self.layers = nn.ModuleList(
            [
                AudioTransformerLayer(
                    config,
                    context=self.context,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(config.nlayer)
            ]
        )
        self.final_norm = _RMSNorm(config.hidden_size, eps=config.layernorm_epsilon)

        head_dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._rope_max_cached = 0
        self._cos_cached = None
        self._sin_cached = None

    @property
    def output_embedding_dim(self):
        return self.config.hidden_size

    def _build_rope_cache(self, max_len, dtype, device):
        t = torch.arange(max_len, dtype=torch.float, device=device)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cached = emb.cos().to(dtype)[None, None, :, :]
        self._sin_cached = emb.sin().to(dtype)[None, None, :, :]
        self._rope_max_cached = max_len

    def forward(self, input_features, attention_mask):
        attention_mask = _validate_attention_mask(attention_mask, input_features)
        batch_size, time, _ = input_features.shape
        hidden_states = self.input_proj(input_features)
        sequence_lengths = tuple(int(value) for value in attention_mask.sum(1).tolist())
        hidden_states = torch.cat(
            [hidden_states[index, :length] for index, length in enumerate(sequence_lengths)],
            dim=0,
        )

        if time > self._rope_max_cached or self._cos_cached is None:
            self._build_rope_cache(
                max(time * 2, 8192), hidden_states.dtype, hidden_states.device
            )
        cos = torch.cat(
            [self._cos_cached[0, 0, :length] for length in sequence_lengths], dim=0
        ).unsqueeze(1)
        sin = torch.cat(
            [self._sin_cached[0, 0, :length] for length in sequence_lengths], dim=0
        ).unsqueeze(1)

        for layer in self.layers:
            hidden_states = layer(hidden_states, sequence_lengths, cos, sin)

        hidden_states = self.final_norm(hidden_states)
        padded = hidden_states.new_zeros(batch_size, time, hidden_states.shape[-1])
        for index, states in enumerate(hidden_states.split(sequence_lengths)):
            padded[index, : states.shape[0]] = states
        return AudioEncoderModelOutput(padded, attention_mask)


###############################################################################
# VGGTF: Conv2dSubsampling + sinusoidal PE + classic PreLN Transformer
# 参数命名严格与训练侧 audio_encoder.pt 一致，可 strict=True 加载。
###############################################################################


class AudioVGGTFConfig:
    """字段名 = adaptor_config.json 去掉 audio_encoder_ 前缀后的 key。"""

    def __init__(self, **kwargs):
        self.feat_dim = kwargs.get("feat_dim", 80)
        self.delta_order = kwargs.get("delta_order", 0)
        self.left = kwargs.get("left", 0)
        self.right = kwargs.get("right", 0)
        self.nhead = kwargs.get("nhead", 24)
        self.d_model = kwargs.get("d_model", 1920)
        self.dim_feedforward = kwargs.get("dim_feedforward", 5120)
        self.num_encoder_layers = kwargs.get("num_encoder_layers", 32)
        self.num_conv_layers = kwargs.get("num_conv_layers", 2)
        self.conv2d_stride = kwargs.get("conv2d_stride", "2,3")
        self.activation = kwargs.get("activation", "gelu")
        self.dropout = kwargs.get("dropout", 0.0)

        # 输入到 conv2d 的实际维度 = (delta_order+1) * (1+left+right) * feat_dim
        self.input_size = (
            (self.delta_order + 1) * (1 + self.left + self.right) * self.feat_dim
        )


def _get_activation_vggtf(name_or_callable):
    if name_or_callable is None:
        return lambda x: x
    if callable(name_or_callable):
        return name_or_callable
    name = name_or_callable.lower()
    try:
        return getattr(torch, name)
    except AttributeError:
        return getattr(F, name)


class TransformerPreLNEncoderLayer(nn.Module):
    """Pre-LN MHA + linear1/act/linear2 + final norm."""

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward,
        dropout=0.0,
        activation="gelu",
        context=None,
        attention_backend="sdpa",
        device=None,
        dtype=None,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        context = context or TensorParallelContext()
        self.self_attn = ParallelPackedAttention(
            d_model,
            nhead,
            context=context,
            attention_backend=attention_backend,
            qkv_bias=True,
            proj_bias=True,
            device=device,
            dtype=dtype,
        )
        self.dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = ColumnParallelLinear(
            d_model,
            dim_feedforward,
            context=context,
            device=device,
            dtype=dtype,
        )
        self.activation = _get_activation_vggtf(activation)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = RowParallelLinear(
            dim_feedforward,
            d_model,
            context=context,
            input_is_parallel=True,
            device=device,
            dtype=dtype,
        )
        self.dropout2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: Tensor,
        sequence_lengths: PackedSequenceInput,
    ) -> Tensor:
        prev_x = x
        x = self.norm1(x)
        x = self.self_attn(x, sequence_lengths)
        x = self.dropout(x)
        x = x + prev_x

        prev_x = x
        x = self.norm2(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        x = x + prev_x

        return self.norm3(x)


class Conv2dSubsampling(nn.Module):
    """两层 Conv2d 时间维下采样，stride 由 conv2d_stride='s0,s1' 控制。

    参数命名与 am18/huangzijian07 ckpt 一致：
        conv.subsampling/conv{i}, conv.subsampling/relu{i}, conv.subsampling/pad{i}
        affine, norm
    """

    def __init__(
        self,
        idim,
        odim,
        num_layers=2,
        stride="2,2",
        *,
        context=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        stride = list(map(int, stride.split(",")))
        self.num_layers = num_layers
        self.stride = stride

        layers = [("subsampling/pad0", nn.ConstantPad2d((0, 0, 2, 0), 0))]
        layers += [
            ("subsampling/conv0", nn.Conv2d(1, 32, 3, (stride[0], 1))),
            ("subsampling/relu0", nn.ReLU()),
        ]
        for i in range(1, num_layers):
            layers += [(f"subsampling/pad{i}", nn.ConstantPad2d((0, 0, 2, 0), 0))]
            layers += [
                (f"subsampling/conv{i}", nn.Conv2d(32, 32, 3, (stride[i], 1))),
                (f"subsampling/relu{i}", nn.ReLU()),
            ]
        self.conv = nn.Sequential(OrderedDict(layers))
        self.affine = RowParallelLinear(
            32 * (idim - 2 * num_layers),
            odim,
            context=context or TensorParallelContext(),
            device=device,
            dtype=dtype,
        )
        self.norm = nn.LayerNorm(odim)

    def forward(self, feats: Tensor, feat_mask: Tensor) -> tuple[Tensor, Tensor]:
        # feats: [T, B, D]
        outputs = feats.unsqueeze(1)
        outputs = outputs.permute(2, 1, 0, 3)
        outputs = self.conv(outputs)
        outputs = outputs.permute(2, 0, 1, 3).contiguous()
        T, B, C, D = outputs.size()
        outputs = self.affine(outputs.view(T, B, C * D))
        outputs = self.norm(outputs)

        for i in range(self.num_layers):
            feat_mask = feat_mask[:, :: self.stride[i]]

        return outputs, feat_mask


class PositionalEncoding(nn.Module):
    """Sinusoidal PE，按 [T, B, D] 输入；scale = sqrt(d_model)。"""

    def __init__(self, d_model, max_len=2000):
        super().__init__()
        self.d_model = d_model
        self.scale = math.sqrt(d_model)
        self.pe = None
        self._extend_pe(torch.tensor(0.0).expand(max_len, 1))

    def _extend_pe(self, x):
        T = x.size(0)
        if self.pe is None or self.pe.size(0) < T:
            pe = torch.zeros(T, self.d_model)
            position = torch.arange(0, T, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, self.d_model, 2, dtype=torch.float32)
                * -(math.log(10000.0) / self.d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.pe = pe.unsqueeze(1)
        self.pe = self.pe.to(x)

    def forward(self, x):
        self._extend_pe(x)
        return self.scale * x + self.pe[: x.size(0), :]


class _VGGTFTransformerEncoder(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, src, sequence_lengths):
        output = src
        for mod in self.layers:
            output = mod(output, sequence_lengths=sequence_lengths)
        return output


class VGGTFEncoder(nn.Module):
    """VGG+Transformer audio encoder。

    forward(input_features, attention_mask)
        input_features:   [B, T, C]
        attention_mask:   [B, T] True=valid frame
    return AudioEncoderModelOutput([B, T', D], [B, T'])
    """

    def __init__(
        self,
        config: AudioVGGTFConfig,
        *,
        context: TensorParallelContext | None = None,
        attention_backend: str = "sdpa",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.config = config
        self.context = context or TensorParallelContext()
        self.subsampling = Conv2dSubsampling(
            config.input_size,
            config.d_model,
            num_layers=config.num_conv_layers,
            stride=config.conv2d_stride,
            context=self.context,
            device=device,
            dtype=dtype,
        )
        self.pe = PositionalEncoding(config.d_model)
        self.pe_dropout = nn.Dropout(config.dropout)

        self.encoder = _VGGTFTransformerEncoder(
            [
                TransformerPreLNEncoderLayer(
                    config.d_model,
                    config.nhead,
                    config.dim_feedforward,
                    config.dropout,
                    config.activation,
                    context=self.context,
                    attention_backend=attention_backend,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(config.num_encoder_layers)
            ]
        )

    @property
    def output_embedding_dim(self):
        return self.config.d_model

    def forward(
        self,
        input_features: Tensor,
        attention_mask: Tensor,
    ) -> AudioEncoderModelOutput:
        attention_mask = _validate_attention_mask(attention_mask, input_features)
        # input_features [B, T, C] -> [T, B, C]
        sub_x, sub_kpm = self.subsampling(
            input_features.transpose(0, 1),
            ~attention_mask,
        )
        # PE + scale=sqrt(d_model)
        sub_x = self.pe_dropout(self.pe(sub_x))
        sequence_lengths = tuple(int(value) for value in (~sub_kpm).sum(1).tolist())
        batch_states = sub_x.transpose(0, 1)
        packed = torch.cat(
            [batch_states[index, :length] for index, length in enumerate(sequence_lengths)],
            dim=0,
        )
        packed_metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=packed.shape[0],
            device=packed.device,
        )
        packed = self.encoder(packed, sequence_lengths=packed_metadata)
        audio_embedding = packed.new_zeros(
            batch_states.shape[0], batch_states.shape[1], packed.shape[-1]
        )
        for index, states in enumerate(packed.split(sequence_lengths)):
            audio_embedding[index, : states.shape[0]] = states
        # 返回 [B, T', D]，audio_mask True=valid
        output_mask = ~sub_kpm
        return AudioEncoderModelOutput(audio_embedding, output_mask)
