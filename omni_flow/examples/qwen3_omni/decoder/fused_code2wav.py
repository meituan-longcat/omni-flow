"""Fused channels-last Qwen3-Omni Code2Wav and stateful incremental decoder."""

from __future__ import annotations

import logging
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeCode2WavConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeCausalConvNet,
    Qwen3OmniMoeCausalTransConvNet,
    Qwen3OmniMoeCode2Wav,
    Qwen3OmniMoeCode2WavDecoderBlock,
    Qwen3OmniMoeCode2WavDecoderResidualUnit,
    Qwen3OmniMoeCode2WavTransformerLayer,
    Qwen3OmniMoeCode2WavTransformerModel,
    Qwen3OmniMoeConvNeXtBlock,
    Qwen3OmniMoeSnakeBeta,
)

from .codec_state_pool import (
    CodecStatePool,
    CodecStateSpec,
    RingAddresses,
    ring_addresses,
)
from .incremental_codec import (
    SlotDecode,
    conv_stack_state_layout,
    slot_conv_stack,
)
from .kernels import (
    SnakeBetaCoefficients,
    channels_last_conv1d,
    channels_last_conv_transpose1d,
    channels_last_weight,
    clamped_single_output_conv,
    run_fused_snake_beta,
)

logger = logging.getLogger(__name__)

try:
    import sgl_kernel as _sgl_kernel
except Exception:  # pragma: no cover
    _sgl_kernel = None

try:
    from sglang.kernels.ops.activation import silu_and_mul as _sgl_silu_and_mul
except Exception:  # pragma: no cover
    _sgl_silu_and_mul = None

try:
    from sglang.kernels.ops.attention.rope import (
        apply_rope_inplace as _sgl_apply_rope_inplace,
        apply_rope_inplace_with_kvcache as _sgl_apply_rope_inplace_with_kvcache,
    )
except Exception:  # pragma: no cover
    _sgl_apply_rope_inplace = None
    _sgl_apply_rope_inplace_with_kvcache = None

try:
    from sglang.kernels.ops.attention.flash_attention import (
        flash_attn_with_kvcache as _sgl_flash_attn_with_kvcache,
    )
    from sglang.kernels.ops.attention.flash_attention_v3 import (
        _is_fa3_supported as _sgl_is_fa3_supported,
    )
except Exception:  # pragma: no cover
    _sgl_flash_attn_with_kvcache = None
    _sgl_is_fa3_supported = None


def _rmsnorm(
    hidden_states: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if _sgl_kernel is not None and hidden_states.is_cuda and hidden_states.dtype in (
        torch.bfloat16,
        torch.float16,
    ):
        return _sgl_kernel.rmsnorm(hidden_states, weight, eps)
    input_dtype = hidden_states.dtype
    x_fp32 = hidden_states.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    return weight * (x_fp32 * torch.rsqrt(variance + eps)).to(input_dtype)


def _silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.is_cuda and gate_up.dtype in (torch.bfloat16, torch.float16):
        if _sgl_silu_and_mul is not None:
            return _sgl_silu_and_mul(gate_up)
        if _sgl_kernel is not None:
            return _sgl_kernel.silu_and_mul(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _apply_rope_neox_torch(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """In-place NeoX RoPE fallback for CPU or fp32 tensors."""
    head_dim = query.shape[-1]
    half = head_dim // 2
    cs = cos_sin_cache[positions]
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)

    def _rotate_inplace(tensor: torch.Tensor) -> None:
        orig_dtype = tensor.dtype
        x = tensor.float()
        x1 = x[..., :half]
        x2 = x[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        tensor[..., :half].copy_(out1.to(orig_dtype))
        tensor[..., half:].copy_(out2.to(orig_dtype))

    _rotate_inplace(query)
    _rotate_inplace(key)


def _apply_rope_inplace(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    if (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and _sgl_apply_rope_inplace is not None
    ):
        _sgl_apply_rope_inplace(query, key, cos_sin_cache, positions, is_neox=True)
        return
    if (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and _sgl_kernel is not None
    ):
        num_tokens = query.shape[0]
        head_dim = query.shape[-1]
        _sgl_kernel.rotary_embedding(
            positions,
            query.reshape(num_tokens, -1),
            key.reshape(num_tokens, -1),
            head_dim,
            cos_sin_cache,
            True,
        )
        return
    _apply_rope_neox_torch(query, key, cos_sin_cache, positions)


def _apply_rope_inplace_with_kvcache(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    write_rows: torch.Tensor,
) -> None:
    if (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and _sgl_apply_rope_inplace_with_kvcache is not None
    ):
        _sgl_apply_rope_inplace_with_kvcache(
            query,
            key,
            value,
            key_cache,
            value_cache,
            cos_sin_cache,
            positions,
            write_rows,
            is_neox=True,
        )
        return
    _apply_rope_inplace(query, key, cos_sin_cache, positions)
    num_tokens = key.shape[0]
    key_cache.index_copy_(0, write_rows, key.reshape(num_tokens, -1))
    value_cache.index_copy_(0, write_rows, value.reshape(num_tokens, -1))


def _fa3_paged_supported(device: torch.device, dtype: torch.dtype) -> bool:
    if (
        device.type != "cuda"
        or dtype not in (torch.bfloat16, torch.float16)
        or _sgl_flash_attn_with_kvcache is None
    ):
        return False
    if _sgl_is_fa3_supported is not None:
        try:
            return bool(_sgl_is_fa3_supported())
        except Exception:
            return False
    major, _ = torch.cuda.get_device_capability(device)
    return major in (8, 9)


def merge_projection_weights(layers: Iterable[torch.nn.Module]) -> None:
    """Pack per-layer Q/K/V and Gate/Up projections into contiguous matrices."""
    for layer in layers:
        attention, mlp = layer.self_attn, layer.mlp
        projections = (attention.q_proj, attention.k_proj, attention.v_proj)
        attention.qkv_weight = torch.cat(
            [projection.weight.data for projection in projections], dim=0
        ).contiguous()
        start = 0
        for projection in projections:
            out_features = projection.weight.shape[0]
            projection.weight.data = attention.qkv_weight[start : start + out_features]
            start += out_features
        mlp.gate_up_weight = torch.cat(
            (mlp.gate_proj.weight.data, mlp.up_proj.weight.data), dim=0
        ).contiguous()
        mlp.gate_proj.weight.data = mlp.gate_up_weight[: mlp.intermediate_size]
        mlp.up_proj.weight.data = mlp.gate_up_weight[mlp.intermediate_size :]


def causal_conv(
    module: Qwen3OmniMoeCausalConvNet, hidden_states: torch.Tensor
) -> torch.Tensor:
    conv = module.conv
    assert conv.stride == (1,)
    length = hidden_states.shape[1]
    padded = F.pad(hidden_states, (0, 0, module.padding, (-length) % conv.dilation[0]))
    return channels_last_conv1d(padded, conv, conv.weight, conv.bias, length)


def causal_transconv(
    module: Qwen3OmniMoeCausalTransConvNet, hidden_states: torch.Tensor
) -> torch.Tensor:
    conv = module.conv
    output = channels_last_conv_transpose1d(hidden_states, conv, conv.weight, conv.bias)
    return output[:, module.left_pad : output.shape[1] - module.right_pad].contiguous()


def channels_last_block(
    module: torch.nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    if isinstance(module, Qwen3OmniMoeCausalConvNet):
        return causal_conv(module, hidden_states)
    if isinstance(module, Qwen3OmniMoeCausalTransConvNet):
        return causal_transconv(module, hidden_states)
    if isinstance(module, Qwen3OmniMoeSnakeBeta) or type(module).__name__ in (
        "Qwen3OmniMoeSnakeBeta",
        "SnakeBeta",
        "FusedSnakeBeta",
    ):
        return module(hidden_states.transpose(1, 2)).transpose(1, 2)
    if isinstance(module, Qwen3OmniMoeConvNeXtBlock):
        normed = module.norm(
            module.dwconv(hidden_states.transpose(1, 2)).transpose(1, 2)
        )
        return hidden_states + module.gamma * module.pwconv2(
            module.act(module.pwconv1(normed))
        )
    if isinstance(module, Qwen3OmniMoeCode2WavDecoderResidualUnit):
        output = hidden_states
        for block in (module.act1, module.conv1, module.act2, module.conv2):
            output = channels_last_block(block, output)
        return output + hidden_states
    if isinstance(module, Qwen3OmniMoeCode2WavDecoderBlock):
        for block in module.block:
            hidden_states = channels_last_block(block, hidden_states)
        return hidden_states
    raise TypeError(
        f"Unsupported module in channels-last Code2Wav: {type(module).__name__}"
    )


class FusedCode2WavTransformer(torch.nn.Module):
    """Fused Code2Wav pre-transformer with merged QKV / gate-up and KV-ring stepping."""

    def __init__(
        self,
        transformer: Qwen3OmniMoeCode2WavTransformerModel,
        *,
        max_positions: int = 65536,
    ) -> None:
        super().__init__()
        rotary = transformer.rotary_emb
        assert not transformer.config.attention_bias
        assert transformer.config.hidden_act == "silu"
        assert rotary.rope_type == "default"
        self.transformer = transformer
        self.max_positions = int(max_positions)
        positions = torch.arange(
            self.max_positions,
            device=rotary.inv_freq.device,
            dtype=torch.float32,
        )
        angles = torch.outer(positions, rotary.inv_freq.float())
        self.register_buffer(
            "cos_sin_cache",
            (torch.cat((angles.cos(), angles.sin()), dim=-1) * rotary.attention_scaling).contiguous(),
            persistent=False,
        )
        merge_projection_weights(transformer.layers)

    def forward(self, inputs_embeds: torch.Tensor) -> BaseModelOutputWithPast:
        batch_size, length, hidden_size = inputs_embeds.shape
        head_dim = self.transformer.layers[0].self_attn.head_dim
        sliding_window = self.transformer.config.sliding_window
        positions = torch.arange(
            length, device=inputs_embeds.device, dtype=torch.long
        ).repeat(batch_size)
        if length <= sliding_window:
            window_mask = None
        else:
            query_pos = torch.arange(length, device=inputs_embeds.device)[:, None]
            key_pos = torch.arange(length, device=inputs_embeds.device)[None, :]
            window_mask = (key_pos <= query_pos) & (query_pos - key_pos < sliding_window)
        hidden_states = inputs_embeds.reshape(batch_size * length, hidden_size)
        for layer in self.transformer.layers:
            query, key, value = self.projected_qkv(layer, hidden_states)
            _apply_rope_inplace(query, key, self.cos_sin_cache, positions)
            attended = self.attend(
                layer,
                query.view(batch_size, length, -1, head_dim),
                key.view(batch_size, length, -1, head_dim),
                value.view(batch_size, length, -1, head_dim),
                window_mask,
            )
            hidden_states = self.layer_output(layer, hidden_states, attended)
        hidden_states = _rmsnorm(
            hidden_states,
            self.transformer.norm.weight,
            self.transformer.norm.variance_epsilon,
        )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states.view(batch_size, length, hidden_size)
        )

    def forward_slot_frames(
        self,
        inputs_embeds: torch.Tensor,
        pool: CodecStatePool,
        addresses: RingAddresses,
        *,
        first_decode: bool,
        is_paged_attention: bool,
    ) -> torch.Tensor:
        batch_size, length, hidden_size = inputs_embeds.shape
        head_dim = self.transformer.layers[0].self_attn.head_dim
        sliding_window = self.transformer.config.sliding_window
        if first_decode and length <= sliding_window:
            window_mask = None
        elif first_decode:
            frame_offsets = torch.arange(length, device=inputs_embeds.device)
            distances = frame_offsets[:, None] - frame_offsets[None, :]
            window_mask = (distances >= 0) & (distances < sliding_window)
        elif is_paged_attention:
            window_mask = None
            page_table = addresses.window_rows
            window_lengths = addresses.window_lengths
        else:
            frame_offsets = torch.arange(length, device=inputs_embeds.device)
            query_offsets = (addresses.window_lengths - length)[:, None] + frame_offsets
            distances = query_offsets[:, :, None] - torch.arange(
                pool.ring_frames, device=inputs_embeds.device
            )
            window_mask = ((distances >= 0) & (distances < sliding_window))[:, None]

        hidden_states = inputs_embeds.reshape(batch_size * length, hidden_size)
        for layer_index, layer in enumerate(self.transformer.layers):
            query, key, value = self.projected_qkv(layer, hidden_states)
            _apply_rope_inplace_with_kvcache(
                query,
                key,
                value.view(batch_size * length, -1, head_dim),
                pool.keys[layer_index],
                pool.values[layer_index],
                self.cos_sin_cache,
                addresses.frame_positions,
                addresses.write_rows,
            )
            if first_decode or not is_paged_attention:
                if first_decode:
                    keys = key.view(batch_size, length, -1, head_dim)
                    values = value.view(batch_size, length, -1, head_dim)
                else:
                    rows_long = addresses.window_rows.long()
                    keys = pool.keys[layer_index][rows_long].view(
                        batch_size, pool.ring_frames, -1, head_dim
                    )
                    values = pool.values[layer_index][rows_long].view(
                        batch_size, pool.ring_frames, -1, head_dim
                    )
                attended = self.attend(
                    layer,
                    query.view(batch_size, length, -1, head_dim),
                    keys,
                    values,
                    window_mask,
                )
            else:
                attended = _sgl_flash_attn_with_kvcache(
                    query.view(batch_size, length, -1, head_dim),
                    pool.keys[layer_index].view(-1, 1, key.shape[1], head_dim),
                    pool.values[layer_index].view(-1, 1, key.shape[1], head_dim),
                    page_table=page_table,
                    cache_seqlens=window_lengths,
                    softmax_scale=layer.self_attn.scaling,
                    causal=True,
                    window_size=(pool.retained_frames, 0),
                ).reshape(batch_size * length, -1)
            hidden_states = self.layer_output(layer, hidden_states, attended)
        hidden_states = _rmsnorm(
            hidden_states,
            self.transformer.norm.weight,
            self.transformer.norm.variance_epsilon,
        )
        return hidden_states.view(batch_size, length, hidden_size)

    def projected_qkv(
        self,
        layer: Qwen3OmniMoeCode2WavTransformerLayer,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attention = layer.self_attn
        normed = _rmsnorm(
            hidden_states,
            layer.input_layernorm.weight,
            layer.input_layernorm.variance_epsilon,
        )
        query, key, value = F.linear(normed, attention.qkv_weight).split(
            [
                attention.q_proj.out_features,
                attention.k_proj.out_features,
                attention.v_proj.out_features,
            ],
            dim=-1,
        )
        query = query.view(hidden_states.shape[0], -1, attention.head_dim)
        key = key.view(hidden_states.shape[0], -1, attention.head_dim)
        return query, key, value

    def attend(
        self,
        layer: Qwen3OmniMoeCode2WavTransformerLayer,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        window_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        attention = layer.self_attn
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            keys.transpose(1, 2),
            values.transpose(1, 2),
            attn_mask=window_mask,
            is_causal=window_mask is None,
            scale=attention.scaling,
            enable_gqa=attention.num_key_value_groups > 1,
        )
        return attended.transpose(1, 2).reshape(query.shape[0] * query.shape[1], -1)

    def layer_output(
        self,
        layer: Qwen3OmniMoeCode2WavTransformerLayer,
        residual: torch.Tensor,
        attended: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = torch.addcmul(
            residual,
            layer.self_attn_layer_scale.scale,
            F.linear(attended, layer.self_attn.o_proj.weight),
        )
        normed = _rmsnorm(
            hidden_states,
            layer.post_attention_layernorm.weight,
            layer.post_attention_layernorm.variance_epsilon,
        )
        activated = _silu_and_mul(F.linear(normed, layer.mlp.gate_up_weight))
        return torch.addcmul(
            hidden_states,
            layer.mlp_layer_scale.scale,
            F.linear(activated, layer.mlp.down_proj.weight),
        )


class Qwen3OmniFusedCode2Wav(Qwen3OmniMoeCode2Wav):
    """Channels-last + fused-transformer drop-in subclass of Qwen3OmniMoeCode2Wav."""

    def __init__(self, config: Qwen3OmniMoeCode2WavConfig) -> None:
        super().__init__(config)
        self.is_channels_last = False

    def use_channels_last(self) -> None:
        for module in self.modules():
            if isinstance(module, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
                module.weight.data = channels_last_weight(module)
        self.is_channels_last = True

    def use_fused_transformer(self, *, max_positions: int = 65536) -> None:
        if isinstance(self.pre_transformer, FusedCode2WavTransformer):
            return
        self.pre_transformer = FusedCode2WavTransformer(
            self.pre_transformer, max_positions=max_positions
        )

    def install_fused_snake_beta(self) -> int:
        count = 0
        for module in self.modules():
            if type(module).__name__ not in ("Qwen3OmniMoeSnakeBeta", "SnakeBeta"):
                continue
            alpha_exp = (
                torch.exp(module.alpha.detach().float())
                .to(module.alpha.dtype)
                .contiguous()
            )
            beta_exp = torch.exp(module.beta.detach().float())
            inv_beta = (
                (1.0 / (beta_exp + float(module.no_div_by_zero)))
                .to(module.beta.dtype)
                .contiguous()
            )
            module.register_buffer("_cached_alpha_exp", alpha_exp, persistent=False)
            module.register_buffer("_cached_inv_beta", inv_beta, persistent=False)

            def _make_forward(mod):
                def _forward(hidden_states: torch.Tensor) -> torch.Tensor:
                    return run_fused_snake_beta(
                        hidden_states, mod._cached_alpha_exp, mod._cached_inv_beta
                    )

                return _forward

            module.forward = _make_forward(module)
            count += 1
        return count

    def forward(self, codes: torch.Tensor, **kwargs) -> torch.Tensor:
        if not self.is_channels_last:
            return super().forward(codes, **kwargs)
        if codes.shape[1] != self.config.num_quantizers:
            raise ValueError(
                f"Expected {self.config.num_quantizers} layer of codes, "
                f"got {codes.shape[1]}"
            )
        hidden_states = self.code_embedding(codes + self.code_offset).mean(1)
        hidden_states = self.pre_transformer(
            inputs_embeds=hidden_states
        ).last_hidden_state
        for blocks in self.upsample:
            for block in blocks:
                hidden_states = channels_last_block(block, hidden_states)
        for block in self.decoder[:-1]:
            hidden_states = channels_last_block(block, hidden_states)
        final_conv = self.decoder[-1]
        return clamped_single_output_conv(
            F.pad(hidden_states, (0, 0, final_conv.padding, 0)),
            final_conv.conv,
            hidden_states.shape[1],
        )


class Qwen3OmniIncrementalCodec:
    """Stateful per-slot incremental Code2Wav decoder backed by ``CodecStatePool``."""

    def __init__(self, model: Qwen3OmniFusedCode2Wav) -> None:
        if not self.supports(model):
            raise ValueError(
                "Qwen3OmniIncrementalCodec requires a channels-last model with FusedCode2WavTransformer"
            )
        self.model = model
        param = next(model.parameters())
        self.is_paged_attention = _fa3_paged_supported(param.device, param.dtype)
        transformer = model.pre_transformer.transformer
        conv_histories, transconv_overlaps = conv_stack_state_layout(model)
        self.spec = CodecStateSpec(
            conv_histories=tuple(conv_histories),
            transconv_overlaps=tuple(transconv_overlaps),
            num_layers=len(transformer.layers),
            num_key_value_heads=transformer.config.num_key_value_heads,
            head_dim=transformer.layers[0].self_attn.head_dim,
            retained_context=int(transformer.window_size) - 1,
        )
        self.snake_coefficients = {
            module: SnakeBetaCoefficients.from_activation(module)
            for module in model.decoder.modules()
            if isinstance(module, Qwen3OmniMoeSnakeBeta)
            or type(module).__name__ in ("Qwen3OmniMoeSnakeBeta", "SnakeBeta")
        }

    @staticmethod
    def supports(model: torch.nn.Module) -> bool:
        return (
            isinstance(model, Qwen3OmniFusedCode2Wav)
            and isinstance(model.pre_transformer, FusedCode2WavTransformer)
            and bool(model.is_channels_last)
        )

    def decode_slots(
        self,
        codes: torch.Tensor,
        pool: CodecStatePool,
        slot_index: torch.Tensor,
        *,
        first_decode: bool,
    ) -> torch.Tensor:
        """Decode ``codes`` [B, Q, T] incrementally using slot states in ``pool``."""
        new_frames = int(codes.shape[-1])
        required_ring = new_frames + (0 if first_decode else pool.retained_frames)
        if required_ring > pool.ring_frames:
            raise ValueError(
                f"Incremental decode needs ring_frames >= {required_ring}, got {pool.ring_frames}"
            )
        if first_decode:
            start_positions = torch.zeros_like(slot_index)
        else:
            start_positions = pool.frame_positions[slot_index]
        addresses = ring_addresses(
            slot_index,
            start_positions,
            new_frames,
            pool.ring_frames,
            pool.retained_frames,
        )
        hidden_states = self.model.code_embedding(codes + self.model.code_offset).mean(
            1
        )
        hidden_states = self.model.pre_transformer.forward_slot_frames(
            hidden_states,
            pool,
            addresses,
            first_decode=first_decode,
            is_paged_attention=self.is_paged_attention,
        )
        waveform = slot_conv_stack(
            self.model,
            hidden_states,
            SlotDecode(pool=pool, slot_index=slot_index, is_cold=first_decode),
            self.snake_coefficients,
        )
        next_positions = torch.where(
            slot_index < pool.num_slots,
            start_positions + new_frames,
            torch.zeros_like(start_positions),
        )
        pool.frame_positions.index_put_((slot_index,), next_positions)
        return waveform


__all__ = [
    "FusedCode2WavTransformer",
    "Qwen3OmniFusedCode2Wav",
    "Qwen3OmniIncrementalCodec",
    "merge_projection_weights",
]
