# SPDX-License-Identifier: Apache-2.0
"""SGLang-native SmolVLA language backbone and Action Expert.

The model deliberately uses SGLang's execution primitives (parallel linear
layers, paged RadixAttention, rotary embedding, RequestCache inputs and model
loader).  In particular it does not construct or export a Python KV-cache
object.  The LLM prefill writes directly into SGLang's paged KV pool; the
diffusion-side model runner receives those pages through Compute Flow's
``kv_cache`` global parameter.
"""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.regions import tensor_graph_region

import math
import os
from typing import Any, Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool, get_token_to_kv_pool,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from omni_flow.compute_flow.utils.modeling import rms_norm


_LAYERS = 16
_VLM_WIDTH = 960
_EXPERT_WIDTH = 720
_HEADS = 15
_KV_HEADS = 5
_HEAD_DIM = 64
STATE_ROWS_KEY = "smolvla_state_rows"
STATE_MASK_KEY = "smolvla_state_mask"
ATTENTION_BLOCK_IDS_KEY = "smolvla_attention_block_ids"
PREFIX_PAD_MASK_KEY = "smolvla_prefix_pad_mask"


def _linear(module: ReplicatedLinear, value: torch.Tensor) -> torch.Tensor:
    # The released policy deliberately mixes FP32 residual/projection layers
    # with a BF16 VLM.  SGLang linear kernels require matching input/weight
    # dtypes, whereas the reference module relies on autocast at each linear.
    return module(value.to(dtype=module.weight.dtype))[0]


def _norm(module: RMSNorm, value: torch.Tensor) -> torch.Tensor:
    """Fused SGLang RMSNorm (preserves SmolVLA action parity while eliminating 4x eager kernels)."""

    if value.dtype != module.weight.dtype:
        value = value.to(dtype=module.weight.dtype)
    return module(value)


def _rmsnorm_inductor(weight: torch.Tensor, eps: float, value: torch.Tensor) -> torch.Tensor:
    """Pure PyTorch RMSNorm that Inductor fuses directly with residual/linear ops."""
    x_fp32 = value.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms).to(weight.dtype) * weight


def _apply_rope_neox_inductor(
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pure PyTorch NeoX RoPE (inductor-fusable, zero graph breaks)."""
    half = _HEAD_DIM // 2
    q_orig_dtype = query.dtype
    q = query.view(-1, _HEADS, _HEAD_DIM).float()
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    q1 = q[..., :half]
    q2 = q[..., half:]
    q_out = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1).to(q_orig_dtype).reshape_as(query)
    if key is None:
        return q_out, None
    k_orig_dtype = key.dtype
    k = key.view(-1, _KV_HEADS, _HEAD_DIM).float()
    k1 = k[..., :half]
    k2 = k[..., half:]
    k_out = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1).to(k_orig_dtype).reshape_as(key)
    return q_out, k_out


_ROPE_INV_FREQ_CACHE: dict[torch.device, torch.Tensor] = {}


def _rope_cos_sin(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = _ROPE_INV_FREQ_CACHE.get(positions.device)
    if inv_freq is None:
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, _HEAD_DIM, 2, dtype=torch.float32, device=positions.device) / _HEAD_DIM)
        )
        _ROPE_INV_FREQ_CACHE[positions.device] = inv_freq
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    return torch.cos(freqs), torch.sin(freqs)


_TIME_INV_PERIOD_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _time_embedding(time: torch.Tensor, dimension: int) -> torch.Tensor:
    key = (dimension, time.device)
    inv_period = _TIME_INV_PERIOD_CACHE.get(key)
    if inv_period is None:
        fraction = torch.linspace(
            0.0, 1.0, dimension // 2, dtype=torch.float64, device=time.device
        )
        inv_period = (2 * math.pi) / (0.004 * (4.0 / 0.004) ** fraction)
        _TIME_INV_PERIOD_CACHE[key] = inv_period
    phase = inv_period[None, :] * time[:, None]
    return torch.cat((torch.sin(phase), torch.cos(phase)), dim=1)


@tensor_graph_region
class _MLP(nn.Module):
    def __init__(
        self,
        width: int,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        # SmolVLA has 15 Q heads / 5 KV heads, so neither attention nor the
        # BF16 SwiGLU path may be head-sharded over TP2 without changing its
        # reduction order.  Replicate model math on the two aligned ranks;
        # TP2 still owns/publishes rank-local KV pages for LLM->DiT sharing.
        self.gate_proj = ReplicatedLinear(
            width, intermediate_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.gate_proj",
        )
        self.up_proj = ReplicatedLinear(
            width, intermediate_size, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.up_proj",
        )
        self.down_proj = ReplicatedLinear(
            intermediate_size, width, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.down_proj",
        )

    def _ensure_fused(self) -> torch.Tensor:
        fused = getattr(self, "_fused_gate_up_w", None)
        if fused is None:
            fused = torch.cat(
                (self.gate_proj.weight, self.up_proj.weight), dim=0
            ).detach().contiguous()
            self._fused_gate_up_w = fused
        return fused

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        weight = self._ensure_fused()
        if value.dtype != weight.dtype:
            value = value.to(dtype=weight.dtype)
        gate_up = F.linear(value, weight)
        gate, up = gate_up.chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, self.down_proj.weight)


class _Attention(nn.Module):
    def __init__(
        self,
        input_width: int,
        output_width: int,
        layer_id: int,
        *,
        kv_input_width: Optional[int],
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        kv_input_width = input_width if kv_input_width is None else kv_input_width
        self._can_fuse_qkv = (kv_input_width == input_width)
        self.q_proj = ReplicatedLinear(
            input_width, _HEADS * _HEAD_DIM, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.q_proj",
        )
        self.k_proj = ReplicatedLinear(
            kv_input_width, _KV_HEADS * _HEAD_DIM, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.k_proj",
        )
        self.v_proj = ReplicatedLinear(
            kv_input_width, _KV_HEADS * _HEAD_DIM, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.v_proj",
        )
        self.o_proj = ReplicatedLinear(
            _HEADS * _HEAD_DIM, output_width, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            _HEAD_DIM,
            rotary_dim=_HEAD_DIM,
            max_position=8192,
            base=10000,
            is_neox_style=True,
        )
        self.attn = RadixAttention(
            _HEADS,
            _HEAD_DIM,
            _HEAD_DIM**-0.5,
            num_kv_heads=_KV_HEADS,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def _ensure_fused_qkv(self) -> torch.Tensor:
        fused = getattr(self, "_fused_qkv_w", None)
        if fused is None:
            fused = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight),
                dim=0,
            ).detach().contiguous()
            self._fused_qkv_w = fused
        return fused

    def project(
        self, value: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._can_fuse_qkv:
            weight = self._ensure_fused_qkv()
            if value.dtype != weight.dtype:
                value = value.to(dtype=weight.dtype)
            qkv = F.linear(value, weight)
            q_dim = _HEADS * _HEAD_DIM
            kv_dim = _KV_HEADS * _HEAD_DIM
            query, key, val = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
        else:
            query = _linear(self.q_proj, value)
            key = _linear(self.k_proj, value)
            val = _linear(self.v_proj, value)
        query, key = self.rotary_emb(positions, query, key)
        return query, key, val


class _DecoderLayer(nn.Module):
    def __init__(
        self,
        width: int,
        intermediate_size: int,
        layer_id: int,
        *,
        kv_input_width: Optional[int] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.self_attn = _Attention(
            width,
            width,
            layer_id,
            kv_input_width=kv_input_width,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = _MLP(
            width, intermediate_size, quant_config, f"{prefix}.mlp"
        )
        self.input_layernorm = RMSNorm(width, eps=1e-5)
        self.post_attention_layernorm = RMSNorm(width, eps=1e-5)

    def finish(self, hidden: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        o_w = self.self_attn.o_proj.weight
        if attention.dtype != o_w.dtype:
            attention = attention.to(dtype=o_w.dtype)
        hidden = hidden + F.linear(attention, o_w)
        return hidden + self.mlp(_norm(self.post_attention_layernorm, hidden))


class _TextModel(nn.Module):
    def __init__(
        self,
        width: int,
        intermediate_size: int,
        *,
        with_embeddings: bool,
        expert: bool,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        if with_embeddings:
            self.embed_tokens = VocabParallelEmbedding(49280, width)
        self.layers = nn.ModuleList(
            _DecoderLayer(
                width,
                intermediate_size,
                index,
                kv_input_width=(320 if expert and index % 2 else None),
                quant_config=quant_config,
                prefix=f"{prefix}.layers.{index}",
            )
            for index in range(_LAYERS)
        )
        self.norm = RMSNorm(width, eps=1e-5)


class _VLMInner(nn.Module):
    def __init__(
        self, quant_config: Optional[QuantizationConfig], prefix: str
    ) -> None:
        super().__init__()
        self.text_model = _TextModel(
            _VLM_WIDTH,
            2560,
            with_embeddings=True,
            expert=False,
            quant_config=quant_config,
            prefix=f"{prefix}.text_model",
        )


class _VLM(nn.Module):
    def __init__(
        self, quant_config: Optional[QuantizationConfig], prefix: str
    ) -> None:
        super().__init__()
        self.model = _VLMInner(quant_config, f"{prefix}.model")
        self.lm_head = ReplicatedLinear(
            _VLM_WIDTH, 49280, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.lm_head",
        )


class _VLMWithExpert(nn.Module):
    def __init__(
        self, quant_config: Optional[QuantizationConfig], prefix: str
    ) -> None:
        super().__init__()
        self.vlm = _VLM(quant_config, f"{prefix}.vlm")
        self.lm_expert = _TextModel(
            _EXPERT_WIDTH,
            2048,
            with_embeddings=False,
            expert=True,
            quant_config=quant_config,
            prefix=f"{prefix}.lm_expert",
        )


class _PolicyModel(nn.Module):
    def __init__(
        self, quant_config: Optional[QuantizationConfig], prefix: str
    ) -> None:
        super().__init__()
        self.vlm_with_expert = _VLMWithExpert(
            quant_config, f"{prefix}.vlm_with_expert"
        )
        self.state_proj = ReplicatedLinear(
            32, _VLM_WIDTH, bias=True,
            # The checkpoint stores these policy projections in FP32, but
            # official inference executes them under BF16 autocast.  Keeping
            # BF16 resident parameters reproduces that matmul contract in the
            # SGLang worker, where no outer autocast context is installed.
            params_dtype=torch.bfloat16,
            quant_config=quant_config, prefix=f"{prefix}.state_proj",
        )
        self.action_in_proj = ReplicatedLinear(
            32, _EXPERT_WIDTH, bias=True,
            params_dtype=torch.bfloat16,
            quant_config=quant_config, prefix=f"{prefix}.action_in_proj",
        )
        self.action_out_proj = ReplicatedLinear(
            _EXPERT_WIDTH, 32, bias=True,
            params_dtype=torch.bfloat16,
            quant_config=quant_config, prefix=f"{prefix}.action_out_proj",
        )
        self.action_time_mlp_in = ReplicatedLinear(
            1440, _EXPERT_WIDTH, bias=True,
            params_dtype=torch.bfloat16,
            quant_config=quant_config, prefix=f"{prefix}.action_time_mlp_in",
        )
        self.action_time_mlp_out = ReplicatedLinear(
            _EXPERT_WIDTH, _EXPERT_WIDTH, bias=True,
            params_dtype=torch.bfloat16,
            quant_config=quant_config, prefix=f"{prefix}.action_time_mlp_out",
        )


class SmolVLAForCausalLM(MultimodalEmbeddingOverlayMixin, nn.Module):
    """One SGLang model class used by both prefix and action roles."""

    fall_back_to_pt_during_load = False
    multimodal_pad_token_ids = (2,)

    def __init__(
        self,
        config: Any,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = getattr(config, "text_config", config)
        self._omni_model_config = self.config
        root = f"{prefix}.model" if prefix else "model"
        self.model = _PolicyModel(quant_config, root)
        self.logits_processor = LogitsProcessor(self.config)

    @property
    def _vlm(self) -> _TextModel:
        return self.model.vlm_with_expert.vlm.model.text_model

    @property
    def _expert(self) -> _TextModel:
        return self.model.vlm_with_expert.lm_expert

    def _init_model_forward_input_buffers(self):
        values = super()._init_model_forward_input_buffers()
        values.update({
            STATE_ROWS_KEY: (32, torch.float32),
            STATE_MASK_KEY: (1, torch.bool),
            ATTENTION_BLOCK_IDS_KEY: (1, torch.int64),
            PREFIX_PAD_MASK_KEY: (1, torch.bool),
        })
        return values

    @staticmethod
    def _extend_lengths(forward_batch: ForwardBatch) -> list[int]:
        values = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if values is None:
            values = getattr(forward_batch, "extend_seq_lens", None)
        if values is None:
            extra = getattr(forward_batch, "extra", None) or {}
            if extra.get("smolvla_action"):
                actions = extra["actions"]
                return [int(actions.shape[1])] * int(actions.shape[0])
            # Compute Flow's prefill-only request deliberately enters the
            # SGLang decode runner so it can suppress token sampling.  That
            # runner omits extend lengths; this model never reuses an LLM
            # prefix, therefore the current sequence is the complete extend.
            values = forward_batch.seq_lens
        if hasattr(values, "tolist"):
            values = values.tolist()
        return [int(value) for value in values]

    @classmethod
    def _prefix_lengths(cls, forward_batch: ForwardBatch) -> list[int]:
        values = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if values is not None:
            return [int(value) for value in values]
        seq_lens = [int(value) for value in forward_batch.seq_lens.tolist()]
        return [
            seq_len - extend_len
            for seq_len, extend_len in zip(
                seq_lens, cls._extend_lengths(forward_batch), strict=True
            )
        ]

    def _forward_vlm(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> LogitsProcessorOutput:
        if input_embeds is None:
            hidden = self._vlm.embed_tokens(input_ids) * math.sqrt(_VLM_WIDTH)
            hidden = self.merge_request_cache_embeddings(hidden, forward_batch)
        else:
            hidden = input_embeds
        cache_inputs = getattr(forward_batch, "request_cache_input", None) or {}
        state_rows = cache_inputs.get(STATE_ROWS_KEY)
        state_mask = cache_inputs.get(STATE_MASK_KEY)
        if state_rows is not None and state_mask is not None:
            projected = _linear(
                self.model.state_proj,
                state_rows.to(
                    device=hidden.device,
                    dtype=self.model.state_proj.weight.dtype,
                ),
            ).to(dtype=hidden.dtype)
            mask = state_mask.to(device=hidden.device, dtype=torch.bool).view(-1, 1)
            hidden = torch.where(mask, projected, hidden)
        block_ids = cache_inputs.get(ATTENTION_BLOCK_IDS_KEY)
        prefix_pad_mask = cache_inputs.get(PREFIX_PAD_MASK_KEY)
        model_positions = positions
        if forward_batch.forward_mode.is_extend():
            if prefix_pad_mask is None:
                raise RuntimeError("SmolVLA prefix pad mask is required")
            model_positions = self._valid_prefix_positions(
                prefix_pad_mask, forward_batch
            )
        is_extend = forward_batch.forward_mode.is_extend()
        prefix_plan = (
            self._prepare_prefix_attention(
                total_rows=int(hidden.shape[0]),
                block_ids=block_ids,
                pad_mask=prefix_pad_mask,
                forward_batch=forward_batch,
                device=hidden.device,
            )
            if is_extend
            else None
        )
        kv_pool = None
        kv_write_loc = None
        if is_extend:
            skip_kv_write = bool(cache_inputs.get("skip_kv_cache_write", False))
            if not skip_kv_write and getattr(forward_batch, "out_cache_loc", None) is not None:
                try:
                    kv_pool = get_token_to_kv_pool()
                    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
                    kv_write_loc = KVWriteLoc.for_batch(forward_batch)
                except Exception:
                    kv_pool = None
                    kv_write_loc = None

        if (
            is_extend
            and prefix_plan is not None
            and prefix_plan[0] == "uniform"
            and kv_pool is not None
            and kv_write_loc is not None
            and hidden.is_cuda
            and prefix_plan[1] <= self._VLM_GRAPH_BUCKETS[-1]
            and not getattr(kv_pool, "use_hnd", False)
            and not getattr(kv_pool, "is_quantized_kv_cache", False)
            and getattr(kv_pool, "dtype", hidden.dtype) == hidden.dtype
            and getattr(kv_pool, "store_dtype", hidden.dtype) == hidden.dtype
            and hasattr(kv_pool, "_store_kv_layer")
        ):
            hidden = self._run_vlm_prefix_graphed(
                hidden=hidden,
                model_positions=model_positions,
                prefix_plan=prefix_plan,
                kv_pool=kv_pool,
                out_cache_loc=forward_batch.out_cache_loc,
            )
        else:
            for layer in self._vlm.layers:
                normalized = _norm(layer.input_layernorm, hidden)
                query, key, value = layer.self_attn.project(
                    normalized, model_positions
                )
                if is_extend:
                    if kv_pool is not None and kv_write_loc is not None:
                        kv_pool.set_kv_buffer(
                            layer.self_attn.attn,
                            kv_write_loc,
                            key.view(-1, _KV_HEADS, _HEAD_DIM),
                            value.view(-1, _KV_HEADS, _HEAD_DIM),
                        )
                    else:
                        layer.self_attn.attn(query, key, value, forward_batch)
                    attention = self._run_prefix_attention(
                        query=query,
                        key=key,
                        value=value,
                        plan=prefix_plan,
                    )
                else:
                    attention = layer.self_attn.attn(
                        query, key, value, forward_batch
                    )
                hidden = layer.finish(hidden, attention)
            hidden = _norm(self._vlm.norm, hidden)
        return self.logits_processor(
            input_ids,
            hidden,
            self.model.vlm_with_expert.vlm.lm_head,
            forward_batch,
        )

    _VLM_GRAPH_BUCKETS = (1, 2, 3, 4, 6, 8, 10, 12, 16, 32)
    _VLM_COMPILED_BUCKETS = (1, 2, 4, 8, 16, 32)

    def _compile_mode_env(self) -> str:
        mode = getattr(self, "_cached_compile_mode", None)
        if mode is None:
            mode = os.environ.get("OMNI_FLOW_SMOLVLA_COMPILE_MODE", "off").strip().lower()
            self._cached_compile_mode = mode
        return mode

    def _get_vlm_compiled_fn(self):
        fn = getattr(self, "_vlm_compiled_fn", None)
        if fn is not None:
            return fn
        mode = self._compile_mode_env()
        layers = list(self._vlm.layers)
        layer_weights = []
        for layer in layers:
            layer_weights.append((
                layer.input_layernorm.weight,
                float(layer.input_layernorm.variance_epsilon),
                layer.self_attn._ensure_fused_qkv(),
                layer.self_attn.o_proj.weight,
                layer.post_attention_layernorm.weight,
                float(layer.post_attention_layernorm.variance_epsilon),
                layer.mlp._ensure_fused(),
                layer.mlp.down_proj.weight,
            ))
        final_norm_w = self._vlm.norm.weight
        final_norm_eps = float(self._vlm.norm.variance_epsilon)
        q_dim = _HEADS * _HEAD_DIM
        kv_dim = _KV_HEADS * _HEAD_DIM

        def _vlm_pure_compute(
            hidden: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            mask: torch.Tensor,
        ):
            bs = mask.shape[0]
            length = mask.shape[-1]
            keys_out = []
            vals_out = []
            for in_nw, in_eps, qkv_w, o_w, post_nw, post_eps, gu_w, down_w in layer_weights:
                normed = _rmsnorm_inductor(in_nw, in_eps, hidden)
                qkv = F.linear(normed, qkv_w)
                query, key, value = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                query, key = _apply_rope_neox_inductor(cos, sin, query, key)
                k_view = key.view(-1, _KV_HEADS, _HEAD_DIM)
                v_view = value.view(-1, _KV_HEADS, _HEAD_DIM)
                keys_out.append(k_view)
                vals_out.append(v_view)
                qb = query.view(bs, length, _HEADS, _HEAD_DIM).transpose(1, 2)
                kb = k_view.view(bs, length, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
                vb = v_view.view(bs, length, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
                attn = F.scaled_dot_product_attention(
                    qb, kb, vb, attn_mask=mask, enable_gqa=True
                ).transpose(1, 2).reshape(bs * length, q_dim)
                hidden = hidden + F.linear(attn, o_w)
                post_normed = _rmsnorm_inductor(post_nw, post_eps, hidden)
                gate_up = F.linear(post_normed, gu_w)
                gate, up = gate_up.chunk(2, dim=-1)
                hidden = hidden + F.linear(F.silu(gate) * up, down_w)
            out_h = _rmsnorm_inductor(final_norm_w, final_norm_eps, hidden)
            return out_h, keys_out, vals_out

        if mode in ("default", "max-autotune-no-cudagraphs", "reduce-overhead"):
            torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 64)
            compile_mode = "max-autotune-no-cudagraphs" if mode == "max-autotune-no-cudagraphs" else "default"
            fn = torch.compile(_vlm_pure_compute, mode=compile_mode, fullgraph=True, dynamic=True)
        else:
            fn = _vlm_pure_compute
        self._vlm_compiled_fn = fn
        return fn

    def _run_vlm_prefix_body(
        self,
        hidden: torch.Tensor,
        model_positions: torch.Tensor,
        mask: torch.Tensor,
        out_cache_loc: torch.Tensor,
        kv_pool: Any,
        bs: int,
        length: int,
    ) -> torch.Tensor:
        if self._compile_mode_env() in ("default", "max-autotune-no-cudagraphs", "reduce-overhead"):
            cos, sin = _rope_cos_sin(model_positions)
            fn = self._get_vlm_compiled_fn()
            out_h, keys_out, vals_out = fn(hidden, cos, sin, mask)
            for idx in range(_LAYERS):
                kv_pool._store_kv_layer(idx, out_cache_loc, keys_out[idx], vals_out[idx])
            return out_h
        for idx, layer in enumerate(self._vlm.layers):
            normalized = _norm(layer.input_layernorm, hidden)
            query, key, value = layer.self_attn.project(
                normalized, model_positions
            )
            kv_pool._store_kv_layer(
                idx,
                out_cache_loc,
                key.view(-1, _KV_HEADS, _HEAD_DIM),
                value.view(-1, _KV_HEADS, _HEAD_DIM),
            )
            qb = query.view(bs, length, _HEADS, _HEAD_DIM).transpose(1, 2)
            kb = key.view(bs, length, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
            vb = value.view(bs, length, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
            attn = F.scaled_dot_product_attention(
                qb, kb, vb, attn_mask=mask, enable_gqa=True
            ).transpose(1, 2).reshape(bs * length, _HEADS * _HEAD_DIM)
            hidden = layer.finish(hidden, attn)
        return _norm(self._vlm.norm, hidden)

    def _run_vlm_prefix_graphed(
        self,
        *,
        hidden: torch.Tensor,
        model_positions: torch.Tensor,
        prefix_plan,
        kv_pool: Any,
        out_cache_loc: torch.Tensor,
    ) -> torch.Tensor:
        _, bs, length, mask = prefix_plan
        buckets = self._VLM_COMPILED_BUCKETS if self._compile_mode_env() != "off" else self._VLM_GRAPH_BUCKETS
        bucket_b = next(b for b in buckets if b >= bs)
        device = hidden.device
        k0, v0 = kv_pool.get_kv_buffer(0)
        cache = getattr(self, "_vlm_prefix_graphs", None)
        if cache is None:
            cache = {}
            self._vlm_prefix_graphs = cache
        graph_key = (
            bucket_b,
            length,
            hidden.dtype,
            out_cache_loc.dtype,
            k0.data_ptr(),
            v0.data_ptr(),
            device,
        )

        def _capture(target_b: int):
            t_key = (
                target_b,
                length,
                hidden.dtype,
                out_cache_loc.dtype,
                k0.data_ptr(),
                v0.data_ptr(),
                device,
            )
            if t_key in cache:
                return cache[t_key]
            g_h = torch.zeros((target_b * length, _VLM_WIDTH), dtype=hidden.dtype, device=device)
            g_pos = torch.zeros((target_b * length,), dtype=model_positions.dtype, device=device)
            g_mask = torch.ones((target_b, 1, length, length), dtype=torch.bool, device=device)
            # Safe dummy slot 0 (SGLang reserved dummy page) for padded rows during capture/replay!
            g_loc = torch.zeros((target_b * length,), dtype=out_cache_loc.dtype, device=device)
            fill_n = min(bs, target_b)
            fill_tok = fill_n * length
            g_h[:fill_tok].copy_(hidden[:fill_tok])
            g_pos[:fill_tok].copy_(model_positions[:fill_tok])
            g_mask[:fill_n].copy_(mask[:fill_n])
            g_loc[:fill_tok].copy_(out_cache_loc[:fill_tok])
            if target_b > fill_n:
                g_h[fill_tok:].copy_(hidden[:length].repeat(target_b - fill_n, 1))
                g_pos[fill_tok:].copy_(model_positions[:length].repeat(target_b - fill_n))
                g_mask[fill_n:].copy_(mask[0:1])

            from omni_flow.compute_flow.utils.cuda_graph import capture_device_graph

            graph, g_out = capture_device_graph(
                device,
                lambda: self._run_vlm_prefix_body(
                    g_h, g_pos, g_mask, g_loc, kv_pool, target_b, length
                ),
                warmup_steps=2,
            )
            captured = (graph, g_h, g_pos, g_mask, g_loc, g_out)
            cache[t_key] = captured
            return captured

        entry = cache.get(graph_key)
        if entry is None:
            if self._compile_mode_env() != "off":
                prewarm = (1, 2, 4, 8, 16) if bucket_b <= 16 else (bucket_b,)
            else:
                prewarm = (1, 2, 3, 4, 6, 8, 10, 12, 16) if bucket_b <= 16 else (bucket_b,)
            for tb in prewarm:
                _capture(tb)
            entry = cache[graph_key]

        graph, g_h, g_pos, g_mask, g_loc, g_out = entry
        tok_n = bs * length
        g_h[:tok_n].copy_(hidden)
        g_pos[:tok_n].copy_(model_positions)
        g_mask[:bs].copy_(mask)
        g_loc[:tok_n].copy_(out_cache_loc)
        if bucket_b > bs:
            g_h[tok_n:].copy_(hidden[:length].repeat(bucket_b - bs, 1))
            g_pos[tok_n:].copy_(model_positions[:length].repeat(bucket_b - bs))
            g_mask[bs:].copy_(mask[0:1])
            g_loc[tok_n:].zero_()
        graph.replay()
        return g_out[:tok_n].clone()

    _CAUSAL_MASK_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}

    @staticmethod
    def _valid_prefix_positions(
        pad_mask: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        pad_mask = pad_mask.reshape(-1).to(dtype=torch.bool)
        lengths = SmolVLAForCausalLM._extend_lengths(forward_batch)
        if lengths and len(set(lengths)) == 1:
            bs = len(lengths)
            length = int(lengths[0])
            if bs * length != int(pad_mask.numel()):
                raise RuntimeError("SmolVLA prefix pad mask batch layout mismatch")
            return pad_mask.view(bs, length).to(torch.int64).cumsum(dim=1).sub_(1).reshape(-1)
        positions = []
        cursor = 0
        for length in lengths:
            end = cursor + int(length)
            positions.append(
                pad_mask[cursor:end].to(torch.int64).cumsum(0).sub_(1)
            )
            cursor = end
        if cursor != int(pad_mask.numel()):
            raise RuntimeError("SmolVLA prefix pad mask batch layout mismatch")
        return torch.cat(positions).to(device=pad_mask.device)

    @staticmethod
    def _prepare_prefix_attention(
        *,
        total_rows: int,
        block_ids: Optional[torch.Tensor],
        pad_mask: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        device: torch.device,
    ):
        if block_ids is None:
            raise RuntimeError("SmolVLA prefix attention block ids are required")
        if pad_mask is None:
            raise RuntimeError("SmolVLA prefix attention pad mask is required")
        block_ids = block_ids.reshape(-1).to(device=device)
        pad_mask = pad_mask.reshape(-1).to(device=device, dtype=torch.bool)
        if (
            getattr(forward_batch, "extend_seq_lens_cpu", None) is None
            and getattr(forward_batch, "extend_seq_lens", None) is None
        ):
            ends = (block_ids < 0).nonzero(as_tuple=False).flatten() + 1
            starts = torch.cat((ends.new_zeros(1), ends[:-1]))
            extend_lengths = (ends - starts).tolist()
            if not extend_lengths or int(ends[-1]) != total_rows:
                raise RuntimeError(
                    "SmolVLA prefix state markers do not cover the query rows: "
                    f"ends={ends.tolist()}, query_rows={total_rows}, "
                    f"block_rows={block_ids.numel()}, "
                    f"runner_batch_size={forward_batch.batch_size}, "
                    f"seq_lens={forward_batch.seq_lens.tolist()}"
                )
            prefix_lengths = [0] * len(extend_lengths)
        else:
            extend_lengths = SmolVLAForCausalLM._extend_lengths(forward_batch)
            prefix_lengths = SmolVLAForCausalLM._prefix_lengths(forward_batch)
        if any(prefix_lengths):
            raise RuntimeError(
                "SmolVLA prefix prefill does not accept an existing KV prefix"
            )
        if (
            sum(extend_lengths) != total_rows
            or block_ids.numel() != total_rows
            or pad_mask.numel() != total_rows
        ):
            raise RuntimeError("SmolVLA prefix batch layout mismatch")

        if len(set(extend_lengths)) == 1:
            bs = len(extend_lengths)
            length = int(extend_lengths[0])
            ids = block_ids.view(bs, length)
            valid = pad_mask.view(bs, length)
            ck = (length, device)
            causal = SmolVLAForCausalLM._CAUSAL_MASK_CACHE.get(ck)
            if causal is None:
                index = torch.arange(length, device=device)
                causal = index[:, None] >= index[None, :]
                SmolVLAForCausalLM._CAUSAL_MASK_CACHE[ck] = causal
            same_block = (ids[:, :, None] == ids[:, None, :]) & (ids[:, :, None] >= 0)
            mask = (causal[None, :, :] | same_block) & (valid[:, :, None] & valid[:, None, :])
            return ("uniform", bs, length, mask[:, None, :, :])

        masks = []
        cursor = 0
        for length_value in extend_lengths:
            length = int(length_value)
            end = cursor + length
            ids = block_ids[cursor:end]
            valid = pad_mask[cursor:end]
            index = torch.arange(length, device=device)
            same_block = (ids[:, None] == ids[None, :]) & (ids[:, None] >= 0)
            mask = (index[:, None] >= index[None, :]) | same_block
            mask &= valid[:, None] & valid[None, :]
            masks.append((cursor, end, mask[None, None, :, :]))
            cursor = end
        return ("ragged", masks)

    @staticmethod
    def _run_prefix_attention(
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        plan,
    ) -> torch.Tensor:
        if plan[0] == "uniform":
            _, bs, length, mask = plan
            qb = query.view(bs, length, _HEADS, _HEAD_DIM).transpose(1, 2)
            kb = key.view(bs, length, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
            vb = value.view(bs, length, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
            out = F.scaled_dot_product_attention(
                qb, kb, vb, attn_mask=mask, enable_gqa=True
            )
            return out.transpose(1, 2).reshape(bs * length, _HEADS * _HEAD_DIM)
        outputs = []
        for cursor, end, mask in plan[1]:
            length = end - cursor
            qb = query[cursor:end].view(1, length, _HEADS, _HEAD_DIM).transpose(1, 2)
            kb = key[cursor:end].view(1, length, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
            vb = value[cursor:end].view(1, length, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
            out = F.scaled_dot_product_attention(
                qb, kb, vb, attn_mask=mask, enable_gqa=True
            )
            outputs.append(out.transpose(1, 2).reshape(length, _HEADS * _HEAD_DIM))
        return torch.cat(outputs, dim=0)

    @staticmethod
    def _prefix_attention(
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_ids: Optional[torch.Tensor],
        pad_mask: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if block_ids is None:
            raise RuntimeError("SmolVLA prefix attention block ids are required")
        if pad_mask is None:
            raise RuntimeError("SmolVLA prefix attention pad mask is required")
        outputs = []
        cursor = 0
        block_ids = block_ids.reshape(-1).to(device=query.device)
        pad_mask = pad_mask.reshape(-1).to(device=query.device, dtype=torch.bool)
        if (
            getattr(forward_batch, "extend_seq_lens_cpu", None) is None
            and getattr(forward_batch, "extend_seq_lens", None) is None
        ):
            # The prefill-only decode runner omits sequence boundaries.  The
            # trailing state token is the unique negative attention block in
            # every request, so it provides an unambiguous batched boundary.
            ends = (block_ids < 0).nonzero(as_tuple=False).flatten() + 1
            starts = torch.cat((ends.new_zeros(1), ends[:-1]))
            extend_lengths = (ends - starts).tolist()
            # Decode CUDA graphs may pad ``forward_batch.batch_size``.  The
            # request-cache tensors and Q/K/V rows are not padded, so the
            # terminal state marker is the authoritative request boundary.
            if not extend_lengths or int(ends[-1]) != int(query.shape[0]):
                raise RuntimeError(
                    "SmolVLA prefix state markers do not cover the query rows: "
                    f"ends={ends.tolist()}, query_rows={query.shape[0]}, "
                    f"block_rows={block_ids.numel()}, "
                    f"runner_batch_size={forward_batch.batch_size}, "
                    f"seq_lens={forward_batch.seq_lens.tolist()}"
                )
            prefix_lengths = [0] * len(extend_lengths)
        else:
            extend_lengths = SmolVLAForCausalLM._extend_lengths(forward_batch)
            prefix_lengths = SmolVLAForCausalLM._prefix_lengths(forward_batch)
        for row, length_value in enumerate(extend_lengths):
            length = int(length_value)
            prefix_len = prefix_lengths[row]
            if prefix_len:
                raise RuntimeError(
                    "SmolVLA prefix prefill does not accept an existing KV prefix"
                )
            end = cursor + length
            ids = block_ids[cursor:end]
            valid = pad_mask[cursor:end]
            index = torch.arange(length, device=query.device)
            same_block = (ids[:, None] == ids[None, :]) & (ids[:, None] >= 0)
            mask = (index[:, None] >= index[None, :]) | same_block
            mask &= valid[:, None] & valid[None, :]
            outputs.append(
                SmolVLAForCausalLM._cross_attention(
                    query[cursor:end], key[cursor:end], value[cursor:end], mask
                )
            )
            cursor = end
        if (
            cursor != int(query.shape[0])
            or cursor != int(block_ids.numel())
            or cursor != int(pad_mask.numel())
        ):
            raise RuntimeError("SmolVLA prefix batch layout mismatch")
        return torch.cat(outputs, dim=0)

    @staticmethod
    def _prefix_kv_rows(
        forward_batch: ForwardBatch, layer_id: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        key, value = get_token_to_kv_pool().get_kv_buffer(layer_id)
        rows = []
        prefix_lengths = SmolVLAForCausalLM._prefix_lengths(forward_batch)
        for row in range(int(forward_batch.batch_size)):
            prefix_len = prefix_lengths[row]
            if prefix_len <= 0:
                raise RuntimeError(
                    "SmolVLA Action Expert requires resident prefix KV"
                )
            req_index = int(forward_batch.req_pool_indices[row].item())
            locations = get_req_to_token_pool().req_to_token[
                req_index, :prefix_len
            ].long()
            rows.append((key[locations], value[locations]))
        return rows

    @staticmethod
    def _cross_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Match the reference eager kernel's operation order exactly.  The
        # prefix-LM is fully connected over hundreds of visual tokens, so the
        # different accumulation order of einsum is large enough to perturb
        # later denoising steps even though the first-layer delta is tiny.
        query = query.view(1, -1, _HEADS, _HEAD_DIM)
        key = key.view(1, -1, _KV_HEADS, _HEAD_DIM)
        value = value.view(1, -1, _KV_HEADS, _HEAD_DIM)
        groups = _HEADS // _KV_HEADS
        sequence_length = key.shape[1]
        key = key[:, :, :, None, :].expand(
            1, sequence_length, _KV_HEADS, groups, _HEAD_DIM
        ).reshape(
            1, sequence_length, _HEADS, _HEAD_DIM
        )
        value = value[:, :, :, None, :].expand(
            1, sequence_length, _KV_HEADS, groups, _HEAD_DIM
        ).reshape(
            1, sequence_length, _HEADS, _HEAD_DIM
        )
        weights = torch.matmul(
            query.float().transpose(1, 2),
            key.float().transpose(1, 2).transpose(2, 3),
        )
        weights.mul_(_HEAD_DIM**-0.5)
        if mask is not None:
            mask = mask.to(device=weights.device, dtype=torch.bool)
            weights = torch.where(
                mask.view(1, 1, query.shape[1], sequence_length),
                weights,
                torch.finfo(weights.dtype).min,
            )
        probs = F.softmax(weights, dim=-1).to(value.dtype)
        output = torch.matmul(probs, value.permute(0, 2, 1, 3))
        return output.permute(0, 2, 1, 3).reshape(-1, _HEADS * _HEAD_DIM)

    def _action_attention(
        self,
        *,
        query: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        prefix_valid_mask: torch.Tensor,
        suffix_key: Optional[torch.Tensor] = None,
        suffix_value: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run official eager attention independently for every batch row."""

        prefix_rows = self._prefix_kv_rows(forward_batch, layer_id)
        extend_lens = self._extend_lengths(forward_batch)
        outputs = []
        cursor = 0
        for extend_len, (prefix_key, prefix_value), valid in zip(
            extend_lens, prefix_rows, prefix_valid_mask, strict=True
        ):
            end = cursor + extend_len
            key = prefix_key.reshape(prefix_key.shape[0], -1)
            value = prefix_value.reshape(prefix_value.shape[0], -1)
            if suffix_key is not None and suffix_value is not None:
                key = torch.cat((key, suffix_key[cursor:end]), dim=0)
                value = torch.cat((value, suffix_value[cursor:end]), dim=0)
                # Each suffix action starts a new autoregressive block: every
                # action reads the complete resident prefix and only preceding
                # actions from the current denoising step.
                suffix_mask = torch.cat((
                    valid.to(device=query.device, dtype=torch.bool)
                    .view(1, -1).expand(extend_len, -1),
                    torch.ones(
                    (extend_len, extend_len),
                    dtype=torch.bool,
                    device=query.device,
                    ).tril_(),
                ), dim=1)
            else:
                suffix_mask = (
                    valid.to(device=query.device, dtype=torch.bool)
                    .view(1, -1).expand(extend_len, -1)
                )
            outputs.append(
                self._cross_attention(
                    query[cursor:end], key, value, mask=suffix_mask
                )
            )
            cursor = end
        if cursor != int(query.shape[0]):
            raise RuntimeError(
                "SmolVLA action batch layout mismatch: "
                f"consumed={cursor}, query_rows={query.shape[0]}"
            )
        return torch.cat(outputs, dim=0)

    _EULER_GRAPH_BUCKETS = (1, 2, 3, 4, 6, 8, 10, 12, 16, 32)
    _EULER_COMPILED_BUCKETS = (1, 2, 4, 8, 16, 32)

    def _gather_and_project_prefix_kv(
        self,
        locs: torch.Tensor,
        bs: int,
        prefix_len: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        kv_pool = get_token_to_kv_pool()
        pk_list: list[torch.Tensor] = []
        pv_list: list[torch.Tensor] = []
        for idx, layer in enumerate(self._expert.layers):
            k_buf, v_buf = kv_pool.get_kv_buffer(idx)
            pk = k_buf[locs]
            pv = v_buf[locs]
            if idx % 2 == 1:
                pk = _linear(
                    layer.self_attn.k_proj,
                    pk.reshape(bs * prefix_len, -1),
                ).view(bs, prefix_len, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
                pv = _linear(
                    layer.self_attn.v_proj,
                    pv.reshape(bs * prefix_len, -1),
                ).view(bs, prefix_len, _KV_HEADS, _HEAD_DIM).transpose(1, 2)
            pk_list.append(pk)
            pv_list.append(pv)
        return pk_list, pv_list

    def _run_action_step_batched(
        self,
        state: torch.Tensor,
        timesteps: torch.Tensor,
        pk_list: list[torch.Tensor],
        pv_list: list[torch.Tensor],
        action_positions: torch.Tensor,
        local_positions: torch.Tensor,
        self_mask: torch.Tensor,
        cross_mask: torch.Tensor,
        dummy_key: torch.Tensor,
        bs: int,
        chunk: int,
    ) -> torch.Tensor:
        actions = state.to(dtype=self.model.action_in_proj.weight.dtype)
        action = _linear(self.model.action_in_proj, actions)
        time_emb = _time_embedding(timesteps, _EXPERT_WIDTH).to(action.dtype)
        time_emb = time_emb[:, None, :].expand_as(action)
        hidden = _linear(
            self.model.action_time_mlp_out,
            F.silu(
                _linear(
                    self.model.action_time_mlp_in,
                    torch.cat((action, time_emb), dim=-1),
                )
            ),
        ).reshape(bs * chunk, _EXPERT_WIDTH)

        for idx, layer in enumerate(self._expert.layers):
            normalized = _norm(layer.input_layernorm, hidden)
            if idx % 2 == 0:
                query, key, value = layer.self_attn.project(
                    normalized, action_positions
                )
                qb = query.view(bs, chunk, _HEADS, _HEAD_DIM).transpose(1, 2)
                k_all = torch.cat(
                    (pk_list[idx], key.view(bs, chunk, _KV_HEADS, _HEAD_DIM)),
                    dim=1,
                ).transpose(1, 2)
                v_all = torch.cat(
                    (pv_list[idx], value.view(bs, chunk, _KV_HEADS, _HEAD_DIM)),
                    dim=1,
                ).transpose(1, 2)
                attn = F.scaled_dot_product_attention(
                    qb, k_all, v_all, attn_mask=self_mask, enable_gqa=True
                )
            else:
                q_w = layer.self_attn.q_proj.weight
                query = F.linear(normalized if normalized.dtype == q_w.dtype else normalized.to(dtype=q_w.dtype), q_w)
                query, _ = layer.self_attn.rotary_emb(
                    local_positions, query, dummy_key
                )
                qb = query.view(bs, chunk, _HEADS, _HEAD_DIM).transpose(1, 2)
                attn = F.scaled_dot_product_attention(
                    qb,
                    pk_list[idx],
                    pv_list[idx],
                    attn_mask=cross_mask,
                    enable_gqa=True,
                )
            hidden = layer.finish(
                hidden, attn.transpose(1, 2).reshape(bs * chunk, _HEADS * _HEAD_DIM)
            )

        hidden = _norm(self._expert.norm, hidden)
        return _linear(
            self.model.action_out_proj,
            hidden.to(dtype=self.model.action_out_proj.weight.dtype),
        ).float().reshape(bs, chunk, -1)

    def _get_euler_compiled_fn(self):
        fn = getattr(self, "_euler_compiled_fn", None)
        if fn is not None:
            return fn
        mode = self._compile_mode_env()
        a_in_w = self.model.action_in_proj.weight
        a_in_b = self.model.action_in_proj.bias
        t_in_w = self.model.action_time_mlp_in.weight
        t_in_b = self.model.action_time_mlp_in.bias
        t_out_w = self.model.action_time_mlp_out.weight
        t_out_b = self.model.action_time_mlp_out.bias
        a_out_w = self.model.action_out_proj.weight
        a_out_b = self.model.action_out_proj.bias
        expert_final_nw = self._expert.norm.weight
        expert_final_eps = float(self._expert.norm.variance_epsilon)
        q_dim = _HEADS * _HEAD_DIM
        kv_dim = _KV_HEADS * _HEAD_DIM

        expert_layers = []
        for idx, layer in enumerate(self._expert.layers):
            is_self = (idx % 2 == 0)
            expert_layers.append((
                is_self,
                layer.input_layernorm.weight,
                float(layer.input_layernorm.variance_epsilon),
                layer.self_attn._ensure_fused_qkv() if is_self else layer.self_attn.q_proj.weight,
                None if is_self else layer.self_attn.k_proj.weight,
                None if is_self else layer.self_attn.v_proj.weight,
                layer.self_attn.o_proj.weight,
                layer.post_attention_layernorm.weight,
                float(layer.post_attention_layernorm.variance_epsilon),
                layer.mlp._ensure_fused(),
                layer.mlp.down_proj.weight,
            ))

        def _prep_kv_and_masks(
            raw_pk: tuple[torch.Tensor, ...],
            raw_pv: tuple[torch.Tensor, ...],
            valid_mask: torch.Tensor,
            chunk: int,
        ):
            bs = valid_mask.shape[0]
            prefix_len = valid_mask.shape[1]
            device = valid_mask.device
            pk_list = []
            pv_list = []
            for idx, (is_self, _, _, _, kw, vw, _, _, _, _, _) in enumerate(expert_layers):
                pk = raw_pk[idx]
                pv = raw_pv[idx]
                if not is_self:
                    pk = F.linear(pk.reshape(bs * prefix_len, -1).to(kw.dtype), kw).view(
                        bs, prefix_len, _KV_HEADS, _HEAD_DIM
                    ).transpose(1, 2)
                    pv = F.linear(pv.reshape(bs * prefix_len, -1).to(vw.dtype), vw).view(
                        bs, prefix_len, _KV_HEADS, _HEAD_DIM
                    ).transpose(1, 2)
                pk_list.append(pk)
                pv_list.append(pv)
            valid_counts = valid_mask.sum(dim=1, dtype=torch.int64)
            c_range = torch.arange(chunk, device=device, dtype=torch.int64)
            act_cos, act_sin = _rope_cos_sin((c_range[None, :] + valid_counts[:, None]).reshape(-1))
            loc_cos, loc_sin = _rope_cos_sin(c_range[None, :].expand(bs, chunk).reshape(-1))
            tril = torch.ones((chunk, chunk), dtype=torch.bool, device=device).tril_()
            cross_mask = valid_mask[:, None, None, :].expand(bs, 1, chunk, prefix_len)
            self_mask = torch.cat(
                (cross_mask, tril[None, None, :, :].expand(bs, 1, chunk, chunk)),
                dim=-1,
            )
            return tuple(pk_list), tuple(pv_list), act_cos, act_sin, loc_cos, loc_sin, self_mask, cross_mask

        def _single_euler_step(
            state: torch.Tensor,
            te_step: torch.Tensor,
            delta_step: torch.Tensor,
            pk_list: tuple[torch.Tensor, ...],
            pv_list: tuple[torch.Tensor, ...],
            act_cos: torch.Tensor,
            act_sin: torch.Tensor,
            loc_cos: torch.Tensor,
            loc_sin: torch.Tensor,
            self_mask: torch.Tensor,
            cross_mask: torch.Tensor,
        ) -> torch.Tensor:
            bs = state.shape[0]
            chunk = state.shape[1]
            action = F.linear(state.to(a_in_w.dtype), a_in_w, a_in_b)
            te = te_step[:, None, :].expand_as(action)
            hidden = F.linear(
                F.silu(F.linear(torch.cat((action, te), dim=-1), t_in_w, t_in_b)),
                t_out_w,
                t_out_b,
            ).reshape(bs * chunk, _EXPERT_WIDTH)
            for idx, (is_self, in_nw, in_eps, q_or_qkv_w, _, _, o_w, post_nw, post_eps, gu_w, down_w) in enumerate(expert_layers):
                normed = _rmsnorm_inductor(in_nw, in_eps, hidden)
                if is_self:
                    qkv = F.linear(normed, q_or_qkv_w)
                    query, key, value = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                    query, key = _apply_rope_neox_inductor(act_cos, act_sin, query, key)
                    qb = query.view(bs, chunk, _HEADS, _HEAD_DIM).transpose(1, 2)
                    k_all = torch.cat(
                        (pk_list[idx], key.view(bs, chunk, _KV_HEADS, _HEAD_DIM)),
                        dim=1,
                    ).transpose(1, 2)
                    v_all = torch.cat(
                        (pv_list[idx], value.view(bs, chunk, _KV_HEADS, _HEAD_DIM)),
                        dim=1,
                    ).transpose(1, 2)
                    attn = F.scaled_dot_product_attention(
                        qb, k_all, v_all, attn_mask=self_mask, enable_gqa=True
                    )
                else:
                    query = F.linear(normed, q_or_qkv_w)
                    query, _ = _apply_rope_neox_inductor(loc_cos, loc_sin, query, None)
                    qb = query.view(bs, chunk, _HEADS, _HEAD_DIM).transpose(1, 2)
                    attn = F.scaled_dot_product_attention(
                        qb,
                        pk_list[idx],
                        pv_list[idx],
                        attn_mask=cross_mask,
                        enable_gqa=True,
                    )
                hidden = hidden + F.linear(
                    attn.transpose(1, 2).reshape(bs * chunk, q_dim), o_w
                )
                post_normed = _rmsnorm_inductor(post_nw, post_eps, hidden)
                gate_up = F.linear(post_normed, gu_w)
                gate, up = gate_up.chunk(2, dim=-1)
                hidden = hidden + F.linear(F.silu(gate) * up, down_w)
            hidden = _rmsnorm_inductor(expert_final_nw, expert_final_eps, hidden)
            velocity = F.linear(hidden.to(a_out_w.dtype), a_out_w, a_out_b).float().reshape(bs, chunk, -1)
            return state + delta_step * velocity

        if mode in ("default", "max-autotune-no-cudagraphs", "reduce-overhead", "euler_default", "euler_max_autotune"):
            torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 64)
            compile_mode = "max-autotune-no-cudagraphs" if mode in ("max-autotune-no-cudagraphs", "euler_max_autotune") else "default"
            prep_c = torch.compile(_prep_kv_and_masks, mode=compile_mode, fullgraph=True, dynamic=False)
            step_c = torch.compile(_single_euler_step, mode=compile_mode, fullgraph=True, dynamic=False)
        else:
            prep_c = _prep_kv_and_masks
            step_c = _single_euler_step

        def _euler_compiled_loop(
            state0: torch.Tensor,
            raw_pk: tuple[torch.Tensor, ...],
            raw_pv: tuple[torch.Tensor, ...],
            valid_mask: torch.Tensor,
            time_embs: torch.Tensor,
            deltas_t: torch.Tensor,
        ) -> torch.Tensor:
            chunk = int(state0.shape[1])
            pk_list, pv_list, act_cos, act_sin, loc_cos, loc_sin, self_mask, cross_mask = prep_c(
                raw_pk, raw_pv, valid_mask, chunk
            )
            state = state0
            num_steps = int(time_embs.shape[0])
            for step in range(num_steps):
                state = step_c(
                    state, time_embs[step], deltas_t[step],
                    pk_list, pv_list, act_cos, act_sin, loc_cos, loc_sin,
                    self_mask, cross_mask,
                )
            return state

        self._euler_compiled_fn = _euler_compiled_loop
        return _euler_compiled_loop

    def _run_fused_euler_body(
        self,
        state0: torch.Tensor,
        req_indices: torch.Tensor,
        valid_mask: torch.Tensor,
        sigmas_t: torch.Tensor,
        deltas_t: torch.Tensor,
        bs: int,
        prefix_len: int,
        chunk: int,
        num_steps: int,
    ) -> torch.Tensor:
        req_to_token = get_req_to_token_pool().req_to_token
        locs = req_to_token[req_indices, :prefix_len].long()
        if self._compile_mode_env() != "off":
            kv_pool = get_token_to_kv_pool()
            raw_pk = tuple(kv_pool.get_kv_buffer(idx)[0][locs] for idx in range(_LAYERS))
            raw_pv = tuple(kv_pool.get_kv_buffer(idx)[1][locs] for idx in range(_LAYERS))
            time_embs = torch.stack(
                [_time_embedding(sigmas_t[s], _EXPERT_WIDTH) for s in range(num_steps)],
                dim=0,
            ).to(self.model.action_in_proj.weight.dtype)
            fn = self._get_euler_compiled_fn()
            return fn(state0, raw_pk, raw_pv, valid_mask, time_embs, deltas_t)

        pk_list, pv_list = self._gather_and_project_prefix_kv(
            locs, bs, prefix_len
        )
        device = state0.device
        valid_counts = valid_mask.sum(dim=1, dtype=torch.int64)
        c_range = torch.arange(chunk, device=device, dtype=torch.int64)
        action_positions = (c_range[None, :] + valid_counts[:, None]).reshape(-1)
        local_positions = c_range[None, :].expand(bs, chunk).reshape(-1)
        tril = torch.ones((chunk, chunk), dtype=torch.bool, device=device).tril_()
        cross_mask = valid_mask[:, None, None, :].expand(bs, 1, chunk, prefix_len)
        self_mask = torch.cat(
            (cross_mask, tril[None, None, :, :].expand(bs, 1, chunk, chunk)),
            dim=-1,
        )
        dummy_key = torch.zeros(
            (bs * chunk, _KV_HEADS * _HEAD_DIM),
            dtype=self._expert.layers[1].self_attn.q_proj.weight.dtype,
            device=device,
        )
        state = state0
        for step in range(num_steps):
            velocity = self._run_action_step_batched(
                state,
                sigmas_t[step],
                pk_list,
                pv_list,
                action_positions,
                local_positions,
                self_mask,
                cross_mask,
                dummy_key,
                bs,
                chunk,
            )
            state = state + deltas_t[step] * velocity
        return state

    def run_fused_flow_euler(
        self,
        forward_batch: ForwardBatch,
        state: torch.Tensor,
        sigmas: list[list[float]],
        deltas: list[list[float]],
    ) -> torch.Tensor:
        extra = getattr(forward_batch, "extra", None) or {}
        prefix_valid_mask = extra["prefix_valid_mask"].to(
            device=state.device, dtype=torch.bool
        )
        bs = int(state.shape[0])
        chunk = int(state.shape[1])
        width = int(state.shape[2])
        num_steps = len(sigmas)
        prefix_lens = self._prefix_lengths(forward_batch)
        extend_lens = self._extend_lengths(forward_batch)
        device = state.device

        uniform = (
            len(prefix_lens) == bs
            and len(set(prefix_lens)) == 1
            and prefix_lens[0] > 0
            and all(int(el) == chunk for el in extend_lens)
            and prefix_valid_mask.ndim == 2
            and tuple(prefix_valid_mask.shape) == (bs, prefix_lens[0])
        )
        sigmas_t = torch.as_tensor(sigmas, dtype=torch.float32, device=device)
        deltas_t = torch.as_tensor(deltas, dtype=torch.float32, device=device).view(
            num_steps, bs, 1, 1
        )
        req_indices = forward_batch.req_pool_indices.to(
            device=device, dtype=torch.long
        )

        if uniform and state.is_cuda and bs <= self._EULER_GRAPH_BUCKETS[-1]:
            prefix_len = int(prefix_lens[0])
            buckets = self._EULER_COMPILED_BUCKETS if self._compile_mode_env() != "off" else self._EULER_GRAPH_BUCKETS
            bucket_b = next(b for b in buckets if b >= bs)
            kv_pool = get_token_to_kv_pool()
            k0, v0 = kv_pool.get_kv_buffer(0)
            req_to_token = get_req_to_token_pool().req_to_token
            cache = getattr(self, "_euler_graphs", None)
            if cache is None:
                cache = {}
                self._euler_graphs = cache
            graph_key = (
                bucket_b,
                prefix_len,
                chunk,
                width,
                num_steps,
                k0.data_ptr(),
                v0.data_ptr(),
                req_to_token.data_ptr(),
                device,
            )
            def _capture_bucket(target_b: int):
                t_key = (
                    target_b,
                    prefix_len,
                    chunk,
                    width,
                    num_steps,
                    k0.data_ptr(),
                    v0.data_ptr(),
                    req_to_token.data_ptr(),
                    device,
                )
                if t_key in cache:
                    return cache[t_key]
                g_s0 = torch.zeros(
                    (target_b, chunk, width), dtype=state.dtype, device=device
                )
                g_ridx = torch.zeros((target_b,), dtype=torch.long, device=device)
                g_vm = torch.ones(
                    (target_b, prefix_len), dtype=torch.bool, device=device
                )
                g_sg = torch.zeros(
                    (num_steps, target_b), dtype=torch.float32, device=device
                )
                g_dl = torch.zeros(
                    (num_steps, target_b, 1, 1), dtype=torch.float32, device=device
                )
                fill_n = min(bs, target_b)
                g_s0[:fill_n].copy_(state[:fill_n])
                g_ridx[:fill_n].copy_(req_indices[:fill_n])
                g_vm[:fill_n].copy_(prefix_valid_mask[:fill_n])
                g_sg[:, :fill_n].copy_(sigmas_t[:, :fill_n])
                g_dl[:, :fill_n].copy_(deltas_t[:, :fill_n])
                if target_b > fill_n:
                    g_s0[fill_n:].copy_(state[0:1])
                    g_ridx[fill_n:].copy_(req_indices[0:1])
                    g_vm[fill_n:].copy_(prefix_valid_mask[0:1])
                    g_sg[:, fill_n:].copy_(sigmas_t[:, 0:1])
                    g_dl[:, fill_n:].copy_(deltas_t[:, 0:1])

                from omni_flow.compute_flow.utils.cuda_graph import capture_device_graph

                graph, g_out = capture_device_graph(
                    device,
                    lambda: self._run_fused_euler_body(
                        g_s0, g_ridx, g_vm, g_sg, g_dl,
                        target_b, prefix_len, chunk, num_steps,
                    ),
                    warmup_steps=2,
                )
                captured = (graph, g_s0, g_ridx, g_vm, g_sg, g_dl, g_out)
                cache[t_key] = captured
                return captured

            entry = cache.get(graph_key)
            if entry is None:
                # On first invocation for this (prefix_len, chunk, num_steps) shape,
                # pre-capture common concurrency buckets so timed multi-concurrency
                # waves hit warm CUDA graphs immediately without capture stalls.
                if self._compile_mode_env() != "off":
                    prewarm_buckets = (1, 2, 4, 8, 16) if bucket_b <= 16 else (bucket_b,)
                else:
                    prewarm_buckets = (1, 2, 3, 4, 6, 8, 10, 12, 16) if bucket_b <= 16 else (bucket_b,)
                for tb in prewarm_buckets:
                    _capture_bucket(tb)
                entry = cache[graph_key]

            graph, g_s0, g_ridx, g_vm, g_sg, g_dl, g_out = entry
            g_s0[:bs].copy_(state)
            g_ridx[:bs].copy_(req_indices)
            g_vm[:bs].copy_(prefix_valid_mask)
            g_sg[:, :bs].copy_(sigmas_t)
            g_dl[:, :bs].copy_(deltas_t)
            if bucket_b > bs:
                g_s0[bs:].copy_(state[0:1])
                g_ridx[bs:].copy_(req_indices[0:1])
                g_vm[bs:].copy_(prefix_valid_mask[0:1])
                g_sg[:, bs:].copy_(sigmas_t[:, 0:1])
                g_dl[:, bs:].copy_(deltas_t[:, 0:1])
            graph.replay()
            return g_out[:bs].clone()

        if uniform:
            return self._run_fused_euler_body(
                state,
                req_indices,
                prefix_valid_mask,
                sigmas_t,
                deltas_t,
                bs,
                int(prefix_lens[0]),
                chunk,
                num_steps,
            )

        # Ragged fallback: pad prefixes to max_p with masked-out slots
        max_p = max(prefix_lens)
        req_to_token = get_req_to_token_pool().req_to_token
        locs = torch.zeros((bs, max_p), dtype=torch.long, device=device)
        padded_vm = torch.zeros((bs, max_p), dtype=torch.bool, device=device)
        for row in range(bs):
            plen = int(prefix_lens[row])
            r_idx = int(req_indices[row].item())
            locs[row, :plen] = req_to_token[r_idx, :plen].long()
            padded_vm[row, :plen] = prefix_valid_mask[row, :plen]
        pk_list, pv_list = self._gather_and_project_prefix_kv(locs, bs, max_p)
        valid_counts = padded_vm.sum(dim=1, dtype=torch.int64)
        c_range = torch.arange(chunk, device=device, dtype=torch.int64)
        action_positions = (c_range[None, :] + valid_counts[:, None]).reshape(-1)
        local_positions = c_range[None, :].expand(bs, chunk).reshape(-1)
        tril = torch.ones((chunk, chunk), dtype=torch.bool, device=device).tril_()
        cross_mask = padded_vm[:, None, None, :].expand(bs, 1, chunk, max_p)
        self_mask = torch.cat(
            (cross_mask, tril[None, None, :, :].expand(bs, 1, chunk, chunk)),
            dim=-1,
        )
        dummy_key = torch.zeros(
            (bs * chunk, _KV_HEADS * _HEAD_DIM),
            dtype=self._expert.layers[1].self_attn.q_proj.weight.dtype,
            device=device,
        )
        cur = state
        for step in range(num_steps):
            vel = self._run_action_step_batched(
                cur,
                sigmas_t[step],
                pk_list,
                pv_list,
                action_positions,
                local_positions,
                self_mask,
                cross_mask,
                dummy_key,
                bs,
                chunk,
            )
            cur = cur + deltas_t[step] * vel
        return cur

    def _forward_action(
        self,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        extra: dict[str, Any],
    ) -> LogitsProcessorOutput:
        del positions
        actions = extra["actions"]
        timesteps = extra["timesteps"].to(
            device=actions.device, dtype=torch.float32
        ).reshape(-1)
        prefix_valid_mask = extra["prefix_valid_mask"].to(
            device=actions.device, dtype=torch.bool
        )
        bs = int(actions.shape[0])
        chunk = int(actions.shape[1])
        prefix_lens = self._prefix_lengths(forward_batch)
        device = actions.device
        req_to_token = get_req_to_token_pool().req_to_token
        req_indices = forward_batch.req_pool_indices.to(
            device=device, dtype=torch.long
        )
        if len(set(prefix_lens)) == 1 and prefix_valid_mask.ndim == 2:
            prefix_len = int(prefix_lens[0])
            locs = req_to_token[req_indices, :prefix_len].long()
            padded_vm = prefix_valid_mask
        else:
            prefix_len = max(prefix_lens)
            locs = torch.zeros((bs, prefix_len), dtype=torch.long, device=device)
            padded_vm = torch.zeros((bs, prefix_len), dtype=torch.bool, device=device)
            for row in range(bs):
                plen = int(prefix_lens[row])
                r_idx = int(req_indices[row].item())
                locs[row, :plen] = req_to_token[r_idx, :plen].long()
                padded_vm[row, :plen] = prefix_valid_mask[row, :plen]
        pk_list, pv_list = self._gather_and_project_prefix_kv(
            locs, bs, prefix_len
        )
        valid_counts = padded_vm.sum(dim=1, dtype=torch.int64)
        c_range = torch.arange(chunk, device=device, dtype=torch.int64)
        action_positions = (c_range[None, :] + valid_counts[:, None]).reshape(-1)
        local_positions = c_range[None, :].expand(bs, chunk).reshape(-1)
        tril = torch.ones((chunk, chunk), dtype=torch.bool, device=device).tril_()
        cross_mask = padded_vm[:, None, None, :].expand(bs, 1, chunk, prefix_len)
        self_mask = torch.cat(
            (cross_mask, tril[None, None, :, :].expand(bs, 1, chunk, chunk)),
            dim=-1,
        )
        dummy_key = torch.zeros(
            (bs * chunk, _KV_HEADS * _HEAD_DIM),
            dtype=self._expert.layers[1].self_attn.q_proj.weight.dtype,
            device=device,
        )
        velocity = self._run_action_step_batched(
            actions,
            timesteps,
            pk_list,
            pv_list,
            action_positions,
            local_positions,
            self_mask,
            cross_mask,
            dummy_key,
            bs,
            chunk,
        )
        return LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=velocity.reshape(-1, 1),
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> LogitsProcessorOutput:
        extra = getattr(forward_batch, "extra", None) or {}
        if extra.get("smolvla_action"):
            return self._forward_action(positions, forward_batch, extra)
        return self._forward_vlm(
            input_ids, positions, forward_batch, input_embeds
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        skip = (
            "model.vlm_with_expert.vlm.model.vision_model.",
            "model.vlm_with_expert.vlm.model.connector.",
        )
        for name, weight in weights:
            if name.startswith(skip):
                continue
            param = params.get(name)
            if param is None:
                continue
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, weight)
            loaded.add(name)
        return loaded


EntryClass = [SmolVLAForCausalLM]


def build_smolvla_prefix_mask(forward_batch, qo_indptr, bs, ctx):
    """Build SmolVLA's compact prefix-LM metadata on the Triton hook.

    Image and language rows share one fully connected attention block.  The
    trailing state row starts the next block, so it can read the complete
    image/language prefix while those earlier rows cannot read the state.
    """

    cache_inputs = getattr(forward_batch, "request_cache_input", None) or {}
    block_ids = cache_inputs.get(ATTENTION_BLOCK_IDS_KEY)
    pad_mask = cache_inputs.get(PREFIX_PAD_MASK_KEY)
    if block_ids is None:
        return None, None
    if pad_mask is None:
        raise RuntimeError("SmolVLA Triton mask requires prefix pad metadata")
    block_ids = block_ids.reshape(-1).to(device=ctx.device, dtype=torch.int64)
    pad_mask = pad_mask.reshape(-1).to(device=ctx.device, dtype=torch.bool)
    total_extend = int(qo_indptr[-1].item())
    if block_ids.numel() != total_extend:
        raise RuntimeError(
            "SmolVLA attention metadata/input length mismatch: "
            f"{block_ids.numel()} != {total_extend}"
        )
    if pad_mask.numel() != total_extend:
        raise RuntimeError(
            "SmolVLA pad metadata/input length mismatch: "
            f"{pad_mask.numel()} != {total_extend}"
        )
    from omni_flow.compute_flow.utils.attention_masks import (
        CompactAttentionMask,
    )

    return CompactAttentionMask(block_ids=block_ids, pad_mask=pad_mask)


# The same model class runs in the LLM and diffusion workers.  The shared
# foundation registry keeps the attention contract local to the model while
# leaving KV transport on the framework-owned global pool.
from omni_flow.compute_flow.utils.attention_masks import register_custom_mask as register_sglang_custom_mask

register_sglang_custom_mask("smolvla_prefix", build_smolvla_prefix_mask)

__all__ = ["SmolVLAForCausalLM", "build_smolvla_prefix_mask"]
