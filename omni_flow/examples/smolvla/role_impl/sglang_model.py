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

import math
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
    """Match the released Llama RMSNorm rounding contract."""

    return rms_norm(
        value.to(dtype=module.weight.dtype),
        module.weight,
        module.variance_epsilon,
        cast_normalized_before_weight=True,
    )


def _time_embedding(time: torch.Tensor, dimension: int) -> torch.Tensor:
    fraction = torch.linspace(
        0.0, 1.0, dimension // 2, dtype=torch.float64, device=time.device
    )
    period = 0.004 * (4.0 / 0.004) ** fraction
    phase = (2 * math.pi / period)[None, :] * time[:, None]
    return torch.cat((torch.sin(phase), torch.cos(phase)), dim=1)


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

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        gate = F.silu(_linear(self.gate_proj, value))
        return _linear(self.down_proj, gate * _linear(self.up_proj, value))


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

    def project(
        self, value: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        hidden = hidden + _linear(self.self_attn.o_proj, attention)
        residual = hidden.clone()
        return residual + self.mlp(_norm(self.post_attention_layernorm, hidden))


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
        for layer in self._vlm.layers:
            normalized = _norm(layer.input_layernorm, hidden)
            query, key, value = layer.self_attn.project(
                normalized, model_positions
            )
            # Keep SGLang responsible for writing the layer K/V directly into
            # its paged pool.  SmolVLA's prefix-LM nevertheless requires the
            # reference eager reduction order for action parity; the Triton
            # result can differ materially after sixteen high-dynamic-range
            # visual residual layers even with an identical boolean mask.
            paged_attention = layer.self_attn.attn(
                query, key, value, forward_batch
            )
            if forward_batch.forward_mode.is_extend():
                attention = self._prefix_attention(
                    query=query,
                    key=key,
                    value=value,
                    block_ids=block_ids,
                    pad_mask=prefix_pad_mask,
                    forward_batch=forward_batch,
                )
            else:
                # The common generate ABI performs one internal placeholder
                # decode after an only-prefill request.  It is excluded from
                # the published prefix fence and therefore uses ordinary
                # paged causal attention.
                attention = paged_attention
            hidden = layer.finish(hidden, attention)
        hidden = _norm(self._vlm.norm, hidden)
        return self.logits_processor(
            input_ids,
            hidden,
            self.model.vlm_with_expert.vlm.lm_head,
            forward_batch,
        )

    @staticmethod
    def _valid_prefix_positions(
        pad_mask: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        pad_mask = pad_mask.reshape(-1).to(dtype=torch.bool)
        positions = []
        cursor = 0
        for length in SmolVLAForCausalLM._extend_lengths(forward_batch):
            end = cursor + int(length)
            positions.append(
                pad_mask[cursor:end].to(torch.int64).cumsum(0).sub_(1)
            )
            cursor = end
        if cursor != int(pad_mask.numel()):
            raise RuntimeError("SmolVLA prefix pad mask batch layout mismatch")
        return torch.cat(positions).to(device=pad_mask.device)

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
        key, value = forward_batch.token_to_kv_pool.get_kv_buffer(layer_id)
        rows = []
        prefix_lengths = SmolVLAForCausalLM._prefix_lengths(forward_batch)
        for row in range(int(forward_batch.batch_size)):
            prefix_len = prefix_lengths[row]
            if prefix_len <= 0:
                raise RuntimeError(
                    "SmolVLA Action Expert requires resident prefix KV"
                )
            req_index = int(forward_batch.req_pool_indices[row].item())
            locations = forward_batch.req_to_token_pool.req_to_token[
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

    def _forward_action(
        self,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        extra: dict[str, Any],
    ) -> LogitsProcessorOutput:
        actions = extra["actions"].to(
            dtype=self.model.action_in_proj.weight.dtype
        )
        timesteps = extra["timesteps"].to(dtype=torch.float32).reshape(-1)
        prefix_valid_mask = extra["prefix_valid_mask"].to(
            device=actions.device, dtype=torch.bool
        )
        action = _linear(self.model.action_in_proj, actions)
        time = _time_embedding(timesteps, _EXPERT_WIDTH).to(action.dtype)
        time = time[:, None, :].expand_as(action)
        hidden = _linear(
            self.model.action_time_mlp_out,
            F.silu(_linear(
                self.model.action_time_mlp_in,
                torch.cat((action, time), dim=-1),
            )),
        ).reshape(-1, _EXPERT_WIDTH)

        extend_lengths = self._extend_lengths(forward_batch)
        action_positions = torch.cat([
            torch.arange(length, device=hidden.device, dtype=torch.int64)
            + int(valid.sum().item())
            for length, valid in zip(
                extend_lengths, prefix_valid_mask, strict=True
            )
        ])

        for index, layer in enumerate(self._expert.layers):
            normalized = _norm(layer.input_layernorm, hidden)
            if index % 2 == 0:
                query, key, value = layer.self_attn.project(
                    normalized, action_positions
                )
                # The official Action Expert uses eager full attention over
                # [resident prefix; complete action suffix].  Reading prefix
                # pages directly keeps LLM->diffusion transport framework-
                # owned while avoiding a causal SGLang extend computation.
                attention = self._action_attention(
                    query=query,
                    forward_batch=forward_batch,
                    layer_id=index,
                    prefix_valid_mask=prefix_valid_mask,
                    suffix_key=key,
                    suffix_value=value,
                )
            else:
                local_positions = torch.cat(
                    [
                        torch.arange(
                            int(length),
                            dtype=positions.dtype,
                            device=positions.device,
                        )
                        for length in self._extend_lengths(forward_batch)
                    ]
                )
                query = _linear(layer.self_attn.q_proj, normalized)
                # Only the expert query receives RoPE on cross-attention
                # layers. Prefix K is the already-rotated VLM cache.
                dummy_key = torch.zeros(
                    (hidden.shape[0], _KV_HEADS * _HEAD_DIM),
                    dtype=query.dtype,
                    device=query.device,
                )
                query, _ = layer.self_attn.rotary_emb(
                    local_positions, query, dummy_key
                )
                projected_keys = []
                projected_values = []
                for prefix_key, prefix_value in self._prefix_kv_rows(
                    forward_batch, index
                ):
                    projected_keys.append(
                        _linear(
                            layer.self_attn.k_proj,
                            prefix_key.reshape(prefix_key.shape[0], -1),
                        )
                    )
                    projected_values.append(
                        _linear(
                            layer.self_attn.v_proj,
                            prefix_value.reshape(prefix_value.shape[0], -1),
                        )
                    )
                # Prefix lengths can differ across requests, so cross-attend
                # row-by-row instead of padding them into a transient tensor.
                outputs = []
                cursor = 0
                for length, key, value, valid in zip(
                    self._extend_lengths(forward_batch),
                    projected_keys,
                    projected_values,
                    prefix_valid_mask,
                    strict=True,
                ):
                    end = cursor + int(length)
                    outputs.append(
                        self._cross_attention(
                            query[cursor:end],
                            key,
                            value,
                            valid.to(device=query.device, dtype=torch.bool)
                            .view(1, -1).expand(int(length), -1),
                        )
                    )
                    cursor = end
                attention = torch.cat(outputs, dim=0)
            hidden = layer.finish(hidden, attention)

        hidden = _norm(self._expert.norm, hidden)
        velocity = _linear(
            self.model.action_out_proj,
            hidden.to(dtype=self.model.action_out_proj.weight.dtype),
        ).float()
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
    from omni_flow.compute_flow.utils.sglang_custom_mask import (
        CompactAttentionMask,
    )

    return CompactAttentionMask(block_ids=block_ids, pad_mask=pad_mask)


# The same model class runs in the LLM and diffusion workers.  The shared
# foundation registry keeps the attention contract local to the model while
# leaving KV transport on the framework-owned global pool.
from omni_flow.compute_flow.utils.sglang_custom_mask import (
    register_sglang_custom_mask,
)

register_sglang_custom_mask("smolvla_prefix", build_smolvla_prefix_mask)

__all__ = ["SmolVLAForCausalLM", "build_smolvla_prefix_mask"]
