# SPDX-License-Identifier: Apache-2.0
"""Inference-only BAGEL-7B-MoT backbone implemented with SGLang primitives.

The checkpoint contains two transformer routes in every layer.  Ordinary
text/ViT tokens use the Qwen2 ``und`` route; VAE latent tokens use the
``moe_gen`` route.  Both routes write into the same RadixAttention KV layout,
which is the contract required by Omni Flow's global KV pool.

No code from vLLM or vllm-omni is imported here.
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, List, Optional, Set, Tuple

import torch
from torch import nn

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.llm.modeling.modeling_mot import (
    DualRouteModel,
    MoTTimestepEmbedder,
    map_dual_route_weight_name,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)
from sglang.srt.distributed import get_pp_group
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import add_prefix

logger = logging.getLogger(__name__)

VISION_PAD_TOKEN_ID = 151654
IMAGE_PAD_TOKEN_ID = 151655
BAGEL_LATENTS_KEY = "bagel_latents"
BAGEL_TIMESTEPS_KEY = "bagel_timesteps"
BAGEL_LATENT_POSITIONS_KEY = "bagel_latent_position_ids"
BAGEL_FORWARD_POSITIONS_KEY = "bagel_forward_positions"
ATTENTION_BLOCK_IDS_KEY = "attention_block_ids"
BAGEL_CONDITION_EMBEDDINGS_KEY = "bagel_condition_embeddings"
BAGEL_CONDITION_MASK_KEY = "bagel_condition_mask"
BAGEL_TARGET_MASK_KEY = "bagel_target_mask"


class BagelPositionEmbedding(nn.Module):
    def __init__(self, max_latent_size: int, hidden_size: int):
        super().__init__()
        self.pos_embed = nn.Parameter(
            torch.zeros(max_latent_size * max_latent_size, hidden_size),
            requires_grad=False,
        )

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return self.pos_embed[position_ids.long()]


class OmniFlowBagelForConditionalGeneration(
    MultimodalEmbeddingOverlayMixin, nn.Module
):
    """Native SGLang BAGEL model used by both the AR and diffusion roles."""

    fall_back_to_pt_during_load = False
    multimodal_pad_token_ids = (VISION_PAD_TOKEN_ID, IMAGE_PAD_TOKEN_ID)

    def __init__(self, config, quant_config: Optional[QuantizationConfig] = None, prefix=""):
        super().__init__()
        self.config = config
        self._omni_model_config = config
        self._diffusion_enabled = (
            os.environ.get("OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE", "0") == "1"
        )
        self.pp_group = get_pp_group()
        self.model = DualRouteModel(
            config, quant_config, add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)
        self.vae2llm = nn.Linear(64, config.hidden_size)
        self.llm2vae = nn.Linear(config.hidden_size, 64)
        self.time_embedder = MoTTimestepEmbedder(config.hidden_size)
        self.latent_pos_embed = BagelPositionEmbedding(
            int(getattr(config, "max_latent_size", 64)), config.hidden_size
        )

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def _init_model_forward_input_buffers(self):
        common = {
            BAGEL_FORWARD_POSITIONS_KEY: (1, torch.long),
            ATTENTION_BLOCK_IDS_KEY: (1, torch.int64, -1),
        }
        if not self._diffusion_enabled:
            return {MULTIMODAL_FILL_MASK_KEY: (1, torch.bool), **common}
        return {
            BAGEL_LATENTS_KEY: (64, torch.bfloat16),
            BAGEL_TIMESTEPS_KEY: (1, torch.float32),
            BAGEL_LATENT_POSITIONS_KEY: (1, torch.long),
            **common,
        }

    def fill_input_buffer_prefill(self, **kwargs):
        return fill_bagel_input_buffer_prefill(**kwargs)

    def fill_input_buffer_decode(self, **kwargs):
        return fill_bagel_input_buffer_decode(**kwargs)

    def capture_one_decode(self, forward_batch, model_runner):
        del model_runner
        for tensor in (forward_batch.request_cache_input or {}).values():
            if isinstance(tensor, torch.Tensor):
                tensor.zero_()

    def embedding_lookup(self, input_ids_list, device, kwargs) -> torch.Tensor:
        flat: List[int] = []
        for ids in input_ids_list:
            flat.extend(int(value) for value in ids)
        return self.model.embed_tokens(
            torch.tensor(flat, device=device, dtype=torch.long)
        )

    @torch.no_grad()
    def forward(
        self, input_ids, positions, forward_batch: ForwardBatch,
        input_embeds=None, get_embedding=False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        if pp_proxy_tensors is not None:
            raise NotImplementedError("BAGEL native model currently supports PP=1")
        native = self.model.embed_tokens(input_ids) if input_embeds is None else input_embeds
        if input_embeds is None and not self._diffusion_enabled:
            native = self.merge_request_cache_embeddings(native, forward_batch)
        rc = dict(getattr(forward_batch, "request_cache_input", {}) or {})
        # Diffusion's scheduler-bypass ABI transports model tensors through
        # ForwardBatch.extra; LLM history buffers remain request_cache_input.
        rc.update(getattr(forward_batch, "extra", {}) or {})
        condition_embeddings = rc.get(BAGEL_CONDITION_EMBEDDINGS_KEY)
        condition_mask = rc.get(BAGEL_CONDITION_MASK_KEY)
        if (
            isinstance(condition_embeddings, torch.Tensor)
            and isinstance(condition_mask, torch.Tensor)
        ):
            condition_mask = condition_mask.reshape(-1).bool()
            if (
                int(condition_mask.numel()) != int(native.shape[0])
                or tuple(condition_embeddings.shape) != tuple(native.shape)
            ):
                raise ValueError("BAGEL condition embedding/input shape mismatch")
            native = torch.where(
                condition_mask[:, None],
                condition_embeddings.to(dtype=native.dtype), native,
            )
        latents = rc.get(BAGEL_LATENTS_KEY)
        if (
            self._diffusion_enabled
            and isinstance(latents, torch.Tensor)
            and latents.shape[0] == native.shape[0]
        ):
            mask = rc.get(BAGEL_TARGET_MASK_KEY)
            if not isinstance(mask, torch.Tensor):
                mask = input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
            mask = mask.reshape(-1).bool()
            timestep = rc[BAGEL_TIMESTEPS_KEY].reshape(-1)
            latent_pos = rc[BAGEL_LATENT_POSITIONS_KEY].reshape(-1)
            projected = (
                self.vae2llm(latents.to(native.dtype))
                + self.time_embedder(timestep).to(native.dtype)
                + self.latent_pos_embed(latent_pos).to(native.dtype)
            )
            native = torch.where(mask[:, None], projected, native)
        route_mask = input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
        forward_positions = rc.get(BAGEL_FORWARD_POSITIONS_KEY)
        if isinstance(forward_positions, torch.Tensor):
            forward_positions = forward_positions.reshape(-1)
            if int(forward_positions.numel()) != int(input_ids.numel()):
                raise ValueError("BAGEL forward position/input length mismatch")
            positions = forward_positions
        hidden = self.model(input_ids, positions, forward_batch, route_mask, native)
        if self._diffusion_enabled and isinstance(latents, torch.Tensor):
            mask = rc.get(BAGEL_TARGET_MASK_KEY)
            if not isinstance(mask, torch.Tensor):
                mask = input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
            mask = mask.reshape(-1).bool()
            return LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=self.llm2vae(hidden[mask]).reshape(-1, 1),
            )
        return self.logits_processor(
            input_ids, hidden, self.lm_head, forward_batch
        )

    def sample(self, forward_batch, sample_func, logits_output):
        sampled = sample_func(logits_output, forward_batch)
        ids = sampled[0] if isinstance(sampled, tuple) else sampled
        return ids, {
            HISTORY_INPUT_HASH_IDS_KEY: ids,
            HISTORY_INPUT_EMBS_KEY: self.model.embed_tokens(ids),
        }

    @staticmethod
    def _mapped_weight(name: str):
        return map_dual_route_weight_name(name)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params = dict(self.named_parameters())
        loaded: Set[str] = set()
        skip = ("vit_model.", "connector.", "vit_pos_embed.", "encoder.", "decoder.", "quant_conv.", "post_quant_conv.")
        for checkpoint_name, value in weights:
            if checkpoint_name.startswith(skip):
                continue
            name, shard = self._mapped_weight(checkpoint_name)
            layer_id = get_layer_id(name)
            if layer_id is not None and not (self.start_layer <= layer_id < self.end_layer):
                continue
            param = params.get(name)
            if param is None:
                continue
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, value, shard) if shard is not None else loader(param, value)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            logger.warning("BAGEL checkpoint left %d parameters unloaded; sample=%s", len(missing), sorted(missing)[:8])


def _bagel_request_extra(req):
    value = getattr(req, "input_extra_infos", None)
    if isinstance(value, list):
        value = value[0] if value else {}
    return value if isinstance(value, dict) else {}


def _bagel_blocks(metadata, total_len):
    namespace = (metadata or {}).get("bagel") or {}
    if int(namespace.get("version", 0)) != 1:
        return []
    blocks = []
    previous_end = 0
    for item in namespace.get("blocks") or []:
        start, end = int(item["start"]), int(item["end"])
        if not previous_end <= start < end <= int(total_len):
            raise ValueError(f"invalid BAGEL history block [{start},{end})")
        block = dict(item)
        block["start"], block["end"] = start, end
        blocks.append(block)
        previous_end = end
    return blocks


def _fill_bagel_positions(dst, *, history_offset, length, blocks):
    absolute = torch.arange(
        history_offset, history_offset + length,
        dtype=torch.long, device=dst.device,
    )
    dst.copy_(absolute)
    compression = 0
    for block in blocks:
        start, end = int(block["start"]), int(block["end"])
        inside = (absolute >= start) & (absolute < end)
        after = absolute >= end
        dst[inside] = int(block.get("rope_position", start - compression))
        delta = end - start - 1
        dst[after] -= delta
        compression += delta


def fill_bagel_input_buffer_prefill(
    *, buffers, req, history_offset, buffer_offset, length,
):
    if length <= 0:
        return {}
    info = _bagel_request_extra(req)
    omni = info.get("omni_flow") or {}
    total_len = int(omni.get("prefill_len", history_offset + length))
    metadata = omni.get("history_extra_metadata") or {}
    blocks = _bagel_blocks(metadata, total_len)
    positions = buffers[BAGEL_FORWARD_POSITIONS_KEY][
        buffer_offset:buffer_offset + length, 0
    ]
    _fill_bagel_positions(
        positions, history_offset=history_offset, length=length, blocks=blocks,
    )
    block_ids = buffers[ATTENTION_BLOCK_IDS_KEY][
        buffer_offset:buffer_offset + length, 0
    ]
    block_ids.fill_(-1)
    required = False
    for start, end in getattr(req, "prefill_atomic_ranges", ()) or ():
        start, end = int(start), int(end)
        left = max(history_offset, start)
        right = min(history_offset + length, end)
        if left >= right:
            continue
        if not (history_offset <= start and end <= history_offset + length):
            raise ValueError("BAGEL chunk boundary splits a joint_full block")
        block_ids[start - history_offset:end - history_offset] = (
            (start << 32) | end
        )
        required = True
    result = {
        BAGEL_FORWARD_POSITIONS_KEY: True,
        ATTENTION_BLOCK_IDS_KEY: True,
    }
    if required:
        result["custom_mask_required"] = True
    return result


def fill_bagel_input_buffer_decode(
    *, buffers, req, history_offset, buffer_offset, length, **kwargs,
):
    del kwargs
    if length <= 0:
        return {}
    info = _bagel_request_extra(req)
    omni = info.get("omni_flow") or {}
    metadata = omni.get("history_extra_metadata") or {}
    total_len = max(
        int(omni.get("prefill_len", 0)), int(history_offset) + int(length)
    )
    blocks = _bagel_blocks(metadata, total_len)
    positions = buffers[BAGEL_FORWARD_POSITIONS_KEY][
        buffer_offset:buffer_offset + length, 0
    ]
    _fill_bagel_positions(
        positions, history_offset=history_offset, length=length, blocks=blocks,
    )
    buffers[ATTENTION_BLOCK_IDS_KEY][
        buffer_offset:buffer_offset + length, 0
    ].fill_(-1)
    return {
        BAGEL_FORWARD_POSITIONS_KEY: True,
        ATTENTION_BLOCK_IDS_KEY: True,
    }


def build_bagel_joint_full_mask(forward_batch, qo_indptr, bs, ctx):
    """Return O(E) metadata for BAGEL causal-or-joint-full attention."""

    rc = getattr(forward_batch, "request_cache_input", None) or {}
    required = bool(rc.get("custom_mask_required", False))
    if bool(rc.get(FULL_EXTEND_ATTENTION_KEY, False)):
        return CompactAttentionMask(full_attention=True)
    block_ids = rc.get(ATTENTION_BLOCK_IDS_KEY)
    if block_ids is None:
        if required:
            raise RuntimeError("BAGEL attention block metadata is missing")
        return None, None
    block_ids = block_ids.reshape(-1).to(device=ctx.device, dtype=torch.int64)
    total_extend = int(qo_indptr[-1].item())
    if int(block_ids.numel()) != total_extend:
        if required:
            raise RuntimeError("BAGEL attention block/input length mismatch")
        return None, None
    if not bool((block_ids >= 0).any()):
        if required:
            raise RuntimeError("BAGEL custom mask has no joint-full block")
        return None, None
    return CompactAttentionMask(block_ids=block_ids)


from omni_flow.compute_flow.utils.sglang_custom_mask import (
    CompactAttentionMask,
    FULL_EXTEND_ATTENTION_KEY,
    register_sglang_custom_mask,
)

register_sglang_custom_mask("bagel_joint_full", build_bagel_joint_full_mask)


EntryClass = [OmniFlowBagelForConditionalGeneration]
