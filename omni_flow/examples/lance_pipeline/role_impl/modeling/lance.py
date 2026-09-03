"""Native SGLang Lance MoT backbone.

Ordinary text/ViT tokens and generation VAE/noise tokens select two separate
QKV/norm/MLP routes while sharing one RadixAttention cache per layer.  The
model is loaded directly by SGLang; no vLLM runtime or exported cache object is
involved.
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

LANCE_PAD_TOKEN_ID = 151656
LANCE_ROUTE_MASK_KEY = "lance_route_mask"
LANCE_LATENTS_KEY = "lance_latents"
LANCE_TIMESTEPS_KEY = "lance_timesteps"
LANCE_LATENT_POSITIONS_KEY = "lance_latent_position_ids"
LANCE_FORWARD_POSITIONS_KEY = "lance_forward_position_ids"
LANCE_ATTENTION_BLOCK_IDS_KEY = "lance_attention_block_ids"
LANCE_NOISE_BLOCK_IDS_KEY = "lance_noise_block_ids"
LANCE_LATENT_FILL_MASK_KEY = "lance_latent_fill_mask"
LANCE_EXTERNAL_EMBED_MASK_KEY = "lance_external_embed_mask"
LANCE_MODALITY_CODES_KEY = "lance_modality_codes"


def lance_cfg_keep_mask(
    modalities: torch.Tensor, branch_name: str,
) -> torch.Tensor:
    """Official retained immutable tokens for one Lance CFG branch."""
    if branch_name == "cond":
        return torch.ones_like(modalities, dtype=torch.bool)
    keep = modalities.ne(0)
    if branch_name == "text_vision_uncond":
        keep &= modalities.ne(4)
    elif branch_name != "text_uncond":
        raise ValueError(f"unknown Lance CFG branch {branch_name!r}")
    return keep


class LancePositionEmbedding3D(nn.Module):
    def __init__(
        self, max_latent_frames: int, max_latent_size: int, hidden_size: int,
    ):
        super().__init__()
        self.max_latent_frames = int(max_latent_frames)
        self.max_latent_size = int(max_latent_size)
        self.pos_embed = nn.Parameter(
            torch.zeros(
                self.max_latent_frames * self.max_latent_size**2, hidden_size
            ),
            requires_grad=False,
        )

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return self.pos_embed[position_ids.long()]


class LanceForCausalLM(MultimodalEmbeddingOverlayMixin, nn.Module):
    """Native SGLang model used by both Lance LLM and diffusion roles."""

    fall_back_to_pt_during_load = False
    multimodal_pad_token_ids = (LANCE_PAD_TOKEN_ID,)
    supports_lance_generation_route = True

    def __init__(
        self, config, quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self._omni_model_config = config
        # Lance checkpoints always use q/k norms and biased q/k/v projections.
        config.attention_bias = True
        config.qk_norm_und = True
        config.qk_norm_gen = True
        self._diffusion_enabled = (
            os.environ.get("OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE", "0") == "1"
        )
        self.pp_group = get_pp_group()
        self.model = DualRouteModel(
            config, quant_config, add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)
        latent_channels = int(getattr(config, "lance_latent_channels", 48))
        max_latent_size = int(getattr(config, "lance_max_latent_size", 64))
        max_latent_frames = int(getattr(config, "lance_max_latent_frames", 1))
        self.vae2llm = nn.Linear(latent_channels, config.hidden_size)
        self.llm2vae = nn.Linear(config.hidden_size, latent_channels)
        self.time_embedder = MoTTimestepEmbedder(config.hidden_size)
        self.latent_pos_embed = LancePositionEmbedding3D(
            max_latent_frames, max_latent_size, config.hidden_size
        )

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def _init_model_forward_input_buffers(self):
        if not self._diffusion_enabled:
            return {
                MULTIMODAL_FILL_MASK_KEY: (1, torch.bool),
                LANCE_MODALITY_CODES_KEY: (1, torch.int32, 0),
                LANCE_FORWARD_POSITIONS_KEY: (3, torch.long),
                LANCE_ATTENTION_BLOCK_IDS_KEY: (1, torch.long, -1),
                LANCE_NOISE_BLOCK_IDS_KEY: (1, torch.long, -1),
            }
        return {
            LANCE_ROUTE_MASK_KEY: (1, torch.int32),
            LANCE_LATENTS_KEY: (48, torch.bfloat16),
            LANCE_TIMESTEPS_KEY: (1, torch.float32),
            LANCE_LATENT_POSITIONS_KEY: (1, torch.long),
            LANCE_FORWARD_POSITIONS_KEY: (3, torch.long),
            LANCE_ATTENTION_BLOCK_IDS_KEY: (1, torch.long),
            LANCE_NOISE_BLOCK_IDS_KEY: (1, torch.long),
        }

    def fill_input_buffer_prefill(self, **kwargs):
        return fill_lance_input_buffer_prefill(**kwargs)

    def fill_input_buffer_decode(self, **kwargs):
        return fill_lance_input_buffer_decode(**kwargs)

    def capture_one_decode(self, forward_batch, model_runner):
        del model_runner
        for tensor in (forward_batch.request_cache_input or {}).values():
            if isinstance(tensor, torch.Tensor):
                tensor.zero_()

    def embedding_lookup(self, input_ids_list, device, kwargs) -> torch.Tensor:
        del kwargs
        flat: List[int] = []
        for ids in input_ids_list:
            flat.extend(int(value) for value in ids)
        return self.model.embed_tokens(
            torch.tensor(flat, device=device, dtype=torch.long)
        )

    @staticmethod
    def _route_mask(input_ids, request_cache):
        value = request_cache.get(LANCE_ROUTE_MASK_KEY)
        if isinstance(value, torch.Tensor) and value.numel() == input_ids.numel():
            return value.reshape(-1).to(device=input_ids.device, dtype=torch.bool)
        value = request_cache.get(LANCE_MODALITY_CODES_KEY)
        if isinstance(value, torch.Tensor) and value.numel() == input_ids.numel():
            modality = value.reshape(-1).to(device=input_ids.device)
            return modality.eq(2) & input_ids.reshape(-1).eq(
                LANCE_PAD_TOKEN_ID
            )
        return input_ids.reshape(-1).eq(LANCE_PAD_TOKEN_ID)

    @staticmethod
    def _positions(positions, input_ids, request_cache):
        value = request_cache.get(LANCE_FORWARD_POSITIONS_KEY)
        if not isinstance(value, torch.Tensor) or value.shape[0] != input_ids.numel():
            return positions
        value = value.to(device=input_ids.device, dtype=torch.long)
        # SGLang mRoPE accepts [3,N], while RequestCache uses token-major
        # [N,3] fixed rows for history/global-parameter transport.
        return value.transpose(0, 1).contiguous()

    @torch.no_grad()
    def forward(
        self, input_ids, positions, forward_batch: ForwardBatch,
        input_embeds=None, get_embedding=False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        if pp_proxy_tensors is not None:
            raise NotImplementedError("Lance native model currently supports PP=1")
        # Normal LLM generate gets these fields from RequestCache.  The
        # diffusion scheduler-bypass transports the same public names through
        # ForwardBatch.extra; merge both without introducing a second backend.
        side_inputs = dict(getattr(forward_batch, "extra", {}) or {})
        side_inputs.update(
            getattr(forward_batch, "request_cache_input", {}) or {}
        )
        route_mask = self._route_mask(input_ids, side_inputs)
        positions = self._positions(positions, input_ids, side_inputs)
        native = (
            self.model.embed_tokens(input_ids)
            if input_embeds is None else input_embeds
        )
        external_mask = side_inputs.get(LANCE_EXTERNAL_EMBED_MASK_KEY)
        if input_embeds is not None and isinstance(external_mask, torch.Tensor):
            word = self.model.embed_tokens(input_ids)
            mask = external_mask.reshape(-1).to(
                device=word.device, dtype=torch.bool
            )
            native = torch.where(mask[:, None], input_embeds, word)
        if input_embeds is None and not self._diffusion_enabled:
            native = self.merge_request_cache_embeddings(native, forward_batch)

        latents = side_inputs.get(LANCE_LATENTS_KEY)
        if (
            self._diffusion_enabled
            and isinstance(latents, torch.Tensor)
            and int(latents.shape[0]) == int(native.shape[0])
        ):
            timesteps = side_inputs[LANCE_TIMESTEPS_KEY].reshape(-1)
            latent_positions = side_inputs[
                LANCE_LATENT_POSITIONS_KEY
            ].reshape(-1)
            projected = (
                self.vae2llm(latents.to(native.dtype))
                + self.time_embedder(timesteps).to(native.dtype)
                + self.latent_pos_embed(latent_positions).to(native.dtype)
            )
            latent_fill = side_inputs.get(LANCE_LATENT_FILL_MASK_KEY)
            if not isinstance(latent_fill, torch.Tensor):
                latent_fill = route_mask
            latent_fill = latent_fill.reshape(-1).to(
                device=native.device, dtype=torch.bool
            )
            native = torch.where(latent_fill[:, None], projected, native)

        hidden = self.model(
            input_ids, positions, forward_batch, route_mask, native
        )
        if self._diffusion_enabled and isinstance(latents, torch.Tensor):
            output_mask = side_inputs.get(LANCE_LATENT_FILL_MASK_KEY)
            if not isinstance(output_mask, torch.Tensor):
                output_mask = route_mask
            output_mask = output_mask.reshape(-1).to(
                device=hidden.device, dtype=torch.bool
            )
            return LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=self.llm2vae(hidden[output_mask]).reshape(-1, 1),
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
        for checkpoint_name, value in weights:
            if checkpoint_name.startswith(("vit_model.", "connector.")):
                continue
            name, shard = self._mapped_weight(checkpoint_name)
            layer_id = get_layer_id(name)
            if layer_id is not None and not (
                self.start_layer <= layer_id < self.end_layer
            ):
                continue
            param = params.get(name)
            if param is None:
                continue
            if name == "latent_pos_embed.pos_embed":
                expected_width = int(param.shape[1])
                if value.ndim != 2 or int(value.shape[1]) != expected_width:
                    raise ValueError(
                        "invalid Lance latent_pos_embed shape "
                        f"{tuple(value.shape)}; hidden={expected_width}"
                    )
                size = int(self.latent_pos_embed.max_latent_size)
                rows_per_frame = size * size
                if int(value.shape[0]) % rows_per_frame:
                    raise ValueError(
                        "Lance latent_pos_embed rows must be frames*size^2: "
                        f"rows={int(value.shape[0])} size={size}"
                    )
                frames = int(value.shape[0]) // rows_per_frame
                if frames != int(self.latent_pos_embed.max_latent_frames):
                    # Checkpoint shape is authoritative. This also makes a
                    # direct Engine load robust when a launcher omitted the
                    # image(1)/video(31) convenience override.
                    replacement = nn.Parameter(
                        torch.empty(
                            tuple(value.shape), device=param.device,
                            dtype=param.dtype,
                        ),
                        requires_grad=False,
                    )
                    self.latent_pos_embed.pos_embed = replacement
                    self.latent_pos_embed.max_latent_frames = frames
                    params[name] = replacement
                    param = replacement
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, value)
            else:
                loader(param, value, shard)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            logger.warning(
                "Lance checkpoint left %d parameters unloaded; sample=%s",
                len(missing), sorted(missing)[:8],
            )


def build_lance_custom_mask(forward_batch, qo_indptr, bs, ctx):
    """Return Lance's O(E) full-block and noise-isolation metadata."""
    side_inputs = dict(getattr(forward_batch, "extra", None) or {})
    side_inputs.update(
        getattr(forward_batch, "request_cache_input", None) or {}
    )
    required = bool(side_inputs.get("custom_mask_required", False))
    block_ids = side_inputs.get(LANCE_ATTENTION_BLOCK_IDS_KEY)
    noise_ids = side_inputs.get(LANCE_NOISE_BLOCK_IDS_KEY)
    if block_ids is None or noise_ids is None:
        if required:
            raise RuntimeError("Lance custom attention metadata is missing")
        return None, None
    total_extend = int(qo_indptr[-1].item())
    block_ids = block_ids.reshape(-1).to(ctx.device, dtype=torch.int64)
    noise_ids = noise_ids.reshape(-1).to(ctx.device, dtype=torch.int64)
    if block_ids.numel() != total_extend or noise_ids.numel() != total_extend:
        if required:
            raise RuntimeError(
                "Lance custom attention metadata length does not match extend"
            )
        return None, None
    from omni_flow.compute_flow.utils.sglang_custom_mask import (
        CompactAttentionMask,
        compact_segments_are_full_attention,
    )

    compact = CompactAttentionMask(
        block_ids=block_ids,
        noise_block_ids=noise_ids,
    )
    if compact_segments_are_full_attention(compact, qo_indptr):
        return CompactAttentionMask(full_attention=True)
    return compact


def _lance_request_extra(req):
    value = getattr(req, "input_extra_infos", None)
    if isinstance(value, list):
        value = value[0] if value else {}
    return value if isinstance(value, dict) else {}


def _lance_history_blocks(req):
    extra = _lance_request_extra(req)
    omni = extra.get("omni_flow") or {}
    metadata = omni.get("history_extra_metadata") or {}
    namespace = metadata.get("lance") or {}
    return list(namespace.get("blocks") or [])


def fill_lance_input_buffer_prefill(
    *, buffers, req, history_offset, buffer_offset, length,
):
    """Rebuild Lance route/mRoPE/full-attention inputs from history metadata."""
    if length <= 0:
        return {}
    view = slice(buffer_offset, buffer_offset + length)
    # The joined positions copied by RequestCache are authoritative for every
    # token, including text after a visual block. Qwen mRoPE resumes that text
    # at ``max(visual_grid_position) + 1`` rather than at its absolute sequence
    # offset, so rewriting ordinary rows here silently destroys edit prompts.
    block_ids = buffers[LANCE_ATTENTION_BLOCK_IDS_KEY][view, 0]
    noise_ids = buffers[LANCE_NOISE_BLOCK_IDS_KEY][view, 0]
    block_ids.fill_(-1)
    noise_ids.fill_(-1)
    for block in _lance_history_blocks(req):
        start, end = int(block["start"]), int(block["end"])
        left = max(history_offset, start)
        right = min(history_offset + length, end)
        if left >= right:
            continue
        out = slice(
            buffer_offset + left - history_offset,
            buffer_offset + right - history_offset,
        )
        packed = (start << 32) | end
        buffers[LANCE_ATTENTION_BLOCK_IDS_KEY][out, 0] = packed
        if block.get("attention") == "noise":
            buffers[LANCE_NOISE_BLOCK_IDS_KEY][out, 0] = int(
                block.get("noise_id", start)
            )
    return {
        # RequestCache already exposes sliced views for registered buffers.
        # ``True`` marks in-place mutation without introducing a second
        # producer for the same public field.
        LANCE_FORWARD_POSITIONS_KEY: True,
        LANCE_ATTENTION_BLOCK_IDS_KEY: True,
        LANCE_NOISE_BLOCK_IDS_KEY: True,
        LANCE_MODALITY_CODES_KEY: True,
        "custom_mask_required": True,
    }


def fill_lance_input_buffer_decode(
    *, buffers, req, decode_offset, generation_step, history_offset,
    buffer_offset, length,
):
    del req, decode_offset, generation_step
    if length <= 0:
        return {}
    out = slice(buffer_offset, buffer_offset + length)
    absolute = torch.arange(
        history_offset, history_offset + length,
        dtype=torch.long, device=buffers[LANCE_FORWARD_POSITIONS_KEY].device,
    )
    buffers[LANCE_FORWARD_POSITIONS_KEY][out] = absolute[:, None].expand(-1, 3)
    buffers[LANCE_MODALITY_CODES_KEY][out].zero_()
    buffers[LANCE_ATTENTION_BLOCK_IDS_KEY][out].fill_(-1)
    buffers[LANCE_NOISE_BLOCK_IDS_KEY][out].fill_(-1)
    return {}


# Import/registration failure is fatal: silently falling back to causal mask
# changes Lance's generated-noise semantics.
from omni_flow.compute_flow.utils.sglang_custom_mask import (
    register_sglang_custom_mask,
)

register_sglang_custom_mask("lance_full_noise", build_lance_custom_mask)


EntryClass = LanceForCausalLM

__all__ = [
    "LanceForCausalLM",
    "EntryClass",
    "build_lance_custom_mask",
    "lance_cfg_keep_mask",
]
