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
from omni_flow.compute_flow.diffusion.backends.torch.cache_dit_state import TorchCacheDitRegistry
from omni_flow.compute_flow.utils.device import is_current_stream_capturing
from omni_flow.compute_flow.utils.modeling.mot import (
    DualRouteModel, MoTTimestepEmbedder, _RouteRowPartition, map_dual_route_weight_name,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.layers.utils.common import add_prefix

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
BAGEL_SCALAR_TIMESTEP_KEY = "bagel_scalar_timestep"
BAGEL_TARGET_SLICES_KEY = "bagel_target_slices"
BAGEL_ROUTE_MATCHES_TARGET_KEY = "bagel_route_matches_target"
BAGEL_FUSED_CFG_KEY = "bagel_fused_cfg"
EXTEND_BLOCK_SPANS_CPU_KEY = "extend_block_spans_cpu"

_PREFILL_BLOCK_SPANS_ACCUM: dict[int, dict] = {}
_PREFILL_BLOCK_SPANS_ACCUM_MAX = 32


def _record_cpu_block_spans(
    buffers, block_buf: torch.Tensor, buffer_offset: int, length: int, spans: list[tuple[int, int, int]]
) -> dict | None:
    buf_key = id(buffers)
    buf_ptr = int(block_buf.data_ptr())
    offset = int(buffer_offset)
    entry = _PREFILL_BLOCK_SPANS_ACCUM.get(buf_key)
    if offset == 0:
        if len(_PREFILL_BLOCK_SPANS_ACCUM) >= _PREFILL_BLOCK_SPANS_ACCUM_MAX:
            _PREFILL_BLOCK_SPANS_ACCUM.clear()
        entry = {"buffers_id": buf_key, "data_ptr": buf_ptr, "total": 0, "spans": []}
        _PREFILL_BLOCK_SPANS_ACCUM[buf_key] = entry
    elif (
        entry is None
        or entry.get("buffers_id") != buf_key
        or entry.get("data_ptr") != buf_ptr
        or entry.get("total") != offset
    ):
        _PREFILL_BLOCK_SPANS_ACCUM.pop(buf_key, None)
        return None
    if spans:
        entry["spans"].extend(spans)
    entry["total"] = offset + int(length)
    return entry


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
        self.pp_group = get_parallel().pp_group
        self.model = DualRouteModel(
            config, quant_config, add_prefix("model", prefix), execution_cache=TorchCacheDitRegistry()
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

        from omni_flow.examples.bagel_pipeline.role_impl.numerical_trace import install_module_hooks
        install_module_hooks(self, scope="diffusion" if self._diffusion_enabled else "language")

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

    @torch.no_grad()
    def forward(
        self, input_ids, positions, forward_batch: ForwardBatch,
        input_embeds=None, get_embedding=False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        if pp_proxy_tensors is not None:
            raise NotImplementedError("BAGEL native model currently supports PP=1")
        is_decode = getattr(getattr(forward_batch, "forward_mode", None), "is_decode", lambda: False)()
        if input_embeds is not None:
            native = input_embeds
            native_owned = False
        elif not self._diffusion_enabled and not is_decode:
            native = self.resolve_prefill_embeddings(
                input_ids, forward_batch, native_embed_fn=self.model.embed_tokens
            )
            native_owned = True
        else:
            native = self.model.embed_tokens(input_ids)
            native_owned = True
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
            native_owned = True
        latents = rc.get(BAGEL_LATENTS_KEY)
        target_mask = None
        target_idx = None
        target_partition = None
        is_capturing = is_current_stream_capturing(native.device)
        if (
            self._diffusion_enabled
            and isinstance(latents, torch.Tensor)
            and latents.shape[0] == native.shape[0]
        ):
            target_mask = rc.get(BAGEL_TARGET_MASK_KEY)
            if not isinstance(target_mask, torch.Tensor):
                target_mask = input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
            target_mask = target_mask.reshape(-1).bool()
            target_slices = rc.get(BAGEL_TARGET_SLICES_KEY)
            if (
                not is_capturing
                and isinstance(target_slices, (list, tuple))
                and target_slices
            ):
                target_partition = _RouteRowPartition.from_generation_slices(
                    int(native.shape[0]), target_slices, native.device
                )
            scalar_ts = rc.get(BAGEL_SCALAR_TIMESTEP_KEY)
            latent_pos = rc[BAGEL_LATENT_POSITIONS_KEY].reshape(-1)
            if scalar_ts is not None and not is_capturing:
                time_emb = self.time_embedder(
                    torch.tensor([float(scalar_ts)], device=native.device, dtype=torch.float32)
                ).to(native.dtype)
                if target_partition is not None:
                    target_idx = target_partition.generation
                else:
                    target_idx = torch.nonzero(target_mask, as_tuple=False).reshape(-1)
                if target_idx.numel() > 0:
                    projected_rows = (
                        self.vae2llm(latents.index_select(0, target_idx).to(native.dtype))
                        + time_emb
                        + self.latent_pos_embed(latent_pos.index_select(0, target_idx)).to(native.dtype)
                    )
                    if not native_owned:
                        native = native.clone()
                    native.index_copy_(0, target_idx, projected_rows)
            else:
                if scalar_ts is not None:
                    time_emb = self.time_embedder(
                        torch.tensor([float(scalar_ts)], device=native.device, dtype=torch.float32)
                    ).to(native.dtype)
                else:
                    timestep = rc[BAGEL_TIMESTEPS_KEY].reshape(-1)
                    time_emb = self.time_embedder(timestep).to(native.dtype)
                projected = (
                    self.vae2llm(latents.to(native.dtype))
                    + time_emb
                    + self.latent_pos_embed(latent_pos).to(native.dtype)
                )
                native = torch.where(target_mask[:, None], projected, native)
        forward_positions = rc.get(BAGEL_FORWARD_POSITIONS_KEY)
        if isinstance(forward_positions, torch.Tensor):
            forward_positions = forward_positions.reshape(-1)
            if int(forward_positions.numel()) != int(input_ids.numel()):
                raise ValueError("BAGEL forward position/input length mismatch")
            positions = forward_positions
        from omni_flow.examples.bagel_pipeline.role_impl.numerical_trace import model_snapshot
        model_snapshot("model-input", self, forward_batch, input_ids, positions, native)
        route_partition = None
        if is_decode and not self._diffusion_enabled:
            route_mask = None
            ordinary_only = True
        elif (
            not self._diffusion_enabled
            and rc.get("bagel_prefill_blocks_checked", False)
            and not rc.get("bagel_has_vae", False)
        ):
            route_mask = None
            ordinary_only = True
        elif (
            self._diffusion_enabled
            and target_partition is not None
            and bool(rc.get(BAGEL_ROUTE_MATCHES_TARGET_KEY, False))
        ):
            route_mask = (
                target_mask
                if isinstance(target_mask, torch.Tensor)
                else input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
            )
            route_partition = target_partition
            ordinary_only = False
        else:
            route_mask = input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
            ordinary_only = (not self._diffusion_enabled) and (
                not is_capturing
                and not bool(route_mask.any().item())
            )
        hidden = self.model(
            input_ids, positions, forward_batch, route_mask, native,
            ordinary_only=ordinary_only,
            route_indices=route_partition,
        )
        model_snapshot("model-output", self, forward_batch, input_ids, positions, hidden)
        if self._diffusion_enabled and isinstance(latents, torch.Tensor):
            if target_idx is not None and not is_capturing:
                selected_hidden = hidden.index_select(0, target_idx)
            else:
                if target_mask is None:
                    target_mask = rc.get(BAGEL_TARGET_MASK_KEY)
                    if not isinstance(target_mask, torch.Tensor):
                        target_mask = input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
                    target_mask = target_mask.reshape(-1).bool()
                selected_hidden = hidden[target_mask]
            return LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=self.llm2vae(selected_hidden).reshape(-1, 1),
            )
        return self.logits_processor(
            input_ids, hidden, self.lm_head, forward_batch
        )

    @torch.no_grad()
    def run_fused_flow_euler(
        self,
        forward_batch: ForwardBatch,
        state: torch.Tensor,
        sigmas: list[list[float]],
        deltas: list[list[float]],
    ) -> torch.Tensor:
        """Run a multi-step BAGEL CFG + Euler segment inside resident_worker.

        Pre-computes static token embeddings, latent position embeddings,
        route partition, and Triton/FA3 attention metadata once for the entire
        segment, then executes each denoising step (backbone -> FP32 CFG ->
        FP32 Euler update) without IPC or orchestrator roundtrips.
        """
        if not self._diffusion_enabled:
            raise RuntimeError("BAGEL fused flow-Euler requires diffusion mode")
        if state.ndim != 3 or int(state.shape[0]) != 1:
            raise ValueError(
                f"BAGEL fused flow-Euler currently supports B=1 [1, N, 64] state, got {tuple(state.shape)}"
            )
        from omni_flow.examples.bagel_pipeline.role_impl.diffusion_v2_adapter import (
            bagel_cfg_reduce,
        )

        rc = dict(getattr(forward_batch, "request_cache_input", {}) or {})
        rc.update(getattr(forward_batch, "extra", {}) or {})
        if rc.get("omni_flow_cache_dit") is not None:
            raise ValueError(
                "BAGEL fused flow-Euler is incompatible with Cache-DiT step skipping"
            )
        cfg_meta = rc.get(BAGEL_FUSED_CFG_KEY)
        if not isinstance(cfg_meta, dict):
            raise ValueError("BAGEL fused flow-Euler requires bagel_fused_cfg metadata")

        num_branches = int(cfg_meta["num_branches"])
        cfg_active = bool(cfg_meta.get("active", False))
        alias_img = bool(cfg_meta.get("image_uncond_aliases_cond", False))
        cfg_text_scale = float(cfg_meta["cfg_text_scale"]) if cfg_active else 1.0
        cfg_img_scale = float(cfg_meta["cfg_img_scale"]) if cfg_active else 1.0
        cfg_renorm_min = float(cfg_meta["cfg_renorm_min"])
        cfg_renorm_type = str(cfg_meta["cfg_renorm_type"])

        input_ids = forward_batch.input_ids
        positions = forward_batch.positions
        forward_positions = rc.get(BAGEL_FORWARD_POSITIONS_KEY)
        if isinstance(forward_positions, torch.Tensor):
            forward_positions = forward_positions.reshape(-1)
            if int(forward_positions.numel()) != int(input_ids.numel()):
                raise ValueError("BAGEL forward position/input length mismatch")
            positions = forward_positions

        try:
            from sglang.srt.model_executor.forward_context import get_forward_context

            attn_backend = getattr(get_forward_context(), "attn_backend", None)
        except Exception:
            attn_backend = None
        if attn_backend is not None and callable(
            getattr(attn_backend, "init_forward_metadata", None)
        ):
            attn_backend.init_forward_metadata(forward_batch)

        try:
            base_native = self.model.embed_tokens(input_ids)
            total_rows = int(base_native.shape[0])
            model_dtype = base_native.dtype
            device = base_native.device

            target_mask = rc.get(BAGEL_TARGET_MASK_KEY)
            if not isinstance(target_mask, torch.Tensor):
                target_mask = input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
            target_mask = target_mask.reshape(-1).bool()

            target_slices = rc.get(BAGEL_TARGET_SLICES_KEY)
            if isinstance(target_slices, (list, tuple)) and target_slices:
                target_partition = _RouteRowPartition.from_generation_slices(
                    total_rows, target_slices, device
                )
            else:
                target_partition = _RouteRowPartition.from_mask(target_mask)
            if target_partition is None:
                raise RuntimeError("BAGEL fused flow-Euler requires a resolved route partition")

            target_idx = target_partition.generation
            n_latent = int(state.shape[1])
            if int(target_idx.numel()) != num_branches * n_latent:
                raise ValueError(
                    f"BAGEL fused flow-Euler target count mismatch: {int(target_idx.numel())} != {num_branches} * {n_latent}"
                )

            route_matches_target = bool(rc.get(BAGEL_ROUTE_MATCHES_TARGET_KEY, False))
            if route_matches_target:
                route_mask = target_mask
                route_partition = target_partition
            else:
                route_mask = input_ids.reshape(-1).eq(IMAGE_PAD_TOKEN_ID)
                route_partition = _RouteRowPartition.from_mask(route_mask)

            latent_pos = rc[BAGEL_LATENT_POSITIONS_KEY].reshape(-1)
            pos_emb_target = self.latent_pos_embed(
                latent_pos.index_select(0, target_idx)
            ).to(model_dtype)

            step_native = base_native.clone()
            static_latent_bf16 = torch.empty(
                (n_latent, int(state.shape[2])), dtype=model_dtype, device=device
            )
            static_ts = torch.empty((1,), dtype=torch.float32, device=device)

            cur_state = state[0].to(device=device, dtype=torch.float32)
            for sigma_row, delta_row in zip(sigmas, deltas, strict=True):
                static_latent_bf16.copy_(cur_state.to(model_dtype))
                static_ts.fill_(float(sigma_row[0]))
                time_emb = self.time_embedder(static_ts).to(model_dtype)
                proj_one = self.vae2llm(static_latent_bf16) + time_emb
                projected_rows = (
                    proj_one + pos_emb_target
                    if num_branches == 1
                    else proj_one.repeat(num_branches, 1) + pos_emb_target
                )
                step_native.index_copy_(0, target_idx, projected_rows)
                hidden = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    route_mask,
                    step_native,
                    ordinary_only=False,
                    route_indices=route_partition,
                )
                pred_branches = self.llm2vae(
                    hidden.index_select(0, target_idx)
                ).reshape(num_branches, n_latent, 64)

                if num_branches == 1:
                    predictions = (pred_branches[0],)
                elif num_branches == 2:
                    if cfg_active and alias_img and cfg_img_scale > 1.0:
                        predictions = (pred_branches[0], pred_branches[1], pred_branches[0])
                    else:
                        predictions = (pred_branches[0], pred_branches[1])
                elif num_branches == 3:
                    predictions = (pred_branches[0], pred_branches[1], pred_branches[2])
                else:
                    raise ValueError(f"unsupported BAGEL branch count: {num_branches}")

                guided = bagel_cfg_reduce(
                    *predictions,
                    cfg_text_scale=cfg_text_scale,
                    cfg_img_scale=cfg_img_scale,
                    cfg_renorm_min=cfg_renorm_min,
                    cfg_renorm_type=cfg_renorm_type,
                )
                cur_state = cur_state + guided.float() * float(delta_row[0])
        finally:
            clear_fn = getattr(attn_backend, "clear_fa3_prefix_kv_cache", None)
            if callable(clear_fn):
                clear_fn()

        return cur_state.unsqueeze(0)

    def sample(self, forward_batch, sample_func, logits_output):
        sampled = sample_func(logits_output, forward_batch)
        ids = sampled[0] if isinstance(sampled, tuple) else sampled
        outputs = {SEQUENCE_INPUT_HASH_IDS_KEY: ids}
        need_embs = getattr(self, "_sample_needs_history_embs", None)
        if need_embs is None:
            need_embs = True
            try:
                from sglang.srt.mem_cache.request_cache import RequestCache as _RC
                if _RC is not None and _RC.has_instance():
                    inst = _RC.get_instance()
                    out_keys = set(getattr(inst, "output_keys", ()) or ())
                    fb_keys = set(getattr(inst, "feedback_keys", ()) or ())
                    need_embs = (
                        SEQUENCE_INPUT_EMBS_KEY in out_keys
                        or SEQUENCE_INPUT_EMBS_KEY in fb_keys
                    )
                    self._sample_needs_history_embs = need_embs
            except Exception:
                need_embs = True
        if need_embs:
            outputs[SEQUENCE_INPUT_EMBS_KEY] = self.model.embed_tokens(ids)
        return ids, outputs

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


def _cached_bagel_blocks(req, metadata, total_len):
    cache_key = (id(metadata), int(total_len))
    cached = getattr(req, "_bagel_blocks_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    blocks = _bagel_blocks(metadata, total_len)
    try:
        setattr(req, "_bagel_blocks_cache", (cache_key, blocks))
    except Exception:
        pass
    return blocks


def _fill_bagel_positions(dst, *, history_offset, length, blocks):
    if length == 1:
        abs_pos = int(history_offset)
        pos = abs_pos
        compression = 0
        for block in blocks:
            start, end = int(block["start"]), int(block["end"])
            if start <= abs_pos < end:
                pos = int(block.get("rope_position", start - compression))
                break
            delta = end - start - 1
            if abs_pos >= end:
                pos -= delta
            compression += delta
        dst.fill_(pos)
        return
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
    blocks = _cached_bagel_blocks(req, metadata, total_len)
    positions = buffers[BAGEL_FORWARD_POSITIONS_KEY][
        buffer_offset:buffer_offset + length, 0
    ]
    _fill_bagel_positions(
        positions, history_offset=history_offset, length=length, blocks=blocks,
    )
    block_buf = buffers[ATTENTION_BLOCK_IDS_KEY]
    block_ids = block_buf[
        buffer_offset:buffer_offset + length, 0
    ]
    block_ids.fill_(-1)
    required = False
    req_spans = []
    for start, end in getattr(req, "prefill_atomic_ranges", ()) or ():
        start, end = int(start), int(end)
        left = max(history_offset, start)
        right = min(history_offset + length, end)
        if left >= right:
            continue
        if not (history_offset <= start and end <= history_offset + length):
            raise ValueError("BAGEL chunk boundary splits a joint_full block")
        bid = (start << 32) | end
        rel_start = start - history_offset
        rel_end = end - history_offset
        block_ids[rel_start:rel_end] = bid
        req_spans.append((int(buffer_offset) + rel_start, int(buffer_offset) + rel_end, bid))
        required = True
    req_spans.sort(key=lambda item: item[0])
    result = {
        BAGEL_FORWARD_POSITIONS_KEY: True,
        ATTENTION_BLOCK_IDS_KEY: True,
        "bagel_prefill_blocks_checked": True,
    }
    result[EXTEND_BLOCK_SPANS_CPU_KEY] = _record_cpu_block_spans(
        buffers, block_buf, buffer_offset, length, req_spans
    )
    if any(block.get("modality") == "vae" for block in blocks):
        result["bagel_has_vae"] = True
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
    blocks = _cached_bagel_blocks(req, metadata, total_len)
    positions = buffers[BAGEL_FORWARD_POSITIONS_KEY][
        buffer_offset:buffer_offset + length, 0
    ]
    _fill_bagel_positions(
        positions, history_offset=history_offset, length=length, blocks=blocks,
    )
    # ATTENTION_BLOCK_IDS_KEY is already initialized to -1 on buffer allocation
    # (default fill_value=-1 in _init_model_forward_input_buffers) and is only
    # read by extend custom-mask construction; skip redundant fill_(-1) per decode step.
    block_buf = buffers[ATTENTION_BLOCK_IDS_KEY]
    if length > 1:
        block_buf[
            buffer_offset:buffer_offset + length, 0
        ].fill_(-1)
    result = {
        BAGEL_FORWARD_POSITIONS_KEY: True,
        ATTENTION_BLOCK_IDS_KEY: True,
    }
    result[EXTEND_BLOCK_SPANS_CPU_KEY] = _record_cpu_block_spans(
        buffers, block_buf, buffer_offset, length, []
    )
    return result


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
    extend_num_tokens = getattr(forward_batch, "extend_num_tokens", None)
    if extend_num_tokens is not None:
        total_extend = int(extend_num_tokens)
    else:
        total_extend = int(qo_indptr[-1].item())
    if int(block_ids.numel()) != total_extend:
        if required:
            raise RuntimeError("BAGEL attention block/input length mismatch")
        return None, None
    spans_info = rc.get(EXTEND_BLOCK_SPANS_CPU_KEY)
    has_block_from_cpu = None
    if (
        isinstance(spans_info, dict)
        and int(spans_info.get("total", -1)) == total_extend
        and (
            spans_info.get("buffers_id") is None
            or int(spans_info["buffers_id"]) == id(rc)
        )
        and (
            spans_info.get("data_ptr") is None
            or int(spans_info["data_ptr"]) == int(block_ids.data_ptr())
        )
    ):
        spans = spans_info.get("spans")
        if spans is not None:
            has_block_from_cpu = len(spans) > 0
    if has_block_from_cpu is None:
        has_block = bool((block_ids >= 0).any())
    else:
        has_block = has_block_from_cpu
    if not has_block:
        if required:
            raise RuntimeError("BAGEL custom mask has no joint-full block")
        return None, None
    return CompactAttentionMask(block_ids=block_ids)


from omni_flow.compute_flow.utils.attention_masks import CompactAttentionMask, FULL_EXTEND_ATTENTION_KEY, register_custom_mask as register_sglang_custom_mask

register_sglang_custom_mask("bagel_joint_full", build_bagel_joint_full_mask)


EntryClass = [OmniFlowBagelForConditionalGeneration]
