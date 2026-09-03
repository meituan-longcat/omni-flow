"""Native SGLang Cosmos3-Nano MoT backbone.

UND text tokens use the ordinary causal route. GEN video/action tokens use the
diffusion route and a custom attention mask, so every GEN query sees the
immutable UND prefix plus the complete GEN block. All K/V remain in Compute
Flow's global SGLang pool; no serialized or model-private cache object exists.
"""

from __future__ import annotations

import logging
import os
from typing import Iterable, Optional, Set, Tuple

import torch
from torch import nn

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)

from omni_flow.compute_flow.llm.modeling.modeling_mot import (
    DualRouteModel,
    MoTTimestepEmbedder,
)
from sglang.srt.distributed import get_pp_group
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.server_args import get_global_server_args
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import add_prefix

logger = logging.getLogger(__name__)

COSMOS_ROUTE_MASK_KEY = "cosmos3_route_mask"
COSMOS_MEDIA_KIND_KEY = "cosmos3_media_kind"
COSMOS_MEDIA_VALUES_KEY = "cosmos3_media_values"
COSMOS_TIMESTEPS_KEY = "cosmos3_timesteps"
COSMOS_DOMAIN_IDS_KEY = "cosmos3_domain_ids"
COSMOS_FORWARD_POSITIONS_KEY = "cosmos3_forward_position_ids"
COSMOS_NOISY_MASK_KEY = "cosmos3_noisy_mask"
COSMOS_OUTPUT_ROW_IDS_KEY = "cosmos3_output_row_ids"


class DomainAwareLinear(nn.Module):
    """One independent dense projection per embodiment domain."""

    def __init__(self, in_features: int, out_features: int, domains: int = 32):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.domains = int(domains)
        self.fc = nn.Parameter(
            torch.empty(self.domains, self.out_features * self.in_features)
        )
        self.bias = nn.Parameter(torch.empty(self.domains, self.out_features))

    def forward(self, value: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
        domain_ids = domain_ids.reshape(-1).long()
        if domain_ids.numel() == 1 and value.shape[0] != 1:
            domain_ids = domain_ids.expand(value.shape[0])
        if domain_ids.numel() != value.shape[0]:
            raise ValueError("domain id rows must match action token rows")
        weight = self.fc[domain_ids].reshape(-1, self.in_features, self.out_features)
        return torch.bmm(value.unsqueeze(1), weight).squeeze(1) + self.bias[domain_ids]


class Cosmos3ForCausalLM(nn.Module):
    """SGLang model shared by the AR-prefill and diffusion actors."""

    fall_back_to_pt_during_load = False
    supports_cosmos3_generation_route = True

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.pp_group = get_pp_group()
        if self.pp_group.world_size != 1:
            raise NotImplementedError("Cosmos3 native model currently supports PP=1")
        hidden_act = str(getattr(config, "hidden_act", "silu"))
        if hidden_act not in {"silu", "relu2"}:
            raise ValueError(f"unsupported Cosmos3 activation {hidden_act!r}")
        self.is_edge = hidden_act == "relu2"
        config.attention_bias = False
        config.qk_norm_und = not self.is_edge
        config.qk_norm_gen = True
        # Official Cosmos3 keeps RMSNorm statistics and scale weights in FP32.
        # Edge's squared-ReLU path is especially sensitive to BF16 norm drift.
        config.force_fp32_rms_norm = True
        # Cosmos aligns video and action streams at their physical frame rates;
        # temporal mRoPE coordinates can be fractional and cannot use a lookup
        # table indexed by integer token positions.
        config.continuous_mrope = True
        config.edge_und_k_norm_for_gen = self.is_edge and bool(
            getattr(config, "use_und_k_norm_for_gen", True)
        )
        self.model = DualRouteModel(config, quant_config, add_prefix("model", prefix))
        self._diffusion_enabled = (
            os.environ.get("OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE", "0") == "1"
        )
        self.patch_latent_dim = int(getattr(config, "patch_latent_dim", 192))
        self.action_dim = int(getattr(config, "action_dim", 64))
        self.proj_in = nn.Linear(self.patch_latent_dim, config.hidden_size, bias=True)
        self.proj_out = nn.Linear(config.hidden_size, self.patch_latent_dim, bias=True)
        # Cosmos keeps the timestep MLP in FP32 even when the transformer runs
        # in BF16.  This matches the reference checkpoint's numerical path.
        self.time_embedder = MoTTimestepEmbedder(config.hidden_size).float()
        self.action_proj_in = DomainAwareLinear(self.action_dim, config.hidden_size)
        self.action_proj_out = DomainAwareLinear(config.hidden_size, self.action_dim)
        self.action_modality_embed = nn.Parameter(torch.empty(config.hidden_size))

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def _init_model_forward_input_buffers(self):
        return {
            COSMOS_ROUTE_MASK_KEY: (1, torch.bool),
            COSMOS_MEDIA_KIND_KEY: (1, torch.int32),
            # One common row width for 192-D video patches and 64-D actions.
            COSMOS_MEDIA_VALUES_KEY: (192, torch.bfloat16),
            COSMOS_TIMESTEPS_KEY: (1, torch.float32),
            COSMOS_DOMAIN_IDS_KEY: (1, torch.long),
            # Video/action temporal coordinates may be fractional when their
            # physical frame rates differ.  Preserve them until the direct
            # continuous-mRoPE calculation instead of truncating to integers.
            COSMOS_FORWARD_POSITIONS_KEY: (3, torch.float32),
            COSMOS_NOISY_MASK_KEY: (1, torch.bfloat16),
        }

    def fill_input_buffer_prefill(self, **kwargs):
        del kwargs
        return {}

    def fill_input_buffer_decode(self, **kwargs):
        del kwargs
        return {}

    @staticmethod
    def _side_inputs(forward_batch):
        values = dict(getattr(forward_batch, "extra", {}) or {})
        values.update(getattr(forward_batch, "request_cache_input", {}) or {})
        return values

    def _embed_generation(self, native, side):
        route = side[COSMOS_ROUTE_MASK_KEY].reshape(-1).bool()
        kinds = side[COSMOS_MEDIA_KIND_KEY].reshape(-1).to(torch.int32)
        values = side[COSMOS_MEDIA_VALUES_KEY]
        timesteps = side[COSMOS_TIMESTEPS_KEY].reshape(-1)
        domains = side[COSMOS_DOMAIN_IDS_KEY].reshape(-1)
        if not (
            route.numel()
            == kinds.numel()
            == values.shape[0]
            == timesteps.numel()
            == domains.numel()
            == native.shape[0]
        ):
            raise ValueError("Cosmos3 side-input token axes do not match")
        timestep_scale = float(getattr(self.config, "timestep_scale", 0.001))
        time = self.time_embedder(timesteps * timestep_scale).to(native.dtype)
        noisy = side.get(COSMOS_NOISY_MASK_KEY)
        if isinstance(noisy, torch.Tensor):
            noisy = noisy.reshape(-1, 1).to(time.device, time.dtype)
            if noisy.shape[0] != time.shape[0]:
                raise ValueError("Cosmos3 noisy mask token axis does not match")
            time = time * noisy
        video = kinds.eq(1)
        action = kinds.eq(2)
        if video.any():
            projected = self.proj_in(
                values[video, : self.patch_latent_dim].to(self.proj_in.weight.dtype)
            ).to(native.dtype)
            native[video] = projected + time[video]
        if action.any():
            projected = self.action_proj_in(
                values[action, : self.action_dim].to(self.action_proj_in.fc.dtype),
                domains[action],
            ).to(native.dtype)
            native[action] = projected + time[action] + self.action_modality_embed
        return native, route, kinds, domains

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch: ForwardBatch,
        input_embeds=None,
        get_embedding=False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        del get_embedding
        if pp_proxy_tensors is not None:
            raise NotImplementedError("Cosmos3 native model currently supports PP=1")
        side = self._side_inputs(forward_batch)
        native = (
            self.model.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if self._diffusion_enabled and COSMOS_MEDIA_VALUES_KEY in side:
            native, route, kinds, domains = self._embed_generation(native, side)
            position_rows = side.get(COSMOS_FORWARD_POSITIONS_KEY)
            if isinstance(position_rows, torch.Tensor):
                positions = position_rows.reshape(-1, 3).transpose(0, 1).contiguous()
        else:
            route = torch.zeros(
                input_ids.numel(), dtype=torch.bool, device=input_ids.device
            )
            kinds = domains = None
        # The generator LLM actor is prefill-only.  SGLang overlap scheduling
        # performs one delayed placeholder decode after that prefill; it has no
        # semantic output and no extend-prefix metadata.  Avoid sending this
        # compatibility token through the Edge UND attention path, whose
        # full-attention implementation intentionally requires extend rows.
        if not self._diffusion_enabled and forward_batch.forward_mode.is_decode():
            return LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=native.new_zeros((int(forward_batch.batch_size), 1)),
            )
        hidden = self.model(input_ids, positions, forward_batch, route, native)
        if self._diffusion_enabled and kinds is not None:
            outputs = []
            output_row_ids = side.get(COSMOS_OUTPUT_ROW_IDS_KEY)
            if isinstance(output_row_ids, torch.Tensor):
                output_row_ids = output_row_ids.reshape(-1).to(
                    device=hidden.device, dtype=torch.long
                )
                if int(output_row_ids.numel()) != int(hidden.shape[0]):
                    raise ValueError("Cosmos3 output row ids do not align")
                row_count = int(output_row_ids.max().item()) + 1
                for row_index in range(row_count):
                    row = output_row_ids.eq(row_index)
                    video = row & kinds.eq(1)
                    action = row & kinds.eq(2)
                    if video.any():
                        outputs.append(self.proj_out(hidden[video]).reshape(-1))
                    if action.any():
                        outputs.append(
                            self.action_proj_out(
                                hidden[action], domains[action]
                            ).reshape(-1)
                        )
            else:
                video = kinds.eq(1)
                action = kinds.eq(2)
                if video.any():
                    outputs.append(self.proj_out(hidden[video]).reshape(-1))
                if action.any():
                    outputs.append(
                        self.action_proj_out(
                            hidden[action], domains[action]
                        ).reshape(-1)
                    )
            packed = torch.cat(outputs) if outputs else hidden.new_empty(0)
            return LogitsProcessorOutput(
                next_token_logits=None, hidden_states=packed.reshape(-1, 1)
            )
        # Cosmos is a diffusion backbone and has no language-model head. The
        # backend's zero-token prefill hook publishes the completion fence.
        return LogitsProcessorOutput(
            next_token_logits=None, hidden_states=hidden[-1:].reshape(-1, 1)
        )

    def sample(self, forward_batch, sample_func, logits_output):
        """Honor SGLang's one-placeholder-token prefill compatibility path.

        Compute Flow suppresses this placeholder from the public frame and
        history.  Cosmos has no language-model head, so calling the generic
        sampler with its intentionally empty logits would abort the scheduler.
        """
        if logits_output.next_token_logits is None:
            ids = torch.zeros(
                int(forward_batch.batch_size),
                dtype=torch.long,
                device=forward_batch.seq_lens.device,
            )
            return ids, {}
        sampled = sample_func(logits_output, forward_batch)
        ids = sampled[0] if isinstance(sampled, tuple) else sampled
        return ids, {}

    @staticmethod
    def _mapped_weight(name: str, *, is_edge: bool = False):
        if name == "embed_tokens.weight":
            return "model.embed_tokens.weight", None
        if name == "norm.weight":
            return "model.norm.weight", None
        if name == "norm_moe_gen.weight":
            return "model.norm_moe_gen.weight", None
        if name.startswith("layers."):
            name = "model." + name
        replacements = (
            ("self_attn.add_q_proj", "self_attn.qkv_proj_moe_gen", "q"),
            ("self_attn.add_k_proj", "self_attn.qkv_proj_moe_gen", "k"),
            ("self_attn.add_v_proj", "self_attn.qkv_proj_moe_gen", "v"),
            ("self_attn.to_q", "self_attn.qkv_proj", "q"),
            ("self_attn.to_k", "self_attn.qkv_proj", "k"),
            ("self_attn.to_v", "self_attn.qkv_proj", "v"),
            ("self_attn.to_add_out", "self_attn.o_proj_moe_gen", None),
            ("self_attn.to_out", "self_attn.o_proj", None),
            ("self_attn.norm_added_q", "self_attn.q_norm_moe_gen", None),
            ("self_attn.norm_added_k", "self_attn.k_norm_moe_gen", None),
            ("self_attn.norm_q", "self_attn.q_norm", None),
            ("self_attn.norm_k", "self_attn.k_norm", None),
            ("time_embedder.linear_1", "time_embedder.mlp.0", None),
            ("time_embedder.linear_2", "time_embedder.mlp.2", None),
            ("action_proj_in.fc.weight", "action_proj_in.fc", None),
            ("action_proj_in.bias.weight", "action_proj_in.bias", None),
            ("action_proj_out.fc.weight", "action_proj_out.fc", None),
            ("action_proj_out.bias.weight", "action_proj_out.bias", None),
        )
        if not is_edge:
            replacements = (
                ("mlp_moe_gen.gate_proj", "mlp_moe_gen.gate_up_proj", 0),
                ("mlp_moe_gen.up_proj", "mlp_moe_gen.gate_up_proj", 1),
                ("mlp.gate_proj", "mlp.gate_up_proj", 0),
                ("mlp.up_proj", "mlp.gate_up_proj", 1),
                *replacements,
            )
        for source, target, shard in replacements:
            if source in name:
                return name.replace(source, target), shard
        return name, None

    @staticmethod
    def _validate_missing_weights(
        missing: set[str], *, diffusion_enabled: bool
    ) -> set[str]:
        """Reject incomplete checkpoints whenever the GEN route is executable."""

        missing = set(missing)
        if missing and diffusion_enabled:
            raise RuntimeError(
                "Cosmos3 diffusion checkpoint is incomplete; missing="
                f"{sorted(missing)[:12]}"
            )
        return missing

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params = dict(self.named_parameters())
        loaded: Set[str] = set()
        for checkpoint_name, value in weights:
            if checkpoint_name.startswith(("audio_", "sound_")):
                continue
            name, shard = self._mapped_weight(checkpoint_name, is_edge=self.is_edge)
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and not self.start_layer <= layer_id < self.end_layer
            ):
                continue
            param = params.get(name)
            if param is None:
                continue
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, value) if shard is None else loader(param, value, shard)
            loaded.add(name)
        missing = set(params) - loaded
        missing = self._validate_missing_weights(
            missing, diffusion_enabled=self._diffusion_enabled
        )
        if missing:
            logger.warning(
                "Cosmos3 checkpoint left %d parameters unloaded; sample=%s",
                len(missing),
                sorted(missing)[:8],
            )
        return loaded


class Cosmos3ReasonerForCausalLM(MultimodalEmbeddingOverlayMixin, nn.Module):
    """AR Cosmos3 decoder consuming visual embeddings from ``join_input``."""

    fall_back_to_pt_during_load = False

    def __init__(self, config, quant_config=None, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = config
        self.pp_group = get_pp_group()
        if self.pp_group.world_size != 1:
            raise NotImplementedError("Cosmos3 Reasoner currently requires PP=1")
        hidden_act = str(getattr(config, "hidden_act", "silu"))
        self.is_edge = hidden_act == "relu2"
        config.attention_bias = False
        config.qk_norm_und = not self.is_edge
        config.qk_norm_gen = True
        config.force_fp32_rms_norm = False
        config.rms_norm_cast_before_weight = True
        config.continuous_mrope = False
        config.disable_generation_route = True
        # The reasoner actor has an ordinary causal KV cache and never enters
        # the generator route. Keep raw UND keys, matching the root AR model.
        config.edge_und_k_norm_for_gen = False
        self.model = DualRouteModel(config, quant_config, add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            use_attn_tp_group=get_global_server_args().enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)
        vision = getattr(config, "vision_config", None)
        indexes = getattr(vision, "deepstack_visual_indexes", ()) if vision else ()
        self.num_deepstack_embeddings = len(indexes or ())
        self.multimodal_pad_token_ids = tuple(
            int(value)
            for value in (
                getattr(config, "image_token_id", None),
                getattr(config, "video_token_id", None),
            )
            if value is not None
        )
        self._omni_model_config = config

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def _init_model_forward_input_buffers(self):
        specs = MultimodalEmbeddingOverlayMixin._init_model_forward_input_buffers(self)
        if self.num_deepstack_embeddings:
            specs["input_deepstack_embeds"] = (
                self.config.hidden_size * self.num_deepstack_embeddings,
                self.model.embed_tokens.weight.dtype,
            )
        specs["qwen3_vl_mrope_positions"] = (3, torch.int64)
        return specs

    @staticmethod
    def _request_omni_flow_info(req):
        raw = getattr(req, "input_extra_infos", None)
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        value = raw.get("omni_flow") if isinstance(raw, dict) else None
        return value if isinstance(value, dict) else {}

    def fill_input_buffer_decode(
        self,
        *,
        buffers,
        req,
        decode_offset,
        generation_step=None,
        history_offset,
        buffer_offset,
        length,
    ):
        del decode_offset, generation_step
        info = self._request_omni_flow_info(req)
        prefill_len = int(info.get("prefill_len", 0) or 0)
        base = info.get("qwen3_vl_mrope_decode_base")
        if isinstance(base, torch.Tensor):
            base = base.reshape(-1).tolist()
        if not isinstance(base, (list, tuple)) or len(base) != 3:
            raise RuntimeError("Cosmos3 Reasoner decode is missing its mRoPE base")
        generated_offset = int(history_offset) - prefill_len
        if generated_offset < 0:
            raise RuntimeError("Cosmos3 Reasoner decode precedes the prefill boundary")
        destination = buffers.get("qwen3_vl_mrope_positions")
        if not isinstance(destination, torch.Tensor):
            raise RuntimeError("Cosmos3 Reasoner decode has no mRoPE input buffer")
        steps = torch.arange(
            generated_offset,
            generated_offset + int(length),
            device=destination.device,
            dtype=torch.int64,
        ).reshape(-1, 1)
        base_tensor = torch.tensor(base, device=destination.device, dtype=torch.int64)
        destination[buffer_offset : buffer_offset + length].copy_(
            base_tensor.reshape(1, 3) + steps
        )
        for key in (HISTORY_INPUT_EMBS_KEY, "input_deepstack_embeds"):
            value = buffers.get(key)
            if isinstance(value, torch.Tensor):
                value[buffer_offset : buffer_offset + length].zero_()
        return {}

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch: ForwardBatch,
        input_embeds=None,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        del get_embedding
        if pp_proxy_tensors is not None:
            raise NotImplementedError("Cosmos3 Reasoner currently requires PP=1")
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        packed_mrope = inputs.get("qwen3_vl_mrope_positions")
        if isinstance(packed_mrope, torch.Tensor):
            positions = packed_mrope.transpose(0, 1).contiguous()
        safe_ids = input_ids.clamp(min=0, max=self.config.vocab_size - 1)
        cached = inputs.get(HISTORY_INPUT_EMBS_KEY)
        if input_embeds is None and cached is not None:
            native = self.model.embed_tokens(safe_ids)
            input_embeds = self.merge_request_cache_embeddings(native, forward_batch)
        route = torch.zeros(input_ids.numel(), dtype=torch.bool, device=input_ids.device)
        hidden = self.model(
            safe_ids,
            positions,
            forward_batch,
            route,
            input_embeds=input_embeds,
            input_deepstack_embeds=inputs.get("input_deepstack_embeds"),
        )
        return self.logits_processor(safe_ids, hidden, self.lm_head, forward_batch)

    def sample(self, forward_batch, sample_func, logits_output):
        sampled = sample_func(logits_output, forward_batch)
        output_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        outputs = {
            HISTORY_INPUT_EMBS_KEY: self.model.embed_tokens(output_ids),
            HISTORY_INPUT_HASH_IDS_KEY: output_ids,
        }
        packed = (getattr(forward_batch, "request_cache_input", {}) or {}).get(
            "qwen3_vl_mrope_positions"
        )
        if isinstance(packed, torch.Tensor):
            if forward_batch.forward_mode.is_decode():
                next_positions = packed[: output_ids.shape[0]] + 1
            else:
                starts = forward_batch.extend_start_loc.to(packed.device).long()
                lengths = forward_batch.extend_seq_lens.to(packed.device).long()
                next_positions = packed.index_select(0, starts + lengths - 1) + 1
            outputs["qwen3_vl_mrope_positions"] = next_positions
        if self.num_deepstack_embeddings:
            outputs["input_deepstack_embeds"] = torch.zeros(
                output_ids.shape[0],
                self.config.hidden_size * self.num_deepstack_embeddings,
                dtype=self.model.embed_tokens.weight.dtype,
                device=output_ids.device,
            )
        return output_ids, outputs

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params = dict(self.named_parameters())
        loaded: Set[str] = set()
        for checkpoint_name, value in weights:
            if checkpoint_name.startswith(("model.visual.", "model.projector.")):
                continue
            name, shard = Cosmos3ForCausalLM._mapped_weight(
                checkpoint_name, is_edge=self.is_edge
            )
            param = params.get(name)
            if param is None:
                continue
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, value) if shard is None else loader(param, value, shard)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(
                "Cosmos3 Reasoner checkpoint is incomplete; missing="
                f"{sorted(missing)[:12]}"
            )
        return loaded


def build_cosmos3_custom_mask(forward_batch, qo_indptr, bs, ctx):
    """Return O(E) route metadata; routed GEN tokens form one full block."""

    side = dict(getattr(forward_batch, "extra", {}) or {})
    side.update(getattr(forward_batch, "request_cache_input", {}) or {})
    route = side.get(COSMOS_ROUTE_MASK_KEY)
    required = bool(side.get("custom_mask_required", False))
    if route is None:
        if required:
            raise RuntimeError("Cosmos3 custom attention route mask is missing")
        return None, None
    route = route.reshape(-1).to(ctx.device, dtype=torch.bool)
    total_extend = int(qo_indptr[-1].item())
    if route.numel() != total_extend:
        raise RuntimeError("Cosmos3 route mask length does not match extend")
    from omni_flow.compute_flow.utils.sglang_custom_mask import (
        CompactAttentionMask,
    )

    return CompactAttentionMask(route_mask=route)


from omni_flow.compute_flow.utils.sglang_custom_mask import (
    register_sglang_custom_mask,
)

register_sglang_custom_mask("cosmos3_und_gen", build_cosmos3_custom_mask)


EntryClass = [Cosmos3ForCausalLM, Cosmos3ReasonerForCausalLM]

__all__ = [
    "COSMOS_DOMAIN_IDS_KEY",
    "COSMOS_FORWARD_POSITIONS_KEY",
    "COSMOS_MEDIA_KIND_KEY",
    "COSMOS_MEDIA_VALUES_KEY",
    "COSMOS_NOISY_MASK_KEY",
    "COSMOS_OUTPUT_ROW_IDS_KEY",
    "COSMOS_ROUTE_MASK_KEY",
    "COSMOS_TIMESTEPS_KEY",
    "Cosmos3ForCausalLM",
    "Cosmos3ReasonerForCausalLM",
    "DomainAwareLinear",
    "EntryClass",
    "build_cosmos3_custom_mask",
]
