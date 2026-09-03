"""Qwen3-Omni Thinker with external embeddings and Talker hidden capture."""

from __future__ import annotations

from typing import Any, Callable

import torch

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.encoders import DEEPSTACK_EMBEDS_KEY
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    MROPE_DECODE_BASE_KEY,
    MROPE_POSITIONS_KEY,
)
from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
from sglang.srt.models.qwen3_vl_moe import Qwen3MoeLLMModel
from sglang.srt.utils import add_prefix


class OmniQwen3OmniThinkerForCausalLM(
    MultimodalEmbeddingOverlayMixin, Qwen3MoeForCausalLM
):
    """Text-only Thinker consuming dense external tower features."""

    def __init__(self, config: Any, *args, **kwargs) -> None:
        root_config = config
        thinker = getattr(root_config, "thinker_config", root_config)
        text_config = getattr(thinker, "text_config", thinker)
        super().__init__(text_config, *args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        # Qwen3MoeLLMModel is still a pure-text Qwen3 MoE.  Its only addition
        # is accepting already-computed deepstack rows from the graph-owned
        # vision tower.
        self.model = Qwen3MoeLLMModel(
            config=text_config,
            quant_config=self.quant_config,
            prefix=add_prefix("model", prefix),
        )
        self.thinker_config = thinker
        self.config = text_config

        talker = getattr(root_config, "talker_config", None)
        accept_layer = int(getattr(talker, "accept_hidden_layer", 24))
        self.model.layers_to_capture = [accept_layer]
        self.multimodal_pad_token_ids = tuple(
            int(value)
            for value in (
                getattr(self.thinker_config, "image_token_id", None),
                getattr(self.thinker_config, "video_token_id", None),
                getattr(self.thinker_config, "audio_token_id", None),
            )
            if value is not None
        )
        self._omni_model_config = self.thinker_config
        vision = getattr(self.thinker_config, "vision_config", None)
        self.num_deepstack_embeddings = len(
            getattr(vision, "deepstack_visual_indexes", None) or []
        )

    def load_weights(self, weights) -> None:
        """Map the composite checkpoint namespace onto the pure-text model."""

        def text_weights():
            for name, value in weights:
                if not name.startswith("thinker."):
                    continue
                name = name[len("thinker.") :]
                if name.startswith(("visual.", "audio_tower.")):
                    continue
                yield name, value

        super().load_weights(text_weights())

    def _init_model_forward_input_buffers(self):
        specs = {MULTIMODAL_FILL_MASK_KEY: (1, torch.bool)}
        if self.num_deepstack_embeddings:
            specs[DEEPSTACK_EMBEDS_KEY] = (
                int(self.config.hidden_size) * self.num_deepstack_embeddings,
                self.model.embed_tokens.weight.dtype,
            )
        specs[MROPE_POSITIONS_KEY] = (3, torch.int64)
        return specs

    @staticmethod
    def _request_omni_flow_info(req) -> dict[str, Any]:
        raw = getattr(req, "input_extra_infos", None)
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        if not isinstance(raw, dict):
            return {}
        value = raw.get("omni_flow")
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
        raw_base = info.get(MROPE_DECODE_BASE_KEY)
        if isinstance(raw_base, torch.Tensor):
            raw_base = raw_base.reshape(-1).tolist()
        if not isinstance(raw_base, (list, tuple)) or len(raw_base) != 3:
            raise RuntimeError("Qwen3-Omni decode requires a three-axis mRoPE base")
        generated_offset = int(history_offset) - prefill_len
        if generated_offset < 0:
            raise RuntimeError("Qwen3-Omni decode history precedes the prefill")
        destination = buffers[MROPE_POSITIONS_KEY]
        base = torch.tensor(raw_base, device=destination.device, dtype=torch.int64)
        steps = torch.arange(
            generated_offset,
            generated_offset + int(length),
            device=destination.device,
            dtype=torch.int64,
        ).view(-1, 1)
        destination[buffer_offset : buffer_offset + length].copy_(
            base.view(1, 3) + steps
        )
        for key in (HISTORY_INPUT_EMBS_KEY, DEEPSTACK_EMBEDS_KEY):
            value = buffers.get(key)
            if isinstance(value, torch.Tensor):
                value[buffer_offset : buffer_offset + length].zero_()
        return {}

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        del model_runner
        for value in (
            getattr(forward_batch, "request_cache_input", {}) or {}
        ).values():
            if isinstance(value, torch.Tensor):
                value.zero_()

    @staticmethod
    def _positions_for_sample(forward_batch, positions: torch.Tensor) -> torch.Tensor:
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise RuntimeError(
                f"expected packed [tokens,3] Qwen3-Omni mRoPE, got {positions.shape}"
            )
        if forward_batch.forward_mode.is_decode():
            batch_size = int(forward_batch.batch_size)
            if positions.shape[0] < batch_size:
                raise RuntimeError("Qwen3-Omni decode mRoPE is shorter than the batch")
            return positions[:batch_size] + 1
        starts = forward_batch.extend_start_loc.to(positions.device, torch.long)
        lengths = forward_batch.extend_seq_lens.to(positions.device, torch.long)
        return positions.index_select(0, starts + lengths - 1) + 1

    def _validate_forward_inputs(self, input_ids, inputs) -> None:
        token_count = int(input_ids.shape[0])
        expected = {
            HISTORY_INPUT_EMBS_KEY: (token_count, int(self.config.hidden_size)),
            MULTIMODAL_FILL_MASK_KEY: (token_count, 1),
            MROPE_POSITIONS_KEY: (token_count, 3),
        }
        if self.num_deepstack_embeddings:
            expected[DEEPSTACK_EMBEDS_KEY] = (
                token_count,
                int(self.config.hidden_size) * self.num_deepstack_embeddings,
            )
        for key, shape in expected.items():
            value = inputs.get(key)
            if value is not None and tuple(value.shape) != shape:
                raise RuntimeError(
                    f"Qwen3-Omni request field {key!r} has shape "
                    f"{tuple(value.shape)}, expected {shape}"
                )

    def forward(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        forward_batch = kwargs.get(
            "forward_batch", args[2] if len(args) > 2 else None
        )
        pp_proxy_tensors = kwargs.get("pp_proxy_tensors")
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        self._validate_forward_inputs(input_ids, inputs)
        packed_mrope = inputs.get(MROPE_POSITIONS_KEY)
        if packed_mrope is not None:
            if packed_mrope.ndim != 2 or packed_mrope.shape[1] != 3:
                raise RuntimeError(
                    "Qwen3-Omni packed mRoPE must have shape [tokens,3], got "
                    f"{tuple(packed_mrope.shape)}"
                )
            positions = packed_mrope.transpose(0, 1).contiguous()
        elif forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions

        safe_ids = input_ids.clamp(min=0, max=int(self.config.vocab_size) - 1)
        cached = inputs.get(HISTORY_INPUT_EMBS_KEY, kwargs.get("input_embeds"))
        native = self.model.embed_tokens(safe_ids)
        input_embeds = (
            native
            if cached is None
            else self.merge_request_cache_embeddings(native, forward_batch)
        )
        deepstack = inputs.get(
            DEEPSTACK_EMBEDS_KEY, kwargs.get("input_deepstack_embeds")
        )
        hidden_states = self.model(
            input_ids=safe_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            input_deepstack_embeds=deepstack,
        )
        auxiliary = None
        if isinstance(hidden_states, tuple):
            hidden_states, auxiliary = hidden_states
        return self.logits_processor(
            safe_ids,
            hidden_states,
            self.lm_head,
            forward_batch,
            auxiliary,
        )

    def embedding_lookup(self, input_ids_list, device, kwargs):
        del kwargs
        ids = [int(token) for row in input_ids_list for token in row]
        return self.model.embed_tokens(
            torch.tensor(ids, dtype=torch.long, device=device)
        )

    def sample(self, forward_batch, sample_func: Callable, text_logits_output):
        sampled = sample_func(text_logits_output, forward_batch)
        output_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        outputs = {
            HISTORY_INPUT_EMBS_KEY: self.model.embed_tokens(output_ids),
            HISTORY_INPUT_HASH_IDS_KEY: output_ids,
        }
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        packed = inputs.get(MROPE_POSITIONS_KEY)
        if packed is None:
            raise RuntimeError("Qwen3-Omni sample is missing packed mRoPE positions")
        next_mrope = self._positions_for_sample(forward_batch, packed)
        if next_mrope.shape[0] != output_ids.shape[0]:
            raise RuntimeError(
                "Qwen3-Omni sampled-token/mRoPE batch mismatch: "
                f"{output_ids.shape[0]} != {next_mrope.shape[0]}"
            )
        outputs[MROPE_POSITIONS_KEY] = next_mrope
        if self.num_deepstack_embeddings:
            outputs[DEEPSTACK_EMBEDS_KEY] = torch.zeros(
                output_ids.shape[0],
                int(self.config.hidden_size) * self.num_deepstack_embeddings,
                dtype=self.model.embed_tokens.weight.dtype,
                device=output_ids.device,
            )
        return output_ids, outputs


# SGLang's external registry scans package *modules* with pkgutil; it does not
# inspect the package-level EntryClass from modeling/__init__.py.
EntryClass = [OmniQwen3OmniThinkerForCausalLM]

__all__ = ["EntryClass", "OmniQwen3OmniThinkerForCausalLM"]
