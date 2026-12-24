"""Qwen3-Omni Thinker with external embeddings and Talker hidden capture."""

from __future__ import annotations

from typing import Any, Callable

import torch

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import DEEPSTACK_EMBEDS_KEY, deepstack_layer_keys
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    MROPE_DECODE_BASE_KEY,
    MROPE_POSITIONS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.thinker_inputs import ThinkerRequestInputs
from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
from sglang.srt.models.qwen3_vl_moe import Qwen3MoeLLMModel


class OmniQwen3OmniThinkerForCausalLM(
    ThinkerRequestInputs, Qwen3MoeForCausalLM
):
    """Text-only Thinker consuming dense external tower features."""

    def __init__(self, config: Any, *args, **kwargs) -> None:
        root_config = config
        thinker = getattr(root_config, "thinker_config", root_config)
        text_config = getattr(thinker, "text_config", thinker)
        super().__init__(
            text_config, *args, language_model_cls=Qwen3MoeLLMModel, **kwargs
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







    def prepare_prefill_graph_body_inputs(self, input_ids, positions, forward_batch):
        """Pure tensor layout conversion shared by eager and captured bodies."""
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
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

        names = deepstack_layer_keys(self.num_deepstack_embeddings)
        layers = [inputs.get(name) for name in names]
        if any(value is not None for value in layers):
            if any(value is None for value in layers):
                raise ValueError("deepstack input layers are incomplete")
            deepstack = torch.cat(layers, dim=-1)
        else:
            deepstack = None
        deepstack = self.select_token_features(deepstack, input_ids, (
            getattr(self.thinker_config, "image_token_id", None),
            getattr(self.thinker_config, "video_token_id", None),
        ))
        return {"positions": positions, "input_deepstack_embeds": deepstack}

    def forward(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        forward_batch = kwargs.get(
            "forward_batch", args[2] if len(args) > 2 else None
        )
        pp_proxy_tensors = kwargs.get("pp_proxy_tensors")
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        self._validate_forward_inputs(input_ids, inputs)
        safe_ids = input_ids.clamp(min=0, max=int(self.config.vocab_size) - 1)
        cached = inputs.get(SEQUENCE_INPUT_EMBS_KEY, kwargs.get("input_embeds"))
        native = self.model.embed_tokens(safe_ids)
        input_embeds = (
            native
            if cached is None
            else self.merge_request_cache_embeddings(native, forward_batch)
        )
        body_inputs = self.prepare_prefill_graph_body_inputs(input_ids, positions, forward_batch)
        deepstack = body_inputs["input_deepstack_embeds"]
        if deepstack is None:
            deepstack = self.select_token_features(kwargs.get("input_deepstack_embeds"), input_ids, (
                getattr(self.thinker_config, "image_token_id", None),
                getattr(self.thinker_config, "video_token_id", None),
            ))
        positions = body_inputs["positions"]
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




# SGLang's external registry scans package *modules* with pkgutil; it does not
# inspect the package-level EntryClass from modeling/__init__.py.
EntryClass = [OmniQwen3OmniThinkerForCausalLM]

__all__ = ["EntryClass", "OmniQwen3OmniThinkerForCausalLM"]
