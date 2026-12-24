"""SmolVLA prefix role implemented by Compute Flow's SGLang backend."""

from __future__ import annotations


import copy
import os
from typing import Any


from omni_flow.compute_flow.llm.llm_backend import (
    SglangBackend,
    register_request_cache_param,
)
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
from omni_flow.examples.smolvla.role_impl.gpt2_tokenizer import GPT2BPETokenizer
from omni_flow.examples.smolvla.checkpoint import load_smolvla_checkpoint

from .sglang_model import (
    ATTENTION_BLOCK_IDS_KEY,
    PREFIX_PAD_MASK_KEY,
    STATE_MASK_KEY,
    STATE_ROWS_KEY,
)


class SmolVLALlmBackend(SglangBackend):
    """Join multimodal observations, then publish native paged prefix KV."""

    flatten_inputs = True

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        local_config = copy.deepcopy(config or {})
        params = local_config.setdefault("backend_params", {})
        self._assets_path = str(
            params.pop("vlm_model_path", None)
            or os.environ.get("OMNI_FLOW_SMOLVLM_ROOT")
            or ""
        )
        if not self._assets_path:
            raise ValueError("SmolVLA requires vlm_model_path/OMNI_FLOW_SMOLVLM_ROOT")
        local_config.update(
            completion_page_ids_output_field="prefix_page_ids",
            completion_metadata_output_fields={"/omni_flow/prefix_valid_mask": "prefix_valid_mask"},
            completion_input_exports={name: {"sources": [name]} for name in
                                      ("decode_context", "action_seed", "diffusion_params")},
        )
        super().__init__(name=name, graph_path=graph_path, config=local_config, **kwargs)
        self.checkpoint = load_smolvla_checkpoint(self.server_args.model_path)
        self.tokenizer = GPT2BPETokenizer(self._assets_path, pad_token_id=2)

    def _validate_server_args(self) -> None:
        tp_size = int(getattr(self.server_args, "tp_size", 1) or 1)
        if tp_size not in {1, 2}:
            raise ValueError("SmolVLA SGLang model supports tp_size=1 or tp_size=2")

    def _configure_request_cache_config(
        self,
        request_cache_config: dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        for name, dtype, dim in (
            (SEQUENCE_INPUT_EMBS_KEY, model_dtype, model_hidden_size),
            (STATE_ROWS_KEY, "float32", 32),
            (STATE_MASK_KEY, "bool", 1),
            (ATTENTION_BLOCK_IDS_KEY, "int64", 1),
            (PREFIX_PAD_MASK_KEY, "bool", 1),
        ):
            register_request_cache_param(
                request_cache_config, name, dtype, dim, is_input=True
            )


    def _native_prompt_hook(self):
        from omni_smolvla_input_native import prompt_service
        return dict(
            controls=["normalized_state", "language_attention_mask", "state_hash_id"],
            prompt_tail_fields=[],
            output_fields=[STATE_ROWS_KEY, STATE_MASK_KEY, ATTENTION_BLOCK_IDS_KEY, PREFIX_PAD_MASK_KEY],
            metadata_fields=["prefix_valid_mask"],
            input_context=["joined_ranges", PREFIX_PAD_MASK_KEY],
            hash_updates=True, prefix_limit=True,
        ), prompt_service()


__all__ = ["SmolVLALlmBackend"]
