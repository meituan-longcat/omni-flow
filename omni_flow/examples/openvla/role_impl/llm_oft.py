"""OpenVLA-OFT feature extraction on Compute Flow's SGLang backend."""

from __future__ import annotations




import copy
import os
from pathlib import Path
from typing import Any


from omni_flow.compute_flow.llm.llm_backend import (
    SglangBackend,
    register_request_cache_param,
)
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
from .sentencepiece_tokenizer import LlamaSentencePieceTokenizer
from omni_flow.examples.openvla.checkpoint_oft import load_openvla_oft_checkpoint

from .sglang_model_oft import (
    ATTENTION_BLOCK_IDS_KEY,
    PROPRIO_MASK_KEY,
    PROPRIO_ROWS_KEY,
    ZERO_TOKEN_MASK_KEY,
)


ACTION_DIM = 7
CHUNK_SIZE = 8
ACTION_FEATURE_TOKENS = ACTION_DIM * CHUNK_SIZE
PROPRIO_DIM = 8
ACTION_TOKEN_MASK_KEY = "openvla_action_token_mask"



class OpenVLAOFTLlmBackend(SglangBackend):
    """Run one bidirectional VLM forward and publish 56 OFT feature rows."""

    flatten_inputs = True

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        local_config = copy.deepcopy(config or {})
        local_config["output_after_completion"] = True
        local_config.setdefault("scheduler_options", {})["return_hidden_states"] = "all"
        params = local_config.setdefault("backend_params", {})
        model_path = str(
            params.get("model_path") or os.environ.get("OMNI_FLOW_MODEL_ROOT") or ""
        )
        self.checkpoint = load_openvla_oft_checkpoint(model_path)
        os.environ["OMNI_FLOW_OPENVLA_OFT_PROPRIO_PROJECTOR"] = str(
            self.checkpoint.proprio_projector_path
        )
        self._assets_path = Path(
            params.pop("assets_path", None)
            or os.environ.get("OMNI_FLOW_OPENVLA_ASSETS")
            or ""
        ).expanduser().resolve()
        if not (self._assets_path / "tokenizer.model").is_file():
            raise FileNotFoundError(
                f"OpenVLA tokenizer.model is missing: {self._assets_path}"
            )
        super().__init__(name=name, graph_path=graph_path, config=local_config, **kwargs)
        self.tokenizer = LlamaSentencePieceTokenizer(
            self._assets_path / "tokenizer.model", pad_token_id=32000
        )

    def _validate_server_args(self) -> None:
        if int(getattr(self.server_args, "tp_size", 1) or 1) != 1:
            raise ValueError("OpenVLA-OFT SGLang model currently supports tp_size=1")
        if not bool(getattr(self.server_args, "enable_return_hidden_states", False)):
            raise ValueError("OpenVLA-OFT requires enable_return_hidden_states=true")
        if not bool(getattr(self.server_args, "disable_radix_cache", False)):
            raise ValueError(
                "OpenVLA-OFT must disable native radix reuse because image/proprio "
                "content is overlaid onto identical placeholder token IDs"
            )

    def _configure_request_cache_config(
        self,
        request_cache_config: dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        for name, dtype, dim in (
            (SEQUENCE_INPUT_EMBS_KEY, model_dtype, model_hidden_size),
            (ZERO_TOKEN_MASK_KEY, "bool", 1),
            (PROPRIO_ROWS_KEY, "float32", PROPRIO_DIM),
            (PROPRIO_MASK_KEY, "bool", 1),
            (ATTENTION_BLOCK_IDS_KEY, "int64", 1),
        ):
            register_request_cache_param(
                request_cache_config, name, dtype, dim, is_input=True
            )


    def _native_oft_services(self):
        if not hasattr(self, "_oft_services"):
            from omni_openvla_input_native import services
            self._oft_services = services(self.memory_manager._resources.export_output_service())
        return self._oft_services

    def _native_prompt_hook(self):
        return dict(
            controls=["action_token_mask", "normalized_proprio", "proprio_hash_id",
                      "modality_offset", "modality_source_length"],
            prompt_tail_fields=[],
            output_fields=[ZERO_TOKEN_MASK_KEY, PROPRIO_ROWS_KEY,
                           PROPRIO_MASK_KEY, ATTENTION_BLOCK_IDS_KEY],
            metadata_fields=["oft_action_start", "oft_prompt_len"],
            input_context=["joined_ranges", ZERO_TOKEN_MASK_KEY],
            hash_updates=True, prefix_limit=True, request_context=True,
        ), self._native_oft_services()[0]

    def _native_business_hook(self):
        return self._native_oft_services()[1]


__all__ = ["OpenVLAOFTLlmBackend"]
