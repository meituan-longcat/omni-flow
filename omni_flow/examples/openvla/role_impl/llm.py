"""Vanilla OpenVLA on Compute Flow's native SGLang backend."""

from __future__ import annotations


import copy
import json
import os
from pathlib import Path
from typing import Any


from omni_flow.compute_flow.llm.llm_backend import (
    SglangBackend,
    register_request_cache_param,
)
from omni_flow.compute_flow.llm.vla.checkpoint import load_json_object
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
from .sentencepiece_tokenizer import LlamaSentencePieceTokenizer


class OpenVLALlmBackend(SglangBackend):
    """Join vision rows and run the seven-token action decode in SGLang."""

    flatten_inputs = True

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        local_config = copy.deepcopy(config or {})
        local_config["output_after_completion"] = True
        params = local_config.setdefault("backend_params", {})
        self._assets_path = Path(
            params.pop("assets_path", None)
            or os.environ.get("OMNI_FLOW_OPENVLA_ASSETS")
            or params.get("model_path")
            or os.environ.get("OMNI_FLOW_MODEL_ROOT")
            or ""
        ).expanduser().resolve()
        if not (self._assets_path / "tokenizer.model").is_file():
            raise FileNotFoundError(
                f"OpenVLA tokenizer.model is missing: {self._assets_path}"
            )
        super().__init__(name=name, graph_path=graph_path, config=local_config, **kwargs)
        model_root = Path(self.server_args.model_path).expanduser().resolve()
        self.checkpoint_config = load_json_object(model_root / "config.json")
        self.tokenizer = LlamaSentencePieceTokenizer(
            self._assets_path / "tokenizer.model",
            pad_token_id=int(self.checkpoint_config.get("pad_token_id", 32000)),
        )

    def _validate_server_args(self) -> None:
        if int(getattr(self.server_args, "tp_size", 1) or 1) != 1:
            raise ValueError("OpenVLA SGLang model currently supports tp_size=1")

    def _configure_request_cache_config(
        self,
        request_cache_config: dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        register_request_cache_param(
            request_cache_config,
            SEQUENCE_INPUT_EMBS_KEY,
            model_dtype,
            model_hidden_size,
            is_input=True,
        )

    def _native_business_hook(self):
        from omni_flow_data_flow_v2_native import NativeGenerateAdmission
        return NativeGenerateAdmission.token_result_service(json.dumps(dict(
            output="token_ids", metadata_output="generation_metadata",
            count_metadata="autoregressive_tokens", metadata={"generator": "sglang-greedy"},
        )), self.memory_manager._resources.export_output_service())


__all__ = ["OpenVLALlmBackend"]
