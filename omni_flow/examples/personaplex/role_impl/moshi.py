"""Startup binding for the native Moshi frame policy and shared Rust generate.

Python owns model/schema initialization only; per-frame preparation, history
reads, alignment, text byte fallback and cancellation run in the native service.
"""
from __future__ import annotations
import json
import hashlib
from typing import Any, Dict
from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.request_schema import (
    native_dtype_name,
    parse_positive_int_param,
    register_request_cache_param,
)
from omni_flow.data_flow.client.protocol.sequence import sequence_io
from .conditioning import has_voice_assets, load_sentencepiece, voice_row_counts
from .protocol import AUDIO_CODES_KEY, CODEBOOKS, MODEL_CODES_KEY, USER_CODES_KEY


def _positive_config_int(value: Any, *, name: str) -> int:
    return parse_positive_int_param({name: value}, name, pop=False)


class PersonaPlexMoshiRole(SglangBackend):
    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs):
        # A duplex frame is externally visible only after its publication fence.
        config["output_after_completion"] = True
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        del model_hidden_size, model_dtype
        for name in (USER_CODES_KEY, MODEL_CODES_KEY):
            register_request_cache_param(
                request_cache_config,
                name,
                "int64",
                CODEBOOKS,
                is_input=True,
                is_output=True,
            )
        register_request_cache_param(
            request_cache_config,
            AUDIO_CODES_KEY,
            "int64",
            CODEBOOKS,
            is_output=True,
            is_server_output=True,
        )

    def _native_business_hook(self):
        from omni_personaplex_generate_native import business_service
        tokenizer = load_sentencepiece(str(self.server_args.model_path))
        # Freeze the actual loaded model once. Native encoding consumes the
        # complete protobuf, not the output piece-byte table below.
        tokenizer_model = tokenizer.serialized_model_proto()
        pieces = []
        for token_id in range(tokenizer.get_piece_size()):
            piece = str(tokenizer.id_to_piece(token_id))
            pieces.append(list(bytes([int(piece[3:5], 16)]) if tokenizer.is_byte(token_id)
                               else piece.replace("▁", " ").encode("utf-8")))
        resources = self.memory_manager._resources
        history = None
        model_path = str(self.server_args.model_path)
        voice_conditioning = has_voice_assets(model_path)
        voice_lengths = voice_row_counts(model_path) if voice_conditioning else {}
        return business_service(json.dumps(dict(
            model_path=model_path,
            tokenizer_sha256=hashlib.sha256(tokenizer_model).hexdigest(),
            voice_conditioning=voice_conditioning,
            voice_lengths=voice_lengths,
            held=self.config.get("session_hold", False),
            input_field=self.sequence_input_ids_key,
            hash_field=self.sequence_hash_ids_key,
            embedding_field=self.input_embs_key,
            embedding_width=self._engine_hidden_output_layout[1],
            embedding_dtype=native_dtype_name(self._engine_hidden_output_layout[0]),
            pieces=pieces)),
            resources.export_output_service(), history, tokenizer_model)


__all__ = ["AUDIO_CODES_KEY", "MODEL_CODES_KEY", "PersonaPlexMoshiRole", "USER_CODES_KEY"]
