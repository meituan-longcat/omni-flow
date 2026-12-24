"""TTS specialization of OmniFlow's native SGLang backend."""

from __future__ import annotations


import json
from copy import deepcopy
from typing import Any, Dict, Mapping, Tuple

from omni_flow.compute_flow.llm.llm_backend import (
    SglangBackend,
    parse_request_cache_layout_declarations,
)

from .request import parse_tts_request
from .types import TtsRequest


class TtsSglangBackend(SglangBackend):
    """Use ``SglangBackend`` for TTS batching, KV, CUDA graph and streaming.

    Native Rust ``entry.parse_request`` produces the prompt tokens directly,
    and model prefill composes text/codec/conditioning embeddings in-place on
    GPU without an external ``embedding_lookup`` RPC.  ``model.sample`` returns
    both codec codes and the feedback embedding for the next AR step.
    """

    def normalize_request(self, raw: Any) -> TtsRequest:
        return parse_tts_request(raw, model_family=self.model_family)

    @staticmethod
    def _raw_request(values):
        return values.get("tts_request", values.get("input_request", values.get("request_spec")))

    model_family: str
    audio_code_width: int
    stream_audio_codes: bool = False
    codec_chunk_frames: int = 25
    align_initial_codec_chunk_to_grid: bool = False
    # Text-only/VoiceDesign requests still need a fixed-width zero staging
    # tensor; the model-side mask keeps normal rows on native token lookup.
    _always_dense_join_emb = True

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        self.configure_runtime()
        params = config["backend_params"]
        declared_request_cache_config = params.get("request_cache_config")
        if not isinstance(declared_request_cache_config, Mapping):
            raise ValueError(
                "TTS backend_params.request_cache_config must be an explicitly "
                "declared, self-contained mapping"
            )
        # Generic history binding runs before the model hook and normalizes its
        # runtime schema. Validate against this untouched authoring snapshot so
        # that framework injection cannot hide a partial YAML declaration.
        self._authored_tts_request_cache_config = deepcopy(
            dict(declared_request_cache_config)
        )
        configured_family = (
            str(params.pop("model_family", self.model_family))
            .replace("-", "_")
            .lower()
        )
        if configured_family not in self.family_aliases():
            raise ValueError(
                f"{type(self).__name__} does not support "
                f"model_family={configured_family!r}"
            )
        self.default_max_new_tokens = int(params.pop("default_max_new_tokens", 2048))
        self.codec_chunk_frames = int(
            params.pop("codec_chunk_frames", self.codec_chunk_frames)
        )
        self.initial_codec_chunk_frames = int(
            params.pop("initial_codec_chunk_frames", 0)
        )
        self.align_initial_codec_chunk_to_grid = bool(
            params.pop("align_initial_codec_chunk_to_grid", False)
        )
        if self.stream_audio_codes and self.codec_chunk_frames <= 0:
            raise ValueError("codec_chunk_frames must be > 0 for streaming TTS")
        if self.initial_codec_chunk_frames < 0:
            raise ValueError("initial_codec_chunk_frames must be >= 0")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def configure_runtime(self) -> None:
        """Hook for model-local config registration before SGLang starts."""

    def family_aliases(self) -> set[str]:
        return {self.model_family}


    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        """Validate the complete TTS schema authored in backend YAML.

        This hook deliberately does not register or append fields: doing so
        would make a dangling/partial YAML declaration appear valid only after
        framework history injection.
        """

        authored = getattr(
            self, "_authored_tts_request_cache_config", request_cache_config
        )
        required_sections = (
            "request_cache_name_dtype_dim",
            "request_cache_input_names",
            "request_cache_output_names",
            "request_cache_server_output_names",
        )
        missing_sections = [name for name in required_sections if name not in authored]
        if missing_sections:
            raise ValueError(
                "TTS request_cache_config must be self-contained; missing "
                f"sections: {missing_sections}"
            )

        layout = parse_request_cache_layout_declarations(
            authored["request_cache_name_dtype_dim"]
        )
        expected_layout = {
            self.sequence_input_ids_key: ("int32", 1),
            self.sequence_hash_ids_key: ("int32", 1),
            self.input_embs_key: (
                str(model_dtype).lower().removeprefix("torch."),
                int(model_hidden_size),
            ),
            "audio_codes": ("int64", int(self.audio_code_width)),
        }
        invalid_layout = {
            name: {"expected": expected, "actual": layout.get(name)}
            for name, expected in expected_layout.items()
            if layout.get(name) != expected
        }
        if invalid_layout:
            raise ValueError(
                "TTS request_cache_name_dtype_dim is incomplete or mismatched: "
                f"{invalid_layout}"
            )

        expected_members = {
            "request_cache_input_names": {
                self.sequence_input_ids_key,
                self.input_embs_key,
            },
            "request_cache_output_names": {
                self.sequence_input_ids_key,
                self.sequence_hash_ids_key,
                self.input_embs_key,
                "audio_codes",
            },
            "request_cache_server_output_names": {"audio_codes"},
        }
        for section_name, required_names in expected_members.items():
            values = authored[section_name]
            if not isinstance(values, (list, tuple)):
                raise ValueError(f"TTS {section_name} must be a list or tuple")
            missing_names = required_names.difference(values)
            if missing_names:
                raise ValueError(
                    f"TTS {section_name} is missing fields: "
                    f"{sorted(missing_names)}"
                )


    def _native_business_hook(self):
        from omni_flow_data_flow_v2_native import NativeGenerateAdmission
        return NativeGenerateAdmission.codec_service(json.dumps(dict(
            model_family=self.model_family, width=self.audio_code_width,
            streaming=self.stream_audio_codes, chunk=self.codec_chunk_frames,
            initial=self.initial_codec_chunk_frames,
            align_initial=self.align_initial_codec_chunk_to_grid,
            stream_interval=int(self.server_args.stream_interval),
        )), self.memory_manager._resources.export_output_service())
