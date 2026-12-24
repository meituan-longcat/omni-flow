"""Qwen3-Omni Talker on the shared TTS/SGLang paged-KV backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping


import torch

from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.compute_flow.llm.request_schema import (
    parse_positive_int_param,
    register_sglang_model_package,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_CODEC_TOKEN_IDS_KEY,
    TALKER_INPUT_FEEDBACK,
    TALKER_INPUT_HIDDEN,
    TALKER_INPUT_MODE_KEY,
    TALKER_INPUT_TEXT,
    TALKER_INPUT_TEXT_CODEC,
    TALKER_MROPE_DECODE_BASE_KEY,
    TALKER_MROPE_POSITIONS_KEY,
    TALKER_THINKER_HIDDEN_KEY,
    TALKER_THINKER_HIDDEN_RAW_KEY,
    TALKER_HIDDEN_ROW_IDX_KEY,
    TALKER_THINKER_TOKEN_IDS_KEY,
)


_MODEL_PACKAGE = "omni_flow.examples.qwen3_omni.role_impl.modeling"
_MODEL_ARCH = "OmniQwen3OmniTalkerForCausalLM"
register_sglang_model_package(_MODEL_PACKAGE, arch=_MODEL_ARCH)



BRIDGE_FIELDS = (
    "talker_prompt_ids",
    "talker_prompt_hidden_states",
    "talker_prompt_mrope_positions",
    "talker_prompt_content",
    "talker_prompt_start_len",
    "talker_history",
    "talker_input_ids",
    "bridge_sequence_no",
    "bridge_is_final",
    "bridge_generation_id",
    "talker_max_new_tokens",
    "talker_sampling_params",
    "talker_input_extra_infos",
)


def scalar(value: Any, *, name: str) -> Any:
    """Unwrap graph singleton/list/tensor scalar representations."""

    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar, got shape {tuple(value.shape)}")
        value = value.item()
    return value


def parse_json_mapping(value: Any, *, name: str) -> dict[str, Any]:
    value = scalar(value, name=name)
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping or JSON object")
    return dict(value)


def _rows(value: Any, *, name: str) -> int:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim == 0:
        raise ValueError(f"{name} must have a row dimension")
    return int(value.shape[0])


def _matrix_rows(value: Any, *, name: str) -> int:
    rows = _rows(value, name=name)
    if value.ndim != 2:
        raise ValueError(f"{name} must have shape [rows,hidden]")
    return rows


def normalize_bridge_frame(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one explicit bridge frame.

    The wire carries only request-varying tensors. Talker reconstructs normal
    text embeddings and fixed TTS special rows from its local model weights.
    Final frames may carry an empty token delta.
    """

    missing = [name for name in BRIDGE_FIELDS if name not in values]
    if missing:
        raise ValueError(f"Thinker bridge frame is missing fields: {missing}")

    sequence_no = int(scalar(values["bridge_sequence_no"], name="bridge_sequence_no"))
    if sequence_no < 0:
        raise ValueError("bridge_sequence_no must be >= 0")
    generation_id = str(
        scalar(values["bridge_generation_id"], name="bridge_generation_id")
    ).strip()
    if not generation_id:
        raise ValueError("bridge_generation_id cannot be empty")
    is_final = bool(scalar(values["bridge_is_final"], name="bridge_is_final"))
    phase = "final" if is_final else ("init" if sequence_no == 0 else "delta")

    input_ids = values["talker_input_ids"]
    if is_final and input_ids is None:
        row_count = 0
    else:
        row_count = _rows(input_ids, name="talker_input_ids")

    prompt_ids = values["talker_prompt_ids"]
    prompt_hidden_states = values["talker_prompt_hidden_states"]
    prompt_mrope = values["talker_prompt_mrope_positions"]
    if sequence_no == 0:
        if not isinstance(prompt_ids, torch.Tensor) or prompt_ids.numel() == 0:
            raise ValueError("bridge init requires non-empty talker_prompt_ids")
        prompt_rows = int(prompt_ids.numel())
        if (
            _matrix_rows(prompt_hidden_states, name="talker_prompt_hidden_states")
            != prompt_rows
        ):
            raise ValueError("talker_prompt_hidden_states rows do not match prompt IDs")
        if (
            not isinstance(prompt_mrope, torch.Tensor)
            or tuple(prompt_mrope.shape) != (prompt_rows, 3)
        ):
            raise ValueError("talker_prompt_mrope_positions must have shape [prompt,3]")
    elif any(value is not None for value in (prompt_ids, prompt_hidden_states, prompt_mrope,
            values["talker_prompt_content"], values["talker_history"], values["talker_prompt_start_len"])):
        raise ValueError("bridge delta/final frames must not repeat prompt tensors")
    return {
        **{name: values[name] for name in BRIDGE_FIELDS},
        "bridge_phase": phase,
        "bridge_sequence_no": sequence_no,
        "bridge_is_final": is_final,
        "bridge_generation_id": generation_id,
        "talker_max_new_tokens": int(
            scalar(values["talker_max_new_tokens"], name="talker_max_new_tokens")
        ),
        "talker_sampling_params": parse_json_mapping(
            values["talker_sampling_params"], name="talker_sampling_params"
        ),
        "talker_input_extra_infos": parse_json_mapping(
            values["talker_input_extra_infos"], name="talker_input_extra_infos"
        ),
        "talker_prompt_content": parse_json_mapping(values["talker_prompt_content"], name="talker_prompt_content") if sequence_no == 0 else None,
        "talker_history": parse_json_mapping(values["talker_history"], name="talker_history") if sequence_no == 0 else None,
        "talker_prompt_start_len": int(scalar(values["talker_prompt_start_len"], name="talker_prompt_start_len")) if sequence_no == 0 else None,
        "bridge_row_count": row_count,
    }


class Qwen3OmniTalkerRole(TtsSglangBackend):
    """Project Thinker bridge rows and generate codec frames with paged KV."""

    model_family = "qwen3_omni"
    audio_code_width = 16
    stream_audio_codes = True

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        params = config["backend_params"]
        authored_layout = {
            str(item).split(",", 1)[0]: str(item)
            for item in dict(params.get("request_cache_config") or {}).get(
                "request_cache_name_dtype_dim", ()
            )
        }
        hidden_declaration = authored_layout.get(TALKER_THINKER_HIDDEN_KEY, "")
        hidden_parts = hidden_declaration.split(",")
        if len(hidden_parts) != 3 or not hidden_parts[2].isdigit():
            raise ValueError(
                "Qwen3-Omni Talker request_cache_config must explicitly "
                f"declare {TALKER_THINKER_HIDDEN_KEY},bfloat16,<hidden_size>"
            )
        self._thinker_hidden_size = int(hidden_parts[2])
        self._incremental_text_enabled = bool(
            params.pop("incremental_text_enabled", True)
        )
        # The first Thinker text row is part of Talker prefill. At least
        # one following row must be queued for prefill's sampled codec
        # token to build valid decode feedback before scheduler pausing.
        self._incremental_text_start_tokens = parse_positive_int_param(
            params, "incremental_text_start_tokens", 8, minimum=1
        )
        raw_ramp = params.pop("codec_chunk_ramp", None)
        if raw_ramp is None:
            self._codec_chunk_ramp: list[int] = []
        else:
            if isinstance(raw_ramp, str):
                raw_ramp = [int(x.strip()) for x in raw_ramp.split(",") if x.strip()]
            self._codec_chunk_ramp = [int(x) for x in raw_ramp]
            if any(x <= 0 for x in self._codec_chunk_ramp):
                raise ValueError("codec_chunk_ramp entries must be positive integers")
        params.setdefault(
            "decrypted_config_file",
            str(Path(__file__).with_name("talker_text_config.json")),
        )
        model_path = params["model_path"]
        # SGLang intentionally sees the pure Talker text config above so its
        # KV geometry is 2 heads x 128.  Role-level prompt constants still
        # come from the original composite checkpoint config.
        # Import lazily: roles are resolved concurrently by the launcher and
        # a module-level Transformers import can observe another thread's
        # partially initialized lazy-module registry.
        from transformers.models.auto.configuration_auto import AutoConfig

        root = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self.root_config = root
        self.talker_config = root.talker_config
        self.thinker_config = root.thinker_config
        if self._thinker_hidden_size != int(self.talker_config.thinker_hidden_size):
            raise ValueError(
                "Talker typed Thinker-hidden width does not match checkpoint: "
                f"{self._thinker_hidden_size} != "
                f"{int(self.talker_config.thinker_hidden_size)}"
            )

        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _validate_server_args(self) -> None:
        super()._validate_server_args()
        if int(self.server_args.tp_size) != 1:
            raise ValueError(
                "Qwen3-Omni Talker currently requires tensor_parallel_size=1 "
                "because its residual-code predictor is request-local"
            )

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        # The checkpoint root describes the 2048-wide Thinker, while this
        # SGLang engine runs the 1024-wide nested Talker text model.  The
        # generic config probe therefore sees the wrong width unless we use
        # the Talker override that was passed to ServerArgs.
        override_args = self.server_args.json_model_override_args or {}
        if isinstance(override_args, str):
            override_args = json.loads(override_args)
        model_hidden_size = int(
            dict(override_args).get("hidden_size", model_hidden_size)
        )
        super()._configure_request_cache_config(
            request_cache_config,
            model_hidden_size=model_hidden_size,
            model_dtype=model_dtype,
        )
        authored = getattr(
            self, "_authored_tts_request_cache_config", request_cache_config
        )
        layout = {
            str(item).split(",", 1)[0]: str(item)
            for item in authored.get(
                "request_cache_name_dtype_dim", ()
            )
        }
        expected_layouts = {
            TALKER_MROPE_POSITIONS_KEY: (
                f"{TALKER_MROPE_POSITIONS_KEY},int64,3"
            ),
            TALKER_THINKER_TOKEN_IDS_KEY: (
                f"{TALKER_THINKER_TOKEN_IDS_KEY},int32,1"
            ),
            TALKER_THINKER_HIDDEN_KEY: (
                f"{TALKER_THINKER_HIDDEN_KEY},bfloat16,"
                f"{self._thinker_hidden_size}"
            ),
            TALKER_CODEC_TOKEN_IDS_KEY: (
                f"{TALKER_CODEC_TOKEN_IDS_KEY},int32,1"
            ),
            TALKER_INPUT_MODE_KEY: f"{TALKER_INPUT_MODE_KEY},int32,1",
        }
        for name, expected_layout in expected_layouts.items():
            if layout.get(name) != expected_layout:
                raise ValueError(
                    "Qwen3-Omni Talker request_cache_config must explicitly put "
                    f"{expected_layout!r} in request_cache_name_dtype_dim"
                )
            if name not in authored.get("request_cache_input_names", ()):
                raise ValueError(
                    "Qwen3-Omni Talker request_cache_config must explicitly put "
                    f"{name!r} in request_cache_input_names"
                )
        if TALKER_MROPE_POSITIONS_KEY not in authored.get(
            "request_cache_output_names", ()
        ):
            raise ValueError(
                "Qwen3-Omni Talker request_cache_config must explicitly put "
                f"{TALKER_MROPE_POSITIONS_KEY!r} in request_cache_output_names"
            )
        request_cache_config.setdefault("request_cache_input_defaults", {})[
            TALKER_INPUT_MODE_KEY
        ] = TALKER_INPUT_FEEDBACK

    def _install_native_generate(self):
        sparse = set(
            dict(
                getattr(self, "_authored_tts_request_cache_config", None)
                or (getattr(self, "config", None) or {})
                .get("backend_params", {})
                .get("request_cache_config")
                or {}
            ).get("request_cache_sparse_input_names", ())
        )
        if TALKER_THINKER_HIDDEN_KEY in sparse:
            self.config["passthrough_inputs"] = [
                TALKER_THINKER_HIDDEN_RAW_KEY,
                TALKER_HIDDEN_ROW_IDX_KEY,
            ]
        super()._install_native_generate()

    def _native_prompt_hook(self):
        return None

    def _native_business_hook(self):
        from omni_qwen3_omni_input_native import talker_service
        root, talker, thinker = self.root_config, self.talker_config, self.thinker_config
        tokens = dict(im_start=int(root.im_start_token_id), im_end=int(root.im_end_token_id),
            user=int(root.user_token_id), system=int(root.system_token_id), assistant=int(root.assistant_token_id),
            modalities=[int(thinker.audio_token_id), int(thinker.image_token_id), int(thinker.video_token_id)],
            tts_pad=int(root.tts_pad_token_id), tts_bos=int(root.tts_bos_token_id),
            codec_nothink=int(talker.codec_nothink_id), codec_think_bos=int(talker.codec_think_bos_id),
            codec_think_eos=int(talker.codec_think_eos_id), codec_pad=int(talker.codec_pad_id),
            codec_bos=int(talker.codec_bos_id), codec_eos=int(talker.codec_eos_token_id))
        config = dict(tokens=tokens, speakers={str(name).lower(): int(value)
            for name, value in dict(talker.speaker_id or {}).items()}, default_speaker="Ethan",
            thinker_width=self._thinker_hidden_size, talker_width=int(talker.text_config.hidden_size),
            code_width=self.audio_code_width, minimum_text=self._incremental_text_start_tokens,
            incremental=self._incremental_text_enabled, chunk=self.codec_chunk_frames,
            initial_chunk=self.initial_codec_chunk_frames,
            codec_chunk_ramp=getattr(self, "_codec_chunk_ramp", []),
            sparse_conditioning=(
                TALKER_THINKER_HIDDEN_KEY
                in set(
                    dict(
                        getattr(self, "_authored_tts_request_cache_config", None)
                        or (getattr(self, "config", None) or {})
                        .get("backend_params", {})
                        .get("request_cache_config")
                        or {}
                    ).get("request_cache_sparse_input_names", ())
                )
            ),
            emit_history_metadata=False)
        resources = self.memory_manager._resources
        return talker_service(json.dumps(config), resources.export_output_service(), resources.export_input_service())


__all__ = ["Qwen3OmniTalkerRole"]
