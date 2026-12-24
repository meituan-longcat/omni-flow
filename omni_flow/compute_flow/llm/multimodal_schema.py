"""Shared schema and native prompt-hook builders for multimodal LLM roles.

Provides purely schema/config-driven helpers (deepstack visual layers, 3D mRoPE
position axes, and companion outputs) so multimodal roles do not duplicate
request-cache registration and native prompt-hook boilerplate.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from omni_flow.compute_flow.llm.request_schema import (
    build_companion_outputs,
    register_request_cache_param,
    remove_request_cache_param,
)
from omni_flow.compute_flow.llm.llm_backend import LlmBackend

DEFAULT_IMAGE_GRID_THW_KEY = "image_grid_thw"
DEFAULT_VIDEO_GRID_THW_KEY = "video_grid_thw"
DEFAULT_DEEPSTACK_EMBEDS_KEY = "input_deepstack_embeds"
DEFAULT_MROPE_POSITIONS_KEY = "mrope_positions"
DEFAULT_MROPE_DECODE_BASE_KEY = "mrope_decode_base"


def configure_deepstack_mrope_schema(
    request_cache_config: Dict[str, Any],
    *,
    model_hidden_size: int,
    model_dtype: str,
    mrope_positions_key: str,
    packed_deepstack_key: str,
    deepstack_layer_names: Sequence[str] = (),
    split_deepstack_layers: bool = True,
    deepstack_count: int = 0,
) -> None:
    """Register checkpoint-derived embedding, mRoPE, and deepstack cache axes."""
    register_request_cache_param(
        request_cache_config, "input_embs", model_dtype, model_hidden_size
    )
    register_request_cache_param(request_cache_config, mrope_positions_key, "int64", 3)
    if split_deepstack_layers:
        remove_request_cache_param(request_cache_config, packed_deepstack_key)
        for name in deepstack_layer_names:
            register_request_cache_param(
                request_cache_config,
                name,
                model_dtype,
                model_hidden_size,
                is_sparse_input=True,
            )
    elif deepstack_count:
        register_request_cache_param(
            request_cache_config,
            packed_deepstack_key,
            model_dtype,
            model_hidden_size * int(deepstack_count),
            is_input=True,
        )


def register_deepstack_mrope_extra_params(
    add_param: Any,
    *,
    dtype: str,
    hidden_size: int,
    mrope_positions_key: str,
    packed_deepstack_key: str,
    deepstack_layer_names: Sequence[str] = (),
    split_deepstack_layers: bool = True,
    deepstack_count: int = 0,
    mrope_sample_output: bool = True,
) -> None:
    """Declare input/output membership for extra deepstack and mRoPE axes."""
    if split_deepstack_layers:
        for name in deepstack_layer_names:
            add_param(name, dtype, hidden_size, sample_output=False)
    elif deepstack_count:
        add_param(
            packed_deepstack_key,
            dtype,
            hidden_size * int(deepstack_count),
            sample_output=False,
        )
    add_param(mrope_positions_key, "int64", 3, sample_output=mrope_sample_output)


def build_multimodal_mrope_prompt_declaration(
    *,
    model_section: Mapping[str, Any],
    all_cache_info: Iterable[Any],
    mrope_positions_key: str,
    mrope_decode_base_key: str,
    packed_deepstack_key: str,
    controls: Sequence[str],
    token_id_keys: Sequence[str],
    deepstack_layer_names: Sequence[str] = (),
    split_deepstack_layers: bool = True,
    include_position_id_per_seconds: bool = False,
    required_forward_token_ids: Sequence[int] = (),
    user_header: Sequence[int] = (),
    append_inputs: bool = False,
    session_hold: bool = False,
    extra_config: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build `(declaration, native_config)` for mRoPE + deepstack prompt hooks."""
    vision = dict(model_section.get("vision_config") or {})
    config: Dict[str, Any] = {name: int(model_section[name]) for name in token_id_keys}
    config["spatial_merge_size"] = int(vision.get("spatial_merge_size", 2))
    if include_position_id_per_seconds:
        config["position_id_per_seconds"] = int(
            model_section.get("position_id_per_seconds", 25)
        )
        config["positions_field"] = mrope_positions_key
        config["decode_base_field"] = mrope_decode_base_key
    if extra_config:
        config.update(extra_config)

    declaration: Dict[str, Any] = {
        "controls": list(controls),
        "prompt_tail_fields": [mrope_positions_key] if (append_inputs or session_hold) else [],
        "output_fields": [mrope_positions_key],
        "metadata_fields": [mrope_decode_base_key],
    }

    cache_info = list(all_cache_info)
    declared = {name: (dtype, int(width)) for name, dtype, width in cache_info}
    vision_token_ids = [config["image_token_id"], config["video_token_id"]]
    if split_deepstack_layers:
        names = list(deepstack_layer_names)
        present = [name for name in names if name in declared]
        if present:
            if len(present) != len(names) or len({declared[name] for name in names}) != 1:
                raise ValueError("deepstack history layers require a complete uniform schema")
            declaration["companions"] = [
                {
                    "source": packed_deepstack_key,
                    "token_ids": vision_token_ids,
                    "outputs": build_companion_outputs(cache_info, names),
                }
            ]
    elif packed_deepstack_key in declared:
        declaration["companions"] = [
            {
                "source": packed_deepstack_key,
                "token_ids": vision_token_ids,
                "outputs": build_companion_outputs(cache_info, (packed_deepstack_key,)),
            }
        ]

    if user_header:
        config["user_header"] = list(user_header)
        config["emit_chat_boundaries"] = False
    if required_forward_token_ids:
        config["required_forward_token_ids"] = list(required_forward_token_ids)
        declaration["prefix_limit"] = True
    return declaration, config


class MultimodalMropeLlmBackend(LlmBackend):
    """Schema-driven multimodal LLM backend with 3D mRoPE and optional deepstack axes.

    Model examples only declare their wire key names, native position service
    module, and split/packed deepstack layout without duplicating RequestCache
    schema and prompt-hook assembly.
    """

    _always_dense_join_emb = True

    MROPE_POSITIONS_KEY: str = DEFAULT_MROPE_POSITIONS_KEY
    MROPE_DECODE_BASE_KEY: str = DEFAULT_MROPE_DECODE_BASE_KEY
    PACKED_DEEPSTACK_KEY: str = DEFAULT_DEEPSTACK_EMBEDS_KEY
    CONTROL_KEYS: Tuple[str, ...] = (DEFAULT_IMAGE_GRID_THW_KEY, DEFAULT_VIDEO_GRID_THW_KEY)
    TOKEN_ID_KEYS: Tuple[str, ...] = ("image_token_id", "video_token_id", "vision_start_token_id")
    SPLIT_DEEPSTACK_LAYERS: bool = False
    DEEPSTACK_LAYER_NAMES: Tuple[str, ...] = ()
    POSITION_SERVICE_MODULE: str = ""
    POSITION_SERVICE_FACTORY: str = "position_service"

    def _deepstack_count(self) -> int:
        vision = dict(self.model_config.get("vision_config") or {})
        return len(vision.get("deepstack_visual_indexes") or [])

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        configure_deepstack_mrope_schema(
            request_cache_config,
            model_hidden_size=model_hidden_size,
            model_dtype=model_dtype,
            mrope_positions_key=self.MROPE_POSITIONS_KEY,
            packed_deepstack_key=self.PACKED_DEEPSTACK_KEY,
            deepstack_layer_names=self.DEEPSTACK_LAYER_NAMES,
            split_deepstack_layers=self.SPLIT_DEEPSTACK_LAYERS,
            deepstack_count=self._deepstack_count(),
        )

    def _native_prompt_hook(self):
        if not self.POSITION_SERVICE_MODULE:
            return None
        import importlib
        import json

        service_mod = importlib.import_module(self.POSITION_SERVICE_MODULE)
        factory = getattr(service_mod, self.POSITION_SERVICE_FACTORY)
        declaration, config = build_multimodal_mrope_prompt_declaration(
            model_section=self.model_config,
            all_cache_info=self.all_cache_info,
            mrope_positions_key=self.MROPE_POSITIONS_KEY,
            mrope_decode_base_key=self.MROPE_DECODE_BASE_KEY,
            packed_deepstack_key=self.PACKED_DEEPSTACK_KEY,
            controls=self.CONTROL_KEYS,
            token_id_keys=self.TOKEN_ID_KEYS,
            deepstack_layer_names=self.DEEPSTACK_LAYER_NAMES,
            split_deepstack_layers=self.SPLIT_DEEPSTACK_LAYERS,
            append_inputs=bool(
                (getattr(self, "config", None) or {}).get("append_inputs", False)
            ),
            session_hold=bool(
                (getattr(self, "config", None) or {}).get("session_hold", False)
            ),
        )
        return declaration, factory(json.dumps(config))


__all__ = [
    "DEFAULT_DEEPSTACK_EMBEDS_KEY",
    "DEFAULT_IMAGE_GRID_THW_KEY",
    "DEFAULT_MROPE_DECODE_BASE_KEY",
    "DEFAULT_MROPE_POSITIONS_KEY",
    "DEFAULT_VIDEO_GRID_THW_KEY",
    "MultimodalMropeLlmBackend",
    "build_multimodal_mrope_prompt_declaration",
    "configure_deepstack_mrope_schema",
    "register_deepstack_mrope_extra_params",
]
