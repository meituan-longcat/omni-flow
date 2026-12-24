# SPDX-License-Identifier: Apache-2.0
"""Startup declarations for the native Hunyuan multi-stage HTTP entry.

Rust owns request parsing, graph sequencing, response framing and conversation
content. Model graph compute remains in the existing downstream roles.
"""
from __future__ import annotations
import mimetypes
import uuid
from typing import Any, Dict
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import RustHttpRoute, HttpRouteAlias

_OPENAI_MODELS: Dict[str, Dict[str, Any]] = {
    "hunyuan-image3-understand": {
        "task": "understanding",
        "task_label": "Understanding",
        "dispatch_task": "understand",
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "understand",
        "mode_label": "Understand",
        "sampling_params": {"max_new_tokens": 512, "temperature": 0.0},
    },
    "hunyuan-image3-generate": {
        "task": "generation",
        "task_label": "Generation",
        "dispatch_task": "generate",
        "bot_task": "image",
        "input_modalities": ["text", "image"],
        "output_modalities": ["image"],
        "sampling_params": {"max_new_tokens": 1},
        "diffusion_params": {
            "height": 1024, "width": 1024, "num_inference_steps": 50,
            "guidance_scale": 2.5, "seed": 42, "cfg_distilled": False,
        },
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "generate",
        "mode_label": "Generate",
    },
    "hunyuan-image3-auto": {
        "task": "automatic",
        "task_label": "Automatic",
        "dispatch_task": "auto_split",
        "reasoning_tags": True,
        "bot_task": "think_recaption",
        "need_ratio": True,
        "input_modalities": ["text", "image"],
        "output_modalities": ["text", "image"],
        "sampling_params": {"max_new_tokens": 2048, "temperature": 0.0},
        "diffusion_params": {
            "height": 1024, "width": 1024, "num_inference_steps": 50,
            "guidance_scale": 2.5, "seed": 42, "cfg_distilled": False,
        },
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "auto",
        "mode_label": "Auto",
    },
}


_REQUEST_CONVERTER = native().RustImplementation("hunyuan.chat_envelope", {"models": _OPENAI_MODELS})


def build_openai_envelope(payload):
    """Thin optional SDK for the same native HTTP request policy."""
    return _REQUEST_CONVERTER.transform(payload)


mimetypes.init()
_IMAGE_TYPES = {suffix.lstrip("."): mime for suffix, mime in mimetypes.types_map.items()
                if mime.startswith("image/")}


def _native_http_config(entry):
    # Obsolete callback overrides cannot be silently bypassed by a native route.
    for name in ("_dispatch_understand", "_dispatch_auto_split", "_dispatch_generate",
                 "_dispatch_image", "_get_history", "_append_history"):
        if hasattr(entry, name):
            raise TypeError(f"native Hunyuan HTTP cannot preserve {name}; override the HTTP route explicitly")
    codecs = entry._output_codec_configs.get("understand", [])
    codecs = [codecs] if isinstance(codecs, dict) else codecs
    codecs = [codec for codec in codecs if codec.get("token_ids_field", "output_tokens") == "output_tokens"]
    if len(codecs) > 1:
        raise ValueError("understand answer policy requires one output_tokens codec")
    return {"models": _OPENAI_MODELS, "media_types": _IMAGE_TYPES,
            "tokenizer_json": codecs[0]["tokenizer_json"] if codecs else None}


class Entry(EntryImpl):
    OUTPUT_PROTOCOLS = {
        'auto_llm': {'kind': 'tokens', 'tools': False, 'skip_special_tokens': False},
        'understand': {'kind': 'tokens', 'tools': False},
        'auto_dit': {'kind': 'media', 'tools': False},
        'generate': {'kind': 'media', 'tools': False},
    }
    _handle_http_request = RustHttpRoute(
        "hunyuan.http", graphs=("understand", "generate", "auto_llm", "auto_dit"),
        config=_native_http_config,
        hooks=("graph_http_cancel_session_ids", "_materialize_graph_http_fields", "_openai_media_part"),
    )

    _handle_openai_chat = HttpRouteAlias("_handle_http_request")

    _handle_openai_models = RustHttpRoute("entry.models", config=lambda entry: {
        "models": _OPENAI_MODELS, "instance_id": entry._instance_id,
    })

    def __init__(self, graph_path, config: Dict, **kwargs):
        super().__init__(graph_path=graph_path, config=config,
                         server_register_query_interval=0.1,
                         auto_start_outer_http=False, **kwargs)
        self._instance_id = uuid.uuid4().hex
        self.start_outer_http(mount_models=False, extra_routes=(
            ("POST", "/v1/chat/completions", self._handle_openai_chat),
            ("POST", "/graph", self._handle_http_request),
            ("GET", "/v1/models", self._handle_openai_models),
        ))
