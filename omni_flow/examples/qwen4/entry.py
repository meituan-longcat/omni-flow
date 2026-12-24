"""OpenAI Chat Completions entry for Qwen4-35B-A3B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import (
    PreparedChatHttpRoute,
    make_chat_envelope_converter,
)

MODEL_ID = "qwen4-35b-a3b"
MODEL_ALIASES = frozenset({MODEL_ID, "Qwen4-35B-A3B", "qwen4"})
SAMPLING_DEFAULTS = {
    "max_new_tokens": 256,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 1,
}

_REQUEST_CONVERTER = make_chat_envelope_converter(
    MODEL_ID,
    aliases=MODEL_ALIASES,
    sampling_defaults=SAMPLING_DEFAULTS,
)


def build_openai_envelope(payload: Mapping[str, Any]) -> dict[str, Any]:
    return _REQUEST_CONVERTER.transform(payload)


class Entry(EntryImpl):
    """Qwen4-35B-A3B OpenAI-compatible HTTP Entry."""

    OUTPUT_PROTOCOLS = {
        "send_request": {
            "kind": "tokens",
            "tools": True,
            "reasoning_tags": True,
            "initial_in_reasoning": False,
            "tool_protocol": {
                "kind": "tagged_json",
                "start": "<tool_call>\n",
                "end": "\n</tool_call>",
            },
        }
    }

    WEBUI_API = "openai_chat"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    ENTRY_HOST_ENV = "OMNI_FLOW_ENTRY_HOST"
    ENTRY_PORT_ENV = "OMNI_FLOW_ENTRY_PORT"

    _handle_openai_chat = PreparedChatHttpRoute(_REQUEST_CONVERTER)

    def resolve_media_layout_spec(self, modality: str = "image") -> Optional[Dict[str, Any]]:
        configured = super().resolve_media_layout_spec(modality)
        if configured is not None:
            return configured
        if modality != "image":
            return None
        model_root = self.resolve_model_root()
        if not model_root:
            return None
        root = Path(model_root)
        cfg_path = root / "config.json"
        if not cfg_path.is_file():
            return None
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        vision_cfg = raw_cfg.get("vision_config") or {}
        patch_size = int(vision_cfg.get("patch_size", 16))
        merge_size = int(vision_cfg.get("spatial_merge_size", 2))
        min_pixels = 4 * (patch_size * merge_size) ** 2
        max_pixels = 16384 * (patch_size * merge_size) ** 2
        proc_path = root / "preprocessor_config.json"
        if proc_path.is_file():
            proc_cfg = json.loads(proc_path.read_text(encoding="utf-8"))
            size_cfg = proc_cfg.get("size") if isinstance(proc_cfg.get("size"), Mapping) else {}
            if proc_cfg.get("min_pixels") or size_cfg.get("shortest_edge"):
                min_pixels = int(proc_cfg.get("min_pixels") or size_cfg.get("shortest_edge"))
            if proc_cfg.get("max_pixels") or size_cfg.get("longest_edge"):
                max_pixels = int(proc_cfg.get("max_pixels") or size_cfg.get("longest_edge"))
        return {
            "family": "grid_patch_merge",
            "patch_size": patch_size,
            "spatial_merge_size": merge_size,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "max_aspect_ratio": 200.0,
            "extra_tokens": 0,
            "apply_exif_orientation": False,
        }


__all__ = ["Entry", "MODEL_ALIASES", "MODEL_ID", "build_openai_envelope"]
