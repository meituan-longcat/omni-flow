"""Shared ASR Entry base class for OpenAI audio-transcription graphs."""

from __future__ import annotations

from typing import Any, Dict, Mapping

from .entry import EntryImpl
from omni_flow.compute_flow.defaults import DEFAULT_SERVER_REGISTER_QUERY_INTERVAL_S


def build_asr_output_protocols(
    *,
    graph_name: str = "send_request",
    timestamp_json_prefix: str | None = None,
    allow_unprefixed_timestamps: bool = False,
    timestamp_constants: Mapping[str, Any] | None = None,
) -> Dict[str, Dict[str, Any]]:
    """Build standard ASR Rust-side ``OUTPUT_PROTOCOLS`` declarations."""
    spec: Dict[str, Any] = {"kind": "tokens", "tools": False}
    if timestamp_json_prefix is not None:
        spec["terminal_fields"] = [
            {
                "name": "timestamps",
                "json_prefix": str(timestamp_json_prefix),
                "allow_unprefixed": bool(allow_unprefixed_timestamps),
                "constants": dict(timestamp_constants or {}),
            }
        ]
    return {graph_name: spec}


class AsrEntry(EntryImpl):
    """Shared Entry compute node for ASR models exposing OpenAI audio transcriptions."""

    OUTPUT_PROTOCOLS = build_asr_output_protocols()
    WEBUI_API = "openai_audio_transcriptions"
    SERVER_REGISTER_QUERY_INTERVAL = DEFAULT_SERVER_REGISTER_QUERY_INTERVAL_S


__all__ = (
    "AsrEntry",
    "build_asr_output_protocols",
)
