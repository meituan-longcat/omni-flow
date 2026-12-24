"""OpenAI Chat Completions entry for Qwen3-VL."""

from __future__ import annotations

from typing import Any, Mapping

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import (
    PreparedChatHttpRoute,
    make_chat_envelope_converter,
)


MODEL_ID = "qwen3-vl"
MODEL_ALIASES = frozenset({MODEL_ID, "Qwen3-VL-8B-Instruct"})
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
    """Python client convenience; the HTTP route binds the Rust handle directly."""
    return _REQUEST_CONVERTER.transform(payload)


class Entry(EntryImpl):
    """Qwen3-VL service exposing only the OpenAI public inference API."""
    OUTPUT_PROTOCOLS = {'send_request': {'kind': 'tokens',
                      'tools': True,
                      'tool_protocol': {'kind': 'tagged_json',
                                        'start': '<tool_call>\n',
                                        'end': '\n</tool_call>'}}}


    WEBUI_API = "openai_chat"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    ENTRY_HOST_ENV = "OMNI_FLOW_VL_HTTP_HOST"
    ENTRY_PORT_ENV = "OMNI_FLOW_VL_HTTP_PORT"

    _handle_openai_chat = PreparedChatHttpRoute(_REQUEST_CONVERTER)


__all__ = ["Entry", "MODEL_ALIASES", "MODEL_ID", "build_openai_envelope"]
