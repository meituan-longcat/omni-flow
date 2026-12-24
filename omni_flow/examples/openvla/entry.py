"""OpenVLA-family graph-NDJSON HTTP entry."""

from __future__ import annotations

from omni_flow.compute_flow.entry import EntryImpl


class Entry(EntryImpl):
    OUTPUT_PROTOCOLS = {'predict_action': {'kind': 'media', 'tools': False}}

    WEBUI_API = "openai_chat"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    ENTRY_HOST_ENV = "OMNI_FLOW_VLA_HTTP_HOST"
    ENTRY_PORT_ENV = "OMNI_FLOW_VLA_HTTP_PORT"
    DEFAULT_OUTER_HTTP_PORT = 8182


__all__ = ["Entry"]
