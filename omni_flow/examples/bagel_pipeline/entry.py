"""BAGEL HTTP/WebUI entry using the common graph-NDJSON adapter."""

from omni_flow.compute_flow.entry import EntryImpl


class Entry(EntryImpl):
    OUTPUT_PROTOCOLS = {'understand': {'kind': 'tokens', 'tools': False},
     'send_request': {'kind': 'media', 'tools': False}}

    WEBUI_API = "openai_chat"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1


__all__ = ["Entry"]
