"""Qwen3-ASR HTTP entry."""

from omni_flow.compute_flow.entry import EntryImpl


class Entry(EntryImpl):
    """Qwen3-ASR-specific import path for the shared Entry compute node."""

    MODEL_IDS = ("qwen3-asr-chat", "qwen3-asr-realtime")
    WEBUI_API = "asr_ndjson"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
