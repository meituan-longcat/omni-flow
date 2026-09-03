"""LlamaMoE-ASR HTTP entry."""

from omni_flow.compute_flow.entry import EntryImpl


class Entry(EntryImpl):
    """LlamaMoE-ASR-specific import path for the shared Entry compute node."""

    MODEL_IDS = ("llama-moe-asr-chat", "llama-moe-asr-realtime")
    WEBUI_API = "asr_ndjson"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
