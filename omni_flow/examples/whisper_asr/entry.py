"""Whisper ASR HTTP entry."""

from omni_flow.compute_flow.entry import EntryImpl


class Entry(EntryImpl):
    """Whisper-specific import path for the shared Entry compute node."""

    MODEL_IDS = ("whisper-asr-chat", "whisper-asr-realtime")
    WEBUI_API = "asr_ndjson"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
