"""Whisper ASR HTTP entry."""

from omni_flow.compute_flow.entry import AsrEntry


class Entry(AsrEntry):
    """Whisper-specific import path for the shared Entry compute node."""

    MODEL_IDS = ("whisper-asr-chat", "whisper-asr-realtime")
