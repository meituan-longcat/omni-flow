"""Qwen3-TTS entry metadata; serving lives in compute_flow.entry."""

from omni_flow.compute_flow.entry import TtsEntry


class Qwen3TTSEntry(TtsEntry):
    OUTPUT_PROTOCOLS = {'speech': {'kind': 'media', 'tools': False}}

    MODEL_IDS = ("qwen3-tts",)
    DEFAULT_SAMPLE_RATE = 24000


__all__ = ["Qwen3TTSEntry"]
