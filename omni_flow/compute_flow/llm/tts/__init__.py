"""Shared TTS request contracts and lazy runtime exports."""

from .request import TtsRequestValidationError, parse_tts_request
from .types import AudioReference, TtsRequest, TtsSamplingParams

__all__ = [
    "AudioReference",
    "TtsRequest",
    "TtsRequestValidationError",
    "TtsSamplingParams",
    "TtsSglangBackend",
    "parse_tts_request",
]


def __getattr__(name: str):
    if name == "TtsSglangBackend":
        from .backend import TtsSglangBackend

        return TtsSglangBackend
    raise AttributeError(name)
