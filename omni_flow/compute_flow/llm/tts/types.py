"""Model-independent contracts for autoregressive text-to-speech flows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple


def _protocol_value(value: Any) -> Any:
    return getattr(value, "value", value)


@dataclass(frozen=True)
class AudioReference:
    """One opaque reference-audio source and its optional transcript."""

    audio: Any
    text: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TtsSamplingParams:
    """Sampling and duration controls shared by talker adapters."""

    max_new_tokens: Optional[int] = None
    duration_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    seed: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {key: value for key, value in vars(self).items() if value is not None}


@dataclass(frozen=True)
class TtsRequest:
    """Canonical common request extended by model-local request adapters.

    ``model_family``, ``mode`` and ``task_type`` deliberately use open string
    contracts. The compute flow must not enumerate example model families.
    """

    text: str
    model_family: str
    mode: str = "default"
    task_type: Optional[str] = None
    model: Optional[str] = None
    voice: Optional[str] = None
    language: Optional[str] = None
    instructions: Optional[str] = None
    references: Tuple[AudioReference, ...] = ()
    response_format: str = "wav"
    speed: float = 1.0
    stream: bool = False
    stream_format: str = "audio"
    initial_codec_chunk_frames: Optional[int] = None
    split_granularity: str = "none"
    max_segment_chars: int = 0
    sampling: TtsSamplingParams = field(default_factory=TtsSamplingParams)
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def requires_reference_encoding(self) -> bool:
        return bool(self.references)

    def to_aux_spec(self) -> Dict[str, Any]:
        """Return transport-safe metadata without embedding audio payloads."""

        return {
            "text": self.text,
            "model_family": str(_protocol_value(self.model_family)),
            "mode": str(_protocol_value(self.mode)),
            "task_type": (
                str(_protocol_value(self.task_type))
                if self.task_type is not None
                else None
            ),
            "model": self.model,
            "voice": self.voice,
            "language": self.language,
            "instructions": self.instructions,
            "reference_count": len(self.references),
            "reference_texts": [item.text for item in self.references],
            "response_format": self.response_format,
            "speed": self.speed,
            "stream": self.stream,
            "stream_format": self.stream_format,
            "initial_codec_chunk_frames": self.initial_codec_chunk_frames,
            "split_granularity": self.split_granularity,
            "max_segment_chars": self.max_segment_chars,
            "sampling": self.sampling.to_dict(),
        }


__all__ = ["AudioReference", "TtsRequest", "TtsSamplingParams"]
