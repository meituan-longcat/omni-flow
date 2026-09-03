"""Model-independent values passed through the streaming audio decoder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, Mapping, Tuple

import torch


@dataclass(frozen=True, order=True)
class StreamKey:
    """Globally unique identity of one decoder stream.

    ``generation_id`` prevents a retried request from inheriting stale state,
    while ``replica_epoch`` prevents a restarted decoder replica from doing so.
    """

    session_id: str
    request_id: str
    generation_id: str
    decoder_name: str
    replica_epoch: str

    def __post_init__(self) -> None:
        for name, value in (
            ("session_id", self.session_id),
            ("request_id", self.request_id),
            ("generation_id", self.generation_id),
            ("decoder_name", self.decoder_name),
            ("replica_epoch", self.replica_epoch),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"StreamKey.{name} must be a non-empty string")


@dataclass(frozen=True)
class CodecChunk:
    """One ordered codec-token chunk emitted by a TTS talker."""

    stream_key: StreamKey
    sequence_no: int
    codes: Any
    is_final: bool = False
    frame_count: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sequence_no < 0:
            raise ValueError("CodecChunk.sequence_no must be >= 0")
        if self.frame_count is not None and self.frame_count < 0:
            raise ValueError("CodecChunk.frame_count must be >= 0")


@dataclass
class AudioDecoderBatch:
    """A collated static/padded batch and its split metadata."""

    tensors: Dict[str, torch.Tensor]
    size: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("AudioDecoderBatch.size must be >= 1")


@dataclass
class AudioDecoderResult:
    """One PCM segment produced by a decoder hook."""

    pcm: torch.Tensor
    sample_rate: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")


@dataclass(frozen=True)
class DecodeResponse:
    """Result of one codec chunk; finalization may add a second PCM part."""

    parts: Tuple[AudioDecoderResult, ...]
    finished: bool


BatchKey = Hashable
