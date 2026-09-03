"""Shared dynamically-batched audio encoder components."""

from .base import (
    AUDIO_ENCODER_INFO_OUTPUT,
    AUDIO_REFERENCE_INFO_OUTPUT,
    AUDIO_REFERENCE_SCHEMA_VERSION,
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderOutput,
    AudioEncoderResult,
    AudioReferenceArtifact,
    pad_last_dim,
)
from .registry import create_audio_encoder_hook, register_audio_encoder_hook

__all__ = [
    "AUDIO_ENCODER_INFO_OUTPUT",
    "AUDIO_REFERENCE_INFO_OUTPUT",
    "AUDIO_REFERENCE_SCHEMA_VERSION",
    "AudioEncoderBatch",
    "AudioEncoderHook",
    "AudioEncoderOutput",
    "AudioEncoderResult",
    "AudioReferenceArtifact",
    "create_audio_encoder_hook",
    "pad_last_dim",
    "register_audio_encoder_hook",
]
