"""Compatibility import for the shared Compute Flow audio metadata helper."""

from __future__ import annotations

from omni_flow.compute_flow.audio_metadata import (
    WavMetadataError,
    wav_duration_seconds,
)

__all__ = ["WavMetadataError", "wav_duration_seconds"]
