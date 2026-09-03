"""Fish Speech S2-Pro request policy kept with the model integration."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

from omni_flow.compute_flow.llm.tts.request import (
    TtsRequestValidationError,
    parse_tts_request,
)
from omni_flow.compute_flow.llm.tts.types import TtsRequest


def normalize_fish_speech_request(
    payload: Mapping[str, Any] | str, *, strict: bool = False
) -> TtsRequest:
    request = parse_tts_request(
        payload,
        model_family="fish_speech",
        strict=strict,
        model_fields={"task_type", "x_vector_only_mode"},
    )
    if request.extra.get("task_type") is not None:
        raise TtsRequestValidationError("task_type is only valid for Qwen3-TTS")
    if request.extra.get("x_vector_only_mode") not in (None, False):
        raise TtsRequestValidationError(
            "x_vector_only_mode is only valid for Qwen3-TTS Base"
        )
    if request.references and any(
        item.audio is None or not item.text for item in request.references
    ):
        raise TtsRequestValidationError(
            "Fish Speech voice cloning requires audio and text for every reference"
        )
    return replace(
        request,
        mode="fish_voice_clone" if request.references else "fish_text",
    )


__all__ = ["normalize_fish_speech_request"]
