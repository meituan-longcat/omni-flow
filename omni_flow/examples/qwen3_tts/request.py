"""Qwen3-TTS request policy kept with the model integration."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Mapping

from omni_flow.compute_flow.llm.tts.request import (
    TtsRequestValidationError,
    parse_tts_request,
    request_payload,
)
from omni_flow.compute_flow.llm.tts.types import TtsRequest


class Qwen3TtsTaskType(str, Enum):
    BASE = "Base"
    CUSTOM_VOICE = "CustomVoice"
    VOICE_DESIGN = "VoiceDesign"


class Qwen3TtsMode(str, Enum):
    BASE = "qwen_base"
    CUSTOM_VOICE = "qwen_custom_voice"
    VOICE_DESIGN = "qwen_voice_design"


@dataclass(frozen=True)
class Qwen3TtsRequest(TtsRequest):
    x_vector_only_mode: bool = False


def _task_type(value: Any) -> Qwen3TtsTaskType | None:
    if value is None or isinstance(value, Qwen3TtsTaskType):
        return value
    key = str(value).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    aliases = {
        "base": Qwen3TtsTaskType.BASE,
        "customvoice": Qwen3TtsTaskType.CUSTOM_VOICE,
        "voicedesign": Qwen3TtsTaskType.VOICE_DESIGN,
    }
    try:
        return aliases[key]
    except KeyError as exc:
        raise TtsRequestValidationError(
            "task_type must be Base, CustomVoice, or VoiceDesign"
        ) from exc


def normalize_qwen3_tts_request(
    payload: Mapping[str, Any] | str,
    *,
    default_voice: str = "Vivian",
    strict: bool = False,
) -> Qwen3TtsRequest:
    raw = request_payload(payload)
    base = parse_tts_request(
        raw,
        model_family="qwen3_tts",
        strict=strict,
        model_fields={"task_type", "x_vector_only_mode", "non_streaming_mode"},
    )
    task = _task_type(raw.get("task_type"))
    task = task or (
        Qwen3TtsTaskType.BASE if base.references else Qwen3TtsTaskType.CUSTOM_VOICE
    )
    voice = base.voice
    if task is Qwen3TtsTaskType.BASE:
        if len(base.references) != 1 or base.references[0].audio is None:
            raise TtsRequestValidationError(
                "Qwen3-TTS Base requires exactly one reference audio"
            )
        mode = Qwen3TtsMode.BASE
    elif task is Qwen3TtsTaskType.CUSTOM_VOICE:
        if base.references:
            raise TtsRequestValidationError(
                "Qwen3-TTS CustomVoice does not accept reference audio"
            )
        voice = voice if voice and voice.lower() != "default" else default_voice
        mode = Qwen3TtsMode.CUSTOM_VOICE
    else:
        if base.references:
            raise TtsRequestValidationError(
                "Qwen3-TTS VoiceDesign does not accept reference audio"
            )
        if not base.instructions:
            raise TtsRequestValidationError(
                "Qwen3-TTS VoiceDesign requires instructions"
            )
        mode = Qwen3TtsMode.VOICE_DESIGN
    x_vector = raw.get("x_vector_only_mode", False)
    if not isinstance(x_vector, bool):
        raise TtsRequestValidationError("x_vector_only_mode must be a boolean")
    if x_vector and task is not Qwen3TtsTaskType.BASE:
        raise TtsRequestValidationError(
            "x_vector_only_mode is only valid for Qwen3-TTS Base"
        )
    values = {field.name: getattr(base, field.name) for field in fields(TtsRequest)}
    values.update(mode=mode, task_type=task, voice=voice)
    return Qwen3TtsRequest(**values, x_vector_only_mode=x_vector)


def build_qwen3_tts_params(request: Qwen3TtsRequest) -> dict[str, Any]:
    params = {
        "task_type": request.task_type.value if request.task_type else None,
        "voice": request.voice,
        "language": request.language,
        "instructions": request.instructions,
    }
    if request.task_type is Qwen3TtsTaskType.BASE:
        params["x_vector_only_mode"] = request.x_vector_only_mode
    return params


__all__ = [
    "Qwen3TtsMode",
    "Qwen3TtsRequest",
    "Qwen3TtsTaskType",
    "build_qwen3_tts_params",
    "normalize_qwen3_tts_request",
]
