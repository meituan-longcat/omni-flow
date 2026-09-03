"""Model-independent parsing for OpenAI-compatible TTS request fields."""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Optional, Sequence

from .types import AudioReference, TtsRequest, TtsSamplingParams


_FORMATS = {"wav", "mp3", "flac", "pcm", "aac", "opus"}
_COMMON_FIELDS = {
    "input",
    "text",
    "model",
    "model_family",
    "voice",
    "response_format",
    "speed",
    "stream",
    "stream_format",
    "initial_codec_chunk_frames",
    "split_granularity",
    "max_segment_chars",
    "references",
    "ref_audio",
    "ref_text",
    "language",
    "instructions",
    "max_new_tokens",
    "token_count",
    "duration_tokens",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "seed",
}


class TtsRequestValidationError(ValueError):
    """Raised when the common TTS request contract is inconsistent."""


def _present(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def clean_text(value: Any, field_name: str, *, required: bool = False) -> Optional[str]:
    if value is None:
        if required:
            raise TtsRequestValidationError(f"{field_name} is required")
        return None
    if not isinstance(value, str):
        raise TtsRequestValidationError(f"{field_name} must be a string")
    value = value.strip()
    if not value and required:
        raise TtsRequestValidationError(f"{field_name} cannot be empty")
    return value or None


def request_payload(payload: Mapping[str, Any] | str) -> Mapping[str, Any]:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise TtsRequestValidationError("request JSON is invalid") from exc
    if not isinstance(payload, Mapping):
        raise TtsRequestValidationError("TTS request must be an object")
    return payload


def _reference(item: Any, index: int) -> AudioReference:
    if isinstance(item, AudioReference):
        return item
    if not isinstance(item, Mapping):
        raise TtsRequestValidationError(f"references[{index}] must be an object")
    audio_keys = ("audio_path", "audio", "source", "ref_audio")
    values = [item.get(key) for key in audio_keys if _present(item.get(key))]
    if not values:
        raise TtsRequestValidationError(f"references[{index}] requires audio_path")
    if len(values) > 1 and any(value != values[0] for value in values[1:]):
        raise TtsRequestValidationError(
            f"references[{index}] has conflicting audio fields"
        )
    texts = [
        item.get(key)
        for key in ("text", "ref_text", "transcript")
        if _present(item.get(key))
    ]
    if len(texts) > 1 and any(value != texts[0] for value in texts[1:]):
        raise TtsRequestValidationError(
            f"references[{index}] has conflicting text fields"
        )
    metadata = {
        key: value
        for key, value in item.items()
        if key not in set(audio_keys) | {"text", "ref_text", "transcript"}
    }
    return AudioReference(
        audio=values[0],
        text=clean_text(texts[0], f"references[{index}].text") if texts else None,
        metadata=metadata,
    )


def _references(payload: Mapping[str, Any]) -> tuple[AudioReference, ...]:
    raw = payload.get("references")
    if raw is None:
        refs = []
    elif isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise TtsRequestValidationError("references must be a list")
    else:
        refs = [_reference(item, index) for index, item in enumerate(raw)]
    shorthand_audio = payload.get("ref_audio")
    shorthand_text = clean_text(payload.get("ref_text"), "ref_text")
    if _present(shorthand_audio):
        if not refs:
            refs.append(AudioReference(audio=shorthand_audio, text=shorthand_text))
        else:
            first = refs[0]
            if first.audio != shorthand_audio:
                raise TtsRequestValidationError(
                    "ref_audio conflicts with references[0].audio_path"
                )
            if first.text and shorthand_text and first.text != shorthand_text:
                raise TtsRequestValidationError(
                    "ref_text conflicts with references[0].text"
                )
            if first.text is None and shorthand_text is not None:
                refs[0] = AudioReference(first.audio, shorthand_text, first.metadata)
    elif shorthand_text is not None:
        if not refs:
            refs.append(AudioReference(audio=None, text=shorthand_text))
        elif refs[0].text is None:
            first = refs[0]
            refs[0] = AudioReference(first.audio, shorthand_text, first.metadata)
    return tuple(refs)


def _optional_int(
    payload: Mapping[str, Any], key: str, *, minimum: int | None = None
) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        raise TtsRequestValidationError(f"{key} must be an integer")
    try:
        value = int(value)
    except (TypeError, ValueError) as exc:
        raise TtsRequestValidationError(f"{key} must be an integer") from exc
    if minimum is not None and value < minimum:
        raise TtsRequestValidationError(f"{key} must be >= {minimum}")
    return value


def _optional_float(
    payload: Mapping[str, Any], key: str, *, positive: bool = False
) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        raise TtsRequestValidationError(f"{key} must be a number")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise TtsRequestValidationError(f"{key} must be a number") from exc
    if positive and value <= 0:
        raise TtsRequestValidationError(f"{key} must be > 0")
    return value


def parse_tts_request(
    payload: Mapping[str, Any] | str,
    *,
    model_family: str,
    mode: str = "default",
    task_type: str | None = None,
    strict: bool = False,
    model_fields: Iterable[str] = (),
) -> TtsRequest:
    """Parse common fields while leaving model policy to an example adapter."""

    payload = request_payload(payload)
    known = _COMMON_FIELDS | set(model_fields)
    unknown = set(payload) - known
    if strict and unknown:
        raise TtsRequestValidationError(
            f"unknown TTS request fields: {sorted(unknown)}"
        )
    input_value, text_value = payload.get("input"), payload.get("text")
    if _present(input_value) and _present(text_value) and input_value != text_value:
        raise TtsRequestValidationError("input and text conflict")
    text = clean_text(
        input_value if _present(input_value) else text_value, "input", required=True
    )
    response_format = str(payload.get("response_format", "wav")).strip().lower()
    if response_format not in _FORMATS:
        raise TtsRequestValidationError(
            f"response_format must be one of {sorted(_FORMATS)}"
        )
    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise TtsRequestValidationError("stream must be a boolean")
    if stream and response_format != "pcm":
        raise TtsRequestValidationError("stream=true requires response_format='pcm'")
    stream_format = {"raw": "audio", "pcm": "audio", "ndjson": "json"}.get(
        str(payload.get("stream_format", "audio")).strip().lower(),
        str(payload.get("stream_format", "audio")).strip().lower(),
    )
    if stream_format not in {"audio", "json"}:
        raise TtsRequestValidationError("stream_format must be audio or json")
    granularity = str(payload.get("split_granularity", "none")).strip().lower()
    if granularity not in {"none", "sentence", "clause"}:
        raise TtsRequestValidationError(
            "split_granularity must be none, sentence, or clause"
        )
    speed = _optional_float(payload, "speed", positive=True) or 1.0
    if not 0.25 <= speed <= 4.0:
        raise TtsRequestValidationError("speed must be between 0.25 and 4.0")
    token_count = _optional_int(payload, "token_count", minimum=1)
    duration = _optional_int(payload, "duration_tokens", minimum=1)
    if token_count is not None and duration is not None and token_count != duration:
        raise TtsRequestValidationError("token_count and duration_tokens conflict")
    top_p = _optional_float(payload, "top_p", positive=True)
    if top_p is not None and top_p > 1:
        raise TtsRequestValidationError("top_p must be <= 1")
    sampling = TtsSamplingParams(
        max_new_tokens=_optional_int(payload, "max_new_tokens", minimum=1),
        duration_tokens=duration if duration is not None else token_count,
        temperature=_optional_float(payload, "temperature", positive=True),
        top_p=top_p,
        top_k=_optional_int(payload, "top_k", minimum=0),
        repetition_penalty=_optional_float(
            payload, "repetition_penalty", positive=True
        ),
        seed=_optional_int(payload, "seed", minimum=0),
    )
    model_specific = {key: payload[key] for key in set(model_fields) & set(payload)}
    model_specific.update({key: payload[key] for key in unknown})
    return TtsRequest(
        text=text or "",
        model_family=str(model_family),
        mode=mode,
        task_type=task_type,
        model=clean_text(payload.get("model"), "model"),
        voice=clean_text(payload.get("voice"), "voice"),
        language=clean_text(payload.get("language"), "language") or "Auto",
        instructions=clean_text(payload.get("instructions"), "instructions"),
        references=_references(payload),
        response_format=response_format,
        speed=speed,
        stream=stream,
        stream_format=stream_format,
        initial_codec_chunk_frames=_optional_int(
            payload, "initial_codec_chunk_frames", minimum=0
        ),
        split_granularity=granularity,
        max_segment_chars=_optional_int(payload, "max_segment_chars", minimum=0) or 0,
        sampling=sampling,
        extra=model_specific,
    )


__all__ = [
    "TtsRequestValidationError",
    "clean_text",
    "parse_tts_request",
    "request_payload",
]
