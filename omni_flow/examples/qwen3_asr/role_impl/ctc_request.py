"""Qwen3 timestamp request and graph transport contracts.

The endpoint is shared with CTC users, but Qwen3 uses a separate forced aligner.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

_LANGUAGES = {
    "zh": "Chinese", "cn": "Chinese", "en": "English", "yue": "Cantonese",
    "ar": "Arabic", "de": "German", "fr": "French", "es": "Spanish",
    "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean",
    "ru": "Russian", "th": "Thai", "vi": "Vietnamese", "ja": "Japanese",
    "tr": "Turkish", "hi": "Hindi", "ms": "Malay", "nl": "Dutch",
    "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish",
    "cs": "Czech", "fil": "Filipino", "fa": "Persian", "el": "Greek",
    "hu": "Hungarian", "mk": "Macedonian", "ro": "Romanian",
}
SUPPORTED_ALIGNMENT_LANGUAGES = frozenset({
    "Chinese", "English", "Cantonese", "French", "German", "Italian",
    "Japanese", "Korean", "Portuguese", "Russian", "Spanish",
})
_PREFIX = "qwen3-asr-timestamps-json:"


def normalize_language(value: Any = None) -> str:
    """Keep the existing English default; accept official names and short codes."""

    if value is None or value == "":
        return "English"
    if not isinstance(value, str):
        raise ValueError("language must be a string")
    key = value.strip().lower()
    names = {name.lower(): name for name in _LANGUAGES.values()}
    language = _LANGUAGES.get(key) or names.get(key)
    if language is None:
        raise ValueError(f"Unsupported Qwen3-ASR language: {value!r}")
    return language


def timestamp_request_fields(request: Mapping[str, Any]) -> dict[str, Any]:
    """Accept OmniFlow's flag and the official spelling, without ambiguity."""

    extra = request.get("input_extra_infos")
    containers = (request, extra) if isinstance(extra, Mapping) else (request,)
    flags = [
        source[key]
        for source in containers
        for key in ("return_timestamps", "return_time_stamps")
        if key in source and source[key] is not None
    ]
    if any(not isinstance(flag, bool) for flag in flags):
        raise ValueError("return_timestamps must be a JSON boolean")
    if flags and any(flag != flags[0] for flag in flags):
        raise ValueError("conflicting timestamp request flags")
    requested = flags[0] if flags else False
    language = normalize_language(request.get("language"))
    if requested and language not in SUPPORTED_ALIGNMENT_LANGUAGES:
        raise ValueError(f"Qwen3-ForcedAligner does not support {language}")
    return {"return_timestamps": requested, "alignment_language": language}


def unwrap_single(value: Any) -> Any:
    """Unwrap graph fan-in containers, retaining tensors and rejecting multiples."""

    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return value


def encode_timestamps(items: list[dict[str, Any]]) -> str:
    """Transport as one scalar, avoiding nested graph tensor interpretation."""

    return _PREFIX + json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def decode_timestamps(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, str) or not value.startswith(_PREFIX):
        raise ValueError("invalid Qwen3 timestamp payload")
    items = json.loads(value[len(_PREFIX):])
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError("Qwen3 timestamps must be a list of objects")
    return items

