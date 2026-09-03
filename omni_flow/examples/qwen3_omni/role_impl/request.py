"""OpenAI request normalization shared by Entry and Thinker."""

from __future__ import annotations

import copy
from typing import Any, Mapping


INPUT_MODALITIES = frozenset({"text", "image", "video", "audio"})
OUTPUT_MODALITIES = frozenset({"text", "audio"})
DEFAULT_OUTPUT_MODALITIES = ("text", "audio")


def normalize_output_modalities(value: Any) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_OUTPUT_MODALITIES
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("modalities must be a non-empty list")
    normalized: list[str] = []
    for item in value:
        name = str(item).strip().lower()
        if name not in OUTPUT_MODALITIES:
            raise ValueError(
                f"unsupported output modality {name!r}; expected text and/or audio"
            )
        if name not in normalized:
            normalized.append(name)
    return tuple(normalized)


def normalize_chat_request(body: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise TypeError("chat request must be a JSON object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(f"messages[{index}] must be an object")
        if str(message.get("role") or "") not in {
            "system",
            "user",
            "assistant",
            "tool",
        }:
            raise ValueError(f"messages[{index}] has an unsupported role")

    request = copy.deepcopy(dict(body))
    modalities = normalize_output_modalities(request.get("modalities"))
    request["modalities"] = list(modalities)
    request["stream"] = bool(request.get("stream", False))

    sampling = dict(request.get("sampling_params") or {})
    aliases = {
        "max_tokens": "max_new_tokens",
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "seed": "seed",
        "repetition_penalty": "repetition_penalty",
    }
    for source, target in aliases.items():
        if source in request and target not in sampling:
            sampling[target] = request[source]
    sampling.setdefault("max_new_tokens", 2048)
    request["sampling_params"] = sampling

    extra = dict(request.get("input_extra_infos") or {})
    voice = request.get("voice", request.get("speaker"))
    extra.update(
        {
            "output_modalities": list(modalities),
            "audio_enabled": "audio" in modalities,
            "text_enabled": "text" in modalities,
            "voice": voice,
            # The Talker role consumes this normalized spelling.
            "speaker": voice,
        }
    )
    request["input_extra_infos"] = extra
    return request


__all__ = [
    "DEFAULT_OUTPUT_MODALITIES",
    "INPUT_MODALITIES",
    "OUTPUT_MODALITIES",
    "normalize_chat_request",
    "normalize_output_modalities",
]
