"""MiniCPM-o request normalization and sentinel-based prompt assembly."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping


INPUT_MODALITIES = frozenset({"text", "image", "video", "audio"})
OUTPUT_MODALITIES = frozenset({"text", "audio"})
DEFAULT_OUTPUT_MODALITIES = ("text", "audio")
_MARKER_RE = re.compile(r"__OMNI_MINICPMO_(IMAGE|VIDEO|AUDIO)_(\d+)__")


@dataclass(frozen=True)
class MediaItem:
    modality: str
    index: int
    marker: str
    payload: Any
    role: str


@dataclass(frozen=True)
class PromptLayout:
    input_ids: list[int]
    media: tuple[MediaItem, ...]
    offsets: tuple[int, ...]
    reference_audio: Any | None


def normalize_output_modalities(value: Any) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_OUTPUT_MODALITIES
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("modalities must be a non-empty list")
    result: list[str] = []
    for item in value:
        name = str(item).strip().lower()
        if name not in OUTPUT_MODALITIES:
            raise ValueError(f"unsupported output modality {name!r}")
        if name not in result:
            result.append(name)
    return tuple(result)


def normalize_chat_request(body: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(body, Mapping):
        raise TypeError("chat request must be an object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    request = copy.deepcopy(dict(body))
    modalities = normalize_output_modalities(request.get("modalities"))
    request["modalities"] = list(modalities)
    sampling = dict(request.get("sampling_params") or {})
    for source, target in (
        ("max_tokens", "max_new_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        # OpenAI-compatible requests call this ``seed``; the embedded SGLang
        # SamplingParams constructor uses ``sampling_seed``.
        ("seed", "sampling_seed"),
        ("repetition_penalty", "repetition_penalty"),
    ):
        if source in request and target not in sampling:
            sampling[target] = request[source]
    sampling.setdefault("max_new_tokens", 2048)
    sampling.setdefault("temperature", 0.0)
    sampling.setdefault("top_p", 1.0)
    sampling.setdefault("top_k", -1)
    if "seed" in sampling and "sampling_seed" not in sampling:
        sampling["sampling_seed"] = sampling.pop("seed")
    sampling.setdefault("sampling_seed", 42)
    request["sampling_params"] = sampling
    extra = dict(request.get("input_extra_infos") or {})
    extra["output_modalities"] = list(modalities)
    extra["audio_enabled"] = "audio" in modalities
    tts_sampling = dict(
        request.get("tts_sampling_params") or extra.get("tts_sampling_params") or {}
    )
    allowed_tts_sampling = {
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "win_size",
        "min_p",
        "tau_r",
        "seed",
    }
    unknown = sorted(set(tts_sampling) - allowed_tts_sampling)
    if unknown:
        raise ValueError(f"unsupported tts_sampling_params: {unknown}")
    extra["tts_sampling_params"] = tts_sampling
    if "codec_chunk_frames" in request:
        extra["codec_chunk_frames"] = int(request["codec_chunk_frames"])
    request["input_extra_infos"] = extra
    return request


def _content_payload(chunk: Mapping[str, Any], modality: str) -> Any:
    value = chunk.get(f"{modality}_url", chunk.get(modality))
    if value is None:
        raise ValueError(f"{modality} content is missing its payload")
    return value


def messages_with_sentinels(
    messages: list[Mapping[str, Any]],
) -> tuple[list[dict], tuple[MediaItem, ...]]:
    rendered: list[dict] = []
    media: list[MediaItem] = []
    counts = {"image": 0, "video": 0, "audio": 0}
    for message in messages:
        role = str(message.get("role") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"unsupported message role {role!r}")
        content = message.get("content", "")
        if content is None and message.get("tool_calls"):
            content = ""
        if isinstance(content, str):
            rendered.append({**message, "role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ValueError("message content must be a string or list")
        parts: list[str] = []
        for chunk in content:
            if not isinstance(chunk, Mapping):
                raise ValueError("multimodal content items must be objects")
            kind = str(chunk.get("type") or "")
            if kind == "text":
                parts.append(str(chunk.get("text") or ""))
                continue
            modality = kind.removesuffix("_url")
            if modality not in {"image", "video", "audio"}:
                raise ValueError(f"unsupported content type {kind!r}")
            index = counts[modality]
            counts[modality] += 1
            marker = f"__OMNI_MINICPMO_{modality.upper()}_{index}__"
            media.append(
                MediaItem(
                    modality=modality,
                    index=index,
                    marker=marker,
                    payload=_content_payload(chunk, modality),
                    role=role,
                )
            )
            parts.append(marker)
        rendered.append({**message, "role": role, "content": "".join(parts)})
    return rendered, tuple(media)


def build_prompt_layout(
    tokenizer: Any,
    messages: list[Mapping[str, Any]],
    *,
    audio_enabled: bool,
    history_continuation: bool = False,
    template_kwargs: Mapping[str, Any] | None = None,
) -> PromptLayout:
    """Render the chat template while replacing each medium with one source row.

    ``join_input`` later replaces that row by the variable-length external
    encoder output.  Unique sentinels preserve modality identity even though
    MiniCPM-o uses the same ``<unk>`` id for all media embeddings.
    """

    sentinel_messages, media = messages_with_sentinels(messages)
    rendered = tokenizer.apply_chat_template(
        sentinel_messages,
        tokenize=False,
        add_generation_prompt=True,
        **{**dict(template_kwargs or {}), "use_tts_template": audio_enabled, "enable_thinking": False},
    )
    if history_continuation:
        # Official streaming_prefill closes the generated assistant turn
        # before opening the next user turn. The sampled <|tts_eos|> is
        # already retained by Thinker history because no_stop_trim is enabled.
        rendered = "<|im_end|>\n" + rendered
    if audio_enabled and "<|tts_bos|>" not in rendered:
        raise RuntimeError("MiniCPM-o official chat template did not emit <|tts_bos|>")

    marker_map = {item.marker: item for item in media}
    ids: list[int] = []
    ordered_media: list[MediaItem] = []
    offsets: list[int] = []
    cursor = 0
    unk_id = int(getattr(tokenizer, "unk_token_id", 128244) or 128244)
    for match in _MARKER_RE.finditer(rendered):
        ids.extend(
            tokenizer.encode(rendered[cursor : match.start()], add_special_tokens=False)
        )
        marker = match.group(0)
        item = marker_map.get(marker)
        if item is None:
            raise RuntimeError(f"chat template produced unknown marker {marker}")
        offsets.append(len(ids))
        ids.append(unk_id)
        ordered_media.append(item)
        cursor = match.end()
    ids.extend(tokenizer.encode(rendered[cursor:], add_special_tokens=False))
    if len(ordered_media) != len(media):
        missing = sorted(set(marker_map) - {item.marker for item in ordered_media})
        raise ValueError(f"chat template dropped multimodal markers: {missing}")
    reference_audio = next(
        (
            item.payload
            for item in ordered_media
            if item.modality == "audio" and item.role == "system"
        ),
        None,
    )
    return PromptLayout(ids, tuple(ordered_media), tuple(offsets), reference_audio)


def content_hash(payload: Any, *, modality: str) -> int:
    from omni_flow.compute_flow.encoder.cache import normalize_cache_json_value, UNSUPPORTED_CACHE_VALUE
    identity = normalize_cache_json_value(payload)
    if identity is not UNSUPPORTED_CACHE_VALUE:
        payload = identity
    if isinstance(payload, str):
        raw = payload.encode("utf-8")
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
    else:
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.blake2b(modality.encode() + b"\0" + raw, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF


__all__ = [
    "MediaItem",
    "PromptLayout",
    "build_prompt_layout",
    "content_hash",
    "messages_with_sentinels",
    "normalize_chat_request",
    "normalize_output_modalities",
]
