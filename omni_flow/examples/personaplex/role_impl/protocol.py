"""Pure request validation for the frame-clocked PersonaPlex graph."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping


FRAME_SAMPLES = 1920
SAMPLE_RATE = 24000
CODEBOOKS = 8
USER_CODES_KEY = "moshi_user_codes"
MODEL_CODES_KEY = "moshi_model_codes"
AUDIO_CODES_KEY = "audio_codes"
VALID_OPERATIONS = frozenset({"open", "frame", "flush", "reset"})


@dataclass(frozen=True)
class DuplexFrameRequest:
    audio: Any
    sequence_no: int
    operation: str
    requested_prefill: bool
    prompt_token_ids: tuple[int, ...]
    generation_id: str
    session_final: bool
    sampling_params: dict[str, Any]
    extra: dict[str, Any]


def request_object(value: Any) -> Mapping[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError("input_request must be a JSON object")
    return value


def normalize_request(value: Any, *, session_id: str) -> DuplexFrameRequest:
    raw = request_object(value)
    sequence_no = int(raw.get("sequence_no", 0))
    if sequence_no < 0:
        raise ValueError("sequence_no must be >= 0")
    operation = str(raw.get("operation") or ("open" if sequence_no == 0 else "frame"))
    if operation not in VALID_OPERATIONS:
        raise ValueError(f"unsupported operation {operation!r}")
    if operation in {"open", "reset"} and sequence_no != 0:
        raise ValueError(f"operation={operation!r} requires sequence_no=0")
    requested_prefill = bool(raw.get("prefill", operation in {"open", "reset"}))
    prompt_ids = tuple(int(item) for item in (raw.get("prompt_token_ids") or ()))
    generation_id = str(raw.get("generation_id") or session_id)
    if not generation_id:
        raise ValueError("generation_id cannot be empty")
    audio = raw.get("audio")
    if audio is None:
        # A flush is a real successor frame.  Supplying silence here preserves
        # the same encoder clock instead of inventing a decoder-only shortcut.
        if operation == "flush":
            audio = [0.0] * FRAME_SAMPLES
        else:
            raise ValueError("frame request requires 24 kHz mono PCM in 'audio'")
    sampling = dict(raw.get("sampling_params") or {})
    sampling["max_new_tokens"] = 1
    # Match Moshiko LMGen defaults for the temporal text stream. Audio uses
    # its own 0.8 / top-k 250 policy inside the DepFormer.
    sampling.setdefault("temperature", 0.7)
    sampling.setdefault("top_k", 25)
    extra = dict(raw.get("input_extra_infos") or {})
    for key in ("persona", "voice", "text_prompt", "voice_prompt"):
        if raw.get(key) is not None:
            extra[key] = raw[key]
    return DuplexFrameRequest(
        audio=audio,
        sequence_no=sequence_no,
        operation=operation,
        requested_prefill=requested_prefill,
        prompt_token_ids=prompt_ids,
        generation_id=generation_id,
        session_final=bool(raw.get("session_final", operation == "flush")),
        sampling_params=sampling,
        extra=extra,
    )


__all__ = [
    "CODEBOOKS",
    "AUDIO_CODES_KEY",
    "DuplexFrameRequest",
    "FRAME_SAMPLES",
    "MODEL_CODES_KEY",
    "SAMPLE_RATE",
    "USER_CODES_KEY",
    "normalize_request",
    "request_object",
]
