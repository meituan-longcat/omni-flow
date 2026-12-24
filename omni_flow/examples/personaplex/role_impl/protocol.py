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
    # SDK compatibility view; all validation and frame semantics execute in Rust.
    from omni_flow.control_flow import native
    frame = native().RustImplementation("personaplex.prepare_request").transform(
        {"input_request": value, "session_id": session_id})
    return DuplexFrameRequest(
        audio=frame["audio"], sequence_no=frame["frame_sequence_no"],
        operation=frame["operation"], requested_prefill=frame["requested_prefill"],
        prompt_token_ids=tuple(frame["prompt_token_ids"]),
        generation_id=frame["generation_id"], session_final=frame["session_final"],
        sampling_params=json.loads(frame["sampling_params"]),
        extra=json.loads(frame["input_extra_infos"]),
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
