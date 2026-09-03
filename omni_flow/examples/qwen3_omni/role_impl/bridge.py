"""Validation helpers for the explicit Thinker-to-Talker graph contract."""

from __future__ import annotations

import json
from typing import Any, Mapping

import torch


BRIDGE_SCHEMA_VERSION = 2

BRIDGE_FIELDS = (
    "talker_prompt_ids",
    "talker_prompt_hidden_states",
    "talker_prompt_mrope_positions",
    "talker_input_ids",
    "bridge_sequence_no",
    "bridge_is_final",
    "bridge_generation_id",
    "talker_max_new_tokens",
    "talker_sampling_params",
    "talker_input_extra_infos",
)


def scalar(value: Any, *, name: str) -> Any:
    """Unwrap graph singleton/list/tensor scalar representations."""

    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar, got shape {tuple(value.shape)}")
        value = value.item()
    return value


def parse_json_mapping(value: Any, *, name: str) -> dict[str, Any]:
    value = scalar(value, name=name)
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping or JSON object")
    return dict(value)


def _rows(value: Any, *, name: str) -> int:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim == 0:
        raise ValueError(f"{name} must have a row dimension")
    return int(value.shape[0])


def _matrix_rows(value: Any, *, name: str) -> int:
    rows = _rows(value, name=name)
    if value.ndim != 2:
        raise ValueError(f"{name} must have shape [rows,hidden]")
    return rows


def normalize_bridge_frame(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one explicit bridge frame.

    The wire carries only request-varying tensors. Talker reconstructs normal
    text embeddings and fixed TTS special rows from its local model weights.
    Final frames may carry an empty token delta.
    """

    missing = [name for name in BRIDGE_FIELDS if name not in values]
    if missing:
        raise ValueError(f"Thinker bridge frame is missing fields: {missing}")

    sequence_no = int(scalar(values["bridge_sequence_no"], name="bridge_sequence_no"))
    if sequence_no < 0:
        raise ValueError("bridge_sequence_no must be >= 0")
    generation_id = str(
        scalar(values["bridge_generation_id"], name="bridge_generation_id")
    ).strip()
    if not generation_id:
        raise ValueError("bridge_generation_id cannot be empty")
    is_final = bool(scalar(values["bridge_is_final"], name="bridge_is_final"))
    phase = "final" if is_final else ("init" if sequence_no == 0 else "delta")

    input_ids = values["talker_input_ids"]
    if is_final and input_ids is None:
        row_count = 0
    else:
        row_count = _rows(input_ids, name="talker_input_ids")

    prompt_ids = values["talker_prompt_ids"]
    prompt_hidden_states = values["talker_prompt_hidden_states"]
    prompt_mrope = values["talker_prompt_mrope_positions"]
    if sequence_no == 0:
        if not isinstance(prompt_ids, torch.Tensor) or prompt_ids.numel() == 0:
            raise ValueError("bridge init requires non-empty talker_prompt_ids")
        prompt_rows = int(prompt_ids.numel())
        if (
            _matrix_rows(prompt_hidden_states, name="talker_prompt_hidden_states")
            != prompt_rows
        ):
            raise ValueError("talker_prompt_hidden_states rows do not match prompt IDs")
        if (
            not isinstance(prompt_mrope, torch.Tensor)
            or tuple(prompt_mrope.shape) != (prompt_rows, 3)
        ):
            raise ValueError("talker_prompt_mrope_positions must have shape [prompt,3]")
    elif any(value is not None for value in (prompt_ids, prompt_hidden_states, prompt_mrope)):
        raise ValueError("bridge delta/final frames must not repeat prompt tensors")
    return {
        **{name: values[name] for name in BRIDGE_FIELDS},
        "bridge_phase": phase,
        "bridge_sequence_no": sequence_no,
        "bridge_is_final": is_final,
        "bridge_generation_id": generation_id,
        "talker_max_new_tokens": int(
            scalar(values["talker_max_new_tokens"], name="talker_max_new_tokens")
        ),
        "talker_sampling_params": parse_json_mapping(
            values["talker_sampling_params"], name="talker_sampling_params"
        ),
        "talker_input_extra_infos": parse_json_mapping(
            values["talker_input_extra_infos"], name="talker_input_extra_infos"
        ),
        "bridge_row_count": row_count,
        "bridge_schema_version": BRIDGE_SCHEMA_VERSION,
    }


__all__ = [
    "BRIDGE_FIELDS",
    "BRIDGE_SCHEMA_VERSION",
    "normalize_bridge_frame",
    "parse_json_mapping",
    "scalar",
]
