# SPDX-License-Identifier: Apache-2.0
"""SmolVLA action-chunk projection for the stage-free Diffusion V2 path."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from omni_flow.compute_flow.diffusion_v2.migration import (
    MigrationWave,
    ModelMigrationSpec,
    PrefixStrategy,
    build_migration_config,
    build_migration_program,
)
from omni_flow.compute_flow.diffusion_v2.solvers.flow_match import (
    build_flow_match_schedule,
)


MIGRATION_SPEC = ModelMigrationSpec(
    "smolvla",
    MigrationWave.VIDEO_VLA,
    ("action_chunk",),
    ("cond",),
    PrefixStrategy.EXTERNAL_ALL_BRANCHES,
    "smolvla_action_expert",
    "action",
    current_attention="causal",
    cache_dit=False,
    supports_physical_batching=True,
    supports_mixed_timestep_batching=True,
)


@dataclass(frozen=True, slots=True)
class SmolVLAActionChunkContract:
    """One causal Action Expert suffix over an immutable VLM prefix."""

    current_tokens: int
    current_bidirectional: bool = False
    prefix_causal: bool = True
    publish_prefix_kv: bool = False

    def __post_init__(self) -> None:
        if self.current_tokens <= 0:
            raise ValueError("SmolVLA action chunk must contain tokens")

    @property
    def admission_tokens(self) -> int:
        return self.current_tokens


def _one(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _object(value: Any, field: str) -> dict[str, Any]:
    value = _one(value)
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    try:
        parsed = json.loads(str(value))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{field} must be a JSON object") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field} must be a JSON object")
    return parsed


def build_smolvla_program():
    return build_migration_program(MIGRATION_SPEC)


def build_smolvla_runtime_config(**overrides):
    # SmolVLA intentionally disables Cache-DiT, so no layer scan is required.
    return build_migration_config(MIGRATION_SPEC, module_names=(), **overrides)


def build_smolvla_schedule(num_steps: int):
    return build_flow_match_schedule(num_steps, shift=1.0)


def build_smolvla_action_chunk_contract(
    *, chunk_tokens: int
) -> SmolVLAActionChunkContract:
    # This is intentionally not SemanticChunkProfile: the checkpoint's Action
    # Expert suffix is causal within the current chunk.
    return SmolVLAActionChunkContract(chunk_tokens)


def project_smolvla_request(
    input_params: Mapping[str, Any],
    *,
    default_num_steps: int,
    chunk_size: int,
    action_width: int,
) -> dict[str, Any]:
    prefix_len = int(_one(input_params.get("prefix_len", 0)))
    if prefix_len <= 0:
        raise ValueError("SmolVLA prefix_len must be positive")
    raw_hashes = _one(input_params.get("prefix_hash_ids"))
    if isinstance(raw_hashes, str):
        raw_hashes = json.loads(raw_hashes)
    if isinstance(raw_hashes, (str, bytes)) or not isinstance(raw_hashes, Sequence):
        raise ValueError("SmolVLA prefix_hash_ids must be a sequence")
    prefix_hash_ids = tuple(int(value) for value in raw_hashes)
    if len(prefix_hash_ids) != prefix_len:
        raise ValueError(
            "SmolVLA prefix hash count mismatch: "
            f"{len(prefix_hash_ids)} != {prefix_len}"
        )
    raw_valid = _one(input_params.get("prefix_valid_mask"))
    if isinstance(raw_valid, str):
        raw_valid = json.loads(raw_valid)
    if isinstance(raw_valid, (str, bytes)) or not isinstance(raw_valid, Sequence):
        raise ValueError("SmolVLA prefix_valid_mask must be a sequence")
    prefix_valid_mask = tuple(bool(value) for value in raw_valid)
    if len(prefix_valid_mask) != prefix_len:
        raise ValueError(
            "SmolVLA prefix valid-mask length mismatch: "
            f"{len(prefix_valid_mask)} != {prefix_len}"
        )
    diffusion = _object(input_params.get("diffusion_params"), "diffusion_params")
    num_steps = int(diffusion.get("num_steps") or default_num_steps)
    if num_steps <= 0:
        raise ValueError("SmolVLA num_steps must be positive")
    if chunk_size <= 0 or action_width <= 0:
        raise ValueError("SmolVLA action shape must be positive")
    return {
        "prefix_len": prefix_len,
        "prefix_hash_ids": prefix_hash_ids,
        "prefix_valid_mask": prefix_valid_mask,
        "action_seed": int(_one(input_params.get("action_seed", 0))),
        "num_steps": num_steps,
        "chunk_size": int(chunk_size),
        "action_width": int(action_width),
        "decode_context": str(_one(input_params.get("decode_context", "{}"))),
        "diffusion_params": diffusion,
    }


def plan_smolvla_prefix_branches(
    request: Mapping[str, Any], *, session_id: str
) -> tuple[dict[str, Any], ...]:
    return (
        {
            "name": "cond",
            "model_branch": "smolvla_action",
            "prefix_len": int(request["prefix_len"]),
            "prefix_hash_ids": tuple(request["prefix_hash_ids"]),
            "session_id": session_id,
        },
    )


__all__ = (
    "MIGRATION_SPEC",
    "SmolVLAActionChunkContract",
    "build_smolvla_action_chunk_contract",
    "build_smolvla_program",
    "build_smolvla_runtime_config",
    "build_smolvla_schedule",
    "plan_smolvla_prefix_branches",
    "project_smolvla_request",
)
