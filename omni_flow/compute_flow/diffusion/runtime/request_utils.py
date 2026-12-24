# SPDX-License-Identifier: Apache-2.0
"""Shared request-value coercion helpers for Diffusion V2 graph Roles."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from omni_flow.compute_flow.utils.graph_io import unwrap_singleton as unwrap_single


def as_json_mapping(value: Any, *, field_name: str = "diffusion_params") -> dict[str, Any]:
    """Normalize a mapping or JSON-encoded object into a plain ``dict``."""

    value = unwrap_single(value)
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{field_name} must be a JSON object") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping or JSON object")
    return dict(value)


def as_int_tuple(
    value: Any,
    *,
    select_first: bool = False,
    field_name: str = "token_ids",
) -> tuple[int, ...]:
    """Normalize a 1D integer sequence (or JSON array) into a tuple of ints."""

    if value is None:
        return ()
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{field_name} must be a JSON array") from exc
    while (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], (list, tuple))
    ):
        value = value[0]
    if (
        select_first
        and isinstance(value, (list, tuple))
        and value
        and isinstance(value[0], (list, tuple))
    ):
        value = value[0]
    if hasattr(value, "detach") and hasattr(value, "reshape"):
        return tuple(int(item) for item in value.detach().cpu().reshape(-1).tolist())
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{field_name} must be a sequence")
    return tuple(int(item) for item in value)


def as_int_rows(
    value: Any,
    *,
    field_name: str = "token_rows",
) -> tuple[tuple[int, ...], ...]:
    """Normalize a 2D integer matrix (or JSON array) into a tuple of int rows."""

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{field_name} must be a JSON array") from exc
    while (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], (list, tuple))
        and value[0]
        and isinstance(value[0][0], (list, tuple))
    ):
        value = value[0]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field_name} must be a non-empty sequence of rows")
    if not isinstance(value[0], (list, tuple)):
        return (tuple(int(item) for item in value),)
    return tuple(tuple(int(item) for item in row) for row in value)


def coalesce_tensor(value: Any, *, name: str) -> Any:
    """Coalesce a tensor or list of tensors along dim=0."""

    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, list) and value and all(
        isinstance(item, torch.Tensor) for item in value
    ):
        return value[0] if len(value) == 1 else torch.cat(value, dim=0)
    raise ValueError(f"{name} must be a tensor or non-empty list of tensors")


__all__ = (
    "as_int_rows",
    "as_int_tuple",
    "as_json_mapping",
    "coalesce_tensor",
    "unwrap_single",
)
