# SPDX-License-Identifier: Apache-2.0
"""Small graph/MemoryManager boundary shared by split diffusion Roles."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from omni_flow.control_flow.protocol.ids import RequestKey


class GraphIOError(ValueError):
    """Raised when graph values cannot be resolved or published safely."""


def unwrap_singleton(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def resolve_role_inputs(role: object, input_params: Mapping[str, Any]) -> dict[str, Any]:
    manager = getattr(role, "memory_manager", None)
    getter = getattr(manager, "get_real_tensor", None)
    if not callable(getter):
        raise GraphIOError("role MemoryManager cannot resolve graph inputs")
    try:
        value = getter(input_params, flatten=True)
    except TypeError:
        value = getter(input_params)
    if isinstance(value, list):
        if not all(isinstance(group, Mapping) for group in value):
            raise GraphIOError("flattened role inputs must contain mappings")
        value = {key: item for group in value for key, item in group.items()}
    if not isinstance(value, Mapping):
        raise GraphIOError("role input must resolve to a mapping")
    return {str(key): unwrap_singleton(item) for key, item in value.items()}


def parse_json_value(value: Any, name: str) -> dict[str, Any] | list[Any]:
    value = unwrap_singleton(value)
    if isinstance(value, (dict, list)):
        return value
    try:
        result = json.loads(str(value))
    except (TypeError, json.JSONDecodeError) as exc:
        raise GraphIOError(f"{name} must be JSON") from exc
    if not isinstance(result, (dict, list)):
        raise GraphIOError(f"{name} must be a JSON object or array")
    return result


def request_key_from_meta(meta: object) -> RequestKey:
    session_id = str(getattr(meta, "session_id", "") or "")
    gc_id = str(getattr(meta, "gc_id", "") or "")
    if not session_id or not gc_id:
        raise GraphIOError("graph request requires session_id and gc_id")
    return RequestKey(session_id, gc_id)


def publish_role_outputs(
    role: object,
    meta: object,
    values: Mapping[str, Any],
) -> dict[str, Any]:
    """Copy tensor results to MM-owned CPU buffers and wrap the graph frame."""

    manager = getattr(role, "memory_manager", None)
    if manager is None:
        raise GraphIOError("role has no MemoryManager")
    session_id = str(getattr(meta, "session_id", "") or "")
    gc_id = str(getattr(meta, "gc_id", "") or "")
    if not session_id or not gc_id:
        raise GraphIOError("graph output requires session_id and gc_id")
    create = getattr(manager, "create_output", None)
    wrap = getattr(manager, "wrap_output_for_return", None)
    frame: dict[str, Any] = {}

    for name, value in values.items():
        tensor_like = all(
            callable(getattr(value, method, None))
            for method in ("detach", "cpu", "contiguous")
        ) and hasattr(value, "shape") and hasattr(value, "dtype")
        if tensor_like and callable(create):
            source = value.detach().cpu().contiguous()
            target = create(
                name,
                req_id=gc_id,
                session_id=session_id,
                shape=tuple(source.shape),
                dtype=source.dtype,
                device="cpu",
            )
            target.copy_(source)
            frame[name] = target
        else:
            frame[name] = value
    wrapped = wrap(frame) if callable(wrap) else frame
    if not isinstance(wrapped, Mapping):
        raise GraphIOError("MemoryManager output wrapper must return a mapping")
    return dict(wrapped)


__all__ = (
    "GraphIOError",
    "parse_json_value",
    "publish_role_outputs",
    "request_key_from_meta",
    "resolve_role_inputs",
    "unwrap_singleton",
)
