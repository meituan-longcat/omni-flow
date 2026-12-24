# SPDX-License-Identifier: Apache-2.0
"""Model-independent Graph/MemoryManager boundary for split compute Roles."""

from __future__ import annotations

import inspect
import json
import os
import re
from collections.abc import Mapping
from typing import Any

from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.calls import adapter_call

from .resource_program import resource_program


def _memory_call(manager, name, *args, **kwargs):
    return adapter_call(manager, name, *args, **kwargs)


class GraphIOError(ValueError):
    """Raised when graph values cannot be resolved or published safely."""


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename_component(value: Any, *, default: str) -> str:
    """Sanitize untrusted request identifiers (session_id/gc_id) for safe filenames."""
    text = str(value or "").strip()
    if not text:
        return default
    cleaned = _SAFE_FILENAME_RE.sub("_", text).strip("._-")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    return cleaned or default


def resolve_safe_output_path(
    output_dir: str | None,
    filename: str,
    *,
    ext: str,
    preserve_relative_when_no_dir: bool = False,
) -> str:
    """Resolve a decoder output file path while preventing relative path traversal."""
    name = str(filename or "").strip()
    if not name:
        raise ValueError("output filename must be non-empty")
    if ext and not name.lower().endswith(ext.lower()):
        name = f"{name}{ext}"
    if os.path.isabs(name):
        return os.path.abspath(name)
    if not output_dir:
        normalized = os.path.normpath(name)
        if normalized in (".", "..") or normalized.startswith(".." + os.sep) or os.path.isabs(normalized):
            raise ValueError(f"output filename {filename!r} contains disallowed traversal")
        return normalized if preserve_relative_when_no_dir else os.path.abspath(normalized)
    base_dir = os.path.abspath(output_dir)
    resolved = os.path.abspath(os.path.join(base_dir, name))
    try:
        common = os.path.commonpath([base_dir, resolved])
    except ValueError as exc:
        raise ValueError(f"output filename {filename!r} escapes output_dir {output_dir!r}") from exc
    if common != base_dir or resolved == base_dir:
        raise ValueError(f"output filename {filename!r} escapes output_dir {output_dir!r}")
    return resolved


def unwrap_singleton(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def parse_optional_json_mapping(
    value: Any,
    *,
    name: str = "metadata",
    allow_none: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    """Unwrap and parse a mapping or JSON object string into a plain dict."""
    value = unwrap_singleton(value)
    if value is None and allow_none:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, Mapping):
        return dict(value)
    if not strict:
        return {}
    raise TypeError(f"{name} must be a JSON object")


@resource_program
def resolve_role_inputs(role: object, input_params: Mapping[str, Any]) -> dict[str, Any]:
    manager = getattr(role, "memory_manager", None)
    getter = getattr(manager, "get_real_tensor_async", None) or getattr(manager, "get_real_tensor", None)
    if not callable(getter):
        raise GraphIOError("role MemoryManager cannot resolve graph inputs")
    kwargs = {"flatten": True}
    try:
        signature = inspect.signature(getter)
    except (TypeError, ValueError):
        # Native callables without inspectable signatures use the modern ABI
        # exactly once; an exception from their body must never replay work.
        pass
    else:
        try:
            signature.bind(input_params, **kwargs)
        except TypeError:
            signature.bind(input_params)
            kwargs = {}
    value = yield _memory_call(manager, "get_real_tensor", input_params, **kwargs)
    if isinstance(value, list):
        if not all(isinstance(group, Mapping) for group in value):
            raise GraphIOError("flattened role inputs must contain mappings")
        value = {key: item for group in value for key, item in group.items()}
    if not isinstance(value, Mapping):
        raise GraphIOError("role input must resolve to a mapping")
    return {str(key): unwrap_singleton(item) for key, item in value.items()}


resolve_role_inputs_async = resolve_role_inputs.asynchronous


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


@resource_program
def publish_role_outputs(role: object, meta: object,
                         values: Mapping[str, Any]) -> dict[str, Any]:
    """Persist tensor results in MM-owned buffers; Role publishes the frame."""
    manager = getattr(role, "memory_manager", None)
    if manager is None:
        raise GraphIOError("role has no MemoryManager")
    session_id = str(getattr(meta, "session_id", "") or "")
    gc_id = str(getattr(meta, "gc_id", "") or "")
    if not session_id or not gc_id:
        raise GraphIOError("graph output requires session_id and gc_id")
    create = getattr(manager, "create_output_async", None) or getattr(manager, "create_output", None)
    create_many = getattr(manager, "create_outputs_async", None) or getattr(manager, "create_outputs", None)
    frame: dict[str, Any] = {}
    tensor_items: list[tuple[str, Any]] = []
    for name, value in values.items():
        tensor_like = (
            all(callable(getattr(value, method, None)) for method in ("detach", "cpu", "contiguous"))
            and hasattr(value, "shape")
            and hasattr(value, "dtype")
        )
        if tensor_like and callable(create):
            tensor_items.append((name, value.detach()))
        else:
            frame[name] = value
    if len(tensor_items) > 1 and callable(create_many):
        specs = [
            {
                "param_name": name,
                "req_id": gc_id,
                "session_id": session_id,
                "shape": tuple(source.shape),
                "dtype": source.dtype,
                "device": "cpu",
            }
            for name, source in tensor_items
        ]
        targets = yield _memory_call(manager, "create_outputs", specs)
        for (name, source), target in zip(tensor_items, targets, strict=True):
            target.copy_(source)
            frame[name] = target
    else:
        for name, source in tensor_items:
            target = yield _memory_call(
                manager,
                "create_output",
                name,
                req_id=gc_id,
                session_id=session_id,
                shape=tuple(source.shape),
                dtype=source.dtype,
                device="cpu",
            )
            target.copy_(source)
            frame[name] = target
    return frame


publish_role_outputs_async = publish_role_outputs.asynchronous


__all__ = ("GraphIOError", "parse_json_value", "parse_optional_json_mapping", "publish_role_outputs",
           "request_key_from_meta", "resolve_role_inputs", "resolve_safe_output_path",
           "sanitize_filename_component", "unwrap_singleton",
           "resolve_role_inputs_async", "publish_role_outputs_async", "copy_output_tensors_async")


async def copy_output_tensors_async(outputs, sources):
    """Copy on the caller's CUDA context and join the actual producer fence."""
    from omni_flow.data_flow.client.resources import copy_output_tensors_for_publication
    from .resource_program import invoke_compute_async
    await invoke_compute_async(copy_output_tensors_for_publication, (outputs, sources))
