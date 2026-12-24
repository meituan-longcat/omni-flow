# SPDX-License-Identifier: Apache-2.0
"""Unified multi-accelerator operator backend registry for OmniFlow ops.

Follows the same registration pattern as ``utils/device.py`` and
``utils/modeling/attention.py``: CUDA Triton kernels remain built-in defaults,
while Ascend NPU (AscendC / ``torch_npu``) or custom vendor kernels can register
per-op, per-device-type implementations without modifying business callers.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import torch

_OP_BACKENDS: Dict[Tuple[str, str], Callable[..., Any]] = {}


def _normalize_device_type(device: str | torch.device) -> str:
    dtype_attr = getattr(device, "type", None)
    if isinstance(dtype_attr, str):
        return dtype_attr.strip().lower()
    return str(device).strip().split(":", 1)[0].lower()


def register_op_backend(
    op_name: str,
    device_type: str,
    impl: Callable[..., Any] | None = None,
    *,
    replace: bool = True,
):
    """Register a device-specific implementation for one shared OmniFlow op."""

    op_key = str(op_name).strip().lower()
    dev_key = _normalize_device_type(device_type)
    if not op_key or not dev_key:
        raise ValueError("op_name and device_type must be non-empty strings")

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not callable(fn):
            raise TypeError(f"op backend for ({op_key!r}, {dev_key!r}) must be callable")
        key = (op_key, dev_key)
        if key in _OP_BACKENDS and not replace:
            raise ValueError(f"op backend {key!r} is already registered")
        _OP_BACKENDS[key] = fn
        return fn

    return decorator(impl) if impl is not None else decorator


def unregister_op_backend(op_name: str, device_type: str) -> None:
    """Remove a previously registered op backend (primarily for tests)."""
    _OP_BACKENDS.pop((str(op_name).strip().lower(), _normalize_device_type(device_type)), None)


def resolve_op_backend(
    op_name: str, device: str | torch.device
) -> Callable[..., Any] | None:
    """Return the registered device-specific implementation for ``op_name``, if any."""
    return _OP_BACKENDS.get((str(op_name).strip().lower(), _normalize_device_type(device)))


def registered_op_backends() -> tuple[tuple[str, str], ...]:
    """Return all registered ``(op_name, device_type)`` pairs in sorted order."""
    return tuple(sorted(_OP_BACKENDS))


__all__ = (
    "register_op_backend",
    "registered_op_backends",
    "resolve_op_backend",
    "unregister_op_backend",
)
