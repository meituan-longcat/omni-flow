"""Explicit storage declarations for generic encoder outputs."""

from __future__ import annotations

from typing import Any

import torch

_OUTPUT_DEVICE_ATTR = "__omni_flow_output_device__"


def declare_output(tensor: torch.Tensor, *, device: Any) -> torch.Tensor:
    """Declare where a generic encoder result must be published."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"encoder output must be a torch.Tensor, got {type(tensor)!r}")
    setattr(tensor, _OUTPUT_DEVICE_ATTR, str(device))
    return tensor


def declared_output_device(tensor: torch.Tensor) -> str | None:
    return getattr(tensor, _OUTPUT_DEVICE_ATTR, None)


def preserve_output_declaration(
    source: torch.Tensor, result: torch.Tensor
) -> torch.Tensor:
    device = declared_output_device(source)
    return declare_output(result, device=device) if device is not None else result


def publication_device(memory_manager, tensor: torch.Tensor) -> str:
    """Adapt tensor metadata to the native publication placement contract."""
    from omni_flow_data_flow_v2_native import resolve_publication_device

    declared = declared_output_device(tensor)
    if declared is not None:
        target = torch.device(declared)
        if target.type != "cpu" and target.index is None:
            declared = f"{target.type}:{torch.get_device_module(target).current_device()}"
        elif target.type == "cpu":
            declared = "cpu"
    candidate = declared if declared is not None else str(tensor.device)
    try:
        return resolve_publication_device(
            str(tensor.device), declared,
            memory_manager.has_local_tmp_pool(candidate),
        )
    except ValueError as error:
        raise RuntimeError(str(error)) from error
