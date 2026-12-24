"""Shared setup and execution helpers for Engine-backed and Resident direct forward.

Consolidates device topology validation, Flow-Euler schedule parsing/looping,
and packed tensor validation shared by ``external_forward*`` and ``resident_*``.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple
import torch

from omni_flow.compute_flow.llm.resident_forward_spec import (
    FLOW_EULER_DELTAS_KEY,
    FLOW_EULER_MODEL_INPUT_KEY,
    FLOW_EULER_MODEL_TIMESTEP_KEY,
    FLOW_EULER_SIGMAS_KEY,
    FLOW_EULER_STATE_KEY,
)
from omni_flow.compute_flow.utils.flow_match import batched_flow_euler_step


def resolve_direct_forward_devices(
    *,
    server_args: Any,
    device_type: str,
    visible_devices: int,
    io_device: Any,
    output_rank: Any,
) -> Tuple[int, Tuple[torch.device, ...], int, torch.device]:
    """Validate and resolve TP devices, output rank, and IO device once at startup."""
    tp_size = int(getattr(server_args, "tp_size", 1) or 1)
    base_gpu_id = int(getattr(server_args, "base_gpu_id", 0) or 0)
    gpu_id_step = int(getattr(server_args, "gpu_id_step", 1) or 1)
    if gpu_id_step <= 0:
        raise ValueError("gpu_id_step must be positive")
    tp_devices = tuple(
        torch.device(f"{device_type}:{base_gpu_id + rank * gpu_id_step}")
        for rank in range(tp_size)
    )
    invalid_devices = tuple(
        device
        for device in tp_devices
        if device.index is None or device.index >= visible_devices
    )
    if invalid_devices:
        raise ValueError(
            "tensor-parallel devices must be visible to the external-forward "
            f"producer, got {invalid_devices} with {visible_devices} visible"
        )
    resolved_output_rank = int(output_rank) if output_rank is not None else 0
    if resolved_output_rank < 0 or resolved_output_rank >= tp_size:
        raise ValueError(
            "external_forward_output_rank must be in "
            f"[0, {tp_size}), got {resolved_output_rank}"
        )
    io_device_id = int(io_device) if io_device is not None else base_gpu_id
    if io_device_id < 0 or io_device_id >= visible_devices:
        raise ValueError(
            f"external_forward_io_device must address a visible {device_type} "
            f"device, got {io_device_id} with {visible_devices} visible"
        )
    return tp_size, tp_devices, resolved_output_rank, torch.device(f"{device_type}:{io_device_id}")


def pop_and_validate_flow_euler(
    extras: Dict[str, Any],
    *,
    error_cls: type[Exception] = ValueError,
) -> Optional[Tuple[list, list, torch.Tensor, str, str]]:
    """Pop and validate optional fused Flow-Euler loop parameters from extras."""
    sigmas = extras.pop(FLOW_EULER_SIGMAS_KEY, None)
    deltas = extras.pop(FLOW_EULER_DELTAS_KEY, None)
    state = extras.pop(FLOW_EULER_STATE_KEY, None)
    input_key = extras.pop(FLOW_EULER_MODEL_INPUT_KEY, None)
    timestep_key = extras.pop(FLOW_EULER_MODEL_TIMESTEP_KEY, None)
    values = (sigmas, deltas, state, input_key, timestep_key)
    if not any(value is not None for value in values):
        return None
    if (
        not all(value is not None for value in values)
        or not isinstance(sigmas, list)
        or not isinstance(deltas, list)
        or not sigmas
        or len(sigmas) != len(deltas)
        or not torch.is_tensor(state)
        or state.ndim < 1
        or not isinstance(input_key, str)
        or not input_key
        or not isinstance(timestep_key, str)
        or not timestep_key
    ):
        raise error_cls("invalid fused flow-Euler schedule")
    return sigmas, deltas, state, input_key, timestep_key


def run_flow_euler_loop(
    *,
    flow: Tuple[list, list, torch.Tensor, str, str],
    extras: Dict[str, Any],
    device: Any,
    predict: Callable[[], torch.Tensor],
    error_cls: type[Exception] = ValueError,
) -> torch.Tensor:
    """Execute the shared fused Flow-Euler stepping loop over a model predictor."""
    sigmas, deltas, state, input_key, timestep_key = flow
    batch_size = int(state.shape[0])
    for sigma_row, delta_row in zip(sigmas, deltas, strict=True):
        if (
            not isinstance(sigma_row, list)
            or not isinstance(delta_row, list)
            or len(sigma_row) != batch_size
            or len(delta_row) != batch_size
        ):
            raise error_cls("flow-Euler batch dimensions differ")
        extras[timestep_key] = torch.as_tensor(sigma_row, dtype=torch.float32, device=device)
        extras[input_key] = state
        state = batched_flow_euler_step(state, predict().reshape_as(state), delta_row)
    return state


__all__ = [
    "pop_and_validate_flow_euler",
    "resolve_direct_forward_devices",
    "run_flow_euler_loop",
]
