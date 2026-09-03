# SPDX-License-Identifier: Apache-2.0
"""Graph-facing tensor publication helpers for Diffusion V2 roles."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from .output import OutputFrame, StreamFrameKind


def resolve_single_final_tensor(
    tensor_store: Any, frame: OutputFrame
) -> tuple[Any, Any]:
    """Resolve the one owned tensor carried by a terminal model frame."""

    if not isinstance(frame, OutputFrame):
        raise TypeError("graph projection requires an OutputFrame")
    if frame.kind is not StreamFrameKind.FINAL or len(frame.handles) != 1:
        raise ValueError("graph projection requires one final tensor handle")
    handle = frame.handles[0]
    resolve = getattr(tensor_store, "resolve", None)
    if not callable(resolve):
        raise TypeError("graph projection requires a tensor store")
    tensor = resolve(handle)
    if not callable(getattr(tensor, "detach", None)):
        raise TypeError("final frame handle did not resolve to a tensor")
    return handle, tensor.detach().contiguous()


def summarize_graph_tensor(tensor: Any) -> dict[str, Any]:
    """Return the stable diagnostics shared by migrated latent outputs."""

    host = tensor.detach().float().cpu().contiguous()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "mean": float(host.mean()),
        "std": float(host.std()),
        "abs_max": float(host.abs().max()),
        "sha256_16": hashlib.sha256(host.numpy().tobytes()).hexdigest()[:16],
    }


def build_graph_tensor_reference(
    *,
    session_id: str,
    request_id: str,
    shared: Mapping[str, Any],
    shapes: Mapping[str, list[int]],
) -> dict[str, Any]:
    """Build the common downstream reference for MM-published tensors."""

    return {
        "session_id": str(session_id),
        "gc_id": str(request_id),
        "upstream_keys": list(shared),
        "upstream_shapes": dict(shapes),
    }


def publish_graph_tensor(
    memory_manager: Any,
    *,
    session_id: str,
    request_id: str,
    output_name: str,
    tensor: Any,
    flatten_last_dim: bool,
    device: Any = "cpu",
) -> tuple[Any, list[int]]:
    """Copy one tensor into an MM-owned output buffer.

    ``device`` defaults to CPU for compatibility.  Passing the source tensor's
    CUDA device publishes into that accelerator pool, allowing a downstream
    consumer on the same physical device to acquire the allocation by CUDA IPC
    reference instead of staging through host memory.
    """

    import torch
    from omni_flow.data_flow.memory_manager_client import (
        synchronize_output_tensors_for_publication,
    )
    from omni_flow.data_flow.tensor_meta import TensorReplicaSet

    if not isinstance(output_name, str) or not output_name:
        raise ValueError("graph output tensor name must be non-empty")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("graph output value must be a tensor")
    if not isinstance(flatten_last_dim, bool):
        raise TypeError("flatten_last_dim must be a boolean")
    source = tensor.detach().contiguous()
    original_shape = list(source.shape)
    if flatten_last_dim:
        source = source.reshape(
            -1, source.shape[-1] if source.ndim >= 1 else 1
        )
    output = memory_manager.create_output(
        output_name,
        req_id=request_id,
        session_id=session_id,
        shape=tuple(source.shape),
        dtype=source.dtype,
        device=device,
    )
    if output is None:
        raise RuntimeError(f"MemoryManager did not allocate output {output_name!r}")
    # ``Tensor.to(dst)`` followed by ``output.copy_`` creates a temporary on
    # dst and performs two copies for cross-GPU publication.  ``copy_`` accepts
    # a source on another CUDA device and lowers directly to one peer copy.
    replicas = output.replicas if isinstance(output, TensorReplicaSet) else (output,)
    for replica in replicas:
        replica.copy_(source)
    # Enqueue every peer copy before the common publication fence so independent
    # destination copy engines may overlap.
    synchronize_output_tensors_for_publication((output,))
    return output, original_shape


def publish_graph_tensors(
    memory_manager: Any,
    *,
    session_id: str,
    request_id: str,
    tensors: Mapping[str, Any],
    device: Any = "cpu",
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    """Copy final tensors into the graph's cross-role output pool."""

    import torch

    shared: dict[str, Any] = {}
    shapes: dict[str, list[int]] = {}
    for name, value in tensors.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"graph output {name!r} must be a tensor")
        output, original_shape = publish_graph_tensor(
            memory_manager,
            session_id=session_id,
            request_id=request_id,
            output_name=name,
            tensor=value,
            flatten_last_dim=True,
            device=device,
        )
        shared[name] = output
        shapes[name] = original_shape
    return shared, shapes


__all__ = (
    "build_graph_tensor_reference",
    "publish_graph_tensor",
    "publish_graph_tensors",
    "resolve_single_final_tensor",
    "summarize_graph_tensor",
)
