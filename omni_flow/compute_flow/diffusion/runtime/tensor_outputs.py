# SPDX-License-Identifier: Apache-2.0
"""Prepared tensor output copies and diagnostics shared by Compute roles.

Allocation and publication ownership remain with Data Flow; these functions
only copy into original prepared views and fence the physical tensor work.
"""
from __future__ import annotations
import hashlib
from collections.abc import Mapping
from typing import Any
from omni_flow.compute_flow.utils.resource_program import resource_program

def summarize_graph_tensor(tensor: Any) -> dict[str, Any]:
    """Return the stable diagnostics shared by migrated latent outputs."""

    host = tensor.detach().cpu().float().contiguous()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "mean": float(host.mean()),
        "std": float(host.std()),
        "abs_max": float(host.abs().max()),
        "sha256_16": hashlib.sha256(memoryview(host.numpy()).cast("B")).hexdigest()[:16],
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


def _prepared_copy(*, output_name, tensor, flatten_last_dim, prepared_output):
    import torch
    from omni_flow.data_flow.client.types import TensorReplicaSet

    if not isinstance(output_name, str) or not output_name:
        raise ValueError("graph output tensor name must be non-empty")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("graph output value must be a tensor")
    if not isinstance(flatten_last_dim, bool):
        raise TypeError("flatten_last_dim must be a boolean")
    source = tensor.detach().contiguous()
    original_shape = list(source.shape)
    if flatten_last_dim:
        # An empty final axis cannot be inferred with reshape(-1, 0).
        from math import prod
        source = source.reshape(prod(source.shape[:-1]) if source.ndim else 1,
                                source.shape[-1] if source.ndim else 1)
    if prepared_output is None:
        raise RuntimeError(f"MemoryManager did not allocate output {output_name!r}")
    replicas = (prepared_output.replicas if isinstance(prepared_output, TensorReplicaSet)
                else (prepared_output,))
    for replica in replicas:
        if not isinstance(replica, torch.Tensor):
            raise TypeError("prepared graph output must contain tensors")
        if tuple(replica.shape) != tuple(source.shape) or replica.dtype != source.dtype:
            raise ValueError("final tensor differs from its prepared graph output layout")
    return source, replicas, original_shape


def _copy_and_fence(copies, outputs):
    from omni_flow.data_flow.client.resources import synchronize_output_tensors_for_publication

    try:
        for source, replicas, _ in copies:
            for replica in replicas:
                if replica.data_ptr() != source.data_ptr() or replica.device != source.device:
                    replica.copy_(source)
    finally:
        # A later copy may fail after an earlier device copy was enqueued.
        # Never let that exception bypass the physical completion boundary.
        synchronize_output_tensors_for_publication(outputs)


@resource_program
def publish_graph_tensor(
    *,
    output_name: str,
    tensor: Any,
    flatten_last_dim: bool,
    prepared_output: Any,
) -> tuple[Any, list[int]]:
    """Copy into original prepared MM views; never allocate or choose residency."""
    copy = _prepared_copy(output_name=output_name, tensor=tensor,
                          flatten_last_dim=flatten_last_dim, prepared_output=prepared_output)
    yield from ()
    _copy_and_fence((copy,), (prepared_output,))
    return prepared_output, copy[2]


@resource_program
def publish_graph_tensors(
    *,
    tensors: Mapping[str, Any],
    prepared_outputs: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    """Validate the complete output set before copying, then fence once."""
    copies = []
    shared = {}
    shapes = {}
    for name, tensor in tensors.items():
        output = prepared_outputs[name]
        copy = _prepared_copy(output_name=name, tensor=tensor,
                              flatten_last_dim=True, prepared_output=output)
        copies.append(copy)
        shared[name] = output
        shapes[name] = copy[2]
    yield from ()
    _copy_and_fence(copies, tuple(shared.values()))
    return shared, shapes
