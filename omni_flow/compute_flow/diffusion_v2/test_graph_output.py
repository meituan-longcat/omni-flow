from __future__ import annotations

import torch

from omni_flow.data_flow.tensor_meta import TensorReplicaSet

from .artifacts import ArtifactKind
from .identity import RequestGeneration, RequestKey
from .runtime.graph_output import (
    build_graph_tensor_reference,
    publish_graph_tensor,
    publish_graph_tensors,
    resolve_single_final_tensor,
    summarize_graph_tensor,
)
from .runtime.output import OutputFrame, StreamFrameKind
from .runtime.tensor_store import RuntimeTensorStore


class _MemoryManager:
    def __init__(self):
        self.devices = []

    def create_output(self, _name, *, shape, dtype, device, **_kwargs):
        self.devices.append(device)
        return torch.empty(shape, dtype=dtype, device=device)


class _LogicalDeviceMemoryManager(_MemoryManager):
    """Record logical locations while keeping this unit test CPU-only."""

    def create_output(self, _name, *, shape, dtype, device, **_kwargs):
        if isinstance(device, (list, tuple)):
            return TensorReplicaSet(
                tuple(
                    self.create_output(
                        _name, shape=shape, dtype=dtype, device=item
                    )
                    for item in device
                ),
                "test:replicas",
            )
        self.devices.append(device)
        return torch.empty(shape, dtype=dtype)


def _frame(tensor: torch.Tensor):
    generation = RequestGeneration(RequestKey("session", "request"), 0)
    store = RuntimeTensorStore(producer="test")
    handle = store.put(
        generation,
        name="latent.final",
        kind=ArtifactKind.LATENT,
        value=tensor,
    )
    frame = OutputFrame(
        generation,
        0,
        StreamFrameKind.FINAL,
        "latent",
        handles=(handle,),
    )
    return store, handle, frame


def test_graph_output_helpers_preserve_projection_ownership() -> None:
    tensor = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    store, handle, frame = _frame(tensor)

    resolved_handle, resolved = resolve_single_final_tensor(store, frame)
    assert resolved_handle == handle
    torch.testing.assert_close(resolved, tensor)
    # Resolving and publishing do not release the canonical frame; RoleBase
    # remains the sole owner of that lifecycle transition.
    torch.testing.assert_close(store.resolve(handle), tensor)

    shared, shapes = publish_graph_tensors(
        _MemoryManager(),
        session_id="session",
        request_id="request",
        tensors={"latents": resolved},
    )
    assert tuple(shared["latents"].shape) == (6, 4)
    assert shapes == {"latents": [1, 2, 3, 4]}
    assert build_graph_tensor_reference(
        session_id="session",
        request_id="request",
        shared=shared,
        shapes=shapes,
    ) == {
        "session_id": "session",
        "gc_id": "request",
        "upstream_keys": ["latents"],
        "upstream_shapes": shapes,
    }


def test_graph_tensor_publication_can_preserve_physical_shape() -> None:
    tensor = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    output, original_shape = publish_graph_tensor(
        _MemoryManager(),
        session_id="session",
        request_id="request",
        output_name="actions",
        tensor=tensor,
        flatten_last_dim=False,
    )

    assert tuple(output.shape) == tuple(tensor.shape)
    assert original_shape == [2, 2, 3]
    torch.testing.assert_close(output, tensor)
    summary = summarize_graph_tensor(tensor)
    assert summary["shape"] == [2, 2, 3]
    assert summary["dtype"] == "torch.float32"
    assert len(summary["sha256_16"]) == 16


def test_graph_tensor_publication_honors_accelerator_device() -> None:
    manager = _LogicalDeviceMemoryManager()
    tensor = torch.arange(8, dtype=torch.float32)
    output, _ = publish_graph_tensor(
        manager,
        session_id="session",
        request_id="request",
        output_name="latents",
        tensor=tensor,
        flatten_last_dim=False,
        device=tensor.device,
    )
    assert manager.devices == [tensor.device]
    assert output.device == tensor.device
    torch.testing.assert_close(output, tensor)


def test_graph_tensor_publication_exposes_equivalent_device_replicas() -> None:
    manager = _LogicalDeviceMemoryManager()
    tensor = torch.arange(8, dtype=torch.float32)
    shared, shapes = publish_graph_tensors(
        manager,
        session_id="session",
        request_id="request",
        tensors={"latents": tensor},
        device=("cuda:0", "cuda:1"),
    )

    replicas = shared["latents"]
    assert isinstance(replicas, TensorReplicaSet)
    assert len(replicas.replicas) == 2
    assert manager.devices == ["cuda:0", "cuda:1"]
    assert shapes == {"latents": [8]}
    for replica in replicas.replicas:
        torch.testing.assert_close(replica.reshape(-1), tensor)
