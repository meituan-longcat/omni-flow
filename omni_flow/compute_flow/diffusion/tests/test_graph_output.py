from __future__ import annotations

import torch

from omni_flow.data_flow.client.types import TensorReplicaSet

from ..artifacts import ArtifactKind
from ..identity import RequestGeneration, RequestKey
from omni_flow.compute_flow.diffusion.runtime.tensor_outputs import (
    build_graph_tensor_reference,
    publish_graph_tensor,
    publish_graph_tensors,
    summarize_graph_tensor,
)
from ..runtime.graph_output import (
    resolve_single_final_tensor,
)
from ..runtime.output import OutputFrame, StreamFrameKind
from ..runtime.tensor_store import RuntimeTensorStore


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
        tensors={'latents': resolved},
        prepared_outputs={'latents': torch.empty((6, 4), dtype=resolved.dtype)},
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
    manager = _MemoryManager()
    output, original_shape = publish_graph_tensor(
        output_name='actions',
        tensor=tensor,
        flatten_last_dim=False,
        prepared_output=manager.create_output('latents', shape=tensor.shape, dtype=tensor.dtype, device=tensor.device),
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
        output_name='latents',
        tensor=tensor,
        flatten_last_dim=False,
        prepared_output=manager.create_output('latents', shape=tensor.shape, dtype=tensor.dtype, device=tensor.device),
    )
    assert manager.devices == [tensor.device]
    assert output.device == tensor.device
    torch.testing.assert_close(output, tensor)


def test_graph_tensor_publication_exposes_equivalent_device_replicas() -> None:
    manager = _LogicalDeviceMemoryManager()
    tensor = torch.arange(8, dtype=torch.float32)
    shared, shapes = publish_graph_tensors(
        tensors={'latents': tensor},
        prepared_outputs={'latents': manager.create_output('latents', shape=(1, 8), dtype=tensor.dtype, device=('cuda:0', 'cuda:1'))},
    )

    replicas = shared["latents"]
    assert isinstance(replicas, TensorReplicaSet)
    assert len(replicas.replicas) == 2
    assert manager.devices == ["cuda:0", "cuda:1"]
    assert shapes == {"latents": [8]}
    for replica in replicas.replicas:
        torch.testing.assert_close(replica.reshape(-1), tensor)


def test_prepared_publication_never_allocates_and_rejects_layout_changes():
    import pytest
    class NoAllocation:
        def create_output(self, *args, **kwargs):
            raise AssertionError("publication performed a late MM allocation")
    tensor = torch.ones(2, 3)
    for output in (torch.full((3, 2), -1.0), torch.full((2, 3), -1, dtype=torch.int64)):
        before = output.clone()
        with pytest.raises(ValueError, match="prepared graph output layout"):
            publish_graph_tensor(
                output_name='x',
                tensor=tensor,
                flatten_last_dim=False,
                prepared_output=output,
            )
        torch.testing.assert_close(output, before)
    output = torch.empty_like(tensor)
    actual, _ = publish_graph_tensor(
        output_name='x',
        tensor=tensor,
        flatten_last_dim=False,
        prepared_output=output,
    )
    assert actual is output
    torch.testing.assert_close(actual, tensor)


def test_graph_outputs_prepare_from_declared_request_schema():
    import asyncio
    from types import SimpleNamespace
    from ..runtime.role import DiffusionV2RoleBase
    role = object.__new__(DiffusionV2RoleBase)
    role.graph_output_layout = ("result.", True, "cpu")
    role._prepared_graph_outputs = {}
    generation = RequestGeneration(RequestKey("session", "request"), 0)
    request = SimpleNamespace(request_generation=generation, output=SimpleNamespace(
        products=(SimpleNamespace(product_id="latents", shape=(2, 3, 4), dtype="float32"),
                  SimpleNamespace(product_id="tokens", shape=(1, 2), dtype="int64"))))
    calls = []
    batches = []
    async def allocate(method, *, outputs):
        assert method == "create_outputs"
        await asyncio.sleep(0)
        batches.append(len(outputs))
        calls.extend(outputs)
        return [torch.empty(spec["shape"], dtype=spec["dtype"]) for spec in outputs]
    role._call_memory_manager = allocate
    asyncio.run(role._prepare_graph_outputs(SimpleNamespace(session_id="session", gc_id="request"), request))
    assert calls == [dict(param_name="result.latents", req_id="request", session_id="session",
                          shape=(6, 4), dtype=torch.float32, device="cpu"),
                     dict(param_name="result.tokens", req_id="request", session_id="session",
                          shape=(1, 2), dtype=torch.int64, device="cpu")]
    assert batches == [2]
    assert tuple(role.prepared_graph_outputs(generation)["latents"].shape) == (6, 4)
    assert role.prepared_graph_outputs(generation)["tokens"].dtype == torch.int64


def test_graph_outputs_preserve_logical_replica_allocation():
    import asyncio
    from types import SimpleNamespace
    from omni_flow.data_flow.client.types import ACCELERATOR_REPLICAS_DEVICE, TensorReplicaSet
    from ..runtime.role import DiffusionV2RoleBase

    async def check(device):
        role = object.__new__(DiffusionV2RoleBase)
        role.graph_output_layout = ("result.", True, device)
        role._prepared_graph_outputs = {}
        generation = RequestGeneration(RequestKey("session", "request"), 0)
        request = SimpleNamespace(request_generation=generation, output=SimpleNamespace(
            products=(SimpleNamespace(product_id="latents", shape=(2, 3, 4), dtype="float32"),)))
        replicas = TensorReplicaSet((torch.empty(6, 4), torch.empty(6, 4)), "replicas")
        async def allocate(method, **spec):
            assert method == "create_output"
            assert spec == dict(param_name="result.latents", req_id="request", session_id="session",
                                shape=(6, 4), dtype=torch.float32, device=device)
            await asyncio.sleep(0)
            return replicas
        role._call_memory_manager = allocate
        await role._prepare_graph_outputs(SimpleNamespace(session_id="session", gc_id="request"), request)
        assert role.prepared_graph_outputs(generation)["latents"] is replicas
        value = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        publish_graph_tensor(output_name="latents", tensor=value, flatten_last_dim=True,
                             prepared_output=replicas)
        for replica in replicas.replicas:
            torch.testing.assert_close(replica, value.reshape(6, 4))
    for device in (ACCELERATOR_REPLICAS_DEVICE, ("cuda:0", "cuda:1")):
        asyncio.run(check(device))
