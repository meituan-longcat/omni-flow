"""Framework adaptation only; allocator/fence integration has native tests."""
from types import SimpleNamespace

import pytest
import torch

from omni_flow.data_flow.client.types import TensorReplicaSet
from omni_flow.data_flow.client.resources import create_output_tensors, synchronize_output_tensors_for_publication


def test_available_output_batch_is_submitted_once_and_requires_complete_coverage():
    calls = []
    outputs = [{"param_name": "a"}, {"param_name": "b"}]
    manager = SimpleNamespace(create_outputs=lambda specs: calls.append(specs) or [torch.empty(1), torch.empty(1)])
    assert len(create_output_tensors(manager, outputs)) == 2
    assert calls == [outputs]
    assert create_output_tensors(manager, []) == []
    manager.create_outputs = lambda _specs: [None, torch.empty(1)]
    with pytest.raises(RuntimeError, match="incomplete"):
        create_output_tensors(manager, outputs)
    # No legacy single-item/rolling-upgrade fallback may hide a missing provider.
    with pytest.raises(AttributeError):
        create_output_tensors(SimpleNamespace(create_output=lambda **_: torch.empty(1)), outputs)


def test_output_sync_joins_producer_streams_without_device_wide_barrier(monkeypatch):
    class Tensor(torch.Tensor):
        @property
        def device(self):
            return self.logical_device

    def tensor(device):
        value = torch.empty(1).as_subclass(Tensor)
        value.logical_device = torch.device(device)
        return value

    synchronized = []
    def module(_device):
        return SimpleNamespace(current_stream=lambda device: SimpleNamespace(
            synchronize=lambda: synchronized.append(str(device))))
    monkeypatch.setattr(torch, "get_device_module", module)
    a, b = tensor("cuda:0"), tensor("cuda:1")
    synchronize_output_tensors_for_publication([torch.empty(1), a, TensorReplicaSet((a, b), "replicas")])
    assert synchronized == ["cuda:0", "cuda:1"]
    with pytest.raises(TypeError):
        synchronize_output_tensors_for_publication([object()])


def test_copy_publication_validates_entire_batch_before_writing(monkeypatch):
    from omni_flow.data_flow.client import resources
    outputs = [torch.full((2,), -1.), torch.full((3,), -1.)]
    sources = [torch.arange(2.), torch.arange(2.)]
    fences = []
    monkeypatch.setattr(resources, "synchronize_output_tensors_for_publication", fences.append)
    with pytest.raises(ValueError, match="shapes differ"):
        resources.copy_output_tensors_for_publication(outputs, sources)
    assert all(torch.all(value == -1) for value in outputs)
    assert fences == []
    sources[1] = torch.arange(3.)
    resources.copy_output_tensors_for_publication(outputs, sources)
    assert fences == [outputs]
    for target, source in zip(outputs, sources):
        torch.testing.assert_close(target, source)


def test_npu_accelerator_stream_helpers_and_resource_queries(monkeypatch):
    from contextlib import contextmanager
    from omni_flow.data_flow.client import resources
    from omni_flow.data_flow.client.forward import _accelerator

    assert _accelerator.is_accelerator_device("cuda:0")
    assert _accelerator.is_accelerator_device("npu:3")
    assert not _accelerator.is_accelerator_device("cpu")
    assert _accelerator.stream_handle(SimpleNamespace(npu_stream=42)) == 42
    assert _accelerator.stream_handle(SimpleNamespace(cuda_stream=99)) == 99

    entered = []
    @contextmanager
    def fake_stream_ctx(stream):
        entered.append(stream.npu_stream)
        yield
    fake_npu = SimpleNamespace(
        current_device=lambda: 1,
        current_stream=lambda dev: SimpleNamespace(npu_stream=100 + int(dev.index or 0)),
        stream=fake_stream_ctx,
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    assert _accelerator.current_device_ordinal("npu") == 1
    fake_dev = SimpleNamespace(type="npu", index=2)
    stream_obj = _accelerator.current_stream(fake_dev)
    assert _accelerator.stream_handle(stream_obj) == 102
    with _accelerator.stream_context(fake_dev, stream_obj):
        pass
    assert entered == [102]

    res = resources.DataFlowV2Resources.__new__(resources.DataFlowV2Resources)
    res._resource_pools = {"npu:0": {"tmp": "tmp_npu0"}, "cpu": {"tmp": "tmp_cpu"}}
    assert res.has_local_tmp_pool("npu:0") is True
    assert res.has_local_tmp_pool("npu:1") is False
    assert res.has_local_tmp_pool("cpu") is True
