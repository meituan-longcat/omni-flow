from contextlib import nullcontext
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.utils.device import (
    DeviceAdapter,
    NpuDeviceBackend,
    create_device_adapter,
    get_device_backend,
    resolve_actor_device,
)


def test_resolve_actor_device_uses_ray_visible_current_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    assert resolve_actor_device() == torch.device("cuda:0")


def test_resolve_actor_device_allows_explicit_debug_override(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    assert resolve_actor_device("cpu") == torch.device("cpu")


def test_resolve_actor_device_falls_back_to_cpu(monkeypatch):
    import sys

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torch_npu", None)

    assert resolve_actor_device() == torch.device("cpu")


def test_cpu_adapter_and_backend_use_the_same_registry_entry():
    adapter = create_device_adapter("cpu")

    assert adapter.backend is get_device_backend("cpu")
    assert adapter.device == torch.device("cpu")
    with adapter.autocast(enabled=True):
        pass


def test_npu_backend_drives_the_same_bound_adapter_surface(monkeypatch):
    calls = []

    class _Autocast:
        def __call__(self, **kwargs):
            calls.append(("autocast", kwargs))
            return nullcontext()

    fake_runtime = SimpleNamespace(
        set_device=lambda device: calls.append(("set_device", device)),
        synchronize=lambda device: calls.append(("synchronize", device)),
        empty_cache=lambda: calls.append(("empty_cache", None)),
        amp=SimpleNamespace(autocast=_Autocast()),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch_npu",
        SimpleNamespace(npu=fake_runtime),
    )
    adapter = object.__new__(DeviceAdapter)
    adapter.device = "npu:3"
    adapter.backend = NpuDeviceBackend()

    adapter.activate()
    adapter.synchronize()
    adapter.empty_cache()
    with adapter.autocast(dtype=torch.bfloat16):
        pass

    assert calls[:3] == [
        ("set_device", "npu:3"),
        ("synchronize", "npu:3"),
        ("empty_cache", None),
    ]
    assert calls[3][0] == "autocast"
