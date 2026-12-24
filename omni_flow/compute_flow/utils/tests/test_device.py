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


def test_npu_backend_supports_streams_events_memory_and_hccl(monkeypatch):
    calls = []

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device
            self.waited = []

        def wait_event(self, event):
            self.waited.append(event)

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            self.enable_timing = enable_timing
            self.recorded_on = None

        def record(self, stream):
            self.recorded_on = stream

    current = _FakeStream("npu:1")
    fake_runtime = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 8,
        Stream=_FakeStream,
        Event=_FakeEvent,
        stream=lambda stream: nullcontext(),
        current_stream=lambda device: current,
        mem_get_info=lambda device: (1024, 4096),
        memory_allocated=lambda device: 256,
        memory_reserved=lambda device: 512,
        max_memory_allocated=lambda device: 384,
        max_memory_reserved=lambda device: 768,
        reset_peak_memory_stats=lambda device: calls.append(("reset", device)),
        get_device_name=lambda device: "Ascend-910B",
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch_npu",
        SimpleNamespace(npu=fake_runtime),
    )
    adapter = object.__new__(DeviceAdapter)
    adapter.device = SimpleNamespace(type="npu")
    adapter.backend = NpuDeviceBackend()

    assert adapter.is_accelerator is True
    assert adapter.backend.device_count() == 8
    assert adapter.supports_streams() is True
    assert adapter.supports_pinned_memory() is True
    assert adapter.distributed_backend() == "hccl"
    assert adapter.mem_get_info() == (1024, 4096)
    assert adapter.memory_allocated() == 256
    assert adapter.memory_reserved() == 512
    assert adapter.max_memory_allocated() == 384
    assert adapter.max_memory_reserved() == 768
    assert adapter.device_name() == "Ascend-910B"
    adapter.reset_peak_memory_stats()
    assert calls == [("reset", adapter.device)]

    stream = adapter.create_stream()
    event = adapter.record_event_on_stream(stream)
    assert event.recorded_on is stream
    adapter.wait_event(event)
    assert current.waited == [event]
    timing = adapter.create_timing_event()
    assert timing.enable_timing is True


def test_custom_device_backend_registration_is_extensible():
    from omni_flow.compute_flow.utils.device import (
        DeviceBackend,
        register_device_backend,
        registered_device_types,
    )

    @register_device_backend("xpu_test_custom")
    class _CustomBackend(DeviceBackend):
        device_type = "xpu_test_custom"

        def is_available(self) -> bool:
            return False

        def current_device(self) -> torch.device:
            return torch.device("cpu")

        def activate(self, device: torch.device) -> None:
            del device

        def distributed_backend(self) -> str:
            return "xccl"

    assert "xpu_test_custom" in registered_device_types()
    assert get_device_backend("xpu_test_custom:0").distributed_backend() == "xccl"
