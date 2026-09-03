"""Shared accelerator discovery and operations for compute-flow actors.

Encoder and decoder runtimes use the same backend registry. ``DeviceBackend``
owns device-type services, while ``DeviceAdapter`` binds those services to one
actor-local device for hooks that prefer a stateful boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable, Dict, TypeVar

import torch


class DeviceBackend(ABC):
    """Operations required by common encoder and decoder runtimes."""

    device_type: str

    @abstractmethod
    def is_available(self) -> bool:
        """Whether this accelerator runtime is available in the actor."""

    @abstractmethod
    def current_device(self) -> torch.device:
        """Return the actor-local current device."""

    @abstractmethod
    def activate(self, device: torch.device) -> None:
        """Make ``device`` current in the calling worker thread."""

    def autocast(
        self,
        device: torch.device,
        *,
        dtype: torch.dtype | None = None,
        enabled: bool = True,
    ) -> AbstractContextManager:
        if not enabled or device.type == "cpu":
            return nullcontext()
        return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)

    def synchronize(self, device: torch.device) -> None:
        """Synchronize outstanding work when supported."""

    def record_event(self, device: torch.device) -> Any | None:
        """Record completion of work submitted to the current device stream.

        Backends without event support use a blocking device synchronization
        and return ``None``. Consumers may therefore always call
        :meth:`wait_event`; ``None`` means the producer already synchronized.
        """

        self.synchronize(device)
        return None

    def wait_event(self, device: torch.device, event: Any | None) -> None:
        """Make the current device stream wait for a producer event."""

        del device, event

    def empty_cache(self) -> None:
        """Release unused allocator blocks when supported."""


class CpuDeviceBackend(DeviceBackend):
    device_type = "cpu"

    def is_available(self) -> bool:
        return True

    def current_device(self) -> torch.device:
        return torch.device("cpu")

    def activate(self, device: torch.device) -> None:
        del device


class CudaDeviceBackend(DeviceBackend):
    device_type = "cuda"

    def is_available(self) -> bool:
        return torch.cuda.is_available()

    def current_device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    def activate(self, device: torch.device) -> None:
        torch.cuda.set_device(device)

    def synchronize(self, device: torch.device) -> None:
        torch.cuda.synchronize(device)

    def record_event(self, device: torch.device) -> torch.cuda.Event:
        stream = torch.cuda.current_stream(device)
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def wait_event(self, device: torch.device, event: Any | None) -> None:
        if event is not None:
            stream = torch.cuda.current_stream(device)
            stream.wait_event(event)

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()


class NpuDeviceBackend(DeviceBackend):
    """Lazy Ascend backend; torch_npu is imported only when selected."""

    device_type = "npu"

    @staticmethod
    def runtime():
        try:
            import torch_npu
        except ImportError as exc:
            raise RuntimeError(
                "an NPU compute device was selected but torch_npu is unavailable"
            ) from exc
        return torch_npu.npu

    def is_available(self) -> bool:
        try:
            return bool(self.runtime().is_available())
        except RuntimeError:
            return False

    def current_device(self) -> torch.device:
        runtime = self.runtime()
        return torch.device("npu", runtime.current_device())

    def activate(self, device: torch.device) -> None:
        self.runtime().set_device(device)

    def autocast(
        self,
        device: torch.device,
        *,
        dtype: torch.dtype | None = None,
        enabled: bool = True,
    ) -> AbstractContextManager:
        if not enabled:
            return nullcontext()
        runtime = self.runtime()
        autocast = getattr(getattr(runtime, "amp", None), "autocast", None)
        if autocast is not None:
            return autocast(dtype=dtype, enabled=True)
        return super().autocast(device, dtype=dtype, enabled=True)

    def synchronize(self, device: torch.device) -> None:
        self.runtime().synchronize(device)

    def empty_cache(self) -> None:
        self.runtime().empty_cache()


BackendT = TypeVar("BackendT", bound=DeviceBackend)
_DEVICE_BACKENDS: Dict[str, DeviceBackend] = {}


def register_device_backend(
    device_type: str,
) -> Callable[[type[BackendT]], type[BackendT]]:
    """Register or replace one compute accelerator backend."""

    key = str(device_type).strip().lower()
    if not key:
        raise ValueError("compute device type cannot be empty")

    def decorator(cls: type[BackendT]) -> type[BackendT]:
        if not isinstance(cls, type) or not issubclass(cls, DeviceBackend):
            raise TypeError("device backend must subclass DeviceBackend")
        _DEVICE_BACKENDS[key] = cls()
        return cls

    return decorator


def _install_builtin_backends() -> None:
    _DEVICE_BACKENDS.setdefault("cpu", CpuDeviceBackend())
    _DEVICE_BACKENDS.setdefault("cuda", CudaDeviceBackend())
    _DEVICE_BACKENDS.setdefault("npu", NpuDeviceBackend())


def _device_type(device: str | torch.device) -> str:
    return (
        device.type
        if isinstance(device, torch.device)
        else str(device).split(":", 1)[0].lower()
    )


def get_device_backend(device: str | torch.device) -> DeviceBackend:
    _install_builtin_backends()
    device_type = _device_type(device)
    try:
        return _DEVICE_BACKENDS[device_type]
    except KeyError as exc:
        raise ValueError(
            f"no compute device backend for {device_type!r}; "
            f"registered={sorted(_DEVICE_BACKENDS)}"
        ) from exc


def resolve_actor_device(configured=None) -> torch.device:
    """Resolve the Ray actor-local accelerator, with an explicit override."""

    _install_builtin_backends()
    if configured not in (None, "", "auto"):
        text = str(configured)
        if _device_type(text) == "npu":
            # torch_npu registers the PrivateUse1 device name with PyTorch.
            NpuDeviceBackend.runtime()
        return torch.device(text)
    for device_type in ("cuda", "npu"):
        backend = _DEVICE_BACKENDS[device_type]
        if backend.is_available():
            return backend.current_device()
    return torch.device("cpu")


class DeviceAdapter:
    """Actor-local bound view of a registered :class:`DeviceBackend`."""

    def __init__(self, device: str | torch.device) -> None:
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.backend = get_device_backend(self.device)

    def activate(self) -> None:
        self.backend.activate(self.device)

    def synchronize(self) -> None:
        self.backend.synchronize(self.device)

    def record_event(self) -> Any | None:
        """Record completion of work on this actor's current device stream."""

        return self.backend.record_event(self.device)

    def wait_event(self, event: Any | None) -> None:
        """Wait for work produced on another stream or worker thread."""

        self.backend.wait_event(self.device, event)

    def empty_cache(self) -> None:
        self.backend.empty_cache()

    def autocast(
        self, *, dtype: torch.dtype | None = None, enabled: bool = True
    ) -> AbstractContextManager:
        return self.backend.autocast(self.device, dtype=dtype, enabled=enabled)

    def randn(
        self,
        shape,
        *,
        seed: int,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Create deterministic device noise with a portable CPU fallback."""

        try:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            return torch.randn(
                shape, generator=generator, device=self.device, dtype=dtype
            )
        except (RuntimeError, TypeError, NotImplementedError):
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
            return torch.randn(shape, generator=generator, dtype=dtype).to(self.device)


def create_device_adapter(configured=None) -> DeviceAdapter:
    return DeviceAdapter(resolve_actor_device(configured))


class DeviceBoundMixin:
    """Uniform adapter ownership for encoder and decoder hooks."""

    device: torch.device
    device_adapter: DeviceAdapter

    def initialize_device(self, device: str | torch.device) -> None:
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.device_adapter = DeviceAdapter(self.device)

    def bind_device_adapter(self, adapter: DeviceAdapter) -> None:
        if adapter.device != self.device:
            raise ValueError(
                f"owner device {self.device} does not match adapter {adapter.device}"
            )
        self.device_adapter = adapter

    def activate_device(self) -> None:
        self.device_adapter.activate()

    def accelerator_autocast(
        self, *, dtype: torch.dtype | None = None, enabled: bool = True
    ) -> AbstractContextManager:
        return self.device_adapter.autocast(dtype=dtype, enabled=enabled)


__all__ = [
    "CpuDeviceBackend",
    "CudaDeviceBackend",
    "DeviceAdapter",
    "DeviceBackend",
    "DeviceBoundMixin",
    "NpuDeviceBackend",
    "create_device_adapter",
    "get_device_backend",
    "register_device_backend",
    "resolve_actor_device",
]
