# SPDX-License-Identifier: Apache-2.0
"""Common request/module/layer offload execution."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable, Sequence

from ..config import OffloadConfig, OffloadMode


class OffloadRuntimeError(RuntimeError):
    """Raised when offload cannot satisfy its memory or ordering contract."""


def _module_bytes(module: nn.Module) -> int:
    return sum(
        value.numel() * value.element_size()
        for value in tuple(module.parameters()) + tuple(module.buffers())
    )


def _move_storage(
    module: nn.Module, device: torch.device, *, non_blocking: bool
) -> None:
    module.to(device=device, non_blocking=non_blocking)


def _pin_module(module: nn.Module) -> None:
    for value in tuple(module.parameters()) + tuple(module.buffers()):
        if value.device.type != "cpu":
            continue
        try:
            pinned = value.is_pinned()
        except NotImplementedError:
            # Quantized tensor subclasses may not implement pinning. Pageable
            # transfer remains correct, although it cannot overlap compute.
            continue
        if not pinned:
            value.data = value.data.pin_memory()


class _ModuleStorage:
    """Persistent pinned host backing for one module's tensor storage."""

    def __init__(self, module: nn.Module, *, device_adapter: Any | None = None) -> None:
        import torch

        from omni_flow.compute_flow.utils.device import has_available_accelerator
        from omni_flow.compute_flow.utils.modeling.storage_policy import require_mutable_storage
        require_mutable_storage(module)
        for child in module.modules():
            child._omni_offloaded_storage = True
        self.module = module
        _move_storage(module, torch.device("cpu"), non_blocking=False)
        self.values = tuple(module.parameters()) + tuple(module.buffers())
        can_pin = (
            bool(device_adapter.supports_pinned_memory())
            if device_adapter is not None
            else has_available_accelerator()
        )
        self.pinned = can_pin and all(
            type(value).__module__.split(".", 1)[0] != "torchao"
            for value in self.values
        )
        self.host: dict[int, torch.Tensor] = {}
        if self.pinned:
            for value in self.values:
                host = value.detach().contiguous().pin_memory()
                self.host[id(value)] = host
                value.data = host
        elif can_pin:
            _pin_module(module)

    def load(self, device: torch.device, *, non_blocking: bool) -> None:
        if not self.pinned:
            _move_storage(self.module, device, non_blocking=non_blocking)
            return
        for value in self.values:
            value.data = self.host[id(value)].to(
                device=device,
                non_blocking=non_blocking,
            )

    def evict(self, *, non_blocking: bool, stream: Any | None = None) -> None:
        import torch

        if not self.pinned:
            _move_storage(self.module, torch.device("cpu"), non_blocking=non_blocking)
            return
        for value in self.values:
            host = self.host[id(value)]
            source = value.detach()
            if non_blocking and stream is not None and hasattr(source, "record_stream"):
                source.record_stream(stream)
            host.copy_(source, non_blocking=non_blocking)
            value.data = host


@dataclass(frozen=True, slots=True)
class OffloadReport:
    mode: OffloadMode
    managed_bytes: int
    resident_bytes: int
    managed_modules: int
    overlap_effective: bool = False


class ModuleOffloadController:
    """Keep a whole model on pinned CPU while no request owns it."""

    def __init__(
        self,
        module: nn.Module,
        device: torch.device | str,
        config: OffloadConfig,
    ) -> None:
        import torch
        from omni_flow.compute_flow.utils.device import DeviceAdapter

        self.module = module
        self.device = torch.device(device)
        self.device_adapter = DeviceAdapter(self.device)
        self.config = config
        self._lock = RLock()
        self._depth = 0
        self.managed_bytes = _module_bytes(module)
        if config.mode is not OffloadMode.MODULE:
            raise OffloadRuntimeError("module controller requires mode=module")
        self.storage = _ModuleStorage(module, device_adapter=self.device_adapter)
        if config.pinned_cpu_bytes and self.managed_bytes > config.pinned_cpu_bytes:
            raise OffloadRuntimeError("module exceeds pinned_cpu_bytes")

    def begin_request(self) -> None:
        self._lock.acquire()
        try:
            if self._depth == 0:
                self.storage.load(self.device, non_blocking=False)
            self._depth += 1
        except BaseException:
            self._lock.release()
            raise

    def end_request(self) -> None:
        if self._depth <= 0:
            raise OffloadRuntimeError("unbalanced module offload request")
        try:
            self._depth -= 1
            if self._depth == 0:
                self.storage.evict(non_blocking=False)
        finally:
            self._lock.release()

    @property
    def report(self) -> OffloadReport:
        return OffloadReport(
            self.config.mode,
            self.managed_bytes,
            0,
            1,
            False,
        )


class LayerOffloadController:
    """Execute an ordered module sequence with bounded GPU residency.

    The controller uses a dedicated transfer stream. Every prefetch publishes
    an event consumed by the compute stream; every eviction waits for the
    block's compute event. This preserves correctness without global device
    synchronizations and works independently on each TP/SP rank.
    """

    def __init__(
        self,
        modules: Sequence[nn.Module],
        names: Sequence[str],
        device: torch.device | str,
        config: OffloadConfig,
    ) -> None:
        import torch
        from omni_flow.compute_flow.utils.device import DeviceAdapter

        self.modules = tuple(modules)
        self.names = tuple(names)
        self.device = torch.device(device)
        self.device_adapter = DeviceAdapter(self.device)
        self.config = config
        if config.mode is not OffloadMode.LAYER:
            raise OffloadRuntimeError("layer controller requires mode=layer")
        if len(self.modules) != len(self.names) or not self.modules:
            raise OffloadRuntimeError("layer modules and names must align")
        self.resident = {
            index
            for index, name in enumerate(self.names)
            if name in config.resident_layers
        }
        unknown = set(config.resident_layers) - set(self.names)
        if unknown:
            raise OffloadRuntimeError(f"unknown resident layers: {sorted(unknown)}")
        self.bytes = tuple(_module_bytes(module) for module in self.modules)
        managed_bytes = sum(
            size for index, size in enumerate(self.bytes) if index not in self.resident
        )
        resident_bytes = sum(
            size for index, size in enumerate(self.bytes) if index in self.resident
        )
        if config.pinned_cpu_bytes and managed_bytes > config.pinned_cpu_bytes:
            raise OffloadRuntimeError("offloaded layers exceed pinned_cpu_bytes")
        if config.gpu_resident_bytes and resident_bytes > config.gpu_resident_bytes:
            raise OffloadRuntimeError("resident layers exceed gpu_resident_bytes")
        self.storage = {
            index: _ModuleStorage(module, device_adapter=self.device_adapter)
            for index, module in enumerate(self.modules)
            if index not in self.resident
        }
        overlap_effective = bool(config.overlap) and all(
            item.pinned for item in self.storage.values()
        )
        self.stream = (
            self.device_adapter.create_stream()
            if self.device_adapter.supports_streams() and overlap_effective
            else None
        )
        self._prefetched: dict[int, Any] = {}
        self.prefetch_count = 0
        self.evict_count = 0
        self.report = OffloadReport(
            config.mode,
            managed_bytes,
            resident_bytes,
            len(self.modules),
            overlap_effective,
        )

    @property
    def prefetched_modules(self) -> int:
        return len(self._prefetched)

    def _prefetch(self, index: int) -> None:
        if index in self.resident or index in self._prefetched:
            return
        if self.stream is None:
            self.storage[index].load(self.device, non_blocking=False)
            self._prefetched[index] = None  # type: ignore[assignment]
        else:
            with self.device_adapter.stream_context(self.stream):
                self.storage[index].load(self.device, non_blocking=True)
                event = self.device_adapter.record_event_on_stream(self.stream)
            self._prefetched[index] = event
        self.prefetch_count += 1

    def execute(self, index: int, forward: Callable[[], Any]) -> Any:
        if index < 0 or index >= len(self.modules):
            raise OffloadRuntimeError("layer index is outside the offload sequence")
        self._prefetch(index)
        event = self._prefetched.pop(index, None)
        if event is not None:
            self.device_adapter.wait_event(event)
        depth = max(0, self.config.prefetch_depth)
        for future in range(index + 1, min(len(self.modules), index + 1 + depth)):
            self._prefetch(future)
        try:
            output = forward()
        except BaseException:
            try:
                self._evict(index)
            finally:
                self.reset()
            raise
        self._evict(index)
        return output

    def _evict(self, index: int) -> None:
        if index not in self.resident:
            if self.stream is not None:
                compute_done = self.device_adapter.record_event()
                self.device_adapter.stream_wait_event(self.stream, compute_done)
                with self.device_adapter.stream_context(self.stream):
                    self.storage[index].evict(non_blocking=True, stream=self.stream)
            else:
                self.device_adapter.synchronize()
                self.storage[index].evict(non_blocking=False)
            self.evict_count += 1

    def reset(self) -> None:
        """Evict speculative prefetches after abort or model failure."""

        pending = tuple(self._prefetched)
        if not pending:
            return
        self.device_adapter.synchronize()
        self._prefetched.clear()
        for index in pending:
            if index in self.resident:
                continue
            self.storage[index].evict(non_blocking=False)
            self.evict_count += 1


__all__ = (
    "LayerOffloadController",
    "ModuleOffloadController",
    "OffloadReport",
    "OffloadRuntimeError",
)
