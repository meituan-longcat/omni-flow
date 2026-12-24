# SPDX-License-Identifier: Apache-2.0
"""Event-fenced pinned host staging ring for async H2D / D2H transfers.

Replaces duplicate pinned host buffer rings scattered across slot projection,
vision/audio encoders, audio decoders, and tensor-pair staging.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import threading
from typing import Any

import torch


class PinnedTransferSlot:
    """One pinned host buffer slot guarded by a CUDA event for safe reuse."""

    __slots__ = ("buffer", "dtype", "event", "in_use", "_lock")

    def __init__(self, capacity: int, dtype: torch.dtype, *, pinned: bool) -> None:
        self.dtype = dtype
        with torch.inference_mode(False):
            self.buffer = torch.empty(
                max(1, int(capacity)),
                dtype=dtype,
                device="cpu",
                pin_memory=pinned,
            )
        self.event: Any | None = None
        self.in_use = False
        self._lock = threading.Lock()

    def wait_ready(self) -> None:
        if self.event is not None:
            self.event.synchronize()
            self.event = None
        self.in_use = False

    def query_ready(self) -> bool:
        if self.event is None:
            return True
        if self.event.query():
            self.event = None
            return True
        return False

    def ensure_capacity(self, needed: int, *, pinned: bool) -> None:
        if int(self.buffer.numel()) >= needed:
            return
        self.wait_ready()
        new_capacity = max(int(needed), int(self.buffer.numel()) * 2)
        with torch.inference_mode(False):
            self.buffer = torch.empty(
                new_capacity,
                dtype=self.dtype,
                device="cpu",
                pin_memory=pinned,
            )

    def record_stream(self, stream: Any | None = None, *, device: Any | None = None) -> None:
        from omni_flow.compute_flow.utils.device import (
            default_accelerator_type,
            get_device_backend,
        )
        if device is not None:
            target = device if isinstance(device, torch.device) else torch.device(device)
            if target.type == "cpu":
                return
            backend = get_device_backend(target)
        else:
            accel = default_accelerator_type()
            if accel is None:
                return
            backend = get_device_backend(accel)
            target = backend.current_device()
        if not backend.supports_streams():
            return
        active_stream = stream if stream is not None else backend.current_stream(target)
        event = backend.record_event_on_stream(active_stream)
        if event is not None:
            self.event = event
            self.in_use = True

    def to_device(
        self,
        view: torch.Tensor,
        device: torch.device | str,
        *,
        stream: Any | None = None,
    ) -> torch.Tensor:
        """Transfer a staged host view to ``device`` and fence reuse on its active stream."""
        target = torch.device(device)
        non_blocking = target.type != "cpu" and view.is_pinned()
        out = view.to(device=target, non_blocking=non_blocking)
        if target.type != "cpu":
            self.record_stream(stream, device=target)
        return out


class PinnedTransferRing:
    """Fixed-size ring of event-fenced pinned staging buffers for one dtype."""

    def __init__(
        self,
        *,
        dtype: torch.dtype = torch.uint8,
        slots: int = 4,
        initial_capacity: int = 4096,
        pinned: bool | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if slots < 1:
            raise ValueError(f"PinnedTransferRing requires slots >= 1, got {slots}")
        self.dtype = dtype
        if pinned is None:
            from omni_flow.compute_flow.utils.device import (
                default_accelerator_type,
                get_device_backend,
            )
            if device is not None:
                target = torch.device(device)
                self.pinned = bool(
                    target.type != "cpu" and get_device_backend(target).supports_pinned_memory()
                )
            else:
                accel = default_accelerator_type()
                self.pinned = bool(
                    accel is not None and get_device_backend(accel).supports_pinned_memory()
                )
        else:
            self.pinned = bool(pinned)
        self._slots = [
            PinnedTransferSlot(initial_capacity, dtype, pinned=self.pinned)
            for _ in range(slots)
        ]
        self._cursor = 0
        self._lock = threading.Lock()

    @classmethod
    def for_device(
        cls,
        device: torch.device | str,
        *,
        dtype: torch.dtype = torch.uint8,
        slots: int = 4,
        initial_capacity: int = 4096,
    ) -> "PinnedTransferRing | None":
        """Create a pinned ring for an accelerator device, or ``None`` for CPU."""
        target = torch.device(device)
        if target.type == "cpu":
            return None
        return cls(
            dtype=dtype,
            slots=slots,
            initial_capacity=initial_capacity,
            device=target,
        )

    @contextmanager
    def lease(self, numel: int) -> Iterator[PinnedTransferSlot]:
        """Exclusively lease the next fenced slot across copy + async H2D + record_stream."""
        with self._lock:
            slot = self._slots[self._cursor]
            self._cursor = (self._cursor + 1) % len(self._slots)
        with slot._lock:
            slot.wait_ready()
            slot.ensure_capacity(max(1, int(numel)), pinned=self.pinned)
            yield slot

    def acquire(self, numel: int) -> PinnedTransferSlot:
        """Return the next slot with at least ``numel`` elements, waiting on its prior fence."""
        with self._lock:
            slot = self._slots[self._cursor]
            self._cursor = (self._cursor + 1) % len(self._slots)
        with slot._lock:
            slot.wait_ready()
            slot.ensure_capacity(max(1, int(numel)), pinned=self.pinned)
        return slot

    def stage_h2d(
        self,
        source_cpu: torch.Tensor,
        device: torch.device | str,
        *,
        stream: Any | None = None,
    ) -> torch.Tensor:
        """Copy an unpinned CPU tensor into a fenced pinned slot and launch async H2D."""
        target_device = torch.device(device)
        from omni_flow.compute_flow.utils.device import get_device_backend
        if target_device.type == "cpu" or not get_device_backend(target_device).supports_pinned_memory():
            return source_cpu.to(device=target_device)
        contiguous = source_cpu if source_cpu.is_contiguous() else source_cpu.contiguous()
        if contiguous.is_pinned():
            return contiguous.to(device=target_device, non_blocking=True)
        raw_bytes = contiguous.view(torch.uint8).reshape(-1)
        if self.dtype == torch.uint8:
            with self.lease(int(raw_bytes.numel())) as slot:
                view = slot.buffer[: int(raw_bytes.numel())]
                view.copy_(raw_bytes)
                gpu_bytes = view.to(device=target_device, non_blocking=True)
                slot.record_stream(stream, device=target_device)
            return gpu_bytes.view(contiguous.dtype).view(contiguous.shape)
        if contiguous.dtype != self.dtype:
            raise ValueError(
                f"PinnedTransferRing dtype {self.dtype} does not match tensor dtype {contiguous.dtype}"
            )
        flat = contiguous.reshape(-1)
        with self.lease(int(flat.numel())) as slot:
            view = slot.buffer[: int(flat.numel())]
            view.copy_(flat)
            gpu_tensor = view.to(device=target_device, non_blocking=True)
            slot.record_stream(stream, device=target_device)
        return gpu_tensor.view(contiguous.shape)

    def synchronize_all(self) -> None:
        for slot in self._slots:
            with slot._lock:
                slot.wait_ready()


class AsyncD2HSlot:
    """Growable event-fenced pinned host staging buffer for async D2H copies."""

    def __init__(
        self,
        samples: int,
        device: torch.device | str,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        from omni_flow.compute_flow.utils.device import get_device_backend

        self.device = torch.device(device)
        self.dtype = dtype
        self._backend = get_device_backend(self.device)
        self._pinned = self.device.type != "cpu" and self._backend.supports_pinned_memory()
        with torch.inference_mode(False):
            self.buffer = torch.empty(
                max(1, int(samples)),
                dtype=self.dtype,
                device="cpu",
                pin_memory=self._pinned,
            )
        self.event: Any | None = None
        self.recorded = False

    @property
    def capacity(self) -> int:
        return int(self.buffer.numel())

    def ensure_capacity(self, samples: int, *, dtype: torch.dtype | None = None) -> None:
        target_dtype = self.dtype if dtype is None else dtype
        if samples <= self.capacity and target_dtype == self.dtype:
            return
        self.dtype = target_dtype
        with torch.inference_mode(False):
            self.buffer = torch.empty(
                max(1, int(samples)),
                dtype=self.dtype,
                device="cpu",
                pin_memory=self._pinned,
            )

    def copy_from(
        self,
        tensor: torch.Tensor,
        *,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        fallback_dtype: torch.dtype = torch.float32,
    ) -> None:
        src = tensor.reshape(-1)
        if transform is not None and src.device.type != "cpu":
            src = transform(src)
            target_dtype = src.dtype
        else:
            if src.dtype != fallback_dtype:
                src = src.to(dtype=fallback_dtype)
            target_dtype = fallback_dtype
        count = int(src.numel())
        self.ensure_capacity(count, dtype=target_dtype)
        self.recorded = False
        self.buffer[:count].copy_(src, non_blocking=self._pinned)
        if self.device.type != "cpu" and self._backend.supports_streams():
            stream = self._backend.current_stream(self.device)
            self.event = self._backend.record_event_on_stream(stream)
        else:
            self.event = None
        self.recorded = True

    def query(self) -> bool:
        if not self.recorded:
            return False
        return True if self.event is None else bool(self.event.query())

    def synchronize(self) -> None:
        if self.recorded and self.event is not None:
            self.event.synchronize()


class SyncD2HStaging:
    """Reusable pinned host buffer for synchronous accelerator-to-CPU copies."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        min_capacity: int = 16 * 48000,
    ) -> None:
        self.device = torch.device(device)
        self._min_capacity = max(1, int(min_capacity))
        self._buf: torch.Tensor | None = None
        self._lock = threading.Lock()

    def copy(
        self,
        tensor: torch.Tensor,
        *,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        fallback_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if tensor.device.type == "cpu":
            return tensor.detach().to(dtype=fallback_dtype).contiguous()
        src = transform(tensor) if transform is not None else tensor.detach()
        target_dtype = src.dtype if transform is not None else fallback_dtype
        if src.dtype != target_dtype:
            src = src.to(dtype=target_dtype)
        src = src.contiguous()
        numel = int(src.numel())
        if numel == 0:
            return torch.empty(src.shape, dtype=target_dtype, device="cpu")
        with self._lock:
            buf = self._buf
            if buf is None or int(buf.numel()) < numel or buf.dtype != target_dtype:
                from omni_flow.compute_flow.utils.device import get_device_backend

                pinned = get_device_backend(tensor.device).supports_pinned_memory()
                with torch.inference_mode(False):
                    buf = torch.empty(
                        max(numel, self._min_capacity),
                        dtype=target_dtype,
                        device="cpu",
                        pin_memory=pinned,
                    )
                self._buf = buf
            host_view = buf[:numel].view(src.shape)
            host_view.copy_(src, non_blocking=False)
            return host_view.clone()


class DeviceIndexStager:
    """Event-fenced ring stager for small integer slot/index lists."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        initial_capacity: int = 64,
        dtype: torch.dtype = torch.long,
        slots: int = 4,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self._ring = PinnedTransferRing.for_device(
            self.device,
            dtype=self.dtype,
            slots=max(1, int(slots)),
            initial_capacity=max(1, int(initial_capacity)),
        )

    @property
    def slots(self) -> int:
        return len(self._ring._slots) if self._ring is not None else 0

    def stage(self, indices: Sequence[int]) -> torch.Tensor:
        count = len(indices)
        if count == 0:
            return torch.empty((0,), dtype=self.dtype, device=self.device)
        if self.device.type == "cpu" or self._ring is None:
            return torch.tensor(indices, dtype=self.dtype, device=self.device)
        src = (
            indices.to(device="cpu", dtype=self.dtype)
            if isinstance(indices, torch.Tensor)
            else torch.tensor(list(indices), dtype=self.dtype)
        )
        with self._ring.lease(count) as slot:
            host_view = slot.buffer[:count]
            host_view.copy_(src)
            return slot.to_device(host_view, self.device)

    def wait_all(self) -> None:
        if self._ring is not None:
            self._ring.synchronize_all()


__all__ = (
    "AsyncD2HSlot",
    "DeviceIndexStager",
    "PinnedTransferRing",
    "PinnedTransferSlot",
    "SyncD2HStaging",
)
