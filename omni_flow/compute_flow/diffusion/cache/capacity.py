# SPDX-License-Identifier: Apache-2.0
"""Shared paged-KV capacity negotiation after all co-located weights load."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from omni_flow.compute_flow.utils.kv_pool_barrier import (
    resolve_kv_sync_expected,
)


class KVCapacityError(RuntimeError):
    """Raised when a shared KV pool cannot be sized without overcommit."""


class SharedKVCapacityManager(Protocol):
    def kv_pool_barrier(
        self,
        timeout: float = 600.0,
        poll_interval: float = 1.0,
        count: int = 1,
    ) -> None: ...

    def sync_global_params_page_count(
        self,
        name: str,
        page_size: int,
        device: object,
        proposed_page_count: int,
        expected_member_count: int = 1,
        member_id: str | None = None,
        wait_timeout: float = 600.0,
    ) -> int | None: ...


@dataclass(frozen=True, slots=True)
class DeviceMemorySnapshot:
    """Unambiguous byte-valued memory snapshot taken after the load barrier."""

    free_bytes: int
    total_bytes: int

    def __post_init__(self) -> None:
        for name in ("free_bytes", "total_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise KVCapacityError(f"{name} must be a non-negative integer")
        if self.total_bytes <= 0 or self.free_bytes > self.total_bytes:
            raise KVCapacityError("invalid device memory snapshot")


@dataclass(frozen=True, slots=True)
class KVCapacityRequest:
    pool_name: str
    page_size: int
    device: object
    member_id: str
    expected_member_count: int | None = None
    barrier_arrival_count: int = 1
    timeout: float = 600.0
    poll_interval: float = 1.0

    def __post_init__(self) -> None:
        for name in ("pool_name", "member_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise KVCapacityError(f"{name} must be non-empty")
        for name in ("page_size", "barrier_arrival_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise KVCapacityError(f"{name} must be positive")
        if self.expected_member_count is not None and (
            isinstance(self.expected_member_count, bool)
            or not isinstance(self.expected_member_count, int)
            or self.expected_member_count <= 0
        ):
            raise KVCapacityError("expected_member_count must be positive")
        for name in ("timeout", "poll_interval"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise KVCapacityError(f"{name} must be finite and positive")


@dataclass(frozen=True, slots=True)
class KVCapacityPlan:
    pool_name: str
    page_size: int
    device: object
    member_id: str
    expected_member_count: int
    local_page_count: int
    final_page_count: int
    memory: DeviceMemorySnapshot

    @property
    def token_capacity(self) -> int:
        return self.final_page_count * self.page_size


def pages_from_memory(
    memory: DeviceMemorySnapshot,
    *,
    bytes_per_page: int,
    reserved_bytes: int = 0,
    max_page_count: int | None = None,
) -> int:
    """Convert post-barrier free HBM into a conservative local proposal."""

    if (
        isinstance(bytes_per_page, bool)
        or not isinstance(bytes_per_page, int)
        or bytes_per_page <= 0
    ):
        raise KVCapacityError("bytes_per_page must be positive")
    if (
        isinstance(reserved_bytes, bool)
        or not isinstance(reserved_bytes, int)
        or reserved_bytes < 0
    ):
        raise KVCapacityError("reserved_bytes cannot be negative")
    available = max(memory.free_bytes - reserved_bytes, 0)
    page_count = available // bytes_per_page
    if max_page_count is not None:
        if (
            isinstance(max_page_count, bool)
            or not isinstance(max_page_count, int)
            or max_page_count <= 0
        ):
            raise KVCapacityError("max_page_count must be positive")
        page_count = min(page_count, max_page_count)
    return int(page_count)


def _torch_memory_snapshot(device: object) -> tuple[int, int]:
    from omni_flow.compute_flow.utils.device import DeviceAdapter

    free_bytes, total_bytes = DeviceAdapter(device).mem_get_info()
    return int(free_bytes), int(total_bytes)


def negotiate_kv_capacity_after_weight_load(
    *,
    manager: SharedKVCapacityManager,
    request: KVCapacityRequest,
    propose_page_count: Callable[[DeviceMemorySnapshot], int],
    measure_memory: Callable[[object], tuple[int, int]] = _torch_memory_snapshot,
    synchronize_device: Callable[[], None] | None = None,
) -> KVCapacityPlan:
    """Fence local work, rendezvous, measure HBM, then agree on page count.

    Every co-located TP/SP worker calls this exactly once after its model and
    shared-weight views are ready and before any participant allocates the
    shared KV pool.  The MemoryManager returns the minimum proposal, preventing
    a faster role from finalizing capacity against an incomplete HBM picture.
    """

    if manager is None:
        raise KVCapacityError("shared KV capacity requires MemoryManager")
    if not isinstance(request, KVCapacityRequest):
        raise KVCapacityError("request must be KVCapacityRequest")
    if not callable(propose_page_count) or not callable(measure_memory):
        raise KVCapacityError("capacity callbacks must be callable")
    if synchronize_device is not None and not callable(synchronize_device):
        raise KVCapacityError("synchronize_device must be callable")
    for name in ("kv_pool_barrier", "sync_global_params_page_count"):
        if not callable(getattr(manager, name, None)):
            raise KVCapacityError(f"manager is missing {name}")

    try:
        if synchronize_device is not None:
            synchronize_device()
        manager.kv_pool_barrier(
            timeout=float(request.timeout),
            poll_interval=float(request.poll_interval),
            count=request.barrier_arrival_count,
        )
        if synchronize_device is not None:
            synchronize_device()
        raw_free, raw_total = measure_memory(request.device)
        memory = DeviceMemorySnapshot(raw_free, raw_total)
        local_page_count = propose_page_count(memory)
    except KVCapacityError:
        raise
    except Exception as exc:
        raise KVCapacityError("KV load barrier or memory profiling failed") from exc

    if (
        isinstance(local_page_count, bool)
        or not isinstance(local_page_count, int)
        or local_page_count <= 0
    ):
        raise KVCapacityError("local KV page proposal must be positive")
    try:
        expected = (
            resolve_kv_sync_expected()
            if request.expected_member_count is None
            else request.expected_member_count
        )
        final_page_count = manager.sync_global_params_page_count(
            name=request.pool_name,
            page_size=request.page_size,
            device=request.device,
            proposed_page_count=local_page_count,
            expected_member_count=expected,
            member_id=request.member_id,
            wait_timeout=float(request.timeout),
        )
    except Exception as exc:
        raise KVCapacityError("shared KV page-count negotiation failed") from exc
    if (
        isinstance(final_page_count, bool)
        or not isinstance(final_page_count, int)
        or final_page_count <= 0
    ):
        raise KVCapacityError("MemoryManager did not finalize a positive page count")
    if final_page_count > local_page_count:
        raise KVCapacityError(
            "final shared KV page count exceeds this member's safe proposal"
        )
    return KVCapacityPlan(
        request.pool_name,
        request.page_size,
        request.device,
        request.member_id,
        expected,
        local_page_count,
        final_page_count,
        memory,
    )


__all__ = (
    "DeviceMemorySnapshot",
    "KVCapacityError",
    "KVCapacityPlan",
    "KVCapacityRequest",
    "SharedKVCapacityManager",
    "negotiate_kv_capacity_after_weight_load",
    "pages_from_memory",
)
