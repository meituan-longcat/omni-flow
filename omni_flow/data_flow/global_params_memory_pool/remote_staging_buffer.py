"""Fixed-address staging buffers for REMOTE_COPY_TO resharding.

The remote fast path writes an exact-compatible page directly into its final
L1 slot.  TP/layout mismatch needs a different ownership boundary: RDMA first
writes a canonical/native shard into a bounded staging region, then a CUDA
stream gathers/scatters/permutates it into the final L1 layout.  Allocating that
region on demand makes address registration, backpressure and timeout cleanup
unbounded, so this module owns a fixed set of preallocated chunks.

The provider REMOTE_COPY_TO queue never stores a :class:`StagingLease` or a
source slot.  The requester obtains staging only inside its already-admitted
UPLOAD transaction, before attaching phase-two destination addresses.  The
fixed pool bounds that ownership while the provider lane waits.  Generation
checks prevent delayed RDMA/CUDA completions from releasing a chunk that has
already been reused by another transfer.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, Optional, Tuple

import torch


class StagingLeaseState(str, Enum):
    RESERVED = "reserved"
    INFLIGHT = "inflight"
    READY = "ready"
    QUARANTINED = "quarantined"
    RELEASED = "released"


@dataclass
class _DeviceArena:
    device: str
    buffer: torch.Tensor
    chunk_bytes: int
    owners: list[Optional[str]]
    generations: list[int]
    quarantined: list[bool]


@dataclass
class StagingLease:
    """One contiguous, generation-protected view into a fixed arena."""

    _pool: "RemoteStagingBufferPool" = field(repr=False)
    lease_id: str
    device: str
    chunk_indices: Tuple[int, ...]
    generation: int
    nbytes: int
    capacity_bytes: int
    buffer: torch.Tensor = field(repr=False)
    state: StagingLeaseState = StagingLeaseState.RESERVED
    inflight_kinds: set[str] = field(default_factory=set, repr=False)
    quarantine_reason: str = ""

    @property
    def address(self) -> int:
        return int(self.buffer.data_ptr())

    def release(self) -> None:
        self._pool.release(self)


class RemoteStagingBufferPool:
    """Bounded contiguous-chunk allocator with no hot-path tensor allocation."""

    _INFLIGHT_KINDS = frozenset({"rdma", "cuda"})

    def __init__(
        self,
        *,
        total_bytes: int,
        chunk_bytes: int,
        devices: Iterable[object],
    ) -> None:
        total_bytes = int(total_bytes)
        chunk_bytes = int(chunk_bytes)
        if total_bytes <= 0:
            raise ValueError("total_bytes must be positive")
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        if total_bytes < chunk_bytes:
            raise ValueError("total_bytes must contain at least one chunk")
        self.total_bytes = total_bytes
        self.chunk_bytes = chunk_bytes
        self.chunk_count = total_bytes // chunk_bytes
        self.usable_bytes = self.chunk_count * chunk_bytes
        self._condition = threading.Condition(threading.RLock())
        self._closed = False
        self._arenas: Dict[str, _DeviceArena] = {}

        normalized_devices = tuple(dict.fromkeys(str(torch.device(d)) for d in devices))
        if not normalized_devices:
            raise ValueError("devices must contain at least one device")
        # This is the only tensor allocation point.  reserve() only returns a
        # narrow view of these process-lifetime buffers.
        for device in normalized_devices:
            backing = torch.empty(
                self.usable_bytes,
                dtype=torch.uint8,
                device=torch.device(device),
            )
            self._arenas[device] = _DeviceArena(
                device=device,
                buffer=backing,
                chunk_bytes=chunk_bytes,
                owners=[None] * self.chunk_count,
                generations=[0] * self.chunk_count,
                quarantined=[False] * self.chunk_count,
            )

    @property
    def buffers(self) -> Tuple[torch.Tensor, ...]:
        """Backing tensors, used once for transfer-engine registration."""

        with self._condition:
            return tuple(arena.buffer for arena in self._arenas.values())

    def _arena(self, device: object) -> _DeviceArena:
        key = str(torch.device(device))
        arena = self._arenas.get(key)
        if arena is None:
            raise ValueError(
                f"device {key!r} has no preallocated remote staging buffer; "
                f"available={sorted(self._arenas)}"
            )
        return arena

    @staticmethod
    def _find_contiguous(arena: _DeviceArena, count: int) -> Optional[int]:
        run_start = 0
        run_length = 0
        for index, owner in enumerate(arena.owners):
            if owner is None and not arena.quarantined[index]:
                if run_length == 0:
                    run_start = index
                run_length += 1
                if run_length >= count:
                    return run_start
            else:
                run_length = 0
        return None

    def reserve(
        self,
        nbytes: int,
        *,
        device: object,
        timeout: Optional[float] = None,
    ) -> StagingLease:
        """Reserve contiguous chunks, waiting at most ``timeout`` seconds."""

        nbytes = int(nbytes)
        if nbytes <= 0:
            raise ValueError("staging reservation nbytes must be positive")
        required = int(math.ceil(nbytes / self.chunk_bytes))
        if required > self.chunk_count:
            raise RuntimeError(
                f"staging request {nbytes} exceeds fixed capacity "
                f"{self.usable_bytes} on one device"
            )
        deadline = (
            time.monotonic() + max(0.0, float(timeout))
            if timeout is not None else None
        )
        with self._condition:
            arena = self._arena(device)
            while True:
                if self._closed:
                    raise RuntimeError("remote staging pool is closed")
                start = self._find_contiguous(arena, required)
                if start is not None:
                    break
                remaining = (
                    None if deadline is None else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(
                        f"remote staging capacity unavailable on {arena.device}"
                    )
                self._condition.wait(timeout=remaining)

            lease_id = uuid.uuid4().hex
            indices = tuple(range(start, start + required))
            generation = max(arena.generations[index] for index in indices) + 1
            for index in indices:
                arena.generations[index] = generation
                arena.owners[index] = lease_id
            offset = start * self.chunk_bytes
            capacity = required * self.chunk_bytes
            view = arena.buffer.narrow(0, offset, capacity)
            return StagingLease(
                _pool=self,
                lease_id=lease_id,
                device=arena.device,
                chunk_indices=indices,
                generation=generation,
                nbytes=nbytes,
                capacity_bytes=capacity,
                buffer=view,
            )

    def _validate_locked(self, lease: StagingLease) -> _DeviceArena:
        if lease._pool is not self:
            raise RuntimeError("staging lease belongs to another pool")
        arena = self._arena(lease.device)
        if lease.state is StagingLeaseState.RELEASED:
            raise RuntimeError("staging lease was already released")
        for index in lease.chunk_indices:
            if (arena.owners[index] != lease.lease_id
                    or arena.generations[index] != lease.generation):
                raise RuntimeError(
                    "stale staging lease generation/owner (possible ABA)"
                )
        return arena

    def mark_inflight(self, lease: StagingLease, *, kind: str) -> None:
        kind = str(kind).lower()
        if kind not in self._INFLIGHT_KINDS:
            raise ValueError(f"unsupported staging completion kind: {kind}")
        with self._condition:
            self._validate_locked(lease)
            if lease.state is StagingLeaseState.QUARANTINED:
                raise RuntimeError("cannot launch from a quarantined staging lease")
            lease.inflight_kinds.add(kind)
            lease.state = StagingLeaseState.INFLIGHT

    def complete_inflight(self, lease: StagingLease, *, kind: str) -> None:
        kind = str(kind).lower()
        with self._condition:
            self._validate_locked(lease)
            if kind not in lease.inflight_kinds:
                raise RuntimeError(
                    f"staging lease has no in-flight {kind} operation"
                )
            lease.inflight_kinds.remove(kind)
            if not lease.inflight_kinds:
                lease.state = StagingLeaseState.READY
            self._condition.notify_all()

    def quarantine(self, lease: StagingLease, *, reason: str = "") -> None:
        with self._condition:
            arena = self._validate_locked(lease)
            for index in lease.chunk_indices:
                arena.quarantined[index] = True
            lease.quarantine_reason = str(reason)
            lease.state = StagingLeaseState.QUARANTINED
            self._condition.notify_all()

    def release(self, lease: StagingLease) -> None:
        with self._condition:
            arena = self._validate_locked(lease)
            if lease.state is StagingLeaseState.QUARANTINED:
                raise RuntimeError(
                    "quarantined staging lease cannot return to normal capacity"
                )
            if lease.inflight_kinds:
                kinds = ",".join(sorted(lease.inflight_kinds))
                raise RuntimeError(
                    f"staging lease still has in-flight completion/fence: {kinds}"
                )
            for index in lease.chunk_indices:
                arena.owners[index] = None
                # Increment again on release so both the old lease and any
                # delayed completion become stale before the next reservation.
                arena.generations[index] += 1
            lease.state = StagingLeaseState.RELEASED
            self._condition.notify_all()

    def snapshot(self) -> Dict[str, object]:
        with self._condition:
            devices: Dict[str, Dict[str, int]] = {}
            for device, arena in self._arenas.items():
                quarantined = sum(arena.quarantined)
                leased = sum(owner is not None for owner in arena.owners)
                devices[device] = {
                    "total_chunks": self.chunk_count,
                    "free_chunks": sum(
                        owner is None and not is_quarantined
                        for owner, is_quarantined in zip(
                            arena.owners, arena.quarantined)
                    ),
                    "leased_chunks": leased,
                    "quarantined_chunks": quarantined,
                }
            return {
                "total_bytes": self.total_bytes,
                "usable_bytes": self.usable_bytes,
                "chunk_bytes": self.chunk_bytes,
                "closed": self._closed,
                "devices": devices,
            }

    def close(self) -> None:
        """Release backing references at service teardown.

        Unknown in-flight writes are deliberately not reclaimed during normal
        operation.  Service shutdown must first stop admission and drain the
        transfer engine; only then may this method drop the fixed buffers.
        """

        with self._condition:
            self._closed = True
            self._arenas.clear()
            self._condition.notify_all()
