# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral state and ownership contracts for denoiser acceleration."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from threading import RLock

from ..artifacts import Ownership, TensorHandle
from ..identity import BatchRowKey, RequestGeneration, stable_digest


class CacheAccelerationError(ValueError):
    """Raised when cache acceleration could change request semantics."""


class AccelerationBackend(str, Enum):
    NONE = "none"
    CACHE_DIT = "cache_dit"


class CachePhase(str, Enum):
    DENOISE = "denoise"
    CANONICAL_COMMIT = "canonical_commit"


class CacheAction(str, Enum):
    REFRESH = "refresh"
    SKIP = "skip"
    FULL_COMPUTE = "full_compute"
    INACTIVE = "inactive"


class CacheFeatureRole(str, Enum):
    FRONT_REFERENCE = "front_reference"
    BACK_REUSE = "back_reuse"
    PREDICTION = "prediction"


@dataclass(frozen=True, slots=True)
class CacheStateKey:
    """Exact request/row/component/chunk namespace for mutable feature state."""

    row_key: BatchRowKey
    component_digest: str
    profile_digest: str
    chunk_index: int | None = None
    phase_id: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.row_key, BatchRowKey):
            raise CacheAccelerationError("cache key requires BatchRowKey")
        for name in ("component_digest", "profile_digest", "phase_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise CacheAccelerationError(f"cache key {name} must be non-empty")
        if self.chunk_index is not None and (
            isinstance(self.chunk_index, bool)
            or not isinstance(self.chunk_index, int)
            or self.chunk_index < 0
        ):
            raise CacheAccelerationError("cache chunk_index must be non-negative")

    @property
    def request_generation(self) -> RequestGeneration:
        return self.row_key.request_generation

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/acceleration-state",
            self.row_key,
            self.component_digest,
            self.profile_digest,
            self.chunk_index,
            self.phase_id,
        )

    @classmethod
    def for_chunk(
        cls,
        row_key: BatchRowKey,
        component_digest: str,
        profile_digest: str,
        chunk_index: int,
        *,
        cross_chunk_state: bool,
        phase_id: str = "default",
    ) -> CacheStateKey:
        return cls(
            row_key,
            component_digest,
            profile_digest,
            None if cross_chunk_state else chunk_index,
            phase_id,
        )


@dataclass(frozen=True, slots=True)
class CacheObservation:
    key: CacheStateKey
    step_index: int
    statistic: float | None
    phase: CachePhase = CachePhase.DENOISE
    active: bool = True
    force_refresh: bool = False
    decision_group_digest: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, CacheStateKey):
            raise CacheAccelerationError("cache observation requires CacheStateKey")
        if (
            isinstance(self.step_index, bool)
            or not isinstance(self.step_index, int)
            or self.step_index < 0
        ):
            raise CacheAccelerationError("cache step_index must be non-negative")
        if self.statistic is not None and (
            isinstance(self.statistic, bool)
            or not isinstance(self.statistic, (int, float))
            or not math.isfinite(float(self.statistic))
            or float(self.statistic) < 0.0
        ):
            raise CacheAccelerationError(
                "cache statistic must be finite and non-negative"
            )
        if not isinstance(self.phase, CachePhase):
            object.__setattr__(self, "phase", CachePhase(self.phase))
        if not isinstance(self.active, bool) or not isinstance(
            self.force_refresh, bool
        ):
            raise CacheAccelerationError("cache observation flags must be booleans")
        if not self.active and self.phase is CachePhase.CANONICAL_COMMIT:
            raise CacheAccelerationError("canonical commit row cannot be inactive")
        if self.decision_group_digest is not None and (
            not isinstance(self.decision_group_digest, str)
            or not self.decision_group_digest.strip()
        ):
            raise CacheAccelerationError(
                "decision_group_digest must be non-empty when present"
            )


@dataclass(frozen=True, slots=True)
class CacheDecision:
    key: CacheStateKey
    step_index: int
    action: CacheAction
    reason: str
    statistic: float | None = None
    decision_epoch: int = 0
    decision_group_digest: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, CacheStateKey):
            raise CacheAccelerationError("cache decision requires CacheStateKey")
        if (
            isinstance(self.step_index, bool)
            or not isinstance(self.step_index, int)
            or self.step_index < 0
        ):
            raise CacheAccelerationError("decision step_index must be non-negative")
        if not isinstance(self.action, CacheAction):
            object.__setattr__(self, "action", CacheAction(self.action))
        if not isinstance(self.reason, str) or not self.reason:
            raise CacheAccelerationError("cache decision reason must be non-empty")
        if self.statistic is not None and (
            isinstance(self.statistic, bool)
            or not isinstance(self.statistic, (int, float))
            or not math.isfinite(float(self.statistic))
        ):
            raise CacheAccelerationError("decision statistic must be finite")
        if (
            isinstance(self.decision_epoch, bool)
            or not isinstance(self.decision_epoch, int)
            or self.decision_epoch < 0
        ):
            raise CacheAccelerationError("decision_epoch must be non-negative")
        if self.decision_group_digest is not None and (
            not isinstance(self.decision_group_digest, str)
            or not self.decision_group_digest.strip()
        ):
            raise CacheAccelerationError(
                "decision_group_digest must be non-empty when present"
            )

    @property
    def consensus_identity(self) -> str:
        return self.decision_group_digest or self.key.digest

    @property
    def acceleration_read(self) -> bool:
        return self.action is CacheAction.SKIP

    @property
    def force_full_compute(self) -> bool:
        return self.action in {CacheAction.REFRESH, CacheAction.FULL_COMPUTE}

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/acceleration-decision",
            self.key.digest,
            self.step_index,
            self.action,
            self.reason,
            self.statistic,
            self.decision_epoch,
            self.consensus_identity,
        )


@dataclass(frozen=True, slots=True)
class CacheFeatureValue:
    name: str
    role: CacheFeatureRole
    handle: TensorHandle

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise CacheAccelerationError("cache feature name must be non-empty")
        if not isinstance(self.role, CacheFeatureRole):
            object.__setattr__(self, "role", CacheFeatureRole(self.role))
        if not isinstance(self.handle, TensorHandle):
            raise CacheAccelerationError("cache feature requires TensorHandle")
        if self.handle.ownership is Ownership.BORROWED:
            raise CacheAccelerationError("cache cannot own a borrowed handle")
        if self.handle.ready_fence is None or self.handle.nbytes is None:
            raise CacheAccelerationError(
                "cache handles require ready fence and exact nbytes"
            )


@dataclass(frozen=True, slots=True)
class CacheFeatureEntry:
    key: CacheStateKey
    step_index: int
    values: tuple[CacheFeatureValue, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.key, CacheStateKey):
            raise CacheAccelerationError("cache entry requires CacheStateKey")
        if (
            isinstance(self.step_index, bool)
            or not isinstance(self.step_index, int)
            or self.step_index < 0
        ):
            raise CacheAccelerationError("cache entry step_index must be non-negative")
        values = tuple(self.values)
        if not values or not all(
            isinstance(item, CacheFeatureValue) for item in values
        ):
            raise CacheAccelerationError("cache entry requires typed feature values")
        if len({item.name for item in values}) != len(values):
            raise CacheAccelerationError("cache feature names must be unique")
        if len({item.handle.handle_id for item in values}) != len(values):
            raise CacheAccelerationError("cache entry handles must be unique")
        if not any(
            item.role in {CacheFeatureRole.BACK_REUSE, CacheFeatureRole.PREDICTION}
            for item in values
        ):
            raise CacheAccelerationError(
                "cache entry requires a reusable back or prediction feature"
            )
        object.__setattr__(self, "values", values)

    @property
    def handles(self) -> tuple[TensorHandle, ...]:
        return tuple(value.handle for value in self.values)

    @property
    def nbytes(self) -> int:
        return sum(handle.nbytes or 0 for handle in self.handles)


class CacheStateStore:
    """LRU owner for request-scoped feature handles with hard state/byte caps."""

    def __init__(
        self,
        *,
        max_bytes: int,
        max_states: int,
        release: Callable[[TensorHandle, str], None],
    ) -> None:
        for name, value in (("max_bytes", max_bytes), ("max_states", max_states)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise CacheAccelerationError(f"{name} must be positive")
        if not callable(release):
            raise CacheAccelerationError("cache store requires release callback")
        self.max_bytes = max_bytes
        self.max_states = max_states
        self._release = release
        self._entries: OrderedDict[CacheStateKey, CacheFeatureEntry] = OrderedDict()
        self._owned_handles: set[str] = set()
        self._bytes = 0
        self._lock = RLock()

    @property
    def nbytes(self) -> int:
        with self._lock:
            return self._bytes

    @property
    def state_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: CacheStateKey) -> CacheFeatureEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(self, entry: CacheFeatureEntry) -> tuple[CacheFeatureEntry, ...]:
        if not isinstance(entry, CacheFeatureEntry):
            raise CacheAccelerationError("cache store requires CacheFeatureEntry")
        if entry.nbytes > self.max_bytes:
            raise CacheAccelerationError("cache entry exceeds hard byte budget")
        with self._lock:
            incoming = {handle.handle_id for handle in entry.handles}
            current = self._entries.get(entry.key)
            if incoming.intersection(self._owned_handles):
                raise CacheAccelerationError("cache handle is already owned by a state")
            evicted: list[CacheFeatureEntry] = []
            if current is not None:
                evicted.append(self._remove(entry.key, "replaced"))
            self._entries[entry.key] = entry
            self._owned_handles.update(incoming)
            self._bytes += entry.nbytes
            while len(self._entries) > self.max_states or self._bytes > self.max_bytes:
                oldest = next(iter(self._entries))
                evicted.append(self._remove(oldest, "evicted"))
            return tuple(evicted)

    def invalidate_request(
        self, request_generation: RequestGeneration, *, reason: str
    ) -> tuple[CacheFeatureEntry, ...]:
        if not isinstance(request_generation, RequestGeneration):
            raise CacheAccelerationError("invalidate requires RequestGeneration")
        if not isinstance(reason, str) or not reason:
            raise CacheAccelerationError("invalidate reason must be non-empty")
        with self._lock:
            keys = tuple(
                key
                for key in self._entries
                if key.request_generation == request_generation
            )
            return tuple(self._remove(key, reason) for key in keys)

    def invalidate_key(
        self, key: CacheStateKey, *, reason: str
    ) -> CacheFeatureEntry | None:
        if not isinstance(key, CacheStateKey):
            raise CacheAccelerationError("invalidate requires CacheStateKey")
        if not isinstance(reason, str) or not reason:
            raise CacheAccelerationError("invalidate reason must be non-empty")
        with self._lock:
            if key not in self._entries:
                return None
            return self._remove(key, reason)

    def _remove(self, key: CacheStateKey, reason: str) -> CacheFeatureEntry:
        entry = self._entries.pop(key)
        self._bytes -= entry.nbytes
        for handle in entry.handles:
            self._owned_handles.remove(handle.handle_id)
            self._release(handle, reason)
        return entry


__all__ = (
    "AccelerationBackend",
    "CacheAccelerationError",
    "CacheAction",
    "CacheDecision",
    "CacheFeatureEntry",
    "CacheFeatureRole",
    "CacheFeatureValue",
    "CacheObservation",
    "CachePhase",
    "CacheStateKey",
    "CacheStateStore",
)
