# SPDX-License-Identifier: Apache-2.0
"""Thin GlobalParameter binding over the existing page-allocation facade."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from threading import RLock
from typing import Protocol

from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageAllocationIntent,
    PageSlotAssignment,
    plan_contiguous_pages,
)

from ..artifacts import (
    FenceRef,
    LeaseRef,
    Ownership,
    PagedKVAccess,
    PagedKVViewRef,
    PageRange,
    TensorHandle,
)
from ..identity import FrozenParams, RequestGeneration, stable_digest
from .prefix import KVLayoutSpec, PrefixPageChain, resolve_prefix_layout


class GlobalParamBindingError(RuntimeError):
    """Raised when the GP facade cannot satisfy one typed KV binding."""


class GlobalParameterFacade(Protocol):
    def allocate_page_intent(
        self,
        name: str,
        intent: PageAllocationIntent,
        *,
        req_id: str,
        session_id: str | None = None,
        blocking: bool = False,
        timeout: float | None = None,
    ) -> PageSlotAssignment: ...

    def publish_global_params(
        self,
        name: str,
        session_id: str,
        req_id: str,
        page_ids: list[int],
        slots: list[int],
        prefix_len: int,
        end_len: int,
        retain_session_mapping: bool = True,
    ) -> bool: ...

    def append_to_global_parameters(
        self,
        param_name: str,
        session_id: str,
        req_id: str,
        update_tensor_dict: Mapping[str, object],
        start_idx: int | None = None,
        session_metadata: Mapping[str, object] | None = None,
    ) -> bool: ...

    def release_tmp_cache(self, req_id: str, session_id: str | None) -> object: ...


@dataclass(frozen=True, slots=True)
class KVBindingAlias:
    alias: str
    param_name: str
    layout: KVLayoutSpec
    pool_handle: TensorHandle
    rank: int
    layout_generation: int

    def __post_init__(self) -> None:
        if not isinstance(self.alias, str) or not self.alias:
            raise GlobalParamBindingError("binding alias must be non-empty")
        if not isinstance(self.param_name, str) or not self.param_name:
            raise GlobalParamBindingError("param_name must be non-empty")
        if not isinstance(self.layout, KVLayoutSpec):
            raise GlobalParamBindingError("layout must be KVLayoutSpec")
        if self.alias != self.layout.binding_alias:
            raise GlobalParamBindingError("binding alias does not match KV layout")
        if not isinstance(self.pool_handle, TensorHandle):
            raise GlobalParamBindingError("pool_handle must be TensorHandle")
        if self.pool_handle.ownership is not Ownership.BORROWED:
            raise GlobalParamBindingError("GP KV pool handle must be borrowed")
        metadata = self.pool_handle.spec.metadata
        if metadata.get("page_size") != self.layout.page_size:
            raise GlobalParamBindingError("registered GP page_size differs from layout")
        if metadata.get("pool_layout_digest") != self.layout.local_layout_digest:
            raise GlobalParamBindingError("registered GP layout digest differs")
        for name in ("rank", "layout_generation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise GlobalParamBindingError(f"{name} must be non-negative")


class KVPrefixScope(str, Enum):
    NONE = "none"
    STATIC = "static"
    HISTORY = "history"


@dataclass(frozen=True, slots=True)
class KVAllocationRequest:
    request_generation: RequestGeneration
    session_id: str
    branch_id: str
    current_tokens: int
    scratch_generation: int
    prefix: PrefixPageChain | None = None
    prefix_scope: KVPrefixScope | None = None
    blocking: bool = False
    timeout: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise GlobalParamBindingError("allocation requires RequestGeneration")
        for name in ("session_id", "branch_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise GlobalParamBindingError(f"{name} must be non-empty")
        if (
            isinstance(self.current_tokens, bool)
            or not isinstance(self.current_tokens, int)
            or self.current_tokens <= 0
        ):
            raise GlobalParamBindingError("current_tokens must be positive")
        if (
            isinstance(self.scratch_generation, bool)
            or not isinstance(self.scratch_generation, int)
            or self.scratch_generation < 0
        ):
            raise GlobalParamBindingError("scratch_generation must be non-negative")
        if self.prefix is not None and not isinstance(self.prefix, PrefixPageChain):
            raise GlobalParamBindingError("prefix must be PrefixPageChain")
        scope = self.prefix_scope
        if scope is None:
            scope = KVPrefixScope.NONE if self.prefix is None else KVPrefixScope.STATIC
        elif not isinstance(scope, KVPrefixScope):
            scope = KVPrefixScope(scope)
        if self.prefix is None and scope is not KVPrefixScope.NONE:
            raise GlobalParamBindingError("prefix_scope requires a prefix")
        if self.prefix is not None and scope is KVPrefixScope.NONE:
            raise GlobalParamBindingError("prefix requires a non-none prefix_scope")
        object.__setattr__(self, "prefix_scope", scope)
        if not isinstance(self.blocking, bool):
            raise GlobalParamBindingError("blocking must be a bool")
        if self.timeout is not None and (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(float(self.timeout))
            or self.timeout <= 0
        ):
            raise GlobalParamBindingError("timeout must be finite and positive")

    @property
    def prefix_length(self) -> int:
        return 0 if self.prefix is None else self.prefix.prefix_ref.prefix_length

    @property
    def total_tokens(self) -> int:
        return self.prefix_length + self.current_tokens


class KVAllocationState(str, Enum):
    ALLOCATING = "allocating"
    ACTIVE = "active"
    COMMITTED = "committed"
    RELEASED = "released"
    QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class KVAllocation:
    allocation_id: str
    req_id: str
    request: KVAllocationRequest
    binding: KVBindingAlias
    intent: PageAllocationIntent
    assignment: PageSlotAssignment
    view: PagedKVViewRef

    @property
    def writable_slots(self) -> tuple[int, ...]:
        return self.assignment.writable_slots

    @property
    def read_slots(self) -> tuple[int, ...]:
        return self.assignment.read_slots


class GlobalParamKVBinding:
    """Plans GP calls and tracks tmp owners without owning physical pages."""

    def __init__(
        self,
        facade: GlobalParameterFacade,
        aliases: tuple[KVBindingAlias, ...],
    ) -> None:
        aliases = tuple(aliases)
        if not aliases or not all(isinstance(item, KVBindingAlias) for item in aliases):
            raise GlobalParamBindingError("aliases must contain KVBindingAlias")
        if len({item.alias for item in aliases}) != len(aliases):
            raise GlobalParamBindingError("aliases contains duplicates")
        required = (
            "allocate_page_intent",
            "publish_global_params",
            "append_to_global_parameters",
            "release_tmp_cache",
        )
        if missing := tuple(
            name for name in required if not callable(getattr(facade, name, None))
        ):
            raise GlobalParamBindingError(
                f"GlobalParameter facade is missing methods: {missing!r}"
            )
        self._facade = facade
        self._aliases = {item.alias: item for item in aliases}
        self._states: dict[str, KVAllocationState] = {}
        self._lock = RLock()

    def alias(self, name: str) -> KVBindingAlias:
        try:
            return self._aliases[name]
        except KeyError as exc:
            raise GlobalParamBindingError(
                f"unknown GP binding alias: {name!r}"
            ) from exc

    def allocate(self, alias: str, request: KVAllocationRequest) -> KVAllocation:
        binding = self.alias(alias)
        if request.prefix is not None:
            if request.prefix.prefix_ref.page_size != binding.layout.page_size:
                raise GlobalParamBindingError("prefix page size differs from binding")
            mode = resolve_prefix_layout(request.prefix.prefix_ref, binding.layout)
            if mode is not request.prefix.resolution_mode:
                raise GlobalParamBindingError(
                    "prefix resolution mode differs from binding"
                )
            if (
                request.prefix_scope is KVPrefixScope.HISTORY
                and not binding.layout.historical_kv_timestep_invariant
            ):
                raise GlobalParamBindingError(
                    "historical KV reuse requires timestep-invariant model capability"
                )
        total_pages = math.ceil(request.total_tokens / binding.layout.page_size)
        full_pages = () if request.prefix is None else request.prefix.full_page_ids
        partial_page = (
            None if request.prefix is None else request.prefix.partial_page_id
        )
        intent = plan_contiguous_pages(
            full_pages,
            total_pages,
            partial_prefix_page_id=partial_page,
        )
        allocation_id = stable_digest(
            "diffusion-v2/kv-allocation",
            request.request_generation,
            request.session_id,
            request.branch_id,
            request.scratch_generation,
            binding.layout.digest,
            None if request.prefix is None else request.prefix.digest,
            request.current_tokens,
        )
        req_id = f"diffusion-v2/{allocation_id}"
        with self._lock:
            if allocation_id in self._states:
                raise GlobalParamBindingError("KV allocation identity already exists")
            # Reserve before calling the external manager.  Without this state,
            # two threads can both pass the duplicate check, allocate the same
            # deterministic req_id twice, and orphan one set of temporary pages.
            self._states[allocation_id] = KVAllocationState.ALLOCATING
        try:
            assignment = self._facade.allocate_page_intent(
                binding.param_name,
                intent,
                req_id=req_id,
                session_id=request.session_id,
                blocking=request.blocking,
                timeout=request.timeout,
            )
            if not isinstance(assignment, PageSlotAssignment):
                raise GlobalParamBindingError(
                    "GlobalParameter returned an invalid PageSlotAssignment"
                )
            lease = LeaseRef(
                f"gp-tmp/{allocation_id}",
                request.scratch_generation,
                "global-parameter",
            )
            ready = FenceRef(
                f"gp-allocation/{allocation_id}",
                request.scratch_generation,
                "global-parameter",
            )
            handle = replace(
                binding.pool_handle,
                handle_id=f"{binding.pool_handle.handle_id}/{allocation_id}",
                generation=request.scratch_generation,
                lease=lease,
                ready_fence=ready,
            )
            ranges = self._ranges(request, binding.layout.page_size, assignment)
            view = PagedKVViewRef(
                f"kv-view/{allocation_id}",
                handle,
                binding.rank,
                binding.layout.page_size,
                ranges,
                binding.layout_generation,
                lease,
                ready_fence=ready,
                metadata=FrozenParams(
                    {
                        "allocation_id": allocation_id,
                        "binding_alias": alias,
                        "prefix_length": request.prefix_length,
                        "current_tokens": request.current_tokens,
                        "scratch_generation": request.scratch_generation,
                    }
                ),
            )
            allocation = KVAllocation(
                allocation_id,
                req_id,
                request,
                binding,
                intent,
                assignment,
                view,
            )
        except Exception:
            # The manager call may have succeeded even if its reply or local
            # validation failed.  Always resolve the deterministic temporary
            # owner before surfacing the error; cleanup failure is completion-
            # unknown and permanently quarantines this identity.
            try:
                self._facade.release_tmp_cache(req_id, request.session_id)
            except Exception as cleanup_error:
                with self._lock:
                    self._states[allocation_id] = KVAllocationState.QUARANTINED
                raise GlobalParamBindingError(
                    "KV allocation completion is unknown and cleanup failed; "
                    "identity quarantined"
                ) from cleanup_error
            with self._lock:
                self._states[allocation_id] = KVAllocationState.RELEASED
            raise
        with self._lock:
            if self._states.get(allocation_id) is not KVAllocationState.ALLOCATING:
                raise GlobalParamBindingError(
                    "KV allocation reservation changed unexpectedly"
                )
            self._states[allocation_id] = KVAllocationState.ACTIVE
        return allocation

    @staticmethod
    def _ranges(
        request: KVAllocationRequest,
        page_size: int,
        assignment: PageSlotAssignment,
    ) -> tuple[PageRange, ...]:
        ranges: list[PageRange] = []
        full_prefix_stop = len(assignment.read_slots) * page_size
        if assignment.read_slots:
            ranges.append(
                PageRange(
                    0,
                    full_prefix_stop,
                    assignment.read_slots,
                    PagedKVAccess.READ_ONLY,
                )
            )
        writable_start = full_prefix_stop
        private_slots = assignment.private_slots
        if assignment.cow_slot is not None:
            cow_stop = min(request.total_tokens, writable_start + page_size)
            ranges.append(
                PageRange(
                    writable_start,
                    cow_stop,
                    (assignment.cow_slot,),
                    PagedKVAccess.READ_WRITE,
                )
            )
            writable_start += page_size
        if private_slots:
            ranges.append(
                PageRange(
                    writable_start,
                    request.total_tokens,
                    private_slots,
                    PagedKVAccess.READ_WRITE,
                )
            )
        return tuple(ranges)

    def state(self, allocation: KVAllocation) -> KVAllocationState:
        with self._lock:
            try:
                return self._states[allocation.allocation_id]
            except KeyError as exc:
                raise GlobalParamBindingError("unknown KV allocation") from exc

    def require_active(self, allocation: KVAllocation) -> None:
        if self.state(allocation) is not KVAllocationState.ACTIVE:
            raise GlobalParamBindingError("KV allocation is not active")

    def publish(
        self,
        allocation: KVAllocation,
        page_ids: tuple[int, ...],
        *,
        prefix_len: int,
        end_len: int,
        retain_session_mapping: bool = False,
    ) -> None:
        self.require_active(allocation)
        if len(page_ids) != len(allocation.writable_slots):
            raise GlobalParamBindingError(
                "publish page IDs do not match writable slots"
            )
        acknowledged = self._facade.publish_global_params(
            allocation.binding.param_name,
            allocation.request.session_id,
            allocation.req_id,
            list(page_ids),
            list(allocation.writable_slots),
            prefix_len,
            end_len,
            retain_session_mapping=retain_session_mapping,
        )
        if acknowledged is not True:
            raise GlobalParamBindingError("GlobalParameter did not ACK KV publish")

    def append_history(
        self,
        allocation: KVAllocation,
        *,
        param_name: str,
        values: Mapping[str, object],
        start_idx: int,
        session_metadata: Mapping[str, object] | None,
    ) -> None:
        self.require_active(allocation)
        acknowledged = self._facade.append_to_global_parameters(
            param_name,
            allocation.request.session_id,
            allocation.req_id,
            values,
            start_idx=start_idx,
            session_metadata=session_metadata,
        )
        if acknowledged is not True:
            raise GlobalParamBindingError("GlobalParameter did not ACK history append")

    def release(self, allocation: KVAllocation) -> None:
        self.require_active(allocation)
        try:
            self._facade.release_tmp_cache(
                allocation.req_id, allocation.request.session_id
            )
        except Exception:
            with self._lock:
                self._states[allocation.allocation_id] = KVAllocationState.QUARANTINED
            raise
        with self._lock:
            self._states[allocation.allocation_id] = KVAllocationState.RELEASED

    def complete(self, allocation: KVAllocation) -> None:
        self.require_active(allocation)
        with self._lock:
            self._states[allocation.allocation_id] = KVAllocationState.COMMITTED
        try:
            self._facade.release_tmp_cache(
                allocation.req_id, allocation.request.session_id
            )
        except Exception:
            with self._lock:
                self._states[allocation.allocation_id] = KVAllocationState.QUARANTINED
            raise

    def quarantine(self, allocation: KVAllocation) -> None:
        with self._lock:
            current = self._states.get(allocation.allocation_id)
            if current is None:
                raise GlobalParamBindingError("unknown KV allocation")
            if current in {KVAllocationState.RELEASED, KVAllocationState.COMMITTED}:
                raise GlobalParamBindingError(
                    "finalized KV allocation cannot quarantine"
                )
            self._states[allocation.allocation_id] = KVAllocationState.QUARANTINED


__all__ = (
    "GlobalParamBindingError",
    "GlobalParamKVBinding",
    "GlobalParameterFacade",
    "KVAllocation",
    "KVAllocationRequest",
    "KVAllocationState",
    "KVBindingAlias",
    "KVPrefixScope",
)
