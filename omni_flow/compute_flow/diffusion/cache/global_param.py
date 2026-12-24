# SPDX-License-Identifier: Apache-2.0
"""Thin GlobalParameter binding over the existing page-allocation facade."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from omni_flow_data_flow_v2_native import NativeKVAllocationPolicy, NativeKVAllocationError
from typing import Protocol

from omni_flow.data_flow.client.allocation import (
    PageAllocationIntent,
    PageSlotAssignment,
    plan_contiguous_pages,
)

from omni_flow.data_flow.client.protocol.sequence import (
    PrepareRequest, PublishRequest, PreparedSequence, SequenceIO, UnimplementedSequenceProvider,
    sequence_provider_for,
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


GlobalParamBindingError = NativeKVAllocationError


class GlobalParameterFacade(Protocol):
    """Owner exposing the native v2 compute SDK, with no V1 fallback."""
    sequence_provider: object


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
    RELEASING = "releasing"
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
    prepared: PreparedSequence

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
        *, history_bindings: tuple[str, ...] = (),
    ) -> None:
        aliases = tuple(aliases)
        if not aliases or not all(isinstance(item, KVBindingAlias) for item in aliases):
            raise GlobalParamBindingError("aliases must contain KVBindingAlias")
        if len({item.alias for item in aliases}) != len(aliases):
            raise GlobalParamBindingError("aliases contains duplicates")
        self._io = SequenceIO(sequence_provider_for(facade) or UnimplementedSequenceProvider())
        configure = getattr(self._io.provider, "configure_publication_roster", None)
        if history_bindings:
            raise GlobalParamBindingError(
                "history_info has been removed; diffusion bindings accept KV parameters only"
            )
        if configure is not None:
            # These are the complete explicit startup bindings, not aliases
            # inferred from whichever request branch allocates first.
            configure(tuple(item.param_name for item in aliases))
        self.facade = facade
        self._aliases = {item.alias: item for item in aliases}
        self._native = NativeKVAllocationPolicy()

    def alias(self, name: str) -> KVBindingAlias:
        try:
            return self._aliases[name]
        except KeyError as exc:
            raise GlobalParamBindingError(
                f"unknown GP binding alias: {name!r}"
            ) from exc

    async def allocate_async(self, alias: str, request: KVAllocationRequest) -> KVAllocation:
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
        req_id = request.request_generation.request_key.gc_id
        parent_session = request.request_generation.request_key.session_id
        self.facade.resolve_request(req_id, parent_session)
        self._native.reserve(allocation_id)
        try:
            prepared = await self._io.prepare_async(PrepareRequest(
                session_id=parent_session, request_id=req_id,
                purpose="diffusion", history=request.prefix_scope is KVPrefixScope.HISTORY,
                kv=True, binding=binding.param_name, page_size=binding.layout.page_size,
                extend_len=request.current_tokens, allocation_intent=intent,
                metadata={"allocation_label": allocation_id, "branch_id": request.branch_id,
                          "scratch_generation": request.scratch_generation,
                          "layout_digest": binding.layout.digest,
                          "prefix_scope": request.prefix_scope.value},
            ))
            await self._io.wait_ready_async(prepared)
            assignment = prepared.assignment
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
                prepared,
            )
        except BaseException:
            # Retire the acknowledged original allocation, never the parent
            # request. An unknown RPC remains owned by that parent; provider
            # cleanup retains acknowledged handles when retirement fails.
            try:
                if "prepared" in locals():
                    await self._io.close_prepared_async(prepared)
            except BaseException as cleanup_error:
                self._native.allocation_failed(allocation_id, True)
                raise GlobalParamBindingError(
                    "KV allocation completion is unknown and cleanup failed; "
                    "identity quarantined"
                ) from cleanup_error
            self._native.allocation_failed(allocation_id, False)
            raise
        self._native.activate(allocation_id)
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
        return KVAllocationState(self._native.state(allocation.allocation_id))

    def require_active(self, allocation: KVAllocation) -> None:
        self._native.require_active(allocation.allocation_id)

    def native_settlement_binding(self, access):
        """Bind original native owners only for unchanged async IO hooks."""
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        for actual, default in (
            (self.complete_async, GlobalParamKVBinding.complete_async),
            (self._close_async, GlobalParamKVBinding._close_async),
            (self._io.close_prepared_async, SequenceIO.close_prepared_async),
            (getattr(self._io.provider, "close_prepared_async", None), DataFlowV2Sequence.close_prepared_async),
            (access.wait_async, NativeForwardAccess.wait_async),
        ):
            if not is_default_hook(actual, default):
                return None
        binding = self._io.native_completion_binding()
        if binding is not None:
            binding["batch"] = access._batch
        return binding

    def native_rollback_binding(self, access):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        for actual, default in (
            (self.release_async, GlobalParamKVBinding.release_async),
            (self._close_async, GlobalParamKVBinding._close_async),
            (self._io.close_prepared_async, SequenceIO.close_prepared_async),
            (getattr(self._io.provider, "close_prepared_async", None), DataFlowV2Sequence.close_prepared_async),
        ):
            if not is_default_hook(actual, default):
                return None
        if access is None:
            return dict(producers=[], grants=[])
        if not is_default_hook(access.finish_private_async, NativeForwardAccess.finish_private_async):
            return None
        return dict(batch=access._batch, producers=access.producers, grants=access.grants)

    async def publish_sequence_async(self, allocation, publication, *, history=None, proof=None):
        """One native transaction for canonical KV and optional history."""
        self.require_active(allocation)
        return await self._io.publish_async(PublishRequest(
            session_id=allocation.request.request_generation.request_key.session_id, request_id=allocation.req_id,
            binding=allocation.binding.param_name, lease=allocation.prepared.lease,
            page_ids=tuple(publication.content_page_ids),
            slots=tuple(allocation.writable_slots),
            kv_start=publication.prefix_len, kv_end=publication.end_len,
            history_binding="history_info" if history is None else history.param_name,
            history={} if history is None else history.values,
            history_start=0 if history is None else history.start_idx,
            history_metadata=None if history is None else history.session_metadata.to_dict(),
            proof=proof,
        ))

    async def release_async(self, allocation: KVAllocation) -> None:
        await self._close_async(allocation, committed=False)

    async def complete_async(self, allocation: KVAllocation) -> None:
        await self._close_async(allocation, committed=True)

    async def _close_async(self, allocation: KVAllocation, *, committed: bool) -> None:
        self._native.begin_close(allocation.allocation_id)
        try:
            await self._io.close_prepared_async(allocation.prepared)
        except BaseException:
            self._native.quarantine(allocation.allocation_id)
            raise
        self._native.finish_close(allocation.allocation_id, committed)

    def quarantine(self, allocation: KVAllocation) -> None:
        self._native.quarantine(allocation.allocation_id)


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
