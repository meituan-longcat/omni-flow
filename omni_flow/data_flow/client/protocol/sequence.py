"""Backend-independent sequence protocol and compute submission lifecycle.

A provider owns matching, pinned reads, COW, transfers and publication.
Importing this contract never imports a storage backend or native extension.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from threading import RLock
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence, TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from torch import Tensor

from omni_flow.utils.native_runtime.calls import adapter_call, native_call, run_async
from omni_flow.utils.native_runtime.gates import KeyedGate

_BIND_LOCK = RLock()


def constrain_atomic_prefix(hit_len: int, metadata: Mapping[str, Any]) -> int:
    """Apply the common native atomic-group contract to a local DTO."""
    from omni_flow_data_flow_v2_native import constrain_atomic_prefix as constrain
    return constrain(hit_len, metadata)


@dataclass(frozen=True)
class ResourceDemand:
    """Engine requirements in a registered storage group's logical slot units.

    Resident slots include reusable read/COW slots, but exclude temporary
    workspace. This declaration grants no memory: native sequence ownership
    resolves reads, COW and physical allocation against the registered schema.
    """

    group_id: str
    resident_slots: int
    workspace_slots: int = 0

    def __post_init__(self):
        if not isinstance(self.group_id, str) or not self.group_id:
            raise ValueError("resource demand requires a non-empty group_id")
        for name in ("resident_slots", "workspace_slots"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"resource demand {name} must be a non-negative integer")


@dataclass(frozen=True)
class PrepareRequest:
    session_id: str
    request_id: str
    purpose: str = "generate"  # input, cursor, generate, allocation, diffusion
    history: bool = True
    kv: bool = True
    extend_len: int = 0
    truncate_len: int | None = None
    # A model hook may request retention of the immutable page containing a
    # rollback boundary. The selected provider verifies it against MM state.
    clip_source_len: int | None = None
    input_ids: Sequence[int] = ()
    hash_ids: Sequence[int] = ()
    page_size: int = 1
    history_binding: str = "history_info"
    binding: str = "kv_cache"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Existing model boundary policy executes locally while the provider keeps
    # the matched sources pinned. It is not serialized into an RPC. Business
    # overrides are async-only and joined by the original native prepare owner.
    select_prefix: Callable[["PreparedSequence"], Awaitable[int]] | None = None
    before_allocate: Callable[["PreparedSequence"], Awaitable[None]] | None = None
    allocation_intent: Any = None
    # None and () preserve the legacy homogeneous preparation path. Non-empty
    # demands are interpreted by the same native prefix-prepare owner, never by
    # a second Python allocator. The group's registered kind defines slot units.
    resource_demands: tuple[ResourceDemand, ...] | None = ()
    # Pure synchronous engine geometry, evaluated by native prepare after prefix
    # selection and before_allocate on its existing business callback executor.
    # Static and snapshot-derived declarations are mutually exclusive.
    resource_demands_for_snapshot: Callable[["PreparedSequence"], tuple[ResourceDemand, ...]] | None = None
    # Immutable startup schema only; Rust selects and acquires the payload before allocation.
    checkpoint_restore_plan: str | None = None
    parent_lease: str | None = None
    input_tensors: Mapping[str, Any] = field(default_factory=dict)
    input_metadata: Any = None
    input_start: int | None = None
    history_input_len: int | None = None  # None resolves the committed session length
    kv_input_len: int | None = None
    history_output_len: int | None = 0
    kv_output_len: int | None = None
    # Export single-consumer reader capabilities only when rows will be consumed.
    # The snapshot remains pinned; an explicit export can read it later.
    read_history: bool = True
    # True means the compute consumer receives all required newly staged input
    # fields directly. Otherwise export the full pinned history, joining its
    # input copy Future before issuing reader capabilities.
    direct_input: bool = True

    # Original controller request and immutable serving epoch. These are only
    # transport declarations; the Rust scheduler alone authorizes admission.
    serving_request: int | None = None
    serving_epoch: int | None = None
    # Retained writer allocations need an activation completion operation,
    # rather than keeping admission borrowed for the allocation's lifetime.
    serving_checkpoint: bool = False
    # Explicit deployment membership, ordered by replica-local TP rank.
    kv_replica_participants: tuple[int, ...] | None = None

    def __post_init__(self):
        members = self.kv_replica_participants
        if members is not None and (not isinstance(members, tuple) or not 1 <= len(members) <= 64
                or any(type(member) is not int or not 0 <= member < 2**32 for member in members)
                or len(set(members)) != len(members)):
            raise ValueError("KV replica participants must be a unique ordered tuple of u32 IDs")
        if members is not None and not self.kv:
            raise ValueError("KV replica selection requires KV preparation")
        if type(self.direct_input) is not bool:
            raise TypeError('direct_input must be a boolean')
        if type(self.serving_checkpoint) is not bool:
            raise TypeError('serving_checkpoint must be a boolean')
        if self.serving_checkpoint and self.serving_request is None:
            raise ValueError('serving checkpoint requires a serving request and epoch')
        if (self.serving_request is None) != (self.serving_epoch is None):
            raise ValueError('serving request and epoch must be supplied together')
        for name in ('serving_request', 'serving_epoch'):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or not 0 < value < 2**64):
                raise ValueError(f'{name} must be a positive u64')
        if self.resource_demands is None:
            object.__setattr__(self, "resource_demands", ())
        if not isinstance(self.resource_demands, tuple) or any(
            not isinstance(item, ResourceDemand) for item in self.resource_demands
        ):
            raise TypeError("resource_demands must be a tuple of ResourceDemand values")
        if self.resource_demands_for_snapshot is not None:
            from inspect import iscoroutinefunction
            if (iscoroutinefunction(self.resource_demands_for_snapshot)
                    or iscoroutinefunction(getattr(self.resource_demands_for_snapshot, "__call__", None))):
                raise TypeError("resource_demands_for_snapshot must be synchronous")
            if not callable(self.resource_demands_for_snapshot):
                raise TypeError("resource_demands_for_snapshot must be callable")
            if self.resource_demands:
                raise ValueError("static and snapshot resource demands are mutually exclusive")
        group_ids = [item.group_id for item in self.resource_demands]
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("resource demand group_id values must be unique")
        if type(self.read_history) is not bool:
            raise ValueError("read_history must be boolean")
        if not self.session_id or not self.request_id:
            raise ValueError("prepare requires session and request identity")
        if self.purpose not in {
            "input",
            "cursor",
            "generate",
            "allocation",
            "diffusion",
        }:
            raise ValueError("unknown prepare purpose")
        for name in ("extend_len", "page_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not self.page_size:
            raise ValueError("page_size must be positive")
        for name in ("truncate_len",
                     "clip_source_len",
                     "history_input_len", "kv_input_len", "history_output_len", "kv_output_len"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be non-negative or None")
        if self.clip_source_len is not None and self.clip_source_len != self.truncate_len:
            raise ValueError("clip source must equal the requested rollback boundary")
        if self.hash_ids and len(self.hash_ids) != len(self.input_ids):
            raise ValueError("input/hash lengths differ")
        if self.purpose == "generate" and not self.history and not self.input_ids:
            raise ValueError("history-free generate needs real input IDs")



@dataclass(frozen=True)
class PageListIntent:
    """One independently addressed KV page chain in a request."""

    list_id: str
    binding: str
    page_size: int
    allocation_intent: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if (not isinstance(self.list_id, str) or not self.list_id
                or not isinstance(self.binding, str) or not self.binding):
            raise ValueError("page list requires an ID and a KV binding")
        if type(self.page_size) is not int or self.page_size <= 0:
            raise ValueError("page list size must be positive")
        if self.allocation_intent is None:
            raise ValueError("page list requires an allocation intent")


@dataclass(frozen=True)
class MatchAllocManyRequest:
    """Several page chains owned by one request and session."""

    session_id: str
    request_id: str
    lists: tuple[PageListIntent, ...]
    purpose: str = "diffusion"

    def __post_init__(self):
        if (not isinstance(self.session_id, str) or not self.session_id
                or not isinstance(self.request_id, str) or not self.request_id):
            raise ValueError("page lists require session and request identity")
        if self.purpose not in {"allocation", "diffusion"}:
            raise ValueError("page lists require allocation or diffusion purpose")
        if not self.lists or any(not isinstance(item, PageListIntent) for item in self.lists):
            raise ValueError("page lists require nonempty PageListIntent entries")
        if len({item.list_id for item in self.lists}) != len(self.lists):
            raise ValueError("page list IDs must be unique")


@dataclass(frozen=True)
class PreparedSequence:
    lease: str
    version: int
    total_len: int
    history_hit_len: int = 0
    kv_hit_len: int = 0
    # History keeps only the residual hash page; arbitrary historical ranges
    # require an explicit native async query on the held lease. KV-only input
    # still owns its directly supplied hash rows.
    input_ids: Tensor | Sequence[int] = ()
    hash_ids: Sequence[int] = ()
    hash_tail: tuple[int, ...] = ()
    content_page_ids: tuple[int, ...] = ()
    matched_content_pages: int = 0
    # Final COMPUTE boundary, after seam and model policy, never just hit count.
    prefix_len: int = 0
    assignment: Any = None  # PageSlotAssignment, local consumer layout
    # Allocation addressing is independent of whether the request owns history
    # or engine resources. Opaque arenas have no canonical token-page sequence.
    allocation_layout: Literal["unallocated", "token_pages", "opaque_slots"] = "unallocated"
    history_read: Mapping[str, Any] = field(default_factory=dict)
    history_write: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    checkpoint_restore: Mapping[str, Any] | None = None
    ready: Any = None  # Native completion; must be satisfied before engine reads.
    exists: bool = True
    remaining_budget: int | None = None
    history_input_len: int | None = None
    kv_input_len: int | None = None
    history_output_len: int | None = None
    kv_output_len: int | None = None
    # Value projections of the same allocation receipt, not resource authority.
    slots_by_rank: Mapping[str, list[int]] | None = None
    slots_by_pool: Mapping[str, list[int]] | None = None

    def __post_init__(self):
        if self.allocation_layout not in ("unallocated", "token_pages", "opaque_slots"):
            raise ValueError("unknown sequence allocation layout")
        if self.allocation_layout == "opaque_slots":
            if self.assignment is not None or self.slots_by_rank is not None:
                raise ValueError("opaque slots cannot expose canonical token-page assignment")
            if not self.slots_by_pool:
                raise ValueError("opaque allocation requires native per-pool slot projections")
            for pool, slots in self.slots_by_pool.items():
                if not isinstance(pool, str) or not pool:
                    raise ValueError("opaque allocation requires explicit pool identities")
                if any(type(slot) is not int or slot < 0 for slot in slots):
                    raise ValueError("opaque allocation slots must be nonnegative native indices")
                if len(set(slots)) != len(slots):
                    raise ValueError("opaque allocation repeats a physical slot in one pool")
            if self.prefix_len or self.kv_hit_len:
                raise ValueError("opaque prefix reuse requires a native checkpoint restore contract")
        elif self.allocation_layout == "token_pages" and self.assignment is None:
            raise ValueError("token-page allocation requires a canonical assignment")


@dataclass(frozen=True)
class PublishRequest:
    session_id: str
    request_id: str
    history: Mapping[str, Any] = field(default_factory=dict)
    history_start: int = 0
    history_metadata: Any = None
    page_ids: tuple[int, ...] = ()
    slots: tuple[int, ...] = ()
    kv_start: int = 0
    kv_end: int = 0
    history_binding: str = "history_info"
    binding: str = "kv_cache"
    lease: str | None = None
    proof: Any = None
    finalized: bool = False
    write_session_meta: bool = True

    def __post_init__(self):
        if not self.session_id or not self.request_id:
            raise ValueError("publish requires session and request identity")
        if self.page_ids and len(self.page_ids) != len(self.slots):
            raise ValueError("publication pages/slots differ")
        if not 0 <= self.kv_start <= self.kv_end or self.history_start < 0:
            raise ValueError("invalid publication range")
        if type(self.write_session_meta) is not bool:
            raise TypeError("write_session_meta must be a bool")


class SequenceProvider(Protocol):
    async def match_alloc_async(self, request: PrepareRequest) -> PreparedSequence: ...
    async def prepare_async(self, request: PrepareRequest) -> PreparedSequence: ...
    async def match_alloc_many_async(self, request: MatchAllocManyRequest) -> dict[str, PreparedSequence]: ...

    def publish(self, request: PublishRequest) -> Any:
        """Submit without waiting; native owner retains sources through ACK."""
        ...

    async def sync_async(self, session_id: str) -> bool: ...
    async def wait_ready_async(self, prepared: PreparedSequence) -> None: ...
    async def resolve_views_async(self, views: Mapping[str, Any], *, lease: str) -> Mapping[str, Any]: ...
    async def close_prepared_async(self, prepared: PreparedSequence) -> None: ...
    async def release_async(self, request_id: str, session_id: str) -> None: ...
    async def cancel_async(self, *, req_id: str, session_id: str) -> Mapping[str, Any]: ...
    async def hold_session_async(self, *, session_id: str, request_id: str, role=None, ipc=None,
                                 preload_targets=()): ...
    async def release_session_async(self, lease): ...
    async def prepare_finish_async(self, req_id: str, session_id: str, cancel=False): ...


def match_alloc_many_steps(provider, request, io_context=None):
    """Adapt real async business overrides to the shared native batch owner."""
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.calls import native_callback_call
    return (yield native_callback_call(native, "prepare_many_callbacks",
        provider=provider, request=request, io_context=io_context, async_callbacks=True))


class UnimplementedSequenceProvider:
    def _missing(self, *args, **kwargs):
        raise NotImplementedError(
            "Data Flow sequence provider is not installed: implement prepare, "
            "publish, wait_ready and release for the selected backend"
        )

    native_lifecycle_binding = prepare = publish = cancel = wait_ready = resolve_views = release = _missing


class SequenceIO:
    """Serialize submission only; MM owns publication dependencies and fences.

    Keep source references until acknowledged. The native MM serializes a
    writer's page publications; submitting the next page never polls the
    predecessor from the model thread. Reads and explicit final drain wait
    for every submitted publication.
    """

    def __init__(self, provider: SequenceProvider):
        self.provider = provider
        import omni_flow_data_flow_v2_native as native
        self._state = native.NativeSequenceIOState()
        bridge = getattr(provider, "native_bridge", None)
        self._provider_async = bridge is not None
        self._native_bridge = bridge if bridge is not None else native
        self._gate = KeyedGate(self._native_bridge)

    def _lane(self, session_id):
        return self._gate.scope(session_id)

    def _provider_call(self, name, *args):
        # Providers own MM IO. Async request paths require an explicit native
        # async adapter, including custom providers; never offload sync IO.
        return adapter_call(self.provider, name, *args)

    def stage_input(self, request: PublishRequest) -> None:
        """Retain current rows locally; generate folds them into its prepare.

        There is no publication/copy RPC here. The native prepare queues history
        fills and returns direct current-input views so compute can overlap it.
        """
        with self._lane(request.session_id):
            self._state.stage(request.session_id, request.request_id, request)

    async def stage_input_async(self, request: PublishRequest) -> None:
        async with self._gate.scope_async(request.session_id):
            self._state.stage(request.session_id, request.request_id, request)

    async def sync_async(self, session_id):
        async with self._gate.scope_async(session_id):
            from omni_flow.utils.native_runtime.asyncio import call_native
            return await call_native(self._state.sync_async, self._native_bridge.NativeCompletionPort,
                                     session=session_id, **self._native_lifecycle())

    async def close_prepared_async(self, prepared):
        """Retire a fenced operation view; keep the published session intact."""
        return await self.provider.close_prepared_async(prepared)

    async def wait_ready_async(self, prepared):
        """Await one prepared sequence's ready fence through the installed provider."""
        return await self.provider.wait_ready_async(prepared)

    async def wait_all_ready_async(self, prepared_items):
        """Await all prepared sequences concurrently without per-caller boilerplate."""
        items = tuple(prepared_items)
        if not items:
            return
        if len(items) == 1:
            await self.provider.wait_ready_async(items[0])
            return
        import asyncio
        await asyncio.gather(*(self.provider.wait_ready_async(item) for item in items))

    async def drain_async(self, session_id):
        return await self.sync_async(session_id)

    def _native_lifecycle(self):
        provider, publications, owner = self.provider.native_lifecycle_binding()
        return dict(provider=provider, publications=publications, provider_owner=owner,
                    gate=self._gate._gate, owner=self._gate._owner())

    def native_completion_binding(self):
        """Reuse native settlement only when the actual IO hooks are unchanged."""
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        for name in ("sync_async", "drain_async", "confirmed_lengths_async"):
            if not is_default_hook(getattr(self, name), getattr(SequenceIO, name)):
                return None
        return dict(state=self._state, **self._native_lifecycle())

    def native_release_completion_binding(self):
        """Final settlement may bypass only the unchanged release hook."""
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if not is_default_hook(self.release_async, SequenceIO.release_async):
            return None
        return self.native_completion_binding()

    def _sync_steps(self, session_id):
        return (yield native_call(self._state, "sync", session=session_id, **self._native_lifecycle()))

    def confirmed_lengths(self, session_id: str, request_id: str) -> tuple[int | None, int | None]:
        """Return endpoints of this request's acknowledged page publications."""
        with self._lane(session_id):
            return self._state.lengths(session_id, request_id)

    async def confirmed_lengths_async(self, session_id, request_id):
        async with self._gate.scope_async(session_id):
            return self._state.lengths(session_id, request_id)

    async def prepare_async(self, request: PrepareRequest) -> PreparedSequence:
        from omni_flow.utils.native_runtime.calls import run_owned
        async with self._gate.scope_async(request.session_id):
            binding = getattr(self.provider, "native_prepare_io_binding", None)
            prepare = binding(request) if binding is not None else None
            context = self._native_bridge.NativeSequencePrepareContext(
                self._state, **self._native_lifecycle())
            if prepare is not None:
                # The explicit native adapter enters and commits this context
                # inside its owned Future; no intermediate Python IO driver.
                return await run_owned(lambda: prepare(request, context))
            return await run_async(self._prepare_override_steps(request, context), self._native_bridge)

    def _prepare_override_steps(self, request, context):
        from omni_flow.utils.native_runtime.calls import native_callback_call
        callback = getattr(self.provider, "match_alloc_async", None)
        if not callable(callback):
            callback = self.provider.prepare_async
        if not callable(callback):
            raise TypeError("sequence provider requires an explicit async preparation method")
        return (yield native_callback_call(self._native_bridge, "prepare_callback",
            callback=callback, request=request, io_context=context, async_callbacks=True))

    async def history_views_async(self, request):
        from omni_flow.utils.native_runtime.calls import run_owned
        async with self._gate.scope_async(request.session_id):
            binding = getattr(self.provider, "native_history_views_io_binding", None)
            prepare = binding(request) if binding is not None else None
            context = self._native_bridge.NativeSequencePrepareContext(
                self._state, **self._native_lifecycle())
            if prepare is not None:
                return await run_owned(lambda: prepare(request, context))
            return await run_async(self._history_views_override_steps(request, context), self._native_bridge)

    def _history_views_override_steps(self, request, context):
        from omni_flow.utils.native_runtime.calls import native_callback_call
        prepare = getattr(self.provider, "match_alloc_async", None)
        if not callable(prepare):
            prepare = self.provider.prepare_async
        ready_binding = getattr(self.provider, "native_history_ready_binding", None)
        wait_ready = None if ready_binding is not None and ready_binding() else self.provider.wait_ready_async
        read_binding = getattr(self.provider, "native_history_read_binding", None)
        client = read_binding() if read_binding is not None else None
        resolve_views = None if client is not None else self.provider.resolve_views_async
        return (yield native_callback_call(self._native_bridge, "history_views_callback",
            callback=prepare, request=request, io_context=context, client=client,
            wait_ready=wait_ready, resolve_views=resolve_views, async_callbacks=True))

    match_alloc_async = prepare_async

    async def match_alloc_many_async(self, request):
        if not isinstance(request, MatchAllocManyRequest):
            raise TypeError("match_alloc_many requires MatchAllocManyRequest")
        async with self._gate.scope_async(request.session_id):
            binding = getattr(self.provider, "native_prepare_many_io_binding", None)
            prepare = binding(request) if binding is not None else None
            if prepare is not None:
                from omni_flow.utils.native_runtime.calls import run_owned
                context = self._native_bridge.NativeSequencePrepareContext(
                    self._state, **self._native_lifecycle())
                return await run_owned(lambda: prepare(request, context))
            context = self._native_bridge.NativeSequencePrepareContext(
                self._state, **self._native_lifecycle())
            return await run_async(self._match_alloc_many_steps(request, context), self._native_bridge)

    def _match_alloc_many_steps(self, request, context):
        from omni_flow.utils.native_runtime.calls import native_callback_call
        callback = getattr(self.provider, "match_alloc_many_async", None)
        if callable(callback):
            return (yield native_callback_call(self._native_bridge, "prepare_many_callback",
                callback=callback, request=request, io_context=context, async_callbacks=True))
        return (yield from match_alloc_many_steps(self.provider, request, context))

    def publish(self, request: PublishRequest) -> Any:
        with self._lane(request.session_id):
            return self._submit_publication(request)

    async def publish_async(self, request: PublishRequest) -> Any:
        async with self._gate.scope_async(request.session_id):
            # Provider publish submits an owned native operation and returns
            # its receipt immediately; it must not wait for physical IO.
            return self._submit_publication(request)

    def _submit_publication(self, request):
        provider, publications, _ = self.provider.native_lifecycle_binding()
        return self._state.publish(provider, publications, request,
                                   json.dumps(request.history_metadata or {}))

    async def release_async(self, request_id, session_id):
        async with self._gate.scope_async(session_id):
            from omni_flow.utils.native_runtime.asyncio import call_native
            return await call_native(self._state.release_async, self._native_bridge.NativeCompletionPort,
                                     session=session_id, request=request_id, **self._native_lifecycle())



def sequence_provider_for(owner: Any) -> SequenceProvider | None:
    """Resolve the installed sequence provider on an owner or its manager."""
    manager = getattr(owner, "memory_manager", None)
    if manager is None:
        manager = getattr(owner, "params_manager", None)
    for candidate in (owner, manager):
        if candidate is None:
            continue
        provider = getattr(candidate, "sequence_provider", None)
        if provider is not None:
            return provider
    return None


def sequence_io(owner: Any) -> SequenceIO:
    """Bind once to the explicitly installed sequence provider on the owner/MM."""
    with _BIND_LOCK:
        io = getattr(owner, "_sequence_io", None)
        if io is None:
            provider = sequence_provider_for(owner)
            io = SequenceIO(provider if provider is not None else UnimplementedSequenceProvider())
            owner._sequence_io = io
        return io


async def history_views_async(owner, session_id, request_id, *, end_len=None, metadata=None):
    """Prepare, fence and restore through one native owner."""
    io = sequence_io(owner)
    return await io.history_views_async(PrepareRequest(
        session_id=session_id, request_id=request_id, purpose="cursor",
        history=True, kv=False, history_input_len=end_len, metadata=metadata or {}))
