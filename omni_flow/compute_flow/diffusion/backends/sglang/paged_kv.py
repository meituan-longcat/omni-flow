# SPDX-License-Identifier: Apache-2.0
"""GlobalParameter page-table plans for SGLang diffusion leaf forwards."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import (
    adapter_call,
    business_call,
    native_call,
    paired_business_call,
)

from omni_flow.data_flow.client.protocol.sequence import (
    MatchAllocManyRequest, PageListIntent, PublishRequest,
    SequenceIO, UnimplementedSequenceProvider, sequence_provider_for,
)

import inspect
import math
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from threading import RLock
from time import perf_counter
from typing import Any

from ...artifacts import (
    ArtifactKind,
    ArtifactSpec,
    FenceRef,
    LeaseRef,
    Ownership,
    PagedKVAccess,
    PagedKVViewRef,
    PageRange,
    TensorHandle,
)
from ...identity import FrozenParams, RequestGeneration, stable_digest


logger = logging.getLogger(__name__)


class PagedKVPlannerError(RuntimeError):
    pass


class PrefixResidency(str, Enum):
    """How one prefix participates in the shared paged-KV pool."""

    NONE = "none"
    RESIDENT = "resident"
    CACHEABLE_CAUSAL = "cacheable_causal"
    PRIVATE = "private"


@dataclass(frozen=True, slots=True)
class PagedKVBranch:
    """One immutable prefix plus independently writable diffusion suffix.

    ``prefix_hash_ids`` declares pages that an upstream producer already
    published and therefore must hit in full. ``cacheable_causal_*`` allows a
    cold miss to be computed and published here. It is intentionally causal:
    page-chain suffix materialization is invalid for a bidirectional prefix
    whose earlier K/V depends on later tokens.
    """

    branch_id: str
    extend_tokens: int
    prefix_hash_ids: tuple[int, ...] = ()
    cacheable_causal_prefix_hash_ids: tuple[int, ...] = ()
    private_prefix_tokens: int = 0
    # Already-derived immutable upstream pages. No token-hash reconstruction
    # is needed for a resident prefix; the normal allocation pins every page.
    resident_page_ids: tuple[int, ...] = ()
    resident_tokens: int = 0
    prefix_residency: PrefixResidency = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.branch_id, str) or not self.branch_id:
            raise PagedKVPlannerError("branch_id must be non-empty")
        if (
            isinstance(self.extend_tokens, bool)
            or not isinstance(self.extend_tokens, int)
            or self.extend_tokens <= 0
        ):
            raise PagedKVPlannerError("extend_tokens must be positive")
        hashes = tuple(self.prefix_hash_ids)
        pages = tuple(self.resident_page_ids)
        if (type(self.resident_tokens) is not int or self.resident_tokens < 0
                or bool(pages) != bool(self.resident_tokens)
                or any(type(value) is not int or not 0 <= value < 2**64 for value in pages)):
            raise PagedKVPlannerError("resident pages require valid IDs and a token length")
        object.__setattr__(self, "resident_page_ids", pages)
        cacheable_hashes = tuple(self.cacheable_causal_prefix_hash_ids)
        private_tokens = self.private_prefix_tokens
        if (
            isinstance(private_tokens, bool)
            or not isinstance(private_tokens, int)
            or private_tokens < 0
        ):
            raise PagedKVPlannerError("private_prefix_tokens must be non-negative")
        if not all(
            isinstance(item, int) and not isinstance(item, bool) for item in hashes
        ):
            raise PagedKVPlannerError("prefix_hash_ids must contain integers")
        if not all(
            isinstance(item, int) and not isinstance(item, bool)
            for item in cacheable_hashes
        ):
            raise PagedKVPlannerError(
                "cacheable_causal_prefix_hash_ids must contain integers"
            )
        if sum(bool(item) for item in (hashes, pages, cacheable_hashes, private_tokens)) > 1:
            raise PagedKVPlannerError(
                "a branch cannot combine resident, cacheable, and private prefixes"
            )
        object.__setattr__(self, "prefix_hash_ids", hashes)
        object.__setattr__(
            self, "cacheable_causal_prefix_hash_ids", cacheable_hashes
        )
        if hashes or pages:
            residency = PrefixResidency.RESIDENT
        elif cacheable_hashes:
            residency = PrefixResidency.CACHEABLE_CAUSAL
        elif private_tokens:
            residency = PrefixResidency.PRIVATE
        else:
            residency = PrefixResidency.NONE
        object.__setattr__(self, "prefix_residency", residency)

    @property
    def prefix_tokens(self) -> int:
        return len(
            self.prefix_hash_ids or self.cacheable_causal_prefix_hash_ids
        ) or self.resident_tokens or self.private_prefix_tokens

    @property
    def requires_cache_materialization(self) -> bool:
        return self.prefix_residency is PrefixResidency.CACHEABLE_CAUSAL

    @property
    def requires_private_materialization(self) -> bool:
        return self.prefix_residency is PrefixResidency.PRIVATE


@dataclass(frozen=True, slots=True)
class PagedKVPrefixMiss:
    """Writable suffix of one content-addressed prefix that missed GP.

    The match is always a page-chain prefix, so ``token_start`` is also the
    input offset from which a model-specific prefill must run.  The common
    planner owns publication; model code only supplies the numerical forward.
    """

    branch_id: str
    token_start: int
    token_stop: int
    slot_ids: Any
    page_slots: tuple[int, ...]
    page_ids: tuple[int, ...]
    owner_id: str
    session_id: str

    @property
    def token_count(self) -> int:
        return self.token_stop - self.token_start


@dataclass(frozen=True, slots=True)
class PagedKVSlotPlan:
    seq_lens: tuple[int, ...]
    extend_prefix_lens: tuple[int, ...]
    extend_seq_lens: tuple[int, ...]
    slot_ids: Any
    req_pool_indices: tuple[int, ...]
    prefix_slot_ids: Any | None
    row_prefix_slot_ids: tuple[Any | None, ...]
    prefix_misses: tuple[PagedKVPrefixMiss | None, ...]
    row_views: tuple[tuple[PagedKVViewRef, ...], ...]
    owner_refs: tuple[tuple[str, str], ...]


class SglangPagedKVPlanner:
    """Allocate GP scratch by request generation and release it strictly."""

    def __init__(
        self,
        facade: Any,
        *,
        param_name: str,
        page_size: int,
        page_capacity: int,
        device: Any,
        layout_digest: str | None = None,
        resource_hook: Any = None,
    ) -> None:
        from omni_flow_data_flow_v2_native import NativePagedResourcePlanner
        self._resource_planner = NativePagedResourcePlanner(resource_hook)
        self._io = SequenceIO(sequence_provider_for(facade) or UnimplementedSequenceProvider())
        self._prepared = {}
        self._parents = {}
        self._forward_accesses = {}
        self._workspaces = {}
        self._owner_workspaces = {}
        self._prefix_workspaces = {}
        self._slot_projector = None
        if not isinstance(param_name, str) or not param_name:
            raise PagedKVPlannerError("param_name must be non-empty")
        for name, value in (("page_size", page_size), ("page_capacity", page_capacity)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise PagedKVPlannerError(f"{name} must be positive")
        configure = getattr(self._io.provider, "ensure_publication_roster", None) or getattr(self._io.provider, "configure_publication_roster", None)
        if configure is not None:
            # Validate this consumer against the complete frozen startup roster;
            # initialize its single binding only when no roster exists yet.
            configure((param_name,))
        self.facade = facade
        self.param_name = param_name
        self.page_size = page_size
        self.page_capacity = page_capacity
        self.device = device
        self.layout_digest = layout_digest or stable_digest(
            "diffusion-v2/sglang-kv-layout", param_name, page_size, page_capacity
        )
        self._owners: dict[str, list[tuple[str, str]]] = {}
        self._materialization_states: dict[str, str] = {}
        self._lock = RLock()
        self._profile = os.environ.get(
            "OMNI_FLOW_DIFFUSION_ORCHESTRATOR_PROFILE", ""
        ).strip().lower() in {"1", "true", "yes", "on"}

    def _token_locations(self, slots: Sequence[int], token_count: int):
        import torch
        from omni_flow.compute_flow.llm.backends.slot_projection import SlotProjector

        needed = math.ceil(token_count / self.page_size) if token_count else 0
        if len(slots) != needed:
            raise PagedKVPlannerError(
                f"page slot count mismatch: actual={len(slots)} expected={needed}"
            )
        if token_count == 0:
            return torch.empty(0, dtype=torch.int32, device=self.device)
        projector = self._slot_projector
        if projector is None:
            with self._lock:
                projector = self._slot_projector
                if projector is None:
                    projector = SlotProjector(page_size=self.page_size, device=self.device)
                    self._slot_projector = projector
        return projector.expand_prefix_indices(
            slots, token_count, offset=0, reserved_tokens=0
        ).to(torch.int32)

    def _view(
        self,
        generation: RequestGeneration,
        *,
        owner_id: str,
        branch_id: str,
        logical_row: str,
        token_count: int,
        slots: tuple[int, ...],
        access: PagedKVAccess,
        logical_start: int = 0,
    ) -> PagedKVViewRef:
        lease = LeaseRef(f"gp-tmp/{owner_id}", generation.generation, "global-parameter")
        fence = FenceRef(
            f"gp-ready/{owner_id}/{logical_row}",
            generation.generation,
            "global-parameter",
        )
        handle = TensorHandle(
            f"gp-kv/{self.param_name}/{owner_id}/{logical_row}",
            ArtifactSpec(
                f"kv.{branch_id}.{logical_row}",
                ArtifactKind.KV_CACHE,
                (self.page_capacity, self.page_size),
                "uint8",
                metadata=FrozenParams(
                    {
                        "page_size": self.page_size,
                        "page_capacity": self.page_capacity,
                        "pool_layout_digest": self.layout_digest,
                    }
                ),
            ),
            str(self.device),
            Ownership.BORROWED,
            generation=generation.generation,
            lease=lease,
            ready_fence=fence,
        )
        return PagedKVViewRef(
            f"kv-view/{owner_id}/{logical_row}",
            handle,
            0,
            self.page_size,
            (
                PageRange(
                    logical_start,
                    logical_start + token_count,
                    slots,
                    access,
                ),
            ),
            generation.generation,
            lease,
            ready_fence=fence,
            metadata=FrozenParams(
                {"branch_id": branch_id, "logical_row": logical_row}
            ),
        )

    @resource_program
    def _allocate_program(
        self,
        generation: RequestGeneration,
        *,
        session_id: str,
        branches: Sequence[PagedKVBranch],
        allocation_sequence: int = 0,
    ) -> PagedKVSlotPlan:
        import torch
        from omni_flow.data_flow.client.allocation import (
            PageAllocationIntent,
            PageSlotAssignment,
        )

        profile_started = perf_counter()
        rpc_seconds = 0.0
        index_seconds = 0.0
        if not isinstance(generation, RequestGeneration):
            raise PagedKVPlannerError("generation is invalid")
        rows = tuple(branches)
        if not rows or not all(isinstance(item, PagedKVBranch) for item in rows):
            raise PagedKVPlannerError("branches must contain PagedKVBranch")
        if len({item.branch_id for item in rows}) != len(rows):
            raise PagedKVPlannerError("branch IDs must be unique")
        # Native strategies declare resources; the common Rust planner validates
        # geometry before any MM allocation. Hooks retain the numerical layout.
        try:
            if self._resource_planner.has_hook:
                resource_plan = yield native_call(self._resource_planner, "plan_branches",
                    page_size=self.page_size, branches=rows)
            else:
                resource_plan = self._resource_planner.plan_branches(self.page_size, rows)
        except ValueError as error:
            raise PagedKVPlannerError(str(error)) from error
        resource_branches = resource_plan.branches
        generation_key = generation.digest
        with self._lock:
            if generation_key in self._owners:
                raise PagedKVPlannerError("generation already owns a KV plan")
            self._owners[generation_key] = []

        prefix_parts = []
        extend_parts = []
        row_prefix_parts: list[Any | None] = []
        prefix_misses: list[PagedKVPrefixMiss | None] = []
        row_views: list[tuple[PagedKVViewRef, ...]] = []
        try:
            specs = []
            page_lists = []
            for row_index, branch in enumerate(rows):
                owner_id = "diffusion-v2/" + stable_digest(
                    "diffusion-v2/sglang-kv-owner",
                    generation,
                    allocation_sequence,
                    row_index,
                    branch.branch_id,
                )
                with self._lock:
                    self._owners[generation_key].append((owner_id, session_id))
                    self._parents[owner_id] = (generation.request_key.gc_id, generation.request_key.session_id)
                resource = resource_branches[row_index]
                prefix_page_ids = tuple(resource["intent"]["read_page_ids"])
                intent = PageAllocationIntent(**resource["intent"])
                page_lists.append(PageListIntent(
                    list_id=owner_id, binding=self.param_name,
                    page_size=self.page_size, allocation_intent=intent,
                    metadata={
                        "allow_prefix_miss": resource["allow_prefix_miss"],
                        "layout_digest": self.layout_digest,
                        "allocation_label": owner_id,
                    },
                ))
                specs.append((branch, owner_id, prefix_page_ids, row_index))
            parent = generation.request_key
            rpc_started = perf_counter()
            prepared_lists = (yield adapter_call(self._io, "match_alloc_many", MatchAllocManyRequest(
                session_id=parent.session_id, request_id=parent.gc_id,
                lists=tuple(page_lists),
            )))
            for owner_id, prepared in prepared_lists.items():
                self._prepared[owner_id] = prepared
            prepared_values = tuple(prepared_lists.values())
            if len(prepared_values) == 1:
                yield self._io._provider_call("wait_ready", prepared_values[0])
            elif len(prepared_values) > 1:
                if inspect.iscoroutinefunction(getattr(self._io.provider, "wait_ready_async", None)):
                    yield business_call(partial(self._io.wait_all_ready_async, prepared_values))
                else:
                    for prepared in prepared_values:
                        yield self._io._provider_call("wait_ready", prepared)
            rpc_seconds += perf_counter() - rpc_started
            for branch, owner_id, prefix_page_ids, row_index in specs:
                assignment = prepared_lists[owner_id].assignment
                if not isinstance(assignment, PageSlotAssignment):
                    raise PagedKVPlannerError("GP returned an invalid page assignment")
                try:
                    bound = resource_plan.bind(row_index, assignment.read_slots, assignment.writable_slots)
                except ValueError as error:
                    raise PagedKVPlannerError(str(error)) from error
                matched_slots = tuple(bound["matched"])
                prefix_slots_raw = tuple(bound["prefix"])
                query_slots_raw = tuple(bound["suffix"])
                missing_pages = len(prefix_slots_raw) - len(matched_slots)
                index_started = perf_counter()
                prefix_slots = self._token_locations(
                    prefix_slots_raw, branch.prefix_tokens
                )
                extend_slots = self._token_locations(
                    query_slots_raw, branch.extend_tokens
                )
                prefix_parts.append(prefix_slots)
                row_prefix_parts.append(
                    prefix_slots if branch.prefix_tokens else None
                )
                extend_parts.append(extend_slots)
                views: list[PagedKVViewRef] = []
                matched_tokens = min(
                    branch.prefix_tokens, len(matched_slots) * self.page_size
                )
                if matched_tokens:
                    views.append(
                        self._view(
                            generation,
                            owner_id=owner_id,
                            branch_id=branch.branch_id,
                            logical_row="prefix",
                            token_count=matched_tokens,
                            slots=matched_slots,
                            access=PagedKVAccess.READ_ONLY,
                        )
                    )
                miss = None
                if missing_pages:
                    miss_start = bound["miss_start"]
                    miss_slots_raw = tuple(prefix_slots_raw[len(matched_slots) :])
                    miss_token_slots = self._token_locations(
                        miss_slots_raw, branch.prefix_tokens - miss_start
                    )
                    miss = PagedKVPrefixMiss(
                        branch.branch_id,
                        miss_start,
                        branch.prefix_tokens,
                        miss_token_slots,
                        miss_slots_raw,
                        tuple(bound["missing_content"]),
                        owner_id,
                        session_id,
                    )
                    with self._lock:
                        self._materialization_states[owner_id] = "pending"
                    views.append(
                        self._view(
                            generation,
                            owner_id=owner_id,
                            branch_id=branch.branch_id,
                            logical_row="prefix-miss",
                            token_count=branch.prefix_tokens - miss_start,
                            slots=miss_slots_raw,
                            access=PagedKVAccess.READ_WRITE,
                            logical_start=miss_start,
                        )
                    )
                prefix_misses.append(miss)
                views.append(
                    self._view(
                        generation,
                        owner_id=owner_id,
                        branch_id=branch.branch_id,
                        logical_row="query",
                        token_count=branch.extend_tokens,
                        slots=query_slots_raw,
                        access=PagedKVAccess.READ_WRITE,
                    )
                )
                row_views.append(tuple(views))
                index_seconds += perf_counter() - index_started
        except BaseException as primary_error:
            try:
                yield adapter_call(self, "release_request", generation)
            except BaseException as cleanup_error:
                raise PagedKVPlannerError(
                    "KV allocation failed and rollback was incomplete: "
                    f"{primary_error}"
                ) from cleanup_error
            raise

        prefix_lens = tuple(item.prefix_tokens for item in rows)
        extend_lens = tuple(item.extend_tokens for item in rows)
        plan = PagedKVSlotPlan(
            tuple(a + b for a, b in zip(prefix_lens, extend_lens)),
            prefix_lens,
            extend_lens,
            torch.cat(extend_parts).contiguous(),
            tuple(range(len(rows))),
            torch.cat(prefix_parts).contiguous() if any(prefix_lens) else None,
            tuple(row_prefix_parts),
            tuple(prefix_misses),
            tuple(row_views),
            tuple(self._owners[generation_key]),
        )
        if self._profile:
            elapsed_seconds = perf_counter() - profile_started
            logger.info(
                "[paged_kv.allocate_profile] generation=%s rows=%d "
                "rpc_ms=%.3f index_ms=%.3f metadata_ms=%.3f total_ms=%.3f",
                generation_key,
                len(rows),
                rpc_seconds * 1000,
                index_seconds * 1000,
                max(0.0, elapsed_seconds - rpc_seconds - index_seconds) * 1000,
                elapsed_seconds * 1000,
            )
        return plan


    allocate_async = _allocate_program.asynchronous

    @resource_program
    def _ensure_prefix_materialized_program(
        self,
        plan: PagedKVSlotPlan,
        branch_id: str,
        prefill: Callable[[PagedKVPrefixMiss], None],
    ) -> bool:
        """Prepare one cold prefix before iterative admission; return whether work ran.

        A warm GlobalParameter match has no miss record and returns ``False``.
        Repeated preparation calls after a successful cold prefill also return
        ``False``.  Publication deliberately disables session mapping: this is
        a content cache, not conversational history.
        """

        if not callable(prefill):
            raise PagedKVPlannerError("prefill must be callable")
        try:
            row_index = next(
                index
                for index, views in enumerate(plan.row_views)
                if any(view.metadata.get("branch_id") == branch_id for view in views)
            )
        except StopIteration as exc:
            raise PagedKVPlannerError(f"unknown KV branch: {branch_id!r}") from exc
        miss = plan.prefix_misses[row_index]
        if miss is None:
            return False
        with self._lock:
            state = self._materialization_states.get(miss.owner_id)
            if state == "ready":
                return False
            if state != "pending":
                raise PagedKVPlannerError(
                    f"prefix materialization is not retryable: state={state!r}"
                )
            self._materialization_states[miss.owner_id] = "materializing"
        try:
            if miss.page_ids:
                bindings = self._slot_bindings([miss.owner_id])
                phase = self._prefix_workspaces.get(miss.owner_id)
                if phase is None or phase[0] is None:
                    raise PagedKVPlannerError("prefix requires request-prepared workspace")
                prefix_workspace, endpoint, access = phase
                yield paired_business_call(prefill, miss, prepared_workspace=prefix_workspace,
                    native_kv_retained=True, native_kv_slot_bindings=bindings)
                # Cacheable prefix writers are disjoint from retained scratch
                # writers and must physically drain before publication.
                yield adapter_call(endpoint, "release_native_kv", access.capabilities)
                self._prefix_workspaces[miss.owner_id] = (prefix_workspace, endpoint, None)
                yield adapter_call(endpoint, "release_workspace", prefix_workspace)
                self._prefix_workspaces.pop(miss.owner_id, None)
                # Native SequenceIO owns the receipt through final request drain.
                yield adapter_call(self._io, "publish", PublishRequest(
                    session_id=self._parents[miss.owner_id][1], request_id=self._parents[miss.owner_id][0],
                    binding=self.param_name, lease=self._prepared[miss.owner_id].lease,
                    page_ids=tuple(miss.page_ids), slots=tuple(miss.page_slots),
                    kv_start=miss.token_start, kv_end=miss.token_stop,
                    proof=access.producer,
                ))
            else:
                # Private prefix pages already belong to the request's retained
                # writer, alongside the dynamic suffix. Reuse that workspace;
                # opening or retiring another writer here would conflict with
                # subsequent denoise steps. Terminal request cleanup owns drain.
                entry = self._owner_workspaces.get(miss.owner_id)
                if entry is None:
                    raise PagedKVPlannerError("prefix requires request-prepared workspace")
                workspace, _endpoint, accesses = entry
                access = dict(accesses)[miss.owner_id]
                if not set(miss.page_slots).issubset(access.retained_slots):
                    raise PagedKVPlannerError("private prefix is outside the retained writer")
                yield paired_business_call(prefill, miss, prepared_workspace=workspace,
                    native_kv_retained=True, native_kv_slot_bindings=workspace.slot_bindings)

        except BaseException:
            with self._lock:
                self._materialization_states[miss.owner_id] = "failed"
            raise
        with self._lock:
            self._materialization_states[miss.owner_id] = "ready"
        return True

    ensure_prefix_materialized_async = _ensure_prefix_materialized_program.asynchronous

    def _slot_bindings(self, owners):
        from omni_flow.compute_flow.utils.paged_kv_slots import slot_bindings
        return slot_bindings(
            [self._prepared[owner] for owner in owners], self.page_size
        )

    @resource_program
    def _prepare_forward_program(self, plans, endpoint):
        """Prepare native KV ownership at an explicit execution boundary."""
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        external = bool(getattr(endpoint,"supports_native_kv_capabilities",False))
        retained = external and bool(getattr(endpoint,"supports_retained_native_kv",False))
        if not external or not retained:
            raise PagedKVPlannerError("execution requires request-owned prepared native endpoint")
        if not callable(getattr(endpoint,"release_native_kv_async",None)):
            raise PagedKVPlannerError("retained native KV endpoint lacks terminal release")
        owners = {}
        for plan in plans:
            for owner_id, session_id in plan.owner_refs:
                excluded = {
                    slot for miss in plan.prefix_misses
                    if miss is not None and miss.owner_id == owner_id and miss.page_ids
                    for slot in miss.page_slots
                }
                slots = tuple(slot for slot in self._prepared[owner_id].assignment.writable_slots
                              if slot not in excluded)
                if not slots:
                    raise PagedKVPlannerError("scratch forward requires a writable native page")
                owners[owner_id] = (session_id, slots)
        bindings = self._slot_bindings(owners)
        from omni_flow.data_flow.client import forward as forward_access
        pending, accesses, failures = {}, [], []
        for owner, (session, slots) in owners.items():
            previous = self._forward_accesses.get(owner)
            if previous is not None:
                if getattr(previous, "retained_endpoint", None) is None:
                    raise PagedKVPlannerError("previous native forward requires request cleanup")
                if (getattr(previous, "retained_endpoint", None) is not endpoint
                        or previous.retained_slots != slots):
                    # Geometry/endpoint changes require physical retirement,
                    # never re-label an old capability for new storage.
                    yield adapter_call(previous.retained_endpoint, "release_native_kv", previous.capabilities)
                    yield adapter_call(previous, "finish_private")
                    self._forward_accesses.pop(owner)
                else:
                    accesses.append((owner, previous))
                    continue
            pending[owner] = (session, slots)
        results = (yield adapter_call(forward_access, "prepare_forward_accesses", self.facade,
            [(self._prepared[owner].lease, slots, None, None)
             for owner, (_session, slots) in pending.items()],
            device=self.device, remote=True, request_scope=True)) if pending else []
        for owner_id, access in zip(pending, results, strict=True):
            if isinstance(access, BaseException):
                failures.append(access)
            else:
                access.retained_endpoint = endpoint
                access.retained_slots = pending[owner_id][1]
                self._forward_accesses[owner_id] = access
                accesses.append((owner_id, access))
        if failures:
            # Successful siblings remain on their original native leases and
            # request cleanup retires them even when no compute was admitted.
            NativeForwardAccess._check_errors(failures)
        return accesses, bindings, external, retained

    prepare_forward_async = _prepare_forward_program.asynchronous

    @resource_program
    def _prepare_workspace_program(self, generation, endpoint, input_bytes, output_bytes, plan, forward_layouts=None):
        """Outer-program preparation; no model numerical step is executed."""
        if generation.digest in self._workspaces:
            raise PagedKVPlannerError("execution workspace already prepared")
        accesses, bindings, external, retained = yield adapter_call(self,"prepare_forward",[plan],endpoint)
        if not external or not retained:
            raise PagedKVPlannerError("prepared execution requires request-owned native grants")
        capabilities=[cap for _,access in accesses for cap in access.capabilities]
        workspace=yield adapter_call(endpoint,"prepare_workspace",(self.facade,capabilities[0]["request"]),input_bytes,output_bytes,capabilities,forward_layouts=forward_layouts,native_kv_slot_bindings=bindings)
        entry = (workspace, endpoint, accesses)
        self._workspaces[generation.digest] = entry
        for owner_id, _ in accesses:
            self._owner_workspaces[owner_id] = entry
        from omni_flow.data_flow.client import forward as forward_access
        for miss in plan.prefix_misses:
            if miss is None or not miss.page_ids:
                continue
            declare = getattr(self._io.provider, "declare_publication_expected_async", None)
            if declare is not None:
                # Independent causal-prefix intent precedes producer admission. Denoise
                # scratch and private prefix materialization intentionally add no range.
                request, session = self._parents[miss.owner_id]
                yield adapter_call(self._io.provider, "declare_publication_expected",
                    self._prepared[miss.owner_id], request, session,
                    miss.token_start, miss.token_stop)
            results = yield adapter_call(forward_access, "prepare_forward_accesses", self.facade,
                [(self._prepared[miss.owner_id].lease, miss.page_slots, None, None)],
                device=self.device, remote=True)
            access = results[0]
            if isinstance(access, BaseException):
                raise access
            self._prefix_workspaces[miss.owner_id] = (None, endpoint, access)
            prefix_bindings = self._slot_bindings([miss.owner_id])
            prefix_workspace = yield adapter_call(endpoint, "prepare_workspace",
                (self.facade, access.capabilities[0]["request"]), input_bytes, output_bytes,
                access.capabilities, native_kv_slot_bindings=prefix_bindings)
            self._prefix_workspaces[miss.owner_id] = (prefix_workspace, endpoint, access)
        return workspace

    prepare_workspace_async = _prepare_workspace_program.asynchronous

    @resource_program
    def _forward_program(self, plans, callback, **kwargs):
        endpoint=getattr(callback,"__self__",None)
        owner_ids=tuple(dict.fromkeys(owner for plan in plans for owner,_ in plan.owner_refs))
        seen_workspaces: set[int] = set()
        prepared = []
        for owner in owner_ids:
            item = self._owner_workspaces.get(owner)
            if item is not None and id(item) not in seen_workspaces:
                seen_workspaces.add(id(item))
                prepared.append(item)
        if prepared:
            if any(item[1] is not endpoint for item in prepared):
                raise PagedKVPlannerError("prepared workspace endpoint changed")
            if sum(len(item[2]) for item in prepared) != len(owner_ids) or any(
                owner not in self._owner_workspaces for owner in owner_ids
            ):
                raise PagedKVPlannerError("physical batch contains unprepared resource owners")
            # Allocation geometry was frozen when this physical workspace was
            # prepared. Rebuilding the same rank map here adds no authority;
            # all actual ownership checks remain in the native step claim.
            if len(prepared) == 1:
                bindings = prepared[0][0].slot_bindings
                kwargs["prepared_workspace"] = prepared[0][0]
            else:
                bindings = self._slot_bindings(owner_ids)
                from omni_flow.data_flow.client.forward.workspace import CompositeForwardWorkspace
                kwargs["prepared_workspace"] = CompositeForwardWorkspace(
                    [item[0] for item in prepared], bindings)
        else:
            raise PagedKVPlannerError("forward requires request-prepared workspace")
        kwargs["native_kv_retained"] = True
        kwargs["native_kv_slot_bindings"] = bindings
        # Resource endpoints use the explicit async API. Never infer an async
        # pair from a synchronous method and silently bypass its real override.
        if not inspect.iscoroutinefunction(callback):
            raise TypeError("prepared workspace forward requires the actual forward_async callback")
        result = yield business_call(partial(callback, **kwargs))
        return result

    forward_async = _forward_program.asynchronous

    def acknowledge_private_prefix_materialized(
        self, plan: PagedKVSlotPlan, branch_id: str
    ) -> bool:
        """Record a private prefix written as part of a full first-step row.

        Some diffusion backbones can only build stable prefix K/V while also
        evaluating the first dynamic suffix.  Their first forward writes both
        page ranges atomically; later forwards read the private prefix pages.
        Unlike cacheable causal prefixes, these pages are never published.
        """

        try:
            row_index = next(
                index
                for index, views in enumerate(plan.row_views)
                if any(view.metadata.get("branch_id") == branch_id for view in views)
            )
        except StopIteration as exc:
            raise PagedKVPlannerError(f"unknown KV branch: {branch_id!r}") from exc
        miss = plan.prefix_misses[row_index]
        if miss is None:
            return False
        if miss.page_ids:
            raise PagedKVPlannerError(
                "only a private prefix may be acknowledged without publication"
            )
        with self._lock:
            state = self._materialization_states.get(miss.owner_id)
            if state == "ready":
                return False
            if state != "pending":
                raise PagedKVPlannerError(
                    f"private prefix materialization has invalid state={state!r}"
                )
            self._materialization_states[miss.owner_id] = "ready"
        return True

    @resource_program
    def _release_request_program(self, generation: RequestGeneration) -> None:
        failures: list[BaseException] = []
        coalesced_kv_owners: set[str] = set()
        workspace = self._workspaces.get(generation.digest)
        if workspace is not None:
            try:
                ws_obj, ws_endpoint, ws_accesses = workspace
                coalesce = bool(getattr(ws_endpoint, "supports_coalesced_workspace_release", False))
                kv_caps = None
                candidate_owners: list[str] = []
                if coalesce:
                    merged_caps = []
                    for owner_id, _ in ws_accesses:
                        access = self._forward_accesses.get(owner_id)
                        if (
                            access is not None
                            and getattr(access, "retained_endpoint", None) is ws_endpoint
                            and owner_id not in self._prefix_workspaces
                        ):
                            merged_caps.extend(access.capabilities)
                            candidate_owners.append(owner_id)
                    if merged_caps:
                        kv_caps = merged_caps
                if kv_caps:
                    yield adapter_call(ws_endpoint, "release_workspace", ws_obj, kv_capabilities=kv_caps)
                    coalesced_kv_owners.update(candidate_owners)
                else:
                    yield adapter_call(ws_endpoint, "release_workspace", ws_obj)
                self._workspaces.pop(generation.digest, None)
                for owner_id, _ in ws_accesses:
                    self._owner_workspaces.pop(owner_id, None)
            except BaseException as error:
                failures.append(error)
        with self._lock:
            owners = tuple(reversed(self._owners.get(generation.digest, [])))
        # The shared native IO owner retains every accepted publication. Like
        # generate, submit without waiting and confirm once at request exit.
        sessions = dict.fromkeys(self._parents[owner][1] for owner, _ in owners if owner in self._parents)
        for session_id in sessions:
            try:
                yield adapter_call(self._io, "drain", session_id)
            except BaseException as error:
                failures.append(error)
        for owner_id, session_id in owners:
            try:
                phase = self._prefix_workspaces.get(owner_id)
                if phase is not None:
                    prefix_workspace, endpoint, prefix_access = phase
                    if prefix_access is not None:
                        yield adapter_call(endpoint, "release_native_kv", prefix_access.capabilities)
                        self._prefix_workspaces[owner_id] = (prefix_workspace, endpoint, None)
                    if prefix_workspace is not None:
                        yield adapter_call(endpoint, "release_workspace", prefix_workspace)
                        self._prefix_workspaces[owner_id] = (None, endpoint, None)
                    if prefix_access is not None:
                        yield adapter_call(prefix_access, "finish_private")
                    self._prefix_workspaces.pop(owner_id, None)
                access = self._forward_accesses.get(owner_id)
                if access is not None:
                    endpoint = getattr(access, "retained_endpoint", None)
                    if endpoint is not None:
                        if owner_id not in coalesced_kv_owners:
                            yield adapter_call(endpoint, "release_native_kv", access.capabilities)
                        yield adapter_call(access, "finish_private")
                prepared = self._prepared.get(owner_id)
                if prepared is not None:
                    yield adapter_call(self._io, "close_prepared", prepared)
                self._prepared.pop(owner_id, None)
                self._parents.pop(owner_id, None)
                self._forward_accesses.pop(owner_id, None)
                with self._lock:
                    self._materialization_states.pop(owner_id, None)
                    live = self._owners.get(generation.digest, [])
                    if (owner_id, session_id) in live:
                        live.remove((owner_id, session_id))
                    if not live:
                        self._owners.pop(generation.digest, None)
            except BaseException as error:
                failures.append(error)
        if failures:
            raise PagedKVPlannerError(
                f"failed to release {len(failures)} GP KV owner(s)"
            ) from failures[0]


    release_request_async = _release_request_program.asynchronous


__all__ = (
    "PagedKVBranch",
    "PagedKVPlannerError",
    "PagedKVPrefixMiss",
    "PagedKVSlotPlan",
    "SglangPagedKVPlanner",
)
