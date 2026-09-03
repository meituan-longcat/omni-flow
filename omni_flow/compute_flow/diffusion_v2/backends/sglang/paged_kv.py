# SPDX-License-Identifier: Apache-2.0
"""GlobalParameter page-table plans for SGLang diffusion leaf forwards."""

from __future__ import annotations

import math
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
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
        if sum(bool(item) for item in (hashes, cacheable_hashes, private_tokens)) > 1:
            raise PagedKVPlannerError(
                "a branch cannot combine resident, cacheable, and private prefixes"
            )
        object.__setattr__(self, "prefix_hash_ids", hashes)
        object.__setattr__(
            self, "cacheable_causal_prefix_hash_ids", cacheable_hashes
        )
        if hashes:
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
        ) or self.private_prefix_tokens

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
    ) -> None:
        if any(
            not callable(getattr(facade, name, None))
            for name in ("allocate_page_intent", "release_tmp_cache")
        ):
            raise PagedKVPlannerError("facade does not implement the GP page ABI")
        if not isinstance(param_name, str) or not param_name:
            raise PagedKVPlannerError("param_name must be non-empty")
        for name, value in (("page_size", page_size), ("page_capacity", page_capacity)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise PagedKVPlannerError(f"{name} must be positive")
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

        needed = math.ceil(token_count / self.page_size) if token_count else 0
        if len(slots) != needed:
            raise PagedKVPlannerError(
                f"page slot count mismatch: actual={len(slots)} expected={needed}"
            )
        if token_count == 0:
            return torch.empty(0, dtype=torch.int32, device=self.device)
        pages = torch.as_tensor(slots, dtype=torch.int64, device=self.device)
        positions = torch.arange(token_count, dtype=torch.int64, device=self.device)
        return (
            pages[torch.div(positions, self.page_size, rounding_mode="floor")]
            * self.page_size
            + torch.remainder(positions, self.page_size)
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

    def allocate(
        self,
        generation: RequestGeneration,
        *,
        session_id: str,
        branches: Sequence[PagedKVBranch],
        allocation_sequence: int = 0,
    ) -> PagedKVSlotPlan:
        import torch
        from omni_flow.compute_flow.utils.gen_page_ids import gen_page_ids
        from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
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
                # ``gen_page_ids`` is the existing SGLang/LLM content ABI and
                # stringifies each Python chunk. LLM hash plans use lists;
                # the V2 contract intentionally freezes them as tuples.
                # Normalize at this boundary so container mutability cannot
                # change an otherwise identical content-page identity.
                prefix_hashes = (
                    branch.cacheable_causal_prefix_hash_ids
                    if branch.prefix_residency
                    is PrefixResidency.CACHEABLE_CAUSAL
                    else branch.prefix_hash_ids
                )
                prefix_page_ids = tuple(
                    gen_page_ids(list(prefix_hashes), self.page_size)
                )
                query_pages = math.ceil(branch.extend_tokens / self.page_size)
                rpc_started = perf_counter()
                try:
                    if branch.prefix_residency is PrefixResidency.PRIVATE:
                        prefix_pages = math.ceil(
                            branch.private_prefix_tokens / self.page_size
                        )
                        assignment = self.facade.allocate_page_intent(
                            self.param_name,
                            PageAllocationIntent(
                                read_page_ids=(),
                                private_pages=prefix_pages + query_pages,
                            ),
                            req_id=owner_id,
                            session_id=session_id,
                            blocking=True,
                        )
                        if not isinstance(assignment, PageSlotAssignment):
                            raise PagedKVPlannerError(
                                "GP returned an invalid private-prefix allocation"
                            )
                        private_slots = tuple(assignment.private_slots)
                        if len(private_slots) != prefix_pages + query_pages:
                            raise PagedKVPlannerError(
                                "GP returned the wrong private-prefix page count"
                            )
                        matched_slots = ()
                        prefix_slots_raw = private_slots[:prefix_pages]
                        query_slots_raw = private_slots[prefix_pages:]
                        prefix_page_ids = ()
                        missing_pages = prefix_pages
                    elif (
                        branch.prefix_residency
                        is PrefixResidency.CACHEABLE_CAUSAL
                    ):
                        allocate_pages = getattr(
                            self.facade, "allocate_pages_strict", None
                        )
                        if not callable(allocate_pages):
                            raise PagedKVPlannerError(
                                "cacheable prefix requires allocate_pages_strict"
                            )
                        if not callable(
                            getattr(self.facade, "publish_global_params", None)
                        ):
                            raise PagedKVPlannerError(
                                "cacheable prefix requires publish_global_params"
                            )
                        result = allocate_pages(
                            self.param_name,
                            list(prefix_page_ids),
                            query_pages,
                            req_id=owner_id,
                            session_id=session_id,
                            blocking=True,
                        )
                        matched_slots = tuple(result.matched)
                        new_slots = tuple(result.new)
                        missing_pages = len(prefix_page_ids) - len(matched_slots)
                        if missing_pages < 0 or len(new_slots) != (
                            missing_pages + query_pages
                        ):
                            raise PagedKVPlannerError(
                                "GP returned an invalid cacheable-prefix allocation"
                            )
                        prefix_slots_raw = matched_slots + new_slots[:missing_pages]
                        query_slots_raw = new_slots[missing_pages:]
                        assignment = None
                    else:
                        assignment = self.facade.allocate_page_intent(
                            self.param_name,
                            PageAllocationIntent(
                                read_page_ids=prefix_page_ids,
                                private_pages=query_pages,
                            ),
                            req_id=owner_id,
                            session_id=session_id,
                            blocking=True,
                        )
                        if not isinstance(assignment, PageSlotAssignment):
                            raise PagedKVPlannerError(
                                "GP returned an invalid page assignment"
                            )
                        matched_slots = tuple(assignment.read_slots)
                        prefix_slots_raw = matched_slots
                        query_slots_raw = tuple(assignment.private_slots)
                        missing_pages = 0
                except Exception:
                    logger.exception(
                        "paged KV prefix allocation failed: param=%s "
                        "session=%s branch=%s prefix_tokens=%d page_size=%d "
                        "page_ids=%s",
                        self.param_name,
                        session_id,
                        branch.branch_id,
                        branch.prefix_tokens,
                        self.page_size,
                        prefix_page_ids,
                    )
                    raise
                rpc_seconds += perf_counter() - rpc_started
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
                    miss_start = len(matched_slots) * self.page_size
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
                        prefix_page_ids[len(matched_slots) :],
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
                self.release_request(generation)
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

    def ensure_prefix_materialized(
        self,
        plan: PagedKVSlotPlan,
        branch_id: str,
        prefill: Callable[[PagedKVPrefixMiss], None],
    ) -> bool:
        """Run and publish one cold prefix once; return whether work ran.

        A warm GlobalParameter match has no miss record and returns ``False``.
        Repeated denoise-step calls after a successful cold prefill also return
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
            if state == "published":
                return False
            if state != "pending":
                raise PagedKVPlannerError(
                    f"prefix materialization is not retryable: state={state!r}"
                )
            self._materialization_states[miss.owner_id] = "materializing"
        try:
            prefill(miss)
            if miss.page_ids:
                acknowledged = self.facade.publish_global_params(
                    self.param_name,
                    miss.session_id,
                    miss.owner_id,
                    list(miss.page_ids),
                    list(miss.page_slots),
                    miss.token_start,
                    miss.token_stop,
                    retain_session_mapping=False,
                )
                if acknowledged is not True:
                    raise PagedKVPlannerError(
                        "GlobalParameter did not ACK prefix publication"
                    )
        except BaseException:
            with self._lock:
                self._materialization_states[miss.owner_id] = "failed"
            raise
        with self._lock:
            self._materialization_states[miss.owner_id] = "published"
        return True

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
            if state == "published":
                return False
            if state != "pending":
                raise PagedKVPlannerError(
                    f"private prefix materialization has invalid state={state!r}"
                )
            self._materialization_states[miss.owner_id] = "published"
        return True

    def release_request(self, generation: RequestGeneration) -> None:
        with self._lock:
            owners = tuple(reversed(self._owners.pop(generation.digest, [])))
            for owner_id, _session_id in owners:
                self._materialization_states.pop(owner_id, None)
        failures: list[BaseException] = []
        for owner_id, session_id in owners:
            try:
                self.facade.release_tmp_cache(owner_id, session_id)
            except BaseException as error:
                failures.append(error)
        if failures:
            raise PagedKVPlannerError(
                f"failed to release {len(failures)} GP KV owner(s)"
            ) from failures[0]


__all__ = (
    "PagedKVBranch",
    "PagedKVPlannerError",
    "PagedKVPrefixMiss",
    "PagedKVSlotPlan",
    "SglangPagedKVPlanner",
)
