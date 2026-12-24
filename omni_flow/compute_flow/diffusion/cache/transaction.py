# SPDX-License-Identifier: Apache-2.0
"""Canonical clean-forward to GlobalParameter commit transaction."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from omni_flow_data_flow_v2_native import (
    NativeKVCommitPolicy, NativeKVCommitError, NativeKVCommitCompletionUnknown,
)

from ..artifacts import FenceRef
from ..identity import FrozenParams
from ..runtime.abort import RequestAbortToken
from .global_param import (
    GlobalParamKVBinding,
    KVAllocation,
)


KVCommitError = NativeKVCommitError


class KVCommitAborted(KVCommitError):
    """Raised when abort wins before authoritative KV publication."""


KVCommitCompletionUnknown = NativeKVCommitCompletionUnknown


_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


class KVCommitState(str, Enum):
    PREPARED = "prepared"
    PREPARING_FORWARD = "preparing_forward"
    COMMITTING = "committing"
    ROLLING_BACK = "rolling_back"
    CANONICAL_FORWARDED = "canonical_forwarded"
    KV_PUBLISHED = "kv_published"
    HISTORY_APPENDED = "history_appended"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class RankForwardFence:
    rank: int
    fence: FenceRef
    initialized_components: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.rank, bool)
            or not isinstance(self.rank, int)
            or self.rank < 0
        ):
            raise KVCommitError("rank must be non-negative")
        if not isinstance(self.fence, FenceRef):
            raise KVCommitError("rank forward proof requires FenceRef")
        components = tuple(self.initialized_components)
        if not components or not all(
            isinstance(item, str) and item for item in components
        ):
            raise KVCommitError("initialized_components must be non-empty")
        if len(set(components)) != len(components):
            raise KVCommitError("initialized_components contains duplicates")
        object.__setattr__(self, "initialized_components", tuple(sorted(components)))


@dataclass(frozen=True, slots=True)
class CanonicalForwardProof:
    allocation_id: str
    clean_input_digest: str
    branch_ids: tuple[str, ...]
    rank_fences: tuple[RankForwardFence, ...]
    force_full_compute: bool
    acceleration_bypassed: bool

    def __post_init__(self) -> None:
        if not isinstance(self.allocation_id, str) or not self.allocation_id:
            raise KVCommitError("allocation_id must be non-empty")
        if not isinstance(self.clean_input_digest, str) or not _DIGEST_RE.fullmatch(
            self.clean_input_digest
        ):
            raise KVCommitError("clean_input_digest must be a 64-character digest")
        branches = tuple(self.branch_ids)
        if not branches or not all(isinstance(item, str) and item for item in branches):
            raise KVCommitError("canonical proof requires branch_ids")
        if len(set(branches)) != len(branches):
            raise KVCommitError("branch_ids contains duplicates")
        object.__setattr__(self, "branch_ids", tuple(sorted(branches)))
        fences = tuple(self.rank_fences)
        if not fences or not all(isinstance(item, RankForwardFence) for item in fences):
            raise KVCommitError("canonical proof requires rank fences")
        if len({item.rank for item in fences}) != len(fences):
            raise KVCommitError("rank_fences contains duplicate ranks")
        object.__setattr__(
            self, "rank_fences", tuple(sorted(fences, key=lambda item: item.rank))
        )
        if not isinstance(self.force_full_compute, bool) or not isinstance(
            self.acceleration_bypassed, bool
        ):
            raise KVCommitError("canonical proof flags must be bools")
        if not self.force_full_compute or not self.acceleration_bypassed:
            raise KVCommitError(
                "canonical commit forward must bypass all acceleration skips"
            )


@dataclass(frozen=True, slots=True)
class KVPublicationPlan:
    content_page_ids: tuple[int, ...]
    prefix_len: int
    end_len: int
    initialized_components: tuple[str, ...]
    canonical_padding_initialized: bool
    retain_session_mapping: bool = False

    def __post_init__(self) -> None:
        pages = tuple(self.content_page_ids)
        if not pages or not all(
            isinstance(item, int) and not isinstance(item, bool) and item >= 0
            for item in pages
        ):
            raise KVCommitError("content_page_ids must be non-negative integers")
        object.__setattr__(self, "content_page_ids", pages)
        for name in ("prefix_len", "end_len"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise KVCommitError(f"{name} must be non-negative")
        if self.end_len <= self.prefix_len:
            raise KVCommitError("end_len must extend prefix_len")
        components = tuple(self.initialized_components)
        if (
            not components
            or not all(isinstance(item, str) and item for item in components)
            or len(set(components)) != len(components)
        ):
            raise KVCommitError("initialized_components must be non-empty and unique")
        object.__setattr__(self, "initialized_components", tuple(sorted(components)))
        if not isinstance(self.canonical_padding_initialized, bool) or not isinstance(
            self.retain_session_mapping, bool
        ):
            raise KVCommitError("publication flags must be bools")
        if not self.canonical_padding_initialized:
            raise KVCommitError("publication requires fully initialized physical pages")


def _row_count(value: object, field_name: str) -> int:
    shape = getattr(value, "shape", None)
    if shape is not None:
        if len(shape) == 0:
            raise KVCommitError(f"history field {field_name!r} is scalar")
        return int(shape[0])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return len(value)
    raise KVCommitError(f"history field {field_name!r} has no row axis")


@dataclass(frozen=True, slots=True)
class HistoryAppendPlan:
    param_name: str
    start_idx: int
    row_count: int
    field_names: tuple[str, ...]
    values: Mapping[str, object]
    session_metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        if not isinstance(self.param_name, str) or not self.param_name:
            raise KVCommitError("history param_name must be non-empty")
        for name in ("start_idx", "row_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise KVCommitError(f"{name} must be non-negative")
        if self.row_count == 0:
            raise KVCommitError("history row_count must be positive")
        names = tuple(self.field_names)
        if (
            not names
            or not all(isinstance(item, str) and item for item in names)
            or len(set(names)) != len(names)
        ):
            raise KVCommitError("history field_names must be non-empty and unique")
        object.__setattr__(self, "field_names", tuple(sorted(names)))
        if not isinstance(self.values, Mapping) or set(self.values) != set(names):
            raise KVCommitError("history values must exactly match field_names")
        copied = dict(self.values)
        for name, value in copied.items():
            if _row_count(value, name) != self.row_count:
                raise KVCommitError(f"history field {name!r} does not match row_count")
        object.__setattr__(self, "values", copied)
        if not isinstance(self.session_metadata, FrozenParams):
            object.__setattr__(
                self, "session_metadata", FrozenParams(self.session_metadata)
            )


@dataclass(frozen=True, slots=True)
class KVCommitReceipt:
    allocation_id: str
    commit_generation: int
    prefix_len: int
    end_len: int
    page_ids: tuple[int, ...]
    history_end_idx: int | None
    clean_input_digest: str


class KVCommitTransaction:
    """Fail-closed owner of one scratch-to-immutable commit attempt."""

    def __init__(
        self,
        binding: GlobalParamKVBinding,
        allocation: KVAllocation,
        *,
        commit_generation: int,
        participating_ranks: tuple[int, ...],
    ) -> None:
        if not isinstance(binding, GlobalParamKVBinding):
            raise KVCommitError("transaction requires GlobalParamKVBinding")
        if not isinstance(allocation, KVAllocation):
            raise KVCommitError("transaction requires KVAllocation")
        if (
            isinstance(commit_generation, bool)
            or not isinstance(commit_generation, int)
            or commit_generation < 0
        ):
            raise KVCommitError("commit_generation must be non-negative")
        ranks = tuple(participating_ranks)
        if (
            not ranks
            or len(set(ranks)) != len(ranks)
            or not all(
                isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0
                for rank in ranks
            )
        ):
            raise KVCommitError("participating_ranks must be non-empty and unique")
        binding.require_active(allocation)
        self.binding = binding
        self.allocation = allocation
        self.commit_generation = commit_generation
        self.participating_ranks = tuple(sorted(ranks))
        self._native = NativeKVCommitPolicy(binding._native, allocation.allocation_id)
        self._proof: CanonicalForwardProof | None = None
        self._native_forward = None

    @property
    def state(self) -> KVCommitState:
        return KVCommitState(self._native.state)

    async def begin_canonical_forward_async(self, *, device, rank=None):
        """Use the same native forward owner as LLM page writers."""
        from omni_flow.data_flow.client.forward import prepare_forward_accesses_async
        self._native.begin_forward(self._native_forward is not None)
        try:
            declare = getattr(self.binding._io.provider, "declare_publication_expected_async", None)
            if declare is not None:
                request = self.allocation.request
                await declare(self.allocation.prepared,
                              request.request_generation.request_key.gc_id,
                              request.request_generation.request_key.session_id,
                              request.prefix_length, request.total_tokens)
            access = (await prepare_forward_accesses_async(self.binding.facade,
                [(self.allocation.prepared.lease, self.allocation.writable_slots, None, rank)],
                device=device))[0]
            if isinstance(access, BaseException):
                raise access
        except BaseException:
            self._native.quarantine()
            raise
        self._native_forward = access
        self._native.forward_ready()
        return access

    def record_canonical_forward(self, proof: CanonicalForwardProof) -> None:
        if not isinstance(proof, CanonicalForwardProof):
            raise KVCommitError("canonical forward proof is invalid")
        self._native.record_forward(proof, self.allocation, self.participating_ranks,
            self._native_forward is not None and self._native_forward.recorded)
        self._proof = proof

    async def commit_async(
        self,
        publication: KVPublicationPlan,
        *,
        abort_token: RequestAbortToken,
        history: HistoryAppendPlan | None = None,
    ) -> KVCommitReceipt:
        """Canonical compute policy; native SequenceIO owns submission and drain."""
        if not isinstance(publication, KVPublicationPlan):
            raise KVCommitError("commit requires KVPublicationPlan")
        if not isinstance(abort_token, RequestAbortToken):
            raise KVCommitError("commit requires RequestAbortToken")
        if abort_token.request_generation != self.allocation.request.request_generation:
            raise KVCommitError("abort token belongs to another request")
        if history is not None and not isinstance(history, HistoryAppendPlan):
            raise KVCommitError("history must be HistoryAppendPlan")
        aborted = self._native.begin_commit(publication, self.allocation, history, abort_token.requested)
        proof = self._proof
        assert proof is not None
        if aborted:
            await self._rollback_owned_async()
            raise KVCommitAborted("abort won before KV publication")
        failures = []
        try:
            if history is not None:
                declare = getattr(self.binding._io.provider, "declare_history_expected_async", None)
                if declare is not None:
                    key = self.allocation.request.request_generation.request_key
                    await declare(self.allocation.prepared, key.gc_id, key.session_id,
                                  history.start_idx, history.start_idx + history.row_count)
            await self.binding.publish_sequence_async(self.allocation, publication,
                history=history, proof=self._native_forward.producer)
        except BaseException as exc:
            failures.append(exc)
        native_binding = self.binding.native_settlement_binding(self._native_forward)
        if native_binding is not None:
            from omni_flow.utils.native_runtime.asyncio import call_native
            from omni_flow_data_flow_v2_native import NativeCompletionPort
            await call_native(self._native.settle_async, NativeCompletionPort,
                lease=self.allocation.prepared.lease,
                session=self.allocation.request.request_generation.request_key.session_id,
                primary=failures[0] if failures else None, **native_binding)
        else:
            # Actual asynchronous business/provider overrides retain their
            # contract. The built-in path above directly joins Rust Futures.
            await self._settle_overrides_async(failures)
        return KVCommitReceipt(self.allocation.allocation_id, self.commit_generation,
            publication.prefix_len, publication.end_len, publication.content_page_ids,
            None if history is None else history.start_idx + history.row_count, proof.clean_input_digest)

    async def _settle_overrides_async(self, failures) -> None:
        if not failures:
            try:
                await self._native_forward.wait_async()
            except BaseException as exc:
                failures.append(exc)
        # Even a local fence failure/cancellation must observe all accepted
        # publications. Their original native owner decides physical safety.
        try:
            await self.binding._io.drain_async(self.allocation.request.request_generation.request_key.session_id)
        except BaseException as exc:
            failures.append(exc)
        if failures:
            self._native.quarantine()
            raise KVCommitCompletionUnknown("joint history/KV publication completion is unknown") from failures[0]
        self._native.published()
        try:
            await self.binding.complete_async(self.allocation)
        except BaseException as exc:
            self._native.quarantine()
            raise KVCommitCompletionUnknown("commit ACKed but temporary-reference cleanup failed") from exc
        self._native.committed()

    async def rollback_async(self) -> None:
        self._native.begin_rollback()
        await self._rollback_owned_async()

    async def _rollback_owned_async(self) -> None:
        native_binding = self.binding.native_rollback_binding(self._native_forward)
        if native_binding is not None:
            from omni_flow.utils.native_runtime.asyncio import call_native
            from omni_flow_data_flow_v2_native import NativeCompletionPort
            await call_native(self._native.rollback_async, NativeCompletionPort,
                lease=self.allocation.prepared.lease, **native_binding)
            return
        try:
            if self._native_forward is not None:
                await self._native_forward.finish_private_async()
            await self.binding.release_async(self.allocation)
        except BaseException as exc:
            self._native.quarantine()
            raise KVCommitCompletionUnknown("scratch rollback cleanup failed; allocation quarantined") from exc
        self._native.rolled_back()



__all__ = (
    "CanonicalForwardProof",
    "HistoryAppendPlan",
    "KVCommitAborted",
    "KVCommitCompletionUnknown",
    "KVCommitError",
    "KVCommitReceipt",
    "KVCommitState",
    "KVCommitTransaction",
    "KVPublicationPlan",
    "RankForwardFence",
)
