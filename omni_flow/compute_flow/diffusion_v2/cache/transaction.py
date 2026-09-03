# SPDX-License-Identifier: Apache-2.0
"""Canonical clean-forward to GlobalParameter commit transaction."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from threading import RLock

from ..artifacts import FenceRef
from ..identity import FrozenParams
from ..runtime.abort import RequestAbortToken
from .global_param import (
    GlobalParamKVBinding,
    KVAllocation,
    KVAllocationState,
)


class KVCommitError(RuntimeError):
    """Raised when a KV commit cannot preserve its transaction contract."""


class KVCommitAborted(KVCommitError):
    """Raised when abort wins before authoritative KV publication."""


class KVCommitCompletionUnknown(KVCommitError):
    """Raised after a mutation may have crossed the GP authoritative boundary."""


_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


class KVCommitState(str, Enum):
    PREPARED = "prepared"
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
        self._state = KVCommitState.PREPARED
        self._proof: CanonicalForwardProof | None = None
        self._lock = RLock()

    @property
    def state(self) -> KVCommitState:
        with self._lock:
            return self._state

    def record_canonical_forward(self, proof: CanonicalForwardProof) -> None:
        if not isinstance(proof, CanonicalForwardProof):
            raise KVCommitError("canonical forward proof is invalid")
        with self._lock:
            if self._state is not KVCommitState.PREPARED:
                raise KVCommitError("canonical forward proof is out of order")
            if proof.allocation_id != self.allocation.allocation_id:
                raise KVCommitError("canonical proof belongs to another allocation")
            if (
                tuple(item.rank for item in proof.rank_fences)
                != self.participating_ranks
            ):
                raise KVCommitError(
                    "canonical proof does not cover participating ranks"
                )
            expected_components = self.allocation.binding.layout.component_names
            for item in proof.rank_fences:
                if item.initialized_components != expected_components:
                    raise KVCommitError(
                        f"rank {item.rank} did not initialize every KV component"
                    )
            self._proof = proof
            self._state = KVCommitState.CANONICAL_FORWARDED

    def _validate_publication(self, plan: KVPublicationPlan) -> None:
        request = self.allocation.request
        if (
            plan.prefix_len != request.prefix_length
            or plan.end_len != request.total_tokens
        ):
            raise KVCommitError("publication logical range does not match allocation")
        if len(plan.content_page_ids) != len(self.allocation.writable_slots):
            raise KVCommitError("publication pages do not match writable page count")
        if (
            plan.initialized_components
            != self.allocation.binding.layout.component_names
        ):
            raise KVCommitError("publication does not cover every KV component")

    def commit(
        self,
        publication: KVPublicationPlan,
        *,
        abort_token: RequestAbortToken,
        history: HistoryAppendPlan | None = None,
    ) -> KVCommitReceipt:
        if not isinstance(publication, KVPublicationPlan):
            raise KVCommitError("commit requires KVPublicationPlan")
        if not isinstance(abort_token, RequestAbortToken):
            raise KVCommitError("commit requires RequestAbortToken")
        if abort_token.request_generation != self.allocation.request.request_generation:
            raise KVCommitError("abort token belongs to another request")
        with self._lock:
            if self._state is not KVCommitState.CANONICAL_FORWARDED:
                raise KVCommitError("commit requires canonical forward proof")
            self._validate_publication(publication)
            proof = self._proof
            assert proof is not None
            if history is not None:
                if not isinstance(history, HistoryAppendPlan):
                    raise KVCommitError("history must be HistoryAppendPlan")
                if history.start_idx != publication.prefix_len:
                    raise KVCommitError(
                        "history append start_idx must equal committed prefix length"
                    )
                if history.row_count != publication.end_len - publication.prefix_len:
                    raise KVCommitError(
                        "history append rows must equal committed current range"
                    )
            if abort_token.requested:
                self._rollback_locked()
                raise KVCommitAborted("abort won before KV publication")
            try:
                self.binding.publish(
                    self.allocation,
                    publication.content_page_ids,
                    prefix_len=publication.prefix_len,
                    end_len=publication.end_len,
                    retain_session_mapping=publication.retain_session_mapping,
                )
            except Exception as exc:
                self._quarantine_locked()
                raise KVCommitCompletionUnknown(
                    "KV publish completion is unknown; allocation quarantined"
                ) from exc
            self._state = KVCommitState.KV_PUBLISHED
            if history is not None:
                try:
                    self.binding.append_history(
                        self.allocation,
                        param_name=history.param_name,
                        values=history.values,
                        start_idx=history.start_idx,
                        session_metadata=history.session_metadata.to_dict(),
                    )
                except Exception as exc:
                    self._quarantine_locked()
                    raise KVCommitCompletionUnknown(
                        "history append completion is unknown after KV publish"
                    ) from exc
                self._state = KVCommitState.HISTORY_APPENDED
            try:
                self.binding.complete(self.allocation)
            except Exception as exc:
                self._state = KVCommitState.QUARANTINED
                raise KVCommitCompletionUnknown(
                    "commit ACKed but temporary-reference cleanup failed"
                ) from exc
            self._state = KVCommitState.COMMITTED
            return KVCommitReceipt(
                self.allocation.allocation_id,
                self.commit_generation,
                publication.prefix_len,
                publication.end_len,
                publication.content_page_ids,
                (None if history is None else history.start_idx + history.row_count),
                proof.clean_input_digest,
            )

    def rollback(self) -> None:
        with self._lock:
            if self._state not in {
                KVCommitState.PREPARED,
                KVCommitState.CANONICAL_FORWARDED,
            }:
                raise KVCommitError("rollback is forbidden after publish boundary")
            self._rollback_locked()

    def _rollback_locked(self) -> None:
        try:
            self.binding.release(self.allocation)
        except Exception as exc:
            self._state = KVCommitState.QUARANTINED
            raise KVCommitCompletionUnknown(
                "scratch rollback cleanup failed; allocation quarantined"
            ) from exc
        self._state = KVCommitState.ROLLED_BACK

    def _quarantine_locked(self) -> None:
        if self.binding.state(self.allocation) is KVAllocationState.ACTIVE:
            self.binding.quarantine(self.allocation)
        self._state = KVCommitState.QUARANTINED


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
