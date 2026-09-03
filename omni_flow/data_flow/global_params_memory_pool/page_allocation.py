"""Pure page-allocation plans shared by compute backends.

The memory manager accepts an ordered page-id query, an optional copy of the
last queried page, and a count of private pages.  LLM and diffusion backends
used to reconstruct that wire contract independently, which made a prefix
tail easy to place in the wrong model position.

This module deliberately starts *after* content page IDs have been derived.
It knows nothing about tokens, hashes, decode seams, CFG, or publish policy.
Those decisions remain in the compute backend.  It also knows nothing about
history session pages: history uses session identity, whereas the IDs here
are immutable content identities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


__all__ = [
    "PageAllocationIntent",
    "PageAllocationMissError",
    "PageAllocationPlanError",
    "PageSlotAssignment",
    "PageSlotCountError",
    "plan_contiguous_pages",
]


class PageAllocationPlanError(RuntimeError):
    """A memory-manager result cannot satisfy its allocation intent."""


class PageAllocationMissError(PageAllocationPlanError):
    """An immutable page required by the compute plan was not resident."""

    def __init__(
        self,
        message: str,
        *,
        matched_count: int,
        expected_count: int,
        first_missing_page_id: int,
    ) -> None:
        self.matched_count = matched_count
        self.expected_count = expected_count
        self.first_missing_page_id = first_missing_page_id
        super().__init__(message)


class PageSlotCountError(PageAllocationPlanError):
    """The allocator returned a slot count outside the typed contract."""


def _int_tuple(values: Sequence[int], *, field: str) -> Tuple[int, ...]:
    result = []
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{field} must contain integer IDs, got {value!r}")
        result.append(value)
    return tuple(result)


@dataclass(frozen=True)
class PageSlotAssignment:
    """A fully validated allocation split by physical access semantics.

    ``read_slots`` remain immutable.  ``cow_slot`` is a private copy of
    ``cow_source_page_id`` and is writable.  ``private_slots`` are fresh,
    unbound pages.  The three groups preserve the order declared by the
    corresponding :class:`PageAllocationIntent`.

    ``position_slots`` is useful only when the intent was produced by
    :func:`plan_contiguous_pages`.  A diffusion branch that places its
    read-only prefix and query scratch in independent logical rows should use
    ``read_slots`` and ``private_slots`` separately.
    """

    read_slots: Tuple[int, ...]
    cow_slot: Optional[int]
    private_slots: Tuple[int, ...]

    @property
    def writable_slots(self) -> Tuple[int, ...]:
        if self.cow_slot is None:
            return self.private_slots
        return (self.cow_slot,) + self.private_slots

    @property
    def position_slots(self) -> Tuple[int, ...]:
        return self.read_slots + self.writable_slots


@dataclass(frozen=True)
class PageAllocationIntent:
    """Small typed form of one MemoryManager match/COW/allocate request.

    Args:
        read_page_ids: Ordered immutable pages that must match in full.
        cow_source_page_id: Optional final query page.  The allocator must
            return a writable copy in the corresponding matched position.
        private_pages: Number of additional fresh writable pages.

    The intent maps directly to the existing MemoryManager wire arguments:
    ``query_page_ids``, ``private_pages`` (``alloc_num``), and
    ``copy_last_page`` (``last_page_need_copy``).
    """

    read_page_ids: Tuple[int, ...] = ()
    cow_source_page_id: Optional[int] = None
    private_pages: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "read_page_ids",
            _int_tuple(self.read_page_ids, field="read_page_ids"),
        )
        if self.cow_source_page_id is not None and (
            not isinstance(self.cow_source_page_id, int)
            or isinstance(self.cow_source_page_id, bool)
        ):
            raise TypeError(
                "cow_source_page_id must be an integer ID or None, got "
                f"{self.cow_source_page_id!r}"
            )
        if not isinstance(self.private_pages, int) or isinstance(
            self.private_pages, bool
        ):
            raise TypeError("private_pages must be an integer")
        if self.private_pages < 0:
            raise ValueError("private_pages must be non-negative")

    @property
    def query_page_ids(self) -> Tuple[int, ...]:
        if self.cow_source_page_id is None:
            return self.read_page_ids
        return self.read_page_ids + (self.cow_source_page_id,)

    @property
    def copy_last_page(self) -> bool:
        return self.cow_source_page_id is not None

    @property
    def total_pages(self) -> int:
        return len(self.query_page_ids) + self.private_pages

    def bind(
        self,
        matched_slots: Sequence[int],
        new_slots: Sequence[int],
    ) -> PageSlotAssignment:
        """Validate an allocator result and recover its semantic sections.

        A short match is never converted into writable scratch.  Callers that
        declare an immutable prefix therefore fail closed before any engine
        can read or overwrite a slot at the wrong sequence position.
        """

        matched = _int_tuple(matched_slots, field="matched_slots")
        new = _int_tuple(new_slots, field="new_slots")
        expected_matches = len(self.query_page_ids)
        if len(matched) < expected_matches:
            missing_page_id = self.query_page_ids[len(matched)]
            raise PageAllocationMissError(
                "immutable page query did not match in full: "
                f"matched={len(matched)}/{expected_matches}, "
                f"first_missing_page_id={missing_page_id}",
                matched_count=len(matched),
                expected_count=expected_matches,
                first_missing_page_id=missing_page_id,
            )
        if len(matched) > expected_matches:
            raise PageSlotCountError(
                "allocator returned more matched slots than queried: "
                f"matched={len(matched)} queried={expected_matches}"
            )
        if len(new) != self.private_pages:
            raise PageSlotCountError(
                "allocator returned the wrong number of private slots: "
                f"new={len(new)} expected={self.private_pages}"
            )

        read_count = len(self.read_page_ids)
        cow_slot = matched[-1] if self.cow_source_page_id is not None else None
        return PageSlotAssignment(
            read_slots=matched[:read_count],
            cow_slot=cow_slot,
            private_slots=new,
        )


def plan_contiguous_pages(
    prefix_page_ids: Sequence[int],
    total_pages: int,
    *,
    partial_prefix_page_id: Optional[int] = None,
    rewrite_last_prefix_page: bool = False,
) -> PageAllocationIntent:
    """Plan one position-ordered immutable-prefix plus writable-suffix row.

    ``prefix_page_ids`` contains fully reusable prefix pages.  A non-aligned
    prefix supplies ``partial_prefix_page_id`` so that page is copied before
    the suffix writes through it.  An aligned caller that needs to recompute
    its last prefix page instead sets ``rewrite_last_prefix_page``; the last
    full page is moved from the immutable group to the COW group.

    The flags express generic physical access, not why a model chose it.  In
    particular, the LLM decode-seam decision remains outside this module.
    """

    if not isinstance(total_pages, int) or isinstance(total_pages, bool):
        raise TypeError("total_pages must be an integer")
    if total_pages < 0:
        raise ValueError("total_pages must be non-negative")
    if not isinstance(rewrite_last_prefix_page, bool):
        raise TypeError("rewrite_last_prefix_page must be a bool")

    read_page_ids = _int_tuple(prefix_page_ids, field="prefix_page_ids")
    if partial_prefix_page_id is not None and rewrite_last_prefix_page:
        raise ValueError(
            "a contiguous plan cannot copy both a partial prefix page and "
            "the last full prefix page"
        )
    if rewrite_last_prefix_page:
        if not read_page_ids:
            raise ValueError("rewrite_last_prefix_page requires a full prefix page")
        cow_source_page_id = read_page_ids[-1]
        read_page_ids = read_page_ids[:-1]
    else:
        cow_source_page_id = partial_prefix_page_id

    occupied_positions = len(read_page_ids) + int(cow_source_page_id is not None)
    if occupied_positions > total_pages:
        raise ValueError(
            "prefix pages exceed the requested contiguous layout: "
            f"prefix_positions={occupied_positions} total_pages={total_pages}"
        )
    return PageAllocationIntent(
        read_page_ids=read_page_ids,
        cow_source_page_id=cow_source_page_id,
        private_pages=total_pages - occupied_positions,
    )
