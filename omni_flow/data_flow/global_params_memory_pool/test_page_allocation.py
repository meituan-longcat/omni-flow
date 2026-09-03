"""Contract tests for the compute-agnostic page allocation planner."""

import pytest

from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageAllocationIntent,
    PageAllocationMissError,
    PageSlotCountError,
    plan_contiguous_pages,
)


def test_aligned_prefix_keeps_position_order() -> None:
    intent = plan_contiguous_pages((101, 102), total_pages=4)

    assert intent.query_page_ids == (101, 102)
    assert intent.private_pages == 2
    assert intent.copy_last_page is False

    assignment = intent.bind((11, 12), (21, 22))
    assert assignment.read_slots == (11, 12)
    assert assignment.cow_slot is None
    assert assignment.writable_slots == (21, 22)
    assert assignment.position_slots == (11, 12, 21, 22)


def test_partial_prefix_cow_is_first_writable_position() -> None:
    intent = plan_contiguous_pages(
        (101,),
        total_pages=3,
        partial_prefix_page_id=109,
    )

    assert intent.query_page_ids == (101, 109)
    assert intent.private_pages == 1
    assert intent.copy_last_page is True

    # The MemoryManager replaces the final matched slot with its private COW
    # destination; fresh suffix pages remain in the `new` section.
    assignment = intent.bind((11, 19), (21,))
    assert assignment.read_slots == (11,)
    assert assignment.cow_slot == 19
    assert assignment.writable_slots == (19, 21)
    assert assignment.position_slots == (11, 19, 21)


def test_aligned_rewrite_demotes_exactly_one_full_prefix_page() -> None:
    intent = plan_contiguous_pages(
        (101, 102),
        total_pages=4,
        rewrite_last_prefix_page=True,
    )

    # The wire query order is unchanged, but page 102 is now a COW source,
    # not an immutable read slot.  This is the generic form of an LLM seam.
    assert intent.read_page_ids == (101,)
    assert intent.cow_source_page_id == 102
    assert intent.query_page_ids == (101, 102)
    assert intent.private_pages == 2
    assignment = intent.bind((11, 29), (31, 32))
    assert assignment.position_slots == (11, 29, 31, 32)
    assert assignment.writable_slots == (29, 31, 32)


def test_read_only_prefix_and_independent_scratch_stay_separate() -> None:
    # Diffusion N-branch rows may read an immutable residual prefix while
    # starting query scratch at a new physical page.  This is intentionally
    # not a contiguous straddle/COW plan.
    intent = PageAllocationIntent(
        read_page_ids=(201, 209),
        private_pages=2,
    )
    assignment = intent.bind((41, 49), (51, 52))
    assert assignment.read_slots == (41, 49)
    assert assignment.private_slots == (51, 52)
    assert assignment.cow_slot is None


def test_immutable_prefix_miss_fails_closed_before_slot_composition() -> None:
    intent = plan_contiguous_pages(
        (101,),
        total_pages=3,
        partial_prefix_page_id=109,
    )

    # On a prefix miss the legacy allocator moves the missed query suffix to
    # `new`.  The typed binder must not mistake those pages for valid scratch.
    with pytest.raises(
        PageAllocationMissError,
        match=r"matched=1/2, first_missing_page_id=109",
    ):
        intent.bind((11,), (900, 901))


@pytest.mark.parametrize("new_slots", [(), (21, 22)])
def test_private_slot_count_is_exact(new_slots) -> None:
    intent = plan_contiguous_pages((101,), total_pages=2)
    with pytest.raises(PageSlotCountError, match="private slots"):
        intent.bind((11,), new_slots)


def test_more_matched_slots_than_query_is_a_protocol_error() -> None:
    intent = PageAllocationIntent(read_page_ids=(101,))
    with pytest.raises(PageSlotCountError, match="more matched slots"):
        intent.bind((11, 12), ())


def test_empty_prefix_allocates_the_entire_contiguous_row_privately() -> None:
    intent = plan_contiguous_pages((), total_pages=3)
    assignment = intent.bind((), (20, 21, 22))
    assert assignment.read_slots == ()
    assert assignment.position_slots == (20, 21, 22)


def test_invalid_contiguous_cow_combinations_are_rejected() -> None:
    with pytest.raises(ValueError, match="cannot copy both"):
        plan_contiguous_pages(
            (101,),
            total_pages=2,
            partial_prefix_page_id=109,
            rewrite_last_prefix_page=True,
        )
    with pytest.raises(ValueError, match="requires a full prefix page"):
        plan_contiguous_pages(
            (),
            total_pages=1,
            rewrite_last_prefix_page=True,
        )
    with pytest.raises(ValueError, match="prefix pages exceed"):
        plan_contiguous_pages((101, 102), total_pages=1)


def test_bool_ids_and_negative_page_counts_are_rejected() -> None:
    with pytest.raises(TypeError, match="integer IDs"):
        PageAllocationIntent(read_page_ids=(True,))
    with pytest.raises(TypeError, match="integer ID or None"):
        PageAllocationIntent(cow_source_page_id=False)
    with pytest.raises(ValueError, match="non-negative"):
        PageAllocationIntent(private_pages=-1)
    with pytest.raises(ValueError, match="non-negative"):
        plan_contiguous_pages((), total_pages=-1)
