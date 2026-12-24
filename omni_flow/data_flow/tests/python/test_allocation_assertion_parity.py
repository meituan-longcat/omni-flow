"""Original page_allocation/native_page_planning assertions through V2 only.

Native V2 uses ValueError for planner rejection, not the retired V1 exception
classes. No V1 import, Python allocator, or fake native planner is used here.
"""
from concurrent.futures import ThreadPoolExecutor

import pytest

from omni_flow.data_flow.client.allocation import PageAllocationIntent, plan_contiguous_pages
import omni_flow_data_flow_v2_native as native


@pytest.mark.parametrize("prefix,total,kwargs,matched,fresh,read,cow,private", [
    ((101, 102), 4, {}, (11, 12), (21, 22), (11, 12), None, (21, 22)),
    ((101,), 3, {"partial_prefix_page_id": 109}, (11, 19), (21,), (11,), 19, (21,)),
    ((101, 102), 4, {"rewrite_last_prefix_page": True}, (11, 29), (31, 32), (11,), 29, (31, 32)),
    ((), 3, {}, (), (20, 21, 22), (), None, (20, 21, 22)),
])
def test_original_contiguous_sections_and_position_order(prefix, total, kwargs, matched, fresh, read, cow, private):
    intent = plan_contiguous_pages(prefix, total, **kwargs)
    result = intent.bind(matched, fresh)
    assert result.read_slots == read and result.cow_slot == cow and result.private_slots == private
    assert result.writable_slots == (() if cow is None else (cow,)) + private
    assert result.position_slots == read + result.writable_slots
    assert intent.query_page_ids == prefix + ((109,) if kwargs.get("partial_prefix_page_id") else ())
    assert intent.copy_last_page == (cow is not None)
    assert intent.private_pages == len(private)


def test_original_read_only_residual_prefix_and_scratch_are_disjoint():
    result = PageAllocationIntent((201, 209), private_pages=2).bind((41, 49), (51, 52))
    assert result.read_slots == (41, 49) and result.private_slots == (51, 52) and result.cow_slot is None
    assert set(result.read_slots).isdisjoint(result.writable_slots)


@pytest.mark.parametrize("matched,fresh", [((11,), (900, 901)), ((11, 19, 20), (21,)), ((11, 19), ()), ((11, 19), (21, 22))])
def test_original_immutable_query_and_private_slot_counts_are_exact(matched, fresh):
    intent = plan_contiguous_pages((101,), 3, partial_prefix_page_id=109)
    with pytest.raises(ValueError):
        intent.bind(matched, fresh)


@pytest.mark.parametrize("prefix,total,kwargs", [
    ((101,), 2, {"partial_prefix_page_id": 109, "rewrite_last_prefix_page": True}),
    ((), 1, {"rewrite_last_prefix_page": True}), ((101, 102), 1, {}), ((), -1, {}),
])
def test_original_invalid_contiguous_cow_combinations(prefix, total, kwargs):
    with pytest.raises(ValueError):
        plan_contiguous_pages(prefix, total, **kwargs)


@pytest.mark.parametrize("kwargs,error", [
    ({"read_page_ids": (True,)}, TypeError), ({"cow_source_page_id": False}, TypeError),
    ({"private_pages": -1}, ValueError), ({"private_pages": True}, TypeError),
    ({"read_page_ids": (1.0,)}, TypeError), ({"cow_source_page_id": "1"}, TypeError),
])
def test_original_dto_rejects_boolean_ids_and_negative_counts(kwargs, error):
    with pytest.raises(error):
        PageAllocationIntent(**kwargs)


@pytest.mark.parametrize("arguments", [([True], 1), ([1], True), ([], 1, False)])
def test_native_planner_cannot_normalize_boolean_authority(arguments):
    with pytest.raises(TypeError):
        native.plan_contiguous_pages(*arguments)


@pytest.mark.parametrize("matched,fresh", [([True], []), ([1], [False])])
def test_native_slot_binder_rejects_boolean_positions(matched, fresh):
    with pytest.raises(TypeError):
        native.bind_allocation(1, False, len(fresh), matched, fresh)


def test_original_binary_identity_container_chain_and_concurrent_callers():
    rows = [11, -22, 33, 44, 55]
    expected = native.derive_page_ids(rows, 2)
    assert native.derive_page_ids(tuple(rows), 2) == expected
    assert native.derive_page_ids(rows[:2], 2)[0] == expected[0]
    assert native.derive_page_ids(rows[2:4], 2, expected[0])[0] == expected[1]
    assert native.derive_page_ids(rows[:-1] + [56], 2) != expected
    rows = list(range(16384))
    expected = native.derive_page_ids(rows, 16)
    with ThreadPoolExecutor(max_workers=16) as executor:
        assert all(result == expected for result in executor.map(lambda _: native.derive_page_ids(rows, 16), range(64)))
