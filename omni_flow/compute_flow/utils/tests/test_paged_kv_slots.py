from types import SimpleNamespace

import pytest
import torch

from omni_flow.data_flow.client.protocol.allocation import PageSlotAssignment
from omni_flow.compute_flow.utils.paged_kv_slots import slot_bindings, remap_token_locations


def allocation(read=(), cow=None, private=(), ranks=None):
    return SimpleNamespace(assignment=PageSlotAssignment(read, cow, private), slots_by_rank=ranks)


def test_independent_tp_pools_preserve_read_cow_private_and_partial_pages():
    bindings = slot_bindings([allocation(read=(7,), cow=3, private=(9,),
        ranks={"0": [7, 3, 9], "1": [2, 11, 5]})], 4)
    # Non-monotonic packed locations, including partial last pages.
    loc = torch.tensor([28, 29, 12, 15, 36, 37], dtype=torch.int32)
    assert remap_token_locations(loc, bindings, 0) is loc
    assert remap_token_locations(loc, bindings, 1).tolist() == [8, 9, 44, 47, 20, 21]
    # A different live owner occupies canonical slot 3 on rank 1. It must
    # not be overwritten by rank 0's slot indices in a collective forward.
    pool = torch.full((48,), -99)
    pool[remap_token_locations(loc, bindings, 1)] = 42
    assert pool[12:16].tolist() == [-99] * 4


def test_packed_requests_merge_allocation_views_without_reordering_tokens():
    bindings = slot_bindings([
        allocation(read=(4,), private=(9,), ranks={"0": [4, 9], "1": [2, 7]}),
        allocation(read=(4,), private=(1,), ranks={"0": [4, 1], "1": [2, 8]}),
    ], 4)
    assert remap_token_locations(torch.tensor([36, 4, 16, 7]), bindings, 1).tolist() == [28, 32, 8, 35]


@pytest.mark.parametrize("ranks", [None, {}, {"0": [1], "1": []}])
def test_missing_or_short_rank_views_fail_closed(ranks):
    with pytest.raises(ValueError):
        slot_bindings([allocation(private=(1,), ranks=ranks)], 4)


def test_conflicting_alias_and_missing_rank_rejected():
    a = allocation(read=(4,), ranks={"0": [4], "1": [2]})
    b = allocation(read=(4,), ranks={"0": [4], "1": [3]})
    with pytest.raises(ValueError, match="ambiguous"):
        slot_bindings([a, b], 4)
    with pytest.raises(ValueError, match="rank coverage"):
        slot_bindings([a, allocation(read=(7,), ranks={"0": [7]})], 4)
    with pytest.raises(ValueError, match="worker rank"):
        remap_token_locations(torch.tensor([16]), slot_bindings([a], 4), 2)


@pytest.mark.parametrize("location", [-1, 0, 12, 100000])
def test_unowned_token_locations_rejected(location):
    bindings = slot_bindings([allocation(private=(4,), ranks={"0": [4], "1": [7]})], 4)
    with pytest.raises(RuntimeError, match="outside the native allocation"):
        remap_token_locations(torch.tensor([location]), bindings, 1)


def test_collective_rejects_missing_peer_before_any_rank_runs_model():
    from omni_flow.compute_flow.utils.paged_kv_slots import validate_slot_bindings
    bindings = slot_bindings([allocation(private=(4,), ranks={"0": [4]})], 4)
    with pytest.raises(ValueError, match="collective ranks"):
        validate_slot_bindings(bindings, range(2))
    bindings["by_rank"]["1"] = [7]
    validate_slot_bindings(bindings, range(2))
    bindings["by_rank"]["1"] = []
    with pytest.raises(ValueError, match="physical slot mapping"):
        validate_slot_bindings(bindings, range(2))
