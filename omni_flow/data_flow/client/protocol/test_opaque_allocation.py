from dataclasses import replace

import pytest

from omni_flow.data_flow.client.protocol.sequence import PreparedSequence
from omni_flow.data_flow.client.protocol.allocation import PageSlotAssignment


def test_opaque_native_pools_have_no_synthetic_token_assignment():
    prepared = PreparedSequence(lease='native', version=0, total_len=6,
        allocation_layout='opaque_slots', slots_by_pool={'kv-plane': [1, 3], 'state-plane': [1]})
    assert prepared.assignment is None
    assert prepared.slots_by_rank is None
    assert prepared.slots_by_pool['state-plane'] == [1]
    assert replace(prepared, slots_by_pool={'no-padding-pool': [0]}).slots_by_pool['no-padding-pool'] == [0]
    with pytest.raises(ValueError, match='canonical'):
        replace(prepared, assignment=PageSlotAssignment((), None, (1,)))
    with pytest.raises(ValueError, match='canonical'):
        replace(prepared, slots_by_rank={'0': [1]})
    with pytest.raises(ValueError, match='checkpoint'):
        replace(prepared, prefix_len=1)
    with pytest.raises(ValueError, match='per-pool'):
        replace(prepared, slots_by_pool={})
    with pytest.raises(ValueError, match='repeats'):
        replace(prepared, slots_by_pool={'kv-plane': [1, 1]})


def test_token_page_layout_requires_its_actual_assignment():
    with pytest.raises(ValueError, match='canonical assignment'):
        PreparedSequence(lease='native', version=0, total_len=6, allocation_layout='token_pages')
    prepared = PreparedSequence(lease='native', version=0, total_len=6,
        allocation_layout='token_pages', assignment=PageSlotAssignment((), None, (1,)))
    assert prepared.assignment.position_slots == (1,)
