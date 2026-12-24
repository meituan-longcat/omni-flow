"""Native state groups share logical indices without sharing physical slots."""
from types import SimpleNamespace as NS

import pytest
import torch

from omni_flow.compute_flow.llm.backends.sglang.padding import PaddingRows
from omni_flow.compute_flow.llm.backends.sglang.slots import (
    ExternalStateSlotAllocator, install_external_state_translation, bind_external_state_translation,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool


def pools():
    from sglang.srt.mem_cache.kv.state_storage import StateStorage
    source, destination = [HybridReqToTokenPool.__new__(HybridReqToTokenPool) for _ in range(2)]
    source.state = StateStorage.empty("mamba")
    destination.state = StateStorage.empty("mamba")
    source.mamba_allocator = ExternalStateSlotAllocator(size=9, device='cpu', group_id='state')
    destination.mamba_allocator = ExternalStateSlotAllocator(size=11, device='cpu', group_id='other.state')
    source.req_to_token = destination.req_to_token = torch.zeros((3, 8), dtype=torch.int64)
    source.req_index_to_mamba_index_mapping = destination.req_index_to_mamba_index_mapping = torch.tensor([9, 1, 4])
    source.mamba_pool, destination.mamba_pool = NS(), NS()
    install_external_state_translation(source, destination,
        source_padding=PaddingRows('state', 'state_slots', 8, 1, 9),
        destination_padding=PaddingRows('other.state', 'state_slots', 10, 1, 11))
    return source, destination


def receipt(group, slots, roles=('resident', 'workspace', 'workspace')):
    return NS(resource_group=group, resource_kind='state_slots', slots=slots,
              slot_roles=roles, canonical_positions=tuple(range(len(slots))), position_space='request')


def test_state_translation_handles_resident_tracking_padding_and_reuse():
    source, destination = pools()
    address = destination.mamba_v2p_table.data_ptr()
    bind_external_state_translation(destination,
        [receipt('state', (1, 2, 3)), receipt('other.state', (4, 5, 6))])
    bind_external_state_translation(destination,
        [receipt('state', (4, 5, 6)), receipt('other.state', (1, 2, 3))])
    logical = destination.get_mamba_indices(torch.tensor([0, 1, 2]))
    assert logical.tolist() == [9, 1, 4]
    assert destination.translate_mamba_indices(logical).tolist() == [11, 4, 1]
    assert destination.translate_mamba_indices(torch.tensor([[2, 3], [-1, 8]])).tolist() == [[5, 6], [-1, 10]]
    assert source.translate_mamba_indices(logical).tolist() == [9, 1, 4]
    assert destination.mamba_translate_is_fusable
    # A later native grant can reuse a released logical slot in a new physical location.
    bind_external_state_translation(destination,
        [receipt('state', (1, 2, 3)), receipt('other.state', (7, 8, 9))])
    assert destination.mamba_v2p_table.data_ptr() == address
    assert destination.translate_mamba_indices(logical).tolist() == [11, 7, 1]


@pytest.mark.parametrize('invalid', [
    [], [receipt('state', (1, 2, 3))],
    [receipt('state', (1, 2, 3)), receipt('other.state', (10, 5, 6))],
    [receipt('state', (8, 2, 3)), receipt('other.state', (4, 5, 6))],
    [receipt('state', (12, 2, 3)), receipt('other.state', (4, 5, 6))],
    [receipt('state', (1, 2, 3)), receipt('other.state', (4, 5, 5))],
])
def test_invalid_state_receipt_cannot_partially_change_translation(invalid):
    _, destination = pools()
    original = destination.mamba_v2p_table.clone()
    with pytest.raises(ValueError):
        bind_external_state_translation(destination, invalid)
    assert torch.equal(destination.mamba_v2p_table, original)


def test_explicit_extra_workspace_is_not_mapped_as_a_tracking_index():
    _, destination = pools()
    placements = [receipt('state', (1, 2, 3)),
        receipt('other.state', (4, 5, 6, 7), ('resident', 'workspace', 'workspace', 'workspace'))]
    with pytest.raises(ValueError, match='role counts'):
        bind_external_state_translation(destination, placements)
    destination._external_mamba_reserved_workspace = 1
    bind_external_state_translation(destination, placements)
    assert destination.translate_mamba_indices(torch.tensor([1, 2, 3])).tolist() == [4, 5, 6]
    assert 7 not in destination.mamba_v2p_table.tolist()


@pytest.mark.parametrize('extra', [10, 12])
def test_extra_workspace_cannot_alias_padding_or_escape_pool(extra):
    _, destination = pools()
    destination._external_mamba_reserved_workspace = 1
    placements = [receipt('state', (1, 2, 3)),
        receipt('other.state', (4, 5, 6, extra), ('resident', 'workspace', 'workspace', 'workspace'))]
    original = destination.mamba_v2p_table.clone()
    with pytest.raises(ValueError, match='capacity or aliases padding'):
        bind_external_state_translation(destination, placements)
    assert torch.equal(destination.mamba_v2p_table, original)
