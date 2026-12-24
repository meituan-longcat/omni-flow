"""Real .21 request rows cannot be reused before native terminal observation."""
from array import array
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.integration.external_prefix_cache import ExternalPrefixCache
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey


def _cache():
    pool = ReqToTokenPool(1, 16, 'cpu', False)
    submitted = []
    cache = ExternalPrefixCache(CacheInitParams(
        disable=False, req_to_token_pool=pool,
        token_to_kv_pool_allocator=NS(device='cpu', page_size=4), page_size=4),
        NS(publish_finished_req=lambda req, end, *, checkpoint: submitted.append((req, end, checkpoint)),
           publish_unfinished_req=lambda req, end: None))
    req = Req.__new__(Req)
    req.rid = 'row-owner'
    req.kv = ReqKvInfo()
    rows = pool.alloc([req])
    req.kv.req_pool_idx = rows[0]
    req.kv.kv_allocated_len = req.kv.kv_committed_len = 6
    req.input_extra_infos = {'omni_flow': {'slots': [2, 5], 'prefix_len': 6}}
    return cache, req, submitted


def test_prefix_uses_native_slots_including_unaligned_tail():
    cache, req, _ = _cache()
    result = cache.match_prefix(MatchPrefixParams(
        key=RadixKey(token_ids=array('q', range(7))), req=req))
    req.prefix_len = result.device_prefix_len
    assert cache.prefix_device_indices(req).tolist() == [8, 9, 10, 11, 20, 21]
    assert result.cache_protected_len == 6
    assert result.best_match_node is None
    req.input_extra_infos['omni_flow']['slots'] = [2]
    with pytest.raises(ValueError, match='exceeds'):
        cache.match_prefix(MatchPrefixParams(
            key=RadixKey(token_ids=array('q', range(7))), req=req))


@pytest.mark.parametrize('slots, offset', [([1, 2], 0), ([0, 1], 4)])
def test_prefix_and_forward_share_physical_indices_with_internal_radix_disabled(slots, offset):
    from omni_flow.compute_flow.llm.backends.sglang.slots import ExternalSlotAllocator
    cache, req, _ = _cache()
    allocator = ExternalSlotAllocator(size=12, page_size=4, dtype=torch.float32,
        device='cpu', kvcache=object(), physical_token_capacity=16, reserved_tokens=4)
    cache.disable = True
    cache.token_to_kv_pool_allocator = allocator
    req.input_extra_infos = {'omni_flow': {
        'slots': slots, 'slot_token_offset': offset, 'prefix_len': 5}}
    matched = cache.match_prefix(MatchPrefixParams(
        key=RadixKey(token_ids=array('q', range(6))), req=req))
    req.prefix_len = matched.device_prefix_len
    assert cache.prefix_device_indices(req).tolist() == [4, 5, 6, 7, 8]
    assert matched.cache_protected_len == 5
    assert allocator.map_extend([req], [5], [6], 1).tolist() == [9]


@pytest.mark.parametrize('slots, offset', [([0, 1], 0), ([-1, 1], 8), ([True, 2], 4), ([1, 2], True), ([1, 2], 16)])
def test_prefix_rejects_padding_invalid_coordinates_and_out_of_bounds(slots, offset):
    from omni_flow.compute_flow.llm.backends.sglang.slots import ExternalSlotAllocator
    cache, req, _ = _cache()
    cache.token_to_kv_pool_allocator = ExternalSlotAllocator(size=12, page_size=4,
        dtype=torch.float32, device='cpu', kvcache=object(),
        physical_token_capacity=16, reserved_tokens=4)
    req.input_extra_infos = {'omni_flow': {
        'slots': slots, 'slot_token_offset': offset, 'prefix_len': 5}}
    with pytest.raises(ValueError):
        cache.match_prefix(MatchPrefixParams(
            key=RadixKey(token_ids=array('q', range(6))), req=req))
