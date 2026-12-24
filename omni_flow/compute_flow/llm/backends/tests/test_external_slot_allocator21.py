from types import SimpleNamespace as NS
import pytest
import torch
from omni_flow.compute_flow.llm.backends.sglang.slots import ExternalSlotAllocator
from sglang.srt.mem_cache.allocation import alloc_for_decode, alloc_for_extend
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.managers.schedule_batch import ReqKvInfo


def _allocator(page_size=4):
    return ExternalSlotAllocator(size=28, page_size=page_size, dtype=torch.float32,
        device='cpu', kvcache=object(), physical_token_capacity=32, reserved_tokens=page_size)


def _req(slots):
    return NS(input_extra_infos={'omni_flow': {'slots': slots}})


def test_extend_sparse_grants_and_tail_do_not_allocate_or_mutate():
    allocator = _allocator()
    req = _req([2, 5])
    assert allocator.map_extend([req], [3], [6], 3).tolist() == [11, 20, 21]
    allocator.free(torch.tensor([20]))
    allocator.clear()
    assert req.input_extra_infos['omni_flow']['slots'] == [2, 5]
    with pytest.raises(RuntimeError, match='prepared request'):
        allocator.alloc(1)


@pytest.mark.parametrize('slots, message', [([0], 'padding'), ([8], 'outside'), ([True], 'integer'), ([], 'exhausted')])
def test_invalid_grants_cannot_become_engine_locations(slots, message):
    with pytest.raises((ValueError, RuntimeError), match=message):
        _allocator().map_extend([_req(slots)], [0], [1], 1)


@pytest.mark.parametrize('page_size, slots, previous, expected', [(1, [2, 7], 1, 7), (4, [2, 5], 4, 20)])
def test_real_decode_allocation_writes_native_location(page_size, slots, previous, expected):
    allocator = _allocator(page_size)
    pool = ReqToTokenPool(1, 16, 'cpu', False)
    req = _req(slots)
    req.kv = ReqKvInfo()
    req.kv.req_pool_idx = pool.alloc([req])[0]
    req.kv.kv_committed_len = req.kv.kv_allocated_len = previous
    indices = torch.tensor([req.kv.req_pool_idx])
    batch = NS(reqs=[req], device='cpu', maybe_evict_swa=lambda: None,
        seq_lens=torch.tensor([previous]), seq_lens_cpu=torch.tensor([previous]),
        req_pool_indices=indices, req_pool_indices_cpu=indices,
        req_to_token_pool=pool, token_to_kv_pool_allocator=allocator,
        model_config=NS(is_encoder_decoder=False), tree_cache=NS(token_to_kv_pool_allocator=allocator))
    result = alloc_for_decode(batch, 1)
    assert result.tolist() == [expected]
    assert pool.req_to_token[req.kv.req_pool_idx, previous].item() == expected
    assert req.kv.kv_committed_len == previous + 1


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('page_size, slots, prefix, end, expected', [
    (1, [2, 7, 9], 1, 3, [7, 9]),
    (4, [2, 5], 3, 6, [11, 20, 21]),
])
def test_real_extend_allocation_preserves_prefix_and_native_tail(
    device, page_size, slots, prefix, end, expected,
):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires actual CUDA request-table kernel')
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs
    reset_context()
    publish(ServerArgs(model_path='dummy', attention_backend=(
        'torch_native' if device == 'cpu' else 'triton')), role='test')
    try:
        allocator = ExternalSlotAllocator(size=28, page_size=page_size,
            dtype=torch.float32, device=device, kvcache=object(),
            physical_token_capacity=32, reserved_tokens=page_size)
        pool = ReqToTokenPool(1, 16, device, False)
        req = _req(slots)
        req.kv = ReqKvInfo()
        req.prefix_len = prefix
        prefix_indices = allocator.map_extend([req], [0], [prefix], prefix)
        batch = NS(reqs=[req], maybe_evict_swa=lambda: None, is_dllm=lambda: False,
            device=device, hisparse_coordinator=None, prefix_lens=[prefix], extend_lens=[end-prefix],
            extend_num_tokens=end-prefix,
            seq_lens=torch.tensor([end], device=device), seq_lens_cpu=torch.tensor([end]),
            req_to_token_pool=pool, token_to_kv_pool_allocator=allocator,
            tree_cache=NS(page_size=page_size, token_to_kv_pool_allocator=allocator,
                prefix_device_indices=lambda req: prefix_indices, maybe_hand_to_session=lambda req: None))
        locations, indices, indices_cpu = alloc_for_extend(batch)
        assert locations.tolist() == expected
        row = pool.req_to_token[indices_cpu.item(), :end]
        assert row.tolist() == prefix_indices.tolist() + expected
        assert indices.tolist() == indices_cpu.tolist()
        assert req.kv.kv_allocated_len == req.kv.kv_committed_len == end
    finally:
        reset_context()
