"""CPU construction verifies compatibility, not NPU device execution."""
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.hardware_backend.npu.allocator_npu import NPUPagedTokenToKVPoolAllocator
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool, NPUMLATokenToKVPool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs


@pytest.fixture(autouse=True)
def context():
    publish(ServerArgs(model_path='dummy'), role='test')
    yield
    reset_context()


def test_npu_mha_preserves_logical_ids_and_upstream_contiguous_layout():
    pool = NPUMHATokenToKVPool(size=4, page_size=2, dtype=torch.float32,
        head_num=1, head_dim=16, layer_num=1, device='cpu', enable_memory_saver=False,
        enable_alt_stream=False, layer_ids=[3], head_ids=[2])
    assert pool.layer_ids == [3] and pool.head_ids == [2]
    assert pool.k_buffer.shape == (1, 3, 2, 1, 16)
    assert pool.get_hicache_transfer_buffers()[0].data_ptr() == pool.k_buffer.data_ptr()


def test_npu_mla_constructor_uses_new_base_and_preserves_split_fields():
    pool = NPUMLATokenToKVPool(size=4, page_size=2, dtype=torch.float32,
        kv_lora_rank=16, qk_rope_head_dim=32, layer_num=1, device='cpu', enable_memory_saver=False)
    assert pool.head_num == 1 and pool.head_dim == 48
    assert pool.k_buffer.shape == (1, 3, 2, 1, 16)
    assert pool.v_buffer.shape == (1, 3, 2, 1, 32)


def test_npu_allocator_accepts_request_context_without_replacing_capacity_policy():
    pool = NPUPagedTokenToKVPoolAllocator.__new__(NPUPagedTokenToKVPoolAllocator)
    pool.debug_mode = False
    pool.page_size = 2
    pool.roundup = 1
    pool.free_pages = torch.empty(0, dtype=torch.int64)
    pool.merge_and_sort_free = Mock()
    assert pool.alloc_extend(torch.tensor([0]), torch.tensor([0]), torch.tensor([2]),
        torch.tensor([2]), torch.tensor([-1]), 2, reqs=[object()]) is None
    assert pool.alloc_decode(torch.tensor([3]), torch.tensor([3]), torch.tensor([1]),
        reqs=[object()]) is None
    assert pool.merge_and_sort_free.call_count == 2
