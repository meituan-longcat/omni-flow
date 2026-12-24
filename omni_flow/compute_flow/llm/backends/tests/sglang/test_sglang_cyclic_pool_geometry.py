"""Token partitioning and head partitioning are independent storage coordinates."""
from types import SimpleNamespace as NS
import pytest

from sglang.srt.integration.external_pool import _heads, _page_stripe, logical_kv_page_size


@pytest.mark.parametrize('tp,dcp,heads,rank,count,expected', [
    (4, 2, 8, 0, 4, [0, 1, 2, 3]),
    (4, 2, 8, 1, 4, [0, 1, 2, 3]),
    (4, 2, 8, 2, 4, [4, 5, 6, 7]),
    (4, 2, 8, 3, 4, [4, 5, 6, 7]),
    (8, 2, 2, 7, 1, [1]),
    (4, 1, 2, 3, 1, [1]),
    (2, 2, 2, 1, 2, [0, 1]),
])
def test_grouped_query_head_labels_follow_tensor_width_after_context_partition(tp, dcp, heads, rank, count, expected):
    cache = NS(attn_tp_group=NS(world_size=tp, rank_in_group=rank),
               kv_page_stripe=None if dcp == 1 else dict(stride=dcp, first=rank % dcp),
               model_config=NS(get_total_num_kv_heads=lambda: heads))
    assert _heads(cache, count, mla=False) == expected


def test_partial_context_group_cannot_register_a_head_partition():
    cache = NS(attn_tp_group=NS(world_size=3, rank_in_group=0),
               kv_page_stripe=dict(stride=2, first=0))
    with pytest.raises(ValueError, match='complete decode context groups'):
        _heads(cache, 1, mla=False)


def test_explicit_replicated_pool_keeps_dense_rows_and_standalone_cache_is_dense():
    cache = NS(kv_page_stripe=dict(stride=2, first=1))
    assert _page_stripe(cache, NS(dcp_replicated=False)) == cache.kv_page_stripe
    assert _page_stripe(cache, NS(dcp_replicated=True)) is None
    assert logical_kv_page_size(cache, 32) == 32
    assert _page_stripe(NS(), NS()) is None
    assert logical_kv_page_size(NS(), 32) == 32
