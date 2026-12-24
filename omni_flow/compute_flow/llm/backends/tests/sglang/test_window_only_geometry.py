"""Attention geometry follows nonempty physical subpools."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
import torch
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool


@pytest.mark.parametrize('full_layers,expected', [(0, 32), (1, 64)])
def test_geometry_uses_window_when_full_pool_has_no_layers(full_layers, expected):
    pool = object.__new__(SWAKVPool)
    pool.full_layer_nums = full_layers
    pool.layer_num = full_layers + 1
    full = Mock(return_value=torch.empty(1, 1, 64))
    window = Mock(return_value=torch.empty(1, 1, 32))
    pool.full_kv_pool = NS(start_layer=4, get_value_buffer=full)
    pool.swa_kv_pool = NS(start_layer=9, get_value_buffer=window)
    assert pool.get_v_head_dim() == expected
    if full_layers:
        full.assert_called_once_with(4)
        window.assert_not_called()
    else:
        window.assert_called_once_with(9)
        full.assert_not_called()
