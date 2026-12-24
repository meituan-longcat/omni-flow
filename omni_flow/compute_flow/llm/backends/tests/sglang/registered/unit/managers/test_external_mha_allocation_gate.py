"""Unmapped KV recipes must fail before allocating engine-owned storage."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.integration import external_pool
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool


@pytest.mark.parametrize("initialized", [None, False])
def test_uninitialized_optional_adapter_is_not_constructed(monkeypatch, initialized):
    from sglang.srt.mem_cache import request_cache
    adapter = SimpleNamespace(get_instance=Mock(side_effect=AssertionError("constructed")))
    if initialized is not None:
        adapter.has_instance = lambda: initialized
    monkeypatch.setattr(request_cache, "RequestCache", adapter)
    assert external_pool.initialized_external_cache() is None
    adapter.get_instance.assert_not_called()


def test_input_only_adapter_does_not_bind_external_kv(monkeypatch):
    from sglang.srt.mem_cache import request_cache
    monkeypatch.setattr(request_cache, "RequestCache", SimpleNamespace(
        has_instance=lambda: True, get_instance=lambda: SimpleNamespace()))
    assert external_pool.initialized_external_cache() is None


@pytest.mark.parametrize('quantized,post_capture', [(True, False), (False, True)])
def test_external_mha_rejects_local_allocation_branches(monkeypatch, quantized, post_capture):
    monkeypatch.setattr(external_pool, 'initialized_external_cache', lambda: object())
    pool = SimpleNamespace(kv_cache_layout='nhd', is_quantized_kv_cache=quantized,
        post_capture_active=post_capture, _create_quantized_buffers=Mock(),
        _alloc_post_capture_buffers=Mock())
    with pytest.raises(ValueError, match='mapping is not installed'):
        MHATokenToKVPool._create_buffers(pool)
    pool._create_quantized_buffers.assert_not_called()
    pool._alloc_post_capture_buffers.assert_not_called()


def test_unquantized_storage_including_fp8_can_use_external_mapping(monkeypatch):
    monkeypatch.setattr(external_pool, 'initialized_external_cache', lambda: object())
    external_pool.validate_mha_pool_mapping(SimpleNamespace(
        kv_cache_layout='nhd', is_quantized_kv_cache=False, post_capture_active=False))


@pytest.mark.parametrize('mla', [False, True])
def test_legacy_fp4_planes_use_external_storage_and_preserve_warm_bytes(monkeypatch, mla):
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolFP4, MLATokenToKVPoolFP4
    mapped = {}
    def alloc(name, fields, layers, pages, page_size, heads, shape, dtype, device, **kwargs):
        key = fields[0], layers[0]
        assert key not in mapped
        tensor = torch.full(((pages + 1) * page_size, len(heads), *shape), 7, dtype=dtype)
        mapped[key] = tensor
        return tensor, pages
    config = SimpleNamespace(is_hybrid_swa=False, linear_attn_registry_result=None,
                             get_total_num_kv_heads=lambda: 2)
    cache = SimpleNamespace(model_config=config, model_runner=SimpleNamespace(model_config=config), attn_tp_group=SimpleNamespace(rank_in_group=0, world_size=1),
        alloc_global_params=alloc)
    monkeypatch.setattr(external_pool, 'initialized_external_cache', lambda: cache)
    pool = SimpleNamespace(size=8, page_size=4, head_dim=32, v_head_dim=32,
        kv_cache_dim=32, head_num=2, kv_cache_layout='nhd', post_capture_active=False,
        start_layer=3, layer_num=2, device='cpu')
    cls = MLATokenToKVPoolFP4 if mla else MHATokenToKVPoolFP4
    cls._create_buffers(pool)
    names = ('kv_buffer', 'kv_scale_buffer') if mla else (
        'k_buffer', 'v_buffer', 'k_scale_buffer', 'v_scale_buffer')
    for name in names:
        for index, layer in enumerate((3, 4)):
            value = getattr(pool, name)[index]
            assert value.data_ptr() == mapped[name, layer].data_ptr()
            # Mapping does not own scratch yet; reserve_padding and its native
            # receipt authorize zeroing later in install_private_padding.
            assert torch.all(value[:4] == 7)
            assert torch.all(value[4:] == 7)
    assert len(mapped) == len(names) * 2


def test_index_key_facade_maps_page_packed_storage_without_copy(monkeypatch):
    import torch
    from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
    mapped = []
    def alloc(name, fields, layers, pages, page_size, heads, shape, dtype, device, **kwargs):
        assert fields == ['index_k_with_scale_buffer']
        assert dtype == torch.uint8
        tensor = torch.full(((pages + 1) * page_size, 1, *shape), 19, dtype=dtype)
        mapped.append(tensor)
        return tensor, pages
    config = SimpleNamespace(is_hybrid_swa=False, linear_attn_registry_result=None)
    monkeypatch.setattr(external_pool, 'initialized_external_cache', lambda: SimpleNamespace(
        model_config=config, model_runner=SimpleNamespace(model_config=config), alloc_global_params=alloc))
    pool = SimpleNamespace(size=128, page_size=64, layer_num=2, start_layer=3,
        index_kpool=1, index_page_size=64,
        skip_topk_layers=[False, False], index_head_dim=128, quant_block_size=128,
        index_k_with_scale_buffer_dtype=torch.uint8, store_dtype=torch.bfloat16,
        device='cpu', layer_transfer_counter=None)
    cache = IndexKeyCache(pool, pool.size)
    assert len(cache.buffer) == 2
    for i, value in enumerate(cache.buffer):
        assert value.shape == (3, 64 * 132)
        assert value.data_ptr() == mapped[i].data_ptr()
        assert torch.all(value[0] == 19)  # No private padding grant at mapping time.
        assert torch.all(value[1:] == 19)
        kernel_view = cache.get_buffer(3 + i)
        assert kernel_view.data_ptr() == value.data_ptr()
        assert kernel_view.shape == value.shape
    with pytest.raises(ValueError, match='matching capacity'):
        IndexKeyCache(pool, 64)


def test_new_mxfp8_recipe_cannot_allocate_outside_external_owner(monkeypatch):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolMXFP8
    monkeypatch.setattr(external_pool, 'initialized_external_cache', lambda: object())
    with pytest.raises(ValueError, match='external MXFP8'):
        MHATokenToKVPoolMXFP8._create_buffers(SimpleNamespace())


def test_current_fp4_recipe_maps_kv_and_bills_all_planes_and_scratch(monkeypatch):
    import torch
    from contextlib import nullcontext
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import FP4MXBlock16KVCacheMethod
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    mapped = {}
    def alloc(name, fields, layers, pages, page_size, heads, shape, dtype, device, **kwargs):
        tensor = torch.full(((pages + 1) * page_size, len(heads), *shape), 11, dtype=dtype)
        mapped[fields[0], layers[0]] = tensor
        return tensor, pages
    config = SimpleNamespace(is_hybrid_swa=False, linear_attn_registry_result=None, get_total_num_kv_heads=lambda: 2)
    cache = SimpleNamespace(model_config=config, model_runner=SimpleNamespace(model_config=config), attn_tp_group=SimpleNamespace(rank_in_group=0, world_size=1), alloc_global_params=alloc)
    monkeypatch.setattr(external_pool, 'initialized_external_cache', lambda: cache)
    recipe = FP4MXBlock16KVCacheMethod()
    pool = SimpleNamespace(size=8, page_size=4, head_num=2, head_dim=32, v_head_dim=32,
        kv_cache_layout='nhd', post_capture_active=False, start_layer=3, layer_num=2,
        device='cpu', quant_method=recipe, is_quantized_kv_cache=True,
        enable_custom_mem_pool=False, memory_saver_adapter=SimpleNamespace(region=lambda _: nullcontext()))
    pool._check_quantized_buffer_access_requirements = lambda: MHATokenToKVPool._check_quantized_buffer_access_requirements(pool)
    external_pool.validate_mha_pool_mapping(pool)
    MHATokenToKVPool._create_quantized_buffers(pool)
    total = sum(value.numel() * value.element_size() for value in mapped.values())
    for name in ('dq_k_buffer', 'dq_v_buffer'):
        value = getattr(pool, name)
        if value is not None:
            total += value.numel() * value.element_size()
    cost = recipe.compute_cell_size(2, 32, 2, 1)
    assert total == cost * (8 + 4)
    configurator = object.__new__(DefaultPoolConfigurator)
    configurator._cell_size = cost
    configurator._fixed_overhead_bytes = 0
    configurator._external_padding_tokens = 4
    assert configurator.external_fixed_bytes() == cost * 4
    assert configurator.external_bytes_per_token() == cost
    assert configurator.calculate_pool_sizes(total, 4).max_total_num_tokens == 8
    with pytest.raises(RuntimeError, match='Not enough memory'):
        configurator.calculate_pool_sizes(cost * 4, 4)


@pytest.mark.parametrize('layout', [
    {'index_kpool': 2}, {'index_kpool_compress': True},
    {'tail_extra_slots': 1}, {'index_buf_size': 64},
    {'skip_topk_layers': [True]},
])
def test_unsupported_index_layout_fails_before_parent_allocation(monkeypatch, layout):
    import torch
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MLATokenToKVPool
    monkeypatch.setattr(external_pool, 'initialized_external_cache', lambda: object())
    monkeypatch.setattr(MLATokenToKVPool, '__init__',
                        lambda *a, **kw: pytest.fail('allocated before layout validation'))
    with pytest.raises(ValueError, match='layout mapping is not installed'):
        DSATokenToKVPool(size=128, page_size=64, kv_lora_rank=128,
            dtype=torch.bfloat16, qk_rope_head_dim=64, layer_num=1, device='cpu',
            index_head_dim=128, enable_memory_saver=False, kv_cache_dim=192, **layout)


@pytest.mark.parametrize("geometry", [
    {"linear_attn_registry_result": object()},
    {"is_hybrid_swa": True},
])
def test_external_hybrid_cache_uses_shared_owner(monkeypatch, geometry):
    from sglang.srt.mem_cache import request_cache
    cache = SimpleNamespace(enable_omni_kv_cache=True,
                            model_config=SimpleNamespace(**geometry))
    monkeypatch.setattr(request_cache, "RequestCache", SimpleNamespace(
        has_instance=lambda: True, get_instance=lambda: cache))
    assert external_pool.initialized_external_cache() is cache
    # SGLang-owned hybrid pools remain available outside external MM mode.
    cache.enable_omni_kv_cache = False
    assert external_pool.initialized_external_cache() is None


@pytest.mark.parametrize("window", [-1, 3000])
def test_external_full_cache_remains_available(monkeypatch, window):
    from sglang.srt.mem_cache import request_cache
    cache = SimpleNamespace(enable_omni_kv_cache=True,
                            model_config=SimpleNamespace(sliding_window_size=window))
    monkeypatch.setattr(request_cache, "RequestCache", SimpleNamespace(
        has_instance=lambda: True, get_instance=lambda: cache))
    assert external_pool.initialized_external_cache() is cache


def test_explicit_window_subpool_uses_shared_owner(monkeypatch):
    from sglang.srt.mem_cache import request_cache
    cache = SimpleNamespace(enable_omni_kv_cache=True,
                            model_config=SimpleNamespace(sliding_window_size=3000))
    monkeypatch.setattr(request_cache, "RequestCache", SimpleNamespace(
        has_instance=lambda: True, get_instance=lambda: cache))
    assert external_pool.construct_subpool(
        lambda: external_pool.initialized_external_cache(),
        layer_ids=[0], sliding_window_size=3000) is cache
    assert external_pool.initialized_external_cache() is cache

@pytest.mark.parametrize('attention_window', [-1, 8])
def test_dense_attention_window_preserves_full_external_storage(monkeypatch, attention_window):
    import torch
    from sglang.srt.mem_cache import request_cache
    allocations = {}
    def allocate(name, fields, layers, pages, page_size, heads, shape, dtype, device, **kw):
        assert kw['sliding_window_size'] is None
        assert kw['resource_group']['kind'] == 'token_pages'
        assert pages == 4
        tensor = torch.full(((pages + 1) * page_size, len(heads), *shape), 7, dtype=dtype)
        allocations[layers[0], fields[0]] = tensor
        return tensor, pages
    config = SimpleNamespace(is_hybrid_swa=False, linear_attn_registry_result=None,
        sliding_window_size=attention_window, get_total_num_kv_heads=lambda: 2)
    cache = SimpleNamespace(enable_omni_kv_cache=True, model_config=config,
        model_runner=SimpleNamespace(model_config=config),
        attn_tp_group=SimpleNamespace(rank_in_group=0, world_size=1), alloc_global_params=allocate)
    monkeypatch.setattr(request_cache, 'RequestCache', SimpleNamespace(
        has_instance=lambda: True, get_instance=lambda: cache))
    pool = MHATokenToKVPool(size=16, page_size=4, dtype=torch.float16,
        head_num=2, head_dim=8, layer_num=2, device='cpu', enable_alt_stream=False,
        enable_memory_saver=False)
    for layer in (0, 1):
        for field in ('k_buffer', 'v_buffer'):
            tensor = getattr(pool, field)[layer]
            assert tensor.shape == (20, 2, 8)
            assert tensor.data_ptr() == allocations[layer, field].data_ptr()
            assert torch.all(tensor == 7)
