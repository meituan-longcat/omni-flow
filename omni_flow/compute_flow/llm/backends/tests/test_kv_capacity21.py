from types import SimpleNamespace as NS

import pytest

from sglang.srt.integration import kv_capacity
from sglang.srt.mem_cache import request_cache


@pytest.fixture
def capacity(monkeypatch):
    events = []
    cache = NS(
        finalized_global_params_page_count=lambda **kw: None,
        negotiate_global_params_page_count=lambda **kw: kw['proposed_page_count'],
    )
    adapter = NS(
        get_instance=lambda: cache,
        kv_pool_barrier=lambda **kw: events.append('barrier'),
        negotiate_device_kv_capacity=lambda **kw: None,
    )
    monkeypatch.setattr(request_cache, 'RequestCache', adapter)
    monkeypatch.setattr(kv_capacity, 'get_parallel', lambda: NS(tp_rank=2, tp_size=4))
    monkeypatch.setattr(kv_capacity, 'get_schedule', lambda: NS(max_total_tokens=128, mem_fraction_static=.8))
    kvc = NS(device='cuda', gpu_id=1, page_size=4,
             server_args=NS(enable_omni_kv_cache=True, kv_pool_token_share=1.),
             profile_free_bytes=4096, profile_reserve_bytes=1024,
             mambaish_config=None, _apply_token_constraints=lambda n: min(n,128))
    configurator = NS(external_bytes_per_token=lambda: 32,
                      calculate_pool_sizes_from_max_tokens=lambda n,p: NS(max_total_num_tokens=n))
    return kvc, configurator, adapter, cache, events


def test_warm_capacity_uses_sealed_pages_and_checks_limit(capacity):
    kvc, _, _, cache, events = capacity
    def finalized(**kw):
        assert kw['device'] == 'cuda:1' and kw['rank'] == 2 and kw['tp_size'] == 4
        return 16
    cache.finalized_global_params_page_count = finalized
    assert kv_capacity.prepare_capacity(kvc) == 64
    assert events == ['barrier']
    cache.finalized_global_params_page_count = lambda **kw: 33
    with pytest.raises(RuntimeError, match='token limit'):
        kv_capacity.prepare_capacity(kvc)


def test_negotiation_uses_measured_bytes_then_global_page_minimum(capacity):
    kvc, configurer, adapter, cache, _ = capacity
    def coordinate(**kw):
        assert kw['free_bytes'] == 4096 and kw['reserve_bytes'] == 1024
        assert kw['bytes_per_token'] == 32 and kw['rank'] == 2
        return 80
    def pages(**kw):
        assert kw['proposed_page_count'] == 20 and kw['participant_id'] == 'tp2'
        return 18
    adapter.negotiate_device_kv_capacity = coordinate
    cache.negotiate_global_params_page_count = pages
    result = kv_capacity.negotiate_capacity(kvc, configurer, NS(max_total_num_tokens=96))
    assert result.max_total_num_tokens == 72


@pytest.mark.parametrize('pages', [0, -1, True, 25])
def test_invalid_or_overcommitted_finalized_capacity_is_rejected(capacity, pages):
    kvc, configurer, _, cache, _ = capacity
    cache.negotiate_global_params_page_count = lambda **kw: pages
    with pytest.raises(RuntimeError, match='locally safe'):
        kv_capacity.negotiate_capacity(kvc, configurer, NS(max_total_num_tokens=96))


def test_hybrid_fixed_pool_contract_must_be_explicit(capacity):
    kvc, configurer, _, _, _ = capacity
    configurer.external_bytes_per_token = lambda: None
    with pytest.raises(NotImplementedError, match='physical bytes/token'):
        kv_capacity.negotiate_capacity(kvc, configurer, NS(max_total_num_tokens=96))


def test_real_configurator_warm_restart_does_not_profile_occupied_hbm(capacity, monkeypatch):
    from sglang.srt.mem_cache import kv_cache_configurator
    from sglang.srt.model_executor import pool_configurator
    kvc, configurer, _, cache, _ = capacity
    cache.finalized_global_params_page_count = lambda **kw: 16
    monkeypatch.setattr(pool_configurator, 'create_memory_pool_configurator', lambda owner: configurer)
    monkeypatch.setattr(kv_cache_configurator, 'get_schedule', kv_capacity.get_schedule)
    def profile(*args):
        raise AssertionError('sealed storage must not be sized from remaining free HBM')
    kvc._profile_available_bytes = profile
    kvc.resolve_max_num_reqs = lambda n: n // 2
    configurer.finalize_with_max_running_requests = lambda config: config
    config = kv_cache_configurator.KVCacheConfigurator._resolve_memory_pool_config(kvc, 100)
    assert config.max_total_num_tokens == 64
    assert config.max_running_requests == 32


def test_fixed_state_and_window_bytes_survive_negotiation(capacity):
    kvc, configurator, adapter, _, _ = capacity
    kvc.profile_fixed_reserve_bytes = 512
    configurator.external_fixed_bytes = lambda: 128
    def negotiate(**kwargs):
        assert kwargs['fixed_reserve_bytes'] == 640
        return 256
    adapter.negotiate_device_kv_capacity = negotiate
    result = kv_capacity.negotiate_capacity(kvc, configurator, NS(max_total_num_tokens=96))
    assert result.max_total_num_tokens == 96


def test_actual_swa_configurator_exposes_ratio_and_fixed_cap_costs():
    from sglang.srt.model_executor.pool_configurator import HybridSWAPoolConfigurator, SWARequestCapPoolConfigurator
    ratio = object.__new__(HybridSWAPoolConfigurator)
    for key, value in dict(_enable_unified_memory=False, _cell_size=100.5, _page_size=4,
            _full_per_token=16, _full_layers_num=2, _draft_full_layers_num=0,
            _swa_per_token=8, _swa_layers_num=3, _draft_swa_layers_num=0,
            _draft_swa_full_layers_num=0, _draft_cell_size=0).items():
        setattr(ratio, key, value)
    assert ratio.external_bytes_per_token() == 101
    assert ratio.external_fixed_bytes() == 4 * (32 + 24)
    cap = object.__new__(SWARequestCapPoolConfigurator)
    cap.__dict__.update(ratio.__dict__, _swa_cap=9)
    assert cap.external_bytes_per_token() == 32
    assert cap.external_fixed_bytes() == 4 * (32 + 24) + 12 * 24
    ratio._enable_unified_memory = True
    assert ratio.external_bytes_per_token() is None


def test_warm_linear_capacity_comes_from_sealed_state_slots(capacity, monkeypatch):
    import sglang.srt.runtime_context as runtime
    kvc, _, _, cache, _ = capacity
    kvc.mambaish_config = object()
    kvc.attn_dp_size = 1
    cache.finalized_global_params_page_count = lambda **kw: 16
    cache.restored_global_params_resource_capacities = lambda **kw: (
        {'same_slots': False, 'group_id': 'full', 'kind': 'token_pages', 'page_size': 4, 'slots': 16},
        {'same_slots': False, 'group_id': 'linear', 'kind': 'state_slots', 'page_size': 1, 'slots': 7})
    schedule = NS(max_total_tokens=128, max_mamba_cache_size=None)
    monkeypatch.setattr(kv_capacity, 'get_schedule', lambda: schedule)
    overrides = []
    monkeypatch.setattr(runtime, 'get_context', lambda: NS(override=lambda reason, **kw: overrides.append((reason, kw))))
    assert kv_capacity.prepare_capacity(kvc) == 64
    assert overrides == [('external_state_pool.restore', {'max_mamba_cache_size': 7})]
    schedule.max_mamba_cache_size = 8
    with pytest.raises(RuntimeError, match='sealed linear state capacity'):
        kv_capacity.prepare_capacity(kvc)


@pytest.mark.parametrize('planner', [None, False, True])
def test_tp_memory_imbalance_requires_explicit_device_plan(monkeypatch, planner):
    from sglang.srt.distributed.bootstrap import _check_tp_memory_balance
    monkeypatch.setenv('SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK', 'true')
    checked = []
    adapter = NS()
    if planner is not None:
        adapter.has_device_capacity_plan = lambda device: checked.append(device) or planner
    monkeypatch.setattr(request_cache, 'RequestCache', adapter)
    if planner:
        _check_tp_memory_balance(pre_model_load_memory=8, local_gpu_memory=16, gpu_id=3)
    else:
        with pytest.raises(RuntimeError, match='unbalanced'):
            _check_tp_memory_balance(pre_model_load_memory=8, local_gpu_memory=16, gpu_id=3)
    assert checked == ([] if planner is None else [3])
    checked.clear()
    _check_tp_memory_balance(pre_model_load_memory=16, local_gpu_memory=16, gpu_id=3)
    assert not checked


def test_cyclic_capacity_votes_logical_pages_but_preserves_physical_row_budget(capacity):
    kvc, configurator, _, cache, _ = capacity
    cache.kv_page_stripe = dict(stride=2, first=1)
    def finalized(**kw):
        assert kw['page_size'] == 4
        return 16
    cache.finalized_global_params_page_count = finalized
    assert kv_capacity.prepare_capacity(kvc) == 64
    def negotiate(**kw):
        assert kw['page_size'] == 4
        assert kw['proposed_page_count'] == 24
        return 20
    cache.negotiate_global_params_page_count = negotiate
    result = kv_capacity.negotiate_capacity(kvc, configurator, NS(max_total_num_tokens=96))
    assert result.max_total_num_tokens == 80
    assert kvc.page_size == 4
