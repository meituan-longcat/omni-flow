"""Only actual worker readiness can resolve automatic KV page geometry."""

from types import SimpleNamespace
import pytest
from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
import copy
import json
from omni_flow.compute_flow.llm.backends.sglang.padding import project_padding
from omni_flow.compute_flow.llm.engine import EngineIntegrationUnavailable
from omni_flow.compute_flow.llm.backends.tests.sglang.resource_demands_reference import snapshot_resource_demands
from omni_flow.data_flow.client.protocol.sequence import ResourceDemand

@pytest.mark.parametrize('configured', [None, 16, 64])
def test_worker_page_geometry_updates_controller_consumers(configured):
    args = SimpleNamespace(page_size=configured)
    assert SglangEngineAdapter.resolve_page_size([{'page_size': 64}, {'page_size': 64}]) == 64
    assert args.page_size == configured


@pytest.mark.parametrize('infos', [[], [{}], [{'page_size': None}], [{'page_size': True}],
    [{'page_size': 0}], [{'page_size': -1}], [{'page_size': 16}, {'page_size': 64}]])
def test_invalid_worker_geometry_does_not_mutate_controller(infos):
    args = SimpleNamespace(page_size=None)
    with pytest.raises(ValueError, match='resolved KV page size'):
        SglangEngineAdapter.resolve_page_size(infos)
    assert args.page_size is None


def test_shared_geometry_consumes_worker_result_without_mutating_input():
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend
    read = LlmBackend.kv_page_size.fget
    config = SimpleNamespace(page_size=None)
    assert read(SimpleNamespace(server_args=config, _engine_adapter=SimpleNamespace(page_size=64))) == 64
    assert config.page_size is None
    # Backends with an explicit input geometry keep their existing contract.
    assert read(SimpleNamespace(server_args=SimpleNamespace(page_size=16))) == 16
    with pytest.raises(ValueError, match='positive KV page size'):
        read(SimpleNamespace(server_args=config))


def test_request_cache_uses_resolved_runner_geometry_before_buffer_setup(monkeypatch):
    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
    initialize = RequestCache.init_buffer

    class BufferSetupReached(Exception):
        pass

    monkeypatch.setattr('omni_flow.compute_flow.llm.backends.sglang.adapter.kv_replica_participants',
                        lambda: None)
    monkeypatch.setattr('omni_flow.compute_flow.llm.backends.sglang.adapter.kv_data_parallel_rank',
                        lambda: 1)
    monkeypatch.setattr('omni_flow.compute_flow.llm.backends.sglang.adapter.kv_resource_group',
                        lambda: None)

    monkeypatch.setattr('omni_flow.compute_flow.llm.backends.sglang.adapter.kv_pipeline_membership',
                        lambda: None)

    def configure(*args, **kwargs):
        assert cache.page_size == 64
        assert kwargs["data_parallel_rank"] == 1
        raise BufferSetupReached

    cache = SimpleNamespace(page_size=None, configure_model_layout=configure)
    with pytest.raises(BufferSetupReached):
        initialize(cache, object(), object(), SimpleNamespace(page_size=64))
    for invalid in (None, True, 0, -1):
        with pytest.raises(ValueError, match='resolved worker page geometry'):
            initialize(cache, object(), object(), SimpleNamespace(page_size=invalid))
        assert cache.page_size == 64


def fixture():
    kinds = [('full', 'token_pages', 16, 9), ('window:64', 'window_pages', 16, 5),
             ('linear_state', 'state_slots', 1, 3)]
    manifest, rows = {'components': []}, []
    for i, (group, kind, page_size, capacity) in enumerate(kinds):
        manifest['components'].append(dict(pool=f'p{i}', slots=capacity,
            resource_group=dict(same_slots=False, group_id=group, kind=kind),
            layout=dict(version=2, sub_axes=[[group]], slice_axes=[['0']],
                        tensor=dict(page_size=page_size, mid_shape=[], post_shape=[1],
                                    dtype='u8', dummy_prefix_rows=page_size, sliding_window=None),
                        codec=dict(kind='l1_block'))))
        rows.append(dict(component_index=i, pool=f'p{i}', rank=0,
                         slots=([1, 2] if kind == 'state_slots' else [capacity-1]),
                         canonical_positions=([0, 1] if kind == 'state_slots' else [0]), position_space='writable'))
    return manifest, dict(components=rows)


def test_padding_uses_independent_native_grants_not_full_cache_page_geometry():
    manifest, receipt = fixture()
    actual = project_padding(manifest, json.dumps(receipt), rank=0)
    assert actual['full'].first_row == 128
    assert actual['window:64'].first_row == 64
    assert actual['linear_state'].first_row == 1
    assert actual['linear_state'].discard_parent_slot == 2


@pytest.mark.parametrize('mode', ['prefix', 'outside', 'wrong_rank', 'missing'])
def test_padding_rejects_unauthorized_or_incomplete_physical_placement(mode):
    manifest, receipt = fixture()
    if mode == 'prefix':
        receipt['components'][0]['slots'] = [0]
    elif mode == 'outside':
        receipt['components'][0]['slots'] = [9]
    elif mode == 'wrong_rank':
        receipt['components'][0]['rank'] = 1
    else:
        receipt['components'].pop()
    with pytest.raises(ValueError):
        project_padding(manifest, json.dumps(receipt), rank=0)


def test_install_private_padding_preserves_shared_prefix_and_separates_linear_roles():
    import torch
    from types import SimpleNamespace as NS
    from omni_flow.compute_flow.llm.backends.sglang.padding import install_private_padding
    manifest, receipt = fixture()
    calls = []
    class Pools:
        def workspace_scope_json(self):
            return json.dumps(dict(owner=dict(epoch=1,id=1),request=1,pools=['p0']))
        def reserve_padding(self, counts, *, cohort_json):
            assert json.loads(cohort_json)[0]['request'] == 1
            calls.append(json.loads(counts))
            return json.dumps(receipt)
    manager = NS(model_manifests={'kv_cache': manifest}, _model_pools=lambda name: Pools(),
                 activate_global_params=lambda: calls.append('activate'))
    full = torch.full((144, 2), 7.)
    window = torch.full((80, 2), 8.)
    linear = torch.full((3, 2), 9.)
    req = NS(req_to_token=torch.full((3, 16), 123, dtype=torch.int32),
        req_index_to_mamba_index_mapping=torch.zeros(3, dtype=torch.int32), mamba_pool=NS())
    allocator = NS(group_id='window:64', full_to_swa_index_mapping=torch.zeros(145, dtype=torch.int64))
    runner = NS(request_cache=NS(params_manager=manager, tp_rank=0, tp_size=1,
        _native_padding_views=[('full', full), ('window:64', window), ('linear_state', linear)]),
        req_to_token_pool=req, token_to_kv_pool=NS(), token_to_kv_pool_allocator=allocator)
    install_private_padding(runner)
    assert calls == [{'p0': 1, 'p1': 1, 'p2': 2}, 'activate']
    assert torch.all(full[:128] == 7) and torch.all(full[128:] == 0)
    assert torch.all(window[:64] == 8) and torch.all(window[64:] == 0)
    assert torch.all(linear[0] == 9) and torch.all(linear[1:] == 0)
    assert req.mamba_pool.external_zero_state_slot == 1
    assert req.req_index_to_mamba_index_mapping[0] == 2
    assert torch.all(req.req_to_token[0] == 128)
    assert torch.all(req.req_to_token[1:] == 123)
    assert torch.all(allocator.full_to_swa_index_mapping[128:144] == 64)


def group(name, kind, page_size, window=None):
    return dict(group_id=name, kind=kind, components=[dict(layout=dict(tensor=dict(
        page_size=page_size, sliding_window=window)))])


def test_full_window_state_have_separate_units_and_peak_workspace():
    groups = (group('full', 'token_pages', 16),
              group('swa', 'window_pages', 16, 64),
              group('linear', 'state_slots', 1))
    assert snapshot_resource_demands(groups, SimpleNamespace(total_len=1025, prefix_len=100),
        output_tokens=31, chunk_tokens=128, linear_tracking_slots=2) == (
            ResourceDemand('full', 66, 0), ResourceDemand('swa', 5, 9),
            ResourceDemand('linear', 1, 2))


@pytest.mark.parametrize('prefix', [0, 1, 15, 16, 127])
def test_window_bound_covers_unaligned_forward_and_retained_tail(prefix):
    # A window may span two partial pages; resident and transient requirements
    # cover actual page IDs for every prefix alignment, independently.
    window, page, count = 32, 16, 65
    groups = (group('window', 'window_pages', page, window),)
    (demand,) = snapshot_resource_demands(groups,
        SimpleNamespace(total_len=prefix + count, prefix_len=prefix), output_tokens=10)
    forward_pages = set(i // page for i in range(prefix, prefix + count))
    tail_pages = set(i // page for i in range(prefix + count - window, prefix + count))
    assert demand.workspace_slots >= len(forward_pages)
    assert demand.resident_slots >= len(tail_pages)


def test_speculation_needs_separate_linear_auxiliary_mapping():
    snapshot = SimpleNamespace(total_len=30, prefix_len=29)
    groups = (group('swa', 'window_pages', 16, 32),)
    (demand,) = snapshot_resource_demands(groups, snapshot, output_tokens=2, draft_tokens=8)
    assert demand.workspace_slots == 2
    with pytest.raises(EngineIntegrationUnavailable, match='auxiliary'):
        snapshot_resource_demands((group('linear', 'state_slots', 1),), snapshot,
            output_tokens=2, draft_tokens=8)


def test_homogeneous_full_uses_existing_native_prefix_plan():
    assert snapshot_resource_demands((group('full', 'token_pages', 16),),
        SimpleNamespace(), output_tokens=0) == ()


def test_arena_cannot_be_inferred_from_page_size():
    with pytest.raises(EngineIntegrationUnavailable, match='explicit engine layout'):
        snapshot_resource_demands((group('overlay', 'arena_slots', 1),),
            SimpleNamespace(total_len=1, prefix_len=0), output_tokens=1)


def registered_engine(args):
    return SimpleNamespace(server_args=args, _scheduler_init_result=SimpleNamespace(
        scheduler_infos=[{'serving_participants': [dict(participant=0,
            owner=dict(epoch=1, id=1), bundle_keys=['engine'],
            decode_workspace_tokens=0, state_checkpoint_fields={})]}]))


@pytest.mark.parametrize('overlap, expected', [(True, 2), (False, 1)])
@pytest.mark.parametrize('strategy', ['extra_buffer', 'extra_buffer_lazy'])
def test_resolved_linear_tracking_reserves_peak_even_with_lazy(overlap, expected, strategy):
    args = SimpleNamespace(enable_linear_replayssm=False, enable_linear_replayssm_spec=False,
        disable_overlap_schedule=not overlap, disable_radix_cache=False,
        mamba_radix_cache_strategy=strategy, speculative_num_draft_tokens=None, speculative_algorithm=None,
        chunked_prefill_size=128)
    adapter = SglangEngineAdapter(registered_engine(args))
    policy = adapter.native_resource_policy((group('state', 'state_slots', 1),))
    assert policy['linear_tracking_slots'] == expected
    assert policy['groups'] == [dict(group_id='state', kind='state_slots', page_size=1, sliding_window=None)]


def test_linear_hot_prefix_requires_restored_native_checkpoint():
    from omni_flow.compute_flow.llm.backends.tests.sglang.resource_demands_reference import demands_from_server_args
    with pytest.raises(EngineIntegrationUnavailable, match='restored state checkpoint'):
        demands_from_server_args((group('state', 'state_slots', 1),),
            SimpleNamespace(total_len=100, prefix_len=64, checkpoint_restore=None), output_tokens=1,
            server_args=SimpleNamespace())


def test_cache_adapter_singletons_preserve_class_isolation_and_argument_checks():
    from omni_flow.compute_flow.llm.backends.sglang.adapter import SglangCacheAdapter

    # Exercise the startup registry without registering real MM storage.
    class Cache(SglangCacheAdapter):
        def __init__(self, server_args, *, gpu_id, run_device, create):
            self.startup = (server_args, gpu_id, run_device, create)

    class OtherCache(Cache):
        pass

    try:
        with pytest.raises(ValueError):
            Cache.get_instance()
        first = Cache.get_instance('config', gpu_id=0, run_device='cpu', create=False)
        assert first.startup == ('config', 0, 'cpu', False)
        assert Cache.get_instance() is first
        assert Cache.get_instance(None, None, None, None) is first
        with pytest.raises(ValueError):
            Cache.get_instance('replacement')
        second = OtherCache.get_instance('other', gpu_id=0, run_device='cpu', create=False)
        assert second is not first
        assert OtherCache.get_instance() is second
    finally:
        Cache.reset_instance()
        OtherCache.reset_instance()


@pytest.mark.parametrize('adapter_name', ['request_cache', 'external_forward_cache'])
def test_cache_adapters_share_custom_mask_dispatch(adapter_name, monkeypatch):
    import importlib
    import torch
    from omni_flow.compute_flow.utils import attention_masks

    monkeypatch.setattr(attention_masks, '_BUILDERS', {})
    cls = importlib.import_module(
        'omni_flow.compute_flow.llm.backends.sglang.' + adapter_name).RequestCache
    cache = cls.__new__(cls)
    pointer = torch.tensor([0, 1])
    mask = torch.tensor([True])
    batch = object()

    def build(forward_batch, qo_indptr, bs, ctx):
        assert forward_batch is batch and qo_indptr is pointer and bs == 1
        assert ctx.device == 'cpu' and ctx.mask_indptr_buf is pointer
        return (None, None) if ctx.enable_deterministic else (mask, pointer)

    cls.register_extend_custom_mask_builder('adapter-contract', build)
    result = cache.build_extend_custom_mask(batch, pointer, 1, device='cpu',
        mask_indptr_buf=pointer, enable_deterministic=False)
    assert result[0] is mask and result[1] is pointer
    assert cache.build_extend_custom_mask(batch, pointer, 1, device='cpu',
        mask_indptr_buf=pointer, enable_deterministic=True) == (None, None)


def test_cyclic_padding_zeroes_compact_rows_but_keeps_widened_kernel_indices():
    import torch
    from types import SimpleNamespace as NS
    from omni_flow.compute_flow.llm.backends.sglang.padding import install_private_padding
    manifest, receipt = fixture()
    manifest['components'] = manifest['components'][:1]
    receipt['components'] = receipt['components'][:1]
    component = manifest['components'][0]
    component['layout']['tensor']['page_size'] = 8
    component['page_stripe'] = dict(stride=2, first=1)
    grant = project_padding(manifest, json.dumps(receipt), rank=0)['full']
    # parent_slot=8, stride=2, first=1 => widened slot = 8*2+1 = 17, first_row = 17*8 = 136
    assert grant.first_row == 136
    assert grant.first_physical_row == 64
    assert grant.physical_page_size == 8
    physical = torch.full((72, 1), 7.)
    class Pools:
        def workspace_scope_json(self):
            return json.dumps(dict(owner=dict(epoch=1,id=1),request=1,pools=['p0']))
        def reserve_padding(self, counts, *, cohort_json):
            assert json.loads(cohort_json)[0]['request'] == 1
            assert json.loads(counts) == {'p0': 1}
            return json.dumps(receipt)
    manager = NS(model_manifests={'kv_cache': manifest}, _model_pools=lambda name: Pools(),
                 activate_global_params=lambda: None)
    req = NS(req_to_token=torch.full((2, 16), 123, dtype=torch.int32))
    runner = NS(request_cache=NS(params_manager=manager, tp_rank=0, tp_size=1,
                                _native_padding_views=[('full', physical)]),
                req_to_token_pool=req, token_to_kv_pool=NS(), token_to_kv_pool_allocator=NS())
    install_private_padding(runner)
    assert torch.all(physical[:64] == 7) and torch.all(physical[64:] == 0)
    assert torch.all(req.req_to_token[0] == 136)
    assert torch.all(req.req_to_token[1] == 123)


def test_controller_uses_registered_logical_pages_for_cyclic_workers():
    infos = [{'page_size': 32, 'serving_participants': [
        {'kv_page_size': 64}, {'kv_page_size': 64}]}]
    assert SglangEngineAdapter.resolve_page_size(infos) == 64
    assert infos[0]['page_size'] == 32  # Engine physical page geometry is unchanged.
    for invalid in (None, False, 0, 32):
        wrong = copy.deepcopy(infos)
        wrong[0]['serving_participants'][1]['kv_page_size'] = invalid
        with pytest.raises(ValueError, match='registered native KV page size'):
            SglangEngineAdapter.resolve_page_size(wrong)


def test_request_cache_tracks_widened_pages_without_mutating_runner(monkeypatch):
    from sglang.srt.runtime_context import ParallelContext
    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
    parallel = ParallelContext()
    monkeypatch.setattr('sglang.srt.runtime_context.get_parallel', lambda: parallel)
    for name in ('kv_replica_participants', 'kv_resource_group', 'kv_pipeline_membership'):
        monkeypatch.setattr('omni_flow.compute_flow.llm.backends.sglang.adapter.' + name, lambda: None)
    monkeypatch.setattr('omni_flow.compute_flow.llm.backends.sglang.adapter.kv_data_parallel_rank', lambda: 0)
    class Reached(Exception):
        pass
    runner = SimpleNamespace(page_size=32)
    cache = SimpleNamespace(enable_omni_kv_cache=True)
    def configure(*args, **kwargs):
        # Under Pure L1Block(P) Per-Page Ownership, cache.page_size stays P=32
        # and kv_page_stripe records the DCP stripe.
        assert cache.page_size == 32
        assert cache.kv_page_stripe == dict(stride=2, first=0)
        assert runner.page_size == 32
        raise Reached
    cache.configure_model_layout = configure
    with parallel.override(attn_dcp_size=2, attn_dcp_rank=0), pytest.raises(Reached):
        RequestCache.init_buffer(cache, object(), object(), runner)


def test_tracking_admission_reads_resolved_declarations_without_mutating_inputs():
    args = SimpleNamespace(enable_linear_replayssm=False, enable_linear_replayssm_spec=False,
        disable_overlap_schedule=True, disable_radix_cache=False,
        mamba_radix_cache_strategy='auto', speculative_num_draft_tokens=None, speculative_algorithm=None,
        chunked_prefill_size=128, _resolved_overrides=[('resolved-layout', {
            'disable_overlap_schedule': False, 'mamba_radix_cache_strategy': 'extra_buffer'})])
    adapter = SglangEngineAdapter(registered_engine(args))
    policy = adapter.native_resource_policy((group('state', 'state_slots', 1),))
    assert policy['linear_tracking_slots'] == 2
    assert args.disable_overlap_schedule is True
    assert args.mamba_radix_cache_strategy == 'auto'
