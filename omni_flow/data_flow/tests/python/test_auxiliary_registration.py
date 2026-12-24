"""Auxiliary fields must not alias target storage or independent state groups."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace, MethodType

from omni_flow.compute_flow.llm.backends.sglang.native_pool_lifecycle import finalize_model_pools

import pytest

PATH = Path(__file__).resolve().parents[3] / 'compute_flow/llm/backends/sglang/native_bundle.py'
spec = importlib.util.spec_from_file_location('auxiliary_registration_under_test', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('kind,group', [('state_slots', 'linear_state'), ('window_pages', 'window:64')])
def test_independent_auxiliary_groups_and_fields(kind, group):
    names = [['state'], ['[0,2]']]
    resource = dict(same_slots=False, group_id=group, kind=kind)
    first = module.auxiliary_registration('auxiliary.0', names, resource_group=resource)
    second = module.auxiliary_registration('auxiliary.1', names, resource_group=resource)
    assert first['resource_group']['group_id'] == f'auxiliary.0.{group}'
    assert first['slot_group'] == f'auxiliary.0.{group}'
    assert second['slot_group'] != first['slot_group']
    assert second['sub_names_list'] != first['sub_names_list']
    assert first['sub_names_list'] == [['auxiliary.0.state'], ['[0,2]']]
    assert names == [['state'], ['[0,2]']]
    assert resource == dict(same_slots=False, group_id=group, kind=kind)


@pytest.mark.parametrize('slot_group', [None, 'full'])
def test_token_planes_keep_shared_physical_coordinates(slot_group):
    result = module.auxiliary_registration('auxiliary.0', [['k'], [3]],
        resource_group=dict(same_slots=False, group_id='full', kind='token_pages'), slot_group=slot_group)
    assert result['slot_group'] == slot_group
    assert result['resource_group'] == dict(same_slots=False, group_id='full', kind='token_pages')
    assert result['sub_names_list'] == [['auxiliary.0.k'], [3]]


def test_state_registration_cannot_reuse_target_field_or_group():
    calls = []
    cache = object.__new__(module.DraftCacheView)
    cache.namespace = 'auxiliary.0'
    cache.params_manager = SimpleNamespace(alloc_global_params=lambda *a, **kw: calls.append((a, kw)))
    cache.register_linear_state_params('kv_cache', sub_names_list=[['linear_temporal'], ['[0]']],
        resource_group=dict(same_slots=False, group_id='linear_state', kind='state_slots'),
        slot_group='linear_state', page_count=8, page_size=1, reuse=True)
    args, kwargs = calls[0]
    assert args == ('kv_cache',)
    assert kwargs['sub_names_list'][0] == ['auxiliary.0.linear_temporal']
    assert kwargs['resource_group']['group_id'] == 'auxiliary.0.linear_state'
    assert kwargs['slot_group'] == 'auxiliary.0.linear_state'
    assert kwargs['page_count'] == 8 and kwargs['reuse'] is True


@pytest.mark.parametrize('resource', [None, {}, dict(same_slots=False, group_id='full', kind='unknown'), dict(same_slots=False, group_id='', kind='token_pages')])
def test_missing_or_ambiguous_layout_rejected(resource):
    with pytest.raises(ValueError, match='explicit resource group'):
        module.auxiliary_registration('auxiliary.0', [['k']], resource_group=resource)


@pytest.mark.parametrize('kind,group', [('state_slots', 'linear_state'), ('window_pages', 'window:64')])
def test_unmaterialized_auxiliary_state_fails_before_seal(kind, group):
    path = PATH.parents[5] / 'sglang/python/sglang/srt/integration/external_pool.py'
    loader = importlib.util.spec_from_file_location('external_pool_under_test', path)
    external = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(external)
    shared_requests = object()
    draft = SimpleNamespace(req_to_token_pool=shared_requests)
    projected = module.auxiliary_registration('auxiliary.0', [['field']],
        resource_group=dict(same_slots=False, group_id=group, kind=kind))['resource_group']['group_id']
    view = SimpleNamespace(content_lookahead=1, model_runner=draft,
                           _native_padding_views=[(projected, object())])
    calls = []
    target = SimpleNamespace(enable_omni_kv_cache=True, _native_draft_views=[view],
                             seal_model_pools=lambda: calls.append('sealed'))
    target.finalize_model_pools = MethodType(finalize_model_pools, target)
    runner = SimpleNamespace(request_cache=target, req_to_token_pool=shared_requests)
    with pytest.raises(ValueError, match='accepted checkpoint materialization'):
        external.finalize_external_bundle(runner)
    assert calls == []


def placement(group, slots, roles):
    return SimpleNamespace(resource_group=group, slots=tuple(slots), slot_roles=tuple(roles),
        canonical_positions=tuple(range(len(slots))), position_space='workspace', resource_kind='state_slots')


def test_auxiliary_state_coordinates_follow_roles_not_numeric_slot_identity():
    source = placement('linear_state', [7, 8, 9], ['resident', 'workspace', 'workspace'])
    destination = placement('auxiliary.0.linear_state', [12, 3, 5], ['workspace', 'resident', 'workspace'])
    pairs = module.auxiliary_state_slot_pairs([source, source, destination],
        source_group='linear_state', destination_group='auxiliary.0.linear_state')
    assert pairs == ((7, 3), (8, 12), (9, 5))


@pytest.mark.parametrize('slots,roles', [([2, 2], ['resident', 'workspace']),
    ([0], ['resident']), ([2], ['workspace']), ([2, 3], ['resident', 'resident']),
    ([2, 3], ['resident', 'unknown']), ([2, 3], ['resident'])])
def test_auxiliary_state_rejects_invalid_native_geometry(slots, roles):
    with pytest.raises(ValueError, match='invalid native slot geometry'):
        module.auxiliary_state_slot_pairs([
            placement('target', [1], ['resident']), placement('draft', slots, roles)],
            source_group='target', destination_group='draft')


def test_auxiliary_state_rejects_missing_tracking_slots_and_disagreeing_components():
    source = placement('target', [4, 5], ['resident', 'workspace'])
    destination = placement('draft', [9], ['resident'])
    with pytest.raises(ValueError, match='role counts differ'):
        module.auxiliary_state_slot_pairs([source, destination], source_group='target', destination_group='draft')
    sibling = placement('target', [4, 6], ['resident', 'workspace'])
    with pytest.raises(ValueError, match='components disagree'):
        module.auxiliary_state_slot_pairs([source, sibling, destination], source_group='target', destination_group='draft')


def test_auxiliary_reserved_compute_workspace_is_explicit_and_not_engine_tracking():
    source = placement('target', [4, 5], ['resident', 'workspace'])
    destination = placement('draft', [8, 9, 10], ['resident', 'workspace', 'workspace'])
    pairs = module.auxiliary_state_slot_pairs([source, destination],
        source_group='target', destination_group='draft', reserved_workspace=1)
    assert pairs == ((4, 8), (5, 9))
    with pytest.raises(ValueError, match='role counts differ'):
        module.auxiliary_state_slot_pairs([source, destination], source_group='target', destination_group='draft')


def test_conv_only_layout_does_not_register_nonexistent_temporal_payload(monkeypatch):
    import torch
    from sglang.srt.integration import external_pool as external
    calls = []
    def register(name, **kw):
        calls.append(kw)
        return torch.empty((kw['page_count'] + 1, *kw['mid_shape'], *kw['post_shape']), dtype=kw['dtype']), kw['page_count']
    cache = SimpleNamespace(attn_tp_group=SimpleNamespace(rank_in_group=0, world_size=1),
                            params_manager=SimpleNamespace(alloc_global_params=register))
    monkeypatch.setattr(external, 'initialized_external_cache', lambda: cache)
    pool = SimpleNamespace(mamba_layer_ids=[2, 4], size=3, device='cpu')
    params = SimpleNamespace(shape=SimpleNamespace(conv=[(2, 8)], temporal=(0, 0, 0)),
                             dtype=SimpleNamespace(conv=torch.float32, temporal=torch.float32))
    conv, temporal = external.bind_linear_states(pool, params)
    assert len(calls) == 1 and calls[0]['sub_names_list'][0] == ['linear_conv_0']
    assert conv[0].shape == (2, 4, 2, 8)
    assert temporal.shape == (2, 4, 0, 0, 0) and temporal.numel() == 0
    assert len(cache._native_padding_views) == 1


def test_owned_auxiliary_state_configures_capability_before_seal(monkeypatch):
    import sys
    path = PATH.parents[5] / 'sglang/python/sglang/srt/integration/external_pool.py'
    loader = importlib.util.spec_from_file_location('external_pool_owned_under_test', path)
    external = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(external)
    token_table = object()
    target_pool = SimpleNamespace(mamba_pool=object(), req_to_token=token_table)
    draft_pool = SimpleNamespace(mamba_pool=object(), req_to_token=token_table)
    events = []
    view = SimpleNamespace(content_lookahead=1,
        model_runner=SimpleNamespace(req_to_token_pool=draft_pool),
        _native_padding_views=[('auxiliary.0.linear_state', object())],
        resource_group_id=lambda group, kind: 'auxiliary.0.' + group)
    def configure():
        events.append('configure')
        view.accepted_state_materialization = True
    view.configure_accepted_state_materialization = configure
    cache = SimpleNamespace(enable_omni_kv_cache=True, _native_draft_views=[view],
        _native_padding_views=[], seal_model_pools=lambda: events.append('seal'))
    cache.finalize_model_pools = MethodType(finalize_model_pools, cache)
    runner = SimpleNamespace(request_cache=cache, req_to_token_pool=target_pool,
        external_padding_token=0, external_padding_groups={})
    monkeypatch.setitem(sys.modules, 'omni_flow.compute_flow.llm.backends.sglang.padding',
        SimpleNamespace(install_private_padding=lambda runner: events.append('padding')))
    external.finalize_external_bundle(runner)
    assert events == ['configure', 'seal', 'padding']
    assert cache._native_bundle_sealed
    assert cache._native_padding_views == view._native_padding_views
