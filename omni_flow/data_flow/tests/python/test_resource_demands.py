"""Pure demand declarations cannot carry physical allocation authority."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, ResourceDemand


@pytest.mark.parametrize('field', ['resident_slots', 'workspace_slots'])
@pytest.mark.parametrize('invalid', [-1, True, False, 1.5, '2', None])
def test_slot_counts_are_strict_nonnegative_integers(field, invalid):
    values = dict(group_id='window', resident_slots=1, workspace_slots=0)
    values[field] = invalid
    with pytest.raises(ValueError):
        ResourceDemand(**values)


def test_request_preserves_unique_frozen_demands_and_legacy_empty():
    demand = ResourceDemand('state', 2, 1)
    request = PrepareRequest('session', 'request', resource_demands=(demand,))
    assert request.resource_demands == (demand,)
    with pytest.raises(FrozenInstanceError):
        demand.resident_slots = 4
    with pytest.raises(FrozenInstanceError):
        request.resource_demands = ()
    assert PrepareRequest('session', 'request').resource_demands == ()
    assert PrepareRequest('session', 'request', resource_demands=None).resource_demands == ()
    with pytest.raises(ValueError, match='unique'):
        PrepareRequest('s', 'r', resource_demands=(demand, demand))
    with pytest.raises(TypeError):
        PrepareRequest('s', 'r', resource_demands=[demand])
    with pytest.raises(TypeError):
        PrepareRequest('s', 'r', resource_demands=({'group_id': 'state'},))
    with pytest.raises(ValueError):
        ResourceDemand('', 1)


def test_frozen_demand_reaches_the_existing_native_prefix_owner(monkeypatch):
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    captured = {}
    sentinel = object()
    def native_callback_call(bridge, name, **kwargs):
        captured.update(name=name, **kwargs)
        return sentinel
    monkeypatch.setattr('omni_flow.data_flow.client.sequence.native_call', native_callback_call)
    monkeypatch.setattr('omni_flow.utils.native_runtime.calls.native_callback_call',
                        lambda *args, **kwargs: pytest.fail('static demands do not need a business callback'))
    monkeypatch.setattr(DataFlowV2Sequence, 'native_bridge', property(lambda self: object()))
    provider = object.__new__(DataFlowV2Sequence)
    provider._state = object()
    provider._resource_projection = KvResourceProjection
    provider.manager = SimpleNamespace(_native_client=object())
    request = PrepareRequest('s', 'r', purpose='cursor', resource_demands=(ResourceDemand('state', 1, 2),))
    provider.config = {"kv_page_size": 64}
    steps = provider._finish_prepare_steps(1, request, kv_config={})
    assert next(steps) is sentinel
    assert captured['name'] == 'prepare_kv_prefix'
    assert captured['request'] is request
    assert captured['registry'] is provider._state
    assert captured['page_size'] == 64
    assert captured['request'].resource_demands[0].workspace_slots == 2
    steps.close()


def manifests_with_groups():
    return [dict(rank=rank, resource=dict(name=f'resource-{rank}', layout_coverage=dict(
        declarations=[dict(canonical_component_layouts={f'layer-{rank}': 'layout'})])),
        components=[dict(component=name, pool=f'pool-{rank}-{name}', slots=capacity,
                         slot_group=f'physical-{rank}-{name}',
                         resource_group=dict(same_slots=False, group_id=name, kind=kind),
                         layout=dict(tensor=dict(page_size=page_size, dtype='float16',
                                                 post_shape=[2, 8])))
                    for name, kind, capacity, page_size in (
                        ('full', 'token_pages', 16, 64),
                        ('window', 'window_pages', 8, 64),
                        ('state', 'state_slots', 4, 1))])
            for rank in (1, 0)]


def test_storage_groups_and_pipeline_publication_axes_remain_separate():
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    manifests = manifests_with_groups()
    config, page_size, participants = KvResourceProjection.kv_config_from_manifests(manifests)
    assert page_size == 64
    assert "publication_groups" not in config
    assert config['resource_groups'] == [
        dict(group_id='full', kind='token_pages', components=[0, 3]),
        dict(group_id='window', kind='window_pages', components=[1, 4]),
        dict(group_id='state', kind='state_slots', components=[2, 5])]
    assert config['independent_groups'] is True
    assert len(participants) == 6
    assert all(set(component) == {'component', 'pool', 'resource', 'rank'}
               for component in config['components'])
    layouts = KvResourceProjection.resource_layouts_from_manifests(manifests, config)
    assert layouts[2]['kind'] == 'state_slots'
    assert layouts[2]['components'][0]['layout']['tensor']['post_shape'] == [2, 8]
    assert layouts[2]['components'][0]['slots'] == 4
    # A startup description must not change if its discovery DTO is reused.
    manifests[1]['components'][2]['layout']['tensor']['post_shape'][0] = 99
    assert layouts[2]['components'][0]['layout']['tensor']['post_shape'] == [2, 8]


def test_undeclared_geometry_is_rejected_including_page_size_one():
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    manifests = manifests_with_groups()
    for manifest in manifests:
        for component in manifest['components']:
            component.pop('resource_group')
    with pytest.raises(ValueError, match='cover every'):
        KvResourceProjection.kv_config_from_manifests(manifests)


def test_slot_cohorts_follow_declared_storage_groups_not_publication_stages():
    manifests = manifests_with_groups()
    for manifest in manifests:
        for component in manifest['components']:
            component['resource_group']['same_slots'] = component['component'] != 'window'
    config, _, _ = KvResourceProjection.kv_config_from_manifests(manifests)
    assert 'same_slot_groups' not in config
    assert "publication_groups" not in config
    assert not config.get('same_slots', False)
    manifests[0]['components'][0]['resource_group']['same_slots'] = False
    with pytest.raises(ValueError, match='alignment differs'):
        KvResourceProjection.kv_config_from_manifests(manifests)


@pytest.mark.parametrize('invalid', [0, 1, None, 'true', []])
def test_slot_cohort_declarations_reject_non_boolean_flag(invalid):
    manifests = manifests_with_groups()
    manifests[0]['components'][0]['resource_group']['same_slots'] = invalid
    with pytest.raises(ValueError, match='must be boolean'):
        KvResourceProjection.kv_config_from_manifests(manifests)


def test_partial_or_conflicting_group_declarations_are_rejected():
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    manifests = manifests_with_groups()
    manifests[0]['components'][0].pop('resource_group')
    with pytest.raises(ValueError, match='cover every'):
        KvResourceProjection.kv_config_from_manifests(manifests)
    manifests = manifests_with_groups()
    manifests[0]['components'][0]['resource_group']['kind'] = 'state_slots'
    with pytest.raises(ValueError, match='differs across'):
        KvResourceProjection.kv_config_from_manifests(manifests)


def test_single_full_group_keeps_homogeneous_prepare_with_explicit_schema():
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    manifests = manifests_with_groups()
    for manifest in manifests:
        manifest["components"] = manifest["components"][:1]
    config, page_size, _ = KvResourceProjection.kv_config_from_manifests(manifests)
    assert config["resource_groups"] == [dict(group_id="full", kind="token_pages", components=[0, 1])]
    assert not config.get("independent_groups", False)
    assert "publication_groups" not in config
    assert page_size == 64


def test_snapshot_demand_hook_is_pure_and_exclusive():
    callback = lambda snapshot: (ResourceDemand('state', 1, snapshot.prefix_len),)
    request = PrepareRequest('s', 'r', resource_demands_for_snapshot=callback)
    assert request.resource_demands_for_snapshot(SimpleNamespace(prefix_len=2)) == (
        ResourceDemand('state', 1, 2),)
    with pytest.raises(ValueError, match='mutually exclusive'):
        PrepareRequest('s', 'r', resource_demands=(ResourceDemand('state', 1),),
                       resource_demands_for_snapshot=callback)
    with pytest.raises(TypeError, match='callable'):
        PrepareRequest('s', 'r', resource_demands_for_snapshot=42)


def test_snapshot_demand_hook_rejects_coroutine_callbacks():
    async def callback(snapshot):
        return ()
    class AsyncCallable:
        async def __call__(self, snapshot):
            return ()
    for value in (callback, AsyncCallable()):
        with pytest.raises(TypeError, match='synchronous'):
            PrepareRequest('s', 'r', resource_demands_for_snapshot=value)
