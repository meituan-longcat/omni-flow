"""Engine adapters must preserve native component identity and position space."""
import json

import pytest

from omni_flow.data_flow.client.forward.placement import parse_component_placements


def receipt():
    return dict(components=[
        dict(component_index=3, pool='state', rank=2, slots=[8, 1],
             canonical_positions=[7, 4], position_space='writable'),
        dict(component_index=1, pool='full', rank=2, slots=[8, 9, 10],
             canonical_positions=[0, 1, 2], position_space='logical'),
    ])


def test_independent_groups_keep_identity_capacity_and_order():
    rows = parse_component_placements(json.dumps(receipt()), pools=['full', 'state'], rank=2)
    assert [r.component_index for r in rows] == [3, 1]
    assert rows[0].slots == (8, 1) and rows[1].slots == (8, 9, 10)
    assert rows[0].canonical_positions == (7, 4)
    assert rows[0].position_space == 'writable'


def test_registered_component_projection_preserves_native_identity():
    payload = receipt()
    payload['components'][0]['registered_component'] = 'state-schema-component'
    rows = parse_component_placements(json.dumps(payload), pools=['full', 'state'], rank=2)
    assert rows[0].registered_component == 'state-schema-component'
    assert rows[1].registered_component is None
    for invalid in ('', 7, []):
        payload['components'][0]['registered_component'] = invalid
        with pytest.raises(ValueError, match='registered component'):
            parse_component_placements(json.dumps(payload), pools=['full', 'state'], rank=2)


@pytest.mark.parametrize('field,value', [
    ('pool', 'unregistered'), ('rank', True), ('rank', 1),
    ('component_index', 1), ('slots', [8, 8]), ('slots', [True, 1]),
    ('slots', [-1, 1]), ('canonical_positions', [0]),
    ('canonical_positions', [4, 4]), ('position_space', 'token'),
])
def test_invalid_receipts_cannot_become_kernel_placements(field, value):
    payload = receipt()
    payload['components'][0][field] = value
    with pytest.raises(ValueError):
        parse_component_placements(json.dumps(payload), pools=['full', 'state'], rank=2)


def test_missing_component_cannot_silently_reuse_first_component_slots():
    payload = receipt()
    payload['components'].pop()
    with pytest.raises(ValueError, match='cover'):
        parse_component_placements(json.dumps(payload), pools=['full', 'state'], rank=2)


def test_roles_are_native_projection_not_inferred_from_slot_order():
    payload = receipt()
    payload['components'][0].update(resource_group=dict(group_id='linear', kind='state_slots'),
                                    slot_roles=['workspace', 'resident'])
    rows = parse_component_placements(json.dumps(payload), pools=['full', 'state'], rank=2)
    assert rows[0].resource_group == 'linear'
    assert rows[0].resource_kind == 'state_slots'
    assert rows[0].slot_roles == ('workspace', 'resident')
    assert rows[1].slot_roles is None


@pytest.mark.parametrize('descriptor,roles', [
    (None, ['resident', 'workspace']),
    ({'group_id': '', 'kind': 'state_slots'}, ['resident', 'workspace']),
    ({'group_id': 'linear', 'kind': 'unknown'}, ['resident', 'workspace']),
    ({'group_id': 'linear', 'kind': 'state_slots'}, ['resident']),
    ({'group_id': 'linear', 'kind': 'state_slots'}, ['resident', 'owned']),
    ({'group_id': 'linear', 'kind': 'state_slots'}, [True, 'workspace']),
])
def test_invalid_role_projection_is_rejected(descriptor, roles):
    payload = receipt()
    payload['components'][0].update(resource_group=descriptor, slot_roles=roles)
    with pytest.raises(ValueError):
        parse_component_placements(json.dumps(payload), pools=['full', 'state'], rank=2)


def test_read_access_is_explicit_and_independent_of_physical_slot_number():
    payload = receipt()
    payload['components'][0]['slot_access'] = ['write', 'read']
    payload['components'][1]['slot_access'] = ['read', 'write', 'write']
    rows = parse_component_placements(json.dumps(payload), pools=['full', 'state'], rank=2)
    assert rows[0].slot_access == ('write', 'read')
    assert rows[1].slot_access == ('read', 'write', 'write')


@pytest.mark.parametrize('access', [['read'], ['read', 'owned'], [True, 'write'], 'read'])
def test_invalid_native_access_projection_is_rejected(access):
    payload = receipt()
    payload['components'][0]['slot_access'] = access
    with pytest.raises(ValueError, match='slot access'):
        parse_component_placements(json.dumps(payload), pools=['full', 'state'], rank=2)
