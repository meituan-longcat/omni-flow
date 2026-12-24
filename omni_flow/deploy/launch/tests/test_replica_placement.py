"""Fractional accelerator quotas retain independent per-layer placement."""
import pytest
from omni_flow.deploy.launch.tests._loader import load_config_module

config = load_config_module()


def group(replicas, share, nodes=1, base_layer=0, cards=1):
    def role(name, **resource):
        return dict(name=name, resource=config.ResourceSpec(**resource).model_dump())
    return dict(name='placement-test', roles=[
        role('primary', accelerator=cards, replicas=nodes, layer=base_layer),
        role('worker', accelerator=share, layer=1, replicas=replicas, cpu=2)])


@pytest.mark.parametrize('replicas,share,nodes,expected', [
    (4, .25, 1, [[0], [0], [0], [0]]),
    (4, .5, 2, [[0], [1], [0], [1]]),
    (3, .5, 2, [[0], [1], [0]]),
    (2, 1, 2, [[0], [1]]),
    (10, .1, 1, [[0]] * 10),
])
def test_fractional_replica_placement(replicas, share, nodes, expected):
    layout = config._compute_group_layout(group(replicas, share, nodes))
    assert layout['num_nodes'] == nodes
    assert layout['role_slices']['worker'] == expected
    assert layout['role_local_ids']['worker'] == [[[0]]] * replicas
    assert layout['cpu_per_bundle'] == [expected.count([i]) * 2 for i in range(nodes)]


def test_fractional_lowest_layer_uses_whole_layer_for_physical_capacity():
    layout = config._compute_group_layout(group(4, .25, base_layer=2))
    assert layout['acc_total'] == 1
    assert layout['role_local_ids']['primary'] == [[[0]]]
    assert layout['role_local_ids']['worker'] == [[[0]]] * 4
    assert layout['role_layers']['primary'] != layout['role_layers']['worker']


def test_fractional_replicas_fill_next_card_without_overbooking():
    layout = config._compute_group_layout(group(5, .25, cards=2))
    assert layout['role_local_ids']['worker'] == [[[0]]] * 4 + [[[1]]]


@pytest.mark.parametrize('replicas,share', [(5, .25), (3, .5), (11, .1), (2, 1)])
def test_excess_capacity_is_rejected(replicas, share):
    with pytest.raises(ValueError, match='超出 PG 容量|已无足够连续空闲'):
        config._compute_group_layout(group(replicas, share))


def test_fractional_and_integral_roles_do_not_overlap_in_one_layer():
    value = group(1, .25, cards=2)
    value['roles'].append(dict(name='other', resource=config.ResourceSpec(
        accelerator=1, layer=1).model_dump()))
    layout = config._compute_group_layout(value)
    assert layout['role_local_ids']['worker'] == [[[0]]]
    assert layout['role_local_ids']['other'] == [[[1]]]


@pytest.mark.parametrize('resource', [
    dict(accelerator=.25, layer=0),
    dict(accelerator=.5, nodes=2, layer=1),
    dict(accelerator=1.5, layer=1),
])
def test_invalid_fractional_scope(resource):
    with pytest.raises(ValueError):
        config.ResourceSpec(**resource)
