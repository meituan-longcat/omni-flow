"""A topology label cannot qualify a differently configured model deployment."""
from copy import deepcopy

import pytest

from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import (
    configured_topology, parse_args, run_preflight, topology,
)


def configs():
    app = {
        'llm': {'backend_params': {'tensor_parallel_size': 2}},
        'llm_prefill': {'__extends__': 'llm', 'backend_params': {'tensor_parallel_size': 1}},
    }
    resources = {'resources': {'resource_groups': [{'roles': [
        {'name': 'llm', 'resource': {'replicas': 1, 'accelerator': 2}},
        {'name': 'llm_prefill', 'resource': {'replicas': 1, 'accelerator': 1}},
    ]}]}}
    return app, resources


def test_inherited_and_environment_dimensions_match(monkeypatch):
    app, resources = configs()
    monkeypatch.setenv('TEST_PREFILL_TP', '1')
    app['llm_prefill']['backend_params']['tensor_parallel_size'] = '${TEST_PREFILL_TP}'
    before = deepcopy(app)
    result = configured_topology(topology('ptp1dtp2'), app, resources)
    assert all(row['actual'] == row['expected'] for row in result.values())
    assert app == before


def test_fixed_tp2_fixture_does_not_qualify_tp1_label():
    app, resources = configs()
    del app['llm_prefill']['backend_params']
    resources['resources']['resource_groups'][0]['roles'][1]['resource']['accelerator'] = 2
    result = configured_topology(topology('ptp1dtp2'), app, resources)
    assert result['prefill']['actual']['tp'] == 2
    assert result['prefill']['actual'] != result['prefill']['expected']


def test_cross_host_placement_expands_variables_and_requires_hard_spread(monkeypatch):
    app, resources = configs()
    app['llm']['backend_params']['attn_dp_size'] = 2
    app['llm']['backend_params']['nnodes'] = 2
    app['llm_prefill']['backend_params']['attn_dp_size'] = 1
    app['llm_prefill']['backend_params']['nnodes'] = 1
    decode, prefill = resources['resources']['resource_groups'][0]['roles']
    decode['resource']['nodes'] = 2
    prefill['resource']['replicas'] = 2
    groups = [dict(roles=[role], placement_strategy='${TEST_PLACEMENT}',
                   label_selector={'omni_flow.role': '${TEST_SELECTOR}'}) for role in (decode, prefill)]
    resources['resources']['resource_groups'] = groups
    monkeypatch.setenv('TEST_PLACEMENT', 'STRICT_SPREAD')
    monkeypatch.setenv('TEST_SELECTOR', 'in(prefill,decode)')
    layout = topology('p2dpa2_x2')
    result = configured_topology(layout, app, resources)
    assert all(row['actual'] == row['expected'] for row in result.values())
    groups[0]['placement_strategy'] = 'SPREAD'
    result = configured_topology(layout, app, resources)
    assert result['decode']['actual'] != result['decode']['expected']


@pytest.mark.parametrize('value', [True, 0, 1.5, '1.5', '${MISSING_PD_TP}'])
def test_invalid_or_unresolved_dimensions_fail(value, monkeypatch):
    monkeypatch.delenv('MISSING_PD_TP', raising=False)
    app, resources = configs()
    app['llm']['backend_params']['tensor_parallel_size'] = value
    with pytest.raises((ValueError, KeyError)):
        configured_topology(topology('ptp1dtp2'), app, resources)


def test_resource_allocation_and_pipeline_axes_are_checked():
    app, resources = configs()
    app['llm_prefill']['backend_params'].update(pp_size=2, attn_dp_size=2, attn_cp_size=2)
    result = configured_topology(topology('ptp1dtp2'), app, resources)
    assert result['prefill']['actual']['pp'] == 2
    assert result['prefill']['actual']['attention_dp'] == 2
    assert result['prefill']['actual']['cp'] == 2
    resources['resources']['resource_groups'][0]['roles'][0]['resource']['accelerator'] = 1
    result = configured_topology(topology('ptp1dtp2'), app, resources)
    assert result['decode']['actual']['accelerators_per_replica'] != result['decode']['expected']['accelerators_per_replica']


def test_missing_or_duplicate_resource_roles_fail():
    app, resources = configs()
    roles = resources['resources']['resource_groups'][0]['roles']
    roles.append(deepcopy(roles[0]))
    with pytest.raises(ValueError, match='expected one PD resource role'):
        configured_topology(topology('ptp1dtp2'), app, resources)


def test_mismatch_fails_before_any_remote_probe(tmp_path, monkeypatch):
    import yaml
    from omni_flow.examples.deepseek_v2_llm_only import pd_preflight
    app, resources = configs()
    app['llm_prefill']['backend_params']['tensor_parallel_size'] = 2
    app_path, resource_path = tmp_path / 'app.yaml', tmp_path / 'resource.yaml'
    app_path.write_text(yaml.safe_dump(app))
    resource_path.write_text(yaml.safe_dump(resources))
    def no_ssh(*args, **kwargs):
        pytest.fail('mismatched config must fail before SSH or MR allocation')
    monkeypatch.setattr(pd_preflight, '_ssh', no_ssh)
    args = parse_args(['--topology', 'ptp1dtp2', '--app-config', str(app_path),
                       '--resource', str(resource_path), '--prefill-mc-gid-index', '7',
                       '--decode-mc-gid-index', '7'])
    result = run_preflight(args)
    assert not result['success']
    assert result['checks'][-1]['name'] == 'configured_topology'
    assert not result['checks'][-1]['ok']
