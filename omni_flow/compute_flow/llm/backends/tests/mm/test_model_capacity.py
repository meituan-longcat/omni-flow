"""Registered capacity queries must preserve independent resource units."""
import json
from types import SimpleNamespace
import pytest
from omni_flow.data_flow.client.model_resources import ModelPoolResources


def component(kind, pages, size=1, reserved=1):
    return dict(slots=pages + reserved, resource_group=dict(kind=kind),
                layout=dict(tensor=dict(page_size=size, dummy_prefix_rows=reserved * size)))


def manager(*rows):
    # This test owns only capacity projection; native registration/discovery is
    # covered by the real model-pool fixture. Supply the current query boundary.
    result = dict(models=[dict(components=list(rows))])
    def query(payload):
        assert json.loads(payload) == dict(method='describe_model_registrations', parameter='model:kv_cache', revision='r')
        return json.dumps(result)
    return SimpleNamespace(_native_client=SimpleNamespace(call_json=query), revision='r',
        parameter_name=lambda name: 'model:' + name,
        _discovered_model=lambda name, result, visible_only: result['models'])


def count(owner, **kwargs):
    return ModelPoolResources.model_page_count(owner, 'kv_cache', **kwargs)


def test_mixed_domains_keep_independent_units_and_reserved_prefixes():
    owner = manager(component('token_pages', 2048, 64), component('token_pages', 2048, 64),
                    component('state_slots', 16), component('window_pages', 32, 8, 2))
    assert count(owner, resource_kind='token_pages') == 2048
    assert count(owner, resource_kind='token_pages', include_reserved=True) == 2049
    assert count(owner, resource_kind='state_slots') == 16
    assert count(owner, resource_kind='window_pages', include_reserved=True) == 34
    with pytest.raises(RuntimeError, match='aligned page capacity'):
        count(owner)


@pytest.mark.parametrize('rows,kind', [
    ([component('state_slots', 16)], 'token_pages'),
    ([component('token_pages', 3), component('token_pages', 4)], 'token_pages'),
    ([component('token_pages', 0)], 'token_pages'),
])
def test_missing_or_inconsistent_selected_domain_is_rejected(rows, kind):
    with pytest.raises(RuntimeError, match='aligned page capacity'):
        count(manager(*rows), resource_kind=kind)


def test_unspecified_dense_query_retains_existing_contract():
    assert count(manager(component('token_pages', 7), component('token_pages', 7))) == 7
    for invalid in ('', True, 1):
        with pytest.raises(ValueError):
            count(manager(component('token_pages', 7)), resource_kind=invalid)


def test_missing_resource_group_is_not_given_legacy_token_semantics():
    first, second = component('token_pages', 9), component('token_pages', 9)
    first.pop('resource_group')
    second['resource_group'] = None
    with pytest.raises(KeyError, match='resource_group'):
        count(manager(first, second), resource_kind='token_pages')
