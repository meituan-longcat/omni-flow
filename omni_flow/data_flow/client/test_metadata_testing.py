import base64
import json
import pytest
from omni_flow.data_flow.client.metadata_testing import decode_identity, resource_identity


def encode(value):
    return base64.urlsafe_b64encode(json.dumps(value, ensure_ascii=False).encode()).decode().rstrip('=')


def test_identity_preserves_fields_and_rejects_noncanonical_spelling():
    value = ['雪:*?{}', 2**64 - 1, {'pool': 'host', 'epoch': 2**64 - 1}]
    fragment = encode(value)
    assert decode_identity(fragment) == value
    with pytest.raises(ValueError):
        decode_identity(fragment + '=')


def test_resource_scope_types_and_namespace_are_explicit():
    namespace = base64.urlsafe_b64encode('name:*雪'.encode()).decode().rstrip('=')
    fields = ['parameter', 'revision', 'schema:雪']
    resource = encode(fields)
    for key in [f'dfv2:{{r:{namespace}:{resource}}}:config',
                f'dfv2:{{d:{namespace}:ZG9tYWlu}}:resource:{resource}:page:{encode(["k", "0"])}']:
        assert resource_identity(key) == ('name:*雪', tuple(fields))
    with pytest.raises(ValueError):
        resource_identity('dfv2:{00}:config')
