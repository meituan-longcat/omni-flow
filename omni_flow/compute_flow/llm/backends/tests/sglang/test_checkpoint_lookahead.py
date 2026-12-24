"""Checkpoint dependency declarations preserve successor content evidence."""
import json
from types import SimpleNamespace as NS

import pytest

from omni_flow.compute_flow.llm.backends.sglang.state_checkpoint import checkpoint_output_plan
from omni_flow.data_flow.client.checkpoints import register_storage, queue_capture


def declaration(lookahead=1):
    return checkpoint_output_plan([dict(participant=3, state_checkpoint_fields={
        'target': dict(dtype='f32', shape=[2]),
        'auxiliary.0.state': dict(dtype='f32', shape=[3])},
        state_checkpoint_field_lookahead={'auxiliary.0.state': lookahead})], [3])


def test_registration_preserves_per_field_dependency_and_zero_wire_compatibility():
    seen = []
    manager = NS(parameter_name=lambda _: 'p', revision='r', config={},
        _parameter_tiers=lambda _: [], begin_request=lambda _: 1, finish_request=lambda _: None,
        _native_client=NS(register_checkpoint_storage=lambda request, schema: seen.append(json.loads(schema)) or '{}'))
    register_storage(manager, declaration(), pages=4)
    target, auxiliary = seen[0]['fields']
    assert 'lookahead' not in target
    assert auxiliary['lookahead'] == 1
    assert auxiliary['key'] == dict(field='auxiliary.0.state', rank=0)


@pytest.mark.parametrize('lookahead', [-1, True, 1_048_577])
def test_invalid_dependency_is_rejected_before_registration(lookahead):
    with pytest.raises(ValueError, match='lookahead'):
        declaration(lookahead)


@pytest.mark.parametrize('lookahead', [0, 1, 2])
def test_capture_keeps_required_successor_evidence(lookahead):
    seen = []
    provider = NS(_native_publications=NS(publish_checkpoint=lambda *args: seen.append(args) or 'future'),
                  _track_future=lambda *args: None)
    manager = NS(sequence_provider=provider, _native_client=None, _resource_request=lambda *args: 1)
    storage = dict(parameter='p', chain='c', fields=[dict(lookahead=0), dict(lookahead=lookahead)])
    queue_capture(manager, 'r', 's', storage, [], end=2, stride=2, hash_ids=[11, 12, 13, 14, 15])
    publication = json.loads(seen[0][5])
    assert publication['accepted_end'] == 2
    assert publication['hash_ids'] == [str(value) for value in [11, 12, 13, 14][:2 + lookahead]]
