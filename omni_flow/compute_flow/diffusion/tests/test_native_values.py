"""Opaque artifact indexes retain values without executing their lifecycle."""
import gc
import weakref
from omni_flow.compute_flow.diffusion.runtime.native_values import NativeValueMap


def test_replacement_finalizer_reenters_after_original_index_unlocks():
    values = NativeValueMap()
    observed = []
    class Payload:
        def __del__(self):
            observed.append(values['artifact'])
            values['reentered'] = 'visible'
    values['artifact'] = Payload()
    values['artifact'] = 'replacement'
    assert observed == ['replacement']
    assert dict(values) == {'artifact': 'replacement', 'reentered': 'visible'}
    assert list(values) == ['artifact', 'reentered']
    values.clear()
    assert not values
    values['next'] = 7
    assert values.pop('next') == 7


def test_value_owner_cycles_remain_visible_to_python_gc():
    values = NativeValueMap()
    class Payload:
        pass
    payload = Payload()
    payload.owner = values
    reference = weakref.ref(payload)
    values['cycle'] = payload
    del values, payload
    gc.collect()
    assert reference() is None


def test_batch_discard_finishes_index_update_before_reentrant_finalizers():
    values = NativeValueMap()
    observed = []
    class Payload:
        def __del__(self):
            observed.append(tuple(values))
            values['reentered'] = 'retained'
    values['first'] = Payload()
    values['second'] = 'removed'
    values['kept'] = 1
    assert values.discard_many(['missing', 'first', 'second', 'first']) == 2
    assert observed == [('kept',)]
    assert dict(values) == {'kept': 1, 'reentered': 'retained'}


def test_atomic_handoff_rejects_conflicts_before_removing_original_values():
    import pytest
    from omni_flow_data_flow_v2_native import NativeOwnedValuesError
    values = NativeValueMap()
    values['input'] = object()
    values['output'] = object()
    original = dict(values)
    with pytest.raises(NativeOwnedValuesError, match='already registered'):
        values.update_atomic([('new', 1), ('output', 2)], remove=['input'], replace=False)
    assert dict(values) == original
    with pytest.raises(NativeOwnedValuesError, match='duplicate'):
        values.update_atomic([('new', 1), ('new', 2)], remove=['input'])
    assert dict(values) == original


def test_atomic_handoff_finalizer_observes_complete_output_set():
    values = NativeValueMap()
    seen = []
    class Payload:
        def __del__(self):
            seen.append(dict(values))
            values['reentered'] = True
    values['old'] = Payload()
    values.update_atomic([('left', 1), ('right', 2)], remove=['old'], replace=False)
    assert seen == [{'left': 1, 'right': 2}]
    assert dict(values) == {'left': 1, 'right': 2, 'reentered': True}


def test_native_parameter_lookup_returns_independent_containers_and_keeps_integer_precision():
    import pytest
    import omni_flow_data_flow_v2_native as native
    from ..identity import FrozenParams
    owner = native.NativeExecutionState()
    params = FrozenParams({'nested': {'rows': [1 << 100, {'key': 'value'}]}, 'null': None})
    observed = owner.lookup_parameter(params, 'nested.rows')
    assert observed == [1 << 100, {'key': 'value'}]
    observed[1]['key'] = 'changed'
    observed.append('new')
    assert owner.lookup_parameter(params, 'nested.rows') == [1 << 100, {'key': 'value'}]
    assert owner.lookup_parameter(params, 'null') is None
    with pytest.raises(native.NativeExecutionStateError, match='not bound'):
        owner.lookup_parameter(params, 'nested.rows.0')


def test_native_conditional_selection_keeps_order_presence_and_value_semantics():
    import pytest
    import omni_flow_data_flow_v2_native as native
    from ..identity import FrozenParams
    owner = native.NativeExecutionState()
    params = FrozenParams({'null': None, 'enabled': 1, 'tags': ['a', 'b'], 'capability': 'SUPPORTED'})
    cases = [('missing', 'present', FrozenParams()),
             ('null', 'present', FrozenParams()),
             ('also_missing', 'equals', FrozenParams({'value': 1}))]
    assert owner.select_case(params, cases) == 1  # Never evaluate later missing fields.
    assert owner.select_case(params, [('enabled', 'equals', FrozenParams({'value': True}))]) == 0
    assert owner.select_case(params, [('tags', 'in', FrozenParams({'values': [['a', 'b']]}))]) == 0
    assert owner.select_case(params, [('capability', 'capability_supported', FrozenParams())]) == 0
    assert owner.select_case(params, [('missing', 'present', FrozenParams())]) is None
    with pytest.raises(native.NativeExecutionStateError, match='not bound'):
        owner.select_case(params, [('missing', 'equals', FrozenParams({'value': 1}))])
    with pytest.raises(native.NativeExecutionStateError, match='values sequence'):
        owner.select_case(params, [('tags', 'in', FrozenParams({'values': 'ab'}))])
    with pytest.raises(TypeError, match='unhashable'):
        owner.select_case(params, [('tags', 'capability_supported', FrozenParams())])


def test_native_parameter_projection_preserves_data_access_failure():
    import pytest
    import omni_flow_data_flow_v2_native as native
    class BrokenData:
        @property
        def _items(self):
            raise RuntimeError('original parameter data failure')
    with pytest.raises(RuntimeError, match='original parameter data failure'):
        native.NativeExecutionState().lookup_parameter(BrokenData(), 'field')


def test_native_dynamic_handoff_rejects_cursor_reentry_from_data_projection():
    import pytest
    from types import SimpleNamespace
    import omni_flow_data_flow_v2_native as native
    from ..identity import FrozenParams
    from ..artifacts import ArtifactSpec, ArtifactKind
    from ..runtime.state import ArtifactValue
    cursor = native.NativeProgramCursor([('root', 'enter', 0, 0, 0, None)], 'running', 0)
    traversal = native.NativeProgramTraversal([
        ('root', 'map', ['leaf'], 4), ('leaf', 'operation', [], None)], {'leaf': ['output']})
    values, state = native.NativeOwnedValues(), native.NativeExecutionState()
    source = ArtifactSpec('source', ArtifactKind.TENSOR, (1,), 'float32')
    item = ArtifactSpec('item', ArtifactKind.TENSOR, (1,), 'float32')
    values['source'] = ArtifactValue(source, (7,))
    leaf = SimpleNamespace(kind=SimpleNamespace(value='operation'), node_id='leaf')
    root = SimpleNamespace(source_artifact='source', outputs=(), body=leaf, item_artifact=item)
    observed = []
    class Projection(ArtifactValue):
        def __post_init__(self):
            super().__post_init__()
            with pytest.raises(native.NativeCursorError, match='original dynamic boundary'):
                cursor.push('leaf')
            observed.append(self.value)
    class FailedProjection(ArtifactValue):
        def __post_init__(self):
            raise RuntimeError('original DTO projection failure')
    with pytest.raises(RuntimeError, match='original DTO projection failure'):
        traversal.advance_execution(cursor, state, values, FrozenParams(),
            {'root': root, 'leaf': leaf}, FailedProjection, FrozenParams)
    assert 'item' not in values and values['source'].value == (7,)
    assert cursor.frames == [('root', 'prepare', 0, 0, 1, None)]
    assert traversal.advance_execution(cursor, state, values, FrozenParams(),
        {'root': root, 'leaf': leaf}, Projection, FrozenParams) == 'leaf'
    assert observed == [7] and values['item'].value == 7
    assert cursor.frames == [('root', 'collect', 0, 0, 1, None)]
    # The guard belongs to this invocation, and permits later ordinary progress.
    cursor.push('leaf')
    assert cursor.pop()[0] == 'leaf'


def test_orchestrated_request_replacement_drops_outside_owner_lock_and_collects_cycles():
    from ..runtime.orchestrator import OrchestratedRequest
    request = OrchestratedRequest(None, None, None, None)
    observed = []

    class Reenter:
        def __del__(self):
            observed.append(request.queued_leaf_plan)
            request.output_sequence = 7

    request.queued_leaf_plan = Reenter()
    request.queued_leaf_plan = "replacement"
    assert observed == ["replacement"]
    assert request.output_sequence == 7
    assert not request.admitted

    class Payload:
        pass

    payload = Payload()
    payload.request = request
    reference = weakref.ref(payload)
    request.pending_local_invocation = payload
    del payload, request
    gc.collect()
    assert reference() is None
