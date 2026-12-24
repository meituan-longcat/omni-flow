"""Compiled graph values retain native ownership across SDK query boundaries."""
from test_python_roles import BLOCK_OLD, run_python


def test_native_group_views_survive_plan_release_and_bypass_dto_reflection():
    run_python(BLOCK_OLD + '''
import gc
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser, GroupKind
from omni_flow.control_flow.tests.runtime_diagnostics import DirectGroup
plan = GraphParser('benchmark/control_flow/graph.py').compile()
assert type(plan) is native().CompiledGraph
assert not hasattr(plan, '_native')
group = plan.group_plan('worker.interface.constant', 'input_0')
assert type(group) is native().GroupPlan
assert not hasattr(group, '__dataclass_fields__')
assert group.kind is GroupKind.DIRECT
assert plan.groups[(group.port.node_key, group.port.group_id)] == group
slots = group.slots
assert group.slot(slots[0].slot_id) == slots[0]
try:
    group.slot('missing')
except KeyError:
    pass
else:
    raise AssertionError('missing native slot did not raise')
try:
    group.port.node_key = 'changed'
except AttributeError:
    pass
else:
    raise AssertionError('native plan field is mutable')
del plan
gc.collect()
def unexpected(*args, **kwargs):
    raise AssertionError('compiled value crossed the serialized Python DTO boundary')
native().graph_collection = unexpected
import dataclasses
dataclasses.fields = unexpected
DirectGroup(group)
assert group.slot(slots[0].slot_id).required_fields == slots[0].required_fields
assert group.port.node_key == 'worker.interface.constant'
''')


def test_native_compiled_value_construction_preserves_big_counts_and_path_semantics():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow.sdk.graph import ActivationPort, FieldMapping, SlotPlan, RouteMatcher, JoinScope, GroupPlan, GroupKind
from omni_flow.control_flow.sdk.protocol import PathToken
anchor = 'root'
matcher = RouteMatcher(anchor, anchor, frozenset({anchor, 'sink'}))
path = (PathToken(anchor, 'a', 0, 'event'),)
assert matcher.occurrence_prefix(path) == path
assert matcher.occurrence_prefix(path)[0] is path[0]
assert matcher.locate_anchor(path) == 0
assert not matcher.matches(path, 'other')
slot = SlotPlan('slot', anchor, 'input_0', (FieldMapping('x', 'y'),), matcher)
assert slot.required_fields == frozenset({'y'})
port = ActivationPort('sink', 'input_0')
scope = JoinScope(port, ActivationPort(anchor, 'input_0'), frozenset({anchor}), {'slot': matcher})
assert scope.matcher_for('slot') == matcher
try:
    scope.matcher_for('missing')
except KeyError:
    pass
else:
    raise AssertionError('missing matcher did not raise')
big = 2 ** 130
plan = GroupPlan(port, GroupKind.PREFIX_JOIN, frozenset({'y'}), (slot,), scope,
                 {'y': big, 'mixed': (big, 'dynamic')})
assert plan.count_thresholds == {'y': big, 'mixed': (big, 'dynamic')}
assert plan.kind is GroupKind.PREFIX_JOIN
assert plan.slot('slot').route_matcher == matcher
assert plan.join_scope.matcher_for('slot') == matcher
''')
