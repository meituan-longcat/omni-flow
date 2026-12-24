"""Standalone native reducer SDK surfaces preserve opaque contribution values."""
from test_python_roles import BLOCK_OLD, run_python
from pathlib import Path
import ast
import pytest

MODEL_BOOT = '''
from omni_flow.control_flow import native
NODE = 'worker.interface.work'
def source_graph(value):
    return {'interface_nodes': {NODE: {
        'role': 'worker', 'interface_name': 'work',
        'inputs_or': [[{'source': 'Placeholder(name="seed")', 'local_name': 'seed'}]],
        'config': {'value': value},
    }}}
def compiled_value(value):
    return native().CompiledGraph(source_graph(value)).query('config_for', NODE)['value']
'''


def test_graph_model_builtin_values_and_numeric_keys_preserve_native_compiler_results():
    run_python(BLOCK_OLD + MODEL_BOOT + '''
import pytest
class IntegerKey(int):
    def __str__(self): raise AssertionError('graph keys use int.__repr__')
    def __repr__(self): raise AssertionError('graph keys use int.__repr__')
class FloatKey(float):
    def __str__(self): raise AssertionError('graph keys use float.__repr__')
    def __repr__(self): raise AssertionError('graph keys use float.__repr__')
shared = [17]
value = {
    'scalars': [None, True, False, 'text', 17, -31, 2**80, -2**80, 0.25],
    'containers': ({'nested': [1, 2]}, (3, 4), {7, 5}, frozenset({11, 9})),
    'keys': {IntegerKey(3): 'integer', FloatKey(1.25): 'float',
             2**80: 'large', True: 'bool', None: 'none'},
    'left': shared, 'right': shared,
}
assert compiled_value(value) == {
    'scalars': [None, True, False, 'text', 17, -31, 2**80, -2**80, 0.25],
    'containers': [{'nested': [1, 2]}, [3, 4], [5, 7], [9, 11]],
    'keys': {'3': 'integer', '1.25': 'float', str(2**80): 'large',
             'true': 'bool', 'null': 'none'},
    'left': [17], 'right': [17],
}
assert value['left'] is value['right'] is shared
graph = source_graph({'generation': 1})
first = native().CompiledGraph(graph)
graph['interface_nodes'][NODE]['config']['value']['generation'] = 2
second = native().CompiledGraph(graph)
assert first.query('config_for', NODE)['value'] == {'generation': 1}
assert second.query('config_for', NODE)['value'] == {'generation': 2}
for key in (float('nan'), float('inf'), -float('inf')):
    with pytest.raises(ValueError, match='Out of range float values are not JSON compliant'):
        compiled_value({key: 'invalid graph key'})
''')


def test_graph_model_subclasses_keep_property_priority_and_caller_thread_errors():
    run_python(BLOCK_OLD + MODEL_BOOT + '''
from dataclasses import dataclass
import threading
caller = threading.get_ident()
seen = []
class ProjectedInt(int):
    @property
    def structured_graph(self):
        seen.append(('structured', threading.get_ident()))
        return {'selected': 'integer property'}
    @property
    def __dataclass_fields__(self):
        seen.append(('dataclass', threading.get_ident()))
        raise AttributeError('__dataclass_fields__')
assert compiled_value(ProjectedInt(17)) == {'selected': 'integer property'}
assert seen == [('structured', caller), ('dataclass', caller), ('structured', caller)]
class ProjectedDict(dict):
    @property
    def structured_graph(self): return {'selected': 'dictionary property'}
    def items(self): raise AssertionError('structured_graph takes precedence over items')
assert compiled_value(ProjectedDict(hidden=1)) == {'selected': 'dictionary property'}
@dataclass
class DeclaredList(list):
    value: int = 23
    def __iter__(self): raise AssertionError('dataclass fields take precedence over iteration')
assert compiled_value(DeclaredList()) == {'value': 23}
class ListView(list):
    def __iter__(self): return iter([7, 8])
class TupleView(tuple):
    def __iter__(self): return iter([9, 10])
class SetView(set):
    def __iter__(self): return iter([3, 1])
class DictView(dict):
    def items(self): return [('list', ListView([0])), ['tuple', TupleView((0,))]]
assert compiled_value(DictView(hidden=1)) == {'list': [7, 8], 'tuple': [9, 10]}
assert compiled_value(SetView({0})) == [1, 3]
failure = ValueError('actual SDK property failed')
class Failing:
    @property
    def structured_graph(self):
        assert threading.get_ident() == caller
        raise failure
try: compiled_value(Failing())
except ValueError as error: assert error is failure
else: raise AssertionError('property error identity was lost')
''')


def test_graph_model_nested_properties_keep_dynamic_iteration_and_cycle_guards():
    run_python(BLOCK_OLD + MODEL_BOOT + '''
import pytest
class Touch:
    def __init__(self, callback): self.callback = callback; self.called = False
    @property
    def structured_graph(self):
        if not self.called:
            self.called = True
            self.callback()
        return {'value': 7}
values = []
values.append(Touch(lambda: values.append(9)))
assert compiled_value(values) == [{'value': 7}, 9]
values = [None, 2, 3]
values[0] = Touch(lambda: values.pop(1))
assert compiled_value(values) == [{'value': 7}, 3]
mapping = {'first': None, 'second': 2}
mapping['first'] = Touch(lambda: mapping.update(added=3))
with pytest.raises(RuntimeError, match='dictionary changed size during iteration'):
    compiled_value(mapping)
cyclic = []
cyclic.append(cyclic)
with pytest.raises(RecursionError, match='cyclic SDK model'): compiled_value(cyclic)
cyclic = {}
cyclic['self'] = cyclic
with pytest.raises(RecursionError, match='cyclic SDK model'): compiled_value(cyclic)
assert compiled_value({'after_errors': (1, 2)}) == {'after_errors': [1, 2]}
''')

BOOT = '''
from omni_flow.control_flow.sdk.graph import compile_graph, GroupKind
from omni_flow.control_flow.sdk.graph import StructuredGraph as Graph, GraphCallNode, InterfaceNode, Dependency
from omni_flow.control_flow.sdk.protocol import *
from omni_flow.control_flow.tests.runtime_diagnostics import ABCBucket, DirectGroup
from omni_flow.control_flow.tests.runtime_diagnostics import ContributionStore
root='entry.graph_call.start';target='worker.interface.target'
start=GraphCallNode(role='entry',call_name='start',inputs_or=[[Dependency(source='Placeholder(name="request")',local_name='Placeholder(name="request")')]])
def graph(abc=None):
    node=InterfaceNode(role='worker',interface_name='target',inputs_or=[[Dependency(source=root,source_output='x',local_name='x')]],activate_by_count=abc or {})
    return compile_graph(Graph(roles=['entry','worker'],interface_nodes={target:node},graph_call_nodes={root:start},all_nodes=[start,node]))
def incoming(plan,payload,ordinal=0):
    group=plan.group_plan(target,'__abc__' if plan.is_abc_merge_node(target) else 'input_0');slot=group.slots[0].slot_id
    identity=make_event_id('activation',root,ordinal)
    return DataEvent(request=RequestKey('session','g'),activation_id='activation',source_node=root,
        target_node=target,event_id=identity,delivery_id=make_delivery_id(identity,'route',target,group.port.group_id,slot),
        route_id='route',group_id=group.port.group_id,slot_id=slot,order_lane_id='lane',predecessor_delivery_id=None,order_event_id=None,payload=payload,
        path=(PathToken(root,"activation",ordinal,identity),))
'''

def test_standalone_contribution_store_orders_merges_duplicates_and_keeps_opaque_identity():
    run_python(BLOCK_OLD+BOOT+'''
plan=graph();opaque=object();first=incoming(plan,{'x':opaque});second=incoming(plan,{'x':[opaque]},1)
store=ContributionStore();a=store.append('slot',first,first.payload);b=store.append('slot',second,second.payload)
assert store.append('slot',first,{'different':1}) is None
assert len(store)==2 and store.fields()=={'x'}
assert store.records()[0].event.payload['x'] is opaque
assert store.merged()['x']==[opaque,[opaque]]
assert store.merged([b,a,b])['x']==[opaque,[opaque],[opaque]]
store.clear();assert len(store)==0
record=store.append('slot',first,first.payload);assert record.arrival_index==2
''')


def test_contribution_clear_releases_arena_without_invalidating_returned_records():
    run_python(BLOCK_OLD + BOOT + '''
import gc, weakref
gc.disable()
class Opaque: pass
plan=graph(); old=Opaque(); old_ref=weakref.ref(old)
event=incoming(plan,{'x':old});store=ContributionStore()
record=store.append('slot',event,event.payload)
store.clear()
del event,old
assert record.fields['x'] is old_ref()
assert record.event.payload['x'] is old_ref()
replacement=Opaque(); replacement_ref=weakref.ref(replacement)
event=incoming(plan,{'x':replacement})
current=store.append('slot',event,event.payload)
assert current.arrival_index==1
assert store.records()[0].fields['x'] is replacement
assert store.merged([record,current])['x']==[old_ref(),replacement]
store.clear()
del record,current,event,replacement
assert old_ref() is replacement_ref() is None
assert store._boundary._arena.retained_request_count==0
''')

def test_standalone_direct_and_abc_buckets_use_native_decisions_and_preserve_values():
    run_python(BLOCK_OLD+BOOT+'''
opaque=object();plan=graph();direct=DirectGroup(plan.group_plan(target,'input_0'))
action=direct.accept(incoming(plan,{'x':opaque}));assert action.payload['x'] is opaque
assert direct.accept(incoming(plan,{})).reason=='one direct frame did not cover the complete input group'
plan=graph({'x':2});group=plan.group_plan(target,'__abc__')
bucket=ABCBucket(RequestKey('session','g'),group,{'x':2},{},{'x':2})
assert bucket.accept(incoming(plan,{'x':opaque}),0) is None
assert bucket.thresholds=={'x':2} and len(bucket.entries)==1
second=object();action=bucket.accept(incoming(plan,{'x':second},1),1)
assert action.payload[0]['x'][0] is opaque and action.payload[0]['x'][1] is second
assert bucket.fired and len(bucket.selected['x'])==2
assert bucket.try_fire() is None
''')


def test_direct_group_consumes_native_plan_without_python_projection():
    run_python(BLOCK_OLD + BOOT + '''
import threading
plan = graph()
group = plan.group_plan(target, 'input_0')
caller = threading.get_ident()
seen = []
class ProjectedPlan(dict):
    @property
    def structured_graph(self):
        seen.append(threading.get_ident())
        return group
    def items(self): raise AssertionError('SDK projection must precede dictionary fields')
try:
    DirectGroup(ProjectedPlan(hidden='ignored'))
except TypeError:
    pass
else:
    raise AssertionError('reducer accepted a non-native plan')
direct = DirectGroup(group)
opaque = object()
action = direct.accept(incoming(plan, {'x': opaque}))
assert action.payload['x'] is opaque
assert seen == [], 'native reducer called Python plan projection'
''')


def test_standalone_direct_group_does_not_retain_decoded_or_skipped_payloads():
    run_python(BLOCK_OLD + BOOT + '''
import gc,weakref
gc.disable()
class Opaque:pass
plan=graph();direct=DirectGroup(plan.group_plan(target,'input_0'))
value=Opaque();reference=weakref.ref(value)
event=incoming(plan,{'x':value});action=direct.accept(event)
del value,event
assert action.payload['x'] is reference()
del action
assert reference() is None,'stateless DirectGroup retained a prior frame'
value=Opaque();reference=weakref.ref(value)
event=incoming(plan,{'unused':value})
skipped=direct.accept(event)
assert skipped.reason=='one direct frame did not cover the complete input group'
del value,event,skipped
assert reference() is None,'stateless DirectGroup retained skipped fields'
''')


def test_standalone_abc_discard_releases_request_values_and_keeps_returned_action_identity():
    run_python(BLOCK_OLD + BOOT + '''
import gc,weakref
from omni_flow.control_flow.tests.runtime_diagnostics import ABCBucketRegistry
gc.disable()
class Opaque:pass
plan=graph({'x':2});registry=ABCBucketRegistry();request=RequestKey('session','g')
old=Opaque();old_ref=weakref.ref(old)
first=incoming(plan,{'x':old})
assert registry.accept(plan.group_plan(target,'__abc__'),first) is None
registry.discard_request(request)
del old,first
assert old_ref() is None and registry._boundary._arena.retained_request_count==0
a,b=Opaque(),Opaque();a_ref,b_ref=weakref.ref(a),weakref.ref(b)
first,second=incoming(plan,{'x':a}),incoming(plan,{'x':b},1)
assert registry.accept(plan.group_plan(target,'__abc__'),first) is None
action=registry.accept(plan.group_plan(target,'__abc__'),second)
registry.discard_request(request)
del a,b,first,second
assert action.payload[0]['x']==[a_ref(),b_ref()]
assert registry._boundary._arena.retained_request_count==0
del action
assert a_ref() is b_ref() is None
''')


def test_standalone_prefix_discard_keeps_external_store_and_releases_old_generation_without_gc():
    source=(Path(__file__).resolve().parents[2]/'control_flow/tests/fixtures/reference_cases/test_runtime_groups.py').read_text()
    names={'dep','external','gc','interface','graph','n','token','event'}
    helpers='\n'.join(ast.get_source_segment(source,item) for item in ast.parse(source).body
                      if isinstance(item,ast.FunctionDef) and item.name in names)
    run_python(BLOCK_OLD+'''
import dataclasses,weakref,gc as collector
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import StructuredGraph as Graph, GraphCallNode, InterfaceNode, Dependency, LoadBalanceInfo
from omni_flow.control_flow.sdk.protocol import *
from omni_flow.control_flow.tests.runtime_diagnostics import PrefixBucketRegistry
ROOT='entry.graph_call.start';REQUEST=RequestKey('session','gc')
'''+helpers+'''
collector.disable()
class Opaque:pass
plan=compile_graph(graph(gc(),interface('left',[dep(ROOT,'request','request')]),interface('right',[dep(ROOT,'request','request')]),interface('join',[dep(n('left'),'x','x'),dep(n('right'),'y','y')])))
group=plan.group_plan(n('join'),'input_0');slots={slot.source_node:slot.slot_id for slot in group.slots}
root=token(ROOT,'root',0);registry=PrefixBucketRegistry()
old,unrelated=Opaque(),Opaque();old_ref,unrelated_ref=weakref.ref(old),weakref.ref(unrelated)
first=event(source=n('left'),target=n('join'),group='input_0',slot=slots[n('left')],payload={'x':old},path_prefix=(root,),activation='left')
registry._boundary.encode(REQUEST,{'unrelated':unrelated})
bucket=registry.accept(group,first);old_key=bucket.key;store=bucket.store
registry.discard_request(REQUEST)
del old,unrelated,first,bucket
assert unrelated_ref() is None,'retired view retained unrelated request values'
assert registry._boundary._arena.retained_request_count==0
assert len(store)==1 and store.records()[0].fields['x'] is old_ref()
replacement=Opaque();replacement_ref=weakref.ref(replacement)
second=event(source=n('left'),target=n('join'),group='input_0',slot=slots[n('left')],payload={'x':replacement},path_prefix=(root,),activation='left')
current=registry.accept(group,second);assert current.key==old_key
registry.discard_request(REQUEST)
del replacement,second
assert current.store.records()[0].fields['x'] is replacement_ref()
assert store.merged()['x'] is old_ref()
del current,store
assert old_ref() is replacement_ref() is None,'SDK bucket/store cycle required cyclic GC'
assert registry._boundary._arena.retained_request_count==0
''')


@pytest.mark.parametrize('retirement', ('complete', 'fence', 'discard'))
def test_node_retirement_preserves_held_bucket_history_and_only_referenced_opaque_values(retirement):
    source=(Path(__file__).resolve().parents[2]/'control_flow/tests/fixtures/reference_cases/test_runtime_groups.py').read_text()
    names={'dep','external','gc','interface','graph','n','token','event'}
    helpers='\n'.join(ast.get_source_segment(source,item) for item in ast.parse(source).body
                      if isinstance(item,ast.FunctionDef) and item.name in names)
    run_python(BLOCK_OLD+'''
import asyncio,dataclasses,weakref,gc as collector
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import StructuredGraph as Graph, GraphCallNode, InterfaceNode, Dependency, LoadBalanceInfo
from omni_flow.control_flow.sdk.protocol import *
from omni_flow.control_flow.tests.runtime_diagnostics import NodeRuntime
from omni_flow.control_flow.tests.runtime_diagnostics import BucketState
ROOT='entry.graph_call.start';REQUEST=RequestKey('session','gc')
'''+helpers+f'''
async def main():
    class Opaque:pass
    a,b,unrelated=Opaque(),Opaque(),Opaque()
    a_ref,b_ref,unrelated_ref=weakref.ref(a),weakref.ref(b),weakref.ref(unrelated)
    plan=compile_graph(graph(gc(),interface('left',[dep(ROOT,'request','request')]),interface('right',[dep(ROOT,'request','request')]),interface('join',[dep(n('left'),'x','x'),dep(n('right'),'y','y')])))
    group=plan.group_plan(n('join'),'input_0');slots={{slot.source_node:slot.slot_id for slot in group.slots}}
    root=token(ROOT,'root',0);runtime=NodeRuntime(plan,n('join'))
    runtime._boundary.encode(REQUEST,{{'unrelated':unrelated}})
    first=dataclasses.replace(event(source=n('left'),target=n('join'),group='input_0',slot=slots[n('left')],payload={{'x':a}},path_prefix=(root,),activation='left'),framework_meta={{'sdk':('tuple',1)}})
    assert await runtime.handle(first)==()
    bucket=next(iter(runtime.prefix_buckets.buckets.values()))
    second=event(source=n('left'),target=n('join'),group='input_0',slot=slots[n('left')],payload={{'x':b}},path_prefix=(root,),activation='left',ordinal=1,predecessor=first.delivery_id)
    assert await runtime.handle(second)==()
    if {retirement!r}=='complete':
        right=event(source=n('right'),target=n('join'),group='input_0',slot=slots[n('right')],payload={{'y':9}},path_prefix=(root,),activation='right')
        assert await runtime.handle(right)==()
        actions=()
        for slot in group.slots:
            seal=make_lease_seal(request=REQUEST,scope_id=bucket.scope_id,occurrence_key=bucket.key.occurrence_key,slot_id=slot.slot_id,lease_id=make_lease_id(REQUEST,bucket.scope_id,bucket.key.occurrence_key,slot.slot_id,'root'),child_ids=(),outcome=LeaseOutcome.SUCCESS)
            actions=await runtime.handle(seal)
        assert len(actions)==1
        await runtime.complete_activation(actions[0].activation_id)
        assert bucket.state is BucketState.DONE
        del actions,right
    elif {retirement!r}=='fence':
        await runtime.fence_request(REQUEST)
    await runtime.discard_request(REQUEST)
    del a,b,unrelated,first,second
    collector.collect()
    assert unrelated_ref() is None,'retained view pinned unrelated request inputs'
    assert runtime._boundary._arena.retained_request_count==0
    records=bucket.store.records();assert len(records)==(3 if {retirement!r}=='complete' else 2)
    assert records[0].fields['x'] is a_ref() and records[1].fields['x'] is b_ref()
    assert records[0].event.framework_meta['sdk']==('tuple',1)
    assert bucket.store.merged()['x']==[a_ref(),b_ref()]
    assert bucket.store.merged([records[1],records[0],records[1]])['x']==[a_ref(),b_ref(),b_ref()]
    del records,bucket
    collector.collect()
    assert a_ref() is b_ref() is None,'retired native view retained values after external view collection'
    await runtime.close()
asyncio.run(main())
''')
