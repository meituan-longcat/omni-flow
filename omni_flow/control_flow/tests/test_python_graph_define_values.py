"""Native declaration values preserve Python business object contracts."""
from test_python_roles import BLOCK_OLD, run_python


BOOT = BLOCK_OLD + '''
import gc, weakref
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import *
'''


def test_declaration_native_identity_mutability_and_inheritance():
    run_python(BOOT + '''
opaque = object()
p = Placeholder()
assert type(p) is native().Placeholder
assert p != Placeholder() and hash(p) == hash(p)
a = p.attr(device=opaque)
assert a.value is p and a.device is opaque
assert a == InputAttribute(p, opaque)
try: a.device = 'cpu'
except AttributeError: pass
else: raise AssertionError('immutable input annotation field changed')
g = GlobalParameters(opaque, opaque)
assert g.name is opaque and g.equivalent is opaque
g.name = p
assert g.to_dict()['name'] is p
ref = GlobalParametersRef(opaque)
assert isinstance(ref, GlobalParameters) and ref.is_ref is True
ref.is_ref = opaque
assert ref.to_dict()['is_ref'] is opaque
role = Role(launch_order=2**130, needs_kv_pool_barrier=opaque)
assert role.launch_order == 2**130 and role.needs_kv_pool_barrier is opaque
assert isinstance(RoleRef(), Role) and RoleRef().is_ref is True
roles, params = [role], [g]
graph = Graph(roles, params)
assert type(graph) is native().DeclarativeGraph
assert graph.roles is roles and graph.global_parameters is params
roles.append(RoleRef())
assert len(graph.roles) == 2
assert graph == Graph(roles, params)
try: hash(graph)
except TypeError: pass
else: raise AssertionError('mutable graph must be unhashable')
class Specialized(GlobalParameters): pass
child=Specialized(name=opaque)
child.extra=opaque
assert child.name is child.extra is opaque
assert repr(Placeholder()) == 'Placeholder()'
assert repr(GlobalParameters('x')) == "GlobalParameters(name='x', equivalent=None)"
assert repr(Role()) == "Role(launch_order=0, needs_kv_pool_barrier=False, name='', is_ref=False)"
assert repr(Graph([], [])) == 'Graph(roles=[], global_parameters=[])'
''')


def test_declaration_strategies_and_output_recording_preserve_semantics():
    run_python(BOOT + '''
for strategy in (RoundRobinLoadBalance(), BroadcastLoadBalance(), KeyedLoadBalance(), SessionLoadBalance()):
    assert isinstance(strategy, LoadBalance)
    assert strategy == type(strategy)()
    assert hash(strategy) == hash(type(strategy)())
assert RoundRobinLoadBalance() != BroadcastLoadBalance()
assert isinstance(SessionLoadBalance(), KeyedLoadBalance)
assert SessionLoadBalance().keep_sequential_order is True
assert KeyedLoadBalance().keep_sequential_order is False
assert KeyedLoadBalance('x').to_dict() == {'route_key':'x','keep_sequential_order':False}
try: KeyedLoadBalance().route_key = 'x'
except AttributeError: pass
else: raise AssertionError('immutable strategy field changed')
role=Role(name='worker')
payload=object()
first,second=role.work(payload, named=payload, output_num=2)
assert first.producer_role is second.producer_role is role
assert first.output_index == 0 and second.output_index == 1
assert first.call_index == second.call_index == 0
assert role._calls[0]['args'][0] is payload
assert role._calls[0]['kwargs']['named'] is payload
assert 'output_num' not in role._calls[0]['kwargs']
assert first.wait().wait().operations == ('wait','wait')
assert first.operations == ()
assert first.attr(device='cpu').value is first
assert first.attr('accelerator').device == 'accelerator'
assert Placeholder().attr('cpu').device == 'cpu'
for count in (0,-1,True,1.5):
    try: role.work(output_num=count)
    except ValueError as e: assert 'positive integer' in str(e)
    else: raise AssertionError(count)
assert len(role._calls) == 1
assert role.work().call_index == 1
assert not hasattr(role,'__dataclass_fields__')
''')


def test_declaration_gc_including_native_inherited_and_record_cycles():
    run_python(BOOT + '''
class Payload: pass
for factory in (
    lambda p: GlobalParameters(p),
    lambda p: GlobalParametersRef(p, is_ref=p),
    lambda p: InputAttribute(p, p),
    lambda p: KeyedLoadBalance(p),
    lambda p: SessionLoadBalance(p),
    lambda p: Role(p),
    lambda p: RoleRef(p),
    lambda p: OutputProxy(p,p,p,p),
    lambda p: Graph(p,p),
):
    payload=Payload()
    value=factory(payload)
    payload.value=value
    reference=weakref.ref(payload)
    del payload,value
    gc.collect()
    assert reference() is None, factory
role=Role()
role.work(role)
reference=weakref.ref(role)
del role
gc.collect()
assert reference() is None
''')


def test_declaration_opaque_callbacks_can_reenter_native_owner():
    run_python(BOOT + '''
class Equal:
    def __eq__(self, other):
        left.roles=['changed']
        return True
left=Graph(Equal(), [])
right=Graph(object(), [])
assert left == right and left.roles == ['changed']
seen=[]
class Release:
    def __del__(self):
        owner.equivalent='reentered'
        seen.append(owner.name)
owner=GlobalParameters(Release())
owner.name='new'
assert seen == ['new'] and owner.equivalent == 'reentered'
class Repr:
    def __repr__(self):
        owner.name='repr reentered'
        return 'opaque'
owner.name=Repr()
assert 'name=opaque' in repr(owner)
assert owner.name == 'repr reentered'
owner.name=owner
assert 'name=...' in repr(owner)
''')


def test_frozen_declarations_reject_assignment_and_deletion_and_allow_subclass_state():
    run_python(BOOT + '''
from dataclasses import FrozenInstanceError
for value, fields in (
    (InputAttribute(object(), 'cpu'), ('value', 'device')),
    (RoundRobinLoadBalance(), ()),
    (BroadcastLoadBalance(), ()),
    (KeyedLoadBalance(), ('route_key', 'keep_sequential_order')),
    (SessionLoadBalance(), ('route_key', 'keep_sequential_order')),
):
    for name in (*fields, 'extra'):
        for action in (lambda: setattr(value, name, object()), lambda: delattr(value, name)):
            try: action()
            except FrozenInstanceError: pass
            else: raise AssertionError((type(value),name))
    class Extended(type(value)): pass
    child=Extended(**value.to_dict())
    child.extra=object()
    assert child.extra is not None
    del child.extra
    assert not hasattr(child, 'extra')
    for name in fields:
        try: setattr(child, name, object())
        except FrozenInstanceError: pass
        else: raise AssertionError(('subclass changed frozen field',name))
        try: delattr(child, name)
        except FrozenInstanceError: pass
        else: raise AssertionError(('subclass deleted frozen field',name))
base=LoadBalance()
base.extra=1
assert base.extra == 1
del base.extra
assert not hasattr(base,'extra')
class Strategy(KeyedLoadBalance):
    def to_dict(self): raise AssertionError('equality or hash used serialization')
assert Strategy('x') == Strategy('x')
assert hash(Strategy('x')) == hash(Strategy('x'))
class NoCompare:
    def __eq__(self, other): raise AssertionError('unsupported ordering performed equality')
for left,right in [(Graph(NoCompare(),[]),Graph(object(),[])),
                   (InputAttribute(NoCompare(),'cpu'),InputAttribute(object(),'cpu'))]:
    try: left < right
    except TypeError: pass
    else: raise AssertionError('declaration unexpectedly supports ordering')
''')


def test_graph_configuration_identity_survives_module_consolidation():
    run_python(BOOT + '''
from enum import Enum
from omni_flow.control_flow.sdk.protocol import canonical_serialize
Historical = Enum('BatchingStrategy', {'NoBatching': 1, 'DynamicBatching': 2, 'ContinueBatching': 3})
Historical.__module__ = 'omni_flow.control_flow.graph.graph_define'
for value in BatchingStrategy:
    assert canonical_serialize(value) == canonical_serialize(Historical[value.name])
''')


def test_input_key_declaration_roundtrip_and_every_alternative_validation():
    run_python(BOOT + '''
from pathlib import Path
from tempfile import TemporaryDirectory
from omni_flow.control_flow.sdk.graph import _lb_info_to_instance, validate_graph_parsers
strategy = KeyedLoadBalance(input_key_name='hash_id')
assert strategy.input_key_name == 'hash_id'
assert strategy.to_dict()['input_key_name'] == 'hash_id'
assert strategy != KeyedLoadBalance(input_key_name='other')
assert SessionLoadBalance().input_key_name is None
restored = _lb_info_to_instance({'name':'KeyedLoadBalance', 'details':strategy.to_dict()})
assert restored == strategy
try: strategy.input_key_name = 'other'
except AttributeError: pass
else: raise AssertionError('mutable routing field')
with TemporaryDirectory() as directory:
    path = Path(directory) / 'graph.py'
    for second, valid in [('[video]', False), ('[video, hash_id]', True)]:
        path.write_text("""
from omni_flow.control_flow.sdk.graph import Role, Placeholder, KeyedLoadBalance
entry = Role()
encoder = Role()
request = Placeholder()
image, video, hash_id = entry.parse(inputs=[request])
embedding = encoder.encode(inputs_or=[[image, hash_id], SECOND], load_balance=KeyedLoadBalance(input_key_name='hash_id'))
entry._graph_call(name='run', inputs=[request], wait_outputs=[embedding])
""".replace('SECOND', second))
        parser = GraphParser(str(path))
        for validate in [lambda: parser.compile(), lambda: validate_graph_parsers({'test':parser})]:
            if valid:
                validate()
            else:
                try: validate()
                except Exception as error:
                    assert 'inputs_or[1]' in str(error) and 'hash_id' in str(error), str(error)
                else: raise AssertionError('missing routing input accepted')
''')


def test_global_parameter_subscribers_are_optional_and_inherited():
    run_python(BOOT + """
roles=['encoder','decoder']
topo={'encoder':{'upstream':[],'downstream':['decoder']},'decoder':{'upstream':['encoder'],'downstream':[]}}
parameter=GlobalParameters('cache',subscribers=roles,topology=topo)
assert parameter.subscribers is roles
assert parameter.to_dict()['subscribers'] is roles
assert parameter.topology is topo
assert parameter.to_dict()['topology'] is topo
reference=GlobalParametersRef('cache',subscribers=roles)
assert reference.is_ref is True and reference.subscribers is roles
reference.subscribers=None
assert 'subscribers' not in reference.to_dict()
assert 'topology' not in reference.to_dict()
""")


def test_global_parameter_topology_survives_record_compile_and_cache_route_binding():
    run_python(BOOT + """
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind
from omni_flow.control_flow.sdk.role import NullMemoryManager, RoleImpl
from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport

with TemporaryDirectory() as directory:
    graph_path = Path(directory) / 'pd_topology.py'
    graph_path.write_text('''
from omni_flow.control_flow.sdk.graph import Role, Placeholder, GlobalParameters
entry = Role()
prefill_short = Role()
prefill_long = Role()
decode = Role()
full_text_ids = Placeholder()
kv_cache = GlobalParameters(
    'kv_cache',
    topology={
        'prefill_short': {'upstream': [], 'downstream': ['decode']},
        'prefill_long': {'upstream': ['prefill_short'], 'downstream': ['decode']},
        'decode': {'upstream': ['prefill_short', 'prefill_long'], 'downstream': []},
    },
)
cache_affinity_hints = entry.cache_route(inputs=[full_text_ids])
short_out, short_kv = prefill_short.generate(inputs=[cache_affinity_hints], global_params=[kv_cache])
long_out, long_kv = prefill_long.generate(inputs=[cache_affinity_hints], global_params=[kv_cache])
final_out = decode.generate(inputs_or=[[short_out, short_kv], [long_out, long_kv]], global_params=[kv_cache])
entry._graph_call(name='run', inputs=[full_text_ids], wait_outputs=[cache_affinity_hints])
''')
    plan = GraphParser(str(graph_path)).compile()
    role = RoleImpl('entry', '', _test_mode=True, _compiled_plans={'run': plan}, memory_manager=NullMemoryManager())
    route = role.bind_rust_implementation('entry.cache_route', {
        'namespace': 'default',
        'primary_interface': 'generate',
        'secondary_interface': 'generate',
        'downstream_interface': 'generate',
        'short_prefill_role': 'prefill_short',
        'long_prefill_role': 'prefill_long',
        'decode_role': 'decode',
        'global_parameter': 'kv_cache',
        'parameter': 'kv_cache',
        'page_tokens': 64,
        'short_max_uncached_tokens': 1024,
    })
    async def verify():
        transport = InMemoryTransport()
        engine = ControlFlowEngine(
            plan,
            {
                'entry.interface.cache_route': route,
                'prefill_short.interface.generate': lambda inputs: {'short_out': 1, 'short_kv': 1},
                'prefill_long.interface.generate': lambda inputs: {'long_out': 1, 'long_kv': 1},
                'decode.interface.generate': lambda inputs: {'final_out': 1},
            },
            transport=transport,
            graph_id='run',
            local_role=None,
        )
        handle = await engine.start_graph_call(
            RequestKey('topo-reg', 'gc1'), 'run', {'full_text_ids': list(range(2048))}
        )
        frames = await asyncio.wait_for(handle.drain(), 5)
        wait_frames = [f for f in frames if f.kind is ResultKind.WAIT]
        assert wait_frames, frames
        subs = wait_frames[0].data['cache_affinity_hints']['parameter_subscriptions']['kv_cache']['prefill_long']
        assert subs['downstream'] == [{'role': 'decode'}], subs
        assert subs['upstream'] == [{'role': 'prefill_short', 'placement': 'below_l1'}], subs
        await engine.close()
    asyncio.run(verify())
""")
