"""Unchanged transport codec assertions use native envelope and adapter logic."""
from test_python_roles import BLOCK_OLD, run_python
import pytest


def test_native_protocol_container_fast_paths_keep_strict_subclass_and_key_rules():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey, DataEvent, PathToken
from omni_flow.control_flow.sdk.protocol import event_id, delivery_id
from omni_flow.control_flow.sdk.protocol import event_to_wire, ProtocolCodecError
import pytest

class ListView(list):
    def __iter__(self): return iter([7, 8])
class TupleView(tuple):
    def __iter__(self): return iter([9, 10])
class DictView(dict):
    def items(self): return [('list', ListView([0])), ('tuple', TupleView((0,)))]
class WireInt(int):
    def __str__(self): return '9001'
class NumericKeys(dict):
    def items(self): return [(1, 'rejected')]

def event(payload):
    eid = event_id('activation', 'A', 0)
    did = delivery_id(eid, 'route', 'B', 'group', 'slot', 0)
    return DataEvent(request=RequestKey('session', 'gc'), event_id=eid, delivery_id=did,
        activation_id='activation', source_node='A', target_node='B', route_id='route',
        group_id='group', slot_id='slot', path=(PathToken('A', 'activation', 0, eid),),
        payload=payload, order_lane_id='lane', predecessor_delivery_id=None, order_event_id=None)
wire = event_to_wire(event({'view': DictView(hidden='not emitted'), 'integer': WireInt(1)}))
assert wire['payload'] == {'view': {'list': [7, 8], 'tuple': [9, 10]}, 'integer': 9001}
assert native().protocol_canonical(WireInt(1)) == native().protocol_canonical(9001)
assert native().protocol_canonical(WireInt(1)) != native().protocol_canonical(1)
for payload in ({'plain': {1: 'rejected'}}, {'subclass': NumericKeys()}):
    with pytest.raises(ProtocolCodecError, match='wire mapping keys must be strings'):
        event_to_wire(event(payload))
''')


@pytest.mark.parametrize('container_kind', ('list', 'dict'))
def test_native_protocol_wire_rejects_cycles_and_accepts_shared_nonancestor_values(container_kind):
    run_python(BLOCK_OLD + f'\ncontainer_kind={container_kind!r}\n' + '''
import ast
from dataclasses import replace
from pathlib import Path
import pytest
from omni_flow.control_flow.sdk.protocol import *
from omni_flow.control_flow.sdk.protocol import delivery_id, event_id
from omni_flow.control_flow.sdk.protocol import event_to_wire
from omni_flow.control_flow import _native
source=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_codec_routing.py').read_text()
function=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='data')
exec(compile(ast.Module(body=[function],type_ignores=[]),'original_wire_fixture.py','exec'),globals())
cyclic=[] if container_kind=='list' else {}
if container_kind=='list': cyclic.append(cyclic)
else: cyclic['self']=cyclic
with pytest.raises(RecursionError):
    event_to_wire(replace(data(),payload={'cycle':cyclic}))
with pytest.raises(RecursionError):
    _native.protocol_canonical(cyclic)
shared=[{'answer':1}]
wire=event_to_wire(replace(data(),payload={'left':shared,'right':shared}))
assert wire['payload']=={'left':[{'answer':1}],'right':[{'answer':1}]}
assert wire['payload']['left'] is not shared and wire['payload']['right'] is not shared
assert _native.protocol_canonical({'left':shared,'right':shared}) == _native.protocol_canonical(
    {'left':[{'answer':1}],'right':[{'answer':1}]})
''')


def test_original_transport_codec_assertions():
    run_python(BLOCK_OLD + '''
import ast, json
from dataclasses import asdict,dataclass,replace
from pathlib import Path
import pytest
from omni_flow.control_flow.sdk.protocol import DataEvent
from omni_flow.control_flow.sdk.protocol import PathToken, RequestKey, delivery_id, event_id
from omni_flow.control_flow.sdk.transport import BootIdMismatch, CapabilityMismatch, Endpoint, MessageFamily
from omni_flow.control_flow.sdk.transport import TransportWireCodec
path=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_codec_routing.py')
tree=ast.parse(path.read_text())
names={'Box','BoxAdapter','data','test_endpoint_cached_address_preserves_wire_identity',
       'test_transport_codec_roundtrip_uses_explicit_payload_adapter',
       'test_transport_codec_never_guesses_business_types_and_fails_unknown_values',
       'test_transport_codec_fail_fast_on_version_capability_boot_and_wrong_route'}
nodes=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),globals())
for name in names:
    if name.startswith('test_'): globals()[name]()
''')


def test_native_adapter_traversal_rejects_ambiguous_wire_values_and_requires_explicit_tensor_adapters():
    run_python(BLOCK_OLD + '''
from dataclasses import dataclass
import torch
import pytest
from omni_flow.control_flow.sdk.transport import AdapterRegistry
@dataclass
class Box: value: object
class Adapter:
    tag='box'
    def can_encode(self,value): return isinstance(value,Box)
    def encode(self,value): return value.value
    def decode(self,value): return Box(value)
adapter=Adapter()
registry=AdapterRegistry([adapter])
value={'one':Box([Box(1),Box(2)])}
assert registry.decode(registry.encode(value))==value
with pytest.raises(ValueError,match='unique'): AdapterRegistry([adapter,adapter])
with pytest.raises(ValueError,match='reserved key'): registry.encode({'__omni_transport_adapter_v1__':'business'})
with pytest.raises(ValueError,match='unknown transport adapter'): registry.decode({'__omni_transport_adapter_v1__':'unknown','value':0})
with pytest.raises(ValueError,match='malformed'): registry.decode({'__omni_transport_adapter_v1__':'box','value':0,'extra':1})
with pytest.raises(TypeError,match='string keys'): registry.encode({1:'value'})
tensor=torch.tensor([[1,2],[3,4]],dtype=torch.int64).t()
with pytest.raises(TypeError,match='no explicit wire adapter'): registry.encode({'tensor':tensor})
assert bool(registry) and not AdapterRegistry()
''')


def test_native_transport_codec_keeps_headers_native_and_adapter_cycles_collectible():
    run_python(BLOCK_OLD + """
import gc, weakref
from omni_flow.control_flow import _native
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind, make_result
from omni_flow.control_flow.sdk.transport import AdapterRegistry, TransportWireCodec, DecodedEnvelope, MessageFamily
from omni_flow.control_flow.sdk.batching import DynamicBatchAdmission
assert AdapterRegistry is _native.WireAdapters
assert TransportWireCodec is _native.TransportWireCodec
assert DecodedEnvelope is _native.DecodedEnvelope
assert DynamicBatchAdmission is _native.DynamicBatchAdmission
class Box:
    def __init__(self, value): self.value=value
class Adapter:
    tag='box'
    def __init__(self): self.encoded=self.decoded=0
    def can_encode(self, value): return isinstance(value, Box)
    def encode(self, value): self.encoded+=1; return value.value
    def decode(self, value): self.decoded+=1; return Box(value)
adapter=Adapter()
codec=TransportWireCodec(adapters=(adapter,))
def forbidden(*a, **kw): raise AssertionError('native headers must not pass through Python wire wrappers')
_native.protocol_to_wire=forbidden
_native.protocol_from_wire=forbidden
value=make_result(request=RequestKey('s','g'),sequence=0,kind=ResultKind.WAIT,data={'v':Box(7)})
wire=codec.encode(value,family=MessageFamily.RESULT,graph_id='graph',target_node='entry.graph_call.run',sender_boot_id='sender',target_boot_id='target')
result=codec.decode(wire,local_boot_id='target')
assert result.family is MessageFamily.RESULT
assert result.message.kind is ResultKind.WAIT
assert result.message.data['v'].value == 7
assert adapter.encoded == adapter.decoded == 1
assert result.message.result_id == value.result_id
payload=Box(9)
admission=DynamicBatchAdmission.enqueue(payload)
assert admission.input_params is payload and not admission.completed
assert DynamicBatchAdmission.complete(payload).result is payload
assert DynamicBatchAdmission.complete(payload).completed
assert DynamicBatchAdmission(completed=None).completed is None
ref=weakref.ref(payload)
payload.admission=admission
payload=admission=None
gc.collect()
assert ref() is None
ref=weakref.ref(adapter)
adapter.codec=codec
adapter=codec=None
gc.collect()
assert ref() is None
try: TransportWireCodec(capabilities=None)
except TypeError: pass
else: raise AssertionError('explicit None capabilities must remain invalid')
""")
