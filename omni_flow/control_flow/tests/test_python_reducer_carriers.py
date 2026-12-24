"""SDK reducer carriers retain language hooks without an encoded tree round trip.

These exercise the separate public reducer SDK family. Production execution
already passes native events between reducers and uses its own result carrier.
"""
from test_python_roles import BLOCK_OLD, run_python
from test_python_runtime_buckets import BOOT as BUCKET_BOOT

BOOT = BLOCK_OLD + '''
import json, threading
from pathlib import Path
from dataclasses import replace
from omni_flow.control_flow import _native as native
from omni_flow.control_flow.sdk.protocol import *
from omni_flow.control_flow.sdk import protocol as events
from omni_flow.control_flow.sdk.execution import ObjectBoundary
from omni_flow.control_flow.sdk.payload import encode_event, decode_event, encode_action, decode_action, encode_fields, decode_fields
wire = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events'][0]
boundary = ObjectBoundary()
source = event_from_wire(wire)
owner = threading.get_ident()
'''


def test_all_reducer_event_kinds_are_native_and_control_events_need_no_payload_arena():
    run_python(BOOT + '''
fixtures = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events']
seen = set()
for wire in fixtures:
    original = event_from_wire(wire)
    carrier = encode_event(boundary, original)
    assert type(carrier) is (native.ResultEnvelopeCarrier if wire['message_type']=='result_envelope' else native.NativeReducerEvent)
    old_validate, old_from_wire = native.protocol_validate, native.protocol_from_wire
    def forbidden(*args): raise AssertionError('trusted native event reconstructed/validated a wire tree')
    native.protocol_validate = native.protocol_from_wire = forbidden
    try:
        decoded = decode_event(boundary, carrier)
        if wire['message_type'] not in ('data_event', 'result_envelope'):
            assert carrier.decode() == original
    finally:
        native.protocol_validate, native.protocol_from_wire = old_validate, old_from_wire
    assert decoded == original
    assert event_to_wire(decoded) == wire
    seen.add(wire['message_type'])
assert seen == {'data_event','delivery_settlement','activation_terminal_settlement','activation_settlement','lease_seal','lease_seal_batch','work_batch','result_envelope'}
''')


def test_native_event_decode_keeps_real_decoder_order_on_every_read():
    run_python(BOOT + '''
opaque = object()
framework = {'pair': (1,2)}
source = replace(source,payload={'x':opaque},user_meta={'opaque':opaque},framework_meta=framework)
carrier = encode_event(boundary,source)
trace = []
class CustomBoundary(ObjectBoundary):
    def decode(self, request, value, *, grouped=False):
        assert isinstance(value,dict) and threading.get_ident()==owner
        trace.append('decode')
        return super().decode(request,value,grouped=grouped)
custom=CustomBoundary();custom._arena=boundary._arena
original_class=events.DataEvent
def forbidden(*args,**kwargs): raise AssertionError('native event called Python constructor')
events.DataEvent=forbidden
try:
    for _ in range(2):
        decoded=decode_event(custom,carrier)
        assert type(decoded) is native.DataEvent
        assert decoded.payload['x'] is opaque
        assert decoded.framework_meta is framework
    assert trace==['decode','decode','decode']*2
    failure=ValueError('real decoder failed')
    def fail(*args,**kwargs): raise failure
    custom.decode=fail
    try: decode_event(custom,carrier)
    except ValueError as caught: assert caught is failure
    else: raise AssertionError('a decoder error was hidden')
    assert trace==['decode','decode','decode']*2
finally: events.DataEvent=original_class
''')


def test_native_event_adapter_executes_on_the_original_consumer_thread():
    run_python(BOOT + '''
from omni_flow.data_flow.client.types import AllocationInfo
meta=AllocationInfo([1],'float32','cpu',value=[3.0])
wire['payload']={'x':{'__omni_transport_adapter_v1__':'omni.tensor-meta/v1','value':meta.to_dict()}}
carrier=native.protocol_reducer_event(event_from_wire(wire))
trace=[]
original_adapter=AllocationInfo.from_json
adapter_descriptor=vars(AllocationInfo)['from_json']
def adapter(data):
    trace.append(('adapter',threading.get_ident()))
    return original_adapter(data)
AllocationInfo.from_json=staticmethod(adapter)
try:
    value=decode_event(boundary,carrier)
    assert value.payload['x']==meta
    assert trace==[('adapter',owner)]
    assert type(value) is native.DataEvent and not hasattr(value, '__dataclass_fields__')
finally:
    AllocationInfo.from_json=adapter_descriptor
''')


def test_real_native_metadata_restore_override_is_called_after_decoders():
    run_python(BOOT + '''
framework={'tuple':(1,2)}
source=replace(source,framework_meta=framework)
carrier=encode_event(boundary,source)
original=native.PayloadBoundary.restore_event_metadata
seen=[]
def restore(self,request,delivery,normalized):
    assert threading.get_ident()==owner and isinstance(normalized,dict)
    seen.append((request,delivery,normalized))
    return original(self,request,delivery,normalized)
native.PayloadBoundary.restore_event_metadata=restore
try:
    for _ in range(2): assert decode_event(boundary,carrier).framework_meta is framework
    assert len(seen)==2 and all(item[1]==source.delivery_id for item in seen)
finally: native.PayloadBoundary.restore_event_metadata=original
''')


def test_grouped_decode_keeps_the_selected_arena_through_all_facets_and_extras():
    run_python(BLOCK_OLD + BUCKET_BOOT + '''
from omni_flow.control_flow import _native as native
from omni_flow.control_flow.sdk.execution import ObjectBoundary
from omni_flow.control_flow.sdk.payload import decode_action
from omni_flow.data_flow.client.types import AllocationInfo
node=InterfaceNode(role='worker',interface_name='target',
    inputs_or=[[Dependency(source=root,source_output='x',local_name='x')],
               [Dependency(source=root,source_output='y',local_name='y')]],activate_by_count={'x':1,'y':1})
plan=compile_graph(Graph(roles=['entry','worker'],interface_nodes={target:node},graph_call_nodes={root:start},all_nodes=[start,node]))
group=plan.group_plan(target,'__abc__')
meta=AllocationInfo([1],'float32','cpu',value=[3.0])
adapter={'__omni_transport_adapter_v1__':'omni.tensor-meta/v1','value':meta.to_dict()}
a=incoming(plan,{'x':adapter});b=incoming(plan,{'y':adapter},1)
slot=group.slots[1].slot_id
b=__import__('dataclasses').replace(b,slot_id=slot,delivery_id=make_delivery_id(b.event_id,'route',target,'__abc__',slot))
bucket=native.ABCBucket(a.request,group,{'thresholds':{'x':1,'y':1},'static_counts':{'x':1,'y':1}})
assert bucket.accept(native.protocol_reducer_event(a),0) is None
carrier=bucket.accept(native.protocol_reducer_event(b),1)
assert type(carrier) is native.NativeReducerAction
boundary=ObjectBoundary();trace=[]
original_adapter=AllocationInfo.from_json;descriptor=vars(AllocationInfo)['from_json']
def custom(request,value,*,grouped=False):
    assert isinstance(value,dict)
    trace.append('custom')
    return ObjectBoundary.decode(boundary,request,value,grouped=grouped)
def decode(value):
    trace.append('adapter')
    boundary.decode=custom
    return original_adapter(value)
AllocationInfo.from_json=staticmethod(decode)
try:
    action=decode_action(boundary,carrier)
    assert trace[:2]==['adapter','adapter'],trace
    assert action.payload[0]['x'][0]==meta and action.payload[1]['y'][0]==meta
    assert 'custom' in trace[2:]
finally: AllocationInfo.from_json=descriptor
''')


def test_fields_carrier_invokes_a_real_custom_decoder_with_the_original_mapping():
    run_python(BOOT + '''
opaque=object();seen=[]
class Custom(ObjectBoundary):
    def decode(self,request,value,*,grouped=False):
        assert isinstance(value,dict) and threading.get_ident()==owner
        seen.append(value)
        return super().decode(request,value,grouped=grouped)
custom=Custom();custom._arena=boundary._arena
fields=encode_fields(boundary,source.request,{'opaque':opaque,'tuple':(opaque,)})
assert type(fields) is native.NativeEncodedFields
assert decode_fields(custom,source.request,fields)['opaque'] is opaque
assert len(seen)==1
failure=ValueError('actual fields decoder failed')
custom.decode=lambda *args,**kwargs:(_ for _ in ()).throw(failure)
try: decode_fields(custom,source.request,fields)
except ValueError as caught: assert caught is failure
else: raise AssertionError('fields carrier suppressed an SDK exception')
''')


def test_remote_opaque_metadata_decodes_all_leaves_before_wire_encoding_and_escapes_markers():
    run_python(BOOT + '''
from omni_flow.data_flow.client.types import AllocationInfo
import math
trace=[]
class Mapping(dict):
    def items(self):
        assert threading.get_ident()==owner
        trace.append('encode-first')
        return super().items()
first=Mapping(value=1)
wire['payload']={}
wire['user_meta']=boundary._arena.encode_envelope(source.request,{'first':first})
wire['user_meta']['trigger']={'__omni_transport_adapter_v1__':'omni.tensor-meta/v1','value':{}}
wire['framework_meta']=boundary._arena.encode_envelope(source.request,{
    'nested':(2**128+1,-0.0,{'__omni_flow_python_object__':'business'}),
})
descriptor=vars(AllocationInfo)['from_json']
def decode(value):
    trace.append('decode-trigger')
    first['value']=2
    return {'triggered':True}
AllocationInfo.from_json=staticmethod(decode)
try: output=boundary._arena.adapt_outbound(wire)
finally: AllocationInfo.from_json=descriptor
assert trace==['decode-trigger','encode-first'],trace
assert output['user_meta']=={'first':{'value':2},'trigger':{'triggered':True}}
values=output['framework_meta']['nested']
assert values[0]==2**128+1 and math.copysign(1.0,values[1])==-1.0
assert values[2]=={'__omni_transport_adapter_v1__':'omni.rust-mapping/v1','value':[['__omni_flow_python_object__','business']]}
# A later decode failure must happen before the first encoding callback.
trace.clear();failure=ValueError('later metadata decoder failed')
def fail(value):
    trace.append('decode-failure')
    raise failure
AllocationInfo.from_json=staticmethod(fail)
try:
    try: boundary._arena.adapt_outbound(wire)
    except RuntimeError as caught: assert 'later metadata decoder failed' in str(caught)
    else: raise AssertionError('metadata decoder failure escaped')
    assert trace==['decode-failure']
finally: AllocationInfo.from_json=descriptor
''')


def test_materialization_decodes_payload_alone_and_keeps_original_request_identity():
    run_python(BOOT + '''
from omni_flow.data_flow.client.types import AllocationInfo
meta=AllocationInfo([1],'float32','cpu',value=[3.0])
adapter={'__omni_transport_adapter_v1__':'omni.tensor-meta/v1','value':meta.to_dict()}
wire['payload']={'x':adapter}
wire['user_meta']={'untouched':adapter}
wire['framework_meta']={'untouched':adapter}
source=event_from_wire(wire)
carrier=native.protocol_reducer_event(source)
trace=[]
class Custom(ObjectBoundary):
    def decode(self,request,value,*,grouped=False):
        assert request is source.request and threading.get_ident()==owner
        trace.append('payload')
        return super().decode(request,value,grouped=grouped)
custom=Custom();custom._arena=boundary._arena
decoded=carrier.decode_materialized(custom,source.request)
assert trace==['payload'],trace
assert decoded.payload['x']==meta
assert decoded.user_meta==source.user_meta
assert decoded.framework_meta==source.framework_meta
# The unchanged default decoder also leaves both metadata fields encoded.
decoded=carrier.decode_materialized(boundary,source.request)
assert decoded.payload['x']==meta
assert decoded.user_meta==source.user_meta and decoded.framework_meta==source.framework_meta
failure=ValueError('actual materialization decoder failed')
custom.decode=lambda *args,**kwargs:(_ for _ in ()).throw(failure)
try: carrier.decode_materialized(custom,source.request)
except ValueError as error: assert error is failure
else: raise AssertionError('materialization decoder error identity changed')
''')
