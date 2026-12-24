"""Default SDK projection is native; actual Python overrides retain semantics."""
import os
import pytest
from test_python_payload import BOOT, run_python


def test_native_output_projection_keeps_wire_local_identity_and_mutation_boundary():
    run_python(BOOT + '''
import sys, dataclasses
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
from omni_flow.data_flow.client.types import AllocationInfo
class Memory(DataFlowV2Tmp): pass
memory=Memory()
boundary.configure_memory(memory)
codes={AllocationInfo.to_dict.__code__, dataclasses.asdict.__code__}
calls=[]
def profile(frame,event,arg):
    if event=='call' and frame.f_code in codes: calls.append(frame.f_code.co_name)
for device in ['cpu','cuda:0','cuda:1']:
    for physical in [False,True]:
        value=[1,2,3]
        source={'name':'physical','owner':'owner','request':'request','binding':'binding','view':{'shape':[3]}} if physical else None
        alloc=AllocationInfo([3],'torch.int64',device,source=source,value=None if physical else value,
                             replica_group='equivalent',replica_index=1,cache_hit=True,aux=object())
        retained=AllocationInfo([3],'torch.int64',device,source=source,value=None if physical else value)
        event['payload']=boundary.encode(request,{'x':[alloc,retained],'control':{'big':2**128,'reserved':{'__omni_flow_python_object__':'business'}}})
        # A snapshot must reflect mutations made after the yield was encoded.
        alloc.shape=[1,3]
        value[0]=9
        expected={'x':[AllocationInfo(list(a.shape),a.dtype,a.device,source=a.source,value=a.value,is_tensor=a.is_tensor,replica_group=a.replica_group,replica_index=a.replica_index) for a in [alloc,retained]]}
        sys.setprofile(profile)
        try:
            wire=boundary.adapt_outbound(event)
            local=boundary.adapt_outbound(event,False)
        finally: sys.setprofile(None)
        assert not calls,calls
        decoded=native.PayloadBoundary().decode(request,wire['payload'])
        assert decoded['x']==expected['x']
        local=boundary.decode(request,local['payload'])['x']
        assert local[0] is not alloc
        assert local[0].source is source
        assert local[0].value is (None if physical else value)
        assert local[0].shape==alloc.shape and local[0].shape is not alloc.shape
        assert local[1] == retained and local[1] is not retained
        assert boundary.decode(request,event['payload'])['x'][0] is alloc
''')


def test_native_output_preserves_real_hooks_custom_copy_and_container_iteration():
    run_python(BOOT + '''
import types
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
from omni_flow.data_flow.client.types import AllocationInfo
memory=DataFlowV2Tmp(); boundary.configure_memory(memory)
alloc=AllocationInfo([], 'json', 'cpu', value=1, is_tensor=False)
event['payload']=boundary.encode(request,{'x':[alloc]})
calls=[]
class Clone:
    def __deepcopy__(self,memo): calls.append('copy'); return {'copied':7}
alloc.value=Clone()
wire=boundary.adapt_outbound(event)
assert native.PayloadBoundary().decode(request,wire['payload'])['x'][0].value=={'copied':7}
assert calls[-1]=='copy'
meta=AllocationInfo([], 'json','cpu',value=1,is_tensor=False)
def custom_dict(self):
    calls.append('to_dict'); return dict(shape=[],dtype='json',device='cpu',value=8,is_tensor=False)
meta.to_dict=types.MethodType(custom_dict,meta)
event['payload']=boundary.encode(request,{'x':[meta]})
assert native.PayloadBoundary().decode(request,boundary.adapt_outbound(event)['payload'])['x'][0].value==8
assert calls[-1]=='to_dict'
class Items(list):
    def __iter__(self): calls.append('iterate'); return iter([AllocationInfo([], 'json','cpu',value=12,is_tensor=False)])
event['payload']=boundary.encode(request,{'x':Items([alloc])})
assert native.PayloadBoundary().decode(request,boundary.adapt_outbound(event)['payload'])['x'][0].value==12
assert calls[-1]=='iterate'
''')


def test_native_output_keeps_invalid_authority_and_nonfinite_rejections():
    run_python(BOOT + '''
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
from omni_flow.data_flow.client.types import AllocationInfo
boundary.configure_memory(DataFlowV2Tmp())
for value,expected in [
    (AllocationInfo([], 'json','cpu',source={'name':'bad'},is_tensor=False),'inline controls cannot carry physical tensor authority'),
    (AllocationInfo([], 'json','cpu',value=float('nan'),is_tensor=False),'non-finite wire float'),
]:
    event['payload']=boundary.encode(request,{'x':[value]})
    try: boundary.adapt_outbound(event)
    except RuntimeError as error: assert expected in str(error),str(error)
    else: raise AssertionError('invalid metadata escaped native output projection')
''')


@pytest.mark.skipif(not os.environ.get("OMNI_FLOW_V2_NATIVE_PYTHONPATH"),
                    reason="requires the native MM integration build")
def test_native_output_real_mm_cpu_and_available_cuda_descriptors():
    run_python(BOOT + r'''
import os,sys,asyncio,gc,torch
from pathlib import Path
root=Path.cwd();sys.path.insert(0,str(root/'omni_flow/data_flow/tests/native_python'))
import test_native_client as h
from test_native_resources import Resources,configure
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,completion_scope
b=Path(os.environ['OMNI_FLOW_V2_NATIVE_PYTHONPATH'])
h.native=h.load_extension();h.daemon_binary=Path(os.environ.get('OMNI_FLOW_V2_DAEMON') or (b/'omni-data-flow-v2'))
def capacity(config):
    configure(config)
    for pool in config['pools']: pool.update(slots=512,page_bytes=4096)
async def check():
    has_cuda=torch.cuda.is_available()
    with h.fixture(device=has_cuda,configure=capacity) as (client,_):
        pools={'cpu':{'weight':'weights','tmp':'cpu'}}
        if has_cuda: pools['cuda:0']={'weight':'gpu_weights','tmp':'gpu'}
        memory=Resources(client,pools,model='test',revision='r1')
        req=client.begin_request(event['request']['gc_id'],event['request']['session_id'])
        boundary.configure_memory(memory)
        outputs={}
        for i,device in enumerate(pools):
            value=memory.create_output('physical-'+str(i),req,(8192,),torch.int64,device)
            value.fill_(42+i); outputs['physical-'+str(i)]=value
        frame=memory.wrap_output_for_return(outputs)
        event['payload']=boundary.encode(request,frame)
        binding=CallbackDispatcher(asyncio.get_running_loop(),native.NativeDispatchPort,native.NativeCompletionPort)
        try:
            for remote in [False,True]:
                wire=boundary.adapt_outbound(event,remote)
                for target in (['cpu','accelerator'] if has_cuda else ['cpu']):
                    carrier=native.protocol_reducer_event(event_from_wire(wire))
                    with completion_scope(native.NativeCompletionPort) as port:
                        result=await boundary.materialize_async(carrier,{name:target for name in outputs},
                            event_loop=asyncio.get_running_loop(),port=port,dispatcher=binding.port)
                    decoded=boundary.decode(request,result.encoded()['payload'])
                    tensors=await memory.get_real_tensor_async(decoded)
                    for i,name in enumerate(outputs):
                        assert tensors[name].shape==(8192,) and bool(torch.all(tensors[name]==42+i))
                    del tensors,decoded,result
            del value,outputs,frame
            boundary.release(request);gc.collect();await memory.release_tmp_cache_async(req);await memory.close_resources_async()
        finally: await binding.close()
asyncio.run(check())
''')


def test_native_output_binding_inspection_does_not_invoke_descriptors():
    run_python(BOOT + """
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
boundary.configure_memory(DataFlowV2Tmp())
meta=AllocationInfo([], 'json', 'cpu', value=3, is_tensor=False)
event['payload']=boundary.encode(request,{'x':[meta]})
original=AllocationInfo.to_dict
calls=[]
class Descriptor:
    def __get__(self, instance, owner):
        calls.append('class' if instance is None else 'instance')
        return original.__get__(instance,owner)
AllocationInfo.to_dict=Descriptor()
try:
    result=boundary.adapt_outbound(event)
finally: AllocationInfo.to_dict=original
assert calls==['instance'],calls
assert native.PayloadBoundary().decode(request,result['payload'])['x'][0].value==3
""")


def test_native_receive_preserves_constructor_and_from_json_overrides():
    run_python(BOOT + """
from omni_flow.data_flow.client.types import AllocationInfo
original=AllocationInfo.__init__
calls=[]
def changed(self,*args,**kwargs):
    calls.append('init');original(self,*args,**kwargs);self.value+=10
wire={'__omni_transport_adapter_v1__':'omni.tensor-meta/v1','value':dict(shape=[],dtype='json',device='cpu',value=7,is_tensor=False,schema='data_flow_v2.tensor.v1')}
AllocationInfo.__init__=changed
try:
    value=boundary.decode(request,wire)
finally: AllocationInfo.__init__=original
assert value.value==17 and calls==['init'],calls
original=AllocationInfo.__dict__['from_json']
def custom(cls,data):
    calls.append('from_json');return cls(**dict(data,value=19))
AllocationInfo.from_json=classmethod(custom)
try: value=boundary.decode(request,wire)
finally: AllocationInfo.from_json=original
assert value.value==19 and calls[-1]=='from_json'
""")


def test_allocation_receive_is_mutable_and_pickle_safe():
    run_python(BOOT + """
import copy,pickle,weakref,gc
from omni_flow.data_flow.client.types import AllocationInfo
wire={'__omni_transport_adapter_v1__':'omni.allocation-info/v1','value':dict(shape=[2],dtype='json',device='cpu',value=[1,2],is_tensor=False,cache_hit=True,cache_key='k',aux={'a':[3]})}
value=boundary.decode(request,wire)
assert type(value) is AllocationInfo
assert value.cache_hit
assert value.value is value.value
value.value[0]=9;value.shape.append(1)
assert value.to_dict()['value']==[9,2] and value.shape==[2,1]
for restored in [copy.deepcopy(value),pickle.loads(pickle.dumps(value))]:
    assert restored==value and restored.value is not value.value
other=boundary.decode(request,wire)
assert other.value==[1,2] and other.shape==[2]
del other.cache_hit
assert other.cache_hit is False
other.cache_hit=True
assert other.cache_hit is True
del other.shape
try:other.shape
except AttributeError:pass
else:raise AssertionError('deleted required field reappeared')
for restored in [copy.deepcopy(other),pickle.loads(pickle.dumps(other))]:
    assert not hasattr(restored,'shape')
other.shape=[]
# Cyclic business values remain normal Python state and must be collectable.
other.value=other
clone=copy.deepcopy(other)
assert clone.value is clone
ref=weakref.ref(other);del other,clone;gc.collect();assert ref() is None
""")
