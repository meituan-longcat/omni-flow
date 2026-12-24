"""Business values own opaque Python references directly in native objects."""
from test_python_roles import BLOCK_OLD, run_python


def test_request_metadata_native_identity_defaults_and_mutation():
    run_python(BLOCK_OLD + '''
import dataclasses, gc, weakref
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role_results import RequestMeta
from omni_flow.control_flow.sdk.execution import ForwardInvocation
from omni_flow.control_flow.sdk.protocol import RequestKey
assert RequestMeta is native().RequestMeta
assert ForwardInvocation is native().ForwardInvocation
assert not dataclasses.is_dataclass(RequestMeta)
large=(1<<100)+3
payload=object()
meta=RequestMeta('session', large, {'value':payload}, gc_id='request')
assert meta.request_key == RequestKey('session','request')
assert meta.dp_room == large and meta.to_dict()['meta'] is meta.meta
assert meta.meta['value'] is payload
meta.gc_id=None
assert meta.request_key is None
meta.gc_id='second'
assert meta.request_key == RequestKey('session','second')
a,b=RequestMeta(),RequestMeta()
a.meta['only']=1
assert b.meta == {} and a.user_meta is not b.user_meta
assert RequestMeta(meta=None).meta is None
ref=weakref.ref(meta)
meta.meta['self']=meta
meta=None
gc.collect()
assert ref() is None
inv=ForwardInvocation(RequestKey('s','g'),'n','a','grp',{'dp_room':str(large),'_request_meta': [('v',payload)],'keep':payload},{'p':payload},())
business=inv.request_meta()
assert business.dp_room == large
assert business.meta == {'v':payload}
assert business.user_meta == {'keep':payload} and business.user_meta['keep'] is payload
assert business.config_from_graph['p'] is payload
try: inv.node_key='other'
except AttributeError: pass
else: raise AssertionError('native invocation must remain read-only')
''')


def test_native_result_fields_keep_python_finalization_and_reentrant_release():
    run_python(BLOCK_OLD + '''
import gc, weakref, dataclasses
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role_results import GraphCallResult
assert issubclass(GraphCallResult,native().GraphCallResultData)
assert not dataclasses.is_dataclass(GraphCallResult)
seen=[]
def callback(result):
    result.release()
    seen.append((result.gc_id,result.wait_outputs_or['value']))
value=object()
result=GraphCallResult(True,'s','g',{'value':value},resource_free_fn=callback)
ref=weakref.ref(result)
del result
gc.collect()
assert ref() is None and seen == [('g',value)]
seen.clear()
result=GraphCallResult(True,'s','cycle',{'value':value},resource_free_fn=callback)
result.wait_outputs_or['self']=result
ref=weakref.ref(result)
del result
gc.collect()
assert ref() is None and seen == [('cycle',value)]
kept=[]
result=GraphCallResult(True,'s','resurrect',resource_free_fn=kept.append)
ref=weakref.ref(result)
del result
gc.collect()
assert len(kept)==1 and kept[0]._released and kept[0].resource_free_fn is None
kept[0].release()
kept.clear()
gc.collect()
assert ref() is None
''')


def test_native_business_values_preserve_short_circuit_and_recursive_repr():
    run_python(BLOCK_OLD + '''
from types import SimpleNamespace
from omni_flow.control_flow.sdk.role_results import RequestMeta, GraphCallResult, result_from_envelope
from omni_flow.control_flow.sdk.role_lifecycle import HookResult, HookOutcome
from omni_flow.control_flow.sdk.protocol import RequestKey
assert RequestMeta(session_id=None, gc_id='g').request_key is None
assert RequestMeta(session_id='s', gc_id='').request_key is None
assert HookResult(HookOutcome.SUCCEEDED, object()).ok
meta=RequestMeta()
meta.meta=meta
assert 'meta=...' in repr(meta)
meta.meta={}
a,b=GraphCallResult(True,'s','g'),GraphCallResult(True,'s','g')
assert a==b
a.release()
assert a!=b
b.release()
assert a==b
class Wait:
    request=RequestKey('s','g')
    kind='wait'
    data={'answer':object()}
    @property
    def error(self): raise AssertionError('WAIT must not read error')
    @property
    def success(self): raise AssertionError('WAIT must not read success')
frame=result_from_envelope(Wait())
assert frame.success and frame.wait_outputs_or['answer'] is Wait.data['answer']
''')


def test_request_metadata_pickle_preserves_types_shared_values_and_cycles():
    run_python(BLOCK_OLD + '''
import pickle
from omni_flow.control_flow.sdk.role_results import RequestMeta
shared={"tokens":[1,2],"large":2**100+1}
value=RequestMeta("session",2**90,shared,shared,"request",{"nested":shared})
value.meta["owner"]=value
for protocol in range(pickle.HIGHEST_PROTOCOL+1):
    restored=pickle.loads(pickle.dumps(value,protocol=protocol))
    assert type(restored) is RequestMeta and restored is not value
    assert restored.session_id=="session" and restored.gc_id=="request"
    assert restored.dp_room==2**90 and restored.meta["large"]==2**100+1
    assert restored.meta is restored.user_meta is restored.config_from_graph["nested"]
    assert restored.meta["owner"] is restored
try: value.__setstate__((1,2))
except ValueError: pass
else: raise AssertionError("invalid serialized metadata state was accepted")
assert value.meta is shared
''')


def test_graph_result_kind_cannot_be_forged_by_business_payload():
    run_python(BLOCK_OLD + '''
from types import SimpleNamespace
from omni_flow.control_flow.sdk.role_results import GraphCallResult, result_from_envelope
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind, SYSTEM_FINISH
business=GraphCallResult(True,'s','g',finish_flags_or={SYSTEM_FINISH:[]})
assert business.kind=='finish' and not business.is_system_finish
business.finish_flags_or={SYSTEM_FINISH:[],'changed':True}
assert not business.is_system_finish
system=GraphCallResult(True,'s','g',finish_flags_or={SYSTEM_FINISH:[]},kind='system_finish')
assert system.is_system_finish and system.kind=='system_finish' and system!=business
assert GraphCallResult(**system.to_dict()).is_system_finish
assert GraphCallResult(**business.to_dict()).kind=='finish'
assert 'kind="system_finish"' in repr(system)
for kind in (ResultKind.WAIT, ResultKind.BUSINESS_FINISH, ResultKind.SYSTEM_FINISH):
    result=result_from_envelope(SimpleNamespace(kind=kind,request=RequestKey('s','g'),
        data={SYSTEM_FINISH:[]},success=True,error=None))
    assert result.is_system_finish == (kind is ResultKind.SYSTEM_FINISH)
    assert result.kind==kind.value
try:business.kind='system_finish'
except AttributeError:pass
else:raise AssertionError('result kind was mutable')
''')
