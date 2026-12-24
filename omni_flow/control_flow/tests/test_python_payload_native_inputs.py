"""Real MM integration of the shared native input service; CUDA is covered when available."""
import os
import pytest
from test_python_roles import BLOCK_OLD, run_python

pytestmark = pytest.mark.skipif(
    not os.environ.get("OMNI_FLOW_V2_NATIVE_PYTHONPATH"),
    reason="requires the native MM integration build",
)


def test_wire_and_local_inputs_use_native_service_and_keep_physical_tensors():
    run_python(BLOCK_OLD + r'''
import os,sys,json,asyncio,gc
from pathlib import Path
from unittest.mock import patch
root=Path.cwd();sys.path.insert(0,str(root/'omni_flow/data_flow/tests/native_python'))
import test_native_client as h
from test_native_resources import adapter,configure
from omni_flow.control_flow import _native as native
from omni_flow.control_flow.sdk.protocol import event_from_wire
from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,completion_scope
b=Path(os.environ['OMNI_FLOW_V2_NATIVE_PYTHONPATH']);h.native=h.load_extension();h.daemon_binary=Path(os.environ.get('OMNI_FLOW_V2_DAEMON') or (b/'omni-data-flow-v2'))
def capacity(config):
 configure(config)
 for pool in config['pools']:
  pool['slots']=512
  pool['page_bytes']=4096
async def run():
 import torch
 has_cuda=torch.cuda.is_available()
 with h.fixture(device=has_cuda,configure=capacity) as (client,_):
  from test_native_resources import Resources
  pools={'cpu':{'weight':'weights','tmp':'cpu'}}
  if has_cuda:pools['cuda:0']={'weight':'gpu_weights','tmp':'gpu'}
  memory=Resources(client,pools,model='test',revision='r1')
  event=json.loads((root/'omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events'][0]
  request=native.RequestKey(**event['request']);req=client.begin_request(event['request']['gc_id'],event['request']['session_id'])
  boundary=native.PayloadBoundary();boundary.configure_memory(memory)
  loop=asyncio.get_running_loop();binding=CallbackDispatcher(loop,native.NativeDispatchPort,native.NativeCompletionPort)
  import torch
  physical=memory.create_output('physical',req,(8192,),torch.int64,'cpu');physical.fill_(42)
  physical_meta=memory.wrap_output_for_return({'physical':physical})['physical'][0]
  try:
   for target in (['cpu','accelerator'] if has_cuda else ['cpu']):
    for wire in [False,True]:
     event['payload']=boundary.encode(request,{'x':[AllocationInfo([3],'torch.int64','cpu',value=[11,12,13])], 'physical':[physical_meta], 'text':[AllocationInfo([], 'str','cpu',value='hello',is_tensor=False)], 'empty':[AllocationInfo([], 'None','cpu',value=None,is_tensor=False)], 'replica':[AllocationInfo([1],'torch.int64','cpu',value=[14],replica_group='same-value',replica_index=0),AllocationInfo([1],'torch.int64','cuda:0',value=[15],replica_group='same-value',replica_index=1)]})
     payload=boundary.adapt_outbound(event) if wire else event
     payload['payload'].update(plain_scalar=7, plain_object={'flag': True}, plain_empty=[])
     carrier=native.protocol_reducer_event(event_from_wire(payload))
     with completion_scope(native.NativeCompletionPort) as port:
      with patch('omni_flow.control_flow.sdk.payload.copy_inbound_async',side_effect=AssertionError('Python MM callback')):
       received=await boundary.materialize_async(carrier,{'x':target,'physical':target,'replica':target},event_loop=loop,port=port,dispatcher=binding.port)
       if wire:
        repeated=await boundary.materialize_async(carrier,{'x':target,'physical':target,'replica':target},event_loop=loop,port=port,dispatcher=binding.port)
        assert received.encoded()['payload']==repeated.encoded()['payload']
        # Only tensor import is shared. Caller-local business fields remain
        # owned by each delivery even when its physical inputs are identical.
        payload['payload']['plain_scalar']=8
        changed=native.protocol_reducer_event(event_from_wire(payload))
        changed=await boundary.materialize_async(changed,{'x':target,'physical':target,'replica':target},event_loop=loop,port=port,dispatcher=binding.port)
        assert changed.encoded()['payload']['plain_scalar']==8
        assert received.encoded()['payload']['plain_scalar']==7
        assert changed.encoded()['payload']['physical']==received.encoded()['payload']['physical']
        del changed
     decoded=boundary.decode(request,received.encoded()['payload'])
     assert decoded['plain_scalar']==7 and decoded['plain_object']=={'flag':True} and decoded['plain_empty']==[]
     actual=await memory.get_real_tensor_async(decoded);assert actual['x'].tolist()==[11,12,13];assert actual['physical'].shape==(8192,);assert bool(torch.all(actual['physical']==42));assert actual['text']=='hello' and actual['empty'] is None;assert actual['replica'].tolist()==([14] if target=='cpu' else [15])
     del actual,decoded,received
   del physical
   boundary.release(request);gc.collect();await memory.release_tmp_cache_async(req);await memory.close_resources_async()
  finally:await binding.close()
 print('native service: local/wire, available devices, 64KiB physical Tensor, controls and duplicate reuse passed')
asyncio.run(run())

''')


def test_native_service_capsule_survives_exception_until_interpreter_shutdown():
    run_python(BLOCK_OLD + r'''
import subprocess, sys, os
from pathlib import Path
child = """
import importlib.util, os, sys
from pathlib import Path
# This is a fresh interpreter: the outer run_python preload is not inherited.
library = os.environ.get('OMNI_FLOW_TEST_NATIVE_LIBRARY')
if library:
    import omni_flow.control_flow as package
    spec = importlib.util.spec_from_file_location('omni_flow.control_flow._native', library)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    package._native = module
root=Path.cwd();sys.path.insert(0,str(root/'omni_flow/data_flow/tests/native_python'))
import test_native_client as h
from test_native_resources import adapter,configure
from omni_flow.control_flow import _native as native
b=Path(os.environ['OMNI_FLOW_V2_NATIVE_PYTHONPATH'])
h.native=h.load_extension();h.daemon_binary=Path(os.environ.get('OMNI_FLOW_V2_DAEMON') or (b/'omni-data-flow-v2'))
with h.fixture(configure=configure) as (client,_):
    memory=adapter(client)
    boundary=native.PayloadBoundary()
    boundary.configure_memory(memory)
    raise RuntimeError('intentional retained native input service')
"""
result=subprocess.run([sys.executable,'-c',child],capture_output=True,text=True)
assert result.returncode==1, (result.returncode,result.stderr)
assert 'intentional retained native input service' in result.stderr, result.stderr
assert 'panicked' not in result.stderr

''')
