"""Explicit native views exercise the original Role, MM and HTTP graph owners."""
import pytest
from test_python_roles import BLOCK_OLD, run_python

SETUP = r'''
import asyncio,gc,json,tempfile
from pathlib import Path
import aiohttp,torch
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
from omni_flow.compute_flow.entry.http_adapter import HttpServer

def setup(memory,tmp,role_type=RoleImpl):
    import test_native_client as harness
    path=Path(tmp)/'graph.py'
    # Source and sink are the two phases of the same compiled graph-call node.
    # No interface MM input read is omitted by this entry-only execution view.
    path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nentry=Role()\ninput_request=Placeholder()\nvalue=Placeholder()\nentry._graph_call(name='run',inputs=[input_request,value],wait_outputs=[value])\n")
    plan=GraphParser(str(path)).compile()
    registry=native().NativeServiceRegistry(dict(role_name='entry',ip='127.0.0.1',port=0,
        dp_size=0,redis_url=harness.fixture_redis_url(memory.config)))
    transport=ZmqTransport(dict(role='entry',instance_id='entry:local',boot_id='native-export',
        ip='127.0.0.1',port=0,ipc_path='',dp_idx=None),registry,plans={'g':plan})
    role=role_type('entry','',_test_mode=True,_compiled_plans={'g':plan},
        memory_manager=memory,service_registry=registry,transport=transport)
    role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
    return role,registry

def route(plan,memory):
    def forbidden(*args,**kwargs):raise AssertionError('native graph crossed a Python HTTP callback')
    return native().NativeGraphHttpRoute({'run':plan},dict(role='entry',protocol='graph',models=[],
        input_fields=[],text_output='output_text',policies={},cancel_reasons=['user_cancel'],
        interrupt_name='interrupt',native_materialize=True),forbidden,forbidden,forbidden,native_output=memory.native_output_service())
'''


def test_native_graph_export_real_mm_descriptor_materialization_and_original_retirement():
    run_python(BLOCK_OLD + SETUP + r'''
from tokenizers import Tokenizer,models,decoders
async def main(memory,tmp):
    role,registry=setup(memory,tmp)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    try:
        # A distinct native producer owns this physical tensor. Entry must read
        # its descriptor through OutputBridge before acknowledging the result.
        await memory.begin_request_async('source','producer')
        tensor=await memory.create_output_async('tokens','source',(2,),torch.int64,'cpu',session_id='producer')
        tensor.copy_(torch.tensor([65,66],dtype=torch.int64))
        values=await memory.wrap_output_for_return_async({'value':tensor})
        descriptor=values['value'][0].to_dict()
        assert descriptor['source'] is not None and descriptor['value'] is None
        del tensor;gc.collect()
        tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True))
        tokenizer.decoder=decoders.ByteFallback()
        ordinary=role._native_origin_plan('run')
        ordinary.configure_result(dict(decode_text=True,codecs=[dict(tokenizer_json=tokenizer.to_str(),
            token_ids_field='value',text_field='output_text')]),memory.native_output_service())
        exported=ordinary.native_only_export()
        from omni_flow.control_flow.sdk.execution import ControlFlowEngine
        extra=ControlFlowEngine(role.plans['g'],graph_id='extra',local_role='entry',loop=asyncio.get_running_loop())
        try:
            try:role._cancel_coordinator.add_engine(extra._native)
            except (TypeError,RuntimeError,ValueError,native().ProtocolInvariantError) as error:assert 'native' in str(error).lower(),str(error)
            else:raise AssertionError('exported local cancellation accepted a later engine binding')
        finally:await extra.close()
        server.register_route('POST','/graph',route(exported,memory));server.start()
        def forbidden(*args,**kwargs):raise AssertionError('Python graph orchestration used')
        role.start_graph_call=forbidden;role.graph_call_with_cancel=forbidden
        async with aiohttp.ClientSession() as client:
            async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/graph',json=dict(name='run',
                meta=dict(session_id='native-request',gc_id='native-call'),input_params=dict(
                    input_request=dict(messages=[]),value=[{'__omni_transport_adapter_v1__':'omni.tensor-meta/v1','value':descriptor}]))) as response:
                text=await response.text();assert response.status==200,text
                frames=[json.loads(line) for line in text.splitlines()]
                assert all(frame['kind']!='error' for frame in frames),frames
                assert any(isinstance(frame.get('data'),dict) and frame['data'].get('output_text')=='AB' for frame in frames),frames
                assert frames[-1]['kind']=='finish' and frames[-1].get('success',True),frames
        assert role._admission.active_request_count==role._resources.generation_count==role._gp_leases.active_count==0
        assert role._shutdown.admissions==0
        # Source ownership survives entry retirement; the reader did not release
        # the producer grant or create a replacement request/resource owner.
        assert memory.resolve_request('source','producer')
        await memory.finish_request_async('source','producer')
        assert (await memory.request_async('health'))['tmp_used_bytes']==0
    finally:
        await server.aclose();await role.stop_async();registry.stop()
with tensor_memory() as memory,tempfile.TemporaryDirectory() as tmp:
    asyncio.run(asyncio.wait_for(main(memory,tmp),20))
''')


@pytest.mark.parametrize('custom', ['admission', 'cleanup', 'transport'])
def test_native_graph_export_rejects_actual_custom_framework_bindings(custom):
    run_python(BLOCK_OLD + SETUP + f'custom={custom!r}\n' + r'''
async def main(memory,tmp):
    class Business(RoleImpl):
        async def _admit_running_request(self,request,node_key=None,graph_id=None):
            return await super()._admit_running_request(request,node_key,graph_id)
    class Cleanup(RoleImpl):
        async def _finalize_request_resources(self,request,origin):
            return await super()._finalize_request_resources(request,origin)
    role,registry=setup(memory,tmp,Business if custom=='admission' else Cleanup if custom=='cleanup' else RoleImpl)
    try:
        if custom=='transport':
            # Bare SDK callback carries no native implementation evidence.
            role.transport._native.install_admission_callback(lambda *args:None,role._cancel_dispatcher.port)
        plan=role._native_origin_plan('run')
        try:plan.native_only_export()
        except (TypeError,RuntimeError,ValueError,native().ProtocolInvariantError) as error:
            assert any(word in str(error).lower() for word in ('native','python','unverified','admission','cleanup')),str(error)
        else:raise AssertionError('custom framework binding acquired native capability')
        assert role._admission.active_request_count==role._resources.generation_count==0
    finally:await role.stop_async();registry.stop()
with tensor_memory() as memory,tempfile.TemporaryDirectory() as tmp:
    asyncio.run(asyncio.wait_for(main(memory,tmp),15))
''')


def test_native_graph_export_cancels_pending_original_admission_and_joins_rollback():
    run_python(BLOCK_OLD + SETUP + r'''
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main(memory,tmp):
    role,registry=setup(memory,tmp)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    held=RequestKey('capacity-owner','held')
    role.running_limiter.limit=1
    held_future=role._admission.admit_owned(held,'g')
    grant=await asyncio.wrap_future(held_future)
    # The ready Future retains its original OwnedAdmission reservation until
    # commit_context transfers it; dropping that Future would abort the grant.
    assert held_future._role_admission_owner.has_reservation
    role._admission.commit_context(held,grant['generation'])
    pending=None
    try:
        plan=role._native_origin_plan('run').native_only_export()
        server.register_route('POST','/graph',route(plan,memory));server.start()
        async with aiohttp.ClientSession() as client:
            url=f'http://127.0.0.1:{server.get_actual_port()}/graph'
            async def call():
                async with client.post(url,json=dict(name='run',meta=dict(session_id='pending-native'),
                    input_params=dict(input_request=dict(messages=[]),value='queued'))) as response:
                    return response.status,await response.text()
            pending=asyncio.create_task(call())
            async def wait_pending():
                while role._admission.pending_count==0:await asyncio.sleep(.001)
            await asyncio.wait_for(wait_pending(),3)
            assert role._resources.generation_count==0
            async with client.post(url,json=dict(name='interrupt',meta=dict(session_id='pending-native'),input_params={})) as response:
                receipt=await response.json();assert response.status==200,receipt
                assert receipt['state'] in ('accepted','drained') and not receipt.get('failures'),receipt
            # HTTP interrupt is a submission ACK (wait=false). The original
            # graph response and its owner counts prove physical rollback.
            status,text=await asyncio.wait_for(pending,5)
            assert role._admission.pending_count==0
            assert role._resources.generation_count==role._gp_leases.active_count==0
            assert role._shutdown.admissions==0
            assert role._admission.retained_count==1,'cancelled the unrelated capacity owner'
    finally:
        role._admission.release(held,grant['generation'])
        if pending is not None:await asyncio.gather(pending,return_exceptions=True)
        await server.aclose();await role.stop_async();registry.stop()
with tensor_memory() as memory,tempfile.TemporaryDirectory() as tmp:
    asyncio.run(asyncio.wait_for(main(memory,tmp),15))
''')


@pytest.mark.parametrize('tensor_dependency',[False,True])
@pytest.mark.parametrize('native_view',[False,True])
def test_native_graph_export_owned_parser_uses_native_input_and_output_with_real_mm(tensor_dependency,native_view):
    run_python(BLOCK_OLD + SETUP + f'tensor_dependency={tensor_dependency!r}\nnative_view={native_view!r}\n' + r'''
from tokenizers import Tokenizer,models,pre_tokenizers
async def main(memory,tmp):
    import test_native_client as harness
    tokenizer=Tokenizer(models.WordLevel({'[UNK]':0,'hello':1,'assistant':2},unk_token='[UNK]'))
    tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
    binding=native().RustImplementation('entry.parse_text_request',dict(tokenizer_json=tokenizer.to_str(),
        chat_template='{{messages[0].content}} assistant',chat_templates={},special_tokens={},
        content_formats={'chat':'string'}),output_service=memory.native_output_service())
    path=Path(tmp)/'parser.py'
    inputs='input_request,side_tokens' if tensor_dependency else 'input_request'
    path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nentry=Role()\ninput_request=Placeholder()\nside_tokens=Placeholder()\n" +
        f"full_text_ids,sampling_params,request_step=entry.parse_request(inputs=[{inputs}],config={{'join_mode':True}})\n" +
        f"entry._graph_call(name='run',inputs=[{inputs}],wait_outputs=[full_text_ids,sampling_params,request_step])\n")
    plan=GraphParser(str(path)).compile()
    registry=native().NativeServiceRegistry(dict(role_name='entry',ip='127.0.0.1',port=0,dp_size=0,
        redis_url=harness.fixture_redis_url(memory.config)))
    transport=ZmqTransport(dict(role='entry',instance_id='parser:local',boot_id='native-parser',
        ip='127.0.0.1',port=0,ipc_path='',dp_idx=None),registry,plans={'g':plan})
    class Entry(RoleImpl):parse_request=binding
    role=Entry('entry','',_test_mode=True,_compiled_plans={'g':plan},memory_manager=memory,
        service_registry=registry,transport=transport)
    role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    try:
        ordinary=role._native_origin_plan('run')
        ordinary.configure_result(dict(decode_text=True,codecs=[dict(tokenizer_json=tokenizer.to_str(),
            token_ids_field='full_text_ids',text_field='output_text')]),memory.native_output_service())
        exported=ordinary.native_only_export() if native_view else ordinary
        if native_view:
            try:role._engines['g'].boundary.configure_memory(memory)
            except RuntimeError as error:assert 'freezes' in str(error),str(error)
            else:raise AssertionError('native inbound allowed its actual input provider to be replaced')
        server.register_route('POST','/graph',route(exported,memory));server.start()
        def forbidden(*args,**kwargs):raise AssertionError('Python parser/framework callback used')
        role.start_graph_call=forbidden;role.graph_call_with_cancel=forbidden
        inputs=dict(input_request=dict(messages=[dict(role='user',content='hello')],max_tokens=3,step=11))
        if tensor_dependency:
            # A declared extra input uses the same parser's normal known-field
            # projection. Ingress must still materialize it through InputBridge.
            await memory.begin_request_async('side','producer')
            tensor=await memory.create_output_async('side_tokens','side',(2,),torch.int64,'cpu',session_id='producer')
            tensor.copy_(torch.tensor([9,10],dtype=torch.int64))
            wrapped=await memory.wrap_output_for_return_async({'side_tokens':tensor})
            inputs['side_tokens']=[{'__omni_transport_adapter_v1__':'omni.tensor-meta/v1','value':wrapped['side_tokens'][0].to_dict()}]
            del tensor;gc.collect()
        async with aiohttp.ClientSession() as client:
            async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/graph',json=dict(name='run',
                meta=dict(session_id='native-parser'),input_params=inputs)) as response:
                text=await response.text();assert response.status==200,text
                frames=[json.loads(line) for line in text.splitlines()]
                assert all(frame['kind']!='error' for frame in frames),frames
                assert any(isinstance(frame.get('data'),dict) and 'hello' in frame['data'].get('output_text','') for frame in frames),frames
                assert frames[-1]['kind']=='finish' and frames[-1].get('success',True),frames
        assert role._admission.active_request_count==role._resources.generation_count==role._gp_leases.active_count==0
        assert role._resources.physical_count==role._shutdown.admissions==0
        if tensor_dependency:
            assert memory.resolve_request('side','producer')
            assert (await memory.request_async('health'))['tmp_used_bytes']>0
            await memory.finish_request_async('side','producer')
            # Reusing the now retired source descriptor must fail the declared
            # input boundary and drain the new consumer's original owners.
            async with aiohttp.ClientSession() as client:
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/graph',json=dict(name='run',
                    meta=dict(session_id='retired-native-input'),input_params=inputs)) as response:
                    frames=[json.loads(line) for line in (await response.text()).splitlines()]
                    assert any(frame['kind']=='error' for frame in frames),frames
            assert role._admission.active_request_count==role._resources.generation_count==role._gp_leases.active_count==0
            assert role._resources.physical_count==role._shutdown.admissions==0
        assert (await memory.request_async('health'))['tmp_used_bytes']==0
    finally:await server.aclose();await role.stop_async();registry.stop()
with tensor_memory() as memory,tempfile.TemporaryDirectory() as tmp:
    asyncio.run(asyncio.wait_for(main(memory,tmp),20))
''')
