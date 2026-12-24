"""Exercise the linked Entry parser through real native graph activation/ACK."""
import pytest
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('bad_media', [False, True])
def test_request_node_executes_without_python_business_callback(bad_media):
    run_python(BLOCK_OLD + f'bad_media={bad_media!r}\n' + r'''
import asyncio, json, tempfile
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory

async def main(memory):
    binding=native().RustImplementation('whisper.parse_request', dict(
        decoder_start_token_id=10,default_max_new_tokens=256,
        tokens={'<|en|>':1,'<|transcribe|>':3,'<|notimestamps|>':5},language_aliases={'en':'en'}))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role, Placeholder\nentry=Role()\ninput_request=Placeholder()\naudio,input_ids,sampling_params,hash_id=entry.parse_request(inputs=[input_request],config={'join_mode':True,'tensor_output_storage':'inline'})\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[audio,input_ids,sampling_params,hash_id])\n")
        class Entry(RoleImpl):
            parse_request=binding
        role=Entry('entry','',_test_mode=True,_compiled_plans={'g':GraphParser(str(path)).compile()},memory_manager=memory)
        role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
        request=dict(audio={'url':'file:///test.wav'},max_tokens=3,regex='[a-z]+')
        if bad_media: request['language']='unsupported'
        try:
            handle=await role.start_graph_call('run','s',{'input_request':request},gc_id='g',cancel_pre_call=False)
            frames=[frame async for frame in handle];await handle.drain()
            if bad_media:
                assert any(not frame.success for frame in frames),frames
            else:
                assert frames[-1].is_system_finish,frames
                assert all(frame.success for frame in frames),frames
                fields={}
                for frame in frames:
                    from omni_flow.data_flow.client.types import AllocationInfo
                    def inline(value):
                        if isinstance(value, AllocationInfo):
                            assert value.source is None
                            return value.value
                        if isinstance(value, list): return [inline(v) for v in value]
                        return value
                    for key,value in frame.wait_outputs_or.items():
                        value=inline(value)
                        if isinstance(value,list) and len(value)==1: value=value[0]
                        fields[key]=value
                assert fields['input_ids']==[10,1,3,5],fields
                assert fields['audio']=={'url':'file:///test.wav'},fields
                from omni_flow.compute_flow.encoder.affinity import encoder_affinity_key
                assert fields['hash_id']==encoder_affinity_key(request['audio']),fields
                assert json.loads(fields['sampling_params'])['regex']=='[a-z]+'
            assert role._admission.active_request_count==0
        finally:
            await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')
