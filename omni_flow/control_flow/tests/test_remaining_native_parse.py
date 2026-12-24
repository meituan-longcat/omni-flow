"""Real native activation/ACK/drain for the remaining example request policies."""
from pathlib import Path
import pytest
from test_python_roles import BLOCK_OLD, run_python

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / 'examples'
_POLICY_DIRS = {
    'personaplex': 'personaplex',
    'llama_asr': 'llama_asr',
    'llama_moe_asr': 'llama_moe_asr',
    'bagel': 'bagel_pipeline',
    'solar_h3': 'solar_h3_pipeline',
    'lingbot_world': 'lingbot_world_v2_pipeline',
}

@pytest.mark.parametrize(
    'policy',
    [name for name, dirname in _POLICY_DIRS.items() if (_EXAMPLES_DIR / dirname).is_dir()],
)
@pytest.mark.parametrize('invalid', [False, True])
def test_native_graph_request_owner(policy, invalid):
    run_python(BLOCK_OLD + f'policy={policy!r}\ninvalid={invalid!r}\n' + r'''
import asyncio, tempfile, json
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
from omni_flow.data_flow.client.types import AllocationInfo
from tokenizers import Tokenizer, models

async def main(memory):
    files=tempfile.TemporaryDirectory()
    image=Path(files.name)/'image';image.write_bytes(b'fixture')
    if policy in ('solar_h3','lingbot_world'):
        config={'max_frames':9600};names=['normalized_request','hash_id']
        payload={'prompt':'move','image':str(image),'interactive':True,'generation_id':'gen'}
        if invalid:payload['image']=str(image)+'-missing'
    elif policy == 'personaplex':
        config={}; names=['generation_id','frame_sequence_no','audio','sampling_params']
        payload={'audio':[0.,0.], 'sequence_no':1}
        if invalid: payload['operation']='reset'
    elif policy in ('llama_asr','llama_moe_asr'):
        config={'audio_pad_token_id':3,'eos_token_id':2} if policy=='llama_asr' else {'audio_start_token_id':134}
        names=['full_text_ids','audio','hash_id','return_timestamps','sampling_params']
        payload={'messages':[{'role':'user','content':[{'type':'audio_url','audio_url':{'url':'sample'}}]}],
            'max_tokens':4,'return_timestamps':True}
        if invalid: payload['messages']=[]
    else:
        tok=Tokenizer(models.WordLevel({'unk':0,'draw':1},unk_token='unk'))
        config={'tokenizer':{'tokenizer_json':tok.to_str(),'chat_template':None,'content_formats':{}}}
        names=['full_text_ids','vit_image','vae_image','modality_offset','sampling_params']
        payload={'task':'i2i','messages':[{'role':'user','content':[{'type':'text','text':'draw'},
            {'type':'image_url','image_url':{'url':'sample'}}]}], 'height':16,'width':16}
        if invalid: payload['messages']=[]
    binding=native().RustImplementation(policy+'.parse_request',config)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role, Placeholder\nentry=Role()\ninput_request=Placeholder()\n"+
            ','.join(names)+"=entry.parse_request(inputs=[input_request],config={'join_mode':True,'tensor_output_storage':'inline'})\n"+
            "entry._graph_call(name='run',inputs=[input_request],wait_outputs_or=["+','.join('['+name+']' for name in names)+"])\n")
        if policy in ('solar_h3','lingbot_world'):
            from omni_flow.compute_flow.entry.preprocess.native_role import NativeRequestRole
            class Entry(NativeRequestRole):
                REQUEST_IMPLEMENTATION=policy+'.parse_request'
                def native_request_config(self):return config
        else:
            class Entry(RoleImpl):parse_request=binding
        role=Entry('entry','',config={},_test_mode=True,_compiled_plans={'g':GraphParser(str(path)).compile()},memory_manager=memory)
        role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
        try:
            handle=await role.start_graph_call('run','session-from-owner',{'input_request':payload},gc_id='g',cancel_pre_call=False)
            frames=[f async for f in handle];await handle.drain()
            if invalid: assert any(not f.success for f in frames),frames
            else:
                assert frames[-1].is_system_finish and all(f.success for f in frames),frames
                def inline(v):
                    if isinstance(v,AllocationInfo):return v.value
                    if isinstance(v,list):return [inline(x) for x in v]
                    return v
                fields={}
                for f in frames:
                    for k,v in f.wait_outputs_or.items():
                        v=inline(v)
                        fields[k]=v[0] if isinstance(v,list) and len(v)==1 else v
                if policy in ('solar_h3','lingbot_world'):
                    if policy=='solar_h3':from omni_flow.examples.solar_h3_pipeline.contracts import VideoRequest
                    else:from omni_flow.examples.lingbot_world_v2_pipeline.contracts import VideoRequest
                    from omni_flow.compute_flow.encoder.affinity import encoder_affinity_key
                    normalized=json.loads(fields['normalized_request'])
                    assert normalized['request']==VideoRequest.parse(payload,max_frames=9600).to_dict(),normalized
                    assert fields['hash_id']==encoder_affinity_key(normalized['request'])
                    assert normalized['started_ns']>0
                elif policy=='personaplex':assert fields['generation_id']=='session-from-owner',fields
                elif policy.startswith('llama'):assert fields['return_timestamps'] is True,fields
                else:assert fields['full_text_ids']==[151652,151655,151653,151652,151654,151653,151644,1,151645],fields
            assert role._admission.active_request_count==0
        finally:
            await role.stop_async()
            files.cleanup()
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')
