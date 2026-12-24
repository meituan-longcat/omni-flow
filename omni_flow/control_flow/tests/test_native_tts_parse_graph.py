"""Native TTS graph parsing compared with the pre-migration compute contract."""
import pytest
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('model', ['fish', 'qwen'])
def test_tts_native_graph_policy_matches_existing_contract(model):
    run_python(BLOCK_OLD + f'model={model!r}\n' + r'''
import asyncio, json, tempfile
from pathlib import Path
from types import SimpleNamespace
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.compute_flow.entry.preprocess.native_graph import bind_request_parser
from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, AddedToken
from transformers import PreTrainedTokenizerFast
if model=='fish':
    from omni_flow.examples.fish_speech_s2_pro.role_impl.talker_request import FishSpeechS2ProTalkerRequestParser as Parser
else:
    from omni_flow.examples.qwen3_tts.role_impl.talker_request import Qwen3TTSTalkerRequestParser as Parser
chars=sorted(pre_tokenizers.ByteLevel.alphabet())
backend=Tokenizer(models.BPE({c:i for i,c in enumerate(chars)},[]))
backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
backend.decoder=decoders.ByteLevel(add_prefix_space=False,use_regex=False)
backend.add_special_tokens([AddedToken(s,special=True) for s in ('<|im_start|>','<|im_end|>','<|speaker:0|>','<|voice|>')])
hf_tok=PreTrainedTokenizerFast(tokenizer_object=backend)
reference=Parser.__new__(Parser)
reference.host=SimpleNamespace(memory_manager=object())
reference.tokenizer=NativeRequestTokenizer(hf_tok)
reference.backend_params={}
reference.default_max_new_tokens=2048
reference.default_voice='Vivian'
reference.request_hf_config=SimpleNamespace(
    eos_token_id=99,tts_model_type='custom_voice',
    tts_bos_token_id=1,tts_eos_token_id=2,tts_pad_token_id=3,
    talker_config=SimpleNamespace(
        codec_eos_token_id=99,vocab_size=2048,text_vocab_size=1024,
        codec_pad_id=10,codec_bos_id=11,codec_think_id=12,codec_nothink_id=13,
        codec_think_bos_id=14,codec_think_eos_id=15,
        spk_id={'vivian':20},codec_language_id={'english':30},spk_is_dialect={},
    ),
)
implementation,config=reference.native_graph_config()
# Real startup selection must bind the declared native policy, not a Python hook.
node='entry.interface.parse_request'
node_config={'join_mode':True,'request_parser':{'implementation':implementation}}
plan=SimpleNamespace(interface_nodes=[node],config_for=lambda name:node_config)
entry=SimpleNamespace(name='entry',plans={'g':plan},_request_parser_for=lambda cfg:SimpleNamespace(key='parser'),
    _inline_request_parsers={'parser':reference},_engine_forward_fns={},_forward_fns={},_forward_legacy={},
    bind_rust_implementation=lambda name,config:native().RustImplementation(name,config))
bind_request_parser(entry)
binding=entry._forward_fns[node]
metadata_binding=native().RustImplementation(implementation,{k:v for k,v in config.items() if k!='tokenizer_json'})
# An instance override must be rejected rather than silently bypassed.
reference.normalize_request=lambda raw:raw
try:
    reference.native_graph_config()
except TypeError as error:
    assert 'custom normalize_request' in str(error)
else: raise AssertionError('custom business override was bypassed')
del reference.normalize_request

def expected(raw):
    # Independent public Compute request schema remains available to model code.
    import hashlib
    from omni_flow.examples.fish_speech_s2_pro.request import normalize_fish_speech_request
    from omni_flow.examples.qwen3_tts.request import normalize_qwen3_tts_request
    from omni_flow.examples.qwen3_tts.role_impl.sampling import derive_qwen3_tts_sampling_seeds
    request=(normalize_fish_speech_request(raw) if model=='fish' else normalize_qwen3_tts_request(raw,default_voice='Vivian'))
    raw_json=raw if isinstance(raw,str) else json.dumps(raw,ensure_ascii=False)
    sampling=request.sampling.to_dict()
    maximum=int(sampling.pop('max_new_tokens',None) or 2048)
    seed=sampling.pop('seed',None)
    if seed is not None:sampling['sampling_seed']=int(seed)
    sampling['max_new_tokens']=maximum
    sampling.setdefault('temperature',.8);sampling.setdefault('top_p',.8)
    sampling['stop_token_ids']=[99]
    if model=='qwen':
        sampling['repetition_penalty']=1.0
        for name,value in [('temperature',.9),('top_p',1.0),('top_k',50)]:
            if getattr(request.sampling,name) is None:sampling[name]=value
        if seed is not None:sampling['sampling_seed']=derive_qwen3_tts_sampling_seeds(seed)[0]
    transport=json.loads(raw_json);transport['stream']=request.stream
    return {'parsed_request':raw_json,'request_step':-1,
        'request_hash':int.from_bytes(hashlib.blake2b(raw_json.encode(),digest_size=4).digest(),'little')&0x7fffffff,
        'max_new_tokens':maximum,'sampling_params':json.dumps(sampling),
        'input_extra_infos':json.dumps({'tts_request':json.dumps(transport,ensure_ascii=False),
            'model_family':'fish_speech' if model=='fish' else 'qwen3_tts'},ensure_ascii=False)}

def inline(value):
    if isinstance(value,AllocationInfo):
        assert value.source is None
        return value.value
    if isinstance(value,list):return [inline(v) for v in value]
    return value

async def main(memory):
    with tempfile.TemporaryDirectory() as tmp:
        prompt_path=Path(tmp)/'prompt_graph.py'
        prompt_path.write_text("from omni_flow.control_flow.sdk.graph import Role, Placeholder\nentry=Role()\ntts_request=Placeholder()\nparsed_request,full_text_ids,max_new_tokens=entry.parse_request(inputs=[tts_request],config={'join_mode':True,'tensor_output_storage':'inline'})\nentry._graph_call(name='run',inputs=[tts_request],wait_outputs=[parsed_request,full_text_ids,max_new_tokens])\n")
        class PromptEntry(RoleImpl): parse_request=binding
        prompt_role=PromptEntry('entry','',_test_mode=True,_compiled_plans={'g':GraphParser(str(prompt_path)).compile()},memory_manager=memory)
        prompt_role.start();prompt_role._ensure_engine('g');prompt_role._install_cancel_coordinator(asyncio.get_running_loop())
        try:
            handle=await prompt_role.start_graph_call('run','s',{'tts_request':{'input':'hello world'}},gc_id='prompt',cancel_pre_call=False)
            frames=[frame async for frame in handle];await handle.drain()
            assert all(frame.success for frame in frames) and frames[-1].is_system_finish,frames
            prompt_fields={k:inline(v) for frame in frames for k,v in frame.wait_outputs_or.items()}
            assert prompt_fields['full_text_ids'] and len(prompt_fields['full_text_ids'][0])>0,prompt_fields
        finally:await prompt_role.stop_async()

async def main_metadata(memory):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role, Placeholder\nentry=Role()\ntts_request=Placeholder()\nparsed_request,request_step,request_hash,max_new_tokens,sampling_params,input_extra_infos=entry.parse_request(inputs=[tts_request],config={'join_mode':True,'tensor_output_storage':'inline'})\nentry._graph_call(name='run',inputs=[tts_request],wait_outputs=[parsed_request,request_step,request_hash,max_new_tokens,sampling_params,input_extra_infos])\n")
        class Entry(RoleImpl): parse_request=metadata_binding
        role=Entry('entry','',_test_mode=True,_compiled_plans={'g':GraphParser(str(path)).compile()},memory_manager=memory)
        role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
        cases=[{'input':'你好 🙂'}, {'text':' alternative '},
            {'input':'hi','temperature':'0.9','top_k':3.8,'max_new_tokens':'4','seed':0},
            {'input':'hi','seed':2147483650,'temperature':1e-7,'metadata':{'float':1e20}},
            {'input':'hi','stream':True,'response_format':'pcm','stream_format':'ndjson'},
            {'input':'hi','references':[{'audio':{'uri':'opaque://ref'},'text':'hello'}]},
            {'input':'hi','references':[{'audio':'ref','text':'hello'}],'ref_audio':'ref','ref_text':'hello'},
            {'input':'hi','ref_text':'hello'}, {'input':'hi','ref_audio':'ref'},
            {'input':'hi','task_type':'VoiceDesign','instructions':'soft'},
            {'input':'hi','task_type':'Base','ref_audio':'ref','x_vector_only_mode':True},
            {'input':'hi','x_vector_only_mode':False},
            {'input':'hi','token_count':8,'duration_tokens':8,'repetition_penalty':1.5}]
        for field,bad in [('stream',None),('stream',1),('temperature',True),('top_p',2),('top_k',-1),
            ('seed',True),('max_new_tokens',0),('speed',5),('references',{}),('input',''),('voice',12),
            ('response_format','bad'),('stream_format','bad'),('split_granularity','bad'),('task_type','bad'),
            ('x_vector_only_mode',None),('duration_tokens',0),('initial_codec_chunk_frames',-1)]:
            cases.append({'input':'hi',field:bad})
        cases += [{'input':'hi','text':'conflict'}, {'input':'hi','stream':True},
            {'input':'hi','token_count':3,'duration_tokens':4},
            {'input':'hi','references':[{'audio':'a','source':'b','text':'ref'}]},
            {'input':'hi','references':[{'audio':'a','text':'ref'}],'ref_audio':'b'}]
        cases += [json.dumps(case,ensure_ascii=False,indent=2) for case in cases[:13]]
        try:
            for index,raw in enumerate(cases):
                try: want=expected(raw)
                except (ValueError,TypeError):want=None
                handle=await role.start_graph_call('run','s',{'tts_request':raw},gc_id=str(index),cancel_pre_call=False)
                frames=[frame async for frame in handle];await handle.drain()
                if want is None:
                    assert any(not frame.success for frame in frames),(index,raw,frames)
                    continue
                assert all(frame.success for frame in frames),(index,raw,frames)
                fields={}
                for frame in frames:
                    for key,value in frame.wait_outputs_or.items():
                        value=inline(value)
                        if isinstance(value,list) and len(value)==1:value=value[0]
                        fields[key]=value
                for key in ('parsed_request','request_hash','request_step','max_new_tokens'):
                    assert fields[key]==want[key],(index,key,fields[key],want[key])
                assert json.loads(fields['sampling_params'])==json.loads(want['sampling_params']),(index,fields,want)
                actual_extra=json.loads(fields['input_extra_infos']);expected_extra=json.loads(want['input_extra_infos'])
                assert actual_extra==expected_extra,(index,actual_extra,expected_extra)
                assert frames[-1].is_system_finish
            assert role._admission.active_request_count==0
        finally:await role.stop_async()
try:
    with tensor_memory() as memory:
        asyncio.run(main(memory))
    with tensor_memory() as memory:
        asyncio.run(main_metadata(memory))
finally:
    reference.tokenizer.close()
''')
