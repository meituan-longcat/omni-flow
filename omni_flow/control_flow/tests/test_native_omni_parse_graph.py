"""Qwen Omni's native multimodal request policy against existing frame semantics."""
import pytest
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('policy', ['omni', 'generic', 'asr'])
def test_omni_multimodal_frames_and_realtime_prefix_match_reference(policy):
    run_python(BLOCK_OLD + f'policy={policy!r}\n' + r'''
import asyncio,json,tempfile,copy
from pathlib import Path
from types import SimpleNamespace
from tokenizers import Tokenizer,models,pre_tokenizers
from transformers import PreTrainedTokenizerFast
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory,collect_tensor_results
from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer
from omni_flow.compute_flow.entry.preprocess.chat_template import process_messages
from omni_flow.examples.qwen3_omni.role_impl.thinker_request import Qwen3OmniThinkerRequestParser
# Normalization is tested in the native policy crate; rendering and wire
# projection below retain their independent reference checks.
normalize_chat_request=native().RustImplementation("qwen3_omni.normalize_request",{}).transform
vocab={'[UNK]':0,'hello':1,'world':2,'user':3,'assistant':4,'generation':5,'start':6}
backend=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'));backend.pre_tokenizer=pre_tokenizers.Whitespace()
template="{% for m in messages %}{{ m['role'] }} {% if m['content'] is string %}{{ m['content'] }} {% else %}{% for c in m['content'] %}{% if c['type']=='text' %}{{ c['text'] }} {% elif c['type']=='image' %}<|image_pad|> {% elif c['type']=='video' %}<|video_pad|> {% elif c['type']=='audio' %}<|audio_pad|> {% endif %}{% endfor %}{% endif %}<|im_end|> {% endfor %}{% if add_generation_prompt %}assistant generation start{% endif %}"
source=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',chat_template=template,
    additional_special_tokens=['<|image_pad|>','<|video_pad|>','<|audio_pad|>','<|im_end|>'])
wrapper=NativeRequestTokenizer(source);wrapper.initialize()
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.native_graph import bind_request_parser, tokenizer_config
from omni_flow.examples.qwen3_asr.role_impl.sglang_backend_request import Qwen3ASRRequestParser
from omni_flow.examples.qwen3_asr.role_impl.ctc_request import normalize_language, timestamp_request_fields
cls=Qwen3ASRRequestParser if policy=='asr' else Qwen3OmniThinkerRequestParser if policy=='omni' else RequestParser
parser=cls.__new__(cls)
parser.tokenizer=wrapper;parser.model_config={}
if policy in ('omni','asr'):
    implementation,config=parser.native_graph_config()
else:
    parser.model_config={kind+'_token_id':source.convert_tokens_to_ids('<|'+kind+'_pad|>') for kind in ['image','video','audio']}
    implementation='entry.parse_multimodal_request'
    config={'tokenizer':tokenizer_config(parser),'modality_tokens':{kind:sorted(ids) for kind,ids in parser._resolve_modality_token_ids().items()}}
assert config['tokenizer']['content_formats']=={'chat':'openai'},config
node='entry.interface.parse_request'
node_config={'join_mode':True,'request_parser':{'implementation':implementation}}
plan=SimpleNamespace(interface_nodes=[node],config_for=lambda name:node_config)
entry=SimpleNamespace(name='entry',plans={'g':plan},_request_parser_for=lambda cfg:SimpleNamespace(key='parser'),
    _inline_request_parsers={'parser':parser},_engine_forward_fns={},_forward_fns={},_forward_legacy={},
    bind_rust_implementation=lambda name,config:native().RustImplementation(name,config))
bind_request_parser(entry)
binding=entry._forward_fns[node]
parser._frame0_extra_fields=lambda **kwargs:{'unexpected':True}
try:bind_request_parser(entry)
except TypeError:pass
else:raise AssertionError('custom frame hook bypassed')
del parser._frame0_extra_fields

# Keep legacy rendering/frame assembly strictly in the test reference; Entry
# startup assets deliberately no longer inherit Python request execution.
from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
class Reference(cls, RequestParsingMixin):
    pass
reference=Reference.__new__(Reference)
reference.__dict__.update(vars(parser))

def expected(raw):
    raw=json.loads(raw) if isinstance(raw,str) else raw
    req=normalize_chat_request(raw) if policy=='omni' else raw
    from omni_flow.control_flow.tests.fixtures.reference_cases.media_preprocess import prepare_request_media
    req=prepare_request_media(SimpleNamespace(),SimpleNamespace(),{'input_request':req})['input_request']
    prepared=native().prepare_chat_request(req);req=prepared['request']
    messages,images,videos,audios=process_messages(prepared['messages'],'openai')
    if policy=='asr':
        sampling=req['sampling_params']
        if float(sampling.get('temperature') or 0)==0:sampling['temperature']=0.01
        sampling.setdefault('top_p',1.0)
        language=normalize_language(req.get('language'))
        flags=timestamp_request_fields(req)
        reference._frame0_extra_fields=lambda **kw:flags
        prompt='<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage '+normalize_language(req.get('language'))+'<asr_text>'
        ids=source.encode(prompt,add_special_tokens=False)
    elif req.get('raw_text'):
        text=''.join(m['content'] if isinstance(m['content'],str) else ''.join(c.get('text','') for c in m['content'] if c['type']=='text') for m in messages)
        ids=source.encode(text)
    else:ids=source.apply_chat_template(messages,add_generation_prompt=True,return_dict=False,**req.get('chat_template_kwargs',{}))
    extra=req.get('input_extra_infos',{})
    if policy=='omni' and not req.get('raw_text') and extra.get('realtime') and int(req.get('step') or 0)>0 and extra.get('realtime_previous_token_id') is not None:
        previous=extra['realtime_previous_token_id'];ended=previous==source.convert_tokens_to_ids('<|im_end|>')
        ids=source.encode('\n' if ended else '<|im_end|>\n',add_special_tokens=False)+ids
    step=req.get('step',req['sampling_params'].get('step'))
    values={k:req[k] for k in ['sampling_params','input_extra_infos','diffusion_params'] if k in req}
    parsed=(step,ids,images,videos,audios,values,req)
    meta=SimpleNamespace(session_id='s',gc_id='g',config_from_graph={'join_mode':True})
    return list(reference._emit_parsed_request_frames(meta,parsed,(0,0,0)))
def unwrap(value):
    if isinstance(value,AllocationInfo):return value.value
    if isinstance(value,list):return [unwrap(v) for v in value]
    return value
def semantic(frame):
    frame=dict(frame)
    for key in ('sampling_params','input_extra_infos','diffusion_params'):
        if key in frame:frame[key]=json.loads(frame[key])
    return frame

async def main(memory):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        names='full_text_ids,modality_count,image_count,video_count,audio_count,request_step,max_new_tokens,sampling_params,input_extra_infos,diffusion_params,pad_token_id,hash_id,modality_offset,modality_source_length,image,vit_image,video,audio'
        if policy=='asr':names+=',return_timestamps,alignment_language'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nentry=Role()\ninput_request=Placeholder()\n"+names+"=entry.parse_request(inputs=[input_request],config={'join_mode':True})\nentry._graph_call(name='run',inputs=[input_request],wait_outputs_or=[[full_text_ids,modality_count,image_count,video_count,audio_count,request_step,max_new_tokens,sampling_params,input_extra_infos],[pad_token_id,hash_id,modality_offset,modality_source_length,image,vit_image],[pad_token_id,hash_id,modality_offset,modality_source_length,video],[pad_token_id,hash_id,modality_offset,modality_source_length,audio]])\n")
        if policy=='asr':
            path.write_text(path.read_text().replace('sampling_params,input_extra_infos],[pad_token_id','sampling_params,input_extra_infos,return_timestamps,alignment_language],[pad_token_id'))
        entry.bind_rust_implementation=lambda name,options,**services:native().RustImplementation(
            name,options,output_service=memory.native_output_service(),**services)
        bind_request_parser(entry)
        class Entry(RoleImpl):parse_request=entry._forward_fns[node]
        role=Entry('entry','',_test_mode=True,_compiled_plans={'g':GraphParser(str(path)).compile()},memory_manager=memory)
        role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
        base={'messages':[{'role':'user','content':'hello'}]}
        cases=[base,dict(base,modalities=['text'],voice='voice',seed=7,regex='[a-z]+'),dict(base,raw_text=True,max_tokens=0)]
        for kind in ('image','video','audio'):
            for descriptor in ['example://content',{'url':'example://first','id':'stable','settings':{'scale':1.5,'note':'中文🙂'}}]:
                cases.append({'messages':[{'role':'user','content':[{'type':'text','text':'hello'},{'type':kind+'_url',kind+'_url':descriptor}]}]})
        cases.append({'messages':[{'role':'user','content':[{'type':'image_url','image_url':'a'},{'type':'text','text':'world'}, {'type':'audio_url','audio_url':{'url':'b','id':'second'}},{'type':'text','text':'hello'},{'type':'image_url','image_url':'c'}]}], 'step':2})
        for previous in [None,source.convert_tokens_to_ids('<|im_end|>'),1]:
            cases.append(dict(cases[-1],step=3,input_extra_infos={'realtime':True,'realtime_previous_token_id':previous}))
        cases += [json.dumps(case,ensure_ascii=False) for case in cases[:10]]
        cases += [dict(base,modalities=[]),{'messages':[]},dict(base,modalities=['video']),
            {'messages':[{'role':'user','content':[{'type':'image_url','image_url':{}}]}]},
            {'messages':[{'role':'user','content':[{'type':'image_url','image_url':'a'},{'type':'image_url','image_url':'b'}]}]}]
        if policy=='asr':
            audio={'messages':[{'role':'user','content':[{'type':'audio_url','audio_url':{'url':'file://test.wav'}}]}]}
            cases += [dict(audio,language=lang,return_timestamps=flag) for lang in ['zh','English','ar','bad',None,1] for flag in [True,False]]
            cases += [dict(audio,return_timestamps=1),dict(audio,return_timestamps=True,input_extra_infos={'return_time_stamps':False}),dict(audio,raw_text=True)]
        try:
            for index,request in enumerate(cases):
                if policy in ('generic','asr'):
                    request=json.loads(request) if isinstance(request,str) else copy.deepcopy(request)
                    request.setdefault('max_tokens',2048)
                try:want=expected(copy.deepcopy(request))
                except (ValueError,TypeError):want=None
                handle=await role.start_graph_call('run','s',{'input_request':request},gc_id=str(index),cancel_pre_call=False)
                frames,decoded=await collect_tensor_results(memory,handle)
                if want is None:
                    assert any(not f.success for f in frames),(index,frames)
                    continue
                assert all(f.success for f in frames),(index,request,frames)
                actual=[]
                for frame,values in zip(frames,decoded):
                    if not frame.wait_outputs_or:continue
                    fields={}
                    for key,value in values.items():
                        if isinstance(value,list) and len(value)==1:value=value[0]
                        fields[key]=value
                    actual.append(fields)
                assert [semantic(f) for f in actual]==[semantic(f) for f in want],(index,actual,want)
                assert frames[-1].is_system_finish
            # Cancel a multi-frame call through the existing owner while output is queued.
            pending=await role.start_graph_call('run','cancel',{'input_request':dict(cases[9],max_tokens=2048)},gc_id='cancel',cancel_pre_call=False)
            await pending.cancel('test_cancel')
            await pending.drain()
            assert role._admission.active_request_count==0
        finally:await role.stop_async();wrapper.close()
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')
