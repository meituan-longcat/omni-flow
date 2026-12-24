import asyncio
import json
import pytest
from tokenizers import Tokenizer,models,pre_tokenizers
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform
from omni_flow.control_flow.tests.native_request_harness import native_request
from omni_flow.examples.minicpmo_4_5.role_impl.request import build_prompt_layout,content_hash,normalize_chat_request


def config():
    alphabet=sorted(pre_tokenizers.ByteLevel.alphabet())
    t=Tokenizer(models.BPE({c:i for i,c in enumerate(alphabet)},merges=[]))
    t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    return {'tokenizer':{'tokenizer_json':t.to_str(),'chat_template':"{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}<assistant>{% if use_tts_template %}<|tts_bos|>{% endif %}",'content_formats':{'chat':'string'}},'unk_token_id':128244,'tts_end_token_ids':[151645,151704]}


def run(payload,cfg=None):
    return asyncio.run(transform(native().RustImplementation('minicpmo.prepare_request',cfg or config()),{'input_request':payload}))


def payload():
    return {'messages':[{'role':'system','content':[{'type':'audio_url','audio_url':{'url':'ref.wav','id':'reference:v1'}},{'type':'text','text':'voice'}]}, {'role':'user','content':[{'type':'image_url','image_url':{'url':'a.jpg'}},{'type':'text','text':'然后🙂'},{'type':'video_url','video_url':{'url':'v.mp4'}},{'type':'audio_url','audio_url':{'url':'question.wav'}}]}]}


@pytest.mark.parametrize('continuation',[False,True])
@pytest.mark.parametrize('modalities',[['text'],['text','audio']])
def test_prompt_ids_media_hashes_and_talker_context_match(continuation,modalities):
    from transformers import PreTrainedTokenizerFast
    c=config();tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(c['tokenizer']['tokenizer_json']),chat_template=c['tokenizer']['chat_template'])
    # Original policy uses its documented fallback when tokenizer has no unk.
    request=payload();request.update(modalities=modalities,input_extra_infos={'history_continuation':continuation},talker_step=9,max_tokens=17,tts_sampling_params={'seed':4})
    normalized=normalize_chat_request(request)
    layout=build_prompt_layout(tokenizer,normalized['messages'],audio_enabled='audio' in modalities,history_continuation=continuation)
    frames=run(request);control=frames[-1]
    assert control['full_text_ids']==layout.input_ids
    assert control['visual_count']==2 and control['audio_count']==2
    for frame,item,offset in zip(frames,layout.media,layout.offsets):
        assert frame[item.modality]==item.payload
        assert frame['modality_offset']==offset
        assert frame['hash_id']==content_hash(item.payload,modality=item.modality)
    extra=json.loads(control['input_extra_infos']);sampling=json.loads(control['sampling_params'])
    assert extra['reference_audio']==layout.reference_audio
    assert extra['talker_request_step']==9 and extra['prompt_token_count']==len(layout.input_ids)
    assert extra['tts_sampling_params']=={'seed':4}
    assert sampling['max_new_tokens']==17 and sampling['no_stop_trim'] is True and sampling['sampling_seed']==42


def test_real_graph_outputs_use_shared_owner():
    out=native_request('minicpmo.parse_request',config(),payload(),['full_text_ids','input_extra_infos'])
    assert out['full_text_ids']==run(payload())[-1]['full_text_ids']


@pytest.mark.parametrize('patch',[{'modalities':[]},{'modalities':['video']},{'messages':[]},{'tts_sampling_params':{'unknown':1}}])
def test_invalid_inputs(patch):
    request=payload();request.update(patch)
    with pytest.raises(ValueError):run(request)


@pytest.mark.parametrize('template',[
    '<|tts_bos|>',
    '<|tts_bos|>__OMNI_MINICPMO_IMAGE_123__',
    '{% for m in messages %}{{m.content}}{{m.content}}{% endfor %}<|tts_bos|>',
])
def test_missing_unknown_duplicate_markers_fail(template):
    c=config();c['tokenizer']['chat_template']=template
    with pytest.raises(ValueError,match='marker'):run(payload(),c)
