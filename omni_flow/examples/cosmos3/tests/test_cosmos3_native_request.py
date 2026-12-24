"""Check model inputs against the existing public request contract."""
import asyncio
import hashlib
import json
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform
from omni_flow.control_flow.tests.native_request_harness import native_request
from omni_flow.examples.cosmos3.contracts import Cosmos3Request, format_json_video_prompt


def config():
    # Byte-level alphabet makes every prompt byte observable, including JSON spaces.
    alphabet=sorted(pre_tokenizers.ByteLevel.alphabet())
    tok=Tokenizer(models.BPE({c:i for i,c in enumerate(alphabet)},merges=[]))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    return {'tokenizer':{'tokenizer_json':tok.to_str(),
        'chat_template':"{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}assistant:",
        'content_formats':{'chat':'string'}},'eos_token_id':300,'vision_start_token_id':301}


def run(payload):
    return asyncio.run(transform(native().RustImplementation('cosmos3.prepare_request',config()),{'input_request':payload}))[0]


def expected_ids(prompt,request):
    c=config();tok=Tokenizer.from_str(c['tokenizer']['tokenizer_json'])
    text=''
    if request.use_system_prompt:text+='system:You are a helpful assistant who will generate videos from a give prompt.;'
    text+='user:'+prompt+';assistant:'
    return tok.encode(text,add_special_tokens=False).ids[:4096]+[300,301]



@pytest.mark.parametrize('payload',[
    {'prompt':'海洋🙂'},
    {'prompt':'{"景色":"海洋🙂"}','negative_prompt':'{"details":"fog"}','use_system_prompt':True},
    {'prompt':'{"duration":"7s","fps":24,"resolution":{"H":720,"W":1280}}','add_duration_template':False,'add_resolution_template':False},
    {'prompt':'scene','mode':'i2v','image':'image.png','model_variant':'nano'},
    {'prompt':'scene','mode':'policy','video':'video.mp4','domain_name':'robot'},
    {'prompt':'scene','mode':'forward-dynamics','image':'image.png','action':[[.1,.2]]*16},
    {'messages':[{'role':'user','content':[{'type':'text','text':'scene'},{'type':'image_url','image_url':{'url':'image.png'}}]}],'mode':'inverse_dynamics'},
    {'prompt':'{}','num_frames':1},
    {'prompt':'x'*5000},
])
def test_generator_matches_contract_and_prompt_tokens(payload):
    request=Cosmos3Request.from_graph_value(payload);params=request.diffusion_params();frame=run(payload)
    assert json.loads(frame['diffusion_params'])==params
    for key,prompt in [('positive_input_ids',request.prompt),('negative_input_ids',request.negative_prompt)]:
        if params.get('add_duration_template',True) is False and params.get('add_resolution_template',True) is False:
            try:prompt=json.dumps(json.loads(prompt))
            except ValueError:pass
        else:prompt=format_json_video_prompt(prompt,params)
        assert frame[key]==expected_ids(prompt,request)
    identity={'media':request.condition_media,'action':request.action,'controls':params}
    digest=hashlib.sha256(json.dumps(identity,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).digest()
    assert frame['hash_id']==digest.hex()


def test_native_graph_preserves_action_shape_and_dtype():
    payload={'prompt':'scene','mode':'forward_dynamics','image':'x','action':[[.25,.5]]*16}
    out=native_request('cosmos3.parse_request',config(),payload,['positive_input_ids','negative_input_ids','condition_action'],dtypes={'positive_input_ids':'torch.int32','negative_input_ids':'torch.int32','condition_action':'torch.float32'})
    assert out['condition_action']==payload['action']


@pytest.mark.parametrize('patch',[{'mode':'invalid'},{'mode':'i2v'},{'num_frames':16},{'height':17},{'guidance_scale':0},{'raw_action_dim':65},{'action_chunk_size':0},{'model_variant':'bad'}])
def test_invalid_requests(patch):
    with pytest.raises(ValueError):run({'prompt':'scene',**patch})


def test_reasoner_thinking_flag_is_template_input():
    c=config()['tokenizer'];c['chat_template']="{{ 'direct' if enable_thinking == false else 'thinking' }} {{ messages[0].content }}";c['content_formats']={'chat':'string'}
    cfg={'tokenizer':c,'modality_tokens':{'image':[],'video':[],'audio':[]}}
    async def parse(flag):
        return await transform(native().RustImplementation('cosmos3.reasoner_prepare_request',cfg),{'input_request':{'messages':[{'role':'user','content':'hello'}],'enable_thinking':flag,'max_tokens':8}})
    direct=asyncio.run(parse(False));thinking=asyncio.run(parse(True))
    assert direct[0]['full_text_ids']!=thinking[0]['full_text_ids']
