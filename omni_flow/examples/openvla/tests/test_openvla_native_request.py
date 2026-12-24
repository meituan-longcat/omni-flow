import asyncio
import hashlib
import json
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform
from omni_flow.control_flow.tests.native_request_harness import native_request


def codec():
    tok=Tokenizer(models.WordLevel({'unk':0,'bos':1,'move':3},unk_token='unk'))
    tok.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tok.post_processor=processors.TemplateProcessing(single='bos $A',special_tokens=[('bos',1)])
    return tok.to_str()


def stats():
    return {'dataset':{'action':{'q01':[-1.]*7,'q99':[1.]*7,'mask':[True]*7},
        'proprio':{'q01':[-1.]*8,'q99':[1.]*8}}}


def config(oft=False):
    c={'tokenizer_json':codec(),'pad_token_id':32000,'stats':stats()}
    if not oft:c.update(vocab_size=32000,n_action_bins=256)
    return c


def payload(oft=False):
    return {'observation':{'images':{'full_image':'image','wrist':'wrist'} if oft else {'image':'image'},
        'state':[-2.,-1.,-.5,0.,.5,1.,2.,.123456789], 'task':'Move'}}


def run(oft=False, request=None):
    policy='openvla_oft' if oft else 'openvla'
    return asyncio.run(transform(native().RustImplementation(policy+'.prepare_request',config(oft)),
        {'input_request':payload(oft) if request is None else request}))


def test_discrete_action_budget_and_prompt_boundary():
    image,control=run()
    assert image['vit_image']=='image' and image['modality_offset']==1
    assert control['full_text_ids'][:2]==[1,32000]
    assert control['full_text_ids'][-1]==29871
    assert control['max_new_tokens']==7
    assert json.loads(control['decode_context'])['vocab_size']==32000
    assert json.loads(control['sampling_params'])['skip_special_tokens'] is False


def test_oft_two_cameras_action_mask_and_float32_proprio():
    import torch
    first,second,control=run(True)
    assert (first['vit_image'],second['vit_image'])==('image','wrist')
    assert (first['modality_offset'],second['modality_offset'])==(1,2)
    assert control['full_text_ids'][:4]==[1,32000,32000,32000]
    mask=control['action_token_mask']
    assert len(mask)==len(control['full_text_ids']) and sum(mask)==56
    assert not mask[-1] and control['full_text_ids'][-1]==2
    assert [token for token,flag in zip(control['full_text_ids'],mask) if flag]==[1]*56
    state=torch.tensor(payload(True)['observation']['state'],dtype=torch.float32)
    expected=(2.*(state+1.)/(torch.full((8,),2.)+1e-8)-1.).clamp(-1,1)
    torch.testing.assert_close(torch.tensor(control['normalized_proprio'],dtype=torch.float32),expected,rtol=0,atol=0)
    material=json.dumps(payload(True)['observation']['state'],sort_keys=True)
    assert control['proprio_hash_id']==int.from_bytes(hashlib.sha256(material.encode()).digest()[:8],'big')&0x7fffffff


@pytest.mark.parametrize('oft',[False,True])
def test_actual_graph_output_preserves_tensor_dtypes(oft):
    policy='openvla_oft' if oft else 'openvla'
    names=['full_text_ids','decode_context']+(['action_token_mask','normalized_proprio'] if oft else [])
    types={'full_text_ids':'torch.int32'}
    if oft:types.update(action_token_mask='torch.bool',normalized_proprio='torch.float32')
    result=native_request(policy+'.parse_request',config(oft),payload(oft),names,dtypes=types)
    assert result['full_text_ids']==run(oft)[-1]['full_text_ids']


@pytest.mark.parametrize('change',[{'model':'wrong'},{'seed':True},{'unnorm_key':'missing'}, {'reset':1}])
def test_invalid_controls(change):
    request=payload();request.update(change)
    with pytest.raises(ValueError):run(request=request)
