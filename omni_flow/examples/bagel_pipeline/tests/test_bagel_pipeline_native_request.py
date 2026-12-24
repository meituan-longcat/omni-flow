import asyncio
import json
import pytest
from tokenizers import Tokenizer, models
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform


def policy():
    tokenizer = Tokenizer(models.WordLevel({'unk':0,'draw':1},unk_token='unk'))
    return native().RustImplementation('bagel.prepare_request',{'tokenizer':{
        'tokenizer_json':tokenizer.to_str(),'chat_template':None,'content_formats':{}}})


def parse(task, image=None, **kwargs):
    content = [{'type':'text','text':'draw'}]
    if image is not None: content.insert(0,{'type':'image_url','image_url':image})
    return asyncio.run(transform(policy(),{'input_request':dict(task=task,
        messages=[{'role':'user','content':content}],**kwargs)}))


@pytest.mark.parametrize('task', ['text2text','t2t','text_to_text'])
def test_text_query_boundary(task):
    frames = parse(task)
    assert len(frames) == 1
    assert frames[0]['full_text_ids'] == [151644,1,151645,151644]
    assert frames[0]['task_name'] == 'text2text'
    assert frames[0]['max_new_tokens'] == 512
    assert frames[0]['vit_count'] == frames[0]['vae_count'] == 0


def test_edit_dual_encoder_layout_and_cfg_rows():
    image={'url':'file:///sample.png','id':'same'}
    frames=parse('i2i',image,height=32,width=48,seed=9)
    vae,vit,control=frames
    assert vae['vae_image']==vit['vit_image']==image
    assert (vae['modality_offset'],vit['modality_offset'])==(1,4)
    assert (vae['pad_token_id'],vit['pad_token_id'])==(151655,151654)
    assert vae['hash_id'] != vit['hash_id']
    assert control['full_text_ids']==[151652,151655,151653,151652,151654,151653,151644,1,151645]
    assert control['modality_count']==2
    assert control['max_new_tokens']==0
    assert control['vit_count']==control['vae_count']==1
    assert json.loads(control['dynamic_input_ids'])==[[151652]+[151655]*6+[151653]]*3
    diffusion=json.loads(control['diffusion_params'])
    assert diffusion['decode_shape']==[32,48]
    assert diffusion['cfg_interval']==[0.,1.]
    assert diffusion['cfg_img_scale']==2.
    assert vae['seed']==9
    assert json.loads(vae['vae_diffusion_params'])==diffusion


def test_understanding_uses_only_vit_and_preserves_grammar():
    frames=parse('img2text',{'url':'x'},regex='[a-z]+')
    assert len(frames)==2
    assert frames[0]['vit_image']=={'url':'x'}
    assert 'vae_image' not in frames[0]
    assert frames[1]['full_text_ids'][-1]==151644
    assert json.loads(frames[1]['sampling_params'])['regex']=='[a-z]+'
    assert 'dynamic_input_ids' not in frames[1]


def test_generation_without_image_and_nested_diffusion_precedence():
    frames=parse('t2i',height=512,diffusion_params={'height':16,'width':16})
    assert len(frames)==1
    assert json.loads(frames[0]['diffusion_params'])['decode_shape']==[16,16]
    assert json.loads(frames[0]['dynamic_input_ids'])==[[151652,151655,151653]]*3


@pytest.mark.parametrize('task', ['i2i','i2t'])
def test_required_image(task):
    with pytest.raises(ValueError,match='requires an image'):parse(task)
