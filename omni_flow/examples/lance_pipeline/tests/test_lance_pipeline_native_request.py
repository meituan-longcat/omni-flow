import asyncio
import json
import pytest
from tokenizers import Tokenizer, models
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform
from omni_flow.examples.lance_pipeline.role_impl.backend_common import _LANCE_SYSTEM_PROMPTS


def native_frames(request, tokenizer=None):
    tokenizer=tokenizer or Tokenizer(models.WordLevel({'unk':0},unk_token='unk'))
    config={'tokenizer':{'tokenizer_json':tokenizer.to_str(),'chat_template':None,'content_formats':{}},
        'system_prompts':dict(_LANCE_SYSTEM_PROMPTS),'im_start':151644,'im_end':151645,
        'vision_start':151652,'vision_end':151653,'placeholder':151656}
    return asyncio.run(transform(native().RustImplementation('lance.prepare_request',config),{'input_request':request}))


@pytest.mark.parametrize('task', ['text2img','img2img','text2video','video2video','understand'])
def test_task_encoder_order_and_query_layout(task):
    request={'task':task,'messages':[{'role':'user','content':[{'type':'text','text':'draw'},
        {'type':'image_url','image_url':{'url':'sample'}}]}],
        'diffusion_params':{'height':32,'width':48,'num_frames':9}}
    frames=native_frames(request)
    assert frames[0]['vit_image']=='sample'
    control=frames[-1]
    layout=json.loads(control['lance_modality_kinds_json'])
    if task=='understand':
        assert len(frames)==2 and control['max_new_tokens']==512
        assert layout['kinds']==['cond_vit_image']
        assert 'dynamic_input_ids' not in control
    else:
        assert len(frames)==3 and control['max_new_tokens']==0
        assert frames[1]['vae_image']=='sample'
        assert layout['kinds']==['cond_vit_image','cond_vae_image']
        assert json.loads(control['dynamic_input_ids'])==[[151652]+[151656]*18+[151653]]
    assert layout['system_end'] < layout['text_ranges'][0][0]


def test_i2v_source_is_encoder_only_and_absent_from_prefix():
    frames=native_frames({'task':'image2video','messages':[{'role':'user','content':[
        {'type':'text','text':'move'}, {'type':'image_url','image_url':{'url':'sample'}}]}],
        'diffusion_params':{'height':32,'width':32,'num_frames':9}})
    assert len(frames)==1
    frame=frames[0]
    assert frame['init_vae_count']==1 and frame['vae_count']==frame['vit_count']==0
    assert frame['vae_image']=='sample'
    assert 151656 not in frame['full_text_ids']
    assert json.loads(frame['lance_encoder_request_json'])['_normalized_task']=='image2video'


def test_i2v_requires_one_reference():
    with pytest.raises(ValueError,match='exactly one'):
        native_frames({'task':'image2video','messages':[{'role':'user','content':'move'}]})
