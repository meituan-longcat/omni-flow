import asyncio
import json
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform
from omni_flow.examples.openvla.tests.test_openvla_native_request import codec
from omni_flow.control_flow.tests.native_request_harness import native_request


def config(length=8):
    return {'tokenizer_json':codec(),'tokenizer_max_length':length,'camera_names':['wrist','front'],
        'num_steps':10,'action_dim':2,'adapt_to_pi_aloha':False,'stats':{'only':{'mean':[0.,1.],'std':[1.,2.]}}}


def request(task='move'):
    return {'observation':{'images':{'front':'front','wrist':'wrist','extra':'extra'},'state':[.2,-.3],'task':task},'seed':12}


def run(payload=None,length=8):
    return asyncio.run(transform(native().RustImplementation('smolvla.prepare_request',config(length)),
        {'input_request':payload or request(),'session_id':'session','request_id':'graph'}))


def test_camera_order_padding_mask_state_and_sampling_seed():
    *images,control=run()
    assert [f['vit_image'] for f in images]==['wrist','front','extra']
    assert [f['modality_offset'] for f in images]==[0,1,2]
    assert control['full_text_ids']==[2,2,2,1,3,2,2,2,2,2,2,2]
    assert control['language_attention_mask']==[True,True]+[False]*6
    assert control['action_seed']==12
    assert json.loads(control['diffusion_params'])=={'num_steps':10}
    assert json.loads(control['decode_context'])['normalization_mode']=='mean_std'


def test_left_truncation_preserves_the_last_tokens():
    result=run(request('move move move move'),length=2)[-1]
    assert result['full_text_ids']==[2,2,2,3,3,2]
    assert result['language_attention_mask']==[True,True]


def test_graph_output_dtypes_and_owner_seed_fallback():
    payload=request();payload.pop('seed')
    names=['full_text_ids','normalized_state','language_attention_mask','action_seed']
    result=native_request('smolvla.parse_request',config(),payload,names,dtypes={
        'full_text_ids':'torch.int32','normalized_state':'torch.float32','language_attention_mask':'torch.bool'})
    import hashlib
    expected=int.from_bytes(hashlib.sha256(b'session:g').digest()[:8],'big')&0x7fffffff
    assert result['action_seed']==expected
