"""Native request policy preserves public controls before multi-stage dispatch."""
from copy import deepcopy
import json
import pytest
from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import build_openai_envelope


def request(model='hunyuan-image3-auto'):
    return {'model': model, 'messages': [{'role': 'user', 'content': 'draw a cat'}]}


@pytest.mark.parametrize('model,task', [('hunyuan-image3-auto','auto_split'), ('hunyuan-image3-generate','generate'), ('hunyuan-image3-understand','understand')])
def test_model_dispatch(model, task):
    body=request(model)
    before=deepcopy(body)
    result=build_openai_envelope(body)
    assert result['input_params']['task']==task
    assert result['input_params']['messages']==body['messages']
    assert result['meta']['session_id'].startswith('chatcmpl-')
    assert body==before


def test_control_precedence_and_request_isolation():
    body=request()
    defaults=build_openai_envelope(body)['input_params']
    body.update(metadata={'session_id':'conversation'}, stream=True,
                sampling_params={'temperature':0.7, 'max_new_tokens':17},
                extra_body={'temperature':0.4, 'max_tokens':20, 'timeout':90,
                            'diffusion_params':{'seed':99}, 'need_ratio':False},
                temperature=0.2, max_completion_tokens=31, diffusion_params={'width':512})
    result=build_openai_envelope(body)
    params=result['input_params']
    assert params['sampling_params']['temperature']==0.2
    assert params['sampling_params']['max_new_tokens']==31
    assert params['diffusion_params']['width']==512
    assert params['diffusion_params']['seed']==42
    assert params['need_ratio'] is False
    assert result['timeout']==90 and result['_openai']['stream'] is True
    assert result['meta']['session_id']=='conversation'
    assert build_openai_envelope(request())['input_params']==defaults


def test_explicit_null_does_not_fall_back_to_extra():
    body=request()
    body.update(temperature=None, need_ratio=None, sampling_params=None,
                extra_body={'temperature':0.8, 'need_ratio':False, 'sampling_params':{'max_new_tokens':9}})
    params=build_openai_envelope(body)['input_params']
    assert params['sampling_params']['temperature']==0.0
    assert params['sampling_params']['max_new_tokens']==2048
    assert 'need_ratio' not in params


def test_grammar_has_only_sampling_location():
    body=request('hunyuan-image3-understand')
    body['response_format']={'type':'json_schema','json_schema':{'name':'answer','schema':{'type':'object'}}}
    params=build_openai_envelope(body)['input_params']
    assert json.loads(params['sampling_params']['json_schema'])=={'type':'object'}
    assert 'json_schema' not in params and 'response_format' not in params
    body['sampling_params']={'regex':'.*'}
    with pytest.raises(ValueError):
        build_openai_envelope(body)


@pytest.mark.parametrize('key,value', [('model','unknown'),('messages',[]),('messages',[1]),('sampling_params',[]),('diffusion_params',False),('metadata','bad'),('extra_body',[]),('stream','false')])
def test_invalid_request_rejected(key,value):
    body=request(); body[key]=value
    with pytest.raises(ValueError):
        build_openai_envelope(body)


def test_tools_not_silently_discarded():
    body=request()
    body['tools']=[{'type':'function','function':{'name':'weather','parameters':{'type':'object'}}}]
    with pytest.raises(ValueError,match='does not support tools'):
        build_openai_envelope(body)
