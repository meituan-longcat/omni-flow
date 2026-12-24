"""Explicit generation controls survive every supported chat input modality."""
from copy import deepcopy
import pytest
from omni_flow.examples.longcat_next.entry import build_openai_envelope

@pytest.fixture
def invoke():
    return lambda payload: build_openai_envelope(payload)['input_params']['input_request']['sampling_params']

def payload(parts):
    return {'model': 'longcat-next-chat', 'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'Describe the inputs.'}] + parts}]}

@pytest.mark.parametrize('parts', [[], [{'type': 'image_url', 'image_url': {'url': '/fixture.png'}}], [{'type': 'audio_url', 'audio_url': {'url': '/fixture.wav'}}], [{'type': 'image_url', 'image_url': {'url': '/fixture.png'}}, {'type': 'audio_url', 'audio_url': {'url': '/fixture.wav'}}]])
def test_explicit_sampling_survives_input_modalities(invoke, parts):
    request = payload(parts)
    request['sampling_params'] = {'max_new_tokens': 256, 'temperature': 0.2, 'top_p': 0.8, 'sampling_seed': 17}
    before = deepcopy(request)
    actual = invoke(request)
    assert all(actual[key] == value for key, value in request['sampling_params'].items())
    assert request == before

@pytest.mark.parametrize('parts', [[], [{'type': 'image_url', 'image_url': {'url': '/fixture.png'}}], [{'type': 'audio_url', 'audio_url': {'url': '/fixture.wav'}}]])
def test_openai_controls_override_nested_sampling_without_changing_defaults(invoke, parts):
    request = payload(parts)
    defaults = invoke(deepcopy(request))
    request.update(sampling_params={'max_new_tokens': 256, 'temperature': 0.7}, max_tokens=64, max_completion_tokens=96, temperature=0.0, top_p=0.9)
    actual = invoke(request)
    assert actual['max_new_tokens'] == 96
    assert actual['temperature'] == 0.0
    assert actual['top_p'] == 0.9
    assert invoke(payload(parts)) == defaults
    assert defaults['max_new_tokens'] == (128 if parts else 32)

@pytest.mark.parametrize('invalid', [[], '', 0, False, ['bad']])
def test_invalid_sampling_object_is_rejected(invoke, invalid):
    request = payload([{'type': 'image_url', 'image_url': {'url': '/fixture.png'}}])
    request['sampling_params'] = invalid
    with pytest.raises(ValueError, match="sampling_params"):
        invoke(request)


def test_reference_audio_moves_to_system_and_preserves_nested_defaults():
    audio={'type':'audio_url','audio_url':{'url':'file://voice.wav'}}
    request={'model':'longcat-next-speech','messages':[{'role':'user','content':[audio,{'type':'text','text':'hello'}]}],
             'input_extra_infos':{'multi_sampling_params':{'top_k':77}},'response_format':{'type':'json_object'}}
    before=deepcopy(request)
    body=build_openai_envelope(request)['input_params']['input_request']
    assert request==before
    assert body['messages'][0]['role']=='system'
    assert body['messages'][0]['content'][1]==audio
    assert body['messages'][1]['content']=='hello<longcat_audiogen_start>'
    multi=body['input_extra_infos']['multi_sampling_params']
    assert multi['top_k']==77 and multi['temperature']==0.5 and multi['top_p']==0.85
    assert 'json_schema' in body['sampling_params'] and 'json_schema' not in body
    later=build_openai_envelope({'model':'longcat-next-speech','messages':[{'role':'user','content':'another'}]})['input_params']['input_request']
    assert later['input_extra_infos']['multi_sampling_params']['top_k']==5


def test_existing_system_audio_and_generation_suffix_are_not_duplicated():
    audio={'type':'audio_url','audio_url':{'url':'file://voice.wav'}}
    request={'model':'longcat-next-speech','messages':[
        {'role':'system','content':[audio]},
        {'role':'user','content':[audio,{'type':'text','text':'hello<longcat_audiogen_start>'}]}]}
    body=build_openai_envelope(request)['input_params']['input_request']
    assert body['messages']==request['messages']


def test_image_mode_declares_text_only_semantics():
    body=build_openai_envelope({'model':'longcat-next-image','messages':[{'role':'user','content':[{'type':'text','text':'cat'}]}]})['input_params']['input_request']
    assert body['messages'][0]['content']=='cat<longcat_img_start>'
    assert body['input_extra_infos']['gen_image'] is True
    with pytest.raises(ValueError,match='text-only'):
        build_openai_envelope({'model':'longcat-next-image','messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'file://image.png'}}]}]})
