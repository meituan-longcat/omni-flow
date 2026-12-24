import asyncio
import json
import pytest
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform


def parse(payload, session='session'):
    return asyncio.run(transform(native().RustImplementation('personaplex.prepare_request'),
        {'input_request': payload, 'session_id': session}))


@pytest.mark.parametrize('operation,sequence', [('open',0),('reset',0),('frame',2),('flush',3)])
def test_frame_clock_defaults(operation, sequence):
    payload = {'operation':operation, 'sequence_no':sequence}
    if operation != 'flush': payload['audio'] = [0.1, 0.2]
    result = parse(payload)
    assert result['generation_id'] == result['stream_id'] == 'session'
    assert result['requested_prefill'] == (operation in ('open','reset'))
    assert result['session_final'] == (operation == 'flush')
    assert result['frame_sequence_no'] == sequence
    assert json.loads(result['sampling_params']) == {'max_new_tokens':1,'temperature':0.7,'top_k':25}
    if operation == 'flush': assert result['audio'] == [0.] * 1920


def test_explicit_controls_and_grammar():
    result = parse(json.dumps({'audio':[0.], 'generation_id':'g', 'prefill':False,
        'session_final':True, 'prompt_token_ids':[4,5], 'voice':'中文',
        'regex':'[a-z]+', 'sampling_params':{'max_new_tokens':99,'temperature':0.2}}))
    assert result['prompt_token_ids'] == [4,5]
    assert result['generation_id'] == 'g'
    assert not result['requested_prefill']
    assert result['session_final']
    assert json.loads(result['input_extra_infos']) == {'voice':'中文'}
    assert json.loads(result['sampling_params'])['regex'] == '[a-z]+'
    assert json.loads(result['sampling_params'])['max_new_tokens'] == 1


@pytest.mark.parametrize('payload', [[],{}, {'audio':[], 'sequence_no':-1},
    {'audio':[], 'operation':'reset','sequence_no':2}, {'audio':[], 'operation':'bad'},
    {'audio':[], 'tools':[{'type':'function','function':{'name':'f'}}]}])
def test_invalid_frames(payload):
    with pytest.raises(ValueError): parse(payload)
