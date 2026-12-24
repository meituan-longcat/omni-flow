import json
import pytest
from omni_flow.utils.client.openai import iter_native_frames


def wire(*parts):
    return [b'data: '+json.dumps({'choices':[{'delta':{'content':part}}]}).encode() for part in parts]+[b'data: [DONE]']


def test_native_proof_is_retained_only_on_terminal_frame():
    proof=[dict(type='omni_event',name='__system_finish__',data=[])]
    frames=[json.loads(f) for f in iter_native_frames(wire('hello',proof))]
    assert frames[0]['data']=={'output_text':'hello'}
    assert len(frames)==2
    assert frames[-1]['kind']=='finish' and frames[-1]['data']['__system_finish__']==[]


def test_done_alone_does_not_create_physical_proof():
    frames=[json.loads(f) for f in iter_native_frames(wire('hello'))]
    assert '__system_finish__' not in frames[-1]['data']


@pytest.mark.parametrize('values', [[[],[]], [True]])
def test_duplicate_or_invalid_proofs_fail(values):
    with pytest.raises(ValueError,match='physical SYSTEM_FINISH'):
        list(iter_native_frames(wire(*[[dict(type='omni_event',name='__system_finish__',data=v)] for v in values])))


def test_text_evaluation_ignores_native_proof_as_output():
    import base64
    from omni_flow.utils.client.batch import openai_result
    frames=[{'choices':[{'delta':{'content':'hello'}}]},
            {'choices':[{'delta':{'content':[dict(type='omni_event',name='__system_finish__',data=[])]}}]},
            {'choices':[{'delta':{},'finish_reason':'stop'}],'usage':{'completion_tokens':1}}]
    row=dict(start_ns=0,drained_ns=4_000_000,terminal_ns=3_000_000,status=200,error=None,
             events=[dict(data_base64=base64.b64encode(json.dumps(f).encode()).decode(),observed_ns=(i+1)*1_000_000) for i,f in enumerate(frames)])
    result=openai_result(row)
    assert result['ok'] and result['text']=='hello'
    assert result['output_events']==1
