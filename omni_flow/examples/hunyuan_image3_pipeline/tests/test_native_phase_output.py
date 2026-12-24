"""Invocation-local native protocol state; graph lifecycle remains external."""
import pytest
from omni_flow.control_flow import native


def image():
    return native().RustImplementation('hunyuan.image_output',
        {'graph':'auto_dit','task':'auto_split','phase':'dit'})


def test_business_finish_retains_image_until_system_finish():
    output=image()
    result=output.transform({'finish':{'image_b64':'image.png','latents_summary':'{"size":32}'}})
    assert result['frames']==[] and result['continue'] is True
    result=output.transform({'system_finish':True})
    assert result['frames']==[{'kind':'finish','task':'auto_split','phase':'dit',
        'data':{'image_path':'image.png','latents_summary':{'size':32}}}]
    assert result['terminal_sent'] and result['system_finished']
    for late in [{'system_finish':True},{'error':'late failure'},{'op':'abort'},
                 {'wait':{'image_b64':'replacement.png'}}]:
        result=output.transform(late)
        assert result['frames']==[] and result['image_path']=='image.png'


@pytest.mark.parametrize('stop',[{'error':'decoder failed'},{'op':'abort'}])
def test_failure_clears_partial_image_and_suppresses_synthetic_finish(stop):
    output=image()
    output.transform({'finish':{'image_b64':'partial.png'}})
    result=output.transform(stop)
    assert len(result['frames'])==1 and result['frames'][0]['kind']=='error'
    assert result['image_path'] is None and not result['terminal_sent']
    for late in [{'system_finish':True},{'op':'abort'}]:
        result=output.transform(late)
        assert result['frames']==[] and not result['system_finished']


def test_independent_image_invocations_and_missing_result():
    a,b=image(),image()
    a.transform({'wait':{'image_b64':'a.png','latents_summary':'unstructured'}})
    result=b.transform({'system_finish':True})
    assert result['system_finished'] and not result['terminal_sent'] and result['frames']==[]
    assert a.transform({'system_finish':True})['frames'][0]['data']['latents_summary']=='unstructured'


def test_llm_batch_ratio_decision_and_single_terminal_summary():
    output=native().RustImplementation('hunyuan.llm_output')
    assert output.transform({'wait':True,'data':{'output_text':['思','考'],'output_tokens':[10,128045,11]}})['frames'][0]['data']['output_text']=='思考'
    output.transform({'data':{'output_tokens':130106,'output_text':'done'}})
    summary=output.transform({'finish':True})['summary']
    assert summary['text']=='思考done'
    assert summary['tokens']==[10,128045,11,130106]
    assert summary['ratio_token']==130106 and summary['terminal_frame'] is None
    assert output.transform({'finish':True})=={'frames':[]}
    assert output.transform({'wait':True,'data':{'output_text':'late'}})=={'frames':[]}


def test_invalid_token_batch_does_not_partially_mutate_llm_state():
    output=native().RustImplementation('hunyuan.llm_output')
    with pytest.raises(ValueError,match='integers'):
        output.transform({'wait':True,'data':{'output_tokens':[1,'bad'],'output_text':'bad'}})
    summary=output.transform({'finish':True})['summary']
    assert summary['tokens']==[] and summary['text']==''
    assert summary['terminal_frame']['data']=={'full_output_text':'','full_output_tokens':[]}
