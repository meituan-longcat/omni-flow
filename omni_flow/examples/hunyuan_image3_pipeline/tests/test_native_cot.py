import pytest
from tokenizers import Tokenizer, models
from omni_flow.control_flow import native


def binding():
    tokenizer=Tokenizer(models.WordLevel({'unknown':0,'reason':1,'</think>':2,'tail':3},unk_token='unknown'))
    return native().RustImplementation('hunyuan.cot',{'tokenizer_json':tokenizer.to_str()})


def test_first_end_token_is_included_and_tail_is_excluded():
    assert binding().transform({'tokens':[1,2,3,2],'end_id':2,'prefix':'<think>'})=='<think>reason </think>'


def test_missing_end_keeps_full_span_and_empty_has_no_injection():
    policy=binding()
    assert policy.transform({'tokens':[1,3],'end_id':2,'prefix':'<think>'})=='<think>reason tail'
    assert policy.transform({'tokens':[],'prefix':'<think>'}) is None


def test_invalid_ids_are_rejected():
    with pytest.raises(ValueError):binding().transform({'tokens':[-1],'prefix':'<think>'})
