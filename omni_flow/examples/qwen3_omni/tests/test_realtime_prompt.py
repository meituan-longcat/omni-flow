"""Native graph appends preserve ChatML boundaries used by playback rollback."""
import pytest
from tokenizers import Tokenizer,models,pre_tokenizers,AddedToken
from omni_flow.control_flow.tests.native_request_harness import native_request


def config(valid=True):
    chars=sorted(pre_tokenizers.ByteLevel.alphabet())
    tok=Tokenizer(models.BPE({s:i for i,s in enumerate(chars)},merges=[]))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    tok.add_special_tokens(['<|im_start|>','<|im_end|>'])
    if valid:tok.add_tokens([AddedToken('assistant',normalized=False)])
    template="{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    return tok,{'tokenizer':{'tokenizer_json':tok.to_str(),'chat_template':template,'content_formats':{'chat':'string'}},'modality_tokens':{'image':[],'video':[],'audio':[]},'im_end_token_id':tok.token_to_id('<|im_end|>')}


def parse(request,cfg):
    return native_request('qwen3_omni.parse_request',cfg,request,['full_text_ids'])['full_text_ids']


@pytest.mark.parametrize('previous,prefix',[(None,''),(42,'<|im_end|>\n'),('end','\n')])
def test_realtime_append_closes_only_an_unfinished_assistant(previous,prefix):
    tok,cfg=config()
    if previous=='end':previous=cfg['im_end_token_id']
    body={'messages':[{'role':'user','content':'next question'}],'step':100,'input_extra_infos':{'realtime':True,'realtime_previous_token_id':previous}}
    assert parse(body,cfg)==tok.encode(prefix+'<|im_start|>user\nnext question<|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False).ids


@pytest.mark.parametrize('step,realtime',[(0,True),(100,False)])
def test_first_turn_and_non_realtime_templates_are_unchanged(step,realtime):
    tok,cfg=config()
    body={'messages':[{'role':'user','content':'question'}],'step':step,'input_extra_infos':{'realtime':realtime,'realtime_previous_token_id':42}}
    assert parse(body,cfg)==tok.encode('<|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False).ids


def test_incompatible_generation_prefix_fails_before_history_is_truncated():
    _,cfg=config(False)
    with pytest.raises(ValueError,match='three-token assistant generation prefix'):
        parse({'messages':[{'role':'user','content':'question'}],'input_extra_infos':{'realtime':True}},cfg)
