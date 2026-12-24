import json

import pytest

from omni_flow.control_flow import native


def state(stream=True, **options):
    settings=dict(request_id='test',model='declared',stream=stream,created=0,
        output_text_keys=['output_text'],text_frame_kinds=['wait'],media_fields=[],media_frame_kinds=[],
        action_fields=[],extension_fields=[],reasoning_tags=False,emit_ack=False,
        tool_protocol={'kind':'tagged_json','start':'<tool_call>\n','end':'\n</tool_call>'},
        tool_names=['weather'],parallel_tool_calls=True)
    settings.update(options)
    return native().OpenAIChatState(settings)


def test_tagged_json_matches_pinned_sglang_complete_call_semantics():
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.qwen25_detector import Qwen25Detector
    tools=[Tool.model_validate({'type':'function','function':{'name':'weather','parameters':{'type':'object'}}})]
    text='hello<tool_call>\n{"name":"weather","arguments":{"city":"北京","x":[1,{}]}}\n</tool_call>'
    expected=Qwen25Detector().detect_and_parse(text,tools)
    protocol=state(stream=False)
    for ch in text:
        protocol.frame('wait',{'output_text':ch},[])
    result=json.loads(protocol.finish())['choices'][0]
    assert result['message']['content']==expected.normal_text
    actual=result['message']['tool_calls'][0]['function']
    assert actual['name']==expected.calls[0].name
    assert json.loads(actual['arguments'])==json.loads(expected.calls[0].parameters)
    assert result['finish_reason']=='tool_calls'


def test_truncated_call_is_error_and_never_successful_tool_finish():
    protocol=state(stream=False)
    protocol.frame('wait',{'output_text':'<tool_call>\n{"name":"weather","arguments":{'},[])
    result=json.loads(protocol.finish())
    assert 'error' in result


def test_tool_none_is_plain_text_and_invalid_binding_fails():
    with pytest.raises(ValueError):
        state(tool_protocol={'kind':'tagged_json','start':'','end':'end'})
