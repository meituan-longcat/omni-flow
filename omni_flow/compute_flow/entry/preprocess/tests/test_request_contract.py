"""Full request -> native policy -> template/graph contracts; no model server needed."""
import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.compute_flow.entry.preprocess.tests.test_native_tokenizer import tokenizer
from omni_flow.compute_flow.entry.tests.test_request_parsing import Memory


def request():
    return {
        "model": "declared",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "world", "description": "lookup",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
        "tool_choice": "auto", "parallel_tool_calls": False,
        "max_completion_tokens": 20,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "answer", "schema": {"type": "object", "properties": {"answer": {"type": "string"}}}}},
        "custom_layout": {"positions": [3, 7]},
    }


def test_default_http_and_prepared_conversion_preserve_complete_request():
    body = request()
    original = copy.deepcopy(body)
    envelope = native().http_graph_request(body, [], [])
    inputs = envelope["input_params"]["input_request"]
    for field in ("messages", "tools", "tool_choice", "parallel_tool_calls", "custom_layout"):
        assert inputs[field] == body[field]
    assert inputs["sampling_params"]["max_new_tokens"] == 20
    assert json.loads(inputs["sampling_params"]["json_schema"]) == body["response_format"]["json_schema"]["schema"]
    converted = {"messages": [{"role": "user", "content": "adapted"}], "sampling_params": {"temperature": 0}}
    merged = native().merge_chat_request(body, converted)
    assert merged["messages"] == converted["messages"]
    assert merged["tools"] == body["tools"]
    assert merged["sampling_params"]["max_new_tokens"] == 20
    assert "json_schema" in merged["sampling_params"]
    assert body == original


def test_compute_reference_preserves_tools_and_grammar():
    source = tokenizer()
    source.chat_template = "{% if tools %}{{ tools[0].function.name }} {% endif %}{{ messages[-1].content }}"
    host = SimpleNamespace(memory_manager=Memory(), _timeline=SimpleNamespace(mark=lambda *args: None))
    from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
    class ReferenceParser(RequestParser, RequestParsingMixin):
        pass
    parser = ReferenceParser(host, {}, tokenizer=source, model_config={})
    body = request()
    original = copy.deepcopy(body)
    try:
        result = asyncio.run(parser._parse_request({"input_request": body}))
        assert result[1] == source.encode("world hello", add_special_tokens=False)
        assert result[5]["sampling_params"]["max_new_tokens"] == 20
        assert json.loads(result[5]["sampling_params"]["json_schema"])["type"] == "object"
        assert result[6]["tools"] == body["tools"]
        assert result[6]["custom_layout"] == body["custom_layout"]
        body["tool_choice"] = "none"
        result = asyncio.run(parser._parse_request({"input_request": body}))
        assert result[1] == source.encode("hello", add_special_tokens=False)
        body["tool_choice"] = "auto"
        assert body == original
    finally:
        parser.close()


def test_tool_roundtrip_template_arguments_and_media_are_preserved():
    body = request()
    media = {"type": "image_url", "image_url": {"url": "media://image", "id": "immutable", "detail": "high"}}
    body["messages"] = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
          "function": {"name": "world", "arguments": '{"city":"北京"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "name": "world", "content": "sunny"},
        {"role": "user", "content": [media]},
    ]
    prepared = native().prepare_chat_request(body)
    assert prepared["request"]["messages"] == body["messages"]
    assert prepared["messages"][0]["tool_calls"][0]["function"]["arguments"] == {"city": "北京"}
    assert prepared["messages"][1] == body["messages"][1]
    assert prepared["messages"][2]["content"][0] == media


@pytest.mark.parametrize("constraint", ["json_schema", "regex", "ebnf", "structural_tag"])
def test_explicit_graph_grammar_is_canonicalized_and_not_dropped(constraint):
    body = request()
    body.pop("response_format")
    value = {"type": "object"} if constraint in ("json_schema", "structural_tag") else "constraint"
    body["sampling_params"] = {constraint: value, "max_new_tokens": 8}
    prepared = native().prepare_chat_request(body)["request"]
    assert prepared["sampling_params"]["max_new_tokens"] == 8
    assert isinstance(prepared["sampling_params"][constraint], str)
    assert prepared["tools"] == body["tools"]


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "world"}}])
@pytest.mark.parametrize("parallel", [True, False])
def test_tool_grammar_matches_pinned_sglang_json_fallback(choice, parallel):
    from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
    from sglang.srt.function_call.utils import get_json_schema_constraint
    body = request()
    body.pop("response_format")
    body["tool_choice"] = choice
    body["parallel_tool_calls"] = parallel
    body["tools"][0]["function"]["parameters"]["$defs"] = {"City": {"type": "string"}}
    reference_choice = ToolChoice.model_validate(choice) if isinstance(choice, dict) else choice
    expected = get_json_schema_constraint([Tool.model_validate(tool) for tool in body["tools"]], reference_choice, parallel)
    normalized = native().prepare_chat_request(body)["request"]
    assert json.loads(normalized["sampling_params"]["json_schema"]) == expected
    assert normalized["sampling_params"]["skip_special_tokens"] is False
    assert native().prepare_chat_request(normalized)["request"] == normalized


def test_tool_policy_retains_explicit_native_protocol_grammar():
    body = request()
    body.pop("response_format")
    body["tool_choice"] = "required"
    body["sampling_params"] = {"ebnf": 'root ::= "call"'}
    normalized = native().prepare_chat_request(body)["request"]
    assert normalized["sampling_params"]["ebnf"] == 'root ::= "call"'
    assert "json_schema" not in normalized["sampling_params"]


def test_extra_body_sampling_survives_default_http_defaults():
    body = request()
    body.pop("response_format")
    body["extra_body"] = {"sampling_params": {"temperature": 0.15, "regex": "[a-z]+"}}
    models = [{"id": "declared", "request_defaults": {"sampling_params": {"temperature": 0.9}}}]
    prepared = native().http_request_defaults(body, models)
    result = native().http_graph_request(prepared, models, [])["input_params"]["input_request"]
    assert result["sampling_params"]["temperature"] == 0.15
    assert result["sampling_params"]["regex"] == "[a-z]+"
