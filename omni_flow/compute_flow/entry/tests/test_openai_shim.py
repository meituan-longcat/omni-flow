import json

import pytest

from omni_flow.control_flow import native






@pytest.mark.parametrize("value", [True, -1, 2.5, "32"])
def test_invalid_usage_never_becomes_a_token_count(value):
    from omni_flow.utils.client.tokens import TokenCounter
    with pytest.raises(ValueError):
        TokenCounter().observe({"usage": {"completion_tokens": value}}, has_output=True)


def test_text_only_and_terminal_only_usage_do_not_fabricate_timed_tokens():
    from omni_flow.utils.client.tokens import TokenCounter
    counter = TokenCounter()
    assert counter.observe({}, has_output=True) is None
    assert counter.total is None
    assert counter.observe({"usage": {"completion_tokens": 512}}, has_output=False, terminal=True) is None
    assert counter.total == 512
    with pytest.raises(ValueError, match="regressed"):
        counter.observe({"usage": {"completion_tokens": 1}}, has_output=True)




def test_normalizer_preserves_reasoning_final_usage_and_rejects_truncation():
    from omni_flow.utils.client.openai import iter_native_frames
    lines = [b'data: {"choices":[{"delta":{"reasoning_content":"think"}}],"usage":{"completion_tokens":4}}\n',
             b'data: {"choices":[],"usage":{"completion_tokens":8}}\n']
    with pytest.raises(ValueError, match="without"):
        list(iter_native_frames(lines))
    frames = [json.loads(f) for f in iter_native_frames(lines + [b'data: [DONE]\n'])]
    assert frames[0]["data"]["reasoning_content"] == "think"
    assert frames[-1]["data"]["usage"]["completion_tokens"] == 8


def test_native_stream_and_nonstreaming_preserve_token_usage():
    from omni_flow.utils.client.openai import iter_native_frames
    for stream in (True, False):
        state = native().OpenAIChatState(dict(request_id="test", model="model", stream=stream, created=0,
            output_text_keys=["output_text"], text_frame_kinds=["wait"],
            media_fields=[], media_frame_kinds=[], action_fields=[], extension_fields=[],
            reasoning_tags=False, emit_ack=False))
        output = []
        for text, ids in [("a", list(range(16))), ("b", list(range(16, 32)))]:
            output.append(state.frame("wait", {"output_text": text, "output_tokens": ids}, []))
        output.append(state.frame("finish", {"full_output_tokens": list(range(32))}, []))
        output.append(state.finish())
        body = b"".join(part for part in output if part)
        if stream:
            frames = [json.loads(frame) for frame in iter_native_frames(body.splitlines())]
            assert [f["data"]["usage"]["completion_tokens"] for f in frames] == [16, 32, 32]
            assert frames[-1]["data"]["full_output_text"] == "ab"
        else:
            value = json.loads(body)
            assert value["choices"][0]["message"]["content"] == "ab"
            assert value["usage"]["completion_tokens"] == 32


def test_no_python_inference_response_owner_is_exported():
    from omni_flow.compute_flow.entry import openai_shim
    assert not hasattr(openai_shim, "OpenAIStreamResponse")
    assert not hasattr(openai_shim, "OpenAITranscriptionResponse")
