"""OpenAI wire completion stays distinct from graph physical completion."""
import base64
import json

import pytest

from omni_flow.compute_flow.entry.stream_protocol import StreamProtocolError, validate_frames
from omni_flow.utils.client.batch import native_frames
from omni_flow.utils.client.openai import iter_native_frames, validate_openai_sse_stdout


DONE = b"data: [DONE]\n"
TEXT = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n'


@pytest.mark.parametrize("wire", [
    [b'data: {"error":{"message":"failed"}}\n', DONE],
    [TEXT],
    [TEXT, DONE, TEXT],
    [TEXT, DONE, DONE],
    [b'data: {"choices":', DONE],
    [b'data: []\n', DONE],
    [b'data: {"choices":[{"delta":[]}]}\n', DONE],
    [b'data: {"choices":[{},{}]}\n', DONE],
    [b'data: {"choices":[{"delta":{"content":7}}]}\n', DONE],
    [b'data: {"usage":[]}\n', DONE],
    [b'{"choices":[]}\n', DONE],
])
def test_shared_openai_validation_rejects_failed_or_invalid_stream(wire, tmp_path):
    with pytest.raises(ValueError):
        list(iter_native_frames(wire))
    report, errors = validate_openai_sse_stdout(b"".join(wire).decode())
    assert not report["passed"] and errors
    # Batch rows contain Rust-framed SSE data, without the wire prefix.
    if all(line.startswith(b"data:") for line in wire):
        row = {"events": [{"data_base64": base64.b64encode(line[5:].strip()).decode()}
                          for line in wire]}
        with pytest.raises(ValueError):
            native_frames(row, tmp_path)


def test_openai_finish_is_an_observation_not_a_physical_ack(tmp_path):
    url = "data:image/png;base64," + base64.b64encode(b"image bytes").decode()
    event = {"choices": [{"delta": {"content": [{"type": "image_url", "image_url": {"url": url}}]}}]}
    data = json.dumps(event).encode()
    wire = [b"data: " + data + b"\n", DONE]
    frames = [json.loads(frame) for frame in iter_native_frames(wire, media_dir=str(tmp_path))]
    assert frames[-1]["kind"] == "finish"
    assert "__system_finish__" not in frames[-1]["data"]
    from pathlib import Path
    assert Path(frames[-1]["data"]["response_json"]).read_bytes() == b"image bytes"
    with pytest.raises(StreamProtocolError, match="SYSTEM_FINISH"):
        validate_frames(frames)
    row = {"events": [{"data_base64": base64.b64encode(value).decode()}
                      for value in [data, b"[DONE]"]]}
    assert native_frames(row, tmp_path)[-1]["kind"] == "finish"
