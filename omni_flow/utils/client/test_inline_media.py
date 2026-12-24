import json
import pytest
from omni_flow.utils.client.openai import iter_native_frames

@pytest.mark.parametrize("kind,mime", [("image_url", "image/png"), ("video_url", "video/mp4")])
def test_inline_media_stays_in_configured_client_output(tmp_path, monkeypatch, kind, mime):
    import base64
    from pathlib import Path
    from omni_flow.ci.media import materialize_response_media

    output = tmp_path / "case" / "outputs" / "client_media"
    monkeypatch.setenv("OMNI_FLOW_RESPONSE_MEDIA_DIR", str(output))
    payload = b"client-owned media bytes"
    url = "data:" + mime + ";base64," + base64.b64encode(payload).decode()
    event = {"choices": [{"delta": {"content": [{"type": kind, kind: {"url": url}}]}}]}
    wire = [("data: " + json.dumps(event)).encode(), b"data: [DONE]"]
    results = []
    for _ in range(2):
        frames = [json.loads(frame) for frame in iter_native_frames(wire)]
        field = "response_json" if kind == "image_url" else "video_response"
        path = Path(frames[-1]["data"][field])
        assert path.parent == output
        assert path.read_bytes() == payload
        assert materialize_response_media(tmp_path / "case", frames[-1], allowed_roots=[output]) == [path]
        results.append(path)
    assert results[0] != results[1]
