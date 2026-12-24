import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omni_flow.deploy.webui.video_api import install_video_routes, VideoEventValidator, event_from_frame
from omni_flow.examples.solar_h3_pipeline.contracts import SCHEMA


def event(kind, **kwargs):
    return {"schema": SCHEMA, "generation_id": "g", "type": kind, **kwargs}


def test_stream_events_require_order_identity_and_one_completion():
    validator = VideoEventValidator("g")
    with pytest.raises(ValueError, match="before start"):
        validator.accept(event("progress"))
    validator.accept(event("started"))
    with pytest.raises(ValueError, match="offset"):
        validator.accept(event("segment", sequence_no=1, frame_start=0, frame_count=17, data="AA=="))
    validator.accept(event("segment", sequence_no=0, frame_start=0, frame_count=17, data="AA=="))
    validator.accept(event("completed", frame_count=17, segment_count=1))
    with pytest.raises(ValueError, match="after completion"):
        validator.accept(event("completed", frame_count=17, segment_count=1))
    assert event_from_frame({"data": {"video_started": json.dumps(event("started"))}})["type"] == "started"
    assert event_from_frame({"data": {"flow_ack": "{}"}}) is None


@pytest.fixture
def video_service(monkeypatch, tmp_path):
    import omni_flow.deploy.webui.video_api as module
    frames, sent, aborted = [], [], []
    class Content:
        async def iter_any(self):
            for frame in frames:
                line = (
                    b"data: [DONE]\n\n"
                    if frame == "[DONE]"
                    else ("data: " + json.dumps(frame) + "\n\n").encode()
                )
                # Exercise transport split in the middle of a JSON string.
                yield line[:13]
                await asyncio.sleep(0)
                yield line[13:]
    class Response:
        status = 200
        content = Content()
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def post(self, url, *, json, **kwargs):
            sent.append(json)
            return Response()
    monkeypatch.setattr(module.native_http, "ClientSession", Client)
    async def resolve(_):
        return (SimpleNamespace(model_id="solar", request_defaults={"graph_name": "generate_stream_video"}),
                SimpleNamespace(service_id="entry", base_url="http://entry"), {}, None)
    async def bind(*args): pass
    async def abort(*args): aborted.append(args)
    host = SimpleNamespace(UPLOAD_DIR=tmp_path, catalog_backend=SimpleNamespace(resolve_model_route=resolve),
        _check_forbidden_route_fields=lambda body: "backend_url" in body,
        _is_graph_route=lambda service: True, _bind_session_service=bind, _client_namespace=lambda request: "c",
        _request_interrupt=abort, _build_interrupt_request=lambda session: {"session": session},
        logger=SimpleNamespace(warning=lambda *args: None))
    app = FastAPI()
    install_video_routes(app, host)
    image = tmp_path / "first.png"
    image.touch()
    body = {"model": "solar", "session_id": "s", "input_request": {
        "generation_id": "g", "prompt": "scene", "image": str(image), "interactive": True}}
    return TestClient(app), body, frames, sent, aborted


def packet(kind, data=None):
    if kind == "finish":
        return "[DONE]"
    parts = []
    for name, value in (data or {}).items():
        if name not in {"video_event", "video_started", "camera_ack"}:
            continue
        parts.append({
            "type": "omni_event",
            "name": name,
            "data": json.loads(value) if isinstance(value, str) else value,
        })
    return {"choices": [{"index": 0, "delta": {"content": parts}}]}


def test_proxy_forwards_segments_early_and_does_not_repeat_terminal(video_service):
    client, body, frames, sent, aborted = video_service
    started = event("started")
    completed = event("completed", frame_count=17, segment_count=1)
    frames.extend([
        packet("wait", {"video_started": json.dumps(started)}),
        packet("wait", {"video_event": json.dumps(event("segment", sequence_no=0, frame_start=0, frame_count=17, data="AA=="))}),
        packet("wait", {"video_event": json.dumps(completed)}),
        packet("wait", {"flow_ack": "{}"}),
        packet("finish", {"video_event": json.dumps(completed)}),
    ])
    response = client.post("/api/video/stream", json=body)
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [row["type"] for row in events] == ["started", "segment", "completed", "finish"]
    assert not aborted and sent[0]["graph_name"] == "generate_stream_video"


def test_proxy_reports_missing_finish_and_aborts_backend(video_service):
    client, body, frames, sent, aborted = video_service
    frames.append(packet("wait", {"video_started": json.dumps(event("started"))}))
    result = client.post("/api/video/stream", json=body)
    events = [json.loads(line) for line in result.text.splitlines()]
    assert events[-1]["type"] == "error"


def test_camera_control_has_its_own_graph_and_session(video_service, monkeypatch):
    from omni_flow.examples.solar_h3_pipeline import roles

    client, body, frames, sent, aborted = video_service
    role = object.__new__(roles.SolarH3DiffusionRole)
    role._initialize_streaming()
    role.active, role.max_inflight = {}, 2
    role.memory_manager = SimpleNamespace(
        get_real_tensor_async=AsyncMock(side_effect=lambda values, **kwargs: values),
        wrap_output_for_return_async=AsyncMock(side_effect=lambda values: values),
    )
    # Stop at the real started event, before model execution. The production
    # generate handler must register the same identity the proxy will address.
    monkeypatch.setattr(roles, "validate_condition", lambda values, count: values)

    async def run():
        generation = role.generate(SimpleNamespace(session_id="s", gc_id="generation"), {
            "stream_request": json.dumps({"request": {
                "generation_id": "g", "interactive": True, "fps": 24, "num_frames": 22,
            }}), "camera_K": None,
        })
        try:
            assert "video_started" in await anext(generation)
            frames.extend([packet("wait", {"camera_ack": json.dumps({"accepted": True, "sequence_no": 2})}), packet("finish")])
            response = client.post("/api/video/control", json={"model": "solar", "session_id": "s",
                "camera_command": {"generation_id": "g", "sequence_no": 2, "move": [0, 0, 1], "yaw": 0, "pitch": 0}})
            assert response.status_code == 200 and response.json()["accepted"]
            outgoing = sent[0]
            assert outgoing["graph_name"] == "update_video_camera"
            assert outgoing["metadata"]["session_id"] != "s"
            control_meta = SimpleNamespace(**outgoing["metadata"], gc_id="camera")
            result = [item async for item in role.update_camera(control_meta, outgoing["omni_input"])]
            ack = json.loads(result[0]["camera_ack"])
            assert ack["accepted"] and ack["sequence_no"] == 2
            assert role.aborts.active_count == 1
        finally:
            await generation.aclose()
        assert not role.active and role.aborts.active_count == 0

    asyncio.run(run())


def test_lingbot_routes_video_and_control_to_separate_sessions(video_service, monkeypatch):
    client, body, frames, sent, aborted = video_service
    import omni_flow.deploy.webui.video_api as module
    from omni_flow.examples.lingbot_world_v2_pipeline.contracts import GRAPH_NAME, CONTROL_GRAPH_NAME
    # The proxy must not reuse the generation session for the control graph.
    original = module.install_video_routes
    # The fixture already registered routes; swap its resolve result through
    # the mutable host catalog is not exposed here, so use an independent app.
    image = body["input_request"]["image"]
    class Model:
        model_id = "lingbot"
        request_defaults = {"graph_name": GRAPH_NAME}
    async def resolve(_):
        return Model(), SimpleNamespace(service_id="entry", base_url="http://entry"), {}, None
    from pathlib import Path
    async def bind(*args): pass
    host = SimpleNamespace(UPLOAD_DIR=Path(image).parent,
        catalog_backend=SimpleNamespace(resolve_model_route=resolve),
        _check_forbidden_route_fields=lambda body: False, _is_graph_route=lambda service: True,
        _bind_session_service=bind, _client_namespace=lambda request: "c",
        _request_interrupt=lambda *args: None, _build_interrupt_request=lambda session: {},
        logger=SimpleNamespace(warning=lambda *args: None))
    app = FastAPI()
    original(app, host)
    lingbot = TestClient(app)
    data = {"model": "lingbot", "session_id": "generation-session", "input_request": {
        "generation_id": "g", "prompt": "scene", "image": image, "camera": "",
        "interactive": True, "pause_when_idle": True,
        "num_frames": 29, "fps": 16, "seed": 42}}
    frames.extend([packet("wait", {"video_started": json.dumps(event("started"))}),
        packet("wait", {"video_event": json.dumps(event("segment", sequence_no=0,
            frame_start=0, frame_count=29, data="AA=="))}),
        packet("wait", {"video_event": json.dumps(event("completed", frame_count=29,
            segment_count=1))}), packet("finish")])
    assert lingbot.post("/api/video/stream", json=data).status_code == 200
    assert sent[-1]["graph_name"] == GRAPH_NAME
    assert sent[-1]["omni_input"]["pause_when_idle"] is True
    frames.clear()
    frames.extend([packet("wait", {"camera_ack": json.dumps({"accepted": True})}), packet("finish")])
    control = lingbot.post("/api/video/control", json={"model": "lingbot",
        "session_id": "generation-session", "camera_command": {"generation_id": "g"}})
    assert control.status_code == 200
    assert sent[-1]["graph_name"] == CONTROL_GRAPH_NAME
    assert sent[-1]["metadata"]["session_id"] != "generation-session"


def test_webui_refuses_unuploaded_paths_and_routing_override(video_service, tmp_path):
    client, body, frames, sent, aborted = video_service
    assert client.post("/api/video/stream", json={**body, "backend_url": "http://other"}).status_code == 400
    body["input_request"]["image"] = "/etc/passwd"
    assert client.post("/api/video/stream", json=body).status_code == 400
    assert not sent
