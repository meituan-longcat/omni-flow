import asyncio
import json
from pathlib import Path

import pytest
import yaml

from omni_flow.compute_flow.entry.stream_protocol import StreamProtocolError
from omni_flow.deploy.webui.catalog.entry_backend import EntryCatalogBackend
from omni_flow.deploy.webui.catalog.types import ModelDefinition
from omni_flow.deploy.webui.server import (
    _build_vla_request,
    _is_vla_service,
    _ndjson_output_action,
    _request_vla_completion,
    _stream_vla_completion,
)


def _model() -> ModelDefinition:
    return ModelDefinition(
        model_id="smolvla",
        family="smolvla",
        source="test",
        extra={
            "vla": {
                "state_dim": 6,
                "camera_names": ["camera1", "camera2", "camera3"],
            }
        },
    )


def _payload() -> dict:
    image_parts = [
        {"type": "image_url", "image_url": {"url": f"file:///tmp/camera-{i}.png"}}
        for i in range(1, 4)
    ]
    return {
        "model": "smolvla",
        "messages": [
            {"role": "assistant", "content": "old output"},
            {
                "role": "user",
                "content": [{"type": "text", "text": "pick up the cube"}, *image_parts],
            },
        ],
        "metadata": {"session_id": "control-loop-1"},
        "state": "0, 1 2,3, 4,5",
        "unnorm_key": "so100",
        "seed": 7,
        "inference": {"num_steps": 10},
        "graph_name": "predict_action",
        "timeout": 120,
    }


def _response_body() -> bytes:
    action = {
        "actions": [[0.25, -0.5], [0.75, 1.0]],
        "model": "smolvla",
        "action_horizon": 2,
        "action_dim": 2,
        "normalized": False,
        "metadata": {"latency_ms": 12.5},
    }
    frames = [
        {"kind": "ack", "data": {}},
        {"kind": "wait", "data": {"action_response": json.dumps(action)}},
        {"kind": "finish", "data": {}},
    ]
    return b"".join(json.dumps(frame).encode() + b"\n" for frame in frames)


def _install_backend(monkeypatch) -> None:
    body = _response_body()

    class Content:
        async def iter_any(self):
            for offset in range(0, len(body), 17):
                yield body[offset : offset + 17]

    class Response:
        status = 200
        content = Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    class Session:
        def post(self, target_url, *, json):
            assert target_url == "http://entry/request"
            assert json["name"] == "predict_action"
            state = json["input_params"]["input_request"]["observation"]["state"]
            assert state == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
            return Response()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        "omni_flow.deploy.webui.server.aiohttp.ClientSession", lambda **_: Session()
    )


def test_build_vla_request_maps_one_observation_not_chat_history() -> None:
    request = _build_vla_request(_payload(), _model())
    input_request = request["input_params"]["input_request"]

    assert request["name"] == "predict_action"
    assert request["meta"] == {"session_id": "control-loop-1"}
    assert input_request["observation"] == {
        "task": "pick up the cube",
        "state": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "images": {
            "camera1": "file:///tmp/camera-1.png",
            "camera2": "file:///tmp/camera-2.png",
            "camera3": "file:///tmp/camera-3.png",
        },
    }
    assert input_request["inference"] == {"num_steps": 10}
    assert "messages" not in input_request


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"state": "0,1"}, "exactly 6"),
        ({"state": "0,1,2,3,4,nan"}, "finite"),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "move"},
                            {"type": "image_url", "image_url": {"url": "file:///one.png"}},
                        ],
                    }
                ]
            },
            "requires 3 images",
        ),
    ],
)
def test_build_vla_request_rejects_invalid_observation(update, message) -> None:
    with pytest.raises(ValueError, match=message):
        _build_vla_request(_payload() | update, _model())


def test_action_result_is_validated_as_structured_data() -> None:
    result = _ndjson_output_action(
        {
            "kind": "wait",
            "data": {
                "action_response": json.dumps(
                    {
                        "actions": [[1, 2], [3, 4]],
                        "action_horizon": 2,
                        "action_dim": 2,
                        "normalized": False,
                    }
                )
            },
        }
    )
    assert result["actions"] == [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(StreamProtocolError, match="rectangular"):
        _ndjson_output_action(
            {"kind": "wait", "data": {"action_response": {"actions": [[1], [2, 3]]}}}
        )


def test_vla_stream_emits_action_content_part_not_text(monkeypatch) -> None:
    _install_backend(monkeypatch)

    async def collect():
        return [
            chunk
            async for chunk in _stream_vla_completion(
                "http://entry/request", _payload(), _model()
            )
        ]

    chunks = asyncio.run(collect())
    decoded = [
        json.loads(chunk.decode().removeprefix("data: "))
        for chunk in chunks
        if chunk != b"data: [DONE]\n\n"
    ]
    content = decoded[0]["choices"][0]["delta"]["content"]
    assert content[0]["type"] == "action"
    assert content[0]["action"]["actions"] == [[0.25, -0.5], [0.75, 1.0]]
    assert not isinstance(content[0]["action"], str)
    assert decoded[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1] == b"data: [DONE]\n\n"


def test_vla_nonstream_emits_structured_action(monkeypatch) -> None:
    _install_backend(monkeypatch)
    status, response = asyncio.run(
        _request_vla_completion("http://entry/request", _payload(), _model())
    )
    content = response["choices"][0]["message"]["content"]
    assert status == 200
    assert content[0]["type"] == "action"
    assert content[0]["action"]["metadata"]["latency_ms"] == 12.5


def test_all_vla_webui_manifests_load_with_vla_route() -> None:
    examples = Path(__file__).resolve().parents[2] / "examples"
    paths = [
        examples / "smolvla" / "webui" / "model.yaml",
        examples / "openvla" / "webui" / "model.yaml",
        examples / "openvla" / "webui" / "model_oft.yaml",
    ]
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8181")
    for path in paths:
        payload = yaml.safe_load(path.read_text())
        payload["_entry"] = {"api": "vla_ndjson"}
        snapshot, _ = backend._snapshot_from_payload(payload, str(path))
        service = next(iter(snapshot.services.values()))
        assert _is_vla_service(service)
        assert snapshot.models[0].extra["vla"]["state_dim"] > 0
