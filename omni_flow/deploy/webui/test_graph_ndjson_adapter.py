import asyncio
import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

import omni_flow.deploy.webui.server as webui_server
from omni_flow.deploy.webui.catalog.entry_backend import EntryCatalogBackend
from omni_flow.deploy.webui.catalog.types import ServiceDefinition
from omni_flow.deploy.webui.server import (
    _GRAPH_ARTIFACTS,
    _build_graph_request,
    _iter_ndjson_lines,
    _is_graph_service,
    _ndjson_output_audio,
    _ndjson_output_text,
    _request_graph_completion,
    _register_graph_artifact,
    _stream_graph_completion,
    api_graph_artifact,
)


def _payload() -> dict:
    return {
        "model": "qwen3-vl",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "file:///tmp/example.png"},
                    },
                    {"type": "text", "text": "Describe this image."},
                ],
            }
        ],
        "metadata": {"session_id": "vl-session"},
        "timeout": 120,
        "max_tokens": 64,
        "temperature": 0.2,
        "sampling_params": {"top_p": 0.9, "top_k": 5},
        "input_extra_infos": {"source": "webui"},
    }


def test_build_graph_request_preserves_multimodal_message_and_controls() -> None:
    request = _build_graph_request(_payload())

    assert request["name"] == "send_request"
    assert request["meta"] == {"session_id": "vl-session"}
    assert request["timeout"] == 120
    input_request = request["input_params"]["input_request"]
    assert input_request["messages"][0]["content"][0]["image_url"]["url"].endswith(
        "example.png"
    )
    assert input_request["sampling_params"] == {
        "max_new_tokens": 64,
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 5,
    }
    assert input_request["input_extra_infos"] == {"source": "webui"}


def test_build_graph_request_routes_and_only_forwards_allowed_controls() -> None:
    payload = _payload() | {
        "graph_name": "generate_video",
        "task": "text2video",
        "mode": "text2video",
        "height": 480,
        "width": 848,
        "num_frames": 61,
        "num_inference_steps": 30,
        "seed": 7,
        "cfg_text_scale": 4.5,
        "cfg_vit_scale": 2.0,
        "timestep_shift": 3.0,
        "cfg_renorm_min": 0.1,
        "cfg_renorm_type": "channel",
        "diffusion_params": {
            "height": 512,
            "timestep_shift": 3.5,
            "arbitrary_backend_option": "must-not-cross",
        },
        "arbitrary_backend_option": "must-not-cross",
    }

    request = _build_graph_request(payload)

    assert request["name"] == "generate_video"
    input_request = request["input_params"]["input_request"]
    assert input_request["task"] == "text2video"
    assert input_request["mode"] == "text2video"
    assert input_request["height"] == 480
    assert input_request["width"] == 848
    assert input_request["num_frames"] == 61
    assert input_request["num_inference_steps"] == 30
    assert input_request["seed"] == 7
    assert input_request["cfg_text_scale"] == 4.5
    assert input_request["cfg_vit_scale"] == 2.0
    assert input_request["timestep_shift"] == 3.0
    assert input_request["cfg_renorm_min"] == 0.1
    assert input_request["cfg_renorm_type"] == "channel"
    assert input_request["diffusion_params"] == {
        "height": 512,
        "timestep_shift": 3.5,
    }
    assert "graph_name" not in input_request
    assert "arbitrary_backend_option" not in input_request


def test_build_graph_request_requires_messages() -> None:
    with pytest.raises(ValueError, match="messages"):
        _build_graph_request({})


def test_graph_finish_does_not_duplicate_streamed_text() -> None:
    assert (
        _ndjson_output_text({"kind": "wait", "data": {"output_text": "hello"}}, "")
        == "hello"
    )
    assert (
        _ndjson_output_text(
            {"kind": "finish", "data": {"full_output_text": "hello world"}}, "hello"
        )
        == " world"
    )


def test_graph_audio_accepts_compact_pcm_payload() -> None:
    pcm = b"\x00\x00\xff\x7f"
    result = _ndjson_output_audio(
        {
            "kind": "wait",
            "data": {
                "audio": {
                    "data": base64.b64encode(pcm).decode(),
                    "format": "pcm_s16le",
                    "sample_rate": 24000,
                }
            },
        }
    )
    assert result == (pcm, 24000)


def test_graph_stream_reads_large_ndjson_audio_as_transport_chunks(monkeypatch) -> None:
    # The JSON record is deliberately larger than aiohttp's normal 64 KiB
    # readline limit. The adapter must use iter_any(), never StreamReader's
    # line iterator.
    records = [
        {"kind": "wait", "data": {"output_text": "hello"}},
        {
            "kind": "wait",
            "data": {"audio_parts": [0.25] * 20000, "sample_rate": 24000},
        },
        {"kind": "finish", "data": {"full_output_text": "hello"}},
    ]
    body = b"".join(json.dumps(record).encode() + b"\n" for record in records)
    assert max(map(len, body.splitlines())) > 64 * 1024

    class Content:
        def __aiter__(self):
            raise AssertionError("NDJSON must not use the limited line iterator")

        async def iter_any(self):
            for offset in range(0, len(body), 4093):
                yield body[offset : offset + 4093]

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
            assert json["name"] == "send_request"
            return Response()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        "omni_flow.deploy.webui.server.aiohttp.ClientSession", lambda **_: Session()
    )

    async def collect():
        return [
            item
            async for item in _stream_graph_completion(
                "http://entry/request", _payload(), "minicpmo"
            )
        ]

    chunks = asyncio.run(collect())
    decoded = [
        json.loads(item.decode().removeprefix("data: "))
        for item in chunks
        if item != b"data: [DONE]\n\n"
    ]
    deltas = [item["choices"][0]["delta"] for item in decoded]
    assert any(delta.get("content") == "hello" for delta in deltas)
    audio = next(delta["audio"] for delta in deltas if delta.get("audio"))
    assert audio["mime_type"] == "audio/pcm"
    assert audio["sample_rate"] == 24000
    assert len(base64.b64decode(audio["data"])) == 40000
    assert chunks[-1] == b"data: [DONE]\n\n"


def test_graph_stream_routes_generation_and_emits_safe_png(
    monkeypatch, tmp_path
) -> None:
    output = tmp_path / "result.png"
    output.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr(webui_server, "_artifact_roots", lambda: (tmp_path.resolve(),))
    _GRAPH_ARTIFACTS.clear()
    body = (
        json.dumps({"kind": "wait", "data": {"response_json": str(output)}})
        + "\n"
        + json.dumps({"kind": "finish", "data": {}})
        + "\n"
    ).encode()

    class Content:
        async def iter_any(self):
            yield body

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
            assert json["name"] == "generate_image"
            input_request = json["input_params"]["input_request"]
            assert input_request["task"] == "text2img"
            assert input_request["height"] == 768
            assert "graph_name" not in input_request
            return Response()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        "omni_flow.deploy.webui.server.aiohttp.ClientSession", lambda **_: Session()
    )
    payload = _payload() | {
        "model": "bagel-text2img",
        "graph_name": "generate_image",
        "task": "text2img",
        "height": 768,
    }

    async def collect():
        return [
            item
            async for item in _stream_graph_completion(
                "http://entry/request", payload, "bagel-text2img"
            )
        ]

    chunks = asyncio.run(collect())
    decoded = [
        json.loads(item.decode().removeprefix("data: "))
        for item in chunks
        if item != b"data: [DONE]\n\n"
    ]
    content = next(
        item["choices"][0]["delta"]["content"]
        for item in decoded
        if isinstance(item["choices"][0]["delta"].get("content"), list)
    )
    media_url = content[0]["image_url"]["url"]
    artifact_id = content[0]["omni_artifact_id"]
    assert media_url.startswith("/api/artifacts/")
    assert str(output) not in b"".join(chunks).decode()
    assert "base64" not in media_url

    _api, _artifacts, token, filename = media_url.strip("/").split("/", 3)
    response = asyncio.run(api_graph_artifact(token, filename))
    assert response.status_code == 200
    assert Path(response.path) == output
    denied = asyncio.run(api_graph_artifact(token, "different.png"))
    assert denied.status_code == 404

    chained = _build_graph_request(
        {
            "model": "bagel-text2img",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"omni-artifact:{artifact_id}"},
                            "omni_artifact_id": artifact_id,
                        }
                    ],
                }
            ],
            "metadata": {"session_id": "vl-session"},
        }
    )
    part = chained["input_params"]["input_request"]["messages"][0]["content"][0]
    assert part["image_url"]["url"] == str(output.resolve())
    assert "omni_artifact_id" not in part
    with pytest.raises(ValueError, match="model/session"):
        _build_graph_request(
            {
                "model": "bagel-text2img",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"omni-artifact:{artifact_id}"},
                                "omni_artifact_id": artifact_id,
                            }
                        ],
                    }
                ],
                "metadata": {"session_id": "another-session"},
            }
        )


def test_graph_nonstream_routes_video_and_emits_safe_mp4(monkeypatch, tmp_path) -> None:
    output = tmp_path / "result.mp4"
    output.write_bytes(b"not-a-real-mp4")
    monkeypatch.setattr(webui_server, "_artifact_roots", lambda: (tmp_path.resolve(),))
    _GRAPH_ARTIFACTS.clear()
    body = (
        json.dumps(
            {
                "kind": "wait",
                # Cosmos world-model graphs expose the typed decoder output
                # directly rather than wrapping it in response_json.
                "data": {"video_response": str(output)},
            }
        )
        + "\n"
    ).encode()

    class Content:
        async def iter_any(self):
            yield body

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
            assert json["name"] == "generate_video"
            input_request = json["input_params"]["input_request"]
            assert input_request["task"] == "text2video"
            assert input_request["num_frames"] == 61
            return Response()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        "omni_flow.deploy.webui.server.aiohttp.ClientSession", lambda **_: Session()
    )
    status, response = asyncio.run(
        _request_graph_completion(
            "http://entry/request",
            _payload()
            | {
                "graph_name": "generate_video",
                "task": "text2video",
                "num_frames": 61,
            },
            "lance-text2video",
        )
    )

    assert status == 200
    content = response["choices"][0]["message"]["content"]
    assert content[0]["type"] == "video_url"
    assert content[0]["video_url"]["url"].startswith("/api/artifacts/")
    assert str(output) not in json.dumps(response)
    assert "base64" not in json.dumps(response)


def test_graph_artifact_rejects_paths_outside_configured_roots(
    monkeypatch, tmp_path
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"secret")
    monkeypatch.setattr(webui_server, "_artifact_roots", lambda: (allowed.resolve(),))

    assert (
        _register_graph_artifact(
            str(outside), model_id="bagel-text2img", session_id="session"
        )
        is None
    )


def test_graph_artifact_root_environment_is_resolved_lazily(
    monkeypatch, tmp_path
) -> None:
    output = tmp_path / "late-root" / "result.png"
    output.parent.mkdir()
    output.write_bytes(b"png")
    # server.py was imported before this environment update. Registration
    # must still see the root selected by an embedding launcher.
    monkeypatch.setenv("OMNI_WEBUI_ARTIFACT_ROOTS", str(output.parent))

    part = _register_graph_artifact(
        str(output), model_id="bagel-img2img", session_id="session"
    )

    assert part is not None
    assert part["type"] == "image_url"


def test_graph_video_artifact_is_a_bearer_url_with_range_support(
    monkeypatch, tmp_path
) -> None:
    output = tmp_path / "result.mp4"
    output.write_bytes(b"0123456789abcdef")
    monkeypatch.setattr(webui_server, "_artifact_roots", lambda: (tmp_path.resolve(),))
    part = _register_graph_artifact(
        str(output), model_id="lance-video-edit", session_id="session"
    )
    assert part is not None
    url = part["video_url"]["url"]

    with TestClient(webui_server.app) as client:
        response = client.get(url, headers={"Range": "bytes=4-9"})
        unknown = client.get("/api/artifacts/" + "0" * 32 + "/result.mp4")

    assert response.status_code == 206
    assert response.content == b"456789"
    assert response.headers["accept-ranges"] == "bytes"
    assert response.headers["content-range"] == "bytes 4-9/16"
    assert response.headers["cross-origin-resource-policy"] == "same-origin"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert unknown.status_code == 404


def test_qwen3_vl_catalog_selects_graph_adapter() -> None:
    service = ServiceDefinition(
        service_id="qwen3-vl-local",
        base_url="http://127.0.0.1:8181",
        source="http://127.0.0.1:8181/webui/config",
        extra={"_entry_managed": True, "_entry_api": "graph_ndjson"},
    )
    assert _is_graph_service(service)

    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "omni_flow/examples/qwen3_vl/webui/model.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["_entry"] = {"api": "graph_ndjson"}
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8181")
    snapshot, fingerprint = backend._snapshot_from_payload(
        payload, "http://127.0.0.1:8181/webui/config"
    )

    assert fingerprint
    assert [model.model_id for model in snapshot.models] == ["qwen3-vl"]
    assert snapshot.models[0].capabilities == {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
        "streaming": True,
        "interrupt": True,
        "multi_turn": True,
    }
    assert all(_is_graph_service(item) for item in snapshot.services.values())


def test_webui_edit_chaining_contract_and_javascript_syntax() -> None:
    path = Path(__file__).with_name("static") / "app.js"
    source = path.read_text(encoding="utf-8")
    for contract in (
        "function latestEditArtifact()",
        'model.taskId !== "editing"',
        "conversation.model !== model.id",
        "conversation.sessionId !== state.sessionId",
        "state.attachments.some",
        "attachmentCounts(forSend)",
        "const chained = latestEditArtifact()",
        "omni_artifact_id: chained.artifactId",
        "artifactId: String(part.omni_artifact_id",
    ):
        assert contract in source
    node = shutil.which("node")
    if node is not None:
        subprocess.run([node, "--check", str(path)], check=True)


def test_webui_static_dom_references_are_declared_once() -> None:
    import re

    static = Path(__file__).with_name("static")
    html = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "app.js").read_text(encoding="utf-8")
    referenced_ids = set(re.findall(r'\$\("([^"]+)"\)', script))
    declared_ids = re.findall(r'id="([^"]+)"', html)
    assert referenced_ids <= set(declared_ids)
    assert len(declared_ids) == len(set(declared_ids))
