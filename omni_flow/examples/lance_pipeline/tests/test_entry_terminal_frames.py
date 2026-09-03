"""Offline end-to-end contracts for Lance media terminal frames."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import io
import json
import threading
from pathlib import Path

import pytest

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.protocol import RequestKey, ResultKind, SYSTEM_FINISH
from omni_flow.control_flow.roles.models import result_from_envelope
from omni_flow.examples.lance_pipeline.entry import Entry


ROOT = Path(__file__).parents[1]


class _IdentityMemoryManager:
    @staticmethod
    def get_real_tensor(value):
        return value


class _StreamResponse:
    def __init__(self, *, status, headers):
        self.status = status
        self.headers = headers
        self.frames: list[bytes] = []
        self.eof = False

    async def prepare(self, _request):
        return self

    async def write(self, data: bytes):
        self.frames.append(data)

    async def write_eof(self):
        self.eof = True


class _Request:
    transport = None

    def __init__(self, name: str):
        self.name = name

    async def read(self):
        return json.dumps({
            "name": self.name,
            "meta": {"session_id": f"offline-{self.name}"},
            "input_params": {"input_request": {"prompt": "offline"}},
        }).encode("utf-8")


def _compiled_plan(graph_name: str):
    with contextlib.redirect_stdout(io.StringIO()):
        graph = GraphParser(str(ROOT / graph_name)).structured_graph
    return compile_graph(graph)


def _offline_forwards(response_path: str):
    def parse_request(_inputs):
        return {
            "full_text_ids": [1],
            "pad_token_id": 0,
            "hash_id": 1,
            "vit_image": None,
            "vae_image": None,
            "modality_offset": [],
            "modality_source_length": [],
            "modality_count": 0,
            "request_step": 0,
            "max_new_tokens": 1,
            "diffusion_params": {},
            "dynamic_input_ids": [1],
            "vit_count": 0,
            "vae_count": 0,
            "lance_modality_kinds_json": "{}",
            "lance_encoder_request_json": "{}",
            "init_vae_count": 0,
        }

    return {
        "llm.interface.parse_request": parse_request,
        "llm.interface.join_input": lambda _inputs: {
            "prefill_len": 1,
            "only_prefill": True,
        },
        "llm.interface.generate": lambda _inputs: {"kv_prefix_len": 1},
        "diffusion.interface.generate_image": lambda _inputs: {
            "latent_handle": "offline-handle",
            "latents_summary": '{"shape":[1,1,1,48]}',
            "latents": "offline-latent",
            "decode_metadata_json": "{}",
        },
        "vae_decoder.interface.decode": lambda _inputs: {
            "response_json": response_path,
        },
        # Counts are zero in this text-only fixture, so these branches are not
        # activated.  Registering them keeps the real plan fully bound.
        "vision_encoder.interface.encode": lambda _inputs: {},
        "vae_encoder.interface.encode": lambda _inputs: {},
    }


async def _run_real_graph(graph_name: str, response_path: str):
    plan = _compiled_plan(graph_name)
    call_name = next(iter(plan.graph_call_nodes))
    call = plan.graph_call_nodes[call_name]
    assert call.finish_flags_or == []

    engine = ControlFlowEngine(plan, _offline_forwards(response_path))
    handle = await engine.start_graph_call(
        RequestKey("offline-session", graph_name),
        call_name,
        {"input_request": "{}"},
    )
    envelopes = await asyncio.wait_for(handle.wait(), timeout=3)
    assert [result.kind for result in envelopes] == [
        ResultKind.WAIT,
        ResultKind.SYSTEM_FINISH,
    ]
    assert dict(envelopes[0].data) == {
        "latents_summary": '{"shape":[1,1,1,48]}',
        "response_json": response_path,
    }
    assert dict(envelopes[-1].data) == {SYSTEM_FINISH: []}
    return tuple(result_from_envelope(result) for result in envelopes)


def _decoded_frames(response: _StreamResponse) -> list[dict]:
    return [json.loads(frame) for frame in response.frames]


@pytest.mark.parametrize(
    ("graph_name", "request_name", "response_path"),
    [
        ("graph_image.py", "generate_image", "/tmp/offline-lance.png"),
        ("graph_video.py", "generate_video", "/tmp/offline-lance.mp4"),
    ],
)
def test_real_media_graph_finishes_once_with_decoder_payload(
    monkeypatch, graph_name, request_name, response_path
):
    async def scenario():
        results = await _run_real_graph(graph_name, response_path)
        entry = Entry.__new__(Entry)
        entry.memory_manager = _IdentityMemoryManager()
        entry._function_trace_capture_lock = threading.Lock()
        entry._function_trace_capture_id = ""

        async def graph_call(name, _session_id, _input_params, *, on_result, **_kwargs):
            assert name == request_name

            async def consume():
                for result in results:
                    assert await on_result(result) is True

            # The production facade may consume results in a child task;
            # exercise the request-local callback closure across that boundary.
            await asyncio.create_task(consume())

        entry.graph_call_with_cancel = graph_call
        response = await entry._handle_http_request(_Request(request_name))

        frames = _decoded_frames(response)
        assert [frame["kind"] for frame in frames] == ["wait", "finish"]
        assert frames[0]["data"] == {
            "latents_summary": '{"shape":[1,1,1,48]}',
            "response_json": response_path,
        }
        assert frames[-1]["data"] == frames[0]["data"]
        assert SYSTEM_FINISH not in frames[-1]["data"]
        assert sum(frame["kind"] == "finish" for frame in frames) == 1
        assert response.eof is True

    entry_module = importlib.import_module("omni_flow.compute_flow.entry.entry")
    monkeypatch.setattr(entry_module.web, "StreamResponse", _StreamResponse)
    asyncio.run(scenario())


def test_non_media_system_finish_preserves_shared_text_contract():
    entry = Entry.__new__(Entry)

    assert entry.graph_http_finish_payload({SYSTEM_FINISH: []}, "answer") == {
        SYSTEM_FINISH: [],
        "full_output_text": "answer",
    }
