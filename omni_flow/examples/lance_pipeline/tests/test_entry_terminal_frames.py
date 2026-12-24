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

from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind, SYSTEM_FINISH
from omni_flow.control_flow.sdk.role_results import result_from_envelope
from omni_flow.examples.lance_pipeline.entry import Entry


ROOT = Path(__file__).parents[1]


class _IdentityMemoryManager:
    @staticmethod
    async def get_real_tensor_async(value):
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
        "entry.interface.parse_request": parse_request,
        "llm.interface.generate": lambda _inputs: {
            "kv_prefix_len": 1,
            "input_start_len": 0,
            "joined_input_ids": [1],
            "joined_hash_ids": [1],
            "joined_emb": [[0.0]],
            "lance_modality_codes": [0],
            "lance_forward_position_ids": [[0, 0, 0]],
            "only_prefill": True,
            "history_extra_metadata": {},
        },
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
        from omni_flow.control_flow import native
        results = await _run_real_graph(graph_name, response_path)
        entry = Entry.__new__(Entry)
        state = native().GraphHttpState(request_name, entry.graph_http_terminal_policy(request_name))
        frames = []
        # The real native graph completed above. Feed its typed result kinds to
        # the same native state used by HTTP; no replacement Python HTTP loop.
        for result in results:
            values, finish = entry.graph_result_payload(result)
            if values:
                frame = state.wait(entry.graph_http_wait_payload(values), "")
                if frame is not None:
                    frames.append(frame)
            if finish or result.is_system_finish:
                frame = state.finish(finish, result.is_system_finish)
                if frame is not None:
                    frames.append(frame)
        terminal = state.commit_finish()  # _run_real_graph joined physical drain
        if terminal is not None:
            frames.append(terminal)
        assert [frame["kind"] for frame in frames] == ["wait", "finish"]
        assert frames[0]["data"] == {"latents_summary": '{"shape":[1,1,1,48]}', "response_json": response_path}
        assert frames[-1]["data"] == {**frames[0]["data"], SYSTEM_FINISH: []}
        assert sum(frame["kind"] == "finish" for frame in frames) == 1
    asyncio.run(scenario())


def test_non_media_system_finish_preserves_shared_text_contract():
    entry = Entry.__new__(Entry)

    assert entry.graph_http_finish_payload({SYSTEM_FINISH: []}, "answer") == {
        SYSTEM_FINISH: [],
        "full_output_text": "answer",
    }
