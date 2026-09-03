from __future__ import annotations

import asyncio
import io
import json
import threading
import wave
from types import SimpleNamespace

import numpy as np

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.roles.role import GraphCallResult


class _MemoryManager:
    @staticmethod
    def get_real_tensor(value):
        return value


def test_audio_pcm_and_wav_helpers_are_model_independent() -> None:
    pcm = EntryImpl.audio_pcm16_bytes(
        [np.array([-1.0, 0.0], dtype=np.float32), np.array([1.0])]
    )
    assert np.frombuffer(pcm, dtype="<i2").tolist() == [-32767, 0, 32767]

    wav = EntryImpl.audio_wav_bytes(pcm, 24000)
    with wave.open(io.BytesIO(wav), "rb") as reader:
        assert reader.getframerate() == 24000
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.readframes(3) == pcm


def test_graph_audio_response_joins_sequential_graph_calls_into_one_wav() -> None:
    entry = EntryImpl.__new__(EntryImpl)
    entry.memory_manager = _MemoryManager()
    observed = []

    async def graph_call(
        name,
        session_id,
        input_params,
        *,
        on_result,
        meta,
        transport,
    ):
        del transport
        observed.append((name, session_id, input_params, meta))
        value = float(input_params["value"])
        await on_result(
            GraphCallResult(
                success=True,
                session_id=session_id,
                gc_id=f"rid-{value}",
                wait_outputs_or={
                    "audio_parts": np.array([value], dtype=np.float32),
                    "sample_rate": 16000,
                    "decoded_sequence_no": 0,
                    "decoder_finish": True,
                },
                finish_flags_or={},
                resource_free_fn=None,
            )
        )

    entry.graph_call_with_cancel = graph_call

    async def run():
        return await entry.graph_audio_response(
            SimpleNamespace(transport=None),
            graph_name="speech",
            session_id="session",
            graph_calls=[
                ({"value": 0.25}, {"generation_id": "a"}),
                ({"value": 0.5}, {"generation_id": "b"}),
            ],
            default_sample_rate=16000,
            stream=False,
        )

    response = asyncio.run(run())
    assert len(observed) == 2
    with wave.open(io.BytesIO(response.body), "rb") as reader:
        samples = np.frombuffer(reader.readframes(2), dtype="<i2")
    assert samples.tolist() == [8191, 16383]


def test_graph_http_interrupt_is_a_session_control_call_not_a_graph() -> None:
    entry = EntryImpl.__new__(EntryImpl)
    entry._function_trace_capture_lock = threading.Lock()
    entry._function_trace_capture_id = ""
    observed = []

    async def cancel_session(session_id, *, wait, reason):
        observed.append((session_id, wait, reason))
        return ["send_request_session-a_rid-a"]

    entry.cancel_session = cancel_session

    class Request:
        async def read(self):
            return json.dumps(
                {
                    "name": "interrupt_or_abort",
                    "meta": {"session_id": "session-a"},
                    "input_params": {"interrupt": True},
                }
            ).encode("utf-8")

    response = asyncio.run(entry._handle_http_request(Request()))

    assert response.status == 200
    assert json.loads(response.body) == {
        "ok": True,
        "session_id": "session-a",
        "cancelled": ["send_request_session-a_rid-a"],
    }
    assert observed == [("session-a", False, "user_interrupt")]


def test_graph_http_interrupt_can_expand_one_client_session() -> None:
    class SplitSessionEntry(EntryImpl):
        def graph_http_cancel_session_ids(self, session_id):
            return (session_id, f"{session_id}-llm", f"{session_id}-dit")

    entry = SplitSessionEntry.__new__(SplitSessionEntry)
    observed = []

    async def cancel_session(session_id, *, wait, reason):
        observed.append((session_id, wait, reason))
        return [f"rid:{session_id}"] if session_id.endswith("-llm") else []

    entry.cancel_session = cancel_session
    response = asyncio.run(
        entry.graph_http_control_response("interrupt_or_abort", "session-a")
    )

    assert response.status == 200
    assert json.loads(response.body)["cancelled"] == ["rid:session-a-llm"]
    assert observed == [
        ("session-a", False, "user_interrupt"),
        ("session-a-llm", False, "user_interrupt"),
        ("session-a-dit", False, "user_interrupt"),
    ]


def test_graph_http_cancel_reasons_are_explicit_and_do_not_hide_graph_errors() -> None:
    assert EntryImpl.GRAPH_HTTP_CANCEL_REASONS == {"user_interrupt", "user_cancel"}
    assert "on_result returned false" not in EntryImpl.GRAPH_HTTP_CANCEL_REASONS
    assert "graph call failed" not in EntryImpl.GRAPH_HTTP_CANCEL_REASONS


def test_delayed_outer_http_start_reuses_common_routes_and_allows_adapters() -> None:
    class Server:
        def __init__(self):
            self.routes = []
            self.started = False

        def register_route(self, method, path, handler):
            self.routes.append((method, path, handler))

        def start(self):
            self.started = True

    entry = EntryImpl.__new__(EntryImpl)
    entry.outer_http_server = Server()
    entry.resolve_entry_bind = lambda **_: ("127.0.0.1", 8181)
    entry._handle_http_request = object()
    openai_handler = object()
    mounted = []
    entry.mount_webui_http = lambda server, *, mount_models: mounted.append(
        ("webui", server, mount_models)
    )
    entry.mount_timeline_http = lambda server: mounted.append(("timeline", server))
    entry.mount_engine_profile_http = lambda server: mounted.append(("profile", server))
    entry.mount_function_trace_http = lambda server: mounted.append(("trace", server))

    entry.start_outer_http(
        mount_models=False,
        extra_routes=(("POST", "/v1/chat/completions", openai_handler),),
    )

    assert entry.outer_http_server.started
    assert entry.outer_http_server.routes == [
        ("POST", "/request", entry._handle_http_request),
        ("POST", "/v1/chat/completions", openai_handler),
    ]
    assert mounted == [
        ("webui", entry.outer_http_server, False),
        ("timeline", entry.outer_http_server),
        ("profile", entry.outer_http_server),
        ("trace", entry.outer_http_server),
    ]
