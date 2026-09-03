"""Public terminal-frame contracts for LongCat-Next."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from omni_flow.control_flow.protocol import SYSTEM_FINISH
from omni_flow.control_flow.roles.models import GraphCallResult
from omni_flow.examples.longcat_next.entry import Entry


class _MemoryManager:
    @staticmethod
    def get_real_tensor(value):
        return value


class _Response:
    def __init__(self, *, status, headers):
        self.status = status
        self.headers = headers
        self.frames = []

    async def prepare(self, _request):
        return self

    async def write(self, data):
        self.frames.append(json.loads(data))

    async def write_eof(self):
        return None


class _Request:
    transport = None

    async def json(self):
        return {
            "name": "send_request",
            "meta": {"session_id": "offline"},
            "input_params": {"input_request": {"messages": []}},
        }


def _result(*, wait=None, finish=None, success=True, error=None):
    return GraphCallResult(
        success=success,
        session_id="offline",
        gc_id="offline-result",
        wait_outputs_or=wait or {},
        finish_flags_or=finish or {},
        error=error,
    )


def _entry():
    entry = Entry.__new__(Entry)
    entry.memory_manager = _MemoryManager()
    entry.consume_function_trace_capture = lambda _meta: None
    entry.all_to_list = lambda value: value
    return entry


def test_media_business_finish_is_merged_into_one_system_terminal(monkeypatch):
    entry = _entry()

    async def graph_call(_name, _session, inputs, *, on_result, **_kwargs):
        assert isinstance(inputs["input_request"], dict)
        assert await on_result(_result(wait={"output_text_i": "done"}))
        assert await on_result(_result(finish={"image_file": "/tmp/result.png"}))
        assert not await on_result(_result(finish={SYSTEM_FINISH: []}))
        assert not await on_result(_result(wait={"output_text": "late"}))

    entry.graph_call_with_cancel = graph_call
    module = __import__("omni_flow.examples.longcat_next.entry", fromlist=["web"])
    monkeypatch.setattr(module.web, "StreamResponse", _Response)

    response = asyncio.run(entry._handle_http_request(_Request()))

    assert [frame["kind"] for frame in response.frames] == ["wait", "finish"]
    assert response.frames[-1] == {
        "kind": "finish",
        "data": {
            "image_file": "/tmp/result.png",
            "full_output_text": "done",
        },
    }


def test_missing_system_finish_fails_closed(monkeypatch):
    entry = _entry()

    async def graph_call(_name, _session, _inputs, *, on_result, **_kwargs):
        assert await on_result(_result(finish={"audio_file": "/tmp/result.wav"}))

    entry.graph_call_with_cancel = graph_call
    module = __import__("omni_flow.examples.longcat_next.entry", fromlist=["web"])
    monkeypatch.setattr(module.web, "StreamResponse", _Response)

    response = asyncio.run(entry._handle_http_request(_Request()))

    assert response.frames == [
        {"kind": "error", "data": "graph completed without SYSTEM_FINISH"}
    ]


def test_backend_failure_is_one_error_terminal(monkeypatch):
    entry = _entry()
    cancel = SimpleNamespace(called=False)

    async def graph_call(
        _name, _session, _inputs, *, on_result, on_cancel, **_kwargs
    ):
        assert not await on_result(_result(success=False, error="decoder failed"))
        cancel.called = True
        await on_cancel()

    entry.graph_call_with_cancel = graph_call
    module = __import__("omni_flow.examples.longcat_next.entry", fromlist=["web"])
    monkeypatch.setattr(module.web, "StreamResponse", _Response)

    response = asyncio.run(entry._handle_http_request(_Request()))

    assert cancel.called
    assert response.frames == [{"kind": "error", "data": "decoder failed"}]
