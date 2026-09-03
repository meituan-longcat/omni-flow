"""Offline contracts for Entry's batched-token performance logging."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from types import SimpleNamespace

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.protocol import SYSTEM_FINISH
from omni_flow.control_flow.roles.models import GraphCallResult


class _IdentityMemoryManager:
    @staticmethod
    def get_real_tensor(value):
        return value


class _StreamResponse:
    def __init__(self, *, status, headers):
        self.status = status
        self.headers = headers
        self.frames: list[bytes] = []

    async def prepare(self, _request):
        return self

    async def write(self, data: bytes):
        self.frames.append(data)

    async def write_eof(self):
        return None


class _Request:
    transport = None

    async def read(self):
        return json.dumps({
            "name": "generate",
            "meta": {"session_id": "batched"},
            "input_params": {"input_request": {"prompt": "offline"}},
        }).encode("utf-8")


def _result(*, wait=None, finish=None):
    return GraphCallResult(
        success=True,
        session_id="batched",
        gc_id="rid-batched",
        wait_outputs_or=wait or {},
        finish_flags_or=finish or {},
    )


def _entry() -> EntryImpl:
    entry = EntryImpl.__new__(EntryImpl)
    entry.memory_manager = _IdentityMemoryManager()
    entry._function_trace_capture_lock = threading.Lock()
    entry._function_trace_capture_id = ""
    return entry


def test_entry_tpot_counts_batched_tokens_and_stops_at_last_output(
    monkeypatch, caplog
):
    entry = _entry()

    async def graph_call(
        _name, _session_id, _input_params, *, on_result, **_kwargs
    ):
        assert await on_result(_result(wait={
            "output_text": "ab", "output_tokens": [1, 2],
        }))
        assert await on_result(_result(wait={
            "output_text": "cde", "output_tokens": [3, 4, 5],
        }))
        assert await on_result(_result(finish={SYSTEM_FINISH: []}))

    entry.graph_call_with_cancel = graph_call
    entry_module = __import__(
        "omni_flow.compute_flow.entry.entry", fromlist=["web"]
    )
    monkeypatch.setattr(entry_module.web, "StreamResponse", _StreamResponse)
    timestamps = iter([100.0, 100.1, 100.16, 100.8, 100.81])
    wall_time = entry_module.time.time
    monkeypatch.setattr(entry_module, "time", SimpleNamespace(
        time=wall_time,
        monotonic=lambda: next(timestamps),
    ))
    monkeypatch.delenv("SGLANG_NPU_PROFILE", raising=False)
    caplog.set_level(logging.INFO, logger=entry_module.__name__)

    response = asyncio.run(entry._handle_http_request(_Request()))

    assert [json.loads(frame)["kind"] for frame in response.frames] == [
        "wait", "wait", "finish",
    ]
    # The first callback already delivered two tokens. The remaining three
    # span 60 ms; the 640 ms wait for SYSTEM_FINISH is not decode time.
    assert any(
        "TPOT=20.0ms/tok tokens=5" in message
        for message in caplog.messages
    )


def test_entry_token_counter_ignores_non_token_wait_payloads():
    assert EntryImpl.graph_http_output_token_count({"response_json": "/x.png"}) == 0
    assert EntryImpl.graph_http_output_token_count({"output_tokens": [1, [2, 3]]}) == 3
    assert EntryImpl.graph_http_output_token_count({"output_tokens": []}) == 0


def test_entry_preserves_text_only_ttft_without_fabricating_tpot(
    monkeypatch, caplog
):
    entry = _entry()

    async def graph_call(
        _name, _session_id, _input_params, *, on_result, **_kwargs
    ):
        assert await on_result(_result(wait={"output_text": "hello"}))
        assert await on_result(_result(finish={SYSTEM_FINISH: []}))

    entry.graph_call_with_cancel = graph_call
    entry_module = __import__(
        "omni_flow.compute_flow.entry.entry", fromlist=["web"]
    )
    monkeypatch.setattr(entry_module.web, "StreamResponse", _StreamResponse)
    timestamps = iter([100.0, 100.05, 100.5, 100.51])
    wall_time = entry_module.time.time
    monkeypatch.setattr(entry_module, "time", SimpleNamespace(
        time=wall_time,
        monotonic=lambda: next(timestamps),
    ))
    monkeypatch.delenv("SGLANG_NPU_PROFILE", raising=False)
    caplog.set_level(logging.INFO, logger=entry_module.__name__)

    asyncio.run(entry._handle_http_request(_Request()))

    assert any("TTFT=50.0ms" in message for message in caplog.messages)
    assert any(
        "TPOT=n/a tokens=0" in message for message in caplog.messages
    )
