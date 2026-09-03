"""Contracts for request-local WAIT-to-terminal payload promotion."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

import pytest

from omni_flow.compute_flow.entry import EntryImpl, GraphHttpTerminalPolicy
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
        self.eof = False

    async def prepare(self, _request):
        return self

    async def write(self, data: bytes):
        self.frames.append(data)

    async def write_eof(self):
        self.eof = True


class _Request:
    transport = None

    def __init__(self, name: str, session_id: str):
        self.name = name
        self.session_id = session_id

    async def read(self):
        return json.dumps(
            {
                "name": self.name,
                "meta": {"session_id": self.session_id},
                "input_params": {"input_request": {"prompt": "offline"}},
            }
        ).encode("utf-8")


class _PromotingEntry(EntryImpl):
    GRAPH_HTTP_TERMINAL_POLICIES = {
        "generate": GraphHttpTerminalPolicy(
            retain_keys=("response_json", "summary"),
            required_keys=("response_json",),
        )
    }


def _entry() -> _PromotingEntry:
    entry = _PromotingEntry.__new__(_PromotingEntry)
    entry.memory_manager = _IdentityMemoryManager()
    entry._function_trace_capture_lock = threading.Lock()
    entry._function_trace_capture_id = ""
    return entry


def _result(
    session_id: str,
    *,
    wait: dict[str, Any] | None = None,
    finish: dict[str, Any] | None = None,
) -> GraphCallResult:
    return GraphCallResult(
        success=True,
        session_id=session_id,
        gc_id=f"rid-{session_id}",
        wait_outputs_or=wait or {},
        finish_flags_or=finish or {},
    )


def _frames(response: _StreamResponse) -> list[dict[str, Any]]:
    return [json.loads(frame) for frame in response.frames]


def test_terminal_promotion_is_isolated_between_concurrent_requests(monkeypatch):
    async def scenario():
        entry = _entry()
        both_waits_seen = asyncio.Event()
        wait_count = 0
        wait_lock = asyncio.Lock()

        async def graph_call(_name, session_id, _input_params, *, on_result, **_kwargs):
            nonlocal wait_count
            assert await on_result(
                _result(
                    session_id,
                    wait={
                        "response_json": f"/{session_id}.png",
                        "summary": session_id,
                        "private": "not-terminal-data",
                    },
                )
            )
            async with wait_lock:
                wait_count += 1
                if wait_count == 2:
                    both_waits_seen.set()
            await both_waits_seen.wait()
            assert await on_result(_result(session_id, finish={SYSTEM_FINISH: []}))

        entry.graph_call_with_cancel = graph_call
        first, second = await asyncio.gather(
            entry._handle_http_request(_Request("generate", "first")),
            entry._handle_http_request(_Request("generate", "second")),
        )
        return first, second

    entry_module = __import__("omni_flow.compute_flow.entry.entry", fromlist=["web"])
    monkeypatch.setattr(entry_module.web, "StreamResponse", _StreamResponse)
    first, second = asyncio.run(scenario())

    assert _frames(first)[-1] == {
        "kind": "finish",
        "data": {"response_json": "/first.png", "summary": "first"},
    }
    assert _frames(second)[-1] == {
        "kind": "finish",
        "data": {"response_json": "/second.png", "summary": "second"},
    }


def test_terminal_promotion_fails_closed_without_required_wait_key(monkeypatch):
    async def scenario():
        entry = _entry()

        async def graph_call(
            _name,
            session_id,
            _input_params,
            *,
            on_result,
            **_kwargs,
        ):
            assert await on_result(
                _result(session_id, wait={"summary": "missing media"})
            )
            keep = await on_result(
                _result(session_id, finish={SYSTEM_FINISH: []})
            )
            assert keep is False
            # SYSTEM_FINISH does not invoke Role's cancellation callback.  The
            # callback itself must therefore publish the concrete policy error
            # before returning false, rather than raising into a silent EOF.

        entry.graph_call_with_cancel = graph_call
        return await entry._handle_http_request(_Request("generate", "missing"))

    entry_module = __import__("omni_flow.compute_flow.entry.entry", fromlist=["web"])
    monkeypatch.setattr(entry_module.web, "StreamResponse", _StreamResponse)
    response = asyncio.run(scenario())

    frames = _frames(response)
    assert [frame["kind"] for frame in frames] == ["wait", "error"]
    assert "required keys: response_json" in frames[-1]["data"]
    assert all(frame["kind"] != "finish" for frame in frames)


def test_graph_http_adapter_emits_only_one_terminal_finish(monkeypatch):
    async def scenario():
        entry = _entry()
        callback_results: list[bool] = []

        async def graph_call(_name, session_id, _input_params, *, on_result, **_kwargs):
            callback_results.append(
                await on_result(
                    _result(
                        session_id,
                        wait={"response_json": "/superseded.png"},
                    )
                )
            )
            callback_results.append(
                await on_result(
                    _result(
                        session_id,
                        wait={"response_json": "/only-once.png"},
                    )
                )
            )
            callback_results.append(
                await on_result(_result(session_id, finish={SYSTEM_FINISH: []}))
            )
            callback_results.append(
                await on_result(_result(session_id, finish={SYSTEM_FINISH: []}))
            )

        entry.graph_call_with_cancel = graph_call
        response = await entry._handle_http_request(_Request("generate", "duplicate"))
        return response, callback_results

    entry_module = __import__("omni_flow.compute_flow.entry.entry", fromlist=["web"])
    monkeypatch.setattr(entry_module.web, "StreamResponse", _StreamResponse)
    response, callback_results = asyncio.run(scenario())

    frames = _frames(response)
    assert callback_results == [True, True, True, False]
    assert [frame["kind"] for frame in frames] == ["wait", "wait", "finish"]
    assert frames[-1]["data"] == {"response_json": "/only-once.png"}
    assert sum(frame["kind"] == "finish" for frame in frames) == 1


def test_unconfigured_graph_preserves_default_finish_payload(monkeypatch):
    async def scenario():
        entry = _entry()

        async def graph_call(_name, session_id, _input_params, *, on_result, **_kwargs):
            assert await on_result(_result(session_id, wait={"output_text": "hello"}))
            assert await on_result(_result(session_id, finish={SYSTEM_FINISH: []}))

        entry.graph_call_with_cancel = graph_call
        return await entry._handle_http_request(_Request("understand", "text"))

    entry_module = __import__("omni_flow.compute_flow.entry.entry", fromlist=["web"])
    monkeypatch.setattr(entry_module.web, "StreamResponse", _StreamResponse)
    response = asyncio.run(scenario())

    assert _frames(response)[-1] == {
        "kind": "finish",
        "data": {SYSTEM_FINISH: [], "full_output_text": "hello"},
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"retain_keys": (), "required_keys": ("response_json",)},
        {"retain_keys": ("response_json",), "required_keys": ()},
        {"retain_keys": ("summary",), "required_keys": ("response_json",)},
    ],
)
def test_terminal_policy_rejects_unsafe_configuration(kwargs):
    with pytest.raises(ValueError):
        GraphHttpTerminalPolicy(**kwargs)
