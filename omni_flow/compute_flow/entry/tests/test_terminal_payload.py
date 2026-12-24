"""Actual native response-state contracts after removal of Python HTTP loops.

HTTP cancellation/ACK/owner drain integration remains in native_graph_origin and
native_entry_output; this file checks the same native state used by that route.
"""
import asyncio
import pytest
from omni_flow.compute_flow.entry import EntryImpl, GraphHttpTerminalPolicy
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import SYSTEM_FINISH


def state(graph="generate", promote=True):
    policy = GraphHttpTerminalPolicy(retain_keys=("response_json", "summary"), required_keys=("response_json",)) if promote else None
    return native().GraphHttpState(graph, policy)


def test_terminal_promotion_is_isolated_between_concurrent_requests():
    first, second = state(), state()
    first.wait({"response_json": "/first.png", "summary": "first", "private": True}, "")
    second.wait({"response_json": "/second.png", "summary": "second"}, "")
    assert first.finish({}, True) is None
    assert second.finish({}, True) is None
    assert first.commit_finish()["data"] == {"response_json": "/first.png", "summary": "first", SYSTEM_FINISH: []}
    assert second.commit_finish()["data"] == {"response_json": "/second.png", "summary": "second", SYSTEM_FINISH: []}


def test_terminal_promotion_fails_closed_without_required_wait_key():
    value = state()
    value.wait({"summary": "missing media"}, "")
    assert value.finish({}, True) is None
    error = value.commit_finish()
    assert error["kind"] == "error" and "required keys: response_json" in error["data"]
    assert value.fail("later cancellation") is None


def test_graph_http_adapter_emits_only_one_terminal_finish():
    value = state()
    value.wait({"response_json": "/superseded.png"}, "")
    value.wait({"response_json": "/only-once.png"}, "")
    assert value.finish({}, True) is None
    assert value.finish({}, True) is None
    assert value.commit_finish()["data"] == {"response_json": "/only-once.png", SYSTEM_FINISH: []}
    assert value.commit_finish() is None


def test_unconfigured_graph_preserves_default_finish_payload():
    value = state("understand", False)
    value.wait({"output_text": "hello"}, "hello")
    assert value.full_text == "hello"
    assert value.finish({"full_output_text": value.full_text}, True) is None
    assert value.commit_finish() == {"kind": "finish", "data": {SYSTEM_FINISH: [], "full_output_text": "hello"}}


def test_business_finish_is_visible_before_actual_terminal():
    value = state()
    value.wait({"response_json": "/actual.png"}, "")
    assert value.finish({SYSTEM_FINISH: [], "business": True}, False) == {"kind": "finish", "data": {"business": True}}
    assert not value.terminal
    assert value.finish({}, True) is None
    assert value.commit_finish()["data"] == {"response_json": "/actual.png", SYSTEM_FINISH: []}


def test_native_state_does_not_commit_system_before_owner_drain():
    value = state()
    value.wait({"response_json": "/pending.png"}, "")
    assert value.finish({}, True) is None
    assert value.fail("physical drain failed after system result") == {"kind": "error", "data": "physical drain failed after system result"}
    assert value.commit_finish() is None


def test_native_state_rejects_business_only_eof():
    value = state()
    assert value.finish({"done": True}, False)["kind"] == "finish"
    error = value.commit_finish()
    assert error["kind"] == "error" and "without a physical SYSTEM_FINISH" in error["data"]


def test_removed_python_handler_refuses_before_request_or_resource_side_effects():
    class Forbidden:
        async def read(self):
            pytest.fail("request read occurred before native-only refusal")
    entry = EntryImpl.__new__(EntryImpl)
    with pytest.raises(TypeError, match="Python request orchestration was removed"):
        asyncio.run(entry._handle_http_request(Forbidden()))
