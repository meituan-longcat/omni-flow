import json

from omni_flow.control_flow import function_tracing
from omni_flow.control_flow.protocol import RequestKey


def test_function_trace_exports_request_scoped_cross_role_flow(monkeypatch, tmp_path):
    monkeypatch.setenv("OMNI_FLOW_FUNCTION_TRACE", "on")
    monkeypatch.setenv("OMNI_FLOW_FUNCTION_TRACE_DIR", str(tmp_path))
    function_tracing.stop()
    function_tracing.setup("worker")
    request = RequestKey("session", "gc")
    assert function_tracing.start("trace", request_key=request) is True
    token = function_tracing.bind_context("trace", request_key=request)
    try:
        assert function_tracing.record_flow(
            "start", "delivery-1", "token-path-send", {"target": "entry"}
        ) is True
        assert function_tracing.record_flow(
            "end", "delivery-1", "token-path-receive", {"source": "worker"}
        ) is True
    finally:
        function_tracing.reset_context(token)
    output = function_tracing.stop()

    document = json.loads(open(output, encoding="utf-8").read())
    flows = [event for event in document["traceEvents"] if event.get("cat") == "zmq"]
    assert [event["ph"] for event in flows] == ["s", "f"]
    assert {event["id2"]["global"] for event in flows} == {"delivery-1"}
    assert all(event["args"]["session_id"] == "session" for event in flows)
    assert all(event["args"]["gc_id"] == "gc" for event in flows)
    assert flows[-1]["bp"] == "e"


def test_function_trace_context_mismatch_cannot_pollute_active_trace(monkeypatch, tmp_path):
    monkeypatch.setenv("OMNI_FLOW_FUNCTION_TRACE", "on")
    monkeypatch.setenv("OMNI_FLOW_FUNCTION_TRACE_DIR", str(tmp_path))
    function_tracing.stop()
    function_tracing.setup("entry")
    function_tracing.start("wanted", request_key=RequestKey("s", "g"))
    token = function_tracing.bind_context(
        "other", request_key=RequestKey("other-session", "other-gc")
    )
    try:
        assert function_tracing.record_flow("start", "wrong", "wrong") is False
    finally:
        function_tracing.reset_context(token)
    output = function_tracing.stop()
    document = json.loads(open(output, encoding="utf-8").read())
    assert not any(event.get("id2", {}).get("global") == "wrong"
                   for event in document["traceEvents"])
