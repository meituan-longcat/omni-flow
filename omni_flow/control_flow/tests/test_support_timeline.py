import pytest

from omni_flow.control_flow import function_tracing
from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.control_flow.timeline import config
from omni_flow.control_flow.timeline.aggregator import Aggregator, StatSnapshot
from omni_flow.control_flow.timeline.collector import _merge_results, handle_ctrl
from omni_flow.control_flow.timeline.event import Event, Span, SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder


def test_span_key_isolates_same_gc_id_in_different_sessions():
    a = SpanKey.for_request(RequestKey("s-a", "gc"), "r", "n", "act")
    b = SpanKey.for_request(RequestKey("s-b", "gc"), "r", "n", "act")
    assert a != b
    assert a.request_key == RequestKey("s-a", "gc")
    assert a.gc_id == "gc"


def test_span_metrics_and_aggregator_keep_business_samples():
    key = SpanKey.for_request(RequestKey("s", "g"), "role", "role.node", "a")
    span = Span(
        key,
        events=[
            Event("_start", 1.0, 1),
            Event("decode", 1.2, 2),
            Event("_done", 1.5, 3),
        ],
        values=[("tokens", 7.0)],
        closed=True,
    )
    metrics = dict(span.metric_intervals())
    assert metrics["start→decode"] == pytest.approx(0.2)
    assert metrics["decode→done"] == pytest.approx(0.3)

    aggregator = Aggregator()
    aggregator.submit(span)
    aggregator.flush()
    snap = aggregator.snapshot()
    assert any("tokens" in metric for metric in snap.data)


def test_recorder_request_key_lifecycle_and_profile_merge():
    config.set_enabled(True)
    recorder = TimelineRecorder("worker")
    recorder.start()
    try:
        key = recorder.on_inbound_arrive(
            request_key=RequestKey("session", "gc"),
            role="worker",
            to_node="worker.generate",
            activation_id="a0",
        )
        assert key is not None and key.session_id == "session"
        recorder.record(key, "_done", ts=recorder.now() + 0.001)
        recorder.close_span(key)
        recorder.aggregator.flush()
        snapshot = recorder.snapshot()
        clone = StatSnapshot.from_dict(snapshot.to_dict())
        assert clone.to_dict() == snapshot.to_dict()

        started = handle_ctrl(recorder, "worker", "i-1", {
            "action": "start", "session": "profile-1"
        })
        assert started["status"] == "started"
        stopped = handle_ctrl(recorder, "worker", "i-1", {
            "action": "stop", "session": "profile-1"
        })
        report = _merge_results([("worker", stopped)])
        assert report.roles == ["worker"]
    finally:
        recorder.stop()
        config.set_enabled(False)


def test_function_trace_context_exposes_request_key():
    token = function_tracing.bind_context(
        "trace", request_key=RequestKey("session", "gc")
    )
    try:
        assert function_tracing.current_metadata() == {
            "trace_id": "trace",
            "gc_id": "gc",
            "session_id": "session",
        }
    finally:
        function_tracing.reset_context(token)
