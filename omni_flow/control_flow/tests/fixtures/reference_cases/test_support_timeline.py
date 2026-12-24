import pytest

from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.control_flow.timeline import config
from omni_flow.control_flow.timeline.aggregator import Aggregator, StatSnapshot
from omni_flow.control_flow.timeline.collector import _merge_results, handle_ctrl
from omni_flow.control_flow.timeline.collector import _participant_summary
from omni_flow.control_flow.timeline.event import Event, Span, SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder


def test_profile_participants_preserve_replicas_and_missing_responses():
    summary = _participant_summary([
        ("llm", {"success": True, "instance_id": "a", "process": {"pid": 1}}),
        ("llm", {"success": True, "instance_id": "b", "process": {"pid": 2}}),
        ("entry", None),
    ])
    assert summary["discovered_instances"] == 3
    assert summary["acknowledged_instances"] == 2
    assert summary["complete"] is False
    assert [p["instance_id"] for p in summary["participants"]] == ["a", "b", None]
    assert summary["participants"][-1]["error"] == "no response"
    assert _participant_summary([])["complete"] is False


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




def test_profile_status_excludes_preexisting_spans_and_rejects_unknown_session():
    previous = config.is_enabled()
    config.set_enabled(True)
    recorder = TimelineRecorder("worker")
    old = SpanKey("old", "worker", "node", "old")
    new = SpanKey("new", "worker", "node", "new")
    try:
        recorder.open_span(old)
        handle_ctrl(recorder, "worker", "i", {"action": "start", "session": "s"})
        recorder.open_span(new)
        status = handle_ctrl(recorder, "worker", "i", {"action": "status", "session": "s"})
        assert status["diagnostics"]["active_spans"] == 1
        recorder.close_span(new)
        assert recorder.profile_status("s")["active_spans"] == 0
        assert not handle_ctrl(recorder, "worker", "i", {"action": "stop", "session": "wrong"})["success"]
        assert recorder.profile_status("s")["known_session"]
        assert handle_ctrl(recorder, "worker", "i", {"action": "stop", "session": "s"})["success"]
    finally:
        recorder.close_span(old)
        recorder.stop()
        config.set_enabled(previous)
