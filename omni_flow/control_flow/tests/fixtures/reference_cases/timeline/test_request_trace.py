"""请求级 Timeline 原始 span 保留测试。"""

from __future__ import annotations

from omni_flow.control_flow import timeline as tl
from omni_flow.control_flow.timeline.event import SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder
from omni_flow.control_flow.timeline.collector import _request_trace_payload, _request_trace_report
from omni_flow.control_flow.timeline.request_trace import RequestTraceRecorder


def test_request_trace_recorder_keeps_only_enabled_request():
    store = RequestTraceRecorder("llm", max_traces=2, max_spans_per_trace=2)
    rec = TimelineRecorder("llm")
    tl.config.set_enabled(True)
    try:
        traced = SpanKey(
            "gc-traced", "llm", "llm.generate", "a", session_id="s1"
        )
        plain = SpanKey("gc-plain", "llm", "llm.generate", "b")
        store.enable("trace-1", "gc-traced", session_id="s1")

        rec.record(traced, "_start", ts=1.0)
        rec.record(traced, "_end", ts=2.0)
        rec.record(plain, "_start", ts=1.0)
        rec.record(plain, "_end", ts=2.0)

        # 直接拿 recorder 内的 span 验证 store 的副本是序列化原始 event。
        store.capture(rec._active.pop(traced))
        store.capture(rec._active.pop(plain))
        dumped = store.dump("trace-1")
        assert dumped is not None
        assert dumped["gc_id"] == "gc-traced"
        assert len(dumped["spans"]) == 1
        assert [event["tag"] for event in dumped["spans"][0]["events"]] == [
            "_start", "_end",
        ]
    finally:
        tl.config.set_enabled(False)
        rec.stop()


def test_request_trace_report_reuses_aggregated_metric_names():
    report = _request_trace_report([{
        "role": "llm",
        "trace": {
            "spans": [{
                "span_key": {
                    "gc_id": "gc-1", "role": "llm",
                    "node": "llm.interface.generate", "activation_id": "a",
                    "or_group": "input_0",
                },
                "remote_send_wall": None,
                "arrive_wall": None,
                "closed": True,
                "events": [
                    {"tag": "_activate", "ts": 1.0, "seq": 0, "attrs": None},
                    {"tag": "_iface_begin", "ts": 1.1, "seq": 1, "attrs": None},
                    {"tag": "_iface_end", "ts": 1.5, "seq": 2, "attrs": None},
                    {"tag": "_end", "ts": 1.7, "seq": 3, "attrs": None},
                ],
                "values": [["n_tokens", 4]],
            }],
        },
    }])

    metrics = report.to_dict()["llm"]["generate/input_0"]
    assert metrics["iface_begin→iface_end"]["cum"]["count"] == 1
    assert metrics["iface_end→end"]["cum"]["count"] == 1
    assert metrics["#n_tokens"]["cum"]["count"] == 1


def test_request_trace_payload_keeps_reports_separate_per_trace():
    trace_a = [{
        "role": "llm",
        "trace": {"spans": [{
            "span_key": {"gc_id": "gc-a", "role": "llm", "node": "llm.generate", "activation_id": "a", "or_group": "input_0"},
            "closed": True,
            "events": [{"tag": "_iface_begin", "ts": 1.0, "seq": 0, "attrs": None}, {"tag": "_iface_end", "ts": 2.0, "seq": 1, "attrs": None}],
            "values": [], "remote_send_wall": None, "arrive_wall": None,
        }]},
    }]
    trace_b = [{
        "role": "llm",
        "trace": {"spans": [{
            "span_key": {"gc_id": "gc-b", "role": "llm", "node": "llm.generate", "activation_id": "b", "or_group": "input_0"},
            "closed": True,
            "events": [{"tag": "_iface_begin", "ts": 1.0, "seq": 0, "attrs": None}, {"tag": "_iface_end", "ts": 4.0, "seq": 1, "attrs": None}],
            "values": [], "remote_send_wall": None, "arrive_wall": None,
        }]},
    }]

    first = _request_trace_payload("trace-a", trace_a)
    second = _request_trace_payload("trace-b", trace_b)
    metric = "iface_begin→iface_end"
    assert first["report"]["llm"]["generate/input_0"][metric]["cum"]["count"] == 1
    assert first["report"]["llm"]["generate/input_0"][metric]["cum"]["vmax"] == 1.0
    assert second["report"]["llm"]["generate/input_0"][metric]["cum"]["count"] == 1
    assert second["report"]["llm"]["generate/input_0"][metric]["cum"]["vmax"] == 3.0


def test_request_trace_recorder_lists_newest_enabled_trace_first():
    store = RequestTraceRecorder("llm", max_traces=2, max_spans_per_trace=2)
    store.enable("trace-old", "gc-old", session_id="s-old", request_id="r-old")
    store.enable("trace-new", "gc-new", session_id="s-new", request_id="r-new")

    summaries = store.summaries()
    assert [summary["trace_id"] for summary in summaries] == ["trace-new", "trace-old"]
    assert summaries[0]["gc_id"] == "gc-new"
    assert summaries[0]["session_id"] == "s-new"
    assert summaries[0]["span_count"] == 0


def test_profile_session_enables_request_traces_and_refreshes_previous_results():
    tl.config.set_enabled(False)
    tl.config.set_request_trace_enabled(False)
    rec = TimelineRecorder("entry")
    try:
        rec.begin_profile_session("first")
        assert tl.config.request_trace_enabled()
        rec.enable_request_trace("old-request", "gc-old")
        assert [item["trace_id"] for item in rec.request_trace_summaries()] == [
            "old-request",
        ]
        rec.end_profile_session("first")
        assert not tl.config.request_trace_enabled()
        # end_profile 停止采集，但本轮结果仍可供 Request Timeline 页面读取。
        assert rec.request_trace("old-request") is not None

        rec.begin_profile_session("second")
        # 每次重新 start_profile 都清空上轮结果。
        assert rec.request_trace_summaries() == []
        assert rec.request_trace("old-request") is None
        rec.end_profile_session("second")
    finally:
        tl.config.set_enabled(False)
        tl.config.set_request_trace_enabled(False)
        rec.stop()


def test_profile_session_can_disable_request_timeline():
    tl.config.set_enabled(False)
    tl.config.set_request_trace_enabled(False)
    rec = TimelineRecorder("entry")
    try:
        rec.begin_profile_session("aggregate-only", request_timeline=False)
        assert tl.config.is_enabled()
        assert not tl.config.request_trace_enabled()
        assert not rec.enable_request_trace("request", "gc")
        rec.end_profile_session("aggregate-only")
        assert rec.request_trace_summaries() == []
    finally:
        tl.config.set_enabled(False)
        tl.config.set_request_trace_enabled(False)
        rec.stop()


def test_timeline_recorder_query_includes_active_existing_timeline_points(monkeypatch):
    monkeypatch.setattr("omni_flow.control_flow.timeline.clock.now", lambda: 1.05)
    tl.config.apply({
        "timeline": {"enabled": True, "request_trace": {"enabled": True}},
    })
    rec = TimelineRecorder("llm")
    try:
        key = SpanKey("gc-active", "llm", "llm.generate", "a", "input_0")
        rec.enable_request_trace("request-active", "gc-active")
        rec.open_span(key, remote_send_wall=10.0, arrive_wall=11.0)
        rec.record(key, "_start", ts=1.0)
        rec.record_activate(key)
        rec.record(key, "_iface_begin", attrs={"source": "existing-timeline"}, ts=1.1)
        rec.record_value(key, "first_generator_ready_queue_wait_ms", 3.5)
        rec.record(key, "_yield", attrs={"yield_idx": 0}, ts=1.2)

        dumped = rec.request_trace("request-active")
        assert dumped is not None
        assert len(dumped["spans"]) == 1
        span = dumped["spans"][0]
        assert span["closed"] is False
        assert [event["tag"] for event in span["events"]] == [
            "_start", "_activate", "_iface_begin", "_yield",
        ]
        assert span["events"][2]["attrs"] == {"source": "existing-timeline"}
        assert span["values"] == [("first_generator_ready_queue_wait_ms", 3.5)]
    finally:
        tl.config.apply({"timeline": {"enabled": False}})
        rec.stop()


def test_timeline_recorder_captures_closed_trace_span():
    tl.config.apply({
        "timeline": {"enabled": True, "request_trace": {"enabled": True}},
    })
    rec = TimelineRecorder("entry")
    try:
        key = SpanKey(
            "gc-1", "entry", "entry.wait", "a", "wait_0", "s1"
        )
        rec.enable_request_trace("request-1", "gc-1", session_id="s1")
        rec.record(key, "_start", ts=1.0)
        rec.record(key, "_end", ts=1.25)
        rec.close_span(key)

        dumped = rec.request_trace("request-1")
        assert dumped is not None
        assert dumped["trace_id"] == "request-1"
        assert dumped["session_id"] == "s1"
        assert dumped["spans"][0]["span_key"]["node"] == "entry.wait"
        assert dumped["spans"][0]["events"][-1]["tag"] == "_end"
    finally:
        tl.config.apply({"timeline": {"enabled": False}})
        rec.stop()


def test_request_trace_isolates_same_gc_id_across_sessions():
    store = RequestTraceRecorder("worker")
    first = SpanKey("shared", "worker", "worker.a", "a", session_id="s1")
    second = SpanKey("shared", "worker", "worker.b", "b", session_id="s2")
    store.enable("s1:shared", "shared", session_id="s1")
    store.enable("s2:shared", "shared", session_id="s2")

    from omni_flow.control_flow.timeline.event import Event, Span

    store.capture(Span(first, events=[Event("_end", 1.0, 0)], closed=True))
    store.capture(Span(second, events=[Event("_end", 2.0, 1)], closed=True))

    assert store.dump("s1:shared")["spans"][0]["span_key"]["node"] == "worker.a"
    assert store.dump("s2:shared")["spans"][0]["span_key"]["node"] == "worker.b"


def test_loss_counters_survive_eviction_and_reset_on_new_capture():
    from omni_flow.control_flow.timeline.event import Span
    store = RequestTraceRecorder('mm', max_traces=1, max_spans_per_trace=1)
    store.enable('first', 'a', session_id='s')
    span = Span(span_key=SpanKey('a', 'mm', 'rpc', 'id', session_id='s'))
    store.capture(span)
    store.capture(span)
    store.enable('second', 'b', session_id='s')
    assert store.dump('first') is None
    assert store.diagnostics()['evicted_request_traces'] == 1
    assert store.diagnostics()['dropped_request_spans'] == 1
    store.clear()
    assert store.diagnostics()['evicted_request_traces'] == 0
    assert store.diagnostics()['dropped_request_spans'] == 0
