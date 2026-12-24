"""Token-path/v1 counterpart of the legacy cross-role timeline tests."""

import pytest

from omni_flow.control_flow import timeline as tl
from omni_flow.control_flow.protocol import (
    DataEvent,
    PathToken,
    RequestKey,
    TokenPath,
    make_delivery_id,
    make_event_id,
)
from omni_flow.control_flow.protocol.codec import event_from_wire, event_to_wire
from omni_flow.control_flow.timeline.aggregator import CROSS_ROLE_METRIC
from omni_flow.control_flow.timeline.event import SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder


def _data_event(send_wall=None):
    framework_meta = {} if send_wall is None else {"_tl_send_wall": send_wall}
    activation_id = "activation"
    event_id = make_event_id(activation_id, "llm.x", 0)
    route_id = "llm.x->entry.y"
    delivery_id = make_delivery_id(
        event_id, route_id, "entry.y", "group", "slot", 0
    )
    return DataEvent(
        request=RequestKey("session", "gc"),
        delivery_id=delivery_id,
        event_id=event_id,
        activation_id=activation_id,
        source_node="llm.x",
        target_node="entry.y",
        route_id=route_id,
        group_id="group",
        slot_id="slot",
        path=(PathToken("llm.x", activation_id, 0, event_id),),
        payload={"value": 1},
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id=event_id,
        framework_meta=framework_meta,
    )


def test_send_wall_survives_token_path_wire():
    restored = event_from_wire(event_to_wire(_data_event(1234.5)))
    assert restored.framework_meta["_tl_send_wall"] == 1234.5
    assert restored.request == RequestKey("session", "gc")
    assert restored.path == _data_event(1234.5).path


def test_receiver_produces_cross_role_metric():
    recorder = TimelineRecorder("entry")
    tl.set_recorder(recorder)
    tl.config.set_enabled(True)
    try:
        key = SpanKey.for_request(
            RequestKey("session", "gc"), "entry", "entry.y", "activation"
        )
        recorder.open_span(key, remote_send_wall=1000.0, arrive_wall=1000.037)
        recorder.record(key, "_start")
        recorder.record(key, "_activate")
        recorder.record(key, "_end")
        recorder.close_span(key)
        recorder.aggregator.flush()

        stat = recorder.aggregator.snapshot().data[f"y/{CROSS_ROLE_METRIC}"]["cum"]
        assert stat.count == 1
        assert stat.avg == pytest.approx(0.037)
    finally:
        tl.config.set_enabled(False)
        recorder.stop()


def test_graph_entry_without_send_wall_has_no_cross_role_metric():
    recorder = TimelineRecorder("entry")
    tl.set_recorder(recorder)
    tl.config.set_enabled(True)
    try:
        key = SpanKey.for_request(
            RequestKey("session", "gc"), "entry", "entry.src", "activation"
        )
        recorder.open_span(key)
        recorder.record(key, "_activate")
        recorder.record(key, "_end")
        recorder.close_span(key)
        recorder.aggregator.flush()
        assert f"src/{CROSS_ROLE_METRIC}" not in recorder.aggregator.snapshot().data
    finally:
        tl.config.set_enabled(False)
        recorder.stop()
