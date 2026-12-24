use omni_flow_control::graph::compiler::GroupKind;
use omni_flow_control::observability::{config, monotonic_now, probes::*, Span, TimelineRecorder};
use omni_flow_control::protocol::{DataEvent, RequestKey};
use omni_flow_control::runtime::models::{ActivationPayload, ActivationRequest, Fields};
use serde_json::json;
use std::sync::{Arc, Mutex};
static CONFIG: Mutex<()> = Mutex::new(());
fn event(delivery: &str) -> DataEvent {
    serde_json::from_value(json!({"request":{"session_id":"s","gc_id":"g"},"event_id":"e","delivery_id":delivery,
        "activation_id":"source","source_node":"entry.graph_call.entry","target_node":"worker.interface.forward",
        "route_id":"route","group_id":"group","slot_id":"slot","path":[],"payload":{},"order_lane_id":"lane",
        "predecessor_delivery_id":null,"order_event_id":null,"broadcast_ordinal":0,"lease_id":null,
        "user_meta":{"_tl_request_trace_id":"trace","_tl_request_id":"public"},"framework_meta":{"_tl_send_wall":1.0}})).unwrap()
}
fn action(events: Vec<DataEvent>, activation: &str) -> ActivationRequest {
    ActivationRequest {
        request: RequestKey::new("s", "g").unwrap(),
        activation_id: activation.into(),
        node_key: "worker.interface.forward".into(),
        group_id: "group".into(),
        kind: GroupKind::Direct,
        payload: ActivationPayload::Mapping(Fields::new()),
        base_path: vec![],
        contributing_events: events.into(),
        order_lane_id: None,
        order_event_id: None,
        predecessor_delivery_id: None,
        bucket_key: None,
        metadata: Fields::new(),
    }
}
fn closed(recorder: &TimelineRecorder) -> Arc<Mutex<Vec<Span>>> {
    let spans = Arc::new(Mutex::new(vec![]));
    let captured = spans.clone();
    recorder
        .aggregator()
        .set_submit_hook(Some(Arc::new(move |span| {
            captured.lock().unwrap().push(span)
        })));
    spans
}
#[test]
fn ingress_activation_business_stream_dispatch_and_close_match_existing_order() {
    let _serial = CONFIG.lock().unwrap();
    config::set_enabled(true);
    config::set_request_trace_enabled(true);
    let recorder = TimelineRecorder::new("worker");
    let spans = closed(&recorder);
    let context = TimelineContext::new(recorder.clone());
    let first = event("first");
    let second = event("second");
    context.ingress(&first, &first.user_meta);
    let boundary = monotonic_now();
    context.ingress(&second, &second.user_meta);
    let probe = context
        .activation(&action(vec![first, second], "active"))
        .unwrap();
    let guard = probe.enter();
    assert!(current_wire_context().is_some());
    {
        let _business = interface_scope();
        let active = current_context().unwrap();
        active
            .recorder
            .record(active.key.clone(), "user.step", None, None);
        for ordinal in 0u64..2 {
            let ordinal = ordinal.into();
            yielded(&ordinal);
            let _dispatch = send_scope(&ordinal);
        }
    }
    drop(probe);
    drop(guard);
    assert!(current_context().is_none());
    let spans = spans.lock().unwrap();
    assert_eq!(spans.len(), 1);
    let span = &spans[0];
    assert_eq!(
        span.events
            .iter()
            .map(|event| event.tag.as_str())
            .collect::<Vec<_>>(),
        vec![
            "_start",
            "_dep_ready",
            "_activate",
            "_iface_begin",
            "user.step",
            "_yield",
            "_send_begin",
            "_send_done",
            "_yield",
            "_send_begin",
            "_send_done",
            "_iface_end",
            "_end"
        ]
    );
    assert!(
        span.events[0].ts >= boundary,
        "last contribution anchors readiness"
    );
    assert!(span.closed);
    assert_eq!(span.values.len(), 1);
    assert_eq!(span.values[0].0, "first_frame_transport_round_trip_ms");
    assert_eq!(
        recorder.request_trace("trace").unwrap().request_id,
        "public"
    );
    assert!(recorder.active_spans().is_empty());
    assert_eq!(context.arrival_count(), 2);
    context.clear();
    assert_eq!(context.arrival_count(), 0);
    config::set_enabled(false);
    config::set_request_trace_enabled(false);
}
#[test]
fn nested_and_concurrent_probe_guards_restore_request_scoped_context() {
    let _serial = CONFIG.lock().unwrap();
    config::set_enabled(true);
    let recorder = TimelineRecorder::new("worker");
    let spans = closed(&recorder);
    let context = TimelineContext::new(recorder.clone());
    let parent = context.activation(&action(vec![], "parent")).unwrap();
    let parent_guard = parent.enter();
    {
        let child = context.activation(&action(vec![], "child")).unwrap();
        let _child_guard = child.enter();
        assert_eq!(current_context().unwrap().key.activation_id, "child");
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    assert!(current_context().is_none());
                    let other = context.activation(&action(vec![], "other")).unwrap();
                    let _other_guard = other.enter();
                    assert_eq!(current_context().unwrap().key.activation_id, "other");
                })
                .join()
                .unwrap();
        });
    }
    assert_eq!(current_context().unwrap().key.activation_id, "parent");
    drop(parent);
    drop(parent_guard);
    assert!(current_context().is_none());
    assert_eq!(spans.lock().unwrap().len(), 3);
    assert!(recorder.active_spans().is_empty());
    config::set_enabled(false);
}
#[test]
fn failures_close_exactly_once_disabled_probes_do_not_create_spans_and_metadata_stamps() {
    let _serial = CONFIG.lock().unwrap();
    config::set_enabled(true);
    let recorder = TimelineRecorder::new("worker");
    let spans = closed(&recorder);
    let context = TimelineContext::new(recorder.clone());
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let probe = context.activation(&action(vec![], "failed")).unwrap();
        let _guard = probe.enter();
        let _business = interface_scope();
        yielded(&0u64.into());
        let _dispatch = send_scope(&0u64.into());
        panic!("business failed");
    }));
    assert!(failed.is_err());
    assert!(current_context().is_none());
    assert!(recorder.active_spans().is_empty());
    let spans = spans.lock().unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(
        spans[0]
            .events
            .iter()
            .filter(|event| event.tag == "_end")
            .count(),
        1
    );
    let mut meta = Fields::new();
    stamp_send_wall(&mut meta);
    assert!(meta["_tl_send_wall"].as_f64().unwrap() > 0.0);
    config::set_enabled(false);
    meta.clear();
    stamp_send_wall(&mut meta);
    assert!(meta.is_empty());
    context.ingress(&event("disabled"), &Fields::new());
    assert_eq!(context.arrival_count(), 0);
    assert!(context.activation(&action(vec![], "disabled")).is_none());
}
