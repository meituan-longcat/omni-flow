use omni_flow_control::protocol::codec::event_from_wire;
use omni_flow_control::protocol::RequestKey;
use omni_flow_control::transport::{codec::TransportWireCodec, *};
use serde_json::{json, Value};
#[test]
fn version_boot_and_family_negotiation_remains_strict() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    let codec = TransportWireCodec::default();
    for value in fixture["events"].as_array().unwrap() {
        let event = event_from_wire(value).unwrap();
        let family = MessageFamily::for_event(&event);
        let wire = codec
            .encode(
                &event,
                family,
                "graph",
                "node",
                "sender",
                "receiver",
                None,
                Some("work".into()),
            )
            .unwrap();
        assert_eq!(
            codec
                .decode(&wire, "receiver", Some(family))
                .unwrap()
                .message,
            event
        );
        assert!(codec.decode(&wire, "old-boot", None).is_err());
        let mut bad = wire.clone();
        bad["protocol_version"] = json!("token-path/v0");
        assert!(codec.decode(&bad, "receiver", None).is_err());
        let mut missing = wire.clone();
        missing.as_object_mut().unwrap().remove("origin");
        assert!(codec.decode(&missing, "receiver", None).is_err());
        let mut future = wire.clone();
        future["extra"] = json!(true);
        assert!(codec.decode(&future, "receiver", None).is_err());
    }
}
#[test]
fn route_singleflight_waiter_cancellation_cannot_poison_other_waiters() {
    use omni_flow_control::support::promise::promise;
    use omni_flow_control::transport::routing::CanonicalRouteCache;
    use std::future::Future;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    struct Noop;
    impl Wake for Noop {
        fn wake(self: Arc<Self>) {}
    }
    let waker = Waker::from(Arc::new(Noop));
    let mut cx = Context::from_waker(&waker);
    let cache = CanonicalRouteCache::new();
    let r = RequestKey::new("s", "g").unwrap();
    let (tx, rx) = promise();
    let endpoint = Endpoint {
        role: "worker".into(),
        instance_id: "one".into(),
        boot_id: "boot".into(),
        ip: "127.0.0.1".into(),
        port: 1234.into(),
        ipc_path: String::new(),
        dp_idx: Some(0.into()),
    };
    let mut owner = Box::pin(
        cache.resolve(r.clone(), "node".into(), 0u64.into(), || async {
            Ok(rx.await.unwrap())
        }),
    );
    assert!(owner.as_mut().poll(&mut cx).is_pending());
    let mut cancelled = Box::pin(
        cache.resolve(r.clone(), "node".into(), 0u64.into(), || async {
            panic!("waiter must not install")
        }),
    );
    assert!(cancelled.as_mut().poll(&mut cx).is_pending());
    drop(cancelled);
    let mut waiter = Box::pin(
        cache.resolve(r.clone(), "node".into(), 0u64.into(), || async {
            panic!("waiter must not install")
        }),
    );
    assert!(waiter.as_mut().poll(&mut cx).is_pending());
    tx.resolve(endpoint.clone());
    assert_eq!(
        owner.as_mut().poll(&mut cx),
        Poll::Ready(Ok(endpoint.clone()))
    );
    assert_eq!(
        waiter.as_mut().poll(&mut cx),
        Poll::Ready(Ok(endpoint.clone()))
    );
    assert_eq!(cache.peek(&r, "node", &0u64.into()), Some(endpoint));
    assert_eq!(cache.cleanup_request(&r), 1);
}
#[test]
fn inflight_waiters_are_evented_per_request_and_global() {
    use omni_flow_control::transport::inflight::InflightLedger;
    use std::future::Future;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    struct Noop;
    impl Wake for Noop {
        fn wake(self: Arc<Self>) {}
    }
    let waker = Waker::from(Arc::new(Noop));
    let mut cx = Context::from_waker(&waker);
    let ledger = InflightLedger::new();
    let a = RequestKey::new("a", "g").unwrap();
    let b = RequestKey::new("b", "g").unwrap();
    ledger.begin(&a);
    ledger.begin(&b);
    let mut all = Box::pin(ledger.wait(None));
    let mut first = Box::pin(ledger.wait(Some(&a)));
    let cancelled = ledger.wait(Some(&a));
    drop(cancelled);
    assert!(all.as_mut().poll(&mut cx).is_pending());
    assert!(first.as_mut().poll(&mut cx).is_pending());
    ledger.end(&a).unwrap();
    assert_eq!(first.as_mut().poll(&mut cx), Poll::Ready(()));
    assert!(all.as_mut().poll(&mut cx).is_pending());
    ledger.end(&b).unwrap();
    assert_eq!(all.as_mut().poll(&mut cx), Poll::Ready(()));
    assert!(ledger.end(&a).is_err());
}
#[test]
fn stale_retirement_cannot_reopen_terminal_or_remove_new_generation() {
    use omni_flow_control::protocol::TerminalStatus;
    use omni_flow_control::transport::lifecycle::{IngressDisposition, IngressLifecycle};
    use std::time::{Duration, Instant};
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    let event = event_from_wire(&fixture["events"][0]).unwrap();
    let request = event.request();
    let mut state = IngressLifecycle::new(Duration::from_secs(5)).unwrap();
    let now = Instant::now();
    let generation = state.bind_graph(request, "graph", None).unwrap();
    state
        .register(request, "node".into(), 1, Some(generation))
        .unwrap();
    let lease = state.begin_retiring(request).unwrap();
    assert_eq!(state.disposition(&event), IngressDisposition::Retiring);
    let (result, removed) = state.retire_request(request, Some(&lease), now).unwrap();
    assert!(result.accepted);
    assert_eq!(removed, vec![1]);
    let next = state.bind_graph(request, "graph", None).unwrap();
    assert_ne!(next, generation);
    state
        .register(request, "node".into(), 2, Some(next))
        .unwrap();
    assert!(
        !state
            .retire_request(request, Some(&lease), now)
            .unwrap()
            .0
            .accepted
    );
    assert_eq!(state.handler(request, "node"), Some(2));
    state
        .mark_terminal_status(request, TerminalStatus::Failed)
        .unwrap();
    state
        .mark_terminal_status(request, TerminalStatus::Cancelled)
        .unwrap();
    assert_eq!(
        state.disposition(&event),
        IngressDisposition::CancelledDataTail
    );
    state.cleanup_request(request, now).unwrap();
    assert_eq!(state.retained_graph_id(request), Some("graph"));
    assert!(!state.cancel_retiring(request, &lease));
    assert!(state.bind_graph(request, "graph", Some(next)).is_err());
    state.expire(now + Duration::from_secs(4));
    assert_eq!(state.retained_graph_id(request), Some("graph"));
    state.expire(now + Duration::from_secs(5));
    assert_eq!(state.retained_graph_id(request), None);
    state.bind_graph(request, "graph", None).unwrap();
}
#[test]
fn bootstrap_rollback_removes_only_its_handlers_and_fences_late_registration() {
    use omni_flow_control::transport::lifecycle::IngressLifecycle;
    use std::time::Duration;
    let r = RequestKey::new("s", "g").unwrap();
    let mut registry = IngressLifecycle::new(Duration::from_secs(5)).unwrap();
    registry.register(&r, "existing".into(), 7, None).unwrap();
    let (generation, owner) = registry.begin_bootstrap(&r, "graph").unwrap();
    assert!(owner);
    assert!(!registry.begin_bootstrap(&r, "graph").unwrap().1);
    registry
        .register(&r, "new".into(), 8, Some(generation))
        .unwrap();
    assert_eq!(registry.abort_bootstrap(&r, generation), vec![8]);
    assert_eq!(registry.handler(&r, "existing"), Some(7));
    assert!(registry
        .register(&r, "late".into(), 9, Some(generation))
        .is_err());
}
#[test]
fn shared_retirement_only_releases_own_lease_and_preserves_owner_fence() {
    use omni_flow_control::transport::lifecycle::{IngressDisposition, IngressLifecycle};
    use std::time::Duration;
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    let event = event_from_wire(&fixture["events"][0]).unwrap();
    let request = event.request();
    let mut registry = IngressLifecycle::new(Duration::from_secs(5)).unwrap();
    registry.bind_graph(request, "g", None).unwrap();
    registry.register(request, "owner".into(), 1, None).unwrap();
    let first = registry.begin_retiring(request).unwrap();
    let second = registry.begin_retiring(request).unwrap();
    registry.complete_shared_retirement(request, &first);
    assert_eq!(registry.disposition(&event), IngressDisposition::Retiring);
    registry.begin_closing(request).unwrap();
    registry.complete_shared_retirement(request, &second);
    assert_eq!(registry.disposition(&event), IngressDisposition::Closing);
    assert_eq!(registry.handler(request, "owner"), Some(1));
}

#[test]
fn retirement_drain_excludes_next_generation_but_final_drain_keeps_physical_owners() {
    use omni_flow_control::transport::inflight::InflightLedger;
    use std::{future::Future, sync::Arc, task::{Context, Wake, Waker}};
    struct Noop;
    impl Wake for Noop { fn wake(self: Arc<Self>) {} }
    let waker = Waker::from(Arc::new(Noop));
    let mut cx = Context::from_waker(&waker);
    let ledger = InflightLedger::new();
    let request = RequestKey::new("retirement", "ownership").unwrap();
    let old = ledger.owner(&request);
    let next = ledger.owner(&request);
    let observer = next.retirement_observer();
    let mut retirement = Box::pin(ledger.wait_retirement(&request));
    let mut final_drain = Box::pin(ledger.wait(Some(&request)));
    observer(true);
    assert!(retirement.as_mut().poll(&mut cx).is_pending());
    drop(old);
    assert!(retirement.as_mut().poll(&mut cx).is_ready());
    assert!(final_drain.as_mut().poll(&mut cx).is_pending());
    drop(next);
    assert_eq!(ledger.count(Some(&request)), 1, "callback still owns its physical envelope");
    drop(observer);
    assert!(final_drain.as_mut().poll(&mut cx).is_ready());
    assert_eq!(ledger.count(None), 0);
}
