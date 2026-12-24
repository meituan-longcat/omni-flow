use omni_flow_control::{
    protocol::{codec::event_from_wire, Event},
    transport::{
        memory::{FaultPlan, MemoryTransport},
        registry::{DispatchResult, HandlerRegistry},
        },
    Result,
};
use serde_json::{json, Value};
use std::{
    future::Future,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll, Wake, Waker},
    time::Duration,
};
fn event() -> Event {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    fixture["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|wire| event_from_wire(wire).unwrap())
        .find(|event| matches!(event, Event::DataEvent(_)))
        .unwrap()
}
fn wait<F: Future>(future: F) -> F::Output {
    struct Signal(std::thread::Thread);
    impl Wake for Signal {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Signal(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}
fn transport(fault: FaultPlan, manual: bool, capacity: usize) -> Arc<MemoryTransport> {
    MemoryTransport::new(
        Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
        fault,
        manual,
        capacity,
    )
    .unwrap()
}
#[test]
fn manual_delivery_orders_physical_completion_and_releases_observer_ownership() {
    let memory = transport(Default::default(), true, 8);
    let first = event();
    let mut second = first.clone();
    if let Event::DataEvent(data) = &mut second {
        data.broadcast_ordinal = 1u64.into();
        data.delivery_id = omni_flow_control::protocol::ids::delivery_id(
            &data.event_id,
            &data.route_id,
            &data.target_node,
            &data.group_id,
            &data.slot_id,
            &data.broadcast_ordinal,
        );
    }
    let called = Arc::new(std::sync::Mutex::new(vec![]));
    let physical = called.clone();
    let a = memory
        .send(
            first.clone(),
            Arc::new(move |_| {
                physical.lock().unwrap().push("first");
                Ok(DispatchResult::Accepted(json!(null)))
            }),
        )
        .unwrap();
    let physical = called.clone();
    let b = memory
        .send(
            second.clone(),
            Arc::new(move |_| {
                physical.lock().unwrap().push("second");
                Ok(DispatchResult::Accepted(json!(null)))
            }),
        )
        .unwrap();
    assert_eq!(memory.count(Some(first.request())), 2);
    assert_eq!(
        memory.pending_ids(),
        vec![first.message_id(), second.message_id()]
    );
    wait(
        memory
            .release_pending(
                Some(vec![second.message_id().into(), first.message_id().into()]),
                false,
            )
            .unwrap(),
    )
    .unwrap()
    .unwrap();
    wait(a).unwrap();
    wait(b).unwrap();
    assert_eq!(*called.lock().unwrap(), vec!["second", "first"]);
    assert_eq!(memory.count(None), 0);
    assert!(memory.pending_ids().is_empty());
}
#[test]
fn cancelled_manual_observer_keeps_queued_delivery_and_physical_release() {
    let memory = transport(Default::default(), true, 0);
    let event = event();
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    let observer = memory
        .send(
            event.clone(),
            Arc::new(move |_| {
                counted.fetch_add(1, Ordering::SeqCst);
                Ok(DispatchResult::Accepted(json!(null)))
            }),
        )
        .unwrap();
    drop(observer);
    assert_eq!(memory.count(None), 1);
    assert_eq!(memory.pending_ids(), vec![event.message_id()]);
    memory
        .release_pending(None, false)
        .unwrap()
        .blocking_wait()
        .unwrap()
        .unwrap();
    wait(memory.flush(None));
    assert_eq!(memory.count(None), 0);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(memory.history_dropped(), 2);
    assert!(memory.history().is_empty());
}
#[test]
fn faults_and_duplicate_deliveries_have_bounded_native_history() {
    let event = event();
    let mut fault = FaultPlan::default();
    fault
        .duplicate_deliveries
        .insert(event.message_id().into(), 2);
    let memory = transport(fault, false, 3);
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    wait(
        memory
            .send(
                event.clone(),
                Arc::new(move |_| {
                    counted.fetch_add(1, Ordering::SeqCst);
                    Ok(DispatchResult::Accepted(json!(null)))
                }),
            )
            .unwrap(),
    )
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(
        memory.history(),
        vec![
            (event.message_id().into(), 1, "delivered:0".into()),
            (event.message_id().into(), 1, "delivered:1".into()),
            (event.message_id().into(), 1, "delivered:2".into())
        ]
    );
    assert_eq!(memory.history_dropped(), 1);
    memory.clear_history();
    assert_eq!(memory.history_dropped(), 0);
    assert!(memory.history().is_empty());
}
#[test]
fn rejected_manual_selection_keeps_all_pending_owners() {
    let memory = transport(Default::default(), true, 0);
    let event = event();
    let observer = memory
        .send(
            event.clone(),
            Arc::new(|_| -> Result<_> { Ok(DispatchResult::Accepted(json!(null))) }),
        )
        .unwrap();
    assert!(memory
        .release_pending(
            Some(vec![event.message_id().into(), "missing".into()]),
            false
        )
        .is_err());
    assert_eq!(memory.pending_ids(), vec![event.message_id()]);
    memory
        .release_pending(None, false)
        .unwrap()
        .blocking_wait()
        .unwrap()
        .unwrap();
    wait(observer).unwrap();
}

#[test]
fn dropped_delivery_returns_timeout_without_replaying_the_handler() {
    let event = event();
    let memory = transport(FaultPlan {
        drop_attempts: [(event.message_id().to_owned(), 1)].into_iter().collect(),
        ..Default::default()
    }, false, 8);
    let result = wait(memory.send(event.clone(), Arc::new(|_| {
        panic!("a dropped message must not execute or be retried")
    })).unwrap());
    assert!(matches!(result, Err(omni_flow_control::Error::RpcTimeout(_))));
    wait(memory.flush(Some(event.request())));
    assert_eq!(memory.count(Some(event.request())), 0);
    assert_eq!(memory.history(), vec![
        (event.message_id().into(), 1, "attempt".into()),
        (event.message_id().into(), 1, "dropped".into()),
    ]);
}

#[test]
fn discarded_delivery_retires_only_work_without_an_accepted_duplicate() {
    for asynchronous in [false, true] {
        for first_accepted in [false, true] {
            let event = event();
            let mut faults = FaultPlan::default();
            faults.duplicate_deliveries.insert(event.message_id().into(), 1);
            let memory = transport(faults, false, 8);
            let calls = Arc::new(AtomicUsize::new(0));
            let observed = calls.clone();
            let disposition = Arc::new(move || {
                let first = observed.fetch_add(1, Ordering::SeqCst) == 0;
                Ok(if first && first_accepted { DispatchResult::Accepted(Value::Null) }
                    else { DispatchResult::DiscardedWork })
            });
            let sent = if asynchronous {
                memory.send_async(event.clone(), Arc::new(move |_, _| {
                    let disposition = disposition.clone();
                    Box::pin(async move { disposition() })
                }))
            } else {
                memory.send(event.clone(), Arc::new(move |_| disposition()))
            }.unwrap();
            let result = wait(sent);
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            if first_accepted { result.unwrap(); }
            else { assert!(matches!(result, Err(omni_flow_control::Error::Settled))); }
            assert_eq!(memory.count(Some(event.request())), 0);
        }
    }
}
