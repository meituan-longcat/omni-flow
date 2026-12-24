use omni_flow_control::{
    protocol::{codec::event_from_wire, Event},
    transport::{registry::*, MessageFamily},
    Error,
};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Barrier,
    },
    time::Duration,
};
fn event() -> Event {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/protocol.json")).unwrap();
    fixture["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| event_from_wire(v).unwrap())
        .find(|e| matches!(e, Event::DataEvent(_)))
        .unwrap()
}
fn registry() -> Arc<HandlerRegistry> {
    Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap())
}
#[test]
fn owned_and_borrowed_dispatch_complete_with_the_original_unmaterialized_event() {
    use omni_native_runtime::task::block_on;
    use std::sync::Mutex;

    for owned in [false, true] {
        for async_end in [false, true] {
            for failed in [false, true] {
                let registry = registry();
                let event = event();
                let original = &event as *const Event as usize;
                registry.bind_graph(event.request(), "g", None).unwrap();
                let calls = Arc::new(Mutex::new(Vec::new()));
                let mut handlers = HandlerSet::default();
                let log = calls.clone();
                handlers.delivery_begin = Some(Arc::new(move |_, _| {
                    log.lock().unwrap().push("begin");
                    Ok(())
                }));
                handlers.materialize = Some(Arc::new(|event| {
                    let mut materialized = event.clone();
                    if let Event::DataEvent(data) = &mut materialized {
                        data.payload.insert("materialized".into(), json!(true));
                    }
                    Ok(materialized)
                }));
                let log = calls.clone();
                handlers.async_handlers.insert(MessageFamily::Data, Arc::new(move |event, _| {
                    let log = log.clone();
                    Box::pin(async move {
                        let Event::DataEvent(data) = event else { panic!("expected DATA") };
                        assert_eq!(data.payload.get("materialized"), Some(&json!(true)));
                        log.lock().unwrap().push("handler");
                        if failed { Err(Error::Runtime("business failure".into())) }
                        else { Ok(json!(true)) }
                    })
                }));
                let log = calls.clone();
                let verify = move |event: &Event| {
                    let Event::DataEvent(data) = event else { panic!("expected DATA") };
                    assert!(!data.payload.contains_key("materialized"));
                    log.lock().unwrap().push("end");
                };
                if async_end {
                    handlers.async_delivery_end = Some(Arc::new(move |event, _| {
                        verify(&event);
                        Box::pin(async { Ok(()) })
                    }));
                } else {
                    handlers.delivery_end = Some(Arc::new(move |event, _| {
                        if !owned {
                            assert_eq!(event as *const Event as usize, original,
                                "a borrowed synchronous hook must retain the caller's event");
                        }
                        verify(event);
                        Ok(())
                    }));
                }
                registry.register(event.request(), "node", handlers, None).unwrap();
                let result = if owned {
                    block_on(registry.dispatch_owned_async(event.clone(), "node", "g"))
                } else {
                    block_on(registry.dispatch_scoped_async(&event, "node", "g", None, None, 0))
                };
                if failed {
                    assert!(matches!(result, Err(Error::Runtime(reason)) if reason == "business failure"));
                } else {
                    assert_eq!(result.unwrap(), DispatchResult::Accepted(json!(true)));
                }
                assert_eq!(*calls.lock().unwrap(), ["begin", "handler", "end"]);
                assert!(registry.delivery_flight_keys().is_empty());
            }
        }
    }
}
#[test]
fn active_duplicate_is_rejected_and_completed_results_are_not_cached() {
    let registry = registry();
    let event = event();
    registry.bind_graph(event.request(), "g", None).unwrap();
    let called = Arc::new(AtomicUsize::new(0));
    let seen = called.clone();
    let (started, entered) = std::sync::mpsc::channel();
    let release = Arc::new(Barrier::new(2));
    let gate = release.clone();
    let mut handlers = HandlerSet::default();
    handlers.handlers.insert(MessageFamily::Data, Arc::new(move |_, _| {
        let call = seen.fetch_add(1, Ordering::SeqCst);
        if call == 0 { started.send(()).unwrap(); gate.wait(); }
        Ok(json!(call))
    }));
    registry.register(event.request(), "node", handlers, None).unwrap();
    let owner = registry.clone(); let physical = event.clone();
    let first = std::thread::spawn(move || owner.dispatch(&physical, "node", "g", Some("w")));
    entered.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(matches!(registry.dispatch(&event, "node", "g", Some("w")), Err(Error::Protocol(_))));
    release.wait();
    assert_eq!(first.join().unwrap().unwrap(), DispatchResult::Accepted(json!(0)));
    assert_eq!(registry.dispatch(&event, "node", "g", Some("w")).unwrap(), DispatchResult::Accepted(json!(1)));
    assert_eq!(called.load(Ordering::SeqCst), 2);
    assert!(registry.delivery_flight_keys().is_empty());
}
#[test]
fn failed_handler_retries_and_can_reenter_registry_without_map_deadlock() {
    let registry = registry();
    let event = event();
    registry.bind_graph(event.request(), "g", None).unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    let weak = Arc::downgrade(&registry);
    let mut handlers = HandlerSet::default();
    handlers.handlers.insert(
        MessageFamily::Data,
        Arc::new(move |event, _| {
            weak.upgrade()
                .unwrap()
                .bind_graph(event.request(), "g", None)?;
            if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                Err(Error::Runtime("retry".into()))
            } else {
                Ok(json!(true))
            }
        }),
    );
    registry
        .register(event.request(), "node", handlers, None)
        .unwrap();
    assert!(registry
        .dispatch(&event, "node", "g", Some("w"),)
        .is_err());
    assert_eq!(
        registry
            .dispatch(&event, "node", "g", Some("w"),)
            .unwrap(),
        DispatchResult::Accepted(json!(true))
    );
    assert_eq!(count.load(Ordering::SeqCst), 2);
}
#[test]
fn bootstrap_can_register_without_holding_dispatch_lock() {
    let registry = registry();
    let event = event();
    let called = Arc::new(AtomicUsize::new(0));
    let seen = called.clone();
    registry.set_bootstrap(Arc::new(
        move |registry, request, node, graph, generation| {
            seen.fetch_add(1, Ordering::SeqCst);
            registry.bind_graph(request, graph, Some(generation))?;
            let mut handlers = HandlerSet::default();
            handlers
                .handlers
                .insert(MessageFamily::Data, Arc::new(|_, _| Ok(json!("ok"))));
            registry.register(request, node, handlers, Some(generation))
        },
    ));
    assert_eq!(
        registry
            .dispatch(&event, "node", "g", Some("w"),)
            .unwrap(),
        DispatchResult::Accepted(json!("ok"))
    );
    assert_eq!(called.load(Ordering::SeqCst), 1);
}
#[test]
fn cancellation_discards_unaccepted_data_without_invoking_handler() {
    let registry = registry();
    let event = event();
    registry.bind_graph(event.request(), "g", None).unwrap();
    registry
        .mark_terminal_status(
            event.request(),
            omni_flow_control::protocol::TerminalStatus::Cancelled,
        )
        .unwrap();
    for _ in 0..20 {
        assert_eq!(
            registry
                .dispatch(&event, "node", "g", Some("work"),)
                .unwrap(),
            DispatchResult::DiscardedWork
        );
    }
}

#[test]
fn registration_commit_failure_retries_without_applying_business_handler() {
    let registry = registry();
    let event = event();
    registry.bind_graph(event.request(), "g", None).unwrap();
    let called = Arc::new(AtomicUsize::new(0));
    let counted = called.clone();
    let mut handlers = HandlerSet::default();
    handlers.handlers.insert(
        MessageFamily::Data,
        Arc::new(move |_, _| {
            counted.fetch_add(1, Ordering::SeqCst);
            Ok(Value::Null)
        }),
    );
    registry
        .register(event.request(), "node", handlers, None)
        .unwrap();
    let commit: OnNew = Arc::new(|| Err(Error::Runtime("map commit failed".into())));
    for _ in 0..2 {
        assert_eq!(
            registry.dispatch_new(
                &event,
                "node",
                "g",
                None,
                Some(commit.clone())
            ),
            Err(Error::Runtime("map commit failed".into()))
        );
        assert!(registry.delivery_flight_keys().is_empty());
    }
    assert_eq!(called.load(Ordering::SeqCst), 0);
    assert!(registry
        .dispatch(&event, "node", "g", None,)
        .is_ok());
    assert_eq!(called.load(Ordering::SeqCst), 1);
}
#[test]
fn registration_rollback_runs_outside_registry_lock_and_only_after_failed_owner() {
    let registry = registry();
    let event = event();
    registry.bind_graph(event.request(), "g", None).unwrap();
    let mut handlers = HandlerSet::default();
    handlers.handlers.insert(
        MessageFamily::Data,
        Arc::new(|_, _| Err(Error::Runtime("business failed".into()))),
    );
    registry
        .register(event.request(), "node", handlers, None)
        .unwrap();
    let weak = Arc::downgrade(&registry);
    let request = event.request().clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    let commit: OnNew = Arc::new(move || {
        let weak = weak.clone();
        let request = request.clone();
        let count = count.clone();
        Ok(Some(Arc::new(move || {
            weak.upgrade().unwrap().bind_graph(&request, "g", None)?;
            count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })))
    });
    assert!(registry
        .dispatch_new(&event, "node", "g", None, Some(commit))
        .is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(registry.delivery_flight_keys().is_empty());
}

#[test]
fn retired_participant_acknowledges_satisfied_fence_without_bootstrap() {
    use omni_flow_control::protocol::{WorkBatch, TerminalStatus};
    for status in [TerminalStatus::Cancelled, TerminalStatus::Failed] {
        let registry = registry();
        let request = event().request().clone();
        registry.bind_graph(&request, "g", None).unwrap();
        registry.mark_terminal_status(&request, status).unwrap();
        let lease = registry.begin_retiring(&request).unwrap();
        registry.retire_request_cas(&request, Some(&lease)).unwrap();
        registry.set_bootstrap(Arc::new(|_, _, _, _, _| panic!("terminal fence must not bootstrap")));
        let batch = WorkBatch {request, message_id: "late-fence".into(), opened: vec![],
            closed: vec![], terminal_status: Some(status), reason: "cancel raced physical close".into()};
        let fence = Event::WorkBatch(batch.clone());
        for _ in 0..2 {
            assert_eq!(registry.dispatch(&fence, "node", "g", None,).unwrap(),
                DispatchResult::Accepted(Value::Null));
        }
        assert!(registry.dispatch(&fence, "node", "wrong-graph", None,).is_err());
        let mut changed = batch.clone();changed.reason = "changed replay identity".into();
        assert!(registry.dispatch(&Event::WorkBatch(changed), "node", "g", None).is_ok());
        let mut work = batch.clone();work.message_id = "new-work".into();work.terminal_status=None;work.reason.clear();work.opened.push("unexpected".into());
        assert!(registry.dispatch(&Event::WorkBatch(work), "node", "g", None,).is_err());
        let mut conflict = batch;conflict.message_id = "conflicting-outcome".into();
        conflict.terminal_status = Some(if status == TerminalStatus::Failed {
            TerminalStatus::Cancelled
        } else {TerminalStatus::Failed});
        let result=registry.dispatch(&Event::WorkBatch(conflict), "node", "g", None,);
        assert_eq!(result.is_ok(), status==TerminalStatus::Cancelled,
            "cancellation may subsume failure, not the reverse");
    }
}


#[test]
fn local_terminal_candidates_merge_without_rewriting_accepted_terminal() {
    use omni_flow_control::protocol::TerminalStatus::{Succeeded,Failed,Cancelled};
    for candidates in [[Succeeded,Failed,Cancelled],[Succeeded,Cancelled,Failed],
        [Failed,Succeeded,Cancelled],[Failed,Cancelled,Succeeded],
        [Cancelled,Succeeded,Failed],[Cancelled,Failed,Succeeded]] {
        let registry=registry();let request=event().request().clone();
        registry.bind_graph(&request,"g",None).unwrap();
        for candidate in candidates {registry.mark_participant_status(&request,candidate).unwrap();}
        assert_eq!(registry.diagnostic_terminal_hints(),json!([[request,"CANCELLED"]]));
        assert!(registry.mark_terminal_status(&request,Failed).is_err());
        registry.mark_terminal(&request,Some(Cancelled)).unwrap();
        registry.mark_participant_status(&request,Succeeded).unwrap();
        assert!(registry.mark_terminal(&request,Some(Succeeded)).is_err());
    }
    let registry=registry();let request=event().request().clone();
    registry.bind_graph(&request,"g",None).unwrap();
    registry.mark_terminal(&request,Some(Succeeded)).unwrap();
    registry.mark_participant_status(&request,Cancelled).unwrap();
    assert!(registry.mark_terminal_status(&request,Cancelled).is_err());
}

#[test]
fn async_bootstrap_commits_ready_completion_without_an_extra_executor_turn() {
    use std::{future::Future, task::{Context, Poll}};
    let registry = registry();
    let event = event();
    registry.set_bootstrap_async(Arc::new(|registry, request, node, graph, generation| {
        Box::pin(async move {
            registry.bind_graph(&request, &graph, Some(generation))?;
            let mut handlers = HandlerSet::default();
            handlers.handlers.insert(MessageFamily::Data, Arc::new(|_, _| Ok(json!("ready"))));
            registry.register(&request, &node, handlers, Some(generation))
        })
    }));
    let mut dispatch = Box::pin(registry.dispatch_scoped_async(&event, "node", "g", Some("w"), None, 0));
    let mut cx = Context::from_waker(futures_util::task::noop_waker_ref());
    assert!(matches!(dispatch.as_mut().poll(&mut cx), Poll::Ready(Ok(DispatchResult::Accepted(v))) if v == json!("ready")));
}

#[test]
fn pending_async_bootstrap_preserves_terminal_fence_and_does_not_deliver() {
    use std::{future::Future, task::{Context, Poll}};
    let registry = registry();
    let event = event();
    let (ready, done) = omni_native_runtime::promise::promise::<()>();
    let done = Arc::new(std::sync::Mutex::new(Some(done)));
    let called = Arc::new(AtomicUsize::new(0));
    let seen = called.clone();
    registry.set_bootstrap_async(Arc::new(move |registry, request, node, graph, generation| {
        let done = done.lock().unwrap().take().unwrap();
        let seen = seen.clone();
        Box::pin(async move {
            registry.bind_graph(&request, &graph, Some(generation))?;
            let mut handlers = HandlerSet::default();
            handlers.handlers.insert(MessageFamily::Data, Arc::new(move |_, _| {
                seen.fetch_add(1, Ordering::SeqCst); Ok(json!(true))
            }));
            registry.register(&request, &node, handlers, Some(generation))?;
            done.await;
            Ok(())
        })
    }));
    let mut dispatch = Box::pin(registry.dispatch_scoped_async(&event, "node", "g", Some("w"), None, 0));
    let mut cx = Context::from_waker(futures_util::task::noop_waker_ref());
    assert!(dispatch.as_mut().poll(&mut cx).is_pending());
    registry.mark_terminal_status(event.request(), omni_flow_control::protocol::TerminalStatus::Cancelled).unwrap();
    ready.resolve(());
    assert!(matches!(dispatch.as_mut().poll(&mut cx), Poll::Ready(_)));
    assert_eq!(called.load(Ordering::SeqCst), 0);
    assert_eq!(registry.dispatch(&event, "node", "g", Some("w"),).unwrap(), DispatchResult::DiscardedWork);
}

#[test]
fn async_bootstrap_error_or_panic_rolls_back_before_retry() {
    for panic in [false, true] {
        let registry = registry();
        let event = event();
        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = attempts.clone();
        registry.set_bootstrap_async(Arc::new(move |registry, request, node, graph, generation| {
            let attempt = seen.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                registry.bind_graph(&request, &graph, Some(generation))?;
                let mut handlers = HandlerSet::default();
                handlers.handlers.insert(MessageFamily::Data, Arc::new(|_, _| Ok(json!("retry_ok"))));
                registry.register(&request, &node, handlers, Some(generation))?;
                if attempt == 0 {
                    if panic {panic!("bootstrap failed after registration");}
                    return Err(Error::Runtime("bootstrap failed after registration".into()));
                }
                Ok(())
            })
        }));
        assert!(registry.dispatch(&event, "node", "g", Some("w"),).is_err());
        assert_eq!(registry.dispatch(&event, "node", "g", Some("w"),).unwrap(), DispatchResult::Accepted(json!("retry_ok")));
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }
}

#[test]
fn retirement_wait_has_no_ingress_owner_and_cancel_wakes_same_envelope() {
    use std::{future::Future, task::{Context, Wake, Waker}};
    struct Noop;
    impl Wake for Noop { fn wake(self: Arc<Self>) {} }
    let waker = Waker::from(Arc::new(Noop));
    let mut cx = Context::from_waker(&waker);
    for terminal in [false, true] {
        let registry = registry();
        let event = event();
        registry.bind_graph(event.request(), "g", None).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let called = calls.clone();
        let mut handlers = HandlerSet::default();
        handlers.handlers.insert(MessageFamily::Data, Arc::new(move |_, _| {
            called.fetch_add(1, Ordering::SeqCst); Ok(Value::Null)
        }));
        registry.register(event.request(), "node", handlers, None).unwrap();
        let lease = registry.begin_retiring(event.request()).unwrap();
        let mut waiting = Box::pin(registry.dispatch_scoped_async(&event, "node", "g", Some("work"), None, 0));
        assert!(waiting.as_mut().poll(&mut cx).is_pending());
        assert!(Box::pin(registry.wait_ingress(event.request())).as_mut().poll(&mut cx).is_ready());
        assert!(registry.delivery_flight_keys().is_empty());
        if terminal {
            registry.mark_terminal_status(event.request(), omni_flow_control::protocol::TerminalStatus::Cancelled).unwrap();
        } else {
            assert!(registry.cancel_retiring(event.request(), &lease));
        }
        let expected = if terminal { DispatchResult::DiscardedWork } else { DispatchResult::Accepted(Value::Null) };
        assert_eq!(waiting.as_mut().poll(&mut cx), std::task::Poll::Ready(Ok(expected)));
        assert_eq!(calls.load(Ordering::SeqCst), usize::from(!terminal));
    }
}

#[test]
fn cancellation_cannot_discard_work_owned_by_an_active_delivery() {
    let registry = registry();
    let event = event();
    registry.bind_graph(event.request(), "g", None).unwrap();
    let (started, entered) = std::sync::mpsc::channel();
    let release = Arc::new(Barrier::new(2));
    let gate = release.clone();
    let mut handlers = HandlerSet::default();
    handlers.handlers.insert(MessageFamily::Data, Arc::new(move |_, _| {
        started.send(()).unwrap();
        gate.wait();
        Ok(Value::Null)
    }));
    registry.register(event.request(), "node", handlers, None).unwrap();
    let owner = registry.clone();
    let physical = event.clone();
    let first = std::thread::spawn(move || owner.dispatch(&physical, "node", "g", Some("active-work")));
    entered.recv_timeout(Duration::from_secs(2)).unwrap();
    registry.mark_terminal_status(event.request(), omni_flow_control::protocol::TerminalStatus::Cancelled).unwrap();
    let duplicate = registry.dispatch(&event, "node", "g", Some("active-work"));
    let active = registry.delivery_flight_keys().len();
    release.wait();
    assert_eq!(first.join().unwrap().unwrap(), DispatchResult::Accepted(Value::Null));
    assert!(matches!(duplicate, Err(Error::Protocol(_))), "{duplicate:?}");
    assert_eq!(active, 1);
    assert!(registry.delivery_flight_keys().is_empty());
}

#[test]
fn resource_pressure_rejects_before_custom_admission_and_copy_then_retry_recovers() {
    use std::sync::atomic::AtomicBool;
    let registry=registry();let event=event();
    registry.bind_graph(event.request(),"g",None).unwrap();
    let pressure=Arc::new(AtomicBool::new(true));let blocked=pressure.clone();
    registry.set_resource_admission(Arc::new(move |_,_,_| {
        let blocked=blocked.clone();Box::pin(async move {
            if blocked.load(Ordering::Acquire) {Err(Error::ResourceBusy("global_param_capacity_pressure".into()))} else {Ok(())}
        })
    }));
    let admitted=Arc::new(AtomicUsize::new(0));let count=admitted.clone();
    struct Permit;
    impl AdmissionPermit for Permit {fn commit(&mut self) {}}
    registry.set_admission_async(Arc::new(move |_,_,_| {
        count.fetch_add(1,Ordering::SeqCst);
        Box::pin(async {Ok(Box::new(Permit) as Box<dyn AdmissionPermit>)})
    }));
    let copied=Arc::new(AtomicUsize::new(0));let copies=copied.clone();
    let mut handlers=HandlerSet::default();
    handlers.materialize=Some(Arc::new(move |event| {copies.fetch_add(1,Ordering::SeqCst);Ok(event.clone())}));
    handlers.handlers.insert(MessageFamily::Data,Arc::new(|_,_|Ok(Value::Null)));
    registry.register(event.request(),"node",handlers,None).unwrap();
    for _ in 0..8 {
        assert!(matches!(registry.dispatch(&event,"node","g",Some("w")),Err(Error::ResourceBusy(_))));
    }
    assert_eq!(admitted.load(Ordering::SeqCst),0);assert_eq!(copied.load(Ordering::SeqCst),0);
    assert!(registry.delivery_flight_keys().is_empty());
    pressure.store(false,Ordering::Release);
    assert_eq!(registry.dispatch(&event,"node","g",Some("w")).unwrap(),DispatchResult::Accepted(Value::Null));
    assert_eq!(copied.load(Ordering::SeqCst),1);assert!(admitted.load(Ordering::SeqCst)>0);
    assert_eq!(registry.snapshot()["resource_admission_busy"],8);
    // Successful delivery checks both bootstrap admission and dispatch admission.
    assert_eq!(registry.snapshot()["resource_admission_checks"],10);
}
