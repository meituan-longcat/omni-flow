use super::super::invocation::current_forward_invocation;
use super::*;
use crate::graph::{
    compiler::compile_graph,
    model::{Dependency, Node, StructuredGraph},
};
use std::future::Future;
use std::sync::{atomic::AtomicUsize, Condvar};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

fn membership_fixture() -> DataEvent {
    let fixture: Value = serde_json::from_str(include_str!("../../../../tests/fixtures/protocol.json")).unwrap();
    let Event::DataEvent(event) = crate::protocol::codec::event_from_wire(&fixture["events"][0]).unwrap() else {panic!("data fixture")};
    event
}

#[test]
fn borrowed_memberships_preserve_validation_and_event_contents() {
    let mut event = membership_fixture();
    for value in [None, Some(json!([])), Some(json!([{"scope_id":"scope","occurrence_key":"occurrence",
        "slot_id":"slot","lease_id":"lease","sink_node":"sink","target_slice":["a","b"]}])),
        Some(Value::Null), Some(json!([{"lease_id":"missing fields"}]))] {
        event.framework_meta.clear();
        if let Some(value) = value {event.framework_meta.insert("lease_memberships".into(),value);}
        let before = event.clone();
        let old: Result<Vec<LeaseMembership>> = event.framework_meta.get("lease_memberships")
            .map(|v|serde_json::from_value(v.clone()).map_err(|e|Error::Protocol(e.to_string())))
            .unwrap_or_else(||Ok(vec![]));
        assert_eq!(data_event_memberships(&event).map_err(|e|e.to_string()),old.map_err(|e|e.to_string()));
        assert_eq!(event,before);
    }
}

#[test]
#[ignore = "isolated production lease metadata read without copying unrelated payload"]
fn borrowed_memberships_local_cost() {
    use std::hint::black_box;
    let mut event = membership_fixture();
    event.payload.insert("input_ids".into(),json!((0..65536).collect::<Vec<_>>()));
    let mut times = [Vec::new(),Vec::new()];
    for round in 0..8 {
        for mode in [round % 2,1 - round % 2] {
            let start = Instant::now();
            for _ in 0..8 {
                let value = if mode == 0 {event_memberships(&Event::DataEvent(black_box(&event).clone()))}
                    else {data_event_memberships(black_box(&event))};
                black_box(value.unwrap());
            }
            times[mode].push(start.elapsed().as_secs_f64()*1000./8.);
        }
    }
    println!("membership_read rows=65536 pairs=8 cloned_event_ms={:?} borrowed_ms={:?}",times[0],times[1]);
}

#[test]
fn typed_business_cancellation_is_not_published_as_failure() {
    for remote in [false, true] {
    let callback = Arc::new(|_: ActivationPayload, _: &ForwardInvocation,
        _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| Err(Error::Business {
            exception_type: "CancelledError".into(),
            message: "resource admission cancelled".into(), traceback: String::new(),
        }));
    let engines=if remote {
        let registry=ForwardRegistry::new();registry.register("worker.interface.double",callback).unwrap();
        distributed(graph(),registry,&["entry","worker"]).1
    } else {vec![engine(callback)]};
    let handle=engines[0].start_graph_call(key("typed-cancel","one"),"run",
        fields(json!({"input":1})),Fields::new()).unwrap();
    let results=wait(handle.drain()).unwrap();
    for engine in engines {wait(engine.close()).unwrap();}
    assert!(results.iter().filter(|result| result.kind == ResultKind::Error)
        .all(|result|result.data.get("cancelled")==Some(&json!(true))),"{results:?}");
    assert_eq!(results.last().unwrap().data.get("cancelled"),Some(&json!(true)),"remote={remote}: {results:?}");
    }
}

#[test]
fn typed_business_cancellation_keeps_physical_release_failure_visible() {
    let engine=engine(Arc::new(|_:ActivationPayload,_:&ForwardInvocation,
        _:&mut(dyn FnMut(Fields)->Result<()>+Send)|Err(Error::Business {
            exception_type:"CancelledError".into(),message:"admission cancelled".into(),traceback:String::new(),
        })));
    engine.add_native_context_initializer(Arc::new(|context| {
        context.register_async_finalizer(Box::new(||Box::pin(async {
            Err(Error::Runtime("physical release unconfirmed".into()))
        })))
    })).unwrap();
    let handle=engine.start_graph_call(key("typed-release-failure","one"),"run",
        fields(json!({"input":1})),Fields::new()).unwrap();
    let failure=wait(handle.drain()).unwrap_err();
    assert!(failure.to_string().contains("physical release unconfirmed"),"{failure}");
    let _=wait(engine.close());
}

#[test]
fn native_setup_and_memory_registration_do_not_queue_behind_control_callbacks() {
    use crate::transport::{memory::{MemoryTransport, FaultPlan}, memory_engine::MemoryEngineTransport,
        registry::HandlerRegistry};
    let plan = graph();
    let registry = ForwardRegistry::new();
    registry.register("worker.interface.double", Arc::new(
        |_: ActivationPayload, _: &ForwardInvocation, emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)|
            emit(fields(json!({"answer": 2}))))).unwrap();
    let handlers = Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
    let core = MemoryTransport::new(handlers, FaultPlan::default(), false, 16).unwrap();
    let transport = MemoryEngineTransport::new(core, "default".into(), &plan, None);
    let engine = ControlFlowEngine::new(plan, registry,
        EngineOptions { worker_count: 4, ..Default::default() }, Some(transport.clone())).unwrap();
    transport.attach(&engine);
    let held = gate();
    struct Release(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Release { fn drop(&mut self) { release(&self.0); } }
    let _release = Release(held.clone());
    let (entered, occupied) = mpsc::channel();
    for _ in 0..4 {
        let held = held.clone(); let entered = entered.clone();
        engine.inner.control_pool.submit(Box::new(move || {
            entered.send(()).unwrap(); gated(&held);
        })).unwrap();
    }
    for _ in 0..4 { occupied.recv_timeout(Duration::from_secs(1)).unwrap(); }
    let mut start = Box::pin(engine.start_graph_call_prepared_owned(
        key("native-setup", "one"), "run", vec![fields(json!({"input": 1}))], Fields::new(), true,
        ContextSetup { execution_transport: None, native_execution: None, retain_results: true, skip_async_initializer: false, callback: None }, None));
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let handle = match start.as_mut().poll(&mut Context::from_waker(&waker)) {
        Poll::Ready(result) => result.unwrap(),
        Poll::Pending => panic!("native registration waited for an occupied control worker"),
    };
    assert!(handle.context.state.lock().unwrap().retain_results);
    release(&held);
    handle.context.close_result_consumer();
    wait(handle.wait());
    wait(handle.drain()).unwrap();
    wait(engine.close()).unwrap();
}
#[test]
fn business_setup_stays_on_worker_and_preserves_finalizer() {
    use crate::transport::{memory::{MemoryTransport, FaultPlan}, memory_engine::MemoryEngineTransport,
        registry::HandlerRegistry};
    let plan = graph();
    let registry = ForwardRegistry::new();
    registry.register("worker.interface.double", Arc::new(
        |_: ActivationPayload, _: &ForwardInvocation, emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)|
            emit(fields(json!({"answer": 2}))))).unwrap();
    let handlers = Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
    let core = MemoryTransport::new(handlers, FaultPlan::default(), false, 16).unwrap();
    let transport = MemoryEngineTransport::new(core, "default".into(), &plan, None);
    let engine = ControlFlowEngine::new(plan, registry, EngineOptions::default(), Some(transport.clone())).unwrap();
    transport.attach(&engine);
    let registered = Arc::new(AtomicUsize::new(0));
    let registrations = registered.clone();
    let caller = thread::current().id();
    let finalized = Arc::new(AtomicUsize::new(0));
    let finalizer = finalized.clone();
    let callback: ContextInitializer = Arc::new(move |context| {
        assert_ne!(thread::current().id(), caller);
        assert!(thread::current().name().unwrap_or("").starts_with("control-flow-control-"));
        let registrations = registrations.clone();
        transport.set_registration_hook(Arc::new(move |registry, request, node, handlers, generation| {
            registrations.fetch_add(1, Ordering::SeqCst);
            registry.register(request, node, handlers, generation)
        }));
        assert!(context.state.lock().unwrap().retain_results);
        let finalizer = finalizer.clone();
        context.register_finalizer(Box::new(move || {
            finalizer.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }))
    });
    let handle = wait(engine.start_graph_call_with_setup_async(
        key("business-setup", "one"), "run", vec![fields(json!({"input": 1}))], Fields::new(), true,
        ContextSetup { execution_transport: None, native_execution: None, retain_results: true, skip_async_initializer: false, callback: Some(ContextInitialization::Worker(callback)) }, None)).unwrap();
    assert!(registered.load(Ordering::SeqCst) > 0, "setup-installed registration hook was skipped");
    handle.context.close_result_consumer();
    wait(handle.wait());
    wait(handle.drain()).unwrap();
    assert_eq!(finalized.load(Ordering::SeqCst), 1);
    wait(engine.close()).unwrap();
}
#[test]
fn native_setup_keeps_later_business_registration_on_its_worker() {
    use crate::transport::{memory::{MemoryTransport, FaultPlan}, memory_engine::MemoryEngineTransport,
        registry::HandlerRegistry};
    let plan = graph();
    let registry = ForwardRegistry::new();
    registry.register("worker.interface.double", Arc::new(
        |_: ActivationPayload, _: &ForwardInvocation, emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)|
            emit(fields(json!({"answer": 2}))))).unwrap();
    let handlers = Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
    let core = MemoryTransport::new(handlers, FaultPlan::default(), false, 16).unwrap();
    let transport = MemoryEngineTransport::new(core, "default".into(), &plan, None);
    let engine = ControlFlowEngine::new(plan, registry, EngineOptions::default(), Some(transport.clone())).unwrap();
    transport.attach(&engine);
    let registered = Arc::new(AtomicUsize::new(0));
    let registrations = registered.clone();
    let caller = thread::current().id();
    let finalized = Arc::new(AtomicUsize::new(0));
    let finalizer = finalized.clone();
    let callback: ContextInitializer = Arc::new(move |context| {
        assert_eq!(thread::current().id(), caller);
        let registrations = registrations.clone();
        transport.set_registration_hook(Arc::new(move |registry, request, node, handlers, generation| {
            assert_ne!(thread::current().id(), caller);
            assert!(thread::current().name().unwrap_or("").starts_with("control-flow-control-"));
            registrations.fetch_add(1, Ordering::SeqCst);
            registry.register(request, node, handlers, generation)
        }));
        assert!(context.state.lock().unwrap().retain_results);
        let finalizer = finalizer.clone();
        context.register_finalizer(Box::new(move || {
            finalizer.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }))
    });
    let handle = wait(engine.start_graph_call_prepared_owned(
        key("business-setup", "one"), "run", vec![fields(json!({"input": 1}))], Fields::new(), true,
        ContextSetup { execution_transport: None, native_execution: None, retain_results: true, skip_async_initializer: false, callback: Some(ContextInitialization::Native(callback)) }, None)).unwrap();
    assert!(registered.load(Ordering::SeqCst) > 0, "setup-installed registration hook was skipped");
    handle.context.close_result_consumer();
    wait(handle.wait());
    wait(handle.drain()).unwrap();
    assert_eq!(finalized.load(Ordering::SeqCst), 1);
    wait(engine.close()).unwrap();
}
#[test]
fn first_sink_output_does_not_queue_behind_control_callbacks() {
    let engine = engine(Arc::new(|_: ActivationPayload, _: &ForwardInvocation,
        emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| emit(fields(json!({"answer":2})))));
    let gate = gate();
    struct Release(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Release { fn drop(&mut self) { release(&self.0); } }
    let _release = Release(gate.clone());
    let (entered, occupied) = mpsc::channel();
    for _ in 0..4 {
        let held = gate.clone(); let entered = entered.clone();
        engine.inner.control_pool.submit(Box::new(move || {
            entered.send(()).unwrap(); gated(&held);
        })).unwrap();
    }
    for _ in 0..4 { occupied.recv_timeout(Duration::from_secs(1)).unwrap(); }
    let handle = engine.start_graph_call(key("sink-native", "one"), "run",
        fields(json!({"input":1})), Fields::new()).unwrap();
    let first = wait(handle.next_result(0)).unwrap().unwrap();
    assert_eq!(first.kind, ResultKind::Wait);
    assert_eq!(first.data.get("answer"),Some(&json!(2)));
    assert_eq!(wait(handle.wait()).last().unwrap().kind, ResultKind::SystemFinish);
    release(&gate);
    wait(handle.drain()).unwrap();
    wait(engine.close()).unwrap();
}
#[test]
fn replaced_initializer_and_idle_releaser_destructors_can_reenter() {
    struct OnDrop(Option<Box<dyn FnOnce() + Send + Sync>>);
    impl Drop for OnDrop {
        fn drop(&mut self) {
            (self.0.take().unwrap())();
        }
    }
    let engine = engine(Arc::new(
        |_input: ActivationPayload,
         _invocation: &ForwardInvocation,
         emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            emit(fields(json!({"answer": 2})))
        },
    ));
    let completed = Arc::new(AtomicUsize::new(0));
    let weak = engine.downgrade();
    let done = completed.clone();
    let owner = OnDrop(Some(Box::new(move || {
        let engine = weak.upgrade().unwrap();
        assert!(engine.inner.state.try_write().is_ok());
        assert!(engine.inner.context_initializer.try_lock().is_ok());
        engine
            .set_context_initializer(Arc::new(|_| Ok(())))
            .unwrap();
        done.fetch_add(1, Ordering::SeqCst);
    })));
    engine
        .set_context_initializer(Arc::new(move |_| {
            let _ = &owner;
            Ok(())
        }))
        .unwrap();
    engine
        .set_context_initializer(Arc::new(|_| Ok(())))
        .unwrap();
    let weak = engine.downgrade();
    let done = completed.clone();
    let owner = OnDrop(Some(Box::new(move || {
        let engine = weak.upgrade().unwrap();
        assert!(engine.inner.state.try_write().is_ok());
        for runtime in engine.inner.runtimes.values().flat_map(|runtime|runtime.iter()) {
            assert!(runtime.try_lock().is_ok());
        }
        engine.set_runtime_diagnostics(Arc::new(|_| {})).unwrap();
        done.fetch_add(1, Ordering::SeqCst);
    })));
    engine
        .set_runtime_diagnostics(Arc::new(move |_| {
            let _ = &owner;
        }))
        .unwrap();
    engine.set_runtime_diagnostics(Arc::new(|_| {})).unwrap();
    let done = completed.clone();
    engine
        .set_context_initializer(Arc::new(move |context| {
            let weak = Arc::downgrade(context);
            let done = done.clone();
            let owner = OnDrop(Some(Box::new(move || {
                let context = weak.upgrade().unwrap();
                assert!(context.state.try_lock().is_ok());
                context
                    .register_idle_releaser(Arc::new(|completion| {
                        completion(Ok(()));
                        Ok(())
                    }))
                    .unwrap();
                done.fetch_add(1, Ordering::SeqCst);
            })));
            context.register_idle_releaser(Arc::new(move |completion| {
                let _ = &owner;
                completion(Ok(()));
                Ok(())
            }))?;
            context.register_idle_releaser(Arc::new(|completion| {
                completion(Ok(()));
                Ok(())
            }))?;
            Ok(())
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            key("drop", "callbacks"),
            "entry.graph_call.run",
            fields(json!({"input": 1})),
            Fields::new(),
        )
        .unwrap();
    wait(handle.drain()).unwrap();
    assert_eq!(completed.load(Ordering::SeqCst), 3);
    wait(engine.close()).unwrap();
}

#[test]
fn helping_an_independent_job_preserves_its_own_deadline() {
    let pool = WorkerPool::new(1, "deadline-test").unwrap();
    let (entered, started) = mpsc::channel();
    let (resume, proceed) = mpsc::channel();
    let (parent_done, parent) = mpsc::channel();
    pool.submit(Box::new(move || {
        entered.send(()).unwrap();
        proceed.recv().unwrap();
        let worker = WorkerWait::current().unwrap();
        parent_done
            .send(worker.wait_until(Duration::from_millis(5), || false))
            .unwrap();
    }))
    .unwrap();
    started.recv_timeout(Duration::from_secs(1)).unwrap();
    let (child_done, child) = mpsc::channel();
    pool.submit(Box::new(move || {
        let worker = WorkerWait::current().unwrap();
        let child_ready = Arc::new(AtomicBool::new(false));
        let signal = child_ready.clone();
        let notify = worker.clone();
        let completion = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            signal.store(true, Ordering::Release);
            notify.notify();
        });
        let ready = worker.wait_until(Duration::from_secs(1), || {
            child_ready.load(Ordering::Acquire)
        });
        completion.join().unwrap();
        child_done.send(ready).unwrap();
    }))
    .unwrap();
    resume.send(()).unwrap();
    assert!(child.recv_timeout(Duration::from_secs(2)).unwrap());
    assert!(!parent.recv_timeout(Duration::from_secs(2)).unwrap());
}
struct ThreadWake(thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}
fn wait<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = Box::pin(future);
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Poll::Ready(result) = future.as_mut().poll(&mut context) {
            return result;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            !remaining.is_zero(),
            "native execution test future timed out"
        );
        thread::park_timeout(remaining);
    }
}
fn key(session: &str, gc: &str) -> RequestKey {
    RequestKey::new(session, gc).unwrap()
}
fn fields(value: Value) -> Fields {
    value.as_object().unwrap().clone()
}
fn graph() -> Arc<CompiledGraph> {
    let mut graph = StructuredGraph::default();
    let mut root = Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]);
    root.wait_outputs_or = vec![vec![Dependency::new(
        "worker.interface.double",
        "answer",
        "answer",
    )]];
    graph.add_graph_call(root);
    graph.add_interface(Node::interface(
        "worker",
        "double",
        vec![vec![Dependency::new(
            "entry.graph_call.run",
            "input",
            "input",
        )]],
    ));
    Arc::new(compile_graph(&graph).unwrap())
}
fn engine(forward: Arc<dyn super::super::registry::Forward>) -> ControlFlowEngine {
    let registry = ForwardRegistry::new();
    registry
        .register("worker.interface.double", forward)
        .unwrap();
    ControlFlowEngine::new(
        graph(),
        registry,
        EngineOptions {
            worker_count: 4,
            ..EngineOptions::default()
        },
        None,
    )
    .unwrap()
}
fn gate() -> Arc<(Mutex<bool>, Condvar)> {
    Arc::new((Mutex::new(false), Condvar::new()))
}
fn release(gate: &(Mutex<bool>, Condvar)) {
    let (state, ready) = gate;
    *state.lock().unwrap() = true;
    ready.notify_all();
}
fn gated(gate: &(Mutex<bool>, Condvar)) {
    let (state, ready) = gate;
    let mut state = state.lock().unwrap();
    while !*state {
        state = ready.wait(state).unwrap();
    }
}

#[test]
fn local_graph_runs_without_manufactured_protocol_events_and_drains() {
    let engine = engine(Arc::new(
        |input: ActivationPayload,
         invocation: &ForwardInvocation,
         emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            assert_eq!(
                current_forward_invocation().unwrap().activation_id,
                invocation.activation_id
            );
            emit(fields(
                json!({"answer":input.flat()["input"].as_i64().unwrap()*2}),
            ))
        },
    ));
    let handle = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":5})),
            Fields::new(),
        )
        .unwrap();
    assert!(wait(handle.wait_started()));
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].kind, ResultKind::Wait);
    assert_eq!(results[0].data["answer"], json!(10));
    assert_eq!(results[1].kind, ResultKind::SystemFinish);
    assert!(engine.context_for_request(&handle.request).is_none());
    assert!(current_forward_invocation().is_err());
    wait(engine.close()).unwrap();
}
#[test]
fn asynchronous_forwards_share_a_512_request_barrier_on_four_workers() {
    struct BarrierForward {
        started: AtomicUsize,
        waiting: Mutex<Vec<Resolver<()>>>,
    }
    impl super::super::registry::Forward for BarrierForward {
        fn nonblocking_start(&self) -> bool { true }
        fn start(
            &self,
            input: ActivationPayload,
            invocation: &ForwardInvocation,
            _emit_sync: &mut (dyn FnMut(Fields) -> Result<()> + Send),
            emit: AsyncEmit,
        ) -> Result<ForwardFuture> {
            assert!(std::thread::current().name().unwrap_or("").starts_with("bridge-future-"));
            let (release, released) = promise();
            let waiting = {
                let mut waiting = self.waiting.lock().unwrap();
                waiting.push(release);
                if self.started.fetch_add(1, Ordering::SeqCst) + 1 == 512 {
                    std::mem::take(&mut *waiting)
                } else {
                    Vec::new()
                }
            };
            for release in waiting {
                release.resolve(());
            }
            let activation = invocation.activation_id.clone();
            Ok(Box::pin(async move {
                released
                    .await
                    .ok_or_else(|| Error::Runtime("barrier owner disappeared".into()))?;
                assert_eq!(
                    current_forward_invocation().unwrap().activation_id,
                    activation
                );
                emit(fields(json!({"answer":input.flat()["input"]}))).await
            }))
        }

    }
    let forward = Arc::new(BarrierForward {
        started: AtomicUsize::new(0),
        waiting: Mutex::new(Vec::new()),
    });
    let engine = engine(forward.clone());
    let handles: Vec<_> = (0..512)
        .map(|ordinal| {
            engine
                .start_graph_call(
                    key(&format!("barrier-{ordinal}"), "run"),
                    "run",
                    fields(json!({"input":ordinal})),
                    Fields::new(),
                )
                .unwrap()
        })
        .collect();
    for (ordinal, handle) in handles.into_iter().enumerate() {
        let frames = wait(handle.drain()).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].data["answer"], json!(ordinal));
        assert!(frames.iter().all(|frame| frame.error.is_none()));
    }
    assert_eq!(forward.started.load(Ordering::SeqCst), 512);
    assert!(engine
        .context_for_request(&key("barrier-0", "run"))
        .is_none());
    wait(engine.close()).unwrap();
}
#[test]
fn evented_fanout_starts_first_attempts_in_compiled_order_and_joins_cancelled_peer() {
    struct OrderedTransport {
        origin: Mutex<Option<Weak<GraphCallContext>>>,
        attempts: Arc<Mutex<Vec<String>>>,
    }
    impl super::transport_fixture::FaultTransport for OrderedTransport {
        fn register_origin(&self, context: &Arc<GraphCallContext>, _: &str) -> Result<()> {
            *self.origin.lock().unwrap() = Some(Arc::downgrade(context));
            Ok(())
        }
        fn destination(&self, _: &RequestKey, _: &str) -> Result<String> {
            Ok("local".into())
        }
        fn deliver(&self, _: Event, _: &str, _: &str) -> Result<()> {
            panic!("evented DATA must use its future")
        }
        fn start_delivery(
            &self,
            event: Event,
            target: String,
            _: Option<String>,
            context: Arc<GraphCallContext>,
        ) -> Option<ForwardFuture> {
            if !matches!(event, Event::DataEvent(_)) {
                return None;
            }
            let attempts = self.attempts.clone();
            Some(Box::pin(async move {
                attempts.lock().unwrap().push(target.clone());
                if target == "worker.interface.first" {
                    context.cancellation.when_cancelled().await;
                    Err(Error::Settled)
                } else {
                    Err(Error::DeliveryRejected(
                        "second route rejected before admission".into(),
                    ))
                }
            }))
        }
        fn publish_result(&self, event: ResultEnvelope) -> Result<()> {
            let context = self
                .origin
                .lock()
                .unwrap()
                .as_ref()
                .and_then(Weak::upgrade)
                .unwrap();
            ControlFlowEngine {
                inner: context.engine()?,
            }
            .receive_result(event)
            .map(|_| ())
        }
        fn publish_work(&self, _: WorkBatch) -> Result<()> {
            Ok(())
        }
        fn flush(&self, _: &RequestKey) -> Result<()> {
            Ok(())
        }
        fn fence(&self, _: &RequestKey, _: TerminalStatus, _: &str) -> Result<()> {
            Ok(())
        }
        fn mark_terminal(&self, _: &RequestKey, _: TerminalStatus) -> Result<()> {
            Ok(())
        }
    }
    let mut model = StructuredGraph::default();
    model.add_graph_call(Node::graph_call(
        "entry",
        "run",
        vec![vec![Dependency::external("input")]],
    ));
    for name in ["first", "second"] {
        model.add_interface(Node::interface(
            "worker",
            name,
            vec![vec![Dependency::new(
                "entry.graph_call.run",
                "input",
                "input",
            )]],
        ));
    }
    let attempts = Arc::new(Mutex::new(Vec::new()));
    let transport = Arc::new(OrderedTransport {
        origin: Mutex::new(None),
        attempts: attempts.clone(),
    });
    let engine = ControlFlowEngine::new(
        Arc::new(compile_graph(&model).unwrap()),
        ForwardRegistry::new(),
        EngineOptions {
            worker_count: 4,
            ..Default::default()
        },
        Some(transport),
    )
    .unwrap();
    let handle = engine
        .start_graph_call(
            key("ordered-first-poll", "run"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(
        *attempts.lock().unwrap(),
        ["worker.interface.first", "worker.interface.second"]
    );
    assert_eq!(results.last().unwrap().kind, ResultKind::Error);
    assert!(handle.context.state.lock().unwrap().work.idle());
    wait(engine.close()).unwrap();
}
#[test]
fn empty_and_failed_forwards_produce_unique_correct_terminal_kind() {
    for fail in [false, true] {
        let engine = engine(Arc::new(
            move |_: ActivationPayload,
                  _: &ForwardInvocation,
                  _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                if fail {
                    Err(Error::Runtime("business failed".into()))
                } else {
                    Ok(())
                }
            },
        ));
        let handle = engine
            .start_graph_call(
                key("s", "g"),
                "run",
                fields(json!({"input":1})),
                Fields::new(),
            )
            .unwrap();
        let results = wait(handle.drain()).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].kind,
            if fail {
                ResultKind::Error
            } else {
                ResultKind::SystemFinish
            }
        );
        wait(engine.close()).unwrap();
    }
}
#[test]
fn session_fifo_does_not_block_independent_sessions() {
    let gate = gate();
    let backend_gate = gate.clone();
    let (entered, received) = mpsc::channel();
    let engine = engine(Arc::new(
        move |input: ActivationPayload,
              invocation: &ForwardInvocation,
              emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            entered.send(invocation.request.clone()).unwrap();
            if invocation.request.gc_id() == "first" {
                gated(&backend_gate);
            }
            emit(fields(json!({"answer":input.flat()["input"]})))
        },
    ));
    let first = engine
        .start_graph_call(
            key("s", "first"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    assert_eq!(
        received.recv_timeout(Duration::from_secs(1)).unwrap(),
        first.request
    );
    let second = engine
        .start_graph_call(
            key("s", "second"),
            "run",
            fields(json!({"input":2})),
            Fields::new(),
        )
        .unwrap();
    let independent = engine
        .start_graph_call(
            key("other", "third"),
            "run",
            fields(json!({"input":3})),
            Fields::new(),
        )
        .unwrap();
    assert_eq!(
        received.recv_timeout(Duration::from_secs(1)).unwrap(),
        independent.request
    );
    assert!(wait(independent.wait()).last().unwrap().kind == ResultKind::SystemFinish);
    assert!(second.results().is_empty());
    release(&gate);
    assert_eq!(
        received.recv_timeout(Duration::from_secs(1)).unwrap(),
        second.request
    );
    wait(first.drain()).unwrap();
    wait(second.drain()).unwrap();
    wait(engine.close()).unwrap();
}
#[test]
fn request_creation_is_singleflight_for_concurrent_waiters() {
    let gate = gate();
    let backend_gate = gate.clone();
    let count = Arc::new(AtomicUsize::new(0));
    let backend_count = count.clone();
    let (entered, received) = mpsc::channel();
    let engine = engine(Arc::new(
        move |_: ActivationPayload,
              _: &ForwardInvocation,
              emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            backend_count.fetch_add(1, Ordering::SeqCst);
            entered.send(()).unwrap();
            gated(&backend_gate);
            emit(fields(json!({"answer":1})))
        },
    ));
    let first = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    let joins: Vec<_> = (0..8)
        .map(|_| {
            let engine = engine.clone();
            thread::spawn(move || {
                engine
                    .start_graph_call(
                        key("s", "g"),
                        "run",
                        fields(json!({"input":999})),
                        Fields::new(),
                    )
                    .unwrap()
            })
        })
        .collect();
    for join in joins {
        let handle = join.join().unwrap();
        assert!(Arc::ptr_eq(&first.context, &handle.context));
    }
    assert_eq!(count.load(Ordering::SeqCst), 1);
    release(&gate);
    wait(first.drain()).unwrap();
    wait(engine.close()).unwrap();
}
#[test]
fn public_finish_releases_session_before_tail_finalizers() {
    let finalizer_gate = gate();
    let cleanup_gate = finalizer_gate.clone();
    let (entered, received) = mpsc::channel();
    let (forward_entered, forward_received) = mpsc::channel();
    let forward_gate = gate();
    let callback_gate = forward_gate.clone();
    let engine = engine(Arc::new(
        move |_: ActivationPayload,
              _: &ForwardInvocation,
              emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            forward_entered.send(()).unwrap();
            gated(&callback_gate);
            emit(fields(json!({"answer":1})))
        },
    ));
    let one = engine
        .start_graph_call(
            key("s", "one"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    forward_received
        .recv_timeout(Duration::from_secs(1))
        .unwrap();
    one.register_pre_finish_finalizer(move || {
        entered.send(()).unwrap();
        gated(&cleanup_gate);
        Ok(())
    })
    .unwrap();
    let two = engine
        .start_graph_call(
            key("s", "two"),
            "run",
            fields(json!({"input":2})),
            Fields::new(),
        )
        .unwrap();
    release(&forward_gate);
    assert_eq!(
        wait(one.wait()).last().unwrap().kind,
        ResultKind::SystemFinish
    );
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(
        wait(two.wait()).last().unwrap().kind,
        ResultKind::SystemFinish
    );
    release(&finalizer_gate);
    wait(one.drain()).unwrap();
    wait(two.drain()).unwrap();
    wait(engine.close()).unwrap();
}
// A failure's cleanup cancels live callbacks. Their cancellation is an
// observation, not a new client request overriding the original failure.
#[test]
fn observed_cancellation_preserves_business_failure_and_physical_drain() {
    for remote_result in [false, true] {
        let (entered, received) = mpsc::channel();
        let held = gate();
        let backend_gate = held.clone();
        let engine = engine(Arc::new(move |_: ActivationPayload,
            invocation: &ForwardInvocation,
            _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            entered.send(()).unwrap();
            gated(&backend_gate);
            assert!(invocation.cancellation.is_cancelled());
            Err(Error::Business { exception_type: "CancelledError".into(),
                message: "sibling cleanup cancelled".into(), traceback: String::new() })
        }));
        let handle = engine.start_graph_call(key("failure-cleanup", "one"), "run",
            fields(json!({"input": 1})), Fields::new()).unwrap();
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        let original = Error::Business { exception_type: "RuntimeError".into(),
            message: "original business failure".into(), traceback: "original trace".into() };
        wait(handle.context.fail_error_async(original));
        if remote_result {
            let event = handle.context.make_result_event(ResultKind::Error,
                fields(json!({"cancelled": true, "exception_type": "CancelledError",
                    "message": "remote sibling cancelled"})),
                vec!["remote-cancel-observation".into()], Some("remote sibling cancelled".into())).unwrap();
            engine.receive_result(event).unwrap();
        }
        assert!(!handle.context.state.lock().unwrap().drained);
        release(&held);
        let results = wait(handle.drain()).unwrap();
        wait(engine.close()).unwrap();
        assert_eq!(results.len(), 1, "remote_result={remote_result}");
        assert_eq!(results[0].data["exception_type"], json!("RuntimeError"));
        assert_eq!(results[0].data["message"], json!("original business failure"));
        assert_eq!(results[0].data["traceback"], json!("original trace"));
        assert_ne!(results[0].data.get("cancelled"), Some(&json!(true)));
    }
}

#[test]
fn explicit_cancel_still_overrides_recorded_business_failure() {
    let (entered, received) = mpsc::channel();
    let held = gate();
    let backend_gate = held.clone();
    let engine = engine(Arc::new(move |_: ActivationPayload, _: &ForwardInvocation,
        _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
        entered.send(()).unwrap();
        gated(&backend_gate);
        Err(Error::Runtime("late sibling failure".into()))
    }));
    let handle = engine.start_graph_call(key("explicit-cancel-after-failure", "one"), "run",
        fields(json!({"input": 1})), Fields::new()).unwrap();
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    handle.context.fail("original business failure".into());
    handle.request_cancel("explicit client stop");
    release(&held);
    let results = wait(handle.drain()).unwrap();
    wait(engine.close()).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].error.as_deref(), Some("explicit client stop"));
    assert_eq!(results[0].data["cancelled"], json!(true));
}

#[test]
fn cooperative_cancel_is_request_scoped_and_beats_failure() {
    let (entered, received) = mpsc::channel();
    let gate = gate();
    let backend_gate = gate.clone();
    let engine = engine(Arc::new(
        move |_: ActivationPayload,
              invocation: &ForwardInvocation,
              _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            entered.send(()).unwrap();
            gated(&backend_gate);
            assert!(invocation.cancellation.is_cancelled());
            Err(Error::Runtime("late failure".into()))
        },
    ));
    let handle = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    handle.request_cancel("stop");
    release(&gate);
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].kind, ResultKind::Error);
    assert_eq!(results[0].error.as_deref(), Some("stop"));
    assert_eq!(results[0].data["cancelled"], json!(true));
    wait(engine.close()).unwrap();
}

#[test]
fn streaming_handle_wakes_on_actual_yield_before_generator_finishes() {
    let gate = gate();
    let callback_gate = gate.clone();
    let (entered, received) = mpsc::channel();
    let engine = engine(Arc::new(
        move |_: ActivationPayload,
              _: &ForwardInvocation,
              emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            emit(fields(json!({"answer":1})))?;
            entered.send(()).unwrap();
            gated(&callback_gate);
            emit(fields(json!({"answer":2})))
        },
    ));
    let handle = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(
        wait(handle.next_result(0)).unwrap().unwrap().data["answer"],
        json!(1)
    );
    assert!(!handle.context.state.lock().unwrap().finished);
    release(&gate);
    let values = wait(handle.drain()).unwrap();
    assert_eq!(values.len(), 3);
    assert_eq!(wait(handle.next_result(3)), Some(None));
    wait(engine.close()).unwrap();
}
fn diamond_graph() -> Arc<CompiledGraph> {
    let mut graph = StructuredGraph::default();
    let mut source =
        Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]);
    source.wait_outputs_or = vec![vec![Dependency::new(
        "join.interface.sum",
        "answer",
        "answer",
    )]];
    graph.add_graph_call(source);
    graph.add_interface(Node::interface(
        "left",
        "value",
        vec![vec![Dependency::new(
            "entry.graph_call.run",
            "input",
            "input",
        )]],
    ));
    graph.add_interface(Node::interface(
        "right",
        "value",
        vec![vec![Dependency::new(
            "entry.graph_call.run",
            "input",
            "input",
        )]],
    ));
    graph.add_interface(Node::interface(
        "join",
        "sum",
        vec![vec![
            Dependency::new("left.interface.value", "x", "x"),
            Dependency::new("right.interface.value", "y", "y"),
        ]],
    ));
    Arc::new(compile_graph(&graph).unwrap())
}
fn diamond_registry() -> ForwardRegistry {
    let forwards = ForwardRegistry::new();
    for node in ["left.interface.value", "right.interface.value"] {
        let field = if node.starts_with("left") { "x" } else { "y" };
        forwards
            .register(
                node,
                Arc::new(
                    move |input: ActivationPayload,
                          _: &ForwardInvocation,
                          emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                        let value = input.flat()["input"].clone();
                        emit([(field.to_owned(), value)].into_iter().collect())
                    },
                ),
            )
            .unwrap();
    }
    forwards.register("join.interface.sum",Arc::new(|input:ActivationPayload,_:&ForwardInvocation,emit:&mut (dyn FnMut(Fields)->Result<()> + Send)|{let value=input.flat();emit(fields(json!({"answer":value["x"].as_i64().unwrap()+value["y"].as_i64().unwrap()})))})).unwrap();
    forwards
}
#[test]
fn compiled_peer_route_reaches_reader_while_other_route_materialization_is_blocked() {
    let engine = ControlFlowEngine::new(
        diamond_graph(),
        diamond_registry(),
        EngineOptions {
            worker_count: 4,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let slow = gate();
    let release_copy = slow.clone();
    let (left, left_started) = mpsc::channel();
    let (right, right_started) = mpsc::channel();
    engine
        .set_inbound_materializer(Arc::new(move |data, _| {
            if data.target_node == "left.interface.value" {
                left.send(()).unwrap();
                gated(&release_copy);
            }
            if data.target_node == "right.interface.value" {
                right.send(()).unwrap();
            }
            Ok(data.clone())
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            key("parallel", "g"),
            "run",
            fields(json!({"input":3})),
            Fields::new(),
        )
        .unwrap();
    let left = left_started.recv_timeout(Duration::from_secs(1));
    let right = right_started.recv_timeout(Duration::from_secs(1));
    release(&slow);
    assert!(
        left.is_ok() && right.is_ok(),
        "a physical reader prevented its compiled peer route from arriving"
    );
    let result = wait(handle.drain()).unwrap();
    assert_eq!(result[0].data["answer"], 6);
    wait(engine.close()).unwrap();
}
#[test]
fn peer_route_failure_fences_business_but_frame_waits_for_other_physical_reader() {
    let engine = ControlFlowEngine::new(
        diamond_graph(),
        diamond_registry(),
        EngineOptions {
            worker_count: 4,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let slow = gate();
    let started = gate();
    let blocked = slow.clone();
    let arrived = started.clone();
    let (failed, failure) = mpsc::channel();
    engine
        .set_inbound_materializer(Arc::new(move |data, _| {
            if data.target_node == "left.interface.value" {
                release(&arrived);
                gated(&blocked);
            }
            if data.target_node == "right.interface.value" {
                gated(&arrived);
                failed.send(()).unwrap();
                return Err(Error::Runtime("peer copy failed".into()));
            }
            Ok(data.clone())
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            key("parallel-fail", "g"),
            "run",
            fields(json!({"input":3})),
            Fields::new(),
        )
        .unwrap();
    let seen = failure.recv_timeout(Duration::from_secs(1));
    if seen.is_err() {
        release(&slow);
        release(&started);
        panic!("peer route never ran while the first physical reader was blocked");
    }
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut drained = Box::pin(handle.drain());
    assert!(drained.as_mut().poll(&mut cx).is_pending());
    assert_eq!(engine.context_count(), 1);
    release(&slow);
    let result = wait(drained).unwrap();
    assert_eq!(result.last().unwrap().kind, ResultKind::Error);
    assert_eq!(engine.context_count(), 0);
    wait(engine.close()).unwrap();
}
#[test]
fn automatic_causal_leases_close_diamond_before_prefix_activation() {
    let engine = ControlFlowEngine::new(
        diamond_graph(),
        diamond_registry(),
        EngineOptions {
            worker_count: 4,
            ..EngineOptions::default()
        },
        None,
    )
    .unwrap();
    let handle = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":7})),
            Fields::new(),
        )
        .unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results[0].data["answer"], json!(14));
    assert_eq!(results.last().unwrap().kind, ResultKind::SystemFinish);
    assert_eq!(handle.context.open_lease_count(), 0);
    wait(engine.close()).unwrap();
}

thread_local! {
    static OWNED_DELIVERY_OBSERVER: std::cell::RefCell<Option<Box<dyn FnOnce(&Arc<GraphCallContext>)>>> = Default::default();
}
pub(super) fn observe_owned_delivery(context: &Arc<GraphCallContext>) {
    let observer = OWNED_DELIVERY_OBSERVER.with(|slot| slot.borrow_mut().take());
    if let Some(observer) = observer { observer(context); }
}

#[derive(Default)]
struct Bus {
    engines: Mutex<HashMap<String, Weak<EngineInner>>>,
    fence_installed: Mutex<Option<mpsc::Sender<()>>>,
    check_owned_dispatch: AtomicBool,
}
impl Bus {
    fn engine(&self, role: &str) -> ControlFlowEngine {
        ControlFlowEngine {
            inner: self.engines.lock().unwrap()[role].upgrade().unwrap(),
        }
    }
}
struct TestTransport {
    bus: Arc<Bus>,
    role: String,
}
impl super::transport_fixture::FaultTransport for TestTransport {
    fn register_origin(&self, _: &Arc<GraphCallContext>, _: &str) -> Result<()> {
        Ok(())
    }
    fn destination(&self, _: &RequestKey, target: &str) -> Result<String> {
        Ok(target.split('.').next().unwrap().into())
    }
    fn deliver(&self, event: Event, target: &str, work_id: &str) -> Result<()> {
        let role = target.split('.').next().unwrap();
        let engine = self.bus.engine(role);
        if engine.context_for_request(event.request()).is_none() {
            engine.bootstrap_remote_handler(
                event.request().clone(),
                target,
                "default",
                Fields::new(),
            )?;
        }
        if self.bus.check_owned_dispatch.load(Ordering::Relaxed) {
            let work_id = work_id.to_owned();
            OWNED_DELIVERY_OBSERVER.with(|observer| {
                *observer.borrow_mut() = Some(Box::new(move |context| {
                    // Force the former gap: Work is registered but the
                    // business receiver has not yet started dispatch.
                    assert!(!context.state.lock().unwrap().lifecycle.activity.idle(),
                        "owned Work became flushable before its receiver started");
                    context.flush_remote_work();
                    assert!(context.state.lock().unwrap().work_inputs.contains(&work_id));
                }));
            });
        }
        engine.receive_owned(event, target, work_id)
    }
    fn publish_result(&self, event: ResultEnvelope) -> Result<()> {
        self.bus.engine("entry").receive_result(event)?;
        Ok(())
    }
    fn publish_work(&self, event: WorkBatch) -> Result<()> {
        self.bus.engine("entry").receive_work(event)
    }
    fn flush(&self, _: &RequestKey) -> Result<()> {
        Ok(())
    }
    fn fence(&self, request: &RequestKey, status: TerminalStatus, reason: &str) -> Result<()> {
        if self.role == "entry" {
            let roles: Vec<_> = self
                .bus
                .engines
                .lock()
                .unwrap()
                .keys()
                .filter(|role| role.as_str() != "entry")
                .cloned()
                .collect();
            for role in roles {
                let engine = self.bus.engine(&role);
                if let Some(context) = engine.context_for_request(request) {
                    if status == TerminalStatus::Failed {
                        context.fail(reason.into());
                    } else {
                        context.cancel(reason);
                    }
                }
            }
            if let Some(installed) = self.bus.fence_installed.lock().unwrap().as_ref() {
                installed.send(()).unwrap();
            }
        }
        Ok(())
    }
    fn mark_terminal(&self, _: &RequestKey, _: TerminalStatus) -> Result<()> {
        Ok(())
    }
    fn cleanup_request(&self, request: &RequestKey) -> Result<()> {
        let roles: Vec<_> = self
            .bus
            .engines
            .lock()
            .unwrap()
            .keys()
            .filter(|role| role.as_str() != "entry")
            .cloned()
            .collect();
        for role in roles {
            let engine = self.bus.engine(&role);
            if let Some(context) = engine.context_for_request(request) {
                context.wait_remote_idle().blocking_wait();
            }
            engine.retire_remote_graph_call(request)?;
        }
        Ok(())
    }
}
fn distributed(
    plan: Arc<CompiledGraph>,
    registry: ForwardRegistry,
    roles: &[&str],
) -> (Arc<Bus>, Vec<ControlFlowEngine>) {
    let bus = Arc::new(Bus::default());
    let engines: Vec<_> = roles
        .iter()
        .map(|role| {
            ControlFlowEngine::new(
                plan.clone(),
                registry.clone(),
                EngineOptions {
                    local_role: Some(role.to_string()),
                    worker_count: 4,
                    ..EngineOptions::default()
                },
                Some(Arc::new(TestTransport {
                    bus: bus.clone(),
                    role: role.to_string(),
                })),
            )
            .unwrap()
        })
        .collect();
    for (role, engine) in roles.iter().zip(&engines) {
        bus.engines
            .lock()
            .unwrap()
            .insert(role.to_string(), Arc::downgrade(&engine.inner));
    }
    (bus, engines)
}
#[test]
fn remote_business_metadata_survives_multiple_hops_and_false_values() {
    let mut graph = StructuredGraph::default();
    let mut root = Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]);
    root.wait_outputs_or = vec![vec![Dependency::new("second.interface.inspect", "answer", "answer")]];
    graph.add_graph_call(root);
    graph.add_interface(Node::interface("first", "inspect", vec![vec![
        Dependency::new("entry.graph_call.run", "input", "input")]]));
    graph.add_interface(Node::interface("second", "inspect", vec![vec![
        Dependency::new("first.interface.inspect", "answer", "input")]]));
    let registry = ForwardRegistry::new();
    let observed = Arc::new(Mutex::new(Vec::new()));
    for node in ["first.interface.inspect", "second.interface.inspect"] {
        let observed = observed.clone();
        registry.register(node, Arc::new(move |input: ActivationPayload, invocation: &ForwardInvocation,
            emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                observed.lock().unwrap().push(invocation.user_meta.clone());
                emit(fields(json!({"answer": input.flat()["input"]})))
            })).unwrap();
    }
    let (_, engines) = distributed(Arc::new(compile_graph(&graph).unwrap()), registry,
        &["entry", "first", "second"]);
    for (index, hold) in [true, false].into_iter().enumerate() {
        let metadata = fields(json!({"session_hold": hold, "business": {"nested": [0, false, null]},
            "empty": "", "_tl_request_trace_id": "trace"}));
        let handle = engines[0].start_graph_call(key("metadata", &format!("call-{index}")), "run",
            fields(json!({"input": 7})), metadata.clone()).unwrap();
        let results = wait(handle.drain()).unwrap();
        assert_eq!(results[0].data["answer"], json!(7));
        assert_eq!(*observed.lock().unwrap(), vec![metadata.clone(), metadata]);
        observed.lock().unwrap().clear();
    }
    for engine in engines { wait(engine.close()).unwrap(); }
}

#[test]
fn remote_ack_does_not_finish_before_destination_work_drains() {
    let (entered, received) = mpsc::channel();
    let gate = gate();
    let callback_gate = gate.clone();
    let registry = ForwardRegistry::new();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                move |input: ActivationPayload,
                      _: &ForwardInvocation,
                      emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    entered.send(()).unwrap();
                    gated(&callback_gate);
                    emit(fields(
                        json!({"answer":input.flat()["input"].as_i64().unwrap()*2}),
                    ))
                },
            ),
        )
        .unwrap();
    let (_bus, engines) = distributed(graph(), registry, &["entry", "worker"]);
    let handle = engines[0]
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":8})),
            Fields::new(),
        )
        .unwrap();
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    assert!(handle.results().is_empty());
    assert!(!handle.context.state.lock().unwrap().work.idle());
    release(&gate);
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results[0].data["answer"], json!(16));
    assert_eq!(engines[1].context_count(), 0);
    for engine in engines {
        wait(engine.close()).unwrap();
    }
}
#[test]
fn distributed_diamond_keeps_owned_work_active_before_dispatch() {
    let (bus, engines) = distributed(
        diamond_graph(), diamond_registry(), &["entry", "left", "right", "join"],
    );
    bus.check_owned_dispatch.store(true, Ordering::Relaxed);
    let handle = engines[0].start_graph_call(
        key("owned", "dispatch"), "run", fields(json!({"input": 9})), Fields::new(),
    ).unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 2, "unexpected diamond results: {results:?}");
    assert_eq!(results[0].data["answer"], json!(18));
    for engine in engines { wait(engine.close()).unwrap(); }
}

#[test]
fn distributed_diamond_preserves_child_memberships_and_result_owner() {
    let (_bus, engines) = distributed(
        diamond_graph(),
        diamond_registry(),
        &["entry", "left", "right", "join"],
    );
    let handle = engines[0]
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":9})),
            Fields::new(),
        )
        .unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 2, "unexpected diamond results: {results:?}");
    assert_eq!(results[0].sequence, 0);
    assert_eq!(results[0].data["answer"], json!(18));
    for engine in &engines {
        assert_eq!(engine.context_count(), 0);
    }
    for engine in engines {
        wait(engine.close()).unwrap();
    }
}
#[test]
fn lifecycle_progresses_while_business_worker_and_queue_are_busy() {
    let (entered, received) = mpsc::channel();
    let gate = gate();
    let callback_gate = gate.clone();
    let registry = ForwardRegistry::new();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                move |_: ActivationPayload,
                      _: &ForwardInvocation,
                      _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    entered.send(()).unwrap();
                    gated(&callback_gate);
                    Ok(())
                },
            ),
        )
        .unwrap();
    let engine = ControlFlowEngine::new(
        graph(),
        registry,
        EngineOptions {
            worker_count: 1,
            ..EngineOptions::default()
        },
        None,
    )
    .unwrap();
    let head = engine
        .start_graph_call(
            key("s", "head"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    for _ in 0..32 {
        engine.inner.pool.submit(Box::new(|| {})).unwrap();
    }
    let queued = engine
        .start_graph_call(
            key("s", "queued"),
            "run",
            fields(json!({"input":2})),
            Fields::new(),
        )
        .unwrap();
    queued.request_cancel("queued_cancel");
    assert_eq!(
        wait(queued.drain()).unwrap()[0].error.as_deref(),
        Some("queued_cancel")
    );
    assert!(!head.context.state.lock().unwrap().finished);
    release(&gate);
    wait(head.drain()).unwrap();
    wait(engine.close()).unwrap();
}
#[test]
fn graph_sink_publication_preserves_admission_fifo_with_parallel_workers() {
    let registry = ForwardRegistry::new();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                |_: ActivationPayload,
                 _: &ForwardInvocation,
                 emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    for value in 0..256 {
                        emit(fields(json!({"answer":value})))?;
                    }
                    Ok(())
                },
            ),
        )
        .unwrap();
    let engine = ControlFlowEngine::new(
        graph(),
        registry,
        EngineOptions {
            worker_count: 8,
            ..EngineOptions::default()
        },
        None,
    )
    .unwrap();
    let handle = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 257);
    for (index, frame) in results[..256].iter().enumerate() {
        assert_eq!(frame.data["answer"], json!(index));
        assert_eq!(frame.sequence, index as u64);
    }
    assert_eq!(results.last().unwrap().kind, ResultKind::SystemFinish);
    wait(engine.close()).unwrap();
}
#[test]
fn initialization_waiter_keeps_typed_capacity_error() {
    let engine = engine(Arc::new(
        |_: ActivationPayload,
         _: &ForwardInvocation,
         _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| Ok(()),
    ));
    let initializing = gate();
    let callback_gate = initializing.clone();
    let (entered, received) = mpsc::channel();
    engine
        .set_context_initializer(Arc::new(move |context| {
            entered.send(context.clone()).unwrap();
            gated(&callback_gate);
            Err(Error::ResourceBusy("initializer capacity".into()))
        }))
        .unwrap();
    let origin = engine.clone();
    let owner = thread::spawn(move || {
        origin.attach_remote_graph_call_prepared(
            key("s", "typed-initializer"),
            "run",
            Fields::new(),
            None,
            false,
        )
    });
    let context = received.recv_timeout(Duration::from_secs(1)).unwrap();
    let follower = thread::spawn(move || context.wait_initialized());
    release(&initializing);
    assert!(
        matches!(owner.join().unwrap(),Err(Error::ResourceBusy(message)) if message=="initializer capacity")
    );
    assert!(
        matches!(follower.join().unwrap(),Err(Error::ResourceBusy(message)) if message=="initializer capacity")
    );
    wait(engine.close()).unwrap();
}
#[test]
fn failed_initialization_remains_owned_until_physical_shutdown_drain() {
    for remote in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let business_calls = calls.clone();
        let engine = engine(Arc::new(
            move |_: ActivationPayload,
                  _: &ForwardInvocation,
                  _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                business_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        ));
        let finalizer_gate = gate();
        let cleanup_gate = finalizer_gate.clone();
        let (entered, received) = mpsc::channel();
        let initializing_engine = engine.downgrade();
        engine
            .set_context_initializer(Arc::new(move |context| {
                let pending = initializing_engine
                    .upgrade()
                    .unwrap()
                    .initialization_flights();
                assert_eq!(pending.as_array().unwrap().len(), 1);
                assert_eq!(pending[0]["request"], json!(context.request));
                let cleanup_gate = cleanup_gate.clone();
                let entered = entered.clone();
                context.register_finalizer(Box::new(move || {
                    entered.send(()).unwrap();
                    gated(&cleanup_gate);
                    Ok(())
                }))?;
                Err(Error::Runtime("initialization rejected".into()))
            }))
            .unwrap();
        let request = key("s", "failed");
        let outcome = if remote {
            engine
                .attach_remote_graph_call_prepared(request, "run", Fields::new(), None, false)
                .map(|_| ())
        } else {
            engine
                .start_graph_call(request, "run", fields(json!({"input":1})), Fields::new())
                .map(|_| ())
        };
        assert!(outcome
            .unwrap_err()
            .to_string()
            .contains("initialization rejected"));
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(engine.context_count(), 0);
        assert_eq!(engine.initialization_flights(), json!([]));
        assert_eq!(
            engine.snapshot()["cleanup_indexes"]["initialization_rollbacks"],
            json!(1)
        );
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut closing = Box::pin(engine.close());
        assert!(closing.as_mut().poll(&mut cx).is_pending());
        release(&finalizer_gate);
        wait(closing).unwrap();
        assert_eq!(
            engine.snapshot()["cleanup_indexes"]["initialization_rollbacks"],
            json!(0)
        );
    }
}
#[test]
fn failed_initialization_tail_does_not_discard_retried_request_runtime() {
    let cleanup_gate = gate();
    let cleanup = cleanup_gate.clone();
    let forward_gate = gate();
    let business_gate = forward_gate.clone();
    let (entered, received) = mpsc::channel();
    let engine = engine(Arc::new(
        move |_: ActivationPayload,
              _: &ForwardInvocation,
              emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            entered.send(()).unwrap();
            gated(&business_gate);
            emit(fields(json!({"answer":2})))
        },
    ));
    let initializations = AtomicUsize::new(0);
    let (failed, failed_context) = mpsc::channel();
    engine
        .set_context_initializer(Arc::new(move |context| {
            if initializations.fetch_add(1, Ordering::Relaxed) == 0 {
                let cleanup = cleanup.clone();
                context.register_finalizer(Box::new(move || {
                    gated(&cleanup);
                    Ok(())
                }))?;
                failed.send(context.clone()).unwrap();
                return Err(Error::Runtime("retry initialization".into()));
            }
            Ok(())
        }))
        .unwrap();
    let request = key("s", "retry");
    assert!(engine
        .start_graph_call(
            request.clone(),
            "run",
            fields(json!({"input":1})),
            Fields::new()
        )
        .is_err());
    let aborted = failed_context.recv_timeout(Duration::from_secs(1)).unwrap();
    let handle = engine
        .start_graph_call(request, "run", fields(json!({"input":2})), Fields::new())
        .unwrap();
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    release(&cleanup_gate);
    wait(aborted.wait_drained())
        .expect("rollback drain owner remains alive")
        .expect("successful finalizer physically drains failed initialization");
    assert_eq!(engine.context_count(), 1);
    release(&forward_gate);
    let frames = wait(handle.drain()).unwrap();
    assert_eq!(frames[0].data["answer"], json!(2));
    assert_eq!(frames.last().unwrap().kind, ResultKind::SystemFinish);
    wait(engine.close()).unwrap();
}
#[test]
fn initializer_registers_cleanup_before_fast_origin_and_remote_completion() {
    let registry = ForwardRegistry::new();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                |_: ActivationPayload,
                 _: &ForwardInvocation,
                 emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    emit(fields(json!({"answer":1})))
                },
            ),
        )
        .unwrap();
    let (_bus, engines) = distributed(graph(), registry, &["entry", "worker"]);
    let initialized = Arc::new(AtomicUsize::new(0));
    let finalized = Arc::new(AtomicUsize::new(0));
    for engine in &engines {
        let initialized = initialized.clone();
        let finalized = finalized.clone();
        engine
            .set_context_initializer(Arc::new(move |context| {
                initialized.fetch_add(1, Ordering::Relaxed);
                let finalized = finalized.clone();
                context.register_finalizer(Box::new(move || {
                    finalized.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }))
            }))
            .unwrap();
    }
    let handle = engines[0]
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    wait(handle.drain()).unwrap();
    assert_eq!(initialized.load(Ordering::Relaxed), 2);
    assert_eq!(finalized.load(Ordering::Relaxed), 2);
    for engine in engines {
        wait(engine.close()).unwrap();
    }
}
#[test]
fn origin_public_terminal_and_session_fifo_precede_idle_resource_tail() {
    let engine = engine(Arc::new(
        |_: ActivationPayload,
         _: &ForwardInvocation,
         _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| Ok(()),
    ));
    let (entered, received) = mpsc::channel();
    engine
        .set_context_initializer(Arc::new(move |context| {
            let entered = entered.clone();
            context.register_idle_releaser(Arc::new(move |completion| {
                entered.send(completion).unwrap();
                Ok(())
            }))
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let completion = received.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(
        wait(handle.wait()).last().unwrap().kind,
        ResultKind::SystemFinish
    );
    assert!(!handle.context.wait_drained().is_ready());
    let next = engine
        .start_graph_call(
            key("s", "next"),
            "run",
            fields(json!({"input":2})),
            Fields::new(),
        )
        .unwrap();
    let next_completion = received.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(
        wait(next.wait()).last().unwrap().kind,
        ResultKind::SystemFinish
    );
    assert!(!next.context.wait_drained().is_ready());
    completion(Ok(()));
    next_completion(Ok(()));
    assert_eq!(
        wait(handle.drain()).unwrap().last().unwrap().kind,
        ResultKind::SystemFinish
    );
    wait(next.drain()).unwrap();
    wait(engine.close()).unwrap();
}
#[test]
fn normal_remote_work_closes_before_mm_tail_but_retirement_waits_for_it() {
    let registry = ForwardRegistry::new();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                |_: ActivationPayload,
                 _: &ForwardInvocation,
                 emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    emit(fields(json!({"answer":1})))
                },
            ),
        )
        .unwrap();
    let (_bus, engines) = distributed(graph(), registry, &["entry", "worker"]);
    let (entered, received) = mpsc::channel();
    engines[1]
        .set_context_initializer(Arc::new(move |context| {
            let entered = entered.clone();
            context.register_idle_releaser(Arc::new(move |completion| {
                entered.send(completion).unwrap();
                Ok(())
            }))
        }))
        .unwrap();
    let handle = engines[0]
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let completion = received.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(
        wait(handle.next_result(0)).unwrap().unwrap().kind,
        ResultKind::Wait
    );
    assert_eq!(
        wait(handle.wait()).last().unwrap().kind,
        ResultKind::SystemFinish
    );
    assert!(!handle.context.wait_drained().is_ready());
    assert!(engines[1].context_for_request(&handle.request).is_some());
    completion(Ok(()));
    wait(handle.drain()).unwrap();
    for engine in engines {
        wait(engine.close()).unwrap();
    }
}
#[test]
fn remote_failure_commits_one_owner_error_and_drains_all_contexts() {
    let registry = ForwardRegistry::new();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                |_: ActivationPayload,
                 _: &ForwardInvocation,
                 _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    Err(Error::Runtime("remote boom".into()))
                },
            ),
        )
        .unwrap();
    let (_bus, engines) = distributed(graph(), registry, &["entry", "worker"]);
    let handle = engines[0]
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].kind, ResultKind::Error);
    assert!(results[0].error.as_ref().unwrap().contains("remote boom"));
    for engine in &engines {
        assert_eq!(engine.context_count(), 0);
    }
    for engine in engines {
        wait(engine.close()).unwrap();
    }
}

#[test]
fn fenced_remote_work_and_fence_ack_wait_for_mm_tail_completion() {
    let registry = ForwardRegistry::new();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let business = gate.clone();
    let (entered, started) = mpsc::channel();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                move |_: ActivationPayload,
                      _: &ForwardInvocation,
                      _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    entered.send(()).unwrap();
                    gated(&business);
                    Ok(())
                },
            ),
        )
        .unwrap();
    let (bus, engines) = distributed(graph(), registry, &["entry", "worker"]);
    let (installed, fence_installed) = mpsc::channel();
    *bus.fence_installed.lock().unwrap() = Some(installed);
    let (released, received) = mpsc::channel();
    engines[1]
        .set_context_initializer(Arc::new(move |context| {
            let released = released.clone();
            context.register_idle_releaser(Arc::new(move |completion| {
                released.send(completion).unwrap();
                Ok(())
            }))
        }))
        .unwrap();
    let handle = engines[0]
        .start_graph_call(
            key("fenced", "gc"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    started.recv_timeout(Duration::from_secs(1)).unwrap();
    engines[0].cancel_gc(&handle.request, "fenced MM tail");
    // Cancellation dispatch is asynchronous. Let the remote fence finish
    // installation before allowing the callback to complete naturally.
    fence_installed.recv_timeout(Duration::from_secs(1)).unwrap();
    release(&gate);
    let completion = received.recv_timeout(Duration::from_secs(1)).unwrap();
    let (ack, acked) = mpsc::channel();
    let remote = engines[1].clone();
    let request = handle.request.clone();
    let receiver = thread::spawn(move || {
        ack.send(remote.receive_work(WorkBatch {
            request,
            message_id: "fence-ack-mm".into(),
            opened: vec![],
            closed: vec![],
            terminal_status: Some(TerminalStatus::Cancelled),
            reason: "fenced MM tail".into(),
        }))
        .unwrap();
    });
    assert!(matches!(
        acked.recv_timeout(Duration::from_millis(20)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    assert!(!handle.context.wait_finished().is_ready());
    completion(Ok(()));
    acked.recv_timeout(Duration::from_secs(1)).unwrap().unwrap();
    receiver.join().unwrap();
    assert_eq!(
        wait(handle.drain()).unwrap().last().unwrap().data["cancelled"],
        json!(true)
    );
    for engine in engines {
        wait(engine.close()).unwrap();
    }
}

#[test]
fn one_blocked_tail_worker_does_not_delay_next_public_terminal() {
    let forwards = ForwardRegistry::new();
    forwards
        .register(
            "worker.interface.double",
            Arc::new(
                |_: ActivationPayload,
                 _: &ForwardInvocation,
                 _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| Ok(()),
            ),
        )
        .unwrap();
    let engine = ControlFlowEngine::new(
        graph(),
        forwards,
        EngineOptions {
            worker_count: 1,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let gate = gate();
    let tail = gate.clone();
    let (entered, received) = mpsc::channel();
    engine
        .set_context_initializer(Arc::new(move |context| {
            if context.request.gc_id() == "first" {
                let tail = tail.clone();
                let entered = entered.clone();
                context.register_finalizer(Box::new(move || {
                    entered.send(()).unwrap();
                    gated(&tail);
                    Ok(())
                }))?;
            } else {
                // A physical pending assertion needs actual cleanup work.
                // An empty tail may already drain before wait() resumes.
                context.register_finalizer(Box::new(|| Ok(())))?;
            }
            Ok(())
        }))
        .unwrap();
    let first = engine
        .start_graph_call(
            key("same", "first"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    assert_eq!(
        wait(first.wait()).last().unwrap().kind,
        ResultKind::SystemFinish
    );
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    let second = engine
        .start_graph_call(
            key("same", "second"),
            "run",
            fields(json!({"input":2})),
            Fields::new(),
        )
        .unwrap();
    assert_eq!(
        wait(second.wait()).last().unwrap().kind,
        ResultKind::SystemFinish
    );
    assert!(!first.context.wait_drained().is_ready());
    assert!(!second.context.wait_drained().is_ready());
    release(&gate);
    wait(first.drain()).unwrap();
    wait(second.drain()).unwrap();
    wait(engine.close()).unwrap();
}

#[test]
fn origin_idle_mm_failure_preserves_public_success_and_errors_on_drain() {
    let engine = engine(Arc::new(
        |_: ActivationPayload,
         _: &ForwardInvocation,
         _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| Ok(()),
    ));
    let (released, received) = mpsc::channel();
    engine
        .set_context_initializer(Arc::new(move |context| {
            let released = released.clone();
            context.register_idle_releaser(Arc::new(move |completion| {
                released.send(completion).unwrap();
                Ok(())
            }))
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            key("same", "first"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let completion = received.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(
        wait(handle.wait()).last().unwrap().kind,
        ResultKind::SystemFinish
    );
    completion(Err(Error::Runtime("MM tail failed".into())));
    assert!(wait(handle.drain())
        .unwrap_err()
        .to_string()
        .contains("MM tail failed"));
    assert_eq!(
        handle.results().last().unwrap().kind,
        ResultKind::SystemFinish
    );
    assert_eq!(engine.context_count(), 0);
    wait(engine.close()).unwrap();
}
#[test]
fn remote_cancel_waits_for_callback_physical_drain_and_keeps_cancel_priority() {
    let (entered, received) = mpsc::channel();
    let gate = gate();
    let callback_gate = gate.clone();
    let registry = ForwardRegistry::new();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                move |_: ActivationPayload,
                      invocation: &ForwardInvocation,
                      _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    entered.send(()).unwrap();
                    gated(&callback_gate);
                    assert!(invocation.cancellation.is_cancelled());
                    Err(Error::Runtime("late remote failure".into()))
                },
            ),
        )
        .unwrap();
    let (bus, engines) = distributed(graph(), registry, &["entry", "worker"]);
    let (installed, fence_installed) = mpsc::channel();
    *bus.fence_installed.lock().unwrap() = Some(installed);
    let handle = engines[0]
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    received.recv_timeout(Duration::from_secs(1)).unwrap();
    handle.request_cancel("cancel remote");
    assert!(handle.results().is_empty());
    assert_eq!(engines[1].context_count(), 1);
    // Cancellation dispatch is asynchronous. Let the remote fence finish
    // installation before allowing the callback to complete naturally.
    fence_installed.recv_timeout(Duration::from_secs(1)).unwrap();
    release(&gate);
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].error.as_deref(), Some("cancel remote"));
    assert_eq!(results[0].data["cancelled"], json!(true));
    for engine in engines {
        wait(engine.close()).unwrap();
    }
}
#[test]
fn settlement_first_remote_bootstrap_preserves_business_metadata_and_defaults() {
    let registry = ForwardRegistry::new();
    registry
        .register(
            "worker.interface.double",
            Arc::new(
                |_: ActivationPayload,
                 invocation: &ForwardInvocation,
                 emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    assert_eq!(
                        invocation.user_meta,
                        fields(
                            json!({"_tl_request_trace_id":"trace","_tl_request_id":"request","business":"propagated","session_hold":false})
                        )
                    );
                    emit(fields(json!({"answer":1})))
                },
            ),
        )
        .unwrap();
    let (_bus, engines) = distributed(graph(), registry, &["entry", "worker"]);
    let request = key("s", "g");
    let remote = engines[1]
        .bootstrap_remote_handler(
            request.clone(),
            "worker.interface.double",
            "default",
            fields(json!({"session_hold": false})),
        )
        .unwrap();
    assert_eq!(remote.state.lock().unwrap().user_meta, fields(json!({"session_hold": false})));
    let handle=engines[0].start_graph_call(request,"run",fields(json!({"input":1})),fields(json!({"_tl_request_trace_id":"trace","_tl_request_id":"request","business":"propagated","session_hold":true}))).unwrap();
    wait(handle.drain()).unwrap();
    assert_eq!(
        remote.state.lock().unwrap().user_meta["_tl_request_trace_id"],
        json!("trace")
    );
    for engine in engines {
        wait(engine.close()).unwrap();
    }
}
struct RejectingTransport {
    failure: Error,
    origin: Mutex<Option<Weak<GraphCallContext>>>,
}
impl super::transport_fixture::FaultTransport for RejectingTransport {
    fn register_origin(&self, context: &Arc<GraphCallContext>, _: &str) -> Result<()> {
        *self.origin.lock().unwrap() = Some(Arc::downgrade(context));
        Ok(())
    }
    fn destination(&self, _: &RequestKey, _: &str) -> Result<String> {
        Ok("worker".into())
    }
    fn deliver(&self, _: Event, _: &str, _: &str) -> Result<()> {
        Err(self.failure.clone())
    }
    fn publish_result(&self, result: ResultEnvelope) -> Result<()> {
        let context = self
            .origin
            .lock()
            .unwrap()
            .as_ref()
            .and_then(Weak::upgrade)
            .ok_or_else(|| Error::Runtime("test result owner is not registered".into()))?;
        ControlFlowEngine {
            inner: context.engine()?,
        }
        .receive_result(result)
        .map(|_| ())
    }
    fn publish_work(&self, _: WorkBatch) -> Result<()> {
        Ok(())
    }
    fn flush(&self, _: &RequestKey) -> Result<()> {
        Ok(())
    }
    fn fence(&self, _: &RequestKey, _: TerminalStatus, _: &str) -> Result<()> {
        Ok(())
    }
    fn mark_terminal(&self, _: &RequestKey, _: TerminalStatus) -> Result<()> {
        Ok(())
    }
}
#[test]
fn definite_admission_rejection_closes_outgoing_work_before_failure_terminal() {
    let engine = ControlFlowEngine::new(
        graph(),
        ForwardRegistry::new(),
        EngineOptions {
            local_role: Some("entry".into()),
            ..EngineOptions::default()
        },
        Some(Arc::new(RejectingTransport {
            failure: Error::ResourceBusy("rejected before admission".into()),
            origin: Mutex::new(None),
        })),
    )
    .unwrap();
    let handle = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].kind, ResultKind::Error);
    assert!(handle.context.state.lock().unwrap().work.idle());
    assert!(!handle.context.state.lock().unwrap().resource_uncertain);
    wait(engine.close()).unwrap();
}
#[test]
fn unknown_remote_reader_timeout_publishes_failure_and_quarantines_resource_cleanup() {
    let engine = ControlFlowEngine::new(
        graph(),
        ForwardRegistry::new(),
        EngineOptions {
            local_role: Some("entry".into()),
            ..EngineOptions::default()
        },
        Some(Arc::new(RejectingTransport {
            failure: Error::RpcTimeout("reader acknowledgement uncertain".into()),
            origin: Mutex::new(None),
        })),
    )
    .unwrap();
    let quarantined = Arc::new(AtomicUsize::new(0));
    let released = Arc::new(AtomicUsize::new(0));
    let quarantine = quarantined.clone();
    let release = released.clone();
    engine
        .set_context_initializer(Arc::new(move |context| {
            let quarantine = quarantine.clone();
            context.register_resource_uncertain(Arc::new(move |_| {
                quarantine.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }))?;
            let release = release.clone();
            context.register_idle_releaser(Arc::new(move |completion| {
                release.fetch_add(1, Ordering::Relaxed);
                completion(Ok(()));
                Ok(())
            }))
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            key("s", "g"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let results = wait(handle.wait());
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].kind, ResultKind::Error);
    assert!(wait(handle.drain())
        .unwrap_err()
        .to_string()
        .contains("remote resource drain unconfirmed"));
    assert_eq!(quarantined.load(Ordering::Relaxed), 1);
    assert_eq!(released.load(Ordering::Relaxed), 0);
    assert!(!handle.context.state.lock().unwrap().work.idle());
    assert_eq!(engine.context_count(), 0);
    wait(engine.close()).unwrap();
}
#[test]
fn inbound_materializer_owns_delivery_activity_before_copying_payload() {
    let engine = engine(Arc::new(
        |input: ActivationPayload,
         _: &ForwardInvocation,
         emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            emit(fields(
                json!({"answer":input.flat()["input"].as_i64().unwrap()*2}),
            ))
        },
    ));
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let weak = engine.downgrade();
    engine
        .set_inbound_materializer(Arc::new(move |data, _| {
            let context = weak
                .upgrade()
                .unwrap()
                .context_for_request(&data.request)
                .unwrap();
            assert!(context.state.lock().unwrap().lifecycle.activity.counts()["delivery"] >= 1);
            let mut data = data.clone();
            if data.target_node == "worker.interface.double" {
                seen.fetch_add(1, Ordering::Relaxed);
                data.payload.insert("input".into(), 21.into());
            }
            Ok(data)
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            key("s", "copy"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    assert_eq!(wait(handle.drain()).unwrap()[0].data["answer"], 42);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    wait(engine.close()).unwrap();
}
#[test]
fn inbound_materializer_failure_releases_activity_and_fails_without_forward() {
    let calls = Arc::new(AtomicUsize::new(0));
    let called = calls.clone();
    let engine = engine(Arc::new(
        move |_: ActivationPayload,
              _: &ForwardInvocation,
              _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            called.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
    ));
    engine
        .set_inbound_materializer(Arc::new(|_, _| {
            Err(Error::Runtime("MM copy failed".into()))
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            key("s", "failed-copy"),
            "run",
            fields(json!({"input":1})),
            Fields::new(),
        )
        .unwrap();
    let results = wait(handle.drain()).unwrap();
    assert_eq!(results[0].kind, ResultKind::Error);
    assert!(results[0]
        .error
        .as_ref()
        .unwrap()
        .contains("MM copy failed"));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(handle
        .context
        .state
        .lock()
        .unwrap()
        .lifecycle
        .activity
        .idle());
    assert_eq!(engine.context_count(), 0);
    wait(engine.close()).unwrap();
}

#[test]
fn owned_inbound_materializer_preserves_all_routing_identity_checks() {
    for asynchronous in [false,true] {
        for field in 0..3 {
            let calls=Arc::new(AtomicUsize::new(0));let called=calls.clone();
            let engine=engine(Arc::new(move |_:ActivationPayload,_:&ForwardInvocation,
                _:&mut(dyn FnMut(Fields)->Result<()>+Send)| {called.fetch_add(1,Ordering::Relaxed);Ok(())}));
            let change=move |mut data:DataEvent| {
                match field {
                    0=>data.request=key("another","request"),
                    1=>data.delivery_id.push_str("-changed"),
                    _=>data.target_node.push_str("-changed"),
                }
                Ok(data)
            };
            if asynchronous {
                engine.set_async_inbound_materializer(Arc::new(move |data,_,_|Box::pin(async move {change(data)}))).unwrap();
            }else{
                engine.set_inbound_materializer(Arc::new(move |data,_|change(data.clone()))).unwrap();
            }
            let handle=engine.start_graph_call(key("inbound-identity",&format!("{asynchronous}-{field}")),
                "run",fields(json!({"input":1})),Fields::new()).unwrap();
            let results=wait(handle.drain()).unwrap();
            assert!(results.iter().any(|r|r.kind==ResultKind::Error && r.error.as_ref()
                .is_some_and(|e|e.contains("inbound materializer changed delivery identity"))));
            assert_eq!(calls.load(Ordering::Relaxed),0);
            assert_eq!(engine.context_count(),0);
            wait(engine.close()).unwrap();
        }
    }
}
#[test]
fn prior_mm_release_waiter_resolves_even_while_new_delivery_activity_is_owned() {
    let engine = ControlFlowEngine::new(
        graph(),
        ForwardRegistry::new(),
        EngineOptions {
            local_role: Some("worker".into()),
            ..Default::default()
        },
        Some(Arc::new(RejectingTransport {
            failure: Error::ResourceBusy("unused test transport".into()),
            origin: Mutex::new(None),
        })),
    )
    .unwrap();
    let context = engine
        .attach_remote_graph_call(key("s", "barrier"), "run", Fields::new())
        .unwrap();
    {
        let mut state = context.state.lock().unwrap();
        state.lifecycle.activity.acquire("delivery", 1).unwrap();
        state.resource_epoch = 1;
        state.idle_attempted = Some(1);
        state.idle_releasing = true;
    }
    let first = context.wait_resource_release();
    let second = context.wait_resource_release();
    assert!(!first.is_ready() && !second.is_ready());
    context.complete_idle_release(1, Ok(()));
    assert_eq!(wait(first), Some(Ok(())));
    assert_eq!(wait(second), Some(Ok(())));
    assert!(!context.state.lock().unwrap().lifecycle.activity.idle());
    context
        .state
        .lock()
        .unwrap()
        .lifecycle
        .activity
        .release("delivery", 1)
        .unwrap();
    engine.retire_remote_graph_call(&context.request).unwrap();
    wait(engine.close()).unwrap();
}

#[test]
fn cancellation_before_transport_registration_preserves_physical_drain() {
    use crate::transport::{memory::{MemoryTransport, FaultPlan}, memory_engine::MemoryEngineTransport,
        registry::HandlerRegistry};
    let plan = graph();
    let forwards = ForwardRegistry::new();
    forwards.register("worker.interface.double", Arc::new(
        |_: ActivationPayload, _: &ForwardInvocation, emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)|
            emit(fields(json!({"answer": 2}))))).unwrap();
    let handlers = Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap());
    let core = MemoryTransport::new(handlers.clone(), FaultPlan::default(), false, 16).unwrap();
    let transport = MemoryEngineTransport::new(core, "default".into(), &plan, None);
    let engine = ControlFlowEngine::new(plan, forwards, EngineOptions::default(), Some(transport.clone())).unwrap();
    transport.attach(&engine);
    let (released, gate) = promise();
    let gate = Arc::new(Mutex::new(Some(gate)));
    let (entered, started) = mpsc::channel();
    engine.set_async_context_initializer(Arc::new(move |context| {
        let gate = gate.lock().unwrap().take().unwrap();
        let entered = entered.clone();
        Box::pin(async move {entered.send(context).unwrap(); gate.await; Ok(())})
    })).unwrap();
    let owner = engine.clone();
    let task = std::thread::spawn(move ||wait(owner.start_graph_call_prepared_owned(
        key("cancel-during-init", "one"), "run", vec![fields(json!({"input": 1}))], Fields::new(), true,
        ContextSetup { execution_transport: None, native_execution: None, retain_results: false, skip_async_initializer: false, callback: None }, None)));
    let context = started.recv_timeout(Duration::from_secs(5)).unwrap();
    context.cancel("prefill interruption before native registration");
    assert!(context.cancellation_token().is_cancelled(), "cancellation must reach the initializer immediately");
    assert!(!context.wait_drained().is_ready(), "initialization still owns its original physical work");
    released.resolve(());
    let handle = task.join().unwrap().unwrap();
    let drained = wait(handle.drain());
    let closed = wait(engine.close());
    assert!(drained.is_ok(), "accepted cancellation acquired a spurious transport error: {drained:?}");
    assert!(closed.is_ok(), "physical close failed: {closed:?}");
}

#[test]
fn independent_reducer_partition_drains_while_a_sibling_partition_is_locked() {
    let first = gate(); let second = gate();
    struct Release(Vec<Arc<(Mutex<bool>, Condvar)>>);
    impl Drop for Release { fn drop(&mut self) { for gate in &self.0 { release(gate); } } }
    let _release = Release(vec![first.clone(), second.clone()]);
    let gates = [("first",first.clone()),("second",second.clone())].into_iter().collect::<HashMap<_,_>>();
    let (entered, ready) = mpsc::channel();
    let engine = engine(Arc::new(move |input:ActivationPayload, invocation:&ForwardInvocation,
        emit:&mut(dyn FnMut(Fields)->Result<()>+Send)| {
        entered.send(invocation.request.gc_id().to_owned()).unwrap();
        gated(&gates[invocation.request.gc_id()]);
        emit(fields(json!({"answer":input.flat()["input"].as_i64().unwrap()*2})))
    }));
    let first_request=key("reducer-first","first");
    let first_partition=engine.inner.runtimes["worker.interface.double"].for_request(&first_request);
    let second_request=(0..1000).map(|i|key(&format!("reducer-second-{i}"),"second")).find(|request|
        !Arc::ptr_eq(&first_partition,&engine.inner.runtimes["worker.interface.double"].for_request(request))).expect("independent partition");
    let a = engine.start_graph_call(first_request,"run",fields(json!({"input":1})),Fields::new()).unwrap();
    let b = engine.start_graph_call(second_request,"run",fields(json!({"input":2})),Fields::new()).unwrap();
    for _ in 0..2 {ready.recv_timeout(Duration::from_secs(3)).unwrap();}
    assert_eq!(engine.snapshot()["cleanup_indexes"]["runtime_requests"],json!(2));
    let reducer = a.context.coordinators["worker.interface.double"].runtime.clone();
    let held = reducer.lock().unwrap();
    release(&second);
    let results = wait(b.drain()).unwrap();
    assert!(results.iter().any(|r|r.kind==ResultKind::Wait && r.data.get("answer")==Some(&json!(4))));
    drop(held);
    assert_eq!(engine.snapshot()["cleanup_indexes"]["runtime_requests"],json!(1));
    a.request_cancel("test cancellation after sibling drain");
    let mut drained=Box::pin(a.drain());
    let waker=Waker::from(Arc::new(ThreadWake(thread::current())));
    assert!(drained.as_mut().poll(&mut Context::from_waker(&waker)).is_pending(),"cancellation discarded the live business worker");
    release(&first); wait(drained).unwrap();
    assert_eq!(engine.snapshot()["cleanup_indexes"]["runtime_requests"],json!(0));
    wait(engine.close()).unwrap();
}

#[test]
fn unacquired_input_failure_still_joins_actual_custom_release_and_reports_cleanup_failure() {
    for failed_cleanup in [false,true] {
        let calls=Arc::new(AtomicUsize::new(0));let business=calls.clone();
        let engine=engine(Arc::new(move |_:ActivationPayload,_:&ForwardInvocation,_:&mut(dyn FnMut(Fields)->Result<()>+Send)| {
            business.fetch_add(1,Ordering::SeqCst);Ok(())
        }));
        let (entered,started)=mpsc::channel();let (release,physical)=promise();
        let physical=Arc::new(Mutex::new(Some(physical)));
        engine.set_context_initializer(Arc::new(move |context| {
            let completion=physical.lock().unwrap().take().unwrap();let entered=entered.clone();
            context.register_async_finalizer(Box::new(move ||Box::pin(async move {
                entered.send(()).unwrap();
                completion.await.ok_or_else(||Error::Runtime("custom release owner stopped".into()))?
            })))
        })).unwrap();
        engine.set_async_inbound_materializer(Arc::new(|data,_,context|Box::pin(async move {
            Err(context.reject_unacquired_input(&data.request,&data.delivery_id,&data.target_node,"native global preflight rejected".into()))
        }))).unwrap();
        let handle=engine.start_graph_call(key("preflight-finalizer",&failed_cleanup.to_string()),"run",fields(json!({"input":1})),Fields::new()).unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst),0);
        assert!(!handle.context.wait_drained().is_ready(),"no-reader proof cannot bypass custom physical release");
        release.resolve(if failed_cleanup {Err(Error::Runtime("custom release failed".into()))}else{Ok(())});
        let result=wait(handle.drain());
        if failed_cleanup {assert!(result.unwrap_err().to_string().contains("custom release failed"));}
        else {assert_eq!(result.unwrap()[0].kind,ResultKind::Error);}
        assert!(!handle.context.state.lock().unwrap().resource_uncertain);
        let _=wait(engine.close());
    }
}

#[test]
fn wait_physical_joins_original_release_and_preserves_archived_outputs_and_errors() {
    for failed_cleanup in [false, true] {
        let engine = engine(Arc::new(|_: ActivationPayload, _: &ForwardInvocation,
            emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
            for answer in 0..32 { emit(fields(json!({"answer": answer})))?; }
            Ok(())
        }));
        let (entered, started) = mpsc::channel();
        let (release, physical) = promise();
        let physical = Arc::new(Mutex::new(Some(physical)));
        engine.add_native_context_initializer(Arc::new(move |context| {
            let completion = physical.lock().unwrap().take().unwrap();
            let entered = entered.clone();
            context.register_async_finalizer(Box::new(move || Box::pin(async move {
                entered.send(()).unwrap();
                completion.await.ok_or_else(|| Error::Runtime("physical producer stopped".into()))?
            })))
        })).unwrap();
        let handle = engine.start_graph_call(key("physical-wait", &failed_cleanup.to_string()),
            "run", fields(json!({"input": 1})), Fields::new()).unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
        let mut pending = Box::pin(handle.wait_physical());
        assert!(pending.as_mut().poll(&mut Context::from_waker(&waker)).is_pending(),
            "logical finish must not bypass the actual async finalizer");
        release.resolve(if failed_cleanup {
            Err(Error::Runtime("actual physical cleanup failed".into()))
        } else { Ok(()) });
        let status = wait(pending);
        let archived = handle.results();
        assert_eq!(archived.iter().filter(|row| row.kind == ResultKind::Wait).count(), 32);
        if failed_cleanup {
            assert!(status.unwrap_err().to_string().contains("actual physical cleanup failed"));
            assert!(wait(handle.wait_physical()).unwrap_err().to_string().contains("actual physical cleanup failed"));
            assert!(wait(handle.drain()).unwrap_err().to_string().contains("actual physical cleanup failed"));
        } else {
            status.unwrap();
            wait(handle.wait_physical()).unwrap();
            assert_eq!(wait(handle.drain()).unwrap(), archived);
        }
        let _ = wait(engine.close());
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "actual engine archive cost microbenchmark; run alone with --nocapture"]
fn wait_physical_actual_engine_archive_cost() {
    fn cpu_ns() -> u64 {
        #[repr(C)]
        struct Time { sec: std::os::raw::c_long, ns: std::os::raw::c_long }
        unsafe extern "C" {
            fn clock_gettime(clock: std::os::raw::c_int, time: *mut Time) -> std::os::raw::c_int;
        }
        let mut stamp = Time { sec: 0, ns: 0 };
        assert_eq!(unsafe { clock_gettime(3, &mut stamp) }, 0);
        stamp.sec as u64 * 1_000_000_000 + stamp.ns as u64
    }
    for count in [1usize, 32, 256, 4096] {
        for payload_bytes in [0usize, 1024] {
            let payload = "x".repeat(payload_bytes);
            let engine = engine(Arc::new(move |_: ActivationPayload, _: &ForwardInvocation,
                emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                for index in 0..count { emit(fields(json!({"answer": {"index": index, "payload": payload}})))?; }
                Ok(())
            }));
            let handle = engine.start_graph_call(key("archive-cost", "one"), "run",
                fields(json!({"input": 1})), Fields::new()).unwrap();
            wait(handle.wait_physical()).unwrap();
            let archived = wait(handle.drain()).unwrap();
            assert_eq!(archived.iter().filter(|row| row.kind == ResultKind::Wait).count(), count);
            drop(archived);
            let iterations = (8192 / count).max(16);
            for round in 0..6 {
                for variant in if round % 2 == 0 { ["drain", "physical"] } else { ["physical", "drain"] } {
                    let wall = Instant::now();
                    let cpu = cpu_ns();
                    for _ in 0..iterations {
                        if variant == "drain" {
                            std::hint::black_box(wait(handle.drain()).unwrap());
                        } else {
                            std::hint::black_box(wait(handle.wait_physical()).unwrap());
                        }
                    }
                    let cpu = cpu_ns() - cpu;
                    println!("PHYSICAL_ARCHIVE_COST {}", json!({"count": count, "payload_bytes": payload_bytes,
                        "round": round, "variant": variant, "iterations": iterations,
                        "cpu_ns_per_call": cpu as f64 / iterations as f64,
                        "wall_ns_per_call": wall.elapsed().as_nanos() as f64 / iterations as f64}));
                }
            }
            assert_eq!(handle.results().iter().filter(|row| row.kind == ResultKind::Wait).count(), count);
            wait(engine.close()).unwrap();
        }
    }
}

fn projection_routes(mappings: &[&[(&str,&str)]]) -> Vec<Route> {
    let mut routes=mappings.iter().enumerate().map(|(index,fields)|Route {
        route_id:format!("route-{index}"),target_node:format!("target-{index}"),
        group_id:"g".into(),slot_id:"s".into(),lane:"lane".into(),
        mapping:fields.iter().map(|(source,target)|(source.to_string(),target.to_string())).collect(),
        required_source_fields: Vec::new(),
        move_fields:Vec::new(),
        entries: Vec::new(),
        all_identity_move: false,
        parallel_group_ids: Value::Array(Vec::new()),
        has_parallel_group_ids: false,
        delivery_suffix_zero: crate::protocol::ids::DeliverySuffix::new_zero(
            &format!("route-{index}"),
            &format!("target-{index}"),
            "g",
            "s",
        ),
    }).collect::<Vec<_>>();
    compile_route_ownership(&mut routes);routes
}
#[test]
fn compiled_projection_preserves_fanout_missing_fields_renames_and_last_storage() {
    let routes=projection_routes(&[
        &[("x","first"),("shared","copy")],
        &[("x","renamed"),("missing","absent")],
        &[("shared","last"),("y","only")],
    ]);
    let mut fields=json!({"x":[1,2,3],"shared":{"ids":[4,5]},"y":"value","unused":true})
        .as_object().unwrap().clone();
    let original=fields.clone();
    let x=fields["x"].as_array().unwrap().as_ptr();
    let shared=fields["shared"]["ids"].as_array().unwrap().as_ptr();
    let outputs=routes.iter().map(|route|route.project_owned_fields(&mut fields)).collect::<Vec<_>>();
    for (route,actual) in routes.iter().zip(&outputs) {
        let expected:Fields=route.mapping.iter().filter_map(|(source,target)|original.get(source)
            .map(|value|(target.clone(),value.clone()))).collect();
        assert_eq!(actual,&expected);
    }
    assert_ne!(outputs[0]["first"].as_array().unwrap().as_ptr(),x);
    assert_eq!(outputs[1]["renamed"].as_array().unwrap().as_ptr(),x);
    assert_ne!(outputs[0]["copy"]["ids"].as_array().unwrap().as_ptr(),shared);
    assert_eq!(outputs[2]["last"]["ids"].as_array().unwrap().as_ptr(),shared);
    assert_eq!(fields,json!({"unused":true}).as_object().unwrap().clone());
    for route in &routes {assert!(route.project_owned_fields(&mut Fields::new()).is_empty());}
}
#[test]
#[ignore="local actual compiled route field projection benchmark"]
fn compiled_projection_local_cost() {
    use std::{hint::black_box,time::Instant};
    let routes=projection_routes(&[&[("input","renamed")]]);let route=&routes[0];
    let template=json!({"input":{"ids":(0..65536).collect::<Vec<_>>(),
        "hash":(0..65536).collect::<Vec<_>>()}}).as_object().unwrap().clone();
    let mut times=[Vec::new(),Vec::new()];
    for round in 0..8 {for mode in [round%2,1-round%2] {
        let mut inputs=(0..8).map(|_|template.clone()).collect::<Vec<_>>();
        let start=Instant::now();
        let outputs=inputs.iter_mut().map(|fields| {
            if mode==0 {route.mapping.iter().filter_map(|(source,target)|fields.get(source)
                .map(|value|(target.clone(),value.clone()))).collect::<Fields>()}
            else {route.project_owned_fields(fields)}
        }).collect::<Vec<_>>();
        times[mode].push(start.elapsed().as_secs_f64()*1000./8.);
        black_box(&outputs);
    }}
    println!("compiled_projection rows=65536 pairs=8 copy_ms={:?} move_last_ms={:?}",times[0],times[1]);
}

#[test]
fn execution_contract_freeze_preserves_start_and_rejects_late_bindings() {
    let engine = ControlFlowEngine::new(graph(), ForwardRegistry::new(), EngineOptions::default(), None).unwrap();
    assert!(engine.execution_contract().require_native_framework("mutable engine", false).is_err());
    engine.set_native_context_initializer_with_contract(Arc::new(|_|Ok(())), ExecutionContract::NATIVE).unwrap();
    engine.set_async_context_initializer_with_contract(Arc::new(|_|Box::pin(async {Ok(())})), ExecutionContract::NATIVE).unwrap();
    assert_eq!(engine.seal_execution_contract(), ExecutionContract::NATIVE);
    assert!(engine.add_native_context_initializer_with_contract(Arc::new(|_|Ok(())), ExecutionContract::PYTHON_RUNTIME).is_err());
    assert!(engine.set_async_context_initializer(Arc::new(|_|Box::pin(async {Ok(())}))).is_err());
    assert!(engine.set_cancel_probe(Arc::new(|_|Ok(false))).is_err());
    assert!(engine.set_async_cancel_probe(Arc::new(|_,_|Box::pin(async {Ok(false)}))).is_err());
    assert!(engine.set_inbound_materializer(Arc::new(|event,_|Ok(event.clone()))).is_err());
    // Execution freeze does not forbid local diagnostics or capacity controls.
    engine.set_timeline_recorder(TimelineRecorder::new("contract")).unwrap();
    engine.set_max_work_items(10).unwrap();
    assert_eq!(engine.execution_contract(), ExecutionContract::NATIVE);
    wait(engine.close()).unwrap();
}

#[test]
fn initializer_executor_is_independent_of_dependency_effects() {
    for effects in [ExecutionContract::UNVERIFIED, ExecutionContract::PYTHON_RUNTIME, ExecutionContract::MODEL_COMPUTE] {
        let engine = ControlFlowEngine::new(graph(), ForwardRegistry::new(), EngineOptions::default(), None).unwrap();
        engine.set_native_context_initializer_with_contract(Arc::new(|_|Ok(())), effects).unwrap();
        assert_eq!(engine.seal_execution_contract(), effects);
        assert!(engine.execution_contract().require_native_framework("native executor", false).is_err());
        wait(engine.close()).unwrap();
    }
    let engine = ControlFlowEngine::new(graph(), ForwardRegistry::new(), EngineOptions::default(), None).unwrap();
    engine.set_native_context_initializer(Arc::new(|_|Ok(()))).unwrap();
    assert_eq!(engine.seal_execution_contract(), ExecutionContract::UNVERIFIED);
    wait(engine.close()).unwrap();
}

#[test]
fn native_request_scope_pairs_with_original_context_reservation_in_both_orders() {
    {
    let engine=engine(Arc::new(|_:ActivationPayload,_:&ForwardInvocation,emit:&mut(dyn FnMut(Fields)->Result<()>+Send)|emit(fields(json!({"answer":7})))));
    let request=key("native-entry-gate","before");
    let scope=engine.native_request_scope(&request).unwrap();
    assert!(engine.start_graph_call(request.clone(),"run",fields(json!({"input":1})),Fields::new()).is_err());
    assert!(engine.reserve_remote_context(request.clone(),"run",Fields::new(),false).is_err());
    assert!(engine.context_for_request(&request).is_none());
    drop(scope);
    let handle=engine.start_graph_call(request,"run",fields(json!({"input":1})),Fields::new()).unwrap();
    wait(handle.drain()).unwrap();
    wait(engine.close()).unwrap();

    }
    // The ordinary reservation wins first and its initializer is still running.
    // Scope validation must reject it without waiting on that user callback.
    let engine=engine(Arc::new(|_:ActivationPayload,_:&ForwardInvocation,emit:&mut(dyn FnMut(Fields)->Result<()>+Send)|emit(fields(json!({"answer":8})))));
    let (entered,ready)=mpsc::channel();let (release,pending)=mpsc::channel();let pending=Arc::new(Mutex::new(pending));
    engine.set_native_context_initializer(Arc::new(move |_| {entered.send(()).unwrap();pending.lock().unwrap().recv().unwrap();Ok(())})).unwrap();
    let request=key("native-entry-gate","ordinary-first");let owner=engine.clone();let key=request.clone();
    let started=thread::spawn(move ||owner.start_graph_call(key,"run",fields(json!({"input":1})),Fields::new()));
    ready.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(engine.native_request_scope(&request).is_err());
    assert!(!engine.inner.state.read().unwrap().native_scopes.contains_key(&request));
    release.send(()).unwrap();let handle=started.join().unwrap().unwrap();wait(handle.drain()).unwrap();
    wait(engine.close()).unwrap();
}
#[test]
fn native_execution_view_freezes_diagnostics_without_rewriting_runtime_or_source_callbacks() {
    let engine=ControlFlowEngine::new(graph(),ForwardRegistry::new(),EngineOptions::default(),None).unwrap();
    let view=engine.native_execution_snapshot().unwrap();
    assert!(engine.set_runtime_diagnostics(Arc::new(|_|{})).is_err());
    // Source executable configuration remains independent of its exported view.
    engine.set_native_context_initializer_with_contract(Arc::new(|_|Ok(())),ExecutionContract::PYTHON_RUNTIME).unwrap();
    assert_eq!(view.execution_contract(),ExecutionContract::NATIVE);
    drop(view);
    engine.set_runtime_diagnostics(Arc::new(|_|{})).unwrap();
    assert!(engine.native_execution_snapshot().is_err());
    assert_eq!(engine.inner.state.read().unwrap().native_diagnostic_borrows,0,"failed export leaked a configuration borrow");
    wait(engine.close()).unwrap();
}

#[test]
fn native_context_uses_captured_inbound_export_after_source_callback_replacement() {
    struct NativeEcho;
    impl Forward for NativeEcho {
        fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
        fn nonblocking_start(&self)->bool {true}
        fn start(&self,_:ActivationPayload,_:&ForwardInvocation,emit:&mut(dyn FnMut(Fields)->Result<()>+Send),_:super::super::registry::AsyncEmit)->Result<super::super::registry::ForwardFuture> {
            emit(fields(json!({"answer":19})))?;Ok(Box::pin(async {Ok(())}))
        }
    }
    let registry=ForwardRegistry::new();registry.register("worker.interface.double",Arc::new(NativeEcho)).unwrap();
    let engine=ControlFlowEngine::new(graph(),registry,EngineOptions::default(),None).unwrap();
    let native_calls=Arc::new(AtomicUsize::new(0));let source_calls=Arc::new(AtomicUsize::new(0));
    let source=source_calls.clone();let actual=native_calls.clone();
    engine.set_async_inbound_materializer_with_export(Arc::new(move |event,_,_| {source.fetch_add(1,Ordering::SeqCst);Box::pin(async move {Ok(event)})}),
        Arc::new(move || {let actual=actual.clone();Ok((Arc::new(move |event,_,_| {actual.fetch_add(1,Ordering::SeqCst);Box::pin(async move {Ok(event)})}),ExecutionContract::NATIVE))})).unwrap();
    let view=engine.native_execution_snapshot().unwrap();
    let source=source_calls.clone();
    engine.set_async_inbound_materializer(Arc::new(move |_,_,_| {source.fetch_add(1,Ordering::SeqCst);Box::pin(async {Err(Error::Runtime("replacement must not run".into()))})})).unwrap();
    assert!(engine.native_execution_snapshot().is_err(),"bare replacement acquired false native evidence");
    let handle=engine.start_graph_call_with_setup(key("native-input","captured"),"run",vec![fields(json!({"input":1}))],Fields::new(),true,
        ContextSetup {retain_results:false,skip_async_initializer:false,execution_transport:None,native_execution:Some(view),callback:None}).unwrap();
    let frames=wait(handle.drain()).unwrap();assert!(frames.iter().any(|frame|frame.data.get("answer")==Some(&json!(19))));
    assert!(native_calls.load(Ordering::SeqCst)>0);assert_eq!(source_calls.load(Ordering::SeqCst),0);
    wait(engine.close()).unwrap();
}


#[test]
fn close_with_joins_original_release_before_transport_and_preserves_each_failure() {
    for (release_fails, transport_fails) in [(false,false),(true,false),(false,true)] {
        let engine=engine(Arc::new(|_:ActivationPayload,_:&ForwardInvocation,
            emit:&mut(dyn FnMut(Fields)->Result<()>+Send)|emit(fields(json!({"answer":1})))));
        let (entered,started)=mpsc::channel();let (release,physical)=promise();
        let physical=Arc::new(Mutex::new(Some(physical)));
        engine.add_native_context_initializer(Arc::new(move |context| {
            let completion=physical.lock().unwrap().take().unwrap();let entered=entered.clone();
            context.register_async_finalizer(Box::new(move ||Box::pin(async move {
                entered.send(()).unwrap();
                completion.await.ok_or_else(||Error::Runtime("physical release owner stopped".into()))?
            })))
        })).unwrap();
        let handle=engine.start_graph_call(key("ordered-close",&format!("{release_fails}-{transport_fails}")),
            "run",fields(json!({"input":1})),Fields::new()).unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        let calls=Arc::new(AtomicUsize::new(0));let tail_calls=calls.clone();
        let tail:omni_native_runtime::close_service::Close=Arc::new(move || {
            let calls=tail_calls.clone();Box::pin(async move {
                calls.fetch_add(1,Ordering::SeqCst);
                if transport_fails {Err("actual transport close failed".into())}else{Ok(())}
            })
        });
        let mut closing=Box::pin(engine.close_with(tail));
        let waker=Waker::from(Arc::new(ThreadWake(thread::current())));
        assert!(closing.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
        assert_eq!(calls.load(Ordering::SeqCst),0,"transport overtook original physical release");
        release.resolve(if release_fails {Err(Error::Runtime("actual release failed".into()))}else{Ok(())});
        let result=wait(closing);
        if release_fails {
            assert!(result.unwrap_err().to_string().contains("actual release failed"));
            assert_eq!(calls.load(Ordering::SeqCst),0,"failed drain must retain callback transport");
        }else {
            assert_eq!(calls.load(Ordering::SeqCst),1);
            if transport_fails {assert!(result.unwrap_err().to_string().contains("actual transport close failed"));}
            else {result.unwrap();}
        }
        let _=wait(handle.wait_physical());
    }
}

#[test]
fn single_frame_forward_inlines_incoming_lease_seals_and_enforces_cardinality() {
    struct SingleFrameForward {
        mode: &'static str,
    }
    impl Forward for SingleFrameForward {
        fn execution_contract(&self) -> ExecutionContract {
            ExecutionContract::NATIVE
        }
        fn nonblocking_start(&self) -> bool {
            true
        }
        fn nonblocking_future(&self) -> bool {
            true
        }
        fn emits_single_frame(&self) -> bool {
            true
        }
        fn start(
            &self,
            input: ActivationPayload,
            _: &ForwardInvocation,
            _: &mut (dyn FnMut(Fields) -> Result<()> + Send),
            emit: AsyncEmit,
        ) -> Result<ForwardFuture> {
            let mode = self.mode;
            let value = input.flat().get("code").cloned().unwrap_or(json!(0));
            Ok(Box::pin(async move {
                match mode {
                    "ok" => emit(fields(json!({"decoded": value}))).await,
                    "empty" => Ok(()),
                    "double" => {
                        emit(fields(json!({"decoded": value}))).await?;
                        emit(fields(json!({"decoded": value}))).await
                    }
                    _ => Err(Error::Runtime("decoder boom".into())),
                }
            }))
        }
    }
    let mut g = StructuredGraph::default();
    let mut root = Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]);
    root.wait_outputs_or = vec![vec![
        Dependency::new("worker.interface.gen", "tok", "tok"),
        Dependency::new("decoder.interface.dec", "decoded", "decoded"),
    ]];
    g.add_graph_call(root);
    g.add_interface(Node::interface(
        "worker",
        "gen",
        vec![vec![Dependency::new("entry.graph_call.run", "input", "input")]],
    ));
    g.add_interface(Node::interface(
        "decoder",
        "dec",
        vec![vec![Dependency::new("worker.interface.gen", "code", "code")]],
    ));
    let plan = Arc::new(compile_graph(&g).unwrap());
    assert_eq!(
        plan.group_plan("entry.graph_call.run", "wait_0").unwrap().kind,
        GroupKind::PrefixJoin
    );
    for mode in ["ok", "empty", "err", "double"] {
        let registry = ForwardRegistry::new();
        registry
            .register(
                "worker.interface.gen",
                Arc::new(
                    |_: ActivationPayload,
                     _: &ForwardInvocation,
                     emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                        for i in 0..3 {
                            emit(fields(json!({"tok": i, "code": i * 10})))?;
                        }
                        Ok(())
                    },
                ),
            )
            .unwrap();
        registry
            .register(
                "decoder.interface.dec",
                Arc::new(SingleFrameForward { mode }),
            )
            .unwrap();
        let (_, engines) = distributed(plan.clone(), registry, &["entry", "worker", "decoder"]);
        let handle = engines[0]
            .start_graph_call(
                key("diamond-single", mode),
                "run",
                fields(json!({"input": 1})),
                Fields::new(),
            )
            .unwrap();
        let results = wait(handle.drain()).unwrap();
        for eng in engines {
            wait(eng.close()).unwrap();
        }
        let waits: Vec<_> = results
            .iter()
            .filter(|r| r.kind == ResultKind::Wait)
            .collect();
        match mode {
            "ok" => {
                assert_eq!(waits.len(), 3);
                assert_eq!(waits[0].data["tok"], json!(0));
                assert_eq!(waits[0].data["decoded"], json!(0));
                assert_eq!(waits[2].data["tok"], json!(2));
                assert_eq!(waits[2].data["decoded"], json!(20));
                assert_eq!(
                    results.last().unwrap().terminal_status,
                    Some(TerminalStatus::Succeeded)
                );
            }
            "empty" => {
                assert!(waits.is_empty());
                assert_eq!(
                    results.last().unwrap().terminal_status,
                    Some(TerminalStatus::Succeeded)
                );
            }
            "err" | "double" => {
                assert_eq!(
                    results.last().unwrap().kind,
                    ResultKind::Error
                );
                let err_msg = results
                    .last()
                    .unwrap()
                    .error
                    .as_deref()
                    .unwrap_or_default();
                if mode == "double" {
                    assert!(err_msg.contains("more than one frame"), "{results:?}");
                } else {
                    assert!(err_msg.contains("decoder boom"), "{results:?}");
                }
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn pd_three_role_prefill_or_decode_failure_exits_graph_call_and_drains_all_contexts() {
    for fail_role in ["prefill", "decode"] {
        let mut pd_graph = StructuredGraph::default();
        let mut root = Node::graph_call(
            "entry",
            "send_request",
            vec![vec![Dependency::external("prompt")]],
        );
        root.wait_outputs_or = vec![vec![Dependency::new("llm.interface.generate", "text", "text")]];
        pd_graph.add_graph_call(root);
        pd_graph.add_interface(Node::interface(
            "llm_prefill",
            "generate",
            vec![vec![Dependency::new("entry.graph_call.send_request", "prompt", "prompt")]],
        ));
        pd_graph.add_interface(Node::interface(
            "llm",
            "generate",
            vec![vec![
                Dependency::new("entry.graph_call.send_request", "prompt", "prompt"),
                Dependency::new("llm_prefill.interface.generate", "kv_prefix_len", "kv_prefix_len"),
            ]],
        ));
        let plan = Arc::new(compile_graph(&pd_graph).unwrap());
        let decode_entered = Arc::new(AtomicUsize::new(0));
        let decode_entered_cb = decode_entered.clone();
        let registry = ForwardRegistry::new();
        registry
            .register(
                "llm_prefill.interface.generate",
                Arc::new(
                    move |_: ActivationPayload,
                          _: &ForwardInvocation,
                          emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                        if fail_role == "prefill" {
                            return Err(Error::Runtime("prefill node failure".into()));
                        }
                        emit(fields(json!({"kv_prefix_len": 3})))
                    },
                ),
            )
            .unwrap();
        registry
            .register(
                "llm.interface.generate",
                Arc::new(
                    move |_: ActivationPayload,
                          _: &ForwardInvocation,
                          _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                        decode_entered_cb.fetch_add(1, Ordering::SeqCst);
                        Err(Error::Runtime("required PD KV prefix is unavailable: matched=0, required=3".into()))
                    },
                ),
            )
            .unwrap();
        let (_bus, engines) = distributed(plan, registry, &["entry", "llm_prefill", "llm"]);
        let handle = engines[0]
            .start_graph_call(
                key("pd-fail", fail_role),
                "send_request",
                fields(json!({"prompt": [1, 2, 3]})),
                Fields::new(),
            )
            .unwrap();
        let results = wait(handle.drain()).unwrap();
        assert_eq!(results.len(), 1, "fail_role={fail_role} results={results:?}");
        assert_eq!(results[0].kind, ResultKind::Error);
        let err_msg = results[0].error.as_deref().unwrap_or_default();
        if fail_role == "prefill" {
            assert!(err_msg.contains("prefill node failure"), "got {err_msg}");
            assert_eq!(decode_entered.load(Ordering::SeqCst), 0, "Decode must not run when Prefill fails");
        } else {
            assert!(err_msg.contains("required PD KV prefix is unavailable"), "got {err_msg}");
            assert_eq!(decode_entered.load(Ordering::SeqCst), 1);
        }
        for engine in &engines {
            assert_eq!(engine.context_count(), 0, "all PD roles must drain contexts after {fail_role} failure");
        }
        for engine in engines {
            wait(engine.close()).unwrap();
        }
    }
}

#[test]
fn direct_route_checks_only_required_source_fields_not_optional_mappings() {
    let mut routes = projection_routes(&[&[("req_src", "req_dst"), ("opt_src", "opt_dst")]]);
    routes[0].required_source_fields = vec!["req_src".into()];

    let mut with_req_only = Fields::from_iter([("req_src".to_owned(), json!(42))]);
    let projected = routes[0].project_owned_fields(&mut with_req_only);
    assert_eq!(projected.get("req_dst"), Some(&json!(42)));
    assert!(!projected.contains_key("opt_dst"));

    let mut missing_req = Fields::from_iter([("opt_src".to_owned(), json!(99))]);
    let dropped = routes[0].project_owned_fields(&mut missing_req);
    assert!(dropped.is_empty());
}
