//! Native fault injection for the old private coordinator-cleanup spies.
//! Gates and errors surround the actual reducer discard operation. They are
//! compiled only into the test binary; every lifecycle transition is real.
use super::*;
use crate::graph::{
    compiler::compile_graph,
    model::{Dependency, Node, StructuredGraph},
};
use std::sync::atomic::AtomicUsize;
use std::time::{Duration, Instant};

pub(super) type DiscardHook = Arc<dyn Fn(&str, bool) -> Result<()> + Send + Sync>;
pub(super) fn before_discard(context: &GraphCallContext, node: &str) {
    let callback = context.state.lock().unwrap().tail_discard_hook.clone();
    if let Some(callback) = callback {
        if let Err(error) = callback(node, false) {
            context
                .state
                .lock()
                .unwrap()
                .cleanup_errors
                .push(error.to_string());
        }
    }
}
pub(super) fn after_discard(context: &GraphCallContext, node: &str) -> Result<()> {
    let callback = context.state.lock().unwrap().tail_discard_hook.clone();
    callback.map_or(Ok(()), |callback| callback(node, true))
}
pub(super) fn before_heavy_drained(context: &GraphCallContext) {
    let callback = context.state.lock().unwrap().tail_heavy_hook.clone();
    if let Some(callback) = callback {
        if let Err(error) = callback() {
            context
                .state
                .lock()
                .unwrap()
                .cleanup_errors
                .push(error.to_string());
        }
    }
}
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    ready: Condvar,
}
impl Gate {
    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.ready.notify_all();
    }
    fn wait(&self) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut open = self.open.lock().unwrap();
        while !*open {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::Runtime("tail-contract gate timed out".into()));
            }
            open = self.ready.wait_timeout(open, remaining).unwrap().0;
        }
        Ok(())
    }
}
struct ReleaseOnDrop(Vec<Arc<Gate>>);
impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        for gate in &self.0 {
            gate.release();
        }
    }
}
fn wait_for_finalization_observer(flight: &FinalizationFlight) {
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut state = flight.state.lock().unwrap();
    while state.1.is_empty() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            !remaining.is_zero(),
            "physical finalization observer did not join"
        );
        state = flight.observed.wait_timeout(state, remaining).unwrap().0;
    }
}
fn plan(names: &[&str]) -> Arc<CompiledGraph> {
    let mut model = StructuredGraph::default();
    model.add_graph_call(Node::graph_call(
        "entry",
        "run",
        vec![vec![Dependency::external("request")]],
    ));
    for name in names {
        model.add_interface(Node::interface(
            "worker",
            *name,
            vec![vec![Dependency::new(
                "entry.graph_call.run",
                "request",
                "request",
            )]],
        ));
    }
    Arc::new(compile_graph(&model).unwrap())
}
struct ThreadWake(thread::Thread);
impl std::task::Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}
fn wait<F: Future>(future: F) -> F::Output {
    let waker = std::task::Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut poll = Context::from_waker(&waker);
    let mut future = Box::pin(future);
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Poll::Ready(result) = future.as_mut().poll(&mut poll) {
            return result;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "tail-contract future timed out");
        thread::park_timeout(remaining);
    }
}
struct FlushTransport {
    owner: Mutex<Option<Weak<GraphCallContext>>>,
    entered: mpsc::Sender<()>,
    release: Arc<Gate>,
}
impl super::transport_fixture::FaultTransport for FlushTransport {
    fn register_origin(&self, context: &Arc<GraphCallContext>, _: &str) -> Result<()> {
        *self.owner.lock().unwrap() = Some(Arc::downgrade(context));
        Ok(())
    }
    fn destination(&self, _: &RequestKey, _: &str) -> Result<String> {
        Ok("local".into())
    }
    fn deliver(&self, _: Event, _: &str, _: &str) -> Result<()> {
        panic!("tail fixture uses only local nodes")
    }
    fn publish_result(&self, event: ResultEnvelope) -> Result<()> {
        let context = self
            .owner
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
        self.entered.send(()).unwrap();
        self.release.wait()
    }
    fn fence(&self, _: &RequestKey, _: TerminalStatus, _: &str) -> Result<()> {
        Ok(())
    }
    fn mark_terminal(&self, _: &RequestKey, _: TerminalStatus) -> Result<()> {
        Ok(())
    }
}

#[test]
fn flush_precedes_final_but_coordinator_cleanup_is_tail_work() {
    let work = Arc::new(Gate::default());
    let flush = Arc::new(Gate::default());
    let cleanup = Arc::new(Gate::default());
    let _physical_owner = ReleaseOnDrop(vec![work.clone(), flush.clone(), cleanup.clone()]);
    let (work_entered, work_started) = mpsc::channel();
    let (flush_entered, flush_started) = mpsc::channel();
    let (cleanup_entered, cleanup_started) = mpsc::channel();
    let forwards = ForwardRegistry::new();
    let work_gate = work.clone();
    forwards
        .register(
            "worker.interface.cleanup_barriers",
            Arc::new(
                move |_: ActivationPayload,
                      _: &ForwardInvocation,
                      _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                    work_entered.send(()).unwrap();
                    work_gate.wait()
                },
            ),
        )
        .unwrap();
    let transport = Arc::new(FlushTransport {
        owner: Mutex::new(None),
        entered: flush_entered,
        release: flush.clone(),
    });
    let engine = ControlFlowEngine::new(
        plan(&["cleanup_barriers"]),
        forwards,
        EngineOptions::default(),
        Some(transport),
    )
    .unwrap();
    let cleanup_gate = cleanup.clone();
    engine
        .set_context_initializer(Arc::new(move |context| {
            let entered = cleanup_entered.clone();
            let gate = cleanup_gate.clone();
            let weak = Arc::downgrade(context);
            context.state.lock().unwrap().tail_heavy_hook = Some(Arc::new(move || {
                let context = weak.upgrade().unwrap();
                for coordinator in context.coordinators.values() {
                    assert_eq!(
                        coordinator.runtime.lock().unwrap().snapshot()["runtime_requests"],
                        0
                    );
                }
                entered.send(()).unwrap();
                gate.wait()
            }));
            Ok(())
        }))
        .unwrap();
    let request = RequestKey::new("tail-contract", "flush-before-final").unwrap();
    let handle = engine
        .start_graph_call(
            request.clone(),
            "run",
            json!({"request":1}).as_object().unwrap().clone(),
            Fields::new(),
        )
        .unwrap();
    work_started.recv_timeout(Duration::from_secs(1)).unwrap();
    work.release();
    flush_started.recv_timeout(Duration::from_secs(1)).unwrap();
    assert!(!handle
        .context
        .state
        .lock()
        .unwrap()
        .lifecycle
        .results
        .finished());
    assert!(!handle.context.wait_drained().is_ready());
    flush.release();
    cleanup_started
        .recv_timeout(Duration::from_secs(1))
        .unwrap();
    let results = wait(handle.wait());
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].kind, ResultKind::SystemFinish);
    assert_eq!(results[0].terminal_status, Some(TerminalStatus::Succeeded));
    assert!(!handle.context.state.lock().unwrap().heavy_state_drained);
    assert!(!handle.context.wait_drained().is_ready());
    cleanup.release();
    assert_eq!(wait(handle.drain()).unwrap(), results);
    let state = handle.context.state.lock().unwrap();
    assert!(state.heavy_state_drained);
    assert!(state.started_coordinators.is_empty());
    drop(state);
    assert!(engine.context_for_request(&request).is_none());
    wait(engine.close()).unwrap();
}

#[test]
fn heavy_tail_cleanup_attempts_every_active_runtime_without_rewriting_final() {
    let work = Arc::new(Gate::default());
    let _physical_owner = ReleaseOnDrop(vec![work.clone()]);
    let (entered, started) = mpsc::channel();
    let forwards = ForwardRegistry::new();
    for name in ["cleanup_left", "cleanup_right"] {
        let entered = entered.clone();
        let gate = work.clone();
        forwards
            .register(
                &format!("worker.interface.{name}"),
                Arc::new(
                    move |_: ActivationPayload,
                          _: &ForwardInvocation,
                          _: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                        entered.send(()).unwrap();
                        gate.wait()
                    },
                ),
            )
            .unwrap();
    }
    let engine = ControlFlowEngine::new(
        plan(&["cleanup_left", "cleanup_right"]),
        forwards,
        EngineOptions::default(),
        None,
    )
    .unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let attempts = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let tried = attempts.clone();
    engine
        .set_context_initializer(Arc::new(move |context| {
            let seen = seen.clone();
            let tried = tried.clone();
            let weak = Arc::downgrade(context);
            context.state.lock().unwrap().tail_discard_hook = Some(Arc::new(move |node, after| {
                if !after {
                    return Ok(());
                }
                let label = match node {
                    "worker.interface.cleanup_left" => "cleanup-left-error",
                    "worker.interface.cleanup_right" => "cleanup-right-error",
                    _ => return Ok(()),
                };
                let context = weak.upgrade().unwrap();
                assert_eq!(
                    context.coordinators[node]
                        .runtime
                        .lock()
                        .unwrap()
                        .snapshot()["runtime_requests"],
                    0
                );
                tried.fetch_add(1, Ordering::AcqRel);
                seen.lock().unwrap().push(label.to_string());
                Err(Error::Runtime(label.into()))
            }));
            Ok(())
        }))
        .unwrap();
    let request = RequestKey::new("tail-contract", "all-runtime-errors").unwrap();
    let handle = engine
        .start_graph_call(
            request.clone(),
            "run",
            json!({"request":1}).as_object().unwrap().clone(),
            Fields::new(),
        )
        .unwrap();
    for _ in 0..2 {
        started.recv_timeout(Duration::from_secs(1)).unwrap();
    }
    work.release();
    let frozen = wait(handle.wait());
    assert_eq!(frozen.len(), 1);
    assert_eq!(frozen[0].kind, ResultKind::SystemFinish);
    assert_eq!(frozen[0].terminal_status, Some(TerminalStatus::Succeeded));
    let error = wait(handle.drain()).unwrap_err().to_string();
    assert!(error.contains("cleanup-left-error"));
    assert!(error.contains("cleanup-right-error"));
    assert_eq!(attempts.load(Ordering::Acquire), 2);
    assert_eq!(
        *calls.lock().unwrap(),
        ["cleanup-left-error", "cleanup-right-error"]
    );
    let state = handle.context.state.lock().unwrap();
    assert!(state.heavy_state_drained);
    assert!(state.started_coordinators.is_empty());
    assert_eq!(state.lifecycle.results.results(), frozen);
    drop(state);
    assert!(engine.context_for_request(&request).is_none());
    wait(engine.close()).unwrap();
}

#[test]
fn control_only_remote_fence_waits_for_first_physical_resource_release() {
    struct ControlTransport;
    impl super::transport_fixture::FaultTransport for ControlTransport {
        fn register_origin(&self, _: &Arc<GraphCallContext>, _: &str) -> Result<()> {
            Ok(())
        }
        fn destination(&self, _: &RequestKey, _: &str) -> Result<String> {
            Ok("owner".into())
        }
        fn deliver(&self, _: Event, _: &str, _: &str) -> Result<()> {
            Ok(())
        }
        fn publish_result(&self, _: ResultEnvelope) -> Result<()> {
            Ok(())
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
    struct ReleaseOnExit(Arc<Mutex<Option<IdleCompletion>>>);
    impl Drop for ReleaseOnExit {
        fn drop(&mut self) {
            let complete = self.0.lock().unwrap().take();
            if let Some(complete) = complete {
                complete(Ok(()));
            }
        }
    }
    let engine = ControlFlowEngine::new(
        plan(&["control_only"]),
        ForwardRegistry::new(),
        EngineOptions {
            local_role: Some("worker".into()),
            ..Default::default()
        },
        Some(Arc::new(ControlTransport)),
    )
    .unwrap();
    let request = RequestKey::new("control-fence", "rejected-data").unwrap();
    let context = engine
        .bootstrap_remote_handler(
            request.clone(),
            "worker.interface.control_only",
            "default",
            Fields::new(),
        )
        .unwrap();
    assert_eq!(context.state.lock().unwrap().resource_epoch, 0);
    assert!(context.state.lock().unwrap().work_inputs.is_empty());
    assert!(context.state.lock().unwrap().work_outputs.is_empty());
    for coordinator in context.coordinators.values() {
        assert_eq!(
            coordinator.runtime.lock().unwrap().snapshot()["runtime_requests"],
            0
        );
    }
    let pending = Arc::new(Mutex::new(None));
    let _release_on_exit = ReleaseOnExit(pending.clone());
    let (entered, started) = mpsc::channel();
    let slot = pending.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    context
        .register_idle_releaser(Arc::new(move |complete| {
            counted.fetch_add(1, Ordering::AcqRel);
            *slot.lock().unwrap() = Some(complete);
            entered.send(()).unwrap();
            Ok(())
        }))
        .unwrap();
    let fence = WorkBatch {
        request: request.clone(),
        message_id: "control-only-fence".into(),
        opened: vec![],
        closed: vec![],
        terminal_status: Some(TerminalStatus::Cancelled),
        reason: "capacity waiter cancelled".into(),
    };
    let (acknowledge, ack) = promise();
    let observer = engine.clone();
    crate::support::task::Task::spawn_background(async move {
        acknowledge.resolve(observer.receive_work_async(fence).await);
    });
    started.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert!(
        !ack.is_ready(),
        "CONTROL fence cannot ACK before the first MM release physically completes"
    );
    assert!(context.state.lock().unwrap().idle_releasing);
    let complete = pending.lock().unwrap().take().unwrap();
    complete(Ok(()));
    assert_eq!(wait(ack), Some(Ok(())));
    assert!(!context.state.lock().unwrap().idle_releasing);
    assert_eq!(calls.load(Ordering::Acquire), 1);
    wait(engine.close()).unwrap();
}

struct RetirementTransport {
    flushed: Option<mpsc::Sender<()>>,
}
impl super::transport_fixture::FaultTransport for RetirementTransport {
    fn register_origin(&self, _: &Arc<GraphCallContext>, _: &str) -> Result<()> {
        Ok(())
    }
    fn destination(&self, _: &RequestKey, _: &str) -> Result<String> {
        Ok("owner".into())
    }
    fn deliver(&self, _: Event, _: &str, _: &str) -> Result<()> {
        Ok(())
    }
    fn publish_result(&self, _: ResultEnvelope) -> Result<()> {
        Ok(())
    }
    fn publish_work(&self, _: WorkBatch) -> Result<()> {
        Ok(())
    }
    fn flush(&self, _: &RequestKey) -> Result<()> {
        if let Some(started) = &self.flushed {
            let _ = started.send(());
        }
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
fn engine_close_joins_concurrent_remote_retirement_until_role_finalizer_completes() {
    let admission = Arc::new(crate::roles::service::RoleAdmission::new(2, 4, true));
    let released = Arc::new(Gate::default());
    let _release = ReleaseOnDrop(vec![released.clone()]);
    let (entered, started) = mpsc::channel();
    let (flushed, flush_started) = mpsc::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let engine = ControlFlowEngine::new(
        plan(&["physical_tail"]),
        ForwardRegistry::new(),
        EngineOptions {
            local_role: Some("worker".into()),
            ..Default::default()
        },
        Some(Arc::new(RetirementTransport {
            flushed: Some(flushed),
        })),
    )
    .unwrap();
    let (role, gate, count) = (admission.clone(), released.clone(), calls.clone());
    engine
        .set_context_initializer(Arc::new(move |context| {
            let grant = role.try_admit(&context.request, "default")?;
            role.commit_context(&context.request, grant.generation)?;
            let (role, gate, started, count, request) = (
                role.clone(),
                gate.clone(),
                entered.clone(),
                count.clone(),
                context.request.clone(),
            );
            context.register_finalizer(Box::new(move || {
                count.fetch_add(1, Ordering::SeqCst);
                started.send(()).unwrap();
                gate.wait()?;
                assert!(role.release(&request, grant.generation));
                Ok(())
            }))
        }))
        .unwrap();
    let request = RequestKey::new("physical-retirement", "same-context").unwrap();
    let context = engine
        .attach_remote_graph_call(request.clone(), "run", Fields::new())
        .unwrap();
    let first_engine = engine.clone();
    let first_request = request.clone();
    let first = thread::spawn(move || first_engine.retire_remote_graph_call(&first_request));
    started.recv_timeout(Duration::from_secs(1)).unwrap();
    let mut observer = Box::pin(engine.retire_remote_context_async(context.clone()));
    let waker = std::task::Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut cx = Context::from_waker(&waker);
    assert!(observer.as_mut().poll(&mut cx).is_pending());
    let (finished, closed) = promise();
    let closing = engine.clone();
    crate::support::task::Task::spawn_background(async move {
        finished.resolve(closing.close().await);
    });
    flush_started.recv_timeout(Duration::from_secs(1)).unwrap();
    assert!(
        !closed.is_ready(),
        "shutdown must join the other physical retirement owner"
    );
    assert!(engine.context_for_request(&request).is_some());
    assert!(!context.state.lock().unwrap().drained);
    assert_eq!(admission.retained_count(), 1);
    assert_eq!(admission.active_request_count(), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    released.release();
    first.join().unwrap().unwrap();
    wait(observer).unwrap();
    assert_eq!(wait(closed), Some(Ok(())));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(admission.retained_count(), 0);
    admission.mark_stopped().unwrap();
    assert_eq!(engine.snapshot()["contexts"], 0);
}

#[test]
fn finish_tail_and_another_finalizer_observer_share_actual_callback_completion() {
    let release = Arc::new(Gate::default());
    let _release = ReleaseOnDrop(vec![release.clone()]);
    let (entered, started) = mpsc::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let engine = ControlFlowEngine::new(
        plan(&[]),
        ForwardRegistry::new(),
        EngineOptions::default(),
        None,
    )
    .unwrap();
    let (gate, count) = (release.clone(), calls.clone());
    engine
        .set_context_initializer(Arc::new(move |context| {
            let (gate, entered, count) = (gate.clone(), entered.clone(), count.clone());
            context.register_finalizer(Box::new(move || {
                count.fetch_add(1, Ordering::SeqCst);
                entered.send(()).unwrap();
                gate.wait()?;
                Err(Error::Runtime("physical finalizer failure".into()))
            }))
        }))
        .unwrap();
    let handle = engine
        .start_graph_call(
            RequestKey::new("physical-retirement", "origin-tail").unwrap(),
            "run",
            json!({"request":1}).as_object().unwrap().clone(),
            Fields::new(),
        )
        .unwrap();
    started.recv_timeout(Duration::from_secs(1)).unwrap();
    let frozen = wait(handle.wait());
    assert_eq!(
        frozen.last().unwrap().terminal_status,
        Some(TerminalStatus::Succeeded)
    );
    let context = handle.context.clone();
    let flight = context
        .state
        .lock()
        .unwrap()
        .finalizer_flight
        .clone()
        .unwrap();
    let duplicate = thread::spawn(move || context.run_tail_finalizers());
    wait_for_finalization_observer(&flight);
    assert!(!duplicate.is_finished());
    assert!(!handle.context.wait_drained().is_ready());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    release.release();
    duplicate.join().unwrap();
    let error = wait(handle.drain()).unwrap_err();
    assert!(error.to_string().contains("physical finalizer failure"));
    assert_eq!(handle.context.results(), frozen);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    wait(engine.close()).unwrap();
}

#[test]
fn engine_close_waits_for_initialization_to_register_its_real_role_cleanup() {
    let admission = Arc::new(crate::roles::service::RoleAdmission::new(2, 4, true));
    let initialized = Arc::new(Gate::default());
    let finalized = Arc::new(Gate::default());
    let _release = ReleaseOnDrop(vec![initialized.clone(), finalized.clone()]);
    let (entered, started) = mpsc::channel();
    let (finishing, finalizer_started) = mpsc::channel();
    let engine = ControlFlowEngine::new(
        plan(&["initializing_tail"]),
        ForwardRegistry::new(),
        EngineOptions {
            local_role: Some("worker".into()),
            ..Default::default()
        },
        Some(Arc::new(RetirementTransport { flushed: None })),
    )
    .unwrap();
    let (role, init_gate, final_gate) = (admission.clone(), initialized.clone(), finalized.clone());
    engine
        .set_context_initializer(Arc::new(move |context| {
            let grant = role.try_admit(&context.request, "default")?;
            role.commit_context(&context.request, grant.generation)?;
            entered.send(context.clone()).unwrap();
            init_gate.wait()?;
            let (role, gate, finishing, request) = (
                role.clone(),
                final_gate.clone(),
                finishing.clone(),
                context.request.clone(),
            );
            context.register_finalizer(Box::new(move || {
                finishing.send(()).unwrap();
                gate.wait()?;
                assert!(role.release(&request, grant.generation));
                Ok(())
            }))
        }))
        .unwrap();
    let constructing = engine.clone();
    let request = RequestKey::new("physical-retirement", "initializing").unwrap();
    let initializer =
        thread::spawn(move || constructing.attach_remote_graph_call(request, "run", Fields::new()));
    let context = started.recv_timeout(Duration::from_secs(1)).unwrap();
    let (finished, closed) = promise();
    let closing = engine.clone();
    crate::support::task::Task::spawn_background(async move {
        finished.resolve(closing.close().await);
    });
    {
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut state = context.initialization.0.lock().unwrap();
        while state.waiters.is_empty() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "shutdown did not join initializing owner"
            );
            state = context
                .initialization
                .1
                .wait_timeout(state, remaining)
                .unwrap()
                .0;
        }
    }
    assert!(!closed.is_ready());
    assert!(context.state.lock().unwrap().finalizer_flight.is_none());
    assert_eq!(admission.retained_count(), 1);
    initialized.release();
    initializer.join().unwrap().unwrap();
    finalizer_started
        .recv_timeout(Duration::from_secs(1))
        .unwrap();
    assert!(!closed.is_ready());
    assert_eq!(admission.retained_count(), 1);
    finalized.release();
    assert_eq!(wait(closed), Some(Ok(())));
    assert_eq!(admission.retained_count(), 0);
    admission.mark_stopped().unwrap();
    assert_eq!(engine.snapshot()["contexts"], 0);
    assert_eq!(
        engine.snapshot()["cleanup_indexes"]["initialization_rollbacks"],
        0
    );
}

#[test]
fn cancelled_result_in_flight_is_discarded_without_poisoning_physical_drain() {
    let engine=ControlFlowEngine::new(plan(&[]),ForwardRegistry::new(),EngineOptions::default(),None).unwrap();
    engine.set_context_initializer(Arc::new(|context|context.acquire_activity("inflight-result"))).unwrap();
    let handle=engine.start_graph_call(RequestKey::new("late-result","cancel").unwrap(),
        "run",json!({"request":1}).as_object().unwrap().clone(),Fields::new()).unwrap();
    wait(handle.context.wait_source_drained());
    let event=handle.context.make_result_event(ResultKind::Wait,Fields::new(),vec![],None).unwrap();
    handle.context.cancel("cancel raced with result delivery");
    let received=engine.receive_result(event.clone());
    assert!(!handle.context.wait_drained().is_ready(),"result ACK cannot replace the producer fence");
    handle.context.release_activity("inflight-result").unwrap();
    let drained=wait(handle.drain());
    assert!(received.is_ok(),"late result is an acknowledged discard: {received:?}");
    assert!(drained.is_ok(),"{drained:?}");
    assert!(!handle.context.results().iter().any(|row|row.result_id==event.result_id));
}

#[test]
fn terminal_fence_admits_cleanup_before_idle_can_finalize() {
    for failed in [false, true] {
        let subscriptions = Arc::new(Mutex::new(Vec::new()));
        let finalized_early = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let engine = ControlFlowEngine::new(
            plan(&[]), ForwardRegistry::new(), EngineOptions::default(), None,
        ).unwrap();
        let (keep, observed) = (subscriptions.clone(), finalized_early.clone());
        engine.set_context_initializer(Arc::new(move |context| {
            context.acquire_activity("test-active")?;
            let weak = Arc::downgrade(context);
            let observed = observed.clone();
            keep.lock().unwrap().push(context.cancellation.subscribe(Arc::new(move || {
                let context = weak.upgrade().unwrap();
                // Reproduce the last business waiter retiring while cancellation
                // callbacks are still admitting their physical cleanup work.
                context.release_activity("test-active").unwrap();
                observed.store(context.state.lock().unwrap().finishing, Ordering::SeqCst);
                context.acquire_activity("test-cleanup").unwrap();
            })));
            Ok(())
        })).unwrap();
        let handle = engine.start_graph_call(
            RequestKey::new("fence-admission", if failed { "fail" } else { "cancel" }).unwrap(),
            "run", json!({"request":1}).as_object().unwrap().clone(), Fields::new(),
        ).unwrap();
        wait(handle.context.wait_source_drained());
        if failed { handle.context.fail("injected failure".into()); }
        else { handle.context.cancel("injected cancellation"); }
        assert!(!finalized_early.load(Ordering::SeqCst), "finalization overtook cancellation callback admission");
        assert!(!handle.context.wait_drained().is_ready());
        handle.context.release_activity("test-cleanup").unwrap();
        let _ = wait(handle.drain());
    }
}

#[test]
fn quarantine_notifies_all_owners_once_even_when_a_user_hook_fails() {
    for panic in [false, true] {
        let called = Arc::new(Mutex::new(Vec::new()));
        let engine = ControlFlowEngine::new(
            plan(&[]), ForwardRegistry::new(), EngineOptions::default(), None,
        ).unwrap();
        let record = called.clone();
        engine.set_context_initializer(Arc::new(move |context| {
            context.acquire_activity("test-active")?;
            let first = record.clone();
            context.register_resource_uncertain(Arc::new(move |_| {
                first.lock().unwrap().push("user");
                if panic { panic!("user quarantine failed"); }
                Err(Error::Runtime("user quarantine failed".into()))
            }))?;
            let second = record.clone();
            context.register_resource_uncertain(Arc::new(move |_| {
                second.lock().unwrap().push("native");
                Ok(())
            }))
        })).unwrap();
        let handle = engine.start_graph_call(
            RequestKey::new("quarantine-owners", panic.to_string()).unwrap(),
            "run", json!({"request":1}).as_object().unwrap().clone(), Fields::new(),
        ).unwrap();
        wait(handle.context.wait_source_drained());
        handle.context.signal_work_incomplete(Some("physical state unknown".into()));
        handle.context.signal_work_incomplete(Some("duplicate".into()));
        assert_eq!(*called.lock().unwrap(), vec!["user", "native"]);
        assert!(handle.context.state.lock().unwrap().cleanup_errors.iter()
            .any(|error| error.contains("quarantine") && error.contains("failed")
                || error.contains("quarantine callback panicked")));
        handle.context.cancel("test cleanup");
        handle.context.release_activity("test-active").unwrap();
        assert!(wait(handle.drain()).is_err());
        let _ = wait(engine.close());
    }
}

#[test]
fn c32_native_finalizers_release_tail_workers_while_waiting_and_keep_physical_fence() {
    let engine = ControlFlowEngine::new(
        plan(&[]), ForwardRegistry::new(),
        EngineOptions { worker_count: 1, ..EngineOptions::default() }, None,
    ).unwrap();
    let (entered, started) = mpsc::channel();
    let releases = Arc::new(Mutex::new(Vec::new()));
    let registered = releases.clone();
    engine.set_context_initializer(Arc::new(move |context| {
        let (release, done) = promise();
        registered.lock().unwrap().push(release);
        let entered = entered.clone();
        context.register_async_finalizer(Box::new(move || Box::pin(async move {
            entered.send(()).unwrap();
            done.await.ok_or_else(||Error::Runtime("test physical owner stopped".into()))
        })))
    })).unwrap();
    let handles = (0..32).map(|index| engine.start_graph_call(
        RequestKey::new(format!("async-finalizer-{index}"), "run").unwrap(),
        "run", json!({"request": index}).as_object().unwrap().clone(), Fields::new(),
    ).unwrap()).collect::<Vec<_>>();
    // A single cleanup worker must admit all 32 pending physical finalizers.
    // This cannot pass if even one native waiter blocks that worker.
    for _ in 0..32 { started.recv_timeout(Duration::from_secs(3)).unwrap(); }
    for handle in &handles { assert!(!handle.context.wait_drained().is_ready()); }
    for release in std::mem::take(&mut *releases.lock().unwrap()) { release.resolve(()); }
    for handle in handles { wait(handle.drain()).unwrap(); }
    wait(engine.close()).unwrap();
}

#[test]
fn c32_remote_close_joins_async_finalizers_without_occupying_the_only_tail_worker() {
    let engine = ControlFlowEngine::new(
        plan(&[]), ForwardRegistry::new(),
        EngineOptions { worker_count: 1, ..EngineOptions::default() }, None,
    ).unwrap();
    let (entered, started) = mpsc::channel();
    let releases = Arc::new(Mutex::new(Vec::new()));
    let registered = releases.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let callbacks = calls.clone();
    engine.set_context_initializer(Arc::new(move |context| {
        let callbacks = callbacks.clone();
        context.register_finalizer(Box::new(move || {callbacks.fetch_add(1,Ordering::SeqCst);Ok(())}))?;
        let (release, done) = promise();
        registered.lock().unwrap().push(release);
        let entered = entered.clone();
        context.register_async_finalizer(Box::new(move || Box::pin(async move {
            entered.send(()).unwrap();
            done.await.ok_or_else(||Error::Runtime("test physical owner stopped".into()))
        })))
    })).unwrap();
    let contexts = (0..32).map(|index| engine.attach_remote_graph_call_prepared(
        RequestKey::new(format!("remote-async-finalizer-{index}"), "run").unwrap(),
        "run", Fields::new(), None, false,
    ).unwrap()).collect::<Vec<_>>();
    let closing = contexts.iter().map(|context|context.close_remote_physical()).collect::<Vec<_>>();
    for _ in 0..32 {started.recv_timeout(Duration::from_secs(3)).unwrap();}
    assert_eq!(calls.load(Ordering::SeqCst),32);
    for done in &closing {assert!(!done.is_ready());}
    for release in std::mem::take(&mut *releases.lock().unwrap()) {release.resolve(());}
    for done in closing {wait(done).unwrap().unwrap();}
    assert_eq!(engine.context_count(),0);
    wait(engine.close()).unwrap();
}

#[test]
fn c32_async_initializers_release_control_workers_and_shutdown_joins_physical_setup() {
    let engine = ControlFlowEngine::new(
        plan(&[]), ForwardRegistry::new(),
        EngineOptions {worker_count:1,..EngineOptions::default()}, None,
    ).unwrap();
    let (entered,started)=mpsc::channel();
    let releases=Arc::new(Mutex::new(Vec::new()));
    let registered=releases.clone();
    let finalized=Arc::new(AtomicUsize::new(0));let callbacks=finalized.clone();
    engine.set_context_initializer(Arc::new(move |context| {
        let callbacks=callbacks.clone();
        context.register_finalizer(Box::new(move || {callbacks.fetch_add(1,Ordering::SeqCst);Ok(())}))
    })).unwrap();
    engine.set_async_context_initializer(Arc::new(move |_| {
        let (release,done)=promise();registered.lock().unwrap().push(release);
        let entered=entered.clone();
        Box::pin(async move {
            entered.send(()).unwrap();
            done.await.ok_or_else(||Error::Runtime("initializer test owner stopped".into()))
        })
    })).unwrap();
    let starts=(0..32).map(|index| {
        let engine=engine.clone();let (ready,done)=promise();
        crate::support::task::Task::spawn_background(async move {
            ready.resolve(engine.start_graph_call_prepared_async(
                RequestKey::new(format!("async-init-{index}"),"run").unwrap(),"run",
                vec![json!({"request":index}).as_object().unwrap().clone()],Fields::new(),true,None).await);
        });
        done
    }).collect::<Vec<_>>();
    for _ in 0..32 {started.recv_timeout(Duration::from_secs(3)).unwrap();}
    assert_eq!(engine.context_count(),32);
    let closing=engine.clone();let (finished,closed)=promise();
    crate::support::task::Task::spawn_background(async move {finished.resolve(closing.close().await);});
    assert!(!closed.is_ready());
    assert_eq!(finalized.load(Ordering::SeqCst),0);
    for release in std::mem::take(&mut *releases.lock().unwrap()) {release.resolve(());}
    for started in starts {let _=wait(started).unwrap();}
    wait(closed).unwrap().unwrap();
    assert_eq!(finalized.load(Ordering::SeqCst),32);
    assert_eq!(engine.context_count(),0);
}


#[test]
fn async_retirement_bypasses_busy_tail_worker_and_outlives_observer() {
    let engine = ControlFlowEngine::new(plan(&["async_tail"]), ForwardRegistry::new(),
        EngineOptions {worker_count:1, local_role:Some("worker".into()), ..Default::default()},
        Some(Arc::new(RetirementTransport {flushed:None}))).unwrap();
    let context = engine.attach_remote_graph_call(RequestKey::new("retirement", "owned").unwrap(), "run", Fields::new()).unwrap();
    let (ack, physical) = promise();
    let (started, entered) = mpsc::channel();
    context.register_async_finalizer(Box::new(move || Box::pin(async move {
        started.send(()).unwrap();
        physical.await.unwrap();
        Ok(())
    }))).unwrap();
    let (release_worker, held_worker) = mpsc::channel::<()>();
    engine.inner.tail_pool.submit(Box::new(move || {let _ = held_worker.recv();})).unwrap();
    let mut observer = Box::pin(engine.retire_remote_context_async(context.clone()));
    let waker = std::task::Waker::noop();
    assert!(observer.as_mut().poll(&mut Context::from_waker(waker)).is_pending());
    entered.recv_timeout(Duration::from_secs(2)).unwrap();
    drop(observer);
    assert!(!context.wait_drained().is_ready());
    ack.resolve(());
    wait(context.wait_drained()).unwrap().unwrap();
    assert_eq!(engine.snapshot()["contexts"], 0);
    drop(release_worker);
    wait(engine.close()).unwrap();
}


#[test]
fn skipped_and_frame_seals_suspend_without_control_workers_and_keep_physical_ack() {
    struct NativeSeal {
        started: mpsc::Sender<()>,
        ack: Mutex<Option<Promise<Result<()>>>>,
    }
    impl super::transport_fixture::FaultTransport for NativeSeal {
        fn register_origin(&self, _: &Arc<GraphCallContext>, _: &str) -> Result<()> { Ok(()) }
        fn destination(&self, _: &RequestKey, _: &str) -> Result<String> { panic!("native route must await") }
        fn start_destination(&self, _: RequestKey, _: String) -> Option<Pin<Box<dyn Future<Output=Result<String>> + Send>>> {
            Some(Box::pin(async {Ok("peer".into())}))
        }
        fn deliver(&self, _: Event, _: &str, _: &str) -> Result<()> { panic!("native seal must await") }
        fn start_delivery(&self, event: Event, _: String, _: Option<String>, _: Arc<GraphCallContext>) -> Option<ForwardFuture> {
            assert!(matches!(event, Event::LeaseSeal(_)));
            let ack = self.ack.lock().unwrap().take().unwrap();
            self.started.send(()).unwrap();
            Some(Box::pin(async move {ack.await.unwrap()}))
        }
        fn publish_result(&self, _: ResultEnvelope) -> Result<()> { Ok(()) }
        fn publish_work(&self, _: WorkBatch) -> Result<()> { Ok(()) }
        fn flush(&self, _: &RequestKey) -> Result<()> { Ok(()) }
        fn fence(&self, _: &RequestKey, _: TerminalStatus, _: &str) -> Result<()> { Ok(()) }
        fn mark_terminal(&self, _: &RequestKey, _: TerminalStatus) -> Result<()> { Ok(()) }
    }
    for skipped in [false, true] {
        for failed in [false, true] {
            let (resolve, ack) = promise();
            let (started, receiver) = mpsc::channel();
            let engine = ControlFlowEngine::new(plan(&["work"]), ForwardRegistry::new(),
                EngineOptions {worker_count:1, ..Default::default()},
                Some(Arc::new(NativeSeal {started, ack:Mutex::new(Some(ack))}))).unwrap();
            let request = RequestKey::new("native-seal",format!("{skipped}-{failed}")).unwrap();
            let (context, _) = engine.reserve_origin_context(request.clone(), "entry.graph_call.run", vec![], Fields::new(), false, None, None).unwrap();
            let member = LeaseMembership {scope_id:"scope".into(),occurrence_key:"occurrence".into(),
                slot_id:"slot".into(),lease_id:"lease".into(),sink_node:"remote.interface.sink".into(),target_slice:vec![]};
            context.state.lock().unwrap().open_leases.insert(member.lease_id.clone(),member.clone());
            let gate = Arc::new(Gate::default());
            let _release = ReleaseOnDrop(vec![gate.clone()]);
            let held = gate.clone();
            let (busy, occupied) = mpsc::channel();
            engine.inner.control_pool.submit(Box::new(move || {busy.send(()).unwrap();held.wait().unwrap();})).unwrap();
            occupied.recv_timeout(Duration::from_secs(1)).unwrap();
            let owner = context.clone();
            let (finished, done) = promise();
            crate::support::task::Task::spawn_background(async move {
                let result = if skipped {
                    owner.run_actions_async(vec![RuntimeAction::Skipped(GroupSkipped {
                        request, node_key:"worker.interface.work".into(),group_id:"default".into(),
                        delivery_id:"skipped".into(),reason:"no input".into(),source_event:None,source_events:vec![],
                        bucket_id:None,lease_ids:vec![member.lease_id.clone()],
                    })]).await
                } else {
        owner.deliver_frame_async(PreparedFrame {deliveries:vec![],roots:vec![member],inline_incoming_seals:vec![],inline_work_eligible:false,deferred_announcements:vec![],ordinal:Index::ZERO,probe:None}).await
                };
                finished.resolve(result);
            });
            receiver.recv_timeout(Duration::from_secs(1)).expect("native seal queued behind occupied control worker");
            {
                let state=context.state.lock().unwrap();
                assert!(state.open_leases.contains_key("lease"));
                assert!(!state.sealed_leases.contains("lease"));
            }
            resolve.resolve(if failed {Err(Error::Runtime("physical ACK failed".into()))} else {Ok(())});
            assert_eq!(wait(done).unwrap().is_err(),failed);
            {
                let state=context.state.lock().unwrap();
                assert_eq!(state.open_leases.contains_key("lease"),failed);
                assert_eq!(state.sealed_leases.contains("lease"),!failed);
            }
            gate.release();
            // This fixture reserves an unstarted origin only; no business or
            // registration exists to drain. Do not manufacture a final ACK.
            engine.inner.state.write().unwrap().contexts.remove(&context.request);
            engine.inner.unindex_context_if(&context.request, &context);
        }
    }
}

#[test]
fn skipped_sink_does_not_reseal_sender_owned_memberships() {
    let engine = ControlFlowEngine::new(plan(&["work"]), ForwardRegistry::new(),
        EngineOptions::default(), None).unwrap();
    let request = RequestKey::new("skipped-sink", "call").unwrap();
    let (context, _) = engine.reserve_origin_context(request.clone(),
        "entry.graph_call.run", vec![], Fields::new(), false, None, None).unwrap();
    let node = "worker.interface.work";
    let member = LeaseMembership {
        scope_id: "scope".into(), occurrence_key: "occurrence".into(),
        slot_id: "slot".into(), lease_id: "lease".into(),
        sink_node: node.into(), target_slice: vec![],
    };
    let mut meta = Fields::new();
    meta.insert("lease_memberships".into(), serde_json::to_value(vec![member.clone()]).unwrap());
    let source = Event::DataEvent(DataEvent {
        request: request.clone(), event_id: "event".into(), delivery_id: "delivery".into(),
        activation_id: "activation".into(), source_node: "entry.interface.source".into(),
        target_node: node.into(), route_id: "route".into(), group_id: "default".into(),
        slot_id: "slot".into(), path: vec![], payload: (Fields::new()).into(),
        order_lane_id: "lane".into(), predecessor_delivery_id: None,
        order_event_id: None, broadcast_ordinal: Index::ZERO, lease_id: Some("lease".into()),
        user_meta: Fields::new().into(), framework_meta: meta,
        inline_settlements: Vec::new(), inline_lease_seals: Vec::new(),
        inline_lease_memberships: Vec::new(), inline_order_memberships: Vec::new(),
        inline_work_batch: None,
    });
    // Both discovery sources must leave the sender's seal ownership intact,
    // including while its physical delivery ACK is still pending.
    context.state.lock().unwrap().open_leases.insert("lease".into(), member);
    wait(context.close_skipped(GroupSkipped {
        request, node_key: node.into(), group_id: "default".into(),
        delivery_id: "skipped".into(), reason: "incomplete prefix".into(),
        source_event: None, source_events: vec![source],
        bucket_id: None, lease_ids: vec!["lease".into()],
    })).unwrap();
    let state = context.state.lock().unwrap();
    assert!(state.open_leases.contains_key("lease"));
    assert!(!state.sealed_leases.contains("lease"));
    drop(state);
    engine.inner.state.write().unwrap().contexts.remove(&context.request);
    engine.inner.unindex_context_if(&context.request, &context);
}
