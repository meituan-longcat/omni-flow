//! Production retirement, ingress CAS and timer epochs with gated RPC/MM SDKs.
use super::*;
use crate::graph::{
    compiler::compile_graph,
    model::{Dependency, Node, StructuredGraph},
};
use crate::transport::{
    lifecycle::RetirementLease,
    registry::{HandlerRegistry, HandlerSet},
    MessageFamily,
};
use std::{
    future::Future,
    sync::atomic::AtomicUsize,
    task::{Context, Poll, Wake, Waker},
    time::Instant,
};

const ROOT: &str = "entry.graph_call.run";
const PARTIAL: &str = "worker.interface.partial";
const GRAPH: &str = "remote-retirement";
const DEADLINE: Duration = Duration::from_secs(3);

#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    ready: Condvar,
}
impl Gate {
    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.ready.notify_all();
    }
    fn wait(&self) -> Result<()> {
        let deadline = Instant::now() + DEADLINE;
        let mut open = self.open.lock().unwrap();
        while !*open {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::Runtime(
                    "remote retirement test gate timed out".into(),
                ));
            }
            open = self.ready.wait_timeout(open, remaining).unwrap().0;
        }
        Ok(())
    }
}
struct OpenOnDrop(Arc<Gate>);
impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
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
    let deadline = Instant::now() + DEADLINE;
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(!remaining.is_zero(), "native retirement observer timed out");
                thread::park_timeout(remaining);
            }
        }
    }
}
fn plan() -> Arc<CompiledGraph> {
    let mut graph = StructuredGraph::default();
    graph.add_graph_call(Node::graph_call(
        "entry",
        "run",
        vec![vec![Dependency::external("request")]],
    ));
    let mut partial = Node::interface(
        "worker",
        "partial",
        vec![vec![Dependency::new(ROOT, "request", "x")]],
    );
    partial.activate_by_count.insert("x".into(), json!(2));
    graph.add_interface(partial);
    Arc::new(compile_graph(&graph).unwrap())
}
/// Only RPC responses are substituted. Lifecycle, reducer, Work and physical
/// ingress ownership all use their actual production implementations.
struct ProbeTransport {
    registry: Arc<HandlerRegistry>,
    engine: Mutex<Option<WeakControlFlowEngine>>,
    begin: Arc<Gate>,
    flushed: Arc<Gate>,
    retired: Arc<Gate>,
    results: Mutex<Vec<ResultEnvelope>>,
    work: Mutex<Vec<WorkBatch>>,
    fail_work: AtomicBool,
    flush_gate: Mutex<Option<Arc<Gate>>>,
}
impl ProbeTransport {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            registry: Arc::new(
                HandlerRegistry::new(Duration::from_secs(300)).unwrap(),
            ),
            engine: Mutex::new(None),
            begin: Arc::new(Gate::default()),
            flushed: Arc::new(Gate::default()),
            retired: Arc::new(Gate::default()),
            results: Mutex::new(vec![]),
            work: Mutex::new(vec![]),
            fail_work: AtomicBool::new(false),
            flush_gate: Mutex::new(None),
        })
    }
    fn handler_set(&self) -> HandlerSet {
        let weak = self.engine.lock().unwrap().clone().unwrap();
        let mut handlers = HandlerSet::default();
        handlers.handlers.insert(
            MessageFamily::Data,
            Arc::new(move |event, work| {
                let engine = weak
                    .upgrade()
                    .ok_or_else(|| Error::Runtime("remote test engine stopped".into()))?;
                if let Some(work) = work {
                    engine.receive_owned(event.clone(), PARTIAL, work)?;
                } else {
                    engine.receive(event.clone(), PARTIAL)?;
                }
                Ok(Value::Null)
            }),
        );
        handlers
    }
}
impl super::transport_fixture::FaultTransport for ProbeTransport {
    fn register_origin(&self, _: &Arc<GraphCallContext>, _: &str) -> Result<()> {
        Ok(())
    }
    fn register_remote(&self, context: &Arc<GraphCallContext>, graph: &str) -> Result<()> {
        self.registry.bind_graph(&context.request, graph, None)?;
        self.registry
            .register(&context.request, PARTIAL, self.handler_set(), None)
    }
    fn destination(&self, _: &RequestKey, _: &str) -> Result<String> {
        Ok("peer".into())
    }
    fn deliver(&self, _: Event, _: &str, _: &str) -> Result<()> {
        Ok(())
    }
    fn publish_result(&self, event: ResultEnvelope) -> Result<()> {
        self.results.lock().unwrap().push(event);
        Ok(())
    }
    fn publish_work(&self, event: WorkBatch) -> Result<()> {
        self.work.lock().unwrap().push(event.clone());
        if self.fail_work.load(Ordering::Acquire) {
            return Err(Error::RpcTimeout("Work ACK unknown".into()));
        }
        if self
            .registry
            .has_handler(&event.request, "__work_owner__", Some(MessageFamily::Work))
        {
            self.registry.dispatch(
                &Event::WorkBatch(event),
                "__work_owner__",
                GRAPH,
                None,
            )?;
        }
        Ok(())
    }
    fn flush(&self, request: &RequestKey) -> Result<()> {
        wait(self.registry.wait_ingress(request));
        self.flushed.open();
        let gate = self.flush_gate.lock().unwrap().clone();
        if let Some(gate) = gate {
            gate.wait()?;
        }
        Ok(())
    }
    fn fence(&self, _: &RequestKey, _: TerminalStatus, _: &str) -> Result<()> {
        Ok(())
    }
    fn mark_terminal(&self, _: &RequestKey, _: TerminalStatus) -> Result<()> {
        Ok(())
    }
    fn begin_remote_retirement(&self, request: &RequestKey) -> Result<Option<RetirementLease>> {
        let lease = self.registry.begin_retiring(request)?;
        self.begin.open();
        Ok(Some(lease))
    }
    fn abort_remote_retirement(&self, request: &RequestKey, lease: Option<&RetirementLease>) {
        if let Some(lease) = lease {
            assert!(self.registry.cancel_retiring(request, lease));
        }
    }
    fn finish_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&RetirementLease>,
    ) -> Result<()> {
        assert!(self
            .registry
            .retire_participant_cas(request, lease.unwrap(), &[PARTIAL.into()]));
        self.retired.open();
        Ok(())
    }
}
struct Fixture {
    engine: ControlFlowEngine,
    transport: Arc<ProbeTransport>,
    context: Arc<GraphCallContext>,
    ttl_setup: AtomicBool,
}
impl Fixture {
    fn new(name: &str) -> Self {
        Self::with_ttls(name, None)
    }
    fn with_ttls(name: &str, retirement_ttls: Option<(Duration, Duration)>) -> Self {
        let transport = ProbeTransport::new();
        let engine = ControlFlowEngine::new(
            plan(),
            ForwardRegistry::new(),
            EngineOptions {
                graph_id: GRAPH.into(),
                local_role: Some("worker".into()),
                worker_count: 4,
                retirement_ttls,
                ..Default::default()
            },
            Some(transport.clone()),
        )
        .unwrap();
        if retirement_ttls.is_some() {
            engine
                .set_context_initializer(Arc::new(|context| {
                    context.acquire_activity("ttl-fixture-setup")
                }))
                .unwrap();
        }
        *transport.engine.lock().unwrap() = Some(engine.downgrade());
        let context = engine
            .bootstrap_remote_handler(
                RequestKey::new(GRAPH, name).unwrap(),
                PARTIAL,
                GRAPH,
                Fields::new(),
            )
            .unwrap();
        Self {
            engine,
            transport,
            context,
            ttl_setup: AtomicBool::new(retirement_ttls.is_some()),
        }
    }
    fn data(&self, ordinal: u64) -> Event {
        let edge = &self.engine.inner.plan.edges_out_of[ROOT][0];
        let group = self
            .engine
            .inner
            .plan
            .group_plan(PARTIAL, &edge.target_port.group_id)
            .unwrap();
        let slot = &group.slots[0];
        let event = event_id("source", ROOT, ordinal);
        Event::DataEvent(DataEvent {
            request: self.context.request.clone(),
            event_id: event.clone(),
            delivery_id: delivery_id(
                &event,
                &edge.edge_id,
                PARTIAL,
                &edge.target_port.group_id,
                &slot.slot_id,
                0,
            ),
            activation_id: "source".into(),
            source_node: ROOT.into(),
            target_node: PARTIAL.into(),
            route_id: edge.edge_id.clone(),
            group_id: edge.target_port.group_id.clone(),
            slot_id: slot.slot_id.clone(),
            path: vec![PathToken::new(ROOT, "source", ordinal, &event).unwrap()],
            payload: (json!({"x":1}).as_object().unwrap().clone()).into(),
            order_lane_id: "partial-lane".into(),
            predecessor_delivery_id: None,
            order_event_id: None,
            broadcast_ordinal: 0u64.into(),
            lease_id: None,
            user_meta: Fields::new().into(),
            framework_meta: Fields::new(),
            inline_settlements: Vec::new(),
            inline_lease_seals: Vec::new(),
            inline_lease_memberships: Vec::new(),
            inline_order_memberships: Vec::new(),
            inline_work_batch: None,
        })
    }
    fn partial(&self) {
        self.engine
            .receive_owned(self.data(0), PARTIAL, "input-one")
            .unwrap();
        let setup = self.ttl_setup.swap(false, Ordering::AcqRel);
        if setup {
            // The first actual DATA reduction owns a retained allocation
            // before the configured clock becomes eligible to retire it.
            assert!(self.context.coordinators[PARTIAL]
                .runtime
                .lock()
                .unwrap()
                .retains_request_data(&self.context.request));
            self.context.release_activity("ttl-fixture-setup").unwrap();
        }
        wait(self.context.wait_remote_idle());
        if !setup {
            assert!(self.context.coordinators[PARTIAL]
                .runtime
                .lock()
                .unwrap()
                .retains_request_data(&self.context.request));
        }
        assert!(self.context.state.lock().unwrap().work_inputs.is_empty());
    }
    fn release_counter(&self) -> Arc<AtomicUsize> {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        self.context
            .register_idle_releaser(Arc::new(move |complete| {
                observed.fetch_add(1, Ordering::SeqCst);
                complete(Ok(()));
                Ok(())
            }))
            .unwrap();
        calls
    }
}

#[test]
fn partial_abc_settles_work_before_hard_orphan_and_preserves_shared_origin() {
    let fixture = Fixture::new("partial-causal-settled");
    fixture.partial();
    let registry = &fixture.transport.registry;
    // A shared registry also contains the owner's graph/result/Work handlers.
    // Participant retirement must remove only the remote's node callbacks.
    for node in [ROOT, "__graph_call_origin__", "__work_owner__"] {
        registry
            .register(&fixture.context.request, node, HandlerSet::default(), None)
            .unwrap();
    }
    let releases = fixture.release_counter();
    fixture.context.mark_resource_activity();
    fixture.context.maybe_release_idle();
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.transport.work.lock().unwrap().len(), 1);
    assert_eq!(
        fixture.transport.work.lock().unwrap()[0].closed,
        vec!["input-one"]
    );
    fixture.context.retire_remote_idle(true).unwrap();
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_none());
    assert!(
        fixture.transport.results.lock().unwrap().is_empty(),
        "settled causal Work must not produce a late graph error"
    );
    let state = registry.diagnostic_state();
    let nodes = state["handlers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|handler| handler["node"].as_str().unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(
        nodes,
        HashSet::from([ROOT, "__graph_call_origin__", "__work_owner__"])
    );
    assert!(!fixture.context.coordinators[PARTIAL]
        .runtime
        .lock()
        .unwrap()
        .retains_request_data(&fixture.context.request));
}

#[test]
fn short_idle_deadline_retires_the_native_context() {
    let fixture = Fixture::new("short-idle");
    let (done, future) = promise();
    fixture
        .context
        .register_finalizer(Box::new(move || {
            done.resolve(());
            Ok(())
        }))
        .unwrap();
    let drained = fixture.context.wait_drained();
    fixture
        .context
        .arm_retirement(false, Duration::from_millis(5));
    assert_eq!(wait(future), Some(()));
    assert_eq!(wait(drained), Some(Ok(())));
    fixture.transport.retired.wait().unwrap();
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_none());
    assert_eq!(fixture.transport.registry.snapshot()["handlers"], json!(0));
}

#[test]
fn short_hard_deadline_releases_retained_partial_inputs_without_late_error() {
    // Configure the real clock input before context creation. A legal Work
    // completion rearm must use this same delay, rather than racing a manual
    // cancel/arm pair and installing the default 1800-second orphan timer.
    let fixture = Fixture::with_ttls(
        "short-hard",
        Some((Duration::from_secs(30), Duration::from_millis(5))),
    );
    let releases = fixture.release_counter();
    fixture.context.mark_resource_activity();
    let mut drained = fixture.context.wait_drained();
    fixture.partial();
    let until = Instant::now() + DEADLINE;
    let observed = std::future::poll_fn(|cx| {
        let result = std::pin::Pin::new(&mut drained).poll(cx);
        if result.is_pending() && Instant::now() >= until {
            panic!(
                "hard retirement timed out: context={} retirement={} releases={}",
                fixture.context.diagnostic_state(),
                fixture.context.retirement_diagnostic(),
                releases.load(Ordering::SeqCst)
            );
        }
        result
    });
    assert_eq!(wait(observed), Some(Ok(())));
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_none());
    assert!(fixture.transport.results.lock().unwrap().is_empty());
}

#[test]
fn idle_retirement_waits_for_reserved_ingress_and_reopens_if_it_retains_input() {
    let fixture = Fixture::new("admitted-before-retirement");
    let entered = Arc::new(Gate::default());
    let proceed = Arc::new(Gate::default());
    let _open = OpenOnDrop(proceed.clone());
    let handlers = fixture.transport.handler_set();
    let (start, finish) = (entered.clone(), proceed.clone());
    let mut handlers = handlers;
    handlers.materialize = Some(Arc::new(move |event| {
        start.open();
        finish.wait()?;
        Ok(event.clone())
    }));
    fixture
        .transport
        .registry
        .register(&fixture.context.request, PARTIAL, handlers, None)
        .unwrap();
    let (registry, event) = (fixture.transport.registry.clone(), fixture.data(0));
    let delivery = thread::spawn(move || {
        registry.dispatch(&event, PARTIAL, GRAPH, Some("racing-input"),)
    });
    entered.wait().unwrap();
    let context = fixture.context.clone();
    let retire = thread::spawn(move || context.retire_remote_idle(false));
    fixture.transport.begin.wait().unwrap();
    assert!(!retire.is_finished());
    assert_eq!(fixture.context.diagnostic_state()["activity"], json!({}));
    proceed.open();
    delivery.join().unwrap().unwrap();
    retire.join().unwrap().unwrap();
    wait(fixture.context.wait_remote_idle());
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_some());
    assert!(fixture.context.allows_business());
    assert!(!fixture.context.retirement.lock().unwrap().active);
    assert!(fixture.context.coordinators[PARTIAL]
        .runtime
        .lock()
        .unwrap()
        .retains_request_data(&fixture.context.request));
    assert!(fixture.transport.registry.has_handler(
        &fixture.context.request,
        PARTIAL,
        Some(MessageFamily::Data)
    ));
    fixture.context.retire_remote_idle(true).unwrap();
}

#[test]
fn stale_queued_idle_deadline_cannot_retire_a_new_activity_epoch() {
    let fixture = Fixture::new("stale-timer-epoch");
    let epoch = fixture.context.retirement.lock().unwrap().epoch;
    fixture.context.mark_resource_activity();
    assert_ne!(fixture.context.retirement.lock().unwrap().epoch, epoch);
    crate::support::task::block_on(fixture.context.retire_remote_idle_epoch(false, Some(epoch))).unwrap();
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_some());
    assert!(fixture.context.allows_business());
    assert!(!fixture.context.retirement.lock().unwrap().active);
    fixture.context.retire_remote_idle(false).unwrap();
}

#[test]
fn hard_orphan_with_unconfirmed_causal_work_reports_failure_and_quarantines() {
    let fixture = Fixture::new("hard-unconfirmed-work");
    let quarantine = Arc::new(AtomicUsize::new(0));
    let observed = quarantine.clone();
    fixture
        .context
        .register_resource_uncertain(Arc::new(move |_| {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }))
        .unwrap();
    fixture.transport.fail_work.store(true, Ordering::Release);
    fixture
        .engine
        .receive_owned(fixture.data(0), PARTIAL, "unconfirmed-input")
        .unwrap();
    wait(fixture.context.wait_remote_idle());
    assert!(fixture.context.state.lock().unwrap().work_incomplete);
    assert_eq!(quarantine.load(Ordering::SeqCst), 1);
    assert!(!fixture.context.state.lock().unwrap().work_inputs.is_empty());
    let result = fixture.context.retire_remote_idle(true);
    assert!(result.is_err());
    assert!(fixture
        .transport
        .results
        .lock()
        .unwrap()
        .iter()
        .any(|result| result.kind == ResultKind::Error));
    assert!(fixture.context.state.lock().unwrap().resource_uncertain);
    assert_eq!(quarantine.load(Ordering::SeqCst), 1);
}

#[test]
fn known_mm_release_failure_retries_the_same_epoch_without_quarantine() {
    let fixture = Fixture::new("known-mm-retry");
    let failing = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let (fail, count) = (failing.clone(), calls.clone());
    fixture
        .context
        .register_idle_releaser(Arc::new(move |complete| {
            count.fetch_add(1, Ordering::SeqCst);
            complete(if fail.load(Ordering::Acquire) {
                Err(Error::Runtime("MM release not acknowledged".into()))
            } else {
                Ok(())
            });
            Ok(())
        }))
        .unwrap();
    fixture.context.mark_resource_activity();
    fixture.context.maybe_release_idle();
    assert!(wait(fixture.context.wait_resource_release())
        .unwrap()
        .is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(!fixture.context.state.lock().unwrap().resource_uncertain);
    assert_eq!(
        fixture
            .context
            .state
            .lock()
            .unwrap()
            .lifecycle
            .activity
            .terminal(),
        None
    );
    fixture.context.maybe_release_idle();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "automatic idle transitions cannot spin on MM failure"
    );
    assert_eq!(
        fixture.context.diagnostic_state()["idle_release_pending"],
        json!(true)
    );
    failing.store(false, Ordering::Release);
    fixture.context.retry_idle_release();
    assert_eq!(wait(fixture.context.wait_resource_release()), Some(Ok(())));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        fixture.context.diagnostic_state()["idle_release_error"],
        Value::Null
    );
    assert_eq!(
        fixture.context.diagnostic_state()["idle_release_pending"],
        json!(false)
    );
    assert!(!fixture.context.state.lock().unwrap().resource_uncertain);
    fixture.context.retire_remote_idle(false).unwrap();
}

#[test]
fn fenced_work_ack_waits_for_successful_mm_retry_and_preserves_failure_signal() {
    let fixture = Fixture::new("fenced-mm-retry");
    let failing = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let (fail, count) = (failing.clone(), calls.clone());
    fixture
        .context
        .register_idle_releaser(Arc::new(move |complete| {
            count.fetch_add(1, Ordering::SeqCst);
            complete(if fail.load(Ordering::Acquire) {
                Err(Error::Runtime("MM release not acknowledged".into()))
            } else {
                Ok(())
            });
            Ok(())
        }))
        .unwrap();
    // Hold a real admitted control activity so the input cannot settle before
    // the native cancellation fence and its physical MM release boundary.
    fixture.context.acquire_activity("control").unwrap();
    // This fixture substitutes the external MM SDK: mark the same native
    // resource epoch used immediately before real MM copy/localization.
    fixture.context.mark_resource_activity();
    fixture
        .engine
        .receive_owned(fixture.data(0), PARTIAL, "fenced-input")
        .unwrap();
    fixture.context.cancel("cancelled");
    fixture.context.release_activity("control").unwrap();
    wait(fixture.context.wait_remote_idle());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(fixture.transport.work.lock().unwrap().is_empty());
    assert_eq!(
        fixture.context.state.lock().unwrap().work_inputs,
        AHashSet::from(["fenced-input".into()])
    );
    assert!(fixture.context.state.lock().unwrap().work_incomplete);
    assert!(!fixture.context.state.lock().unwrap().resource_uncertain);
    let failed_id = fixture.context.state.lock().unwrap().failed_work_batches[0]
        .message_id
        .clone();
    failing.store(false, Ordering::Release);
    fixture
        .engine
        .receive_work(WorkBatch {
            request: fixture.context.request.clone(),
            message_id: "retry-fence".into(),
            opened: vec![],
            closed: vec![],
            terminal_status: Some(TerminalStatus::Cancelled),
            reason: "cancelled".into(),
        })
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(fixture.transport.work.lock().unwrap().len(), 1);
    assert_eq!(
        fixture.transport.work.lock().unwrap()[0].closed,
        vec!["fenced-input"]
    );
    assert_eq!(
        fixture.transport.work.lock().unwrap()[0].message_id,
        failed_id,
        "MM retry must use the originally frozen Work envelope"
    );
    assert!(fixture
        .context
        .state
        .lock()
        .unwrap()
        .failed_work_batches
        .is_empty());
    assert!(fixture.context.state.lock().unwrap().work_inputs.is_empty());
    assert!(
        fixture.context.state.lock().unwrap().work_incomplete,
        "a completed failure signal is not reset by recovery"
    );
    assert!(!fixture.context.state.lock().unwrap().resource_uncertain);
    fixture.context.retire_remote_idle(false).unwrap();
}

#[test]
fn explicit_close_fences_new_ingress_and_waits_for_real_flush() {
    let fixture = Fixture::new("explicit-ingress-fence");
    let allowed = Arc::new(Gate::default());
    let _open = OpenOnDrop(allowed.clone());
    *fixture.transport.flush_gate.lock().unwrap() = Some(allowed.clone());
    let closed = fixture.context.close_remote_physical();
    fixture.transport.flushed.wait().unwrap();
    assert!(!closed.is_ready());
    let data = fixture.data(0);
    let mut waiting = Box::pin(fixture.transport.registry.dispatch_scoped_async(&data, PARTIAL, GRAPH, None, None, 0));
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    assert!(waiting.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
    drop(waiting);
    assert!(!fixture.context.coordinators[PARTIAL]
        .runtime
        .lock()
        .unwrap()
        .retains_request_data(&fixture.context.request));
    allowed.open();
    assert_eq!(wait(closed), Some(Ok(())));
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_none());
    assert!(!fixture.transport.registry.has_handler(
        &fixture.context.request,
        PARTIAL,
        Some(MessageFamily::Data)
    ));
}

#[test]
fn completed_close_joins_finalizers_without_cancelling_successful_business() {
    let fixture = Fixture::new("completed-native-drain");
    let entered = Arc::new(Gate::default());
    let allowed = Arc::new(Gate::default());
    let _open = OpenOnDrop(allowed.clone());
    let calls = Arc::new(AtomicUsize::new(0));
    let (start, finish, count) = (entered.clone(), allowed.clone(), calls.clone());
    fixture.context.register_finalizer(Box::new(move || {
        count.fetch_add(1, Ordering::SeqCst);start.open();finish.wait()
    })).unwrap();
    let first = fixture.context.complete_remote_physical();
    entered.wait().unwrap();
    let second = fixture.context.complete_remote_physical();
    assert!(!first.is_ready());assert!(!second.is_ready());
    assert!(!fixture.context.cancellation.is_cancelled());
    allowed.open();
    assert_eq!(wait(first), Some(Ok(())));
    assert_eq!(wait(second), Some(Ok(())));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(!fixture.context.cancellation.is_cancelled());
    assert!(fixture.engine.context_for_request(&fixture.context.request).is_none());
}

#[test]
fn completed_close_keeps_native_finalizer_failure_visible() {
    let fixture = Fixture::new("completed-drain-failed");
    fixture.context.register_finalizer(Box::new(|| {
        Err(Error::Runtime("native resource drain unconfirmed".into()))
    })).unwrap();
    let result = wait(fixture.context.complete_remote_physical()).unwrap();
    assert!(result.unwrap_err().to_string().contains("native resource drain unconfirmed"));
    assert!(!fixture.context.cancellation.is_cancelled());
}

#[test]
fn explicit_close_interrupts_graceful_wait_but_joins_the_same_physical_drain() {
    for fail_finalizer in [false, true] {
        let fixture = Fixture::new("completed-close-escalation");
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        fixture.context.register_finalizer(Box::new(move || {
            count.fetch_add(1, Ordering::SeqCst);
            if fail_finalizer {Err(Error::Runtime("escalated drain failed".into()))} else {Ok(())}
        })).unwrap();
        fixture.context.state.lock().unwrap().lifecycle.activity.acquire("live-reader", 1).unwrap();
        let completed = fixture.context.complete_remote_physical();
        fixture.transport.flushed.wait().unwrap();
        let explicit = fixture.context.close_remote_physical();
        assert!(fixture.context.cancellation.is_cancelled(), "explicit close must unblock a graceful cancellation observer");
        assert!(!completed.is_ready());assert!(!explicit.is_ready());
        assert_eq!(calls.load(Ordering::SeqCst), 0, "logical cancellation is not physical completion");
        fixture.context.state.lock().unwrap().lifecycle.activity.release("live-reader", 1).unwrap();
        fixture.context.maybe_finish();
        for result in [wait(completed).unwrap(), wait(explicit).unwrap()] {
            if fail_finalizer {assert!(result.unwrap_err().to_string().contains("escalated drain failed"));}
            else {result.unwrap();}
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn concurrent_explicit_close_joins_one_physical_finalizer() {
    let fixture = Fixture::new("explicit-close-singleflight");
    let entered = Arc::new(Gate::default());
    let allowed = Arc::new(Gate::default());
    let _open = OpenOnDrop(allowed.clone());
    let calls = Arc::new(AtomicUsize::new(0));
    let (start, finish, count) = (entered.clone(), allowed.clone(), calls.clone());
    fixture
        .context
        .register_finalizer(Box::new(move || {
            count.fetch_add(1, Ordering::SeqCst);
            start.open();
            finish.wait()
        }))
        .unwrap();
    let first = fixture.context.close_remote_physical();
    entered.wait().unwrap();
    let second = fixture.context.close_remote_physical();
    assert!(!first.is_ready());
    assert!(!second.is_ready());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    allowed.open();
    assert_eq!(wait(first), Some(Ok(())));
    assert_eq!(wait(second), Some(Ok(())));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_none());
}

#[test]
fn explicit_close_continues_an_idle_attempt_invalidated_by_admitted_data() {
    let fixture = Fixture::new("explicit-after-idle-abort");
    let allowed = Arc::new(Gate::default());
    let _open = OpenOnDrop(allowed.clone());
    *fixture.transport.flush_gate.lock().unwrap() = Some(allowed.clone());
    let context = fixture.context.clone();
    let retiring = thread::spawn(move || context.retire_remote_idle(false));
    fixture.transport.flushed.wait().unwrap();
    // This models a callback admitted before begin_retiring whose reducer
    // append finishes during the flush. It is not new transport admission.
    fixture.context.receive(fixture.data(0), PARTIAL).unwrap();
    assert!(fixture.context.coordinators[PARTIAL]
        .runtime
        .lock()
        .unwrap()
        .retains_request_data(&fixture.context.request));
    let closed = fixture.context.close_remote_physical();
    assert!(!closed.is_ready());
    allowed.open();
    retiring.join().unwrap().unwrap();
    assert_eq!(wait(closed), Some(Ok(())));
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_none());
    assert!(!fixture.context.coordinators[PARTIAL]
        .runtime
        .lock()
        .unwrap()
        .retains_request_data(&fixture.context.request));
    assert!(fixture.transport.results.lock().unwrap().is_empty());
}

#[test]
fn rebootstrap_uses_fresh_work_batch_identity_and_settles_both_incarnations() {
    let fixture = Fixture::new("rebootstrap-batch-id");
    let ledger = Arc::new(Mutex::new(WorkLedger::new("source", 100, 100).unwrap()));
    let owner = ledger.clone();
    let mut handlers = HandlerSet::default();
    handlers.handlers.insert(
        MessageFamily::Work,
        Arc::new(move |event, _| {
            let Event::WorkBatch(batch) = event else {
                return Err(Error::Protocol("expected causal Work".into()));
            };
            owner.lock().unwrap().apply(
                &batch.message_id,
                batch.opened.clone(),
                batch.closed.clone(),
            )?;
            Ok(Value::Null)
        }),
    );
    fixture
        .transport
        .registry
        .register(&fixture.context.request, "__work_owner__", handlers, None)
        .unwrap();
    let first = fixture.data(0);
    let first_id = first.message_id().to_owned();
    ledger
        .lock()
        .unwrap()
        .apply("first", vec![first_id.clone()], vec![])
        .unwrap();
    fixture
        .engine
        .receive_owned(first, PARTIAL, &first_id)
        .unwrap();
    wait(fixture.context.wait_remote_idle());
    fixture.context.retire_remote_idle(true).unwrap();
    let second_context = fixture
        .engine
        .bootstrap_remote_handler(
            fixture.context.request.clone(),
            PARTIAL,
            GRAPH,
            Fields::new(),
        )
        .unwrap();
    let second = fixture.data(1);
    let second_id = second.message_id().to_owned();
    ledger
        .lock()
        .unwrap()
        .apply("second", vec![second_id.clone()], vec![])
        .unwrap();
    fixture
        .engine
        .receive_owned(second, PARTIAL, &second_id)
        .unwrap();
    wait(second_context.wait_remote_idle());
    let work = fixture.transport.work.lock().unwrap();
    assert_eq!(work.len(), 2);
    assert_ne!(work[0].message_id, work[1].message_id);
    assert_eq!(work[0].closed, vec![first_id]);
    assert_eq!(work[1].closed, vec![second_id]);
    drop(work);
    ledger
        .lock()
        .unwrap()
        .apply("source-complete", vec![], vec!["source".into()])
        .unwrap();
    assert!(ledger.lock().unwrap().idle());
    assert!(!second_context.state.lock().unwrap().work_incomplete);
    second_context.retire_remote_idle(true).unwrap();
}

#[test]
fn engine_shutdown_physically_retires_remote_with_completed_work_failure_signal() {
    let fixture = Fixture::new("shutdown-after-mm-failure");
    let failing = Arc::new(AtomicBool::new(true));
    let fail = failing.clone();
    fixture
        .context
        .register_idle_releaser(Arc::new(move |complete| {
            complete(if fail.load(Ordering::Acquire) {
                Err(Error::Runtime("MM release not acknowledged".into()))
            } else {
                Ok(())
            });
            Ok(())
        }))
        .unwrap();
    fixture.context.acquire_activity("control").unwrap();
    fixture.context.mark_resource_activity();
    fixture
        .engine
        .receive_owned(fixture.data(0), PARTIAL, "failed-before-shutdown")
        .unwrap();
    fixture.context.cancel("cancelled");
    fixture.context.release_activity("control").unwrap();
    wait(fixture.context.wait_remote_idle());
    assert!(fixture.context.state.lock().unwrap().work_incomplete);
    failing.store(false, Ordering::Release);
    fixture.context.retry_idle_release();
    assert_eq!(wait(fixture.context.wait_resource_release()), Some(Ok(())));
    assert!(
        fixture.context.state.lock().unwrap().work_incomplete,
        "recovery preserves the actual historical failure signal"
    );
    assert_eq!(wait(fixture.engine.close()), Ok(()));
    assert_eq!(fixture.context.diagnostic_state()["drained"], json!(true));
    assert!(fixture
        .engine
        .context_for_request(&fixture.context.request)
        .is_none());
}

#[test]
fn fence_observes_mm_failure_started_after_live_activity_drains() {
    let fixture = Fixture::new("fence-before-idle-mm");
    fixture
        .context
        .register_idle_releaser(Arc::new(|complete| {
            complete(Err(Error::Runtime(
                "remote MM release not acknowledged".into(),
            )));
            Ok(())
        }))
        .unwrap();
    {
        let mut state = fixture.context.state.lock().unwrap();
        state.resource_epoch = 1;
        state.work_inputs.insert("accepted-reader".into());
        state.lifecycle.activity.acquire("live-reader", 1).unwrap();
    }
    let batch = WorkBatch {
        request: fixture.context.request.clone(),
        message_id: "fence-late-mm".into(),
        opened: vec![],
        closed: vec![],
        terminal_status: Some(TerminalStatus::Cancelled),
        reason: "cancelled".into(),
    };
    let mut fence = Box::pin(fixture.engine.receive_work_async(batch));
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut cx = Context::from_waker(&waker);
    assert!(fence.as_mut().poll(&mut cx).is_pending());
    assert!(
        fixture
            .context
            .state
            .lock()
            .unwrap()
            .idle_release_result
            .is_none(),
        "live reader must defer the MM epoch until after the fence starts"
    );
    fixture
        .context
        .state
        .lock()
        .unwrap()
        .lifecycle
        .activity
        .release("live-reader", 1)
        .unwrap();
    fixture.context.maybe_finish();
    let error = wait(fence).unwrap_err();
    assert!(error
        .to_string()
        .contains("remote MM release not acknowledged"));
    assert!(!fixture
        .context
        .state
        .lock()
        .unwrap()
        .failed_work_batches
        .is_empty());
    assert!(
        fixture.transport.work.lock().unwrap().is_empty(),
        "failed physical MM cleanup must never acknowledge its causal token"
    );
    fixture
        .context
        .register_idle_releaser(Arc::new(|complete| {
            complete(Ok(()));
            Ok(())
        }))
        .unwrap();
    fixture.context.retry_idle_release();
    wait(fixture.context.wait_resource_release())
        .unwrap()
        .unwrap();
    wait(fixture.engine.close()).unwrap();
}

#[test]
fn production_prepared_frames_cross_u64_with_unique_ordered_token_ids() {
    let fixture = Fixture::new("large-emitted-ordinal");
    let counter = crate::protocol::index::IndexCounter::new(Index::from(u64::MAX - 1));
    let mut events = vec![];
    for _ in 0..3 {
        let frame = fixture
            .context
            .prepare_yield(
                "producer",
                ROOT,
                &[],
                counter.fetch_increment(),
                json!({"request":1}).as_object().unwrap().clone(),
                &[],
                &[],
            )
            .unwrap();
        assert_eq!(frame.deliveries.len(), 1);
        let Event::DataEvent(event) = &frame.deliveries[0].0.event else {
            panic!()
        };
        event.validate().unwrap();
        events.push(event.clone());
    }
    assert_eq!(events[0].path[0].yield_ordinal(), u64::MAX - 1);
    assert_eq!(events[1].path[0].yield_ordinal(), u64::MAX);
    assert_eq!(
        events[2].path[0].yield_ordinal().to_string(),
        "18446744073709551616"
    );
    assert_eq!(
        events
            .iter()
            .map(|event| &event.event_id)
            .collect::<HashSet<_>>()
            .len(),
        3
    );
    assert_eq!(
        events
            .iter()
            .map(|event| &event.delivery_id)
            .collect::<HashSet<_>>()
            .len(),
        3
    );
    assert_eq!(
        crate::protocol::ordering::compare_paths(&events[0].path, &events[1].path),
        crate::protocol::ordering::PathOrder::Before
    );
    assert_eq!(
        crate::protocol::ordering::compare_paths(&events[1].path, &events[2].path),
        crate::protocol::ordering::PathOrder::Before
    );
    for event in events {
        let wire = crate::protocol::codec::event_to_wire(&Event::DataEvent(event.clone())).unwrap();
        assert_eq!(
            crate::protocol::codec::event_from_wire(&wire).unwrap(),
            Event::DataEvent(event)
        );
    }
    wait(fixture.engine.close()).unwrap();
}

#[test]
fn dropping_idle_retirement_observer_preserves_native_physical_owner() {
    let fixture = Fixture::new("owned-idle-retirement");
    fixture.partial();
    let releases = fixture.release_counter();
    fixture.context.mark_resource_activity();
    let proceed = Arc::new(Gate::default());
    let _open = OpenOnDrop(proceed.clone());
    *fixture.transport.flush_gate.lock().unwrap() = Some(proceed.clone());
    let observation = fixture.context.retire_remote_idle_future(true).unwrap();
    fixture.transport.flushed.wait().unwrap();
    assert!(!observation.is_ready());
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    drop(observation);
    proceed.open();
    fixture.transport.retired.wait().unwrap();
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert!(fixture.engine.context_for_request(&fixture.context.request).is_none());
}

#[test]
fn role_cancellation_retires_remote_without_waiting_for_idle_ttl() {
    use crate::roles::{graph_call::LocalGraphControl, service::RoleAdmission,
        hooks::ActiveCancelInterfaces, lease_boundary::RoleLeaseBoundary,
        cancel_coordinator::CancelSpec};
    let fixture = Fixture::new("cancel-remote-retirement");
    let allowed = Arc::new(Gate::default());
    let _open = OpenOnDrop(allowed.clone());
    *fixture.transport.flush_gate.lock().unwrap() = Some(allowed.clone());
    let admission = RoleAdmission::new(1, 8, true);
    admission.open().unwrap();
    let local = LocalGraphControl::new(admission, ActiveCancelInterfaces::new("worker", None),
        RoleLeaseBoundary::new().unwrap(), None);
    local.add_engine(fixture.engine.clone()).unwrap();
    let request = fixture.context.request.clone();
    let (completed, completion) = std::sync::mpsc::channel();
    let cancelling = thread::spawn(move || {
        completed.send(wait(local.cancel(CancelSpec {release_session:false,
            session_id: request.session_id().into(), gc_id: Some(request.gc_id().into()),
            cancel_id: "cancel".into(), reason: "user cancel".into(), wait: true, timeout_s: 30.,
        }))).unwrap();
    });
    fixture.transport.flushed.wait().unwrap();
    assert!(completion.try_recv().is_err(), "cancel must join the physical flush");
    let data = fixture.data(0);
    let mut waiting = Box::pin(fixture.transport.registry.dispatch_scoped_async(&data, PARTIAL, GRAPH, None, None, 0));
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    assert!(waiting.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
    drop(waiting);
    allowed.open();
    completion.recv_timeout(DEADLINE).unwrap().unwrap();
    cancelling.join().unwrap();
    assert!(fixture.engine.context_for_request(&fixture.context.request).is_none());
    assert!(fixture.context.wait_drained().is_ready());
}

#[test]
fn identical_remote_failures_keep_distinct_physical_result_owners() {
    let first = Fixture::new("identical-remote-failure");
    let second = Fixture::new("identical-remote-failure");
    first.context.fail("same upstream parsing error".into());
    second.context.fail("same upstream parsing error".into());
    first.context.fail("same upstream parsing error".into());
    let first_errors: Vec<_> = first.transport.results.lock().unwrap().iter()
        .filter(|event| event.kind == ResultKind::Error).cloned().collect();
    let second_errors: Vec<_> = second.transport.results.lock().unwrap().iter()
        .filter(|event| event.kind == ResultKind::Error).cloned().collect();
    assert_eq!(first_errors.len(), 1, "one context must publish failure only once");
    assert_eq!(second_errors.len(), 1);
    assert_eq!(first_errors[0].request, second_errors[0].request);
    assert_eq!(first_errors[0].error, second_errors[0].error);
    assert_ne!(first_errors[0].result_id, second_errors[0].result_id,
        "independent failures must not collide at the result owner's physical delivery fence");
    wait(first.engine.close()).unwrap();
    wait(second.engine.close()).unwrap();
}

#[test]
fn remote_close_cannot_confirm_a_release_failure_after_an_existing_finalizer_flight() {
    for explicit in [false, true] {
        let fixture = Fixture::new("release-failure-after-finalizer");
        fixture.context.run_tail_finalizers();
        // The old finalizer snapshot succeeded; a subsequent native release
        // observation must still participate in this retirement's proof.
        fixture.context.state.lock().unwrap().idle_release_result =
            Some(Err(Error::Runtime("native release not confirmed".into())));
        let first = if explicit {fixture.context.close_remote_physical()}
                    else {fixture.context.complete_remote_physical()};
        assert!(wait(first).unwrap().is_err());
        let second = fixture.context.complete_remote_physical();
        assert!(wait(second).unwrap().is_err());
        assert!(fixture.engine.context_for_request(&fixture.context.request).is_some());
        assert!(!*fixture.transport.retired.open.lock().unwrap(), "failed release reached retirement CAS");
        assert!(!fixture.context.state.lock().unwrap().drained);
    }
}
