//! Exact native equivalents for SDK-private fence Task fault injection.
//! Execution, Work waiters, quarantine and result publication are production
//! code. Only external fence ACKs and callback-worker occupancy are controlled here.
use super::*;
use crate::graph::{
    compiler::compile_graph,
    model::{Dependency, Node, StructuredGraph},
};
use std::{
    future::Future,
    sync::atomic::AtomicUsize,
    task::{Wake, Waker},
    time::{Duration, Instant},
};
const ROOT: &str = "entry.graph_call.run";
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
        let until = Instant::now() + DEADLINE;
        let mut open = self.open.lock().unwrap();
        while !*open {
            let remaining = until.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::Runtime("native fence test gate timed out".into()));
            }
            open = self.ready.wait_timeout(open, remaining).unwrap().0;
        }
        Ok(())
    }
}
struct Release(Arc<Gate>);
impl Drop for Release {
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
    let until = Instant::now() + DEADLINE;
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => {
                let remaining = until.saturating_duration_since(Instant::now());
                assert!(!remaining.is_zero(), "native fence observer timed out");
                thread::park_timeout(remaining);
            }
        }
    }
}
type FenceAck = Arc<dyn Fn() -> Result<()> + Send + Sync>;
type AsyncFence = Arc<dyn Fn() -> ForwardFuture + Send + Sync>;
struct Transport {
    owner: Mutex<Option<WeakControlFlowEngine>>,
    calls: AtomicUsize,
    fence_ack: Mutex<Option<FenceAck>>,
    async_fence: Mutex<Option<AsyncFence>>,
}
impl Transport {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            owner: Mutex::new(None),
            calls: AtomicUsize::new(0),
            fence_ack: Mutex::new(None),
            async_fence: Mutex::new(None),
        })
    }
}
impl super::transport_fixture::FaultTransport for Transport {
    fn register_origin(&self, context: &Arc<GraphCallContext>, _: &str) -> Result<()> {
        *self.owner.lock().unwrap() = Some(WeakControlFlowEngine {
            inner: context.engine.clone(),
        });
        Ok(())
    }
    fn destination(&self, _: &RequestKey, _: &str) -> Result<String> {
        Ok("peer".into())
    }
    fn deliver(&self, _: Event, _: &str, _: &str) -> Result<()> {
        Ok(())
    }
    fn publish_result(&self, result: ResultEnvelope) -> Result<()> {
        let engine = self
            .owner
            .lock()
            .unwrap()
            .as_ref()
            .and_then(WeakControlFlowEngine::upgrade)
            .ok_or_else(|| Error::Runtime("fence result owner stopped".into()))?;
        engine.receive_result(result)?;
        Ok(())
    }
    fn publish_work(&self, _: WorkBatch) -> Result<()> {
        Ok(())
    }
    fn flush(&self, _: &RequestKey) -> Result<()> {
        Ok(())
    }
    fn fence(&self, _: &RequestKey, _: TerminalStatus, _: &str) -> Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let callback = self.fence_ack.lock().unwrap().clone();
        callback.map_or(Ok(()), |callback| callback())
    }
    fn start_fence(&self, _: RequestKey, _: TerminalStatus, _: String) -> Option<ForwardFuture> {
        let callback = self.async_fence.lock().unwrap().clone()?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        Some(callback())
    }
    fn mark_terminal(&self, _: &RequestKey, _: TerminalStatus) -> Result<()> {
        Ok(())
    }
}
fn fixture(name: &str) -> (ControlFlowEngine, Arc<GraphCallContext>, Arc<Transport>) {
    let mut graph = StructuredGraph::default();
    graph.add_graph_call(Node::graph_call(
        "entry",
        "run",
        vec![vec![Dependency::external("request")]],
    ));
    graph.add_interface(Node::interface(
        "worker",
        "source",
        vec![vec![Dependency::new(ROOT, "request", "request")]],
    ));
    let transport = Transport::new();
    let engine = ControlFlowEngine::new(
        Arc::new(compile_graph(&graph).unwrap()),
        ForwardRegistry::new(),
        EngineOptions {
            graph_id: "native-fences".into(),
            local_role: Some("entry".into()),
            worker_count: 1,
            ..Default::default()
        },
        Some(transport.clone()),
    )
    .unwrap();
    let request = RequestKey::new("fence", name).unwrap();
    // The old test directly constructs a context rather than launching a
    // business source. Use the real prepared-context initializer to hold one
    // physical activity, with the source already completed.
    let setup: ContextInitializer = Arc::new(|context| {
        let mut state = context.state.lock().unwrap();
        state.source_scheduled = true;
        state.started = true;
        state.inputs = None;
        state.lifecycle.activity.acquire("activation", 1)?;
        state.lifecycle.close_source();
        GraphCallContext::record_work(&mut state, vec![], vec!["source".into()])
    });
    engine
        .start_graph_call_prepared(
            request.clone(),
            ROOT,
            vec![],
            Fields::new(),
            false,
            Some(setup),
        )
        .unwrap();
    let context = engine.context_for_request(&request).unwrap();
    (engine, context, transport)
}

fn finished_fence(worker_busy: bool) {
    let (engine, context, transport) = fixture(if worker_busy {
        "occupied-worker"
    } else {
        "executed"
    });
    let entered = Arc::new(Gate::default());
    let allowed = Arc::new(Gate::default());
    let _release = Release(allowed.clone());
    let mut release_fence = None;
    if worker_busy {
        let (ready, done) = promise();
        release_fence = Some(ready);
        let done = Mutex::new(Some(done));
        *transport.async_fence.lock().unwrap() = Some(Arc::new(move || {
            let done = done.lock().unwrap().take().expect("one physical fence");
            Box::pin(async move {done.await.unwrap()})
        }));
        let (start, end) = (entered.clone(), allowed.clone());
        engine
            .inner
            .control_pool
            .submit(Box::new(move || {
                start.open();
                end.wait().unwrap();
            }))
            .unwrap();
        entered.wait().unwrap();
    } else {
        let start = entered.clone();
        *transport.fence_ack.lock().unwrap() = Some(Arc::new(move || {
            start.open();
            Ok(())
        }));
    }
    context.cancel("cancelled");
    if worker_busy {
        // Native fence starts even when the callback worker is occupied.
        assert_eq!(
            context
                .state
                .lock()
                .unwrap()
                .lifecycle
                .activity
                .counts()
                .get("remote-fence"),
            Some(&1)
        );
        assert_eq!(transport.calls.load(Ordering::SeqCst), 1);
    } else {
        entered.wait().unwrap();
    }
    let calls = 1;
    context.cancel("cancelled again");
    let drained = context.wait_drained();
    let weak = Arc::downgrade(&context);
    let request = context.request.clone();
    context.release_activity("activation").unwrap();
    if let Some(release) = release_fence {release.resolve(Ok(()));}
    allowed.open();
    assert_eq!(wait(drained), Some(Ok(())));
    assert_eq!(transport.calls.load(Ordering::SeqCst), calls);
    assert!(engine.context_for_request(&request).is_none());
    drop(context);
    // Drain notification can precede the worker's final Arc drop. A real
    // following job is the completion barrier, avoiding a timing sleep.
    let (ready, done) = promise();
    engine
        .inner
        .control_pool
        .submit(Box::new(move || {
            ready.resolve(());
        }))
        .unwrap();
    assert_eq!(wait(done), Some(()));
    let (ready, done) = promise();
    engine
        .inner
        .tail_pool
        .submit(Box::new(move || {
            ready.resolve(());
        }))
        .unwrap();
    assert_eq!(wait(done), Some(()));
    assert!(
        weak.upgrade().is_none(),
        "completed or cancelled fence job retained its request context"
    );
    assert_eq!(
        transport.calls.load(Ordering::SeqCst),
        calls,
        "a completed fence must not resend"
    );
}
#[test]
fn finished_fence_execution_releases_owner_and_does_not_resend() {
    finished_fence(false);
}
#[test]
fn native_fence_bypasses_occupied_callback_worker_and_does_not_resend() {
    finished_fence(true);
}

#[test]
fn evented_fence_retains_physical_owner_without_holding_control_worker() {
    let (engine, context, transport) = fixture("evented-fence");
    let (started, entered) = promise();
    let (ack, completion) = promise();
    let scheduled = Arc::new(Mutex::new(Some((started, completion))));
    *transport.async_fence.lock().unwrap() = Some(Arc::new(move || {
        let (started, completion) = scheduled.lock().unwrap().take().unwrap();
        Box::pin(async move {
            started.resolve(());
            completion
                .await
                .unwrap_or_else(|| Err(Error::Runtime("physical fence owner disappeared".into())))
        })
    }));
    context.cancel("evented cancellation");
    assert_eq!(wait(entered), Some(()));
    let (ready, done) = promise();
    engine
        .inner
        .control_pool
        .submit(Box::new(move || {
            ready.resolve(());
        }))
        .unwrap();
    assert_eq!(
        wait(done),
        Some(()),
        "physical fence ACK must not hold the only control worker"
    );
    context.release_activity("activation").unwrap();
    let drained = context.wait_drained();
    assert!(!drained.is_ready());
    assert_eq!(
        context
            .state
            .lock()
            .unwrap()
            .lifecycle
            .activity
            .counts()
            .get("remote-fence"),
        Some(&1)
    );
    ack.resolve(Ok(()));
    assert_eq!(wait(drained), Some(Ok(())));
    assert_eq!(transport.calls.load(Ordering::SeqCst), 1);
    assert!(engine.context_for_request(&context.request).is_none());
}

#[test]
fn late_descendant_fence_failure_wakes_owner_waiting_for_work() {
    let (engine, context, transport) = fixture("late-descendant");
    let first_ack = Arc::new(Gate::default());
    let start = first_ack.clone();
    *transport.fence_ack.lock().unwrap() = Some(Arc::new(move || {
        start.open();
        Ok(())
    }));
    let first = json!(["accepted-peer", "", "peer", "first"]).to_string();
    let late = json!(["late-peer", "", "peer", "late"]).to_string();
    engine
        .receive_work(WorkBatch {
            request: context.request.clone(),
            message_id: "accepted".into(),
            opened: vec![first.clone()],
            closed: vec![],
            terminal_status: None,
            reason: String::new(),
        })
        .unwrap();
    let quarantined = Arc::new(Mutex::new(Vec::new()));
    let observed = quarantined.clone();
    context
        .register_resource_uncertain(Arc::new(move |reason| {
            observed.lock().unwrap().push(reason);
            Ok(())
        }))
        .unwrap();
    context.cancel("cancel with pending peer");
    first_ack.wait().unwrap();
    context.release_activity("activation").unwrap();
    let waiting = context.wait_work_idle(true);
    let finished = context.wait_finished();
    assert!(!waiting.is_ready());
    assert!(!finished.is_ready());
    *transport.fence_ack.lock().unwrap() = Some(Arc::new(|| {
        Err(Error::RpcConnection("late peer unavailable".into()))
    }));
    engine
        .receive_work(WorkBatch {
            request: context.request.clone(),
            message_id: "late-manifest".into(),
            opened: vec![late],
            closed: vec![first],
            terminal_status: None,
            reason: String::new(),
        })
        .unwrap();
    assert_eq!(wait(waiting), Some(()));
    let results = wait(finished).unwrap();
    assert_eq!(results.last().unwrap().kind, ResultKind::Error);
    assert!(context.state.lock().unwrap().work_incomplete);
    assert!(context.state.lock().unwrap().resource_uncertain);
    assert!(quarantined.lock().unwrap()[0].contains("late peer unavailable"));
    let drain = wait(context.wait_drained()).unwrap().unwrap_err();
    assert!(drain
        .to_string()
        .contains("remote resource drain unconfirmed"));
    assert_eq!(transport.calls.load(Ordering::SeqCst), 2);
}
