//! Physical-reader equivalents of the old SDK-private fault-injection cases.
//! All transitions under test are production GraphCallContext/NativeTransport
//! transitions. Gates only substitute the external RPC/MM completion boundary.
use super::*;
use crate::graph::{
    compiler::compile_graph,
    model::{Dependency, Node, StructuredGraph},
};
use crate::transport::{
    network::NativeTransport, registry::HandlerRegistry, Endpoint,
};
use std::{
    future::Future,
    pin::Pin,
    sync::atomic::AtomicUsize,
    task::{Context, Poll, Wake, Waker},
    time::{Duration, Instant},
};

const ROOT: &str = "entry.graph_call.run";
const SOURCE: &str = "worker.interface.source";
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
                return Err(Error::Runtime("reader-contract gate timed out".into()));
            }
            open = self.ready.wait_timeout(open, remaining).unwrap().0;
        }
        Ok(())
    }
    fn is_open(&self) -> bool {
        *self.open.lock().unwrap()
    }
}
struct OpenOnDrop(Arc<Gate>);
impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
}
type Delivery = Arc<dyn Fn() -> Result<()> + Send + Sync>;
type Work = Arc<dyn Fn(WorkBatch) -> Result<()> + Send + Sync>;
type Fence = Arc<dyn Fn(&RequestKey, TerminalStatus) -> Result<()> + Send + Sync>;
struct FaultTransport {
    endpoint: Endpoint,
    data: Mutex<Option<Delivery>>,
    local: Mutex<Option<Delivery>>,
    work: Mutex<Option<Work>>,
    fence: Mutex<Option<Fence>>,
    sent: Mutex<Vec<String>>,
    announced: Mutex<Vec<WorkBatch>>,
    async_destination: Mutex<Option<Arc<dyn Fn() -> Pin<Box<dyn Future<Output=Result<String>> + Send>> + Send + Sync>>>,
    async_work: Mutex<Option<Arc<dyn Fn() -> ForwardFuture + Send + Sync>>>,
}
impl FaultTransport {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            endpoint: endpoint("peer", 9001),
            data: Mutex::new(None),
            local: Mutex::new(None),
            work: Mutex::new(None),
            fence: Mutex::new(None),
            sent: Mutex::new(vec![]),
            announced: Mutex::new(vec![]),
            async_destination: Mutex::new(None),
            async_work: Mutex::new(None),
        })
    }
}
impl super::transport_fixture::FaultTransport for FaultTransport {
    fn register_origin(&self, _: &Arc<GraphCallContext>, _: &str) -> Result<()> {
        Ok(())
    }
    fn destination(&self, _: &RequestKey, _: &str) -> Result<String> {
        Ok(serde_json::to_string(&self.endpoint).unwrap())
    }
    fn start_destination(&self, _: RequestKey, _: String)
        -> Option<Pin<Box<dyn Future<Output=Result<String>> + Send>>> {
        self.async_destination.lock().unwrap().as_ref().map(|callback| callback())
    }
    fn start_publish_work(&self, _: WorkBatch) -> Option<ForwardFuture> {
        self.async_work.lock().unwrap().as_ref().map(|callback| callback())
    }
    fn deliver(&self, _: Event, _: &str, work: &str) -> Result<()> {
        self.sent.lock().unwrap().push(work.into());
        let callback = self.data.lock().unwrap().clone();
        callback.map_or(Ok(()), |callback| callback())
    }
    fn deliver_local(&self, _: Event, _: &str, _: &Arc<GraphCallContext>) -> Result<()> {
        let callback = self.local.lock().unwrap().clone();
        callback.map_or(Ok(()), |callback| callback())
    }
    fn publish_result(&self, _: ResultEnvelope) -> Result<()> {
        Ok(())
    }
    fn publish_work(&self, batch: WorkBatch) -> Result<()> {
        self.announced.lock().unwrap().push(batch.clone());
        let callback = self.work.lock().unwrap().clone();
        callback.map_or(Ok(()), |callback| callback(batch))
    }
    fn flush(&self, _: &RequestKey) -> Result<()> {
        Ok(())
    }
    fn fence(&self, key: &RequestKey, status: TerminalStatus, _: &str) -> Result<()> {
        let callback = self.fence.lock().unwrap().clone();
        callback.map_or(Ok(()), |callback| callback(key, status))
    }
    fn mark_terminal(&self, _: &RequestKey, _: TerminalStatus) -> Result<()> {
        Ok(())
    }
}
fn endpoint(role: &str, port: u16) -> Endpoint {
    Endpoint {
        role: role.into(),
        instance_id: role.into(),
        boot_id: format!("{role}-boot"),
        ip: "127.0.0.1".into(),
        port: port.into(),
        ipc_path: String::new(),
        dp_idx: None,
    }
}
fn plan() -> Arc<CompiledGraph> {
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
    Arc::new(compile_graph(&graph).unwrap())
}
struct Fixture {
    _engine: ControlFlowEngine,
    context: Arc<GraphCallContext>,
}
impl Fixture {
    fn new(name: &str, remote: bool, transport: Option<Arc<dyn ExecutionTransport>>) -> Self {
        let engine = ControlFlowEngine::new(
            plan(),
            ForwardRegistry::new(),
            EngineOptions {
                graph_id: "reader-contract".into(),
                local_role: Some(if remote { "worker" } else { "entry" }.into()),
                worker_count: 4,
                ..Default::default()
            },
            transport,
        )
        .unwrap();
        let request = RequestKey::new("reader-contract", name).unwrap();
        let context = if remote {
            engine
                .bootstrap_remote_handler(request, SOURCE, "reader-contract", Fields::new())
                .unwrap()
        } else {
            // Match the old directly-constructed context before its source has
            // been scheduled. The public initializer prevents an unrelated
            // source activation from racing the injected delivery.
            let setup: ContextInitializer = Arc::new(|context| {
                let mut state = context.state.lock().unwrap();
                state.source_scheduled = true;
                state.started = true;
                state.inputs = None;
                Ok(())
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
            engine.context_for_request(&request).unwrap()
        };
        Self {
            _engine: engine,
            context,
        }
    }
}
fn data(context: &GraphCallContext, target: &str, ordinal: u64) -> Event {
    let identity = event_id("activation", ROOT, 0);
    let event = DataEvent {
        request: context.request.clone(),
        event_id: identity.clone(),
        delivery_id: delivery_id(&identity, "route", target, "group", "slot", ordinal),
        activation_id: "activation".into(),
        source_node: ROOT.into(),
        target_node: target.into(),
        route_id: "route".into(),
        group_id: "group".into(),
        slot_id: "slot".into(),
        path: vec![PathToken::new(ROOT, "activation", 0, &identity).unwrap()],
        payload: (Fields::new()).into(),
        order_lane_id: "lane".into(),
        predecessor_delivery_id: None,
        order_event_id: None,
        broadcast_ordinal: ordinal.into(),
        lease_id: None,
        user_meta: Fields::new().into(),
        framework_meta: Fields::new(),
        inline_settlements: Vec::new(),
        inline_lease_seals: Vec::new(),
        inline_lease_memberships: Vec::new(),
        inline_order_memberships: Vec::new(),
        inline_work_batch: None,
    };
    event.validate().unwrap();
    Event::DataEvent(event)
}
fn send_thread(
    context: &Arc<GraphCallContext>,
    target: &str,
    ordinal: u64,
) -> thread::JoinHandle<Result<()>> {
    let event = data(context, target, ordinal);
    let context = context.clone();
    let target = target.to_string();
    thread::spawn(move || wait(context.send_async(event, target)))
}
fn quarantine(context: &Arc<GraphCallContext>) -> Arc<AtomicUsize> {
    let calls = Arc::new(AtomicUsize::new(0));
    let observe = calls.clone();
    context
        .register_resource_uncertain(Arc::new(move |_| {
            observe.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }))
        .unwrap();
    calls
}
fn releases(context: &Arc<GraphCallContext>) -> Arc<AtomicUsize> {
    let calls = Arc::new(AtomicUsize::new(0));
    let observe = calls.clone();
    context
        .register_idle_releaser(Arc::new(move |complete| {
            observe.fetch_add(1, Ordering::SeqCst);
            complete(Ok(()));
            Ok(())
        }))
        .unwrap();
    calls
}

#[test]
fn owner_can_fence_a_reader_before_quiescent_work_publication() {
    let transport = FaultTransport::new();
    let fixture = Fixture::new("owner-early-fence", false, Some(transport.clone()));
    let context = &fixture.context;
    let reading = Arc::new(Gate::default());
    let fenced = Arc::new(Gate::default());
    let drained = Arc::new(Gate::default());
    let fence_done = Arc::new(Gate::default());
    let _release = OpenOnDrop(drained.clone());
    let (start, end) = (reading.clone(), drained.clone());
    *transport.data.lock().unwrap() = Some(Arc::new(move || {
        start.open();
        end.wait()
    }));
    let (start, end, done) = (fenced.clone(), drained.clone(), fence_done.clone());
    *transport.fence.lock().unwrap() = Some(Arc::new(move |_, status| {
        assert_eq!(status, TerminalStatus::Cancelled);
        start.open();
        let result = end.wait();
        done.open();
        result
    }));
    let delivery = send_thread(context, "peer", 0);
    reading.wait().unwrap();
    // Native origins register their physical work directly, rather than keep
    // a separate Python _work_outputs buffer until quiescence.
    assert_eq!(transport.sent.lock().unwrap().len(), 1);
    assert_eq!(context.state.lock().unwrap().work.pending().len(), 2);
    assert!(context
        .state
        .lock()
        .unwrap()
        .work
        .pending()
        .contains("source"));
    context.cancel("stop reader");
    fenced.wait().unwrap();
    assert!(!delivery.is_finished());
    assert!(!context.state.lock().unwrap().resource_uncertain);
    drained.open();
    delivery.join().unwrap().unwrap();
    fence_done.wait().unwrap();
    assert!(context.cancellation.is_cancelled());
    assert!(!context.state.lock().unwrap().resource_uncertain);
}

#[test]
fn remote_concurrent_deliveries_wait_for_one_destination_announcement() {
    let transport = FaultTransport::new();
    let fixture = Fixture::new("remote-single-announcement", true, Some(transport.clone()));
    let context = &fixture.context;
    let announcing = Arc::new(Gate::default());
    let registered = Arc::new(Gate::default());
    let _release = OpenOnDrop(registered.clone());
    let (start, end) = (announcing.clone(), registered.clone());
    *transport.work.lock().unwrap() = Some(Arc::new(move |_| {
        start.open();
        end.wait()
    }));
    let registered_check = registered.clone();
    *transport.data.lock().unwrap() = Some(Arc::new(move || {
        assert!(registered_check.is_open());
        Ok(())
    }));
    let first = send_thread(context, "peer", 0);
    announcing.wait().unwrap();
    let flight = context
        .state
        .lock()
        .unwrap()
        .work_announcements
        .values()
        .next()
        .unwrap()
        .clone();
    let second = send_thread(context, "peer", 1);
    let deadline = Instant::now() + DEADLINE;
    let mut announcement = flight.result.lock().unwrap();
    while flight.observers.load(Ordering::SeqCst) == 0 {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            !remaining.is_zero(),
            "second delivery never joined the actual announcement flight"
        );
        announcement = flight
            .ready
            .wait_timeout(announcement, remaining)
            .unwrap()
            .0;
    }
    assert!(announcement.is_none());
    drop(announcement);
    assert!(transport.sent.lock().unwrap().is_empty());
    assert!(!first.is_finished());
    assert!(!second.is_finished());
    registered.open();
    first.join().unwrap().unwrap();
    second.join().unwrap().unwrap();
    wait(context.send_async(data(context, "peer", 2), "peer".into())).unwrap();
    let announcements = transport.announced.lock().unwrap();
    let sent = transport.sent.lock().unwrap();
    assert_eq!(announcements.len(), 1);
    assert_eq!(announcements[0].opened.len(), 1);
    let announced = &announcements[0].opened[0];
    assert!(sent.contains(announced));
    // Independent native threads can enter DATA in either order after the
    // same ACK. The announcement must still name the first prepared DATA.
    let identity: Value = serde_json::from_str(announced).unwrap();
    assert_eq!(
        identity[3],
        Value::String(data(context, "peer", 0).message_id().to_owned())
    );
    let state = context.state.lock().unwrap();
    assert_eq!(state.work_outputs.len(), 3);
    assert_eq!(state.work_announcements.len(), 1);
    assert!(state
        .work_announcements
        .values()
        .all(|flight| matches!(&*flight.result.lock().unwrap(), Some(Ok(())))));
}

#[test]
fn owner_discovers_remote_next_hop_before_its_reader_finishes() {
    let owner_transport = FaultTransport::new();
    let owner = Fixture::new("discovered-reader", false, Some(owner_transport.clone()));
    let transport = FaultTransport::new();
    let sender = Fixture::new("discovered-reader", true, Some(transport.clone()));
    let peer = transport.endpoint.clone();
    let network = Arc::new(
        NativeTransport::new(
            endpoint("entry", 9000),
            Arc::new(
                HandlerRegistry::new(Duration::from_secs(300)).unwrap(),
            ),
            Arc::new({
                let peer = peer.clone();
                move |_: &RequestKey, _: &str| Ok(peer.clone())
            }),
            DEADLINE,
        )
        .unwrap(),
    );
    let (engine, registry) = (owner._engine.clone(), network.clone());
    *transport.work.lock().unwrap() = Some(Arc::new(move |batch| {
        registry.register_work_destinations(&batch.request, &batch.opened)?;
        engine.receive_work(batch)
    }));
    let reading = Arc::new(Gate::default());
    let fenced = Arc::new(Gate::default());
    let drained = Arc::new(Gate::default());
    let fence_done = Arc::new(Gate::default());
    let _release = OpenOnDrop(drained.clone());
    let (start, end) = (reading.clone(), drained.clone());
    *transport.data.lock().unwrap() = Some(Arc::new(move || {
        start.open();
        end.wait()
    }));
    let (registry, start, end, done) = (
        network.clone(),
        fenced.clone(),
        drained.clone(),
        fence_done.clone(),
    );
    *owner_transport.fence.lock().unwrap() = Some(Arc::new(move |request, status| {
        assert_eq!(status, TerminalStatus::Cancelled);
        assert!(registry.peers(request).contains(&peer));
        start.open();
        let result = end.wait();
        done.open();
        result
    }));
    let delivery = send_thread(&sender.context, "peer", 0);
    reading.wait().unwrap();
    assert_eq!(sender.context.state.lock().unwrap().work_outputs.len(), 1);
    assert!(!delivery.is_finished());
    assert_eq!(owner.context.state.lock().unwrap().work.pending().len(), 2);
    assert_eq!(network.peers(&owner.context.request).len(), 1);
    owner.context.cancel("cancel downstream reader");
    fenced.wait().unwrap();
    sender.context.cancellation.cancel();
    assert!(!delivery.is_finished());
    drained.open();
    delivery.join().unwrap().unwrap();
    fence_done.wait().unwrap();
    assert!(!sender.context.state.lock().unwrap().resource_uncertain);
}

#[test]
fn returning_data_to_graph_owner_needs_no_destination_announcement() {
    let transport = FaultTransport::new();
    let fixture = Fixture::new("return-owner", true, Some(transport.clone()));
    let context = &fixture.context;
    *transport.work.lock().unwrap() = Some(Arc::new(|_| {
        panic!("graph owner needs no destination announcement")
    }));
    wait(context.send_async(data(context, ROOT, 0), ROOT.into())).unwrap();
    let sent = transport.sent.lock().unwrap();
    assert_eq!(sent.len(), 1);
    let state = context.state.lock().unwrap();
    assert_eq!(state.work_outputs, AHashSet::from([sent[0].clone()]));
    assert!(state.work_announcements.is_empty());
}

fn cancelled_delivery(remote: bool, pending: bool) {
    let transport = FaultTransport::new();
    let fixture = Fixture::new(
        &format!("cancelled-{remote}-{pending}"),
        remote,
        Some(transport.clone()),
    );
    let context = &fixture.context;
    let release = releases(context);
    let quarantined = quarantine(context);
    // These are the two production transport outcomes: definite rejection
    // before reader admission, and an unanswered delivery with unknown reader.
    let error = if pending {
        Error::RpcTimeout("response_wait: pending delivery".into())
    } else {
        Error::RpcBusy("role_busy: no admitted reader".into())
    };
    let expected = error.clone();
    *transport.data.lock().unwrap() = Some(Arc::new(move || Err(error.clone())));
    context.mark_resource_activity();
    assert_eq!(
        wait(context.send_async(data(context, "peer", 0), "peer".into())),
        Err(expected)
    );
    context.maybe_release_idle();
    let state = context.state.lock().unwrap();
    if pending {
        assert_eq!(release.load(Ordering::SeqCst), 0);
        assert_eq!(quarantined.load(Ordering::SeqCst), 1);
        assert!(state.resource_uncertain);
        assert!(state.work_outputs.is_disjoint(&state.work_inputs));
        if !remote {
            let work = transport.sent.lock().unwrap()[0].clone();
            assert!(state.work.pending().contains(&work));
        }
    } else {
        assert_eq!(release.load(Ordering::SeqCst), 1);
        assert_eq!(quarantined.load(Ordering::SeqCst), 0);
        assert!(!state.resource_uncertain);
        assert!(state.work_outputs.is_subset(&state.work_inputs));
        if !remote {
            let work = transport.sent.lock().unwrap()[0].clone();
            assert!(!state.work.pending().contains(&work));
            assert!(state.work.snapshot()["closed"]
                .as_array()
                .unwrap()
                .contains(&Value::String(work)));
        }
    }
}
#[test]
fn cancelled_delivery_local_rejected() {
    cancelled_delivery(false, false)
}
#[test]
fn cancelled_delivery_remote_rejected() {
    cancelled_delivery(true, false)
}
#[test]
fn cancelled_delivery_local_pending() {
    cancelled_delivery(false, true)
}
#[test]
fn cancelled_delivery_remote_pending() {
    cancelled_delivery(true, true)
}

fn same_owner_failure(cancelled: bool) {
    let transport = FaultTransport::new();
    let fixture = Fixture::new(
        &format!("same-owner-{cancelled}"),
        false,
        Some(transport.clone()),
    );
    let context = &fixture.context;
    let release = releases(context);
    let quarantined = quarantine(context);
    context.mark_resource_activity();
    let error = if cancelled {
        Error::RpcTimeout("delivery_wait: pending reader".into())
    } else {
        Error::Runtime("input resource acquisition failed: reader unknown".into())
    };
    let expected = error.clone();
    *transport.local.lock().unwrap() = Some(Arc::new(move || Err(error.clone())));
    assert_eq!(wait(context.send_async(data(context, ROOT, 0), ROOT.into())), Err(expected));
    {
        let state = context.state.lock().unwrap();
        assert!(state.resource_uncertain);
        assert_eq!(quarantined.load(Ordering::SeqCst), 1);
        assert!(state.work_outputs.is_empty());
        assert!(state.work_inputs.is_empty());
    }
    context.maybe_release_idle();
    assert_eq!(release.load(Ordering::SeqCst), 0);
}
#[test]
fn same_owner_delivery_failure_quarantines() {
    same_owner_failure(false)
}
#[test]
fn same_owner_cancelled_delivery_quarantines() {
    same_owner_failure(true)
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
    let mut cx = Context::from_waker(&waker);
    let mut future = Box::pin(future);
    let deadline = Instant::now() + DEADLINE;
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "native observer timed out");
        thread::park_timeout(remaining);
    }
}
fn inbound_wait(outcome: &str) {
    let fixture = Fixture::new(&format!("inbound-{outcome}"), false, None);
    let context = &fixture.context;
    let completion = Arc::new(Mutex::new(None::<IdleCompletion>));
    let physical_done = Arc::new(AtomicBool::new(false));
    let (slot, done) = (completion.clone(), physical_done.clone());
    context
        .register_idle_releaser(Arc::new(move |complete| {
            let done = done.clone();
            *slot.lock().unwrap() = Some(Box::new(move |result| {
                complete(result);
                done.store(true, Ordering::SeqCst);
            }));
            Ok(())
        }))
        .unwrap();
    context.mark_resource_activity();
    context.maybe_release_idle();
    assert!(context.state.lock().unwrap().idle_releasing);
    context.state.lock().unwrap().lifecycle.close_source();
    // The original case invokes the SDK helper, which observes an epoch
    // failure without reporting a new graph failure. Production receive uses
    // the separate fail-on-error admission boundary.
    let (guard, mut admission) = context.begin_inbound_observer("inbound").unwrap();
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    assert!(matches!(
        Pin::new(&mut admission).poll(&mut Context::from_waker(&waker)),
        Poll::Pending
    ));
    {
        let state = context.state.lock().unwrap();
        assert_eq!(
            state.lifecycle.activity.counts(),
            &ahash::AHashMap::from([("inbound".into(), 1)])
        );
        assert_eq!(state.inbound_delivery_depth, 0);
        assert!(!state.lifecycle.activity.idle());
    }
    if outcome == "cancelled" {
        drop(admission);
        {
            let state = context.state.lock().unwrap();
            assert_eq!(state.inbound_delivery_depth, 0);
            assert!(state.lifecycle.activity.counts().is_empty());
            assert!(state.idle_releasing);
        }
        assert!(!physical_done.load(Ordering::SeqCst));
        // A second observer remains attached to the same physical epoch.
        let another = context.wait_resource_release();
        completion.lock().unwrap().take().unwrap()(Ok(()));
        assert!(wait(another).unwrap().is_ok());
    } else {
        completion.lock().unwrap().take().unwrap()(if outcome == "failed" {
            Err(Error::Runtime("release failed".into()))
        } else {
            Ok(())
        });
        let result = wait(admission);
        if outcome == "failed" {
            assert!(result.unwrap_err().to_string().contains("release failed"));
            assert_eq!(context.state.lock().unwrap().inbound_delivery_depth, 0);
        } else {
            result.unwrap();
            assert_eq!(context.state.lock().unwrap().inbound_delivery_depth, 1);
            guard.finish().unwrap();
        }
    }
    let state = context.state.lock().unwrap();
    assert!(state.lifecycle.activity.counts().is_empty());
    assert_eq!(state.inbound_delivery_depth, 0);
    assert!(!state.idle_releasing);
    assert!(physical_done.load(Ordering::SeqCst));
}
#[test]
fn inbound_previous_release_success_is_live_activity() {
    inbound_wait("success")
}
#[test]
fn inbound_previous_release_failure_is_live_activity() {
    inbound_wait("failed")
}
#[test]
fn inbound_previous_release_observer_cancellation_is_live_activity() {
    inbound_wait("cancelled")
}

#[test]
fn active_idle_release_does_not_wait_for_coordinator_lock() {
    let fixture = Fixture::new("active-idle-precheck", false, None);
    let context = &fixture.context;
    let calls = releases(context);
    context.mark_resource_activity();
    context.state.lock().unwrap().lifecycle.activity.acquire("test-active", 1).unwrap();
    let coordinator = context.coordinators.values().next().expect("fixture coordinator");
    let guard = coordinator.runtime.lock().unwrap();
    let (done, completed) = std::sync::mpsc::channel();
    let owner = context.clone();
    let worker = thread::spawn(move || {
        owner.maybe_release_idle();
        done.send(()).unwrap();
    });
    // Keep the reducer unavailable until the call returns. On regression,
    // release it before asserting so no blocked worker survives the test.
    let result = completed.recv_timeout(DEADLINE);
    drop(guard);
    worker.join().unwrap();
    assert!(result.is_ok(), "active release attempted to lock a coordinator");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    context.state.lock().unwrap().lifecycle.activity.release("test-active", 1).unwrap();
    context.maybe_release_idle();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn async_destination_c32_and_announcement_wait_without_blocking_workers() {
    let transport = FaultTransport::new();
    let fixture = Fixture::new("async-routing", true, Some(transport.clone()));
    let (destinations, selected) = std::sync::mpsc::channel();
    *transport.async_destination.lock().unwrap() = Some(Arc::new(move || {
        let (ready, done) = promise();
        destinations.send(ready).unwrap();
        Box::pin(async move { done.await.unwrap() })
    }));
    let (work, announcement) = std::sync::mpsc::channel();
    *transport.async_work.lock().unwrap() = Some(Arc::new(move || {
        let (ready, done) = promise();
        work.send(ready).unwrap();
        Box::pin(async move { done.await.unwrap() })
    }));
    let (complete, results) = std::sync::mpsc::channel();
    for index in 0..32 {
        let context = fixture.context.clone();
        let complete = complete.clone();
        crate::support::task::Task::spawn_background(async move {
            let result = context.prepare_send_async(data(&context, "peer", index), "peer", false, None).await;
            complete.send(result).unwrap();
        });
    }
    let routes: Vec<_> = (0..32).map(|_| selected.recv_timeout(DEADLINE).unwrap()).collect();
    assert!(results.try_recv().is_err());
    let address = serde_json::to_string(&transport.endpoint).unwrap();
    for ready in routes { ready.resolve(Ok(address.clone())); }
    let ready = announcement.recv_timeout(DEADLINE).unwrap();
    assert!(results.try_recv().is_err(), "DATA ownership passed before work ACK");
    ready.resolve(Ok(()));
    for _ in 0..32 { assert!(results.recv_timeout(DEADLINE).unwrap().is_ok()); }
    assert!(announcement.try_recv().is_err(), "duplicate work announcement");
    assert_eq!(fixture.context.state.lock().unwrap().work_outputs.len(), 32);
}

#[test]
fn dropping_announcement_observer_keeps_physical_owner_for_other_senders() {
    let transport = FaultTransport::new();
    let fixture = Fixture::new("announcement-observer", true, Some(transport.clone()));
    let (work, announcement) = std::sync::mpsc::channel();
    *transport.async_work.lock().unwrap() = Some(Arc::new(move || {
        let (ready, done) = promise();
        work.send(ready).unwrap();
        Box::pin(async move { done.await.unwrap() })
    }));
    let erased: Arc<dyn ExecutionTransport> = transport;
    let mut abandoned = Box::pin(fixture.context.announce_work_async(&erased,"peer","address","first",false));
    struct Noop;
    impl Wake for Noop { fn wake(self: Arc<Self>) {} }
    let waker = Waker::from(Arc::new(Noop));
    assert!(abandoned.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
    let ready = announcement.recv_timeout(DEADLINE).unwrap();
    drop(abandoned);
    ready.resolve(Ok(()));
    crate::support::task::block_on(fixture.context.announce_work_async(&erased,"peer","address","second",false)).unwrap();
    assert!(announcement.try_recv().is_err());
}

#[test]
fn unacquired_input_proof_requires_the_original_live_context_generation() {
    let fixture=Fixture::new("preflight-generation",false,None);
    let context=&fixture.context;
    let Event::DataEvent(event)=data(context,ROOT,0) else {unreachable!()};
    let reject=||context.reject_unacquired_input(&event.request,&event.delivery_id,&event.target_node,"native preflight failed".into());
    assert!(matches!(reject(),Error::DeliveryRejected(_)));
    assert!(matches!(context.reject_unacquired_input(&RequestKey::new("other","request").unwrap(),&event.delivery_id,ROOT,"wrong request".into()),Error::Runtime(_)));
    assert!(matches!(context.reject_unacquired_input(&event.request,"",ROOT,"missing delivery".into()),Error::Runtime(_)));
    assert!(matches!(context.reject_unacquired_input(&event.request,&event.delivery_id,"unbound.node","wrong target".into()),Error::Runtime(_)));
    let replacement=Fixture::new("preflight-generation",false,None);
    let engine=context.engine().unwrap();
    engine.state.write().unwrap().contexts.insert(context.request.clone(),replacement.context.clone());
    engine.index_context(&context.request, &replacement.context);
    assert!(matches!(reject(),Error::Runtime(_)),"an old proof must not bind a replacement generation");
    engine.state.write().unwrap().contexts.insert(context.request.clone(),context.clone());
    engine.index_context(&context.request, &context);
}

#[test]
fn unacquired_same_owner_input_keeps_the_original_mm_completion_fence() {
    let transport=FaultTransport::new();
    let fixture=Fixture::new("preflight-drain",false,Some(transport.clone()));
    let context=&fixture.context;let quarantined=quarantine(context);
    let owner=Arc::downgrade(context);
    let Event::DataEvent(event)=data(context,ROOT,0) else {unreachable!()};
    let (request,delivery,target)=(event.request.clone(),event.delivery_id.clone(),event.target_node.clone());
    *transport.local.lock().unwrap()=Some(Arc::new(move ||Err(owner.upgrade().unwrap()
        .reject_unacquired_input(&request,&delivery,&target,"partial global preflight".into()))));
    let release=Arc::new(Mutex::new(None::<IdleCompletion>));
    let saved=release.clone();let entered=Arc::new(Gate::default());let observed=entered.clone();
    context.register_idle_releaser(Arc::new(move |complete| {
        *saved.lock().unwrap()=Some(complete);observed.open();Ok(())
    })).unwrap();
    context.mark_resource_activity();
    assert!(matches!(wait(context.send_async(Event::DataEvent(event),ROOT.into())),Err(Error::DeliveryRejected(_))));
    context.maybe_release_idle();entered.wait().unwrap();
    let completion=context.wait_resource_release();
    assert!(!completion.is_ready(),"a no-reader receipt is not the request's physical IO completion");
    assert_eq!(quarantined.load(Ordering::SeqCst),0);
    release.lock().unwrap().take().unwrap()(Err(Error::Runtime("original MM cleanup failed".into())));
    assert!(matches!(wait(completion),Some(Err(Error::Runtime(reason))) if reason.contains("MM cleanup failed")));
    assert!(context.state.lock().unwrap().idle_release_result.as_ref().unwrap().is_err());
}

#[test]
fn sibling_origin_piggyback_orders_origin_ack_before_peer_send_and_aborts_on_origin_failure() {
    struct PiggybackTransport {
        origin_ep: Endpoint,
        peer_ep: Endpoint,
        fail_origin: AtomicBool,
        events: Mutex<Vec<(String, Option<WorkBatch>)>>,
        publish_work_calls: AtomicUsize,
    }
    impl ExecutionTransport for PiggybackTransport {
        fn register_origin(&self, _: &Arc<GraphCallContext>, _: &str) -> Result<()> { Ok(()) }
        fn register_remote(&self, _: &Arc<GraphCallContext>, _: &str) -> Result<()> { Ok(()) }
        fn context_registration(self: Arc<Self>, _: String) -> ContextInitialization {
            ContextInitialization::Native(Arc::new(|_| Ok(())))
        }
        fn try_resolve_destination_sync(
            &self,
            _: &Event,
            target: &str,
        ) -> Result<Option<(String, Endpoint)>> {
            let ep = if target == ROOT {
                self.origin_ep.clone()
            } else {
                self.peer_ep.clone()
            };
            Ok(Some((serde_json::to_string(&ep).unwrap(), ep)))
        }
        fn is_origin_endpoint(&self, _: &RequestKey, ep: &Endpoint) -> bool {
            ep.same_process(&self.origin_ep)
        }
        fn start_destination(
            self: Arc<Self>,
            _: RequestKey,
            target: String,
        ) -> Pin<Box<dyn Future<Output = Result<String>> + Send>> {
            let ep = if target == ROOT {
                self.origin_ep.clone()
            } else {
                self.peer_ep.clone()
            };
            Box::pin(async move { Ok(serde_json::to_string(&ep).unwrap()) })
        }
        fn start_delivery(
            self: Arc<Self>,
            event: Event,
            target: String,
            _: Option<String>,
            _: Arc<GraphCallContext>,
        ) -> ForwardFuture {
            let inline_work = match &event {
                Event::DataEvent(d) => d.inline_work_batch.clone(),
                _ => None,
            };
            let should_fail = target == ROOT && self.fail_origin.load(Ordering::SeqCst);
            self.events.lock().unwrap().push((target, inline_work));
            Box::pin(async move {
                if should_fail {
                    Err(Error::Runtime("origin delivery failed".into()))
                } else {
                    Ok(())
                }
            })
        }
        fn start_publish_result(self: Arc<Self>, _: ResultEnvelope) -> ForwardFuture {
            Box::pin(async { Ok(()) })
        }
        fn start_publish_work(self: Arc<Self>, _: WorkBatch) -> ForwardFuture {
            self.publish_work_calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(()) })
        }
        fn start_flush(self: Arc<Self>, _: RequestKey) -> ForwardFuture { Box::pin(async { Ok(()) }) }
        fn start_flush_remote_retirement(self: Arc<Self>, _: RequestKey) -> ForwardFuture { Box::pin(async { Ok(()) }) }
        fn start_fence(self: Arc<Self>, _: RequestKey, _: TerminalStatus, _: String) -> ForwardFuture { Box::pin(async { Ok(()) }) }
        fn start_begin_closing(self: Arc<Self>, _: RequestKey, _: TerminalStatus) -> ForwardFuture { Box::pin(async { Ok(()) }) }
        fn start_mark_terminal(self: Arc<Self>, _: RequestKey, _: TerminalStatus) -> ForwardFuture { Box::pin(async { Ok(()) }) }
        fn cleanup_request(&self, _: &RequestKey) -> Result<()> { Ok(()) }
    }

    // 1. Success path: origin receives inline_work_batch carrying peer's opened
    //    work_id BEFORE peer DATA is transmitted, with zero separate WorkBatch RPCs.
    let transport = Arc::new(PiggybackTransport {
        origin_ep: endpoint("entry", 9100),
        peer_ep: endpoint("audio_decoder", 9101),
        fail_origin: AtomicBool::new(false),
        events: Mutex::new(Vec::new()),
        publish_work_calls: AtomicUsize::new(0),
    });
    let fixture = Fixture::new("piggyback-ok", true, Some(transport.clone()));
    let context = &fixture.context;
    let draft = DraftFrame {
        deliveries: vec![
            (data(context, "audio_decoder.interface.decode", 0), "audio_decoder.interface.decode".into(), vec![], LeaseOutcome::Success),
            (data(context, ROOT, 0), ROOT.into(), vec![], LeaseOutcome::Success),
        ],
        roots: vec![],
        inline_incoming_seals: vec![],
        inline_work_eligible: false,
        ordinal: Index::ZERO,
        probe: None,
    };
    let frame = wait(context.prepare_frame_async(draft)).unwrap();
    assert_eq!(frame.deferred_announcements.len(), 1);
    wait(context.deliver_frame_async(frame)).unwrap();
    assert_eq!(transport.publish_work_calls.load(Ordering::SeqCst), 0);
    let log = transport.events.lock().unwrap();
    assert_eq!(log.len(), 2);
    assert_eq!(log[0].0, ROOT);
    let inline = log[0].1.as_ref().expect("origin DataEvent must carry inline work batch");
    assert_eq!(inline.opened.len(), 1);
    assert!(inline.opened[0].contains("audio_decoder.interface.decode"));
    assert_eq!(log[1].0, "audio_decoder.interface.decode");
    assert!(log[1].1.is_none());

    // 2. Origin failure path: peer DATA is never transmitted, deferred
    //    announcement flight is cleaned up, and work_incomplete is marked.
    let fail_transport = Arc::new(PiggybackTransport {
        origin_ep: endpoint("entry", 9100),
        peer_ep: endpoint("audio_decoder", 9101),
        fail_origin: AtomicBool::new(true),
        events: Mutex::new(Vec::new()),
        publish_work_calls: AtomicUsize::new(0),
    });
    let fail_fixture = Fixture::new("piggyback-fail", true, Some(fail_transport.clone()));
    let fail_ctx = &fail_fixture.context;
    let fail_draft = DraftFrame {
        deliveries: vec![
            (data(fail_ctx, "audio_decoder.interface.decode", 0), "audio_decoder.interface.decode".into(), vec![], LeaseOutcome::Success),
            (data(fail_ctx, ROOT, 0), ROOT.into(), vec![], LeaseOutcome::Success),
        ],
        roots: vec![],
        inline_incoming_seals: vec![],
        inline_work_eligible: false,
        ordinal: Index::ZERO,
        probe: None,
    };
    let fail_frame = wait(fail_ctx.prepare_frame_async(fail_draft)).unwrap();
    assert!(wait(fail_ctx.deliver_frame_async(fail_frame)).is_err());
    let fail_log = fail_transport.events.lock().unwrap();
    assert_eq!(fail_log.len(), 1);
    assert_eq!(fail_log[0].0, ROOT);
    let state = fail_ctx.state.lock().unwrap();
    assert!(state.work_announcements.is_empty());
    assert!(state.work_incomplete);
}
