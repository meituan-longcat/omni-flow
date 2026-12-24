//! Session global-parameter leases with native deadlines and owned IO futures.
//!
//! A lease is distinct from a request's media/release generation. Stopping its
//! waiter never abandons a physical acquire or renew: the coordinator drains
//! that operation and releases any acquired MM owner before settling close.
use crate::protocol::RequestKey;
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    mpsc, Arc, Mutex,
};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DownstreamAddress {
    pub role: String,
    pub ip: String,
    pub service_port: i64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MmAddress {
    pub port: i64,
    pub ipc_path: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeaseSpec {
    pub request: RequestKey,
    pub param_names: Vec<String>,
    #[serde(default)]
    pub subscribers: Vec<Value>,
    #[serde(default)]
    pub downstream: Vec<DownstreamAddress>,
    #[serde(default = "default_ttl")]
    pub ttl_ms: i64,
}
fn default_ttl() -> i64 {
    60_000
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseAction {
    Acquire,
    Renew,
    Release,
}
impl LeaseAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Acquire => "acquire",
            Self::Renew => "renew",
            Self::Release => "release",
        }
    }
}
pub type LeaseFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;
pub trait LeaseBackend: Send + Sync + 'static {
    /// IO is always a native Future or an owner-loop business awaitable.
    fn lookup_mm_async<'a>(&'a self, _addresses: &'a [DownstreamAddress]) -> LeaseFuture<'a, Option<Vec<Option<MmAddress>>>> {
        Box::pin(async { Ok(None) })
    }
    fn apply_async<'a>(&'a self, action: LeaseAction, spec: &'a LeaseSpec, subscribers: &'a [Value]) -> LeaseFuture<'a, bool>;
    fn lease_lost_async(&self) -> LeaseFuture<'_, ()> {
        Box::pin(async { Ok(()) })
    }
    /// An injected asynchronous scope owns its renewal policy itself. The
    /// group still owns physical entry/exit and reverse-order rollback.
    fn externally_managed(&self) -> bool {
        false
    }
    fn cancel_acquire(&self) {}
    fn cancelled_renewal(&self, _error: &Error) -> bool {
        false
    }
    /// Ordinary release failures are logged by the boundary and suppressed.
    fn suppress_release_error(&self, _error: &Error) -> bool {
        true
    }
    fn release_failed(&self, _error: &Error) {}
}
pub trait LeaseBackendFactory: Send + Sync + std::any::Any {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED
    }
    fn enter_empty_scope(&self) -> bool {
        false
    }
    fn begin_exit(&self, _acquire_error: Option<&Error>) {}
    fn exit_error(&self, _error: &Error) {}
    fn final_exit_error(&self, error: Option<Error>) -> Option<Error> {
        error
    }
    fn acquire_was_suppressed(&self) -> bool {
        false
    }
    /// Each group captures its observation/context at its original entry time.
    fn prepare(&self, spec: &LeaseSpec) -> Result<Arc<dyn LeaseBackend>>;
}

struct FlightState<T> {
    result: Option<Result<T>>,
    waiters: Vec<Resolver<Result<T>>>,
}
pub(crate) struct Flight<T = ()>(Mutex<FlightState<T>>);
impl<T: Clone> Flight<T> {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(FlightState {
            result: None,
            waiters: vec![],
        })))
    }
    pub(crate) fn wait(&self) -> Promise<Result<T>> {
        let (resolver, future) = promise();
        let result = {
            let mut state = self.0.lock().unwrap();
            match &state.result {
                Some(result) => result.clone(),
                None => {
                    state.waiters.push(resolver);
                    return future;
                }
            }
        };
        resolver.resolve(result);
        future
    }
    pub(crate) fn complete(&self, result: Result<T>) {
        let waiters = {
            let mut state = self.0.lock().unwrap();
            if state.result.is_some() {
                return;
            }
            state.result = Some(result.clone());
            std::mem::take(&mut state.waiters)
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
    }
    fn result(&self) -> Option<Result<T>> {
        self.0.lock().unwrap().result.clone()
    }
}

struct Record {
    spec: LeaseSpec,
    backend: Arc<dyn LeaseBackend>,
    subscribers: Vec<Value>,
    acquired: Arc<Flight>,
    closed: Arc<Flight>,
    owns: bool,
    stopping: bool,
    inflight: Option<LeaseAction>,
    renew_error: Option<Error>,
    renew_stopped: bool,
    deadline_version: u64,
}
struct Outcome {
    subscribers: Vec<Value>,
    result: Result<bool>,
}
enum Command {
    Start(u64, Record),
    Stop(u64),
    Finished(u64, LeaseAction, Outcome),
    Shutdown,
}
struct Inner {
    sender: mpsc::Sender<Command>,
    coordinator: Mutex<Option<JoinHandle<()>>>,
    serial: AtomicU64,
    active: Arc<AtomicUsize>,
}
impl Drop for Inner {
    fn drop(&mut self) {
        let _ = self.sender.send(Command::Shutdown);
        if let Some(worker) = self.coordinator.get_mut().unwrap().take() {
            if worker.thread().id() != thread::current().id() {
                let _ = worker.join();
            }
        }
    }
}
#[derive(Clone)]
pub struct SessionLeaseCoordinator {
    inner: Arc<Inner>,
}
struct HandleInner {
    manager: SessionLeaseCoordinator,
    id: u64,
    acquired: Arc<Flight>,
    closed: Arc<Flight>,
    stopping: AtomicBool,
}
impl HandleInner {
    fn stop(&self) {
        if !self.stopping.swap(true, Ordering::AcqRel) {
            if self
                .manager
                .inner
                .sender
                .send(Command::Stop(self.id))
                .is_err()
            {
                self.closed.complete(Err(Error::Runtime(
                    "session lease coordinator stopped".into(),
                )));
            }
        }
    }
}
impl Drop for HandleInner {
    fn drop(&mut self) {
        self.stop();
    }
}
#[derive(Clone)]
pub struct SessionLease {
    inner: Arc<HandleInner>,
}
impl SessionLease {
    pub fn acquired(&self) -> Promise<Result<()>> {
        self.inner.acquired.wait()
    }
    pub fn acquire_result(&self) -> Option<Result<()>> {
        self.inner.acquired.result()
    }
    pub fn finish(&self) -> Promise<Result<()>> {
        self.inner.stop();
        self.inner.closed.wait()
    }
    pub fn close_result(&self) -> Option<Result<()>> {
        self.inner.closed.result()
    }
}
impl SessionLeaseCoordinator {
    pub fn new() -> Result<Self> {
        let (sender, receiver) = mpsc::channel();
        let active = Arc::new(AtomicUsize::new(0));
        let coordinator = {
            let sender = sender.clone();
            let active = active.clone();
            thread::Builder::new()
                .name("role-gp-lease-coordinator".into())
                .spawn(move || run(receiver, sender, active))
                .map_err(|error| Error::Runtime(error.to_string()))?
        };
        Ok(Self {
            inner: Arc::new(Inner {
                sender,
                coordinator: Mutex::new(Some(coordinator)),
                serial: AtomicU64::new(1),
                active,
            }),
        })
    }
    pub fn begin(&self, spec: LeaseSpec, backend: Arc<dyn LeaseBackend>) -> Result<SessionLease> {
        let id = self.inner.serial.fetch_add(1, Ordering::Relaxed);
        let acquired = Flight::new();
        let closed = Flight::new();
        let lease = SessionLease {
            inner: Arc::new(HandleInner {
                manager: self.clone(),
                id,
                acquired: acquired.clone(),
                closed: closed.clone(),
                stopping: AtomicBool::new(false),
            }),
        };
        if spec.param_names.is_empty() && !backend.externally_managed() {
            acquired.complete(Ok(()));
            closed.complete(Ok(()));
            return Ok(lease);
        }
        let subscribers = spec.subscribers.clone();
        self.inner
            .sender
            .send(Command::Start(
                id,
                Record {
                    spec,
                    backend,
                    subscribers,
                    acquired,
                    closed,
                    owns: false,
                    stopping: false,
                    inflight: None,
                    renew_error: None,
                    renew_stopped: false,
                    deadline_version: 0,
                },
            ))
            .map_err(|_| Error::Runtime("session lease coordinator stopped".into()))?;
        Ok(lease)
    }
    pub fn active_count(&self) -> usize {
        self.inner.active.load(Ordering::Acquire)
    }
    pub fn begin_group(
        &self,
        specs: Vec<LeaseSpec>,
        factory: Arc<dyn LeaseBackendFactory>,
    ) -> SessionLeaseGroup {
        let (stop, stopped) = promise();
        let signals = Arc::new(GroupSignals {
            acquired: Flight::new(),
            closed: Flight::new(),
            stopping: AtomicBool::new(false),
            stop: Mutex::new(Some(stop)),
            acquiring: Mutex::new(None),
        });
        let future = run_group(self.clone(), specs, factory, signals.clone(), stopped);
        let task = GroupTask::spawn(future);
        let group = SessionLeaseGroup {
            inner: Arc::new(GroupHandle {
                signals,
                _task: task.clone(),
            }),
        };
        group
    }
}

struct GroupSignals {
    acquired: Arc<Flight>,
    closed: Arc<Flight>,
    stopping: AtomicBool,
    stop: Mutex<Option<Resolver<()>>>,
    acquiring: Mutex<Option<SessionLease>>,
}
impl GroupSignals {
    fn stop(&self) {
        self.stopping.store(true, Ordering::Release);
        if let Some(lease) = self.acquiring.lock().unwrap().as_ref() {
            lease.inner.stop();
        }
        let stop = self.stop.lock().unwrap().take();
        if let Some(stop) = stop {
            stop.resolve(());
        }
    }
}
pub(crate) struct GroupTask {
    future: Mutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>>,
    polling: AtomicBool,
    notified: AtomicBool,
}
impl GroupTask {
    pub(crate) fn spawn(future: impl Future<Output = ()> + Send + 'static) -> Arc<Self> {
        let task = Arc::new(Self {
            future: Mutex::new(Some(Box::pin(future))),
            polling: AtomicBool::new(false),
            notified: AtomicBool::new(false),
        });
        task.poll();
        task
    }
    fn poll(self: &Arc<Self>) {
        self.notified.store(true, Ordering::Release);
        if self.polling.swap(true, Ordering::AcqRel) {
            return;
        }
        loop {
            self.notified.store(false, Ordering::Release);
            let future = self.future.lock().unwrap().take();
            let Some(mut future) = future else {
                self.polling.store(false, Ordering::Release);
                return;
            };
            let waker = Waker::from(self.clone());
            let mut context = Context::from_waker(&waker);
            match future.as_mut().poll(&mut context) {
                Poll::Ready(()) => {
                    self.polling.store(false, Ordering::Release);
                    return;
                }
                Poll::Pending => *self.future.lock().unwrap() = Some(future),
            }
            self.polling.store(false, Ordering::Release);
            if !self.notified.load(Ordering::Acquire) || self.polling.swap(true, Ordering::AcqRel) {
                return;
            }
        }
    }
}
impl Wake for GroupTask {
    fn wake(self: Arc<Self>) {
        self.poll();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.poll();
    }
}
struct GroupHandle {
    signals: Arc<GroupSignals>,
    _task: Arc<GroupTask>,
}
impl Drop for GroupHandle {
    fn drop(&mut self) {
        self.signals.stop();
    }
}
#[derive(Clone)]
pub struct SessionLeaseGroup {
    inner: Arc<GroupHandle>,
}
impl SessionLeaseGroup {
    pub fn acquired(&self) -> Promise<Result<()>> {
        self.inner.signals.acquired.wait()
    }
    pub fn request_stop(&self) {
        self.inner.signals.stop();
    }
    pub fn finish(&self) -> Promise<Result<()>> {
        self.request_stop();
        self.inner.signals.closed.wait()
    }
}
async fn run_group(
    manager: SessionLeaseCoordinator,
    specs: Vec<LeaseSpec>,
    factory: Arc<dyn LeaseBackendFactory>,
    signals: Arc<GroupSignals>,
    stopped: Promise<()>,
) {
    let mut leases = vec![];
    let mut acquire_error = None;
    for spec in specs {
        if signals.stopping.load(Ordering::Acquire) {
            break;
        }
        if spec.param_names.is_empty() && !factory.enter_empty_scope() {
            continue;
        }
        let prepared = factory
            .prepare(&spec)
            .and_then(|backend| manager.begin(spec, backend));
        let lease = match prepared {
            Ok(lease) => lease,
            Err(error) => {
                acquire_error = Some(error);
                break;
            }
        };
        leases.push(lease.clone());
        *signals.acquiring.lock().unwrap() = Some(lease.clone());
        if signals.stopping.load(Ordering::Acquire) {
            lease.inner.stop();
        }
        if let Err(error) = lease.acquired().await.unwrap_or_else(|| {
            Err(Error::Runtime(
                "session lease group acquire coordinator stopped".into(),
            ))
        }) {
            acquire_error = Some(error);
            break;
        }
        signals.acquiring.lock().unwrap().take();
    }
    signals.acquiring.lock().unwrap().take();
    if acquire_error.is_none() {
        signals.acquired.complete(Ok(()));
        if !signals.stopping.load(Ordering::Acquire) {
            stopped.await;
        }
    }
    // AsyncExitStack closes every entered scope in reverse order, even when a
    // later scope fails. A later close error overrides an earlier one.
    factory.begin_exit(acquire_error.as_ref());
    let mut close_error = None;
    for lease in leases.into_iter().rev() {
        if let Err(error) = lease.finish().await.unwrap_or_else(|| {
            Err(Error::Runtime(
                "session lease group close coordinator stopped".into(),
            ))
        }) {
            factory.exit_error(&error);
            close_error = Some(error);
        }
    }
    close_error = factory.final_exit_error(close_error);
    if let Some(error) = acquire_error {
        let error = if factory.acquire_was_suppressed() {
            Error::Runtime("generator didn't yield".into())
        } else {
            error
        };
        signals
            .acquired
            .complete(Err(close_error.clone().unwrap_or(error)));
    }
    signals.closed.complete(close_error.map_or(Ok(()), Err));
}

fn subscriber_identity(value: &Value) -> Result<Value> {
    let field = |key| {
        value
            .get(key)
            .cloned()
            .ok_or_else(|| Error::Runtime(format!("missing lease subscriber {key}")))
    };
    Ok(json!([
        field("role")?,
        field("ip")?,
        field("port")?,
        value.get("ipc_path").cloned().unwrap_or(Value::Null)
    ]))
}
fn merge_subscribers(spec: &LeaseSpec, subscribers: &mut Vec<Value>, mm: Vec<Option<MmAddress>>) -> Result<()> {
    if mm.len() != spec.downstream.len() {
        return Err(Error::Runtime(
            "MM lookup result does not match downstream addresses".into(),
        ));
    }
    let mut known = subscribers
        .iter()
        .map(subscriber_identity)
        .collect::<Result<Vec<_>>>()?;
    for (address, mm) in spec.downstream.iter().zip(mm) {
        let Some(mm) = mm.filter(|mm| mm.port != 0) else {
            continue;
        };
        let identity = json!([address.role, address.ip, mm.port, mm.ipc_path]);
        if !known.contains(&identity) {
            subscribers.push(
                json!({"role":address.role,"ip":address.ip,"port":mm.port,"ipc_path":mm.ipc_path}),
            );
            known.push(identity);
        }
    }
    Ok(())
}
async fn execute_async(
    action: LeaseAction, spec: &LeaseSpec, backend: &dyn LeaseBackend,
    subscribers: &mut Vec<Value>,
) -> Result<bool> {
    if action != LeaseAction::Release && !spec.downstream.is_empty() {
        if let Some(mm) = backend.lookup_mm_async(&spec.downstream).await? {
            merge_subscribers(spec, subscribers, mm)?;
        }
    }
    let granted = backend.apply_async(action, spec, subscribers).await?;
    if action == LeaseAction::Renew && !granted {
        if backend.apply_async(LeaseAction::Acquire, spec, subscribers).await? {
            return Ok(true);
        }
        backend.lease_lost_async().await?;
        return Err(Error::Runtime(format!("session lifecycle lease lost: session={} owner={}", spec.request.session_id(), spec.request.gc_id())));
    }
    if action == LeaseAction::Acquire && !granted {
        return Err(Error::Runtime(format!("failed to acquire session global params lifecycle: session={} owner={}", spec.request.session_id(), spec.request.gc_id())));
    }
    Ok(granted)
}
fn dispatch(id: u64, action: LeaseAction, record: &mut Record, sender: &mpsc::Sender<Command>) {
    record.inflight = Some(action);
    let spec = record.spec.clone();
    let backend = record.backend.clone();
    let mut subscribers = record.subscribers.clone();
    let rejected = sender.clone();
    let sender = sender.clone();
    if let Err(error) = omni_native_runtime::task::Task::try_spawn_background(async move {
        use futures_util::FutureExt;
        let result = std::panic::AssertUnwindSafe(execute_async(action, &spec, backend.as_ref(), &mut subscribers))
            .catch_unwind().await.unwrap_or_else(|_| Err(Error::Runtime("session lease callback panicked".into())));
        let _ = sender.send(Command::Finished(id, action, Outcome { subscribers, result }));
    }) {
        let _ = rejected.send(Command::Finished(id, action, Outcome {
            subscribers: record.subscribers.clone(), result: Err(Error::Runtime(error.into())),
        }));
    }
}
fn finish_record(record: Record, active: &AtomicUsize, remaining: usize) {
    active.store(remaining, Ordering::Release);
    record
        .closed
        .complete(record.renew_error.map_or(Ok(()), Err));
}
fn run(
    receiver: mpsc::Receiver<Command>,
    sender: mpsc::Sender<Command>,
    active: Arc<AtomicUsize>,
) {
    let mut records = HashMap::<u64, Record>::new();
    let mut timers = BinaryHeap::<Reverse<(Instant, u64, u64)>>::new();
    let mut stopping = false;
    loop {
        // Only one timer exists logically per lease; stale heap entries are
        // skipped after stop or a completed physical renewal advances version.
        let now = Instant::now();
        while let Some(Reverse((deadline, id, version))) = timers.peek().copied() {
            let valid = records.get(&id).is_some_and(|record| {
                !record.stopping && record.inflight.is_none() && record.deadline_version == version
            });
            if !valid {
                timers.pop();
                continue;
            }
            if deadline > now {
                break;
            }
            timers.pop();
            dispatch(
                id,
                LeaseAction::Renew,
                records.get_mut(&id).unwrap(),
                &sender,
            );
        }
        if stopping && records.is_empty() {
            break;
        }
        let command = match timers.peek() {
            Some(Reverse((deadline, _, _))) => {
                match receiver.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                    Ok(command) => command,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => Command::Shutdown,
                }
            }
            None => match receiver.recv() {
                Ok(command) => command,
                Err(_) => Command::Shutdown,
            },
        };
        match command {
            Command::Start(id, mut record) => {
                record.stopping = stopping;
                dispatch(id, LeaseAction::Acquire, &mut record, &sender);
                records.insert(id, record);
            }
            Command::Stop(id) => {
                if let Some(record) = records.get_mut(&id) {
                    record.stopping = true;
                    if record.inflight == Some(LeaseAction::Acquire)
                        && record.backend.externally_managed()
                    {
                        record.backend.cancel_acquire();
                    }
                    record.deadline_version = record.deadline_version.wrapping_add(1);
                    if record.inflight.is_none() {
                        if record.owns {
                            dispatch(id, LeaseAction::Release, record, &sender);
                        } else {
                            let record = records.remove(&id).unwrap();
                            finish_record(record, &active, records.len());
                        }
                    }
                }
            }
            Command::Finished(id, action, outcome) => {
                let Some(record) = records.get_mut(&id) else {
                    continue;
                };
                record.inflight = None;
                record.subscribers = outcome.subscribers;
                match action {
                    LeaseAction::Acquire => match outcome.result {
                        Ok(true) => {
                            record.owns = true;
                            record.acquired.complete(Ok(()));
                        }
                        Ok(false) => {
                            unreachable!("acquire false is converted to an error by execute")
                        }
                        Err(error) => {
                            record.acquired.complete(Err(error));
                            let record = records.remove(&id).unwrap();
                            finish_record(record, &active, records.len());
                        }
                    },
                    LeaseAction::Renew => {
                        if let Err(error) = outcome.result {
                            record.renew_stopped = true;
                            if !record.backend.cancelled_renewal(&error) {
                                record.renew_error = Some(error);
                            }
                        }
                    }
                    LeaseAction::Release => {
                        if let Err(error) = outcome.result {
                            if record.backend.suppress_release_error(&error) {
                                record.backend.release_failed(&error);
                            } else {
                                record.renew_error = Some(error);
                            }
                        }
                        let record = records.remove(&id).unwrap();
                        finish_record(record, &active, records.len());
                    }
                }
                if let Some(record) = records.get_mut(&id) {
                    if record.stopping {
                        dispatch(id, LeaseAction::Release, record, &sender);
                    } else if !record.renew_stopped && !record.backend.externally_managed() {
                        record.deadline_version = record.deadline_version.wrapping_add(1);
                        let interval =
                            Duration::from_secs_f64((record.spec.ttl_ms.max(0) as f64) / 3000.0);
                        timers.push(Reverse((
                            Instant::now() + interval,
                            id,
                            record.deadline_version,
                        )));
                    }
                }
            }
            Command::Shutdown => {
                stopping = true;
                let ids = records.keys().copied().collect::<Vec<_>>();
                for id in ids {
                    let record = records.get_mut(&id).unwrap();
                    record.stopping = true;
                    if record.inflight == Some(LeaseAction::Acquire)
                        && record.backend.externally_managed()
                    {
                        record.backend.cancel_acquire();
                    }
                    if record.inflight.is_none() {
                        if record.owns {
                            dispatch(id, LeaseAction::Release, record, &sender);
                        } else {
                            let record = records.remove(&id).unwrap();
                            finish_record(record, &active, records.len());
                        }
                    }
                }
            }
        }
        active.store(records.len(), Ordering::Release);
    }
    active.store(0, Ordering::Release);
}

#[cfg(test)]
mod shutdown_cancel_tests {
    use super::*;

    struct BlockingExternalBackend {
        cancelled: Arc<AtomicBool>,
        started: Arc<tokio::sync::Notify>,
        wake: Arc<tokio::sync::Notify>,
    }
    impl LeaseBackend for BlockingExternalBackend {
        fn externally_managed(&self) -> bool {
            true
        }
        fn cancel_acquire(&self) {
            self.cancelled.store(true, Ordering::Release);
            self.wake.notify_waiters();
        }
        fn apply_async<'a>(
            &'a self,
            action: LeaseAction,
            _spec: &'a LeaseSpec,
            _subscribers: &'a [Value],
        ) -> Pin<Box<dyn Future<Output = Result<bool>> + Send + 'a>> {
            Box::pin(async move {
                if action == LeaseAction::Acquire {
                    self.started.notify_one();
                    loop {
                        let notified = self.wake.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();
                        if self.cancelled.load(Ordering::Acquire) {
                            return Err(Error::Runtime("external acquire cancelled".into()));
                        }
                        notified.await;
                    }
                }
                Ok(true)
            })
        }
    }

    #[test]
    fn coordinator_shutdown_cancels_inflight_external_acquire() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let started = Arc::new(tokio::sync::Notify::new());
        let wake = Arc::new(tokio::sync::Notify::new());
        let backend = Arc::new(BlockingExternalBackend {
            cancelled: cancelled.clone(),
            started: started.clone(),
            wake,
        });
        let coordinator = SessionLeaseCoordinator::new().unwrap();
        let spec = LeaseSpec {
            request: RequestKey::new("sess-shutdown", "gc-shutdown").unwrap(),
            param_names: vec!["p".into()],
            ttl_ms: 30_000,
            subscribers: vec![],
            downstream: vec![],
        };
        let lease = coordinator.begin(spec, backend).unwrap();
        crate::support::task::block_on(async {
            omni_native_runtime::io::timeout_future(Duration::from_secs(2), started.notified())
                .unwrap()
                .await
                .expect("acquire started");
        });
        // Send Shutdown while lease is still held (no Command::Stop) and verify
        // the coordinator thread cancels the inflight external acquire and exits.
        let _ = lease.inner.manager.inner.sender.send(Command::Shutdown);
        let (tx, rx) = mpsc::channel();
        let cancelled_check = cancelled.clone();
        let dropper = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while !cancelled_check.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
            }
            let was_cancelled = cancelled_check.load(Ordering::Acquire);
            drop(lease);
            drop(coordinator);
            let _ = tx.send(was_cancelled);
        });
        let was_cancelled = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("coordinator shutdown must cancel inflight external acquire instead of hanging");
        dropper.join().unwrap();
        assert!(was_cancelled);
    }
}
