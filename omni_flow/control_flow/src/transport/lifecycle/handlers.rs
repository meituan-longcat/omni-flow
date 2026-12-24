//! Thread-safe ingress dispatcher. Shared maps protect admission and identity;
//! handlers, bootstrap and admission callbacks always run outside the map lock.
use super::{
    lifecycle::{IngressDisposition, IngressLifecycle},
    DeliveryKey, FamilyMap, MessageFamily,
};
use crate::protocol::{Event, RequestKey, ResultKind, TerminalStatus};
use crate::{Error, Result};
use ahash::{AHashMap, AHashSet};
use omni_native_runtime::service_abi::ExecutionContract;
use serde_json::Value;
use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

#[derive(Clone, Debug, PartialEq)]
pub enum DispatchResult {
    Accepted(Value),
    DiscardedWork,
}
pub type Rollback = Arc<dyn Fn() -> Result<()> + Send + Sync>;
pub type OnNew = Arc<dyn Fn() -> Result<Option<Rollback>> + Send + Sync>;
pub(crate) fn delivery_dependency(event: &Event) -> String {
    format!(
        "ingress:{}:{}",
        serde_json::to_string(event.request()).unwrap(),
        event.delivery_key()
    )
}
pub(crate) fn bootstrap_dependency(request: &RequestKey) -> String {
    format!("bootstrap:{}", serde_json::to_string(request).unwrap())
}
pub type Handler = Arc<dyn Fn(&Event, Option<&str>) -> Result<Value> + Send + Sync>;
pub type DeliveryHook = Arc<dyn Fn(&Event, Option<&str>) -> Result<()> + Send + Sync>;
pub type Materializer = Arc<dyn Fn(&Event) -> Result<Event> + Send + Sync>;
pub type Bootstrap =
    Arc<dyn Fn(&HandlerRegistry, &RequestKey, &str, &str, u64) -> Result<()> + Send + Sync>;
pub type RegistryFuture<'a, T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<T>> + Send + 'a>>;
pub type AsyncHandler =
    Arc<dyn Fn(Event, Option<String>) -> RegistryFuture<'static, Value> + Send + Sync>;
pub type AsyncDeliveryHook =
    Arc<dyn Fn(Event, Option<String>) -> RegistryFuture<'static, ()> + Send + Sync>;
pub type AsyncMaterializer = Arc<dyn Fn(Event) -> RegistryFuture<'static, Event> + Send + Sync>;
pub type AsyncBootstrap = Arc<
    dyn for<'a> Fn(&'a HandlerRegistry, RequestKey, String, String, u64) -> RegistryFuture<'a, ()>
        + Send
        + Sync,
>;
pub type AsyncAdmission = Arc<
    dyn Fn(RequestKey, String, String) -> RegistryFuture<'static, Box<dyn AdmissionPermit>>
        + Send
        + Sync,
>;
pub type ResourceAdmission = Arc<dyn Fn(RequestKey, String, String) -> RegistryFuture<'static, ()> + Send + Sync>;
pub trait AdmissionPermit: Send {
    fn bind_dp(&mut self, _dp:i64)->Result<()> {Ok(())}
    fn commit(&mut self);
}
pub type Admission =
    Arc<dyn Fn(&RequestKey, &str, &str) -> Result<Box<dyn AdmissionPermit>> + Send + Sync>;
#[derive(Clone, Default)]
pub struct HandlerSet {
    pub execution_contract: Option<ExecutionContract>,
    pub owner_identity: u64,
    pub handlers: FamilyMap<Handler>,
    pub requires_work: bool,
    pub delivery_begin: Option<DeliveryHook>,
    pub delivery_end: Option<DeliveryHook>,
    pub materialize: Option<Materializer>,
    pub async_handlers: FamilyMap<AsyncHandler>,
    pub async_delivery_begin: Option<AsyncDeliveryHook>,
    pub async_delivery_end: Option<AsyncDeliveryHook>,
    pub async_materialize: Option<AsyncMaterializer>,
}
struct Flight {
    cancellation: crate::execution::invocation::CancellationToken,
    result: Mutex<Option<Result<DispatchResult>>>,
    ready: Condvar,
    waiters: Mutex<Vec<crate::support::worker::WorkerWait>>,
    async_waiters: Mutex<Vec<crate::support::promise::Resolver<Result<DispatchResult>>>>,
}
impl Flight {
    fn new() -> Self {
        Self {
            cancellation: Default::default(),
            result: Mutex::new(None),
            ready: Condvar::new(),
            waiters: Default::default(),
            async_waiters: Default::default(),
        }
    }
    fn complete(&self, value: Result<DispatchResult>) {
        let asynchronous = {
            let mut result = self.result.lock().unwrap();
            *result = Some(value.clone());
            std::mem::take(&mut *self.async_waiters.lock().unwrap())
        };
        let waiters = std::mem::take(&mut *self.waiters.lock().unwrap());
        self.ready.notify_all();
        for waiter in waiters {
            waiter.notify();
        }
        for waiter in asynchronous {
            waiter.resolve(value.clone());
        }
    }
    fn future(&self) -> crate::support::promise::Promise<Result<DispatchResult>> {
        let (ready, future) = crate::support::promise::promise();
        let result = self.result.lock().unwrap();
        if let Some(value) = result.as_ref() {
            let value = value.clone();
            drop(result);
            ready.resolve(value);
        } else {
            self.async_waiters.lock().unwrap().push(ready);
        }
        future
    }
}
pub type RetirementObserver = Arc<dyn Fn(bool) + Send + Sync>;

enum DispatchStart {
    Wait(u64, crate::support::promise::Promise<()>),
    Accepted(DispatchResult),
    Owner {
        tail: bool,
        ingress: IngressOwner,
        native_admission: Option<Arc<NativeAdmissionBindings>>,
        handler: Option<Arc<HandlerSet>>,
    },
}
#[derive(Clone)]
pub struct NativeAdmissionBindings {
    admission: Option<Admission>, asynchronous: Option<AsyncAdmission>, resource: Option<ResourceAdmission>,
    admission_effects: ExecutionContract, async_effects: ExecutionContract, resource_effects: ExecutionContract,
}
impl Default for NativeAdmissionBindings {
    fn default() -> Self { Self { admission: None, asynchronous: None, resource: None,
        admission_effects: ExecutionContract::NATIVE, async_effects: ExecutionContract::NATIVE, resource_effects: ExecutionContract::NATIVE } }
}
impl NativeAdmissionBindings {
    fn execution_contract(&self) -> ExecutionContract {
        self.admission_effects.union(self.async_effects).union(self.resource_effects)
    }
}
pub struct NativeIngressScope { owner: Arc<HandlerRegistry>, request: RequestKey, binding: Arc<NativeAdmissionBindings> }
impl Drop for NativeIngressScope {
    fn drop(&mut self) {
        let mut state = self.owner.state.write();
        if let Some((binding, count)) = state.native_scopes.get_mut(&self.request) {
            if Arc::ptr_eq(binding, &self.binding) { *count -= 1; if *count==0 {state.native_scopes.remove(&self.request);} }
        }
    }
}
struct State {
    native_scopes: AHashMap<RequestKey, (Arc<NativeAdmissionBindings>, usize)>,
    lifecycle: IngressLifecycle,
    // Registration freezes this callback set. Every in-flight delivery keeps
    // the same snapshot alive through its original delivery_end/physical fence.
    handlers: AHashMap<u64, Arc<HandlerSet>>,
    next_handler: u64,
    next_retirement_waiter: u64,
    retirement_waiters: AHashMap<RequestKey, AHashMap<u64, crate::support::promise::Resolver<()>>>,
    bootstraps: AHashMap<RequestKey, Arc<Flight>>,
    finishes: AHashMap<RequestKey, DeliveryKey>,
}
const FLIGHT_SHARDS: usize = crate::hyperparams::transport::HANDLER_FLIGHT_SHARDS;
#[inline]
fn flight_shard_index(request: &RequestKey) -> usize {
    (request.fast_hash() as usize) & (FLIGHT_SHARDS - 1)
}
pub struct HandlerRegistry {
    capacity_async: Arc<Mutex<HashMap<u64, crate::support::promise::Resolver<()>>>>,
    ingress: super::inflight::InflightLedger,
    capacity: Arc<(Mutex<(u64, usize)>, Condvar)>,
    clock: Mutex<Option<(f64, Instant, Instant)>>,
    has_custom_clock: std::sync::atomic::AtomicBool,
    state: parking_lot::RwLock<State>,
    flights: [parking_lot::Mutex<AHashSet<DeliveryKey>>; FLIGHT_SHARDS],
    has_retirement_waiters: std::sync::atomic::AtomicBool,
    bootstrap: Mutex<Option<Bootstrap>>,
    admission_bindings: Mutex<NativeAdmissionBindings>,
    has_admission_bindings: std::sync::atomic::AtomicBool,
    async_bootstrap: Mutex<Option<AsyncBootstrap>>,
    default_async_bootstrap: Mutex<Option<AsyncBootstrap>>,
    resource_admission_checks: std::sync::atomic::AtomicU64,
    resource_admission_busy: std::sync::atomic::AtomicU64,
}
struct IngressOwner {
    ledger: super::inflight::InflightLedger,
    request: RequestKey,
}
impl Drop for IngressOwner {
    fn drop(&mut self) {
        let _ = self.ledger.end(&self.request);
    }
}
// Dropping an observer does not cancel the physical envelope. Its owned
// dispatch future controls when physical ingress ownership ends.
struct DeliveryOwner<'a> {
    registry: &'a HandlerRegistry,
    key: DeliveryKey,
    finish: bool,
}
impl Drop for DeliveryOwner<'_> {
    fn drop(&mut self) {
        self.registry.flights[flight_shard_index(&self.key.request)]
            .lock()
            .remove(&self.key);
        if self.finish {
            let mut state = self.registry.state.write();
            if state.finishes.get(&self.key.request) == Some(&self.key) {
                state.finishes.remove(&self.key.request);
            }
        }
    }
}
struct RetirementWait<'a> {
    registry: &'a HandlerRegistry,
    request: &'a RequestKey,
    id: u64,
    observer: Option<RetirementObserver>,
}
impl Drop for RetirementWait<'_> {
    fn drop(&mut self) {
        let removed = {
            let mut state = self.registry.state.write();
            let removed = state
                .retirement_waiters
                .get_mut(self.request)
                .and_then(|rows| rows.remove(&self.id));
            if state
                .retirement_waiters
                .get(self.request)
                .is_some_and(|rows| rows.is_empty())
            {
                state.retirement_waiters.remove(self.request);
            }
            if state.retirement_waiters.is_empty() {
                self.registry
                    .has_retirement_waiters
                    .store(false, std::sync::atomic::Ordering::Release);
            }
            removed
        };
        drop(removed);
        if let Some(observer) = &self.observer {
            observer(false);
        }
    }
}
struct RetirementChanged<'a>(&'a HandlerRegistry, &'a RequestKey);
impl Drop for RetirementChanged<'_> {
    fn drop(&mut self) {
        self.0.wake_retirement(self.1);
    }
}
struct CapacityObserver {
    id: u64,
    capacity: Arc<(Mutex<(u64, usize)>, Condvar)>,
    waiters: Arc<Mutex<HashMap<u64, crate::support::promise::Resolver<()>>>>,
}
impl Drop for CapacityObserver {
    fn drop(&mut self) {
        self.capacity.0.lock().unwrap().1 -= 1;
        let removed = self.waiters.lock().unwrap().remove(&self.id);
        drop(removed);
    }
}
impl HandlerRegistry {
    fn wake_retirement(&self, request: &RequestKey) {
        if !self
            .has_retirement_waiters
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return;
        }
        let ready = {
            let mut state = self.state.write();
            let ready = state
                .retirement_waiters
                .remove(request)
                .unwrap_or_default();
            if state.retirement_waiters.is_empty() {
                self.has_retirement_waiters
                    .store(false, std::sync::atomic::Ordering::Release);
            }
            ready
        };
        for ready in ready.into_values() {
            ready.resolve(());
        }
    }
    /// The context has already left the engine after its physical drain. A
    /// control envelope admitted in the final CAS gap observes that same
    /// retirement, rather than asking the sender to replay a Work message.
    pub(crate) async fn wait_retired_control(&self, event: &Event) -> Result<bool> {
        let request = event.request();
        loop {
            let waiting = {
                let mut state = self.state.write();
                if state.lifecycle.disposition(event) == IngressDisposition::AcknowledgeTail {
                    return Ok(true);
                }
                if !state.lifecycle.retirement_pending_or_terminal(request)
                    || state.lifecycle.is_terminal(request)
                {
                    return Ok(false);
                }
                state.next_retirement_waiter += 1;
                let id = state.next_retirement_waiter;
                let (ready, future) = crate::support::promise::promise();
                state
                    .retirement_waiters
                    .entry(request.clone())
                    .or_default()
                    .insert(id, ready);
                self.has_retirement_waiters
                    .store(true, std::sync::atomic::Ordering::Release);
                (id, future)
            };
            let _observer = RetirementWait {
                registry: self,
                request,
                id: waiting.0,
                observer: None,
            };
            waiting
                .1
                .await
                .ok_or_else(|| Error::Runtime("retirement owner stopped".into()))?;
        }
    }
    pub fn wait_ingress(&self, request: &RequestKey) -> super::inflight::InflightWait {
        self.ingress.wait(Some(request))
    }
    pub fn retire_participant_cas(
        &self,
        request: &RequestKey,
        lease: &super::lifecycle::RetirementLease,
        nodes: &[String],
    ) -> bool {
        let _changed = RetirementChanged(self, request);
        let (accepted, removed) = {
            let mut state = self.state.write();
            if !state.lifecycle.is_terminal(request)
                && !state.lifecycle.owns_retirement(request, lease)
            {
                return false;
            }
            let ids = nodes
                .iter()
                .filter_map(|node| state.lifecycle.unregister(request, node))
                .collect::<Vec<_>>();
            let removed = ids
                .into_iter()
                .filter_map(|id| state.handlers.remove(&id))
                .collect::<Vec<_>>();
            let accepted = if state.lifecycle.nodes(request).is_empty() {
                // Keep a shared origin binding while it still owns handlers. The last
                // participant retires its binding atomically with handler removal, so a
                // later bootstrap cannot be cleaned up by this old incarnation.
                let retired = if state.lifecycle.is_terminal(request) {
                    state
                        .lifecycle
                        .cleanup_request(request, self.now())
                        .map(|_| true)
                } else {
                    state
                        .lifecycle
                        .retire_request(request, Some(lease), self.now())
                        .map(|(result, _)| result.accepted)
                };
                if matches!(retired, Ok(true)) {
                    true
                } else {
                    false
                }
            } else {
                state.lifecycle.complete_shared_retirement(request, lease);
                true
            };
            (accepted, removed)
        };
        drop(removed);
        accepted
    }
    pub fn capacity_waiter_count(&self) -> usize {
        self.capacity.0.lock().unwrap().1
    }
    pub fn wake_capacity(&self) {
        let waiters = {
            let mut state = self.capacity.0.lock().unwrap();
            state.0 += 1;
            self.capacity.1.notify_all();
            std::mem::take(&mut *self.capacity_async.lock().unwrap())
        };
        for waiter in waiters.into_values() {
            waiter.resolve(());
        }
    }
    pub async fn wait_capacity_async(
        &self,
        request: Option<&RequestKey>,
        delay: Duration,
        token: &crate::execution::invocation::CancellationToken,
    ) -> Result<()> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (ready, mut changed) = crate::support::promise::promise();
        {
            let mut state = self.capacity.0.lock().unwrap();
            if token.is_cancelled() || request.is_some_and(|request| self.retries_aborted(request))
            {
                return Err(Error::Settled);
            }
            state.1 += 1;
            self.capacity_async.lock().unwrap().insert(id, ready);
        }
        let _guard = CapacityObserver {
            id,
            capacity: self.capacity.clone(),
            waiters: self.capacity_async.clone(),
        };
        let (ready, mut deadline) = crate::support::promise::promise();
        let _deadline = crate::support::deadline::schedule(delay, move || {
            ready.resolve(());
        })?;
        let (ready, mut cancelled) = crate::support::promise::promise();
        let ready = Arc::new(Mutex::new(Some(ready)));
        let _cancel = token.subscribe(Arc::new(move || {
            let ready = ready.lock().unwrap().take();
            if let Some(ready) = ready {
                ready.resolve(());
            }
        }));
        std::future::poll_fn(|cx| {
            use std::{future::Future, pin::Pin, task::Poll};
            if Pin::new(&mut changed).poll(cx).is_ready()
                || Pin::new(&mut cancelled).poll(cx).is_ready()
                || Pin::new(&mut deadline).poll(cx).is_ready()
            {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
        if token.is_cancelled() || request.is_some_and(|request| self.retries_aborted(request)) {
            Err(Error::Settled)
        } else {
            Ok(())
        }
    }

    pub fn wait_capacity(
        &self,
        request: Option<&RequestKey>,
        delay: Duration,
        token: &crate::execution::invocation::CancellationToken,
    ) -> Result<()> {
        let capacity = self.capacity.clone();
        let _subscription = token.subscribe(Arc::new(move || {
            let _guard = capacity.0.lock().unwrap();
            capacity.1.notify_all();
        }));
        let mut state = self.capacity.0.lock().unwrap();
        state.1 += 1;
        let started = Instant::now();
        let epoch = state.0;
        while !token.is_cancelled()
            && !request.is_some_and(|request| self.retries_aborted(request))
            && state.0 == epoch
        {
            let remaining = delay.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                break;
            }
            state = self
                .capacity
                .1
                .wait_timeout(state, crate::support::deadline::wait_slice(remaining))
                .unwrap()
                .0;
        }
        state.1 -= 1;
        if token.is_cancelled() || request.is_some_and(|request| self.retries_aborted(request)) {
            Err(Error::Settled)
        } else {
            Ok(())
        }
    }
    pub fn bootstrap_cancellation(
        &self,
        request: &RequestKey,
    ) -> Option<crate::execution::invocation::CancellationToken> {
        self.state
            .read()
            .bootstraps
            .get(request)
            .map(|flight| flight.cancellation.clone())
    }
    fn cancel_bootstrap(&self, request: &RequestKey) {
        let token = self.bootstrap_cancellation(request);
        if let Some(token) = token {
            token.cancel();
        }
    }
    pub fn set_clock_value(&self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(Error::Protocol("monotonic clock must be finite".into()));
        }
        let mut clock = self.clock.lock().unwrap();
        let (initial, epoch) = clock
            .as_ref()
            .map(|(initial, epoch, _)| (*initial, *epoch))
            .unwrap_or((value, Instant::now()));
        let now = epoch
            .checked_add(crate::support::deadline::duration_from_seconds(
                (value - initial).max(0.0),
            )?)
            .ok_or_else(|| Error::Protocol("monotonic clock out of range".into()))?;
        *clock = Some((initial, epoch, now));
        self.has_custom_clock
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }
    fn now(&self) -> Instant {
        if !self
            .has_custom_clock
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Instant::now();
        }
        self.clock
            .lock()
            .unwrap()
            .as_ref()
            .map(|(_, _, now)| *now)
            .unwrap_or_else(Instant::now)
    }
    pub fn prune(&self) {
        let now = self.now();
        {
            let state = self.state.read();
            if !state.lifecycle.has_expired(now) {
                return;
            }
        }
        let mut state = self.state.write();
        state.lifecycle.expire(now);
    }
    pub fn retained_graph_id(&self, request: &RequestKey) -> Option<String> {
        self.prune();
        self.state
            .read()
            .lifecycle
            .retained_graph_id(request)
            .map(str::to_owned)
    }
    pub fn rollback_registration(
        &self,
        request: &RequestKey,
        graph: &str,
        generation: u64,
        lease: Option<&super::lifecycle::RetirementLease>,
    ) -> bool {
        let _changed = RetirementChanged(self, request);
        let mut state = self.state.write();
        if self.ingress.count(Some(request)) != 0 {
            return false;
        }
        if !state
            .lifecycle
            .rollback_registration(request, graph, generation, lease)
        {
            return false;
        }

        true
    }
    pub fn complete_shared_retirement(
        &self,
        request: &RequestKey,
        lease: &super::lifecycle::RetirementLease,
    ) {
        let _changed = RetirementChanged(self, request);
        self.state
            .write()
            .lifecycle
            .complete_shared_retirement(request, lease);
    }
    pub fn diagnostic_tombstones(&self) -> Value {
        self.prune();
        let state = self.state.read();
        serde_json::json!(state.lifecycle.tombstones().into_iter().map(|(request,terminal)|serde_json::json!({"request":request,"graph_id":terminal.graph_id,"terminal_status":terminal.terminal_status})).collect::<Vec<_>>())
    }
    pub fn diagnostic_terminal_hints(&self) -> Value {
        self.prune();
        serde_json::json!(self.state.read().lifecycle.terminal_hints())
    }
    pub fn is_local_owner(&self, request: &RequestKey, node: &str, identity: u64) -> bool {
        let state = self.state.read();
        state
            .lifecycle
            .handler(request, node)
            .and_then(|id| state.handlers.get(&id))
            .is_some_and(|handlers| handlers.owner_identity == identity)
    }
    pub fn admitted_requests(&self) -> Vec<RequestKey> {
        self.state
            .read()
            .lifecycle
            .bindings()
            .into_iter()
            .map(|(request, _, _)| request)
            .collect()
    }
    pub fn delivery_flight_keys(&self) -> Vec<DeliveryKey> {
        let mut out = Vec::new();
        for shard in &self.flights {
            out.extend(shard.lock().iter().cloned());
        }
        out
    }
    pub fn diagnostic_state(&self) -> Value {
        self.prune();
        let state = self.state.read();
        let bindings = state.lifecycle.bindings();
        let handlers = bindings
            .iter()
            .flat_map(|(request, _, _)| {
                state
                    .lifecycle
                    .nodes(request)
                    .into_iter()
                    .map(move |node| serde_json::json!({"request":request,"node":node}))
            })
            .collect::<Vec<_>>();
        serde_json::json!({"graphs":bindings.iter().map(|(request,graph,generation)|serde_json::json!({"request":request,"graph":graph,"generation":generation})).collect::<Vec<_>>(),"handlers":handlers,"bootstraps":state.bootstraps.keys().collect::<Vec<_>>(),"finishes":state.finishes.iter().map(|(request,key)|serde_json::json!({"request":request,"message_id":key.message_id})).collect::<Vec<_>>(),"terminal_closing":state.lifecycle.closing_requests(),"retirement_leases":state.lifecycle.retirement_leases().iter().map(|lease|serde_json::json!({"request":lease.request,"generation":lease.generation,"lease_id":lease.lease_id})).collect::<Vec<_>>()})
    }
    pub fn snapshot(&self) -> Value {
        self.prune();
        let delivery_flights: usize = self
            .flights
            .iter()
            .map(|shard| shard.lock().len())
            .sum();
        let state = self.state.read();
        serde_json::json!({"resource_admission_checks":self.resource_admission_checks.load(std::sync::atomic::Ordering::Relaxed),"resource_admission_busy":self.resource_admission_busy.load(std::sync::atomic::Ordering::Relaxed),"retained_requests":state.lifecycle.retained_count(),"terminal_ttl_s":state.lifecycle.terminal_ttl_s(),"handlers":state.handlers.len(),"delivery_flights":delivery_flights,"bootstrap_flights":state.bootstraps.len(),"terminal_flights":state.finishes.len()})
    }
    pub fn new(ttl: Duration) -> Result<Self> {
        Ok(Self {
            capacity_async: Default::default(),
            ingress: Default::default(),
            capacity: Arc::new((Mutex::new((0, 0)), Condvar::new())),
            clock: Mutex::new(None),
            has_custom_clock: std::sync::atomic::AtomicBool::new(false),
            state: parking_lot::RwLock::new(State {
                native_scopes: AHashMap::new(),
                lifecycle: IngressLifecycle::new(ttl)?,
                handlers: AHashMap::new(),
                next_handler: 0,
                next_retirement_waiter: 0,
                retirement_waiters: AHashMap::new(),
                bootstraps: AHashMap::new(),
                finishes: AHashMap::new(),
            }),
            flights: std::array::from_fn(|_| parking_lot::Mutex::new(AHashSet::new())),
            has_retirement_waiters: std::sync::atomic::AtomicBool::new(false),
            bootstrap: Mutex::new(None),
            admission_bindings: Mutex::new(NativeAdmissionBindings::default()),
            has_admission_bindings: std::sync::atomic::AtomicBool::new(false),
            async_bootstrap: Mutex::new(None),
            default_async_bootstrap: Mutex::new(None),
            resource_admission_checks: Default::default(),
            resource_admission_busy: Default::default(),
        })
    }
    pub fn set_default_bootstrap(&self, callback: Bootstrap) {
        let mut bootstrap = self.bootstrap.lock().unwrap();
        if bootstrap.is_none() {
            *bootstrap = Some(callback);
        }
    }
    pub fn set_default_bootstrap_async(&self, callback: AsyncBootstrap) {
        let mut slot = self.default_async_bootstrap.lock().unwrap();
        if slot.is_none() {
            *slot = Some(callback);
        }
    }
    pub fn set_bootstrap(&self, callback: Bootstrap) {
        let previous = self.bootstrap.lock().unwrap().replace(callback);
        drop(previous);
    }
    pub fn set_admission(&self, callback: Admission) { self.set_admission_with_contract(callback,ExecutionContract::UNVERIFIED); }
    pub fn set_admission_with_contract(&self, callback: Admission, effects: ExecutionContract) {
        let old = { let mut bindings=self.admission_bindings.lock().unwrap();
            let old=(bindings.admission.replace(callback),bindings.asynchronous.take());
            bindings.admission_effects=effects; bindings.async_effects=ExecutionContract::NATIVE;
            self.has_admission_bindings.store(true, std::sync::atomic::Ordering::Release); old };
        drop(old);
    }
    pub fn set_admission_async(&self, callback: AsyncAdmission) { self.set_admission_async_with_contract(callback,ExecutionContract::UNVERIFIED); }
    pub fn set_admission_async_with_contract(&self, callback: AsyncAdmission, effects: ExecutionContract) {
        let old = { let mut bindings=self.admission_bindings.lock().unwrap();
            bindings.async_effects=effects;
            self.has_admission_bindings.store(true, std::sync::atomic::Ordering::Release);
            bindings.asynchronous.replace(callback) };
        drop(old);
    }
    pub fn set_bootstrap_async(&self, callback: AsyncBootstrap) {
        let previous = self.async_bootstrap.lock().unwrap().replace(callback); drop(previous);
    }
    pub fn set_resource_admission(&self,callback:ResourceAdmission) { self.set_resource_admission_with_contract(callback,ExecutionContract::UNVERIFIED); }
    pub fn set_resource_admission_with_contract(&self,callback:ResourceAdmission,effects:ExecutionContract) {
        let old = { let mut bindings=self.admission_bindings.lock().unwrap();
            bindings.resource_effects=effects;
            self.has_admission_bindings.store(true, std::sync::atomic::Ordering::Release);
            bindings.resource.replace(callback) }; drop(old);
    }
    pub fn native_admission_snapshot(&self) -> Result<Arc<NativeAdmissionBindings>> {
        let bindings=self.admission_bindings.lock().unwrap().clone();
        bindings.execution_contract().require_native_framework("native ingress admission",false).map_err(Error::Protocol)?;
        Ok(Arc::new(bindings))
    }
    pub fn native_scope(self:&Arc<Self>,request:&RequestKey,binding:Arc<NativeAdmissionBindings>)->Result<NativeIngressScope> {
        let mut state=self.state.write();
        for node in state.lifecycle.nodes(request) {
            if let Some(id)=state.lifecycle.handler(request,&node) {
                state.handlers[&id].execution_contract.unwrap_or(ExecutionContract::UNVERIFIED)
                    .require_native_framework("native ingress handler",false).map_err(Error::Protocol)?;
            }
        }
        match state.native_scopes.get_mut(request) {
            Some((current,count)) if Arc::ptr_eq(current,&binding)=>*count+=1,
            Some(_)=>return Err(Error::Protocol("native ingress execution binding conflicts with its original owner".into())),
            None=>{state.native_scopes.insert(request.clone(),(binding.clone(),1));},
        }
        Ok(NativeIngressScope {owner:self.clone(),request:request.clone(),binding})
    }
    pub fn has_async_admission(&self) -> bool {
        {let bindings=self.admission_bindings.lock().unwrap();bindings.resource.is_some() || bindings.asynchronous.is_some()}
    }
    /// True when local DATA ingress admission is guaranteed nonblocking on native
    /// continuation workers (absent, async, or verified `ExecutionContract::NATIVE`).
    pub fn has_nonblocking_admission(&self) -> bool {
        if !self
            .has_admission_bindings
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return true;
        }
        let bindings = self.admission_bindings.lock().unwrap();
        bindings.resource.is_some()
            || bindings.asynchronous.is_some()
            || bindings.admission.is_none()
            || bindings
                .admission_effects
                .require_native_framework("native ingress admission", false)
                .is_ok()
    }
    /// True when the handler registered for `(request, node)` uses an async
    /// DATA handler (nonblocking poll) rather than a synchronous blocking
    /// callback, so eager polling on the caller thread cannot deadlock a
    /// local DATA attempt timeout.
    pub fn has_async_data_handler(&self, request: &RequestKey, node: &str) -> bool {
        let state = self.state.read();
        state
            .lifecycle
            .handler(request, node)
            .and_then(|id| state.handlers.get(&id))
            .is_some_and(|handlers| handlers.async_handlers.contains_key(&MessageFamily::Data))
    }
    fn is_sync_only_admission(&self, native_admission: Option<&Arc<NativeAdmissionBindings>>) -> bool {
        if let Some(binding) = native_admission {
            return binding.resource.is_none() && binding.asynchronous.is_none();
        }
        if !self
            .has_admission_bindings
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return true;
        }
        let bindings = self.admission_bindings.lock().unwrap();
        bindings.resource.is_none() && bindings.asynchronous.is_none()
    }
    pub fn has_async_bootstrap(&self) -> bool {
        self.async_bootstrap.lock().unwrap().is_some()
            || (self.bootstrap.lock().unwrap().is_none()
                && self.default_async_bootstrap.lock().unwrap().is_some())
    }
    async fn admit_async(
        &self,
        request: &RequestKey,
        node: &str,
        graph: &str,
        phase: &str,
        prefetched_native: Option<&Arc<NativeAdmissionBindings>>,
        native_checked: bool,
    ) -> Result<(Option<Box<dyn AdmissionPermit>>, bool)> {
        let diagnostic=crate::observability::first_output::FirstOutput::once_for_target(phase,request,node);
        let owned_native;
        let native = match prefetched_native {
            Some(binding) => Some(binding),
            None if native_checked => None,
            None => {
                owned_native = self.state.read().native_scopes.get(request).map(|(binding,_)|binding.clone());
                owned_native.as_ref()
            }
        };
        if let Some(binding) = native {
            if binding.resource.is_none() && binding.asynchronous.is_none() {
                diagnostic.mark("resource_selected");
                diagnostic.mark("resource_finished");
                diagnostic.mark("async_selected");
                diagnostic.mark("sync_selected");
                let result = binding
                    .admission
                    .as_ref()
                    .map(|admit| admit(request, node, graph))
                    .transpose();
                diagnostic.mark("callback_finished");
                return result.map(|permit| (permit, false));
            }
            diagnostic.mark("resource_selected");
            if let Some(resource) = &binding.resource {
                self.resource_admission_checks.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                let result=resource(request.clone(),node.into(),graph.into()).await;
                if matches!(&result,Err(Error::ResourceBusy(_))) {
                    self.resource_admission_busy.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                }
                result?;
            }
            diagnostic.mark("resource_finished");
            diagnostic.mark("async_selected");
            if let Some(callback) = &binding.asynchronous {
                let permit = callback(request.clone(), node.into(), graph.into()).await?;
                diagnostic.mark("callback_finished");
                crate::support::task::yield_once().await;
                diagnostic.mark("yield_resumed");
                return Ok((Some(permit), true));
            }
            diagnostic.mark("sync_selected");
            let result=binding.admission.as_ref().map(|admit| admit(request, node, graph)).transpose();
            diagnostic.mark("callback_finished");
            return result.map(|permit| (permit, binding.resource.is_some()));
        }
        if !self.has_admission_bindings.load(std::sync::atomic::Ordering::Acquire) {
            diagnostic.mark("resource_selected");
            diagnostic.mark("resource_finished");
            diagnostic.mark("async_selected");
            diagnostic.mark("sync_selected");
            diagnostic.mark("callback_finished");
            return Ok((None, false));
        }
        let bindings = self.admission_bindings.lock().unwrap().clone();
        let resource=bindings.resource;
        let mut awaited = false;
        diagnostic.mark("resource_selected");
        if let Some(resource)=resource {
            awaited = true;
            self.resource_admission_checks.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            let result=resource(request.clone(),node.into(),graph.into()).await;
            if matches!(&result,Err(Error::ResourceBusy(_))) {
                self.resource_admission_busy.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            }
            result?;
        }
        diagnostic.mark("resource_finished");
        let callback = bindings.asynchronous;
        diagnostic.mark("async_selected");
        if let Some(callback) = callback {
            let permit = callback(request.clone(), node.into(), graph.into()).await?;
            diagnostic.mark("callback_finished");
            crate::support::task::yield_once().await;
            diagnostic.mark("yield_resumed");
            return Ok((Some(permit), true));
        }
        let callback = bindings.admission;
        diagnostic.mark("sync_selected");
        let result=callback.map(|admit| admit(request, node, graph)).transpose();
        diagnostic.mark("callback_finished");
        result.map(|permit| (permit, awaited))
    }

    pub fn bind_graph(
        &self,
        request: &RequestKey,
        graph: &str,
        generation: Option<u64>,
    ) -> Result<u64> {
        let now = self.now();
        let mut state = self.state.write();
        if state.lifecycle.has_expired(now) {
            state.lifecycle.expire(now);
        }

        state.lifecycle.bind_graph(request, graph, generation)
    }
    pub fn register(
        &self,
        request: &RequestKey,
        node: &str,
        handlers: HandlerSet,
        generation: Option<u64>,
    ) -> Result<()> {
        let now = self.now();
        let old = {
            let mut state = self.state.write();
            if state.lifecycle.has_expired(now) {
                state.lifecycle.expire(now);
            }

            if state.native_scopes.contains_key(request) {
                handlers.execution_contract.unwrap_or(ExecutionContract::UNVERIFIED)
                    .require_native_framework("native ingress handler registration",false).map_err(Error::Protocol)?;
            }
            state.next_handler += 1;
            let id = state.next_handler;
            let old = state
                .lifecycle
                .register(request, node.into(), id, generation)?;
            state.handlers.insert(id, Arc::new(handlers));
            old.and_then(|old| state.handlers.remove(&old))
        };
        drop(old);
        Ok(())
    }
    pub fn register_many<I>(
        &self,
        request: &RequestKey,
        entries: I,
        generation: Option<u64>,
    ) -> Result<()>
    where
        I: IntoIterator<Item = (String, HandlerSet)>,
    {
        let now = self.now();
        let mut removed = Vec::new();
        {
            let mut state = self.state.write();
            if state.lifecycle.has_expired(now) {
                state.lifecycle.expire(now);
            }
            let native_scoped = state.native_scopes.contains_key(request);
            for (node, handlers) in entries {
                if native_scoped {
                    handlers
                        .execution_contract
                        .unwrap_or(ExecutionContract::UNVERIFIED)
                        .require_native_framework("native ingress handler registration", false)
                        .map_err(Error::Protocol)?;
                }
                state.next_handler += 1;
                let id = state.next_handler;
                let old = state
                    .lifecycle
                    .register(request, node, id, generation)?;
                state.handlers.insert(id, Arc::new(handlers));
                if let Some(old_id) = old {
                    if let Some(old_handler) = state.handlers.remove(&old_id) {
                        removed.push(old_handler);
                    }
                }
            }
        }
        drop(removed);
        Ok(())
    }
    pub fn retries_aborted(&self, request: &RequestKey) -> bool {
        self.state
            .read()
            .lifecycle
            .retries_aborted(request)
    }
    pub fn graph_id(&self, request: &RequestKey) -> Option<String> {
        self.state
            .read()
            .lifecycle
            .graph_id(request)
            .map(str::to_owned)
    }
    pub fn bindings(&self) -> Vec<(RequestKey, String, u64)> {
        self.state.read().lifecycle.bindings()
    }
    pub fn is_terminal(&self, request: &RequestKey) -> bool {
        self.prune();
        self.state.read().lifecycle.is_terminal(request)
    }
    pub fn unregister(&self, request: &RequestKey, node: &str) {
        let old = {
            let mut state = self.state.write();
            state
                .lifecycle
                .unregister(request, node)
                .and_then(|id| state.handlers.remove(&id))
        };
        drop(old);
    }
    pub fn discard_business_handlers(&self, request: &RequestKey) {
        let removed = {
            let mut state = self.state.write();
            let nodes = state.lifecycle.nodes(request);
            nodes
                .into_iter()
                .filter(|node| node != "__result_owner__")
                .filter_map(|node| {
                    state
                        .lifecycle
                        .unregister(request, &node)
                        .and_then(|id| state.handlers.remove(&id))
                })
                .collect::<Vec<_>>()
        };
        drop(removed);
    }
    pub fn abort_context_registration(
        &self,
        request: &RequestKey,
        graph: &str,
        owner_identity: u64,
    ) {
        let _changed = RetirementChanged(self, request);
        let removed = {
            let mut state = self.state.write();
            let nodes = state.lifecycle.nodes(request);
            let removed = nodes
                .into_iter()
                .filter_map(|node| {
                    let owned = state
                        .lifecycle
                        .handler(request, &node)
                        .and_then(|id| state.handlers.get(&id))
                        .is_some_and(|handler| handler.owner_identity == owner_identity);
                    if !owned {
                        return None;
                    }
                    state
                        .lifecycle
                        .unregister(request, &node)
                        .and_then(|id| state.handlers.remove(&id))
                })
                .collect::<Vec<_>>();
            let generation = state.lifecycle.registration_generation(request, graph);
            if let Some(generation) = generation {
                if state
                    .lifecycle
                    .rollback_registration(request, graph, generation, None)
                {}
            }
            removed
        };
        drop(removed);
    }
    pub fn has_handler(
        &self,
        request: &RequestKey,
        node: &str,
        family: Option<MessageFamily>,
    ) -> bool {
        let state = self.state.read();
        state
            .lifecycle
            .handler(request, node)
            .and_then(|id| state.handlers.get(&id))
            .is_some_and(|handler| {
                family.is_none_or(|family| {
                    handler.handlers.contains_key(&family)
                        || handler.async_handlers.contains_key(&family)
                })
            })
    }
    pub fn begin_retiring(
        &self,
        request: &RequestKey,
    ) -> Result<super::lifecycle::RetirementLease> {
        self.state.write().lifecycle.begin_retiring(request)
    }
    pub fn cancel_retiring(
        &self,
        request: &RequestKey,
        lease: &super::lifecycle::RetirementLease,
    ) -> bool {
        let _changed = RetirementChanged(self, request);
        let cancelled = self
            .state
            .write()
            .lifecycle
            .cancel_retiring(request, lease);
        cancelled
    }
    pub fn retire_request_cas(
        &self,
        request: &RequestKey,
        lease: Option<&super::lifecycle::RetirementLease>,
    ) -> Result<super::lifecycle::RetirementResult> {
        self.retire_request_with_cleanup(request, lease, None)
    }
    pub(crate) fn retire_request_confirmed(
        &self, request: &RequestKey, lease: Option<&super::lifecycle::RetirementLease>, graph: &str,
    ) -> Result<super::lifecycle::RetirementResult> {
        self.retire_request_with_cleanup(request, lease, Some(graph))
    }
    /// Join only the retirement already owning this request when its engine
    /// context disappears. Logical terminal state is not a physical receipt.
    pub(crate) async fn wait_cleanup_confirmed(&self, request: &RequestKey, graph: &str) -> Result<bool> {
        self.prune();
        let leases = {
            let state = self.state.read();
            if state.lifecycle.cleanup_confirmed(request, graph) { return Ok(true); }
            let leases = state.lifecycle.request_retirement_leases(request);
            if leases.is_empty() { return Ok(false); }
            leases
        };
        loop {
            let waiting = {
                let mut state = self.state.write();
                if state.lifecycle.cleanup_confirmed(request, graph) {
                    return Ok(state.lifecycle.cleanup_retirement_confirmed(request, &leases));
                }
                if state.lifecycle.retained_graph_id(request) != Some(graph)
                    || !leases.iter().any(|lease| state.lifecycle.owns_retirement(request, lease)) {
                    return Ok(false);
                }
                state.next_retirement_waiter += 1;
                let id = state.next_retirement_waiter;
                let (ready, future) = crate::support::promise::promise();
                state.retirement_waiters.entry(request.clone()).or_default().insert(id, ready);
                self.has_retirement_waiters
                    .store(true, std::sync::atomic::Ordering::Release);
                (id, future)
            };
            let _observer = RetirementWait { registry: self, request, id: waiting.0, observer: None };
            waiting.1.await.ok_or_else(|| Error::Runtime("retirement owner stopped".into()))?;
        }
    }
    pub(crate) fn acknowledge_cleanup(&self, request: &RequestKey, graph: &str) {
        self.state.write().lifecycle.acknowledge_cleanup(request, graph, self.now());
    }
    fn retire_request_with_cleanup(
        &self, request: &RequestKey, lease: Option<&super::lifecycle::RetirementLease>, graph: Option<&str>,
    ) -> Result<super::lifecycle::RetirementResult> {
        let _changed = RetirementChanged(self, request);
        let (result, removed) = {
            let mut state = self.state.write();
            let (result, ids) = state.lifecycle.retire_request(request, lease, self.now())?;
            if result.accepted {
                if let Some(graph) = graph { state.lifecycle.confirm_cleanup(request, graph, lease); }
            }
            let removed = ids
                .into_iter()
                .filter_map(|id| state.handlers.remove(&id))
                .collect::<Vec<_>>();
            (result, removed)
        };
        drop(removed);
        Ok(result)
    }
    pub fn mark_terminal(
        &self,
        request: &RequestKey,
        status: Option<TerminalStatus>,
    ) -> Result<()> {
        let _changed = RetirementChanged(self, request);
        self.prune();
        let removed = {
            let mut state = self.state.write();

            let ids = state.lifecycle.mark_terminal(request, status, self.now())?;
            ids.into_iter()
                .filter_map(|id| state.handlers.remove(&id))
                .collect::<Vec<_>>()
        };
        drop(removed);
        self.cancel_bootstrap(request);
        self.wake_capacity();
        Ok(())
    }
    pub fn begin_closing(&self, request: &RequestKey) -> Result<()> {
        let _changed = RetirementChanged(self, request);
        let result = self.state.write().lifecycle.begin_closing(request);
        result
    }
    pub fn mark_terminal_status(&self, request: &RequestKey, status: TerminalStatus) -> Result<()> {
        let _changed = RetirementChanged(self, request);
        {
            self.state
                .write()
                .lifecycle
                .mark_terminal_status(request, status)?;
        }
        self.wake_capacity();
        Ok(())
    }
    pub fn mark_participant_status(
        &self,
        request: &RequestKey,
        status: TerminalStatus,
    ) -> Result<()> {
        let _changed = RetirementChanged(self, request);
        {
            let mut state = self.state.write();
            state.lifecycle.mark_participant_status(request, status)?;
        }
        self.wake_capacity();
        Ok(())
    }
    pub fn cleanup_request(&self, request: &RequestKey) -> Result<()> {
        let _changed = RetirementChanged(self, request);
        self.prune();
        let removed = {
            let mut state = self.state.write();

            let ids = state.lifecycle.cleanup_request(request, self.now())?;
            ids.into_iter()
                .filter_map(|id| state.handlers.remove(&id))
                .collect::<Vec<_>>()
        };
        drop(removed);
        self.cancel_bootstrap(request);
        self.wake_capacity();
        Ok(())
    }
    async fn ensure_handler_async(
        &self,
        request: &RequestKey,
        node: &str,
        graph: &str,
    ) -> Result<(Arc<HandlerSet>, bool)> {
        {
            let state = self.state.read();
            if let Some(id) = state.lifecycle.handler(request, node) {
                return Ok((state.handlers[&id].clone(), false));
            }
        }
        let callback = self.bootstrap.lock().unwrap().clone();
        let asynchronous = self.async_bootstrap.lock().unwrap().clone().or_else(|| {
            if callback.is_none() {
                self.default_async_bootstrap.lock().unwrap().clone()
            } else {
                None
            }
        });
        let (generation, owner, flight) = {
            let mut state = self.state.write();
            if let Some(id) = state.lifecycle.handler(request, node) {
                return Ok((state.handlers[&id].clone(), false));
            }
            if state.native_scopes.contains_key(request) {
                return Err(Error::Protocol("native origin has no captured handler for this target; dynamic SDK bootstrap is unsupported".into()));
            }
            if callback.is_none() && asynchronous.is_none() {
                return Err(Error::Runtime(format!("no handler for {node}")));
            }
            let (generation, owner) = state.lifecycle.begin_bootstrap(request, graph)?;
            let flight = state
                .bootstraps
                .entry(request.clone())
                .or_insert_with(|| Arc::new(Flight::new()))
                .clone();
            (generation, owner, flight)
        };
        if owner {
            let outcome = crate::support::task::catch_result(
                async {
                    if let Some(callback) = asynchronous {
                        callback(self, request.clone(), node.into(), graph.into(), generation)
                            .await?;
                        // Completion is the bootstrap barrier. Commit under the
                        // lifecycle lock below; an extra executor turn provides
                        // neither a cancellation fence nor stronger ordering.
                        Ok(())
                    } else {
                        callback.unwrap()(self, request, node, graph, generation)
                    }
                },
                "bootstrap panicked",
            )
            .await;
            let (outcome, removed) = {
                let mut state = self.state.write();
                let outcome = if state.lifecycle.is_terminal(request) {
                    Err(Error::Runtime(
                        "request became terminal during bootstrap".into(),
                    ))
                } else {
                    outcome
                        .and_then(|()| state.lifecycle.finish_bootstrap(request, node, generation))
                };
                let removed = if outcome.is_err() {
                    state
                        .lifecycle
                        .abort_bootstrap(request, generation)
                        .into_iter()
                        .filter_map(|id| state.handlers.remove(&id))
                        .collect::<Vec<_>>()
                } else {
                    vec![]
                };
                state.bootstraps.remove(request);
                (outcome, removed)
            };
            drop(removed);
            flight.complete(outcome.map(|()| DispatchResult::Accepted(Value::Null)));
        }
        flight
            .future()
            .await
            .ok_or_else(|| Error::Runtime("bootstrap owner stopped".into()))??;
        let state = self.state.read();
        let id = state
            .lifecycle
            .handler(request, node)
            .ok_or_else(|| Error::Runtime(format!("bootstrap did not register {node}")))?;
        Ok((state.handlers[&id].clone(), true))
    }
    pub fn dispatch(
        &self,
        event: &Event,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
    ) -> Result<DispatchResult> {
        self.dispatch_new(event, node, graph, work_id, None)
    }
    pub fn dispatch_new(
        &self,
        event: &Event,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
        on_new: Option<OnNew>,
    ) -> Result<DispatchResult> {
        self.dispatch_scoped(event, node, graph, work_id, on_new, 0)
    }
    pub fn dispatch_scoped(
        &self,
        event: &Event,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
        on_new: Option<OnNew>,
        local_owner_identity: u64,
    ) -> Result<DispatchResult> {
        crate::support::task::block_on(self.dispatch_scoped_async(
            event,
            node,
            graph,
            work_id,
            on_new,
            local_owner_identity,
        ))
    }
    pub async fn dispatch_scoped_async(
        &self,
        event: &Event,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
        on_new: Option<OnNew>,
        local_owner_identity: u64,
    ) -> Result<DispatchResult> {
        self.dispatch_observed_async(
            event,
            node,
            graph,
            work_id,
            on_new,
            local_owner_identity,
            None,
        )
        .await
    }
    pub async fn dispatch_observed_async(
        &self,
        event: &Event,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
        on_new: Option<OnNew>,
        local_owner_identity: u64,
        retirement_observer: Option<RetirementObserver>,
    ) -> Result<DispatchResult> {
        self.dispatch_message_async(std::borrow::Cow::Borrowed(event), node, graph, work_id,
            on_new, local_owner_identity, retirement_observer, false).await
    }
    pub async fn dispatch_owned_async(
        &self,
        event: Event,
        node: &str,
        graph: &str,
    ) -> Result<DispatchResult> {
        self.dispatch_message_async(std::borrow::Cow::Owned(event), node, graph, None,
            None, 0, None, false).await
    }
    pub(crate) async fn dispatch_owned_validated_async(
        &self,
        event: Event,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
        retirement_observer: Option<RetirementObserver>,
    ) -> Result<DispatchResult> {
        self.dispatch_message_async(
            std::borrow::Cow::Owned(event),
            node,
            graph,
            work_id,
            None,
            0,
            retirement_observer,
            true,
        )
        .await
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn dispatch_observed_validated_async(
        &self,
        event: &Event,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
        on_new: Option<OnNew>,
        local_owner_identity: u64,
        retirement_observer: Option<RetirementObserver>,
    ) -> Result<DispatchResult> {
        self.dispatch_message_async(
            std::borrow::Cow::Borrowed(event),
            node,
            graph,
            work_id,
            on_new,
            local_owner_identity,
            retirement_observer,
            true,
        )
        .await
    }
    pub(crate) async fn dispatch_owned_scoped_validated_async(
        &self,
        event: Event,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
        on_new: Option<OnNew>,
        local_owner_identity: u64,
        retirement_observer: Option<RetirementObserver>,
    ) -> Result<DispatchResult> {
        self.dispatch_message_async(
            std::borrow::Cow::Owned(event),
            node,
            graph,
            work_id,
            on_new,
            local_owner_identity,
            retirement_observer,
            true,
        )
        .await
    }
    async fn dispatch_message_async(
        &self,
        message: std::borrow::Cow<'_, Event>,
        node: &str,
        graph: &str,
        work_id: Option<&str>,
        on_new: Option<OnNew>,
        local_owner_identity: u64,
        retirement_observer: Option<RetirementObserver>,
        already_validated: bool,
    ) -> Result<DispatchResult> {
        let event = message.as_ref();
        if !already_validated {
            event.validate()?;
        }
        crate::nonempty(graph, "graph_id")?;
        if let Some(work) = work_id {
            crate::nonempty(work, "work_id")?;
        }
        let routed_dp = if let Some(meta) = match event {
            Event::DataEvent(data) => Some(&data.framework_meta),
            Event::DataEventBatch(batch) => batch.events.first().map(|data| &data.framework_meta),
            _ => None,
        } {
            match meta.get(crate::protocol::events::ROUTED_DP_INDEX) {
                Some(value)=>Some(value.as_i64().filter(|dp|*dp>=0)
                    .ok_or_else(||Error::Protocol("invalid routed DP at admission".into()))?),
                None=>None,
            }
        } else {None};
        let request_key = event.request().clone();
        let request = &request_key;
        let key = DeliveryKey::for_event(event);
        let family = key.family;
        let diagnostic=if family==MessageFamily::Data {
            crate::observability::first_output::FirstOutput::once_for_target("data_dispatch",request,node)
        } else {Default::default()};
        let discarded = if work_id.is_some() {
            DispatchResult::DiscardedWork
        } else {
            DispatchResult::Accepted(Value::Null)
        };
        let terminal_status = match event {
            Event::ResultEnvelope(v) => v.terminal_status,
            _ => None,
        };
        let finish = matches!(event,Event::ResultEnvelope(v) if v.kind==ResultKind::SystemFinish);
        let (tail, _ingress, native_admission, prefetched_handler) = loop {
            let prepared = (|| -> Result<DispatchStart> {
                let now = self.now();
                if !finish {
                    let state = self.state.read();
                    if !state.lifecycle.has_expired(now) {
                        let (retained_graph, disposition, handler_id) =
                            state.lifecycle.inspect_dispatch(event, node);
                        if retained_graph.is_some_and(|bound| bound != graph) {
                            return Err(Error::Protocol("request graph identity conflict".into()));
                        }
                        if disposition != IngressDisposition::Retiring {
                            let mut flight_shard = self.flights[flight_shard_index(request)].lock();
                            if flight_shard.contains(&key) {
                                return Err(Error::Protocol(format!(
                                    "physical delivery already active: {:?} {} at {}",
                                    key.family, key.message_id, node
                                )));
                            }
                            if disposition == IngressDisposition::CancelledDataTail {
                                return Ok(DispatchStart::Accepted(discarded.clone()));
                            }
                            let rejection = match disposition {
                                IngressDisposition::Closing => {
                                    Some(Error::Runtime("late business message while closing".into()))
                                }
                                IngressDisposition::Terminal => {
                                    Some(Error::Runtime("late business message after terminal state".into()))
                                }
                                _ => None,
                            }
                            .or_else(|| {
                                (!state.finishes.is_empty() && state.finishes.contains_key(request)).then(|| {
                                    Error::Runtime("message during terminal acceptance".into())
                                })
                            });
                            if let Some(error) = rejection {
                                return Err(error);
                            }
                            flight_shard.insert(key.clone());
                            drop(flight_shard);
                            self.ingress.begin(request);
                            let ingress = IngressOwner {
                                ledger: self.ingress.clone(),
                                request: request.clone(),
                            };
                            let tail = disposition == IngressDisposition::AcknowledgeTail;
                            let (native_admission, handler) = if tail {
                                (None, None)
                            } else {
                                let native_admission = (family == MessageFamily::Data && !state.native_scopes.is_empty())
                                    .then(|| state.native_scopes.get(request).map(|(binding, _)| binding.clone()))
                                    .flatten();
                                let handler = handler_id.and_then(|id| state.handlers.get(&id).cloned());
                                (native_admission, handler)
                            };
                            return Ok(DispatchStart::Owner {
                                tail,
                                ingress,
                                native_admission,
                                handler,
                            });
                        }
                    }
                }
                let mut state = self.state.write();
                state.lifecycle.expire(now);
                if state
                    .lifecycle
                    .retained_graph_id(request)
                    .is_some_and(|bound| bound != graph)
                {
                    return Err(Error::Protocol("request graph identity conflict".into()));
                }
                // A cancelled/retiring tail must not settle work still owned by
                // the original physical delivery. Reject duplicates before any
                // tail acknowledgement or retirement wait can change ownership.
                let mut flight_shard = self.flights[flight_shard_index(request)].lock();
                if flight_shard.contains(&key) {
                    return Err(Error::Protocol(format!(
                        "physical delivery already active: {:?} {} at {}",
                        key.family, key.message_id, node
                    )));
                }
                let disposition = state.lifecycle.disposition(event);
                if disposition == IngressDisposition::Retiring {
                    state.next_retirement_waiter += 1;
                    let id = state.next_retirement_waiter;
                    let (ready, wait) = crate::support::promise::promise();
                    state
                        .retirement_waiters
                        .entry(request.clone())
                        .or_default()
                        .insert(id, ready);
                    self.has_retirement_waiters
                        .store(true, std::sync::atomic::Ordering::Release);
                    return Ok(DispatchStart::Wait(id, wait));
                }

                if disposition == IngressDisposition::CancelledDataTail {
                    return Ok(DispatchStart::Accepted(discarded.clone()));
                }
                let rejection = match disposition {
                    IngressDisposition::Closing => {
                        Some(Error::Runtime("late business message while closing".into()))
                    }
                    IngressDisposition::Terminal => Some(if finish {
                        Error::Protocol("terminal message conflicts with accepted terminal".into())
                    } else {
                        Error::Runtime("late business message after terminal state".into())
                    }),
                    _ => None,
                }
                .or_else(|| {
                    state.finishes.get(request).map(|_| {
                        if finish {
                            Error::Protocol("conflicting SYSTEM_FINISH in flight".into())
                        } else {
                            Error::Runtime("message during terminal acceptance".into())
                        }
                    })
                });
                if let Some(error) = rejection {
                    return Err(error);
                }
                if finish {
                    state.finishes.insert(request.clone(), key.clone());
                }
                self.ingress.begin(request);
                let ingress = IngressOwner {
                    ledger: self.ingress.clone(),
                    request: request.clone(),
                };
                flight_shard.insert(key.clone());
                drop(flight_shard);
                let tail = disposition == IngressDisposition::AcknowledgeTail;
                let (native_admission, handler) = if tail {
                    (None, None)
                } else {
                    let native_admission = (family == MessageFamily::Data)
                        .then(|| state.native_scopes.get(request).map(|(binding, _)| binding.clone()))
                        .flatten();
                    let handler = state
                        .lifecycle
                        .handler(request, node)
                        .and_then(|id| state.handlers.get(&id).cloned());
                    (native_admission, handler)
                };
                Ok(DispatchStart::Owner {
                    tail,
                    ingress,
                    native_admission,
                    handler,
                })
            })()?;
            match prepared {
                DispatchStart::Wait(id, ready) => {
                    let _waiting = RetirementWait {
                        registry: self,
                        request,
                        id,
                        observer: retirement_observer.clone(),
                    };
                    if let Some(observer) = &retirement_observer {
                        observer(true);
                    }
                    ready
                        .await
                        .ok_or_else(|| Error::Runtime("retirement owner stopped".into()))?;
                }
                DispatchStart::Accepted(value) => return Ok(value),
                DispatchStart::Owner {
                    tail,
                    ingress,
                    native_admission,
                    handler,
                } => break (tail, ingress, native_admission, handler),
            }
        };
        diagnostic.mark("lifecycle_admitted");
        let _delivery = DeliveryOwner {
            registry: self,
            key: key.clone(),
            finish,
        };
        let mut rollback: Option<Rollback> = None;
        let outcome = crate::support::task::catch_result(
            async {
                let event = message.as_ref();
                if tail {
                    return Ok(discarded.clone());
                }
                let (mut permit, admission_awaited) = if family == MessageFamily::Data {
                    self.admit_async(request, node, graph, "data_admission", native_admission.as_ref(), true)
                        .await
                        .map_err(pre_handler_rejection)?
                } else {
                    (None, false)
                };
                diagnostic.mark("admission_ready");
                if let (Some(permit),Some(dp))=(&mut permit,routed_dp) {permit.bind_dp(dp)?;}
                let (handlers, bootstrapped) = if let Some(handlers) = prefetched_handler.filter(|_| !admission_awaited) {
                    (handlers, false)
                } else {
                    match self.ensure_handler_async(request, node, graph).await {
                    Ok(result) => result,
                    Err(error) => {
                        // Bootstrap can suspend while the original owner
                        // physically retires. Reclassify this exact event under
                        // the existing lifecycle policy; only proven tails may
                        // be acknowledged, never fresh work or conflicting ends.
                        if matches!(self.state.read().lifecycle.disposition(event),
                            IngressDisposition::CancelledDataTail | IngressDisposition::AcknowledgeTail)
                        {
                            return Ok(discarded.clone());
                        }
                        return Err(pre_handler_rejection(error));
                    }
                    }
                };
                diagnostic.mark("handler_ready");
                if let Some(permit) = &mut permit {
                    permit.commit();
                }
                if bootstrapped || admission_awaited || finish {
                    let state = self.state.read();
                    match state.lifecycle.disposition(event) {
                        IngressDisposition::CancelledDataTail | IngressDisposition::AcknowledgeTail =>
                            return Ok(discarded.clone()),
                        IngressDisposition::Terminal => {
                            return Err(Error::DeliveryRejected(
                                "message became terminal during bootstrap".into(),
                            ))
                        }
                        _ => {}
                    }
                }
                if handlers.requires_work
                    && matches!(
                        family,
                        MessageFamily::Data | MessageFamily::Settlement | MessageFamily::Lease
                    )
                    && work_id.is_none()
                    && !(local_owner_identity != 0
                        && handlers.owner_identity == local_owner_identity)
                {
                    return Err(Error::DeliveryRejected(
                        "execution delivery requires work ownership".into(),
                    ));
                }
                if !handlers.handlers.contains_key(&family)
                    && !handlers.async_handlers.contains_key(&family)
                {
                    return Err(Error::DeliveryRejected(format!(
                        "no {} handler for {node}",
                        format!("{family:?}").to_lowercase()
                    )));
                }
                if let Some(on_new) = &on_new {
                    rollback = on_new()?;
                }
                diagnostic.mark("delivery_begin_selected");
                let started = if family != MessageFamily::Work {
                    if let Some(begin) = &handlers.async_delivery_begin {
                        begin(event.clone(), work_id.map(str::to_owned)).await?;
                        true
                    } else if let Some(begin) = &handlers.delivery_begin {
                        begin(event, work_id)?;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                diagnostic.mark("delivery_begin_finished");
                // Preserve the caller's borrow for synchronous completion hooks.
                // Only an owned input needs a retained copy before it moves to
                // an async business handler.
                let needs_end = started
                    && (handlers.async_delivery_end.is_some() || handlers.delivery_end.is_some());
                let end_event = needs_end.then(|| match &message {
                    std::borrow::Cow::Borrowed(event) => std::borrow::Cow::Borrowed(*event),
                    std::borrow::Cow::Owned(event) => std::borrow::Cow::Owned(event.clone()),
                });
                let result = crate::support::task::catch_result(
                    async {
                        let event = message.as_ref();
                        let skip_readmission = !started
                            && !bootstrapped
                            && !admission_awaited
                            && self.is_sync_only_admission(native_admission.as_ref());
                        if family == MessageFamily::Data && !skip_readmission {
                            if let (Some(mut permit), _) = self
                                .admit_async(request, node, graph, "data_readmission", native_admission.as_ref(), true)
                                .await
                                .map_err(pre_handler_rejection)?
                            {
                                if let Some(dp)=routed_dp {permit.bind_dp(dp)?;}
                                permit.commit();
                            }
                        }
                        diagnostic.mark("delivery_admitted");
                        let materialized = if family == MessageFamily::Data {
                            if let Some(materialize) = &handlers.async_materialize {
                                Some(materialize(event.clone()).await?)
                            } else {
                                handlers
                                    .materialize
                                    .as_ref()
                                    .map(|materialize| materialize(event))
                                    .transpose()?
                            }
                        } else {
                            None
                        };
                        diagnostic.mark("materialized");
                        if let Some(materialized) = &materialized {
                            if materialized.request() != request
                                || materialized.message_id() != event.message_id()
                                || MessageFamily::for_event(materialized) != family
                            {
                                return Err(Error::Protocol(
                                    "materializer changed delivery identity".into(),
                                ));
                            }
                        }
                        if let Some(handler) = handlers.async_handlers.get(&family) {
                            // The async handler already takes ownership. Keep
                            // the original event for delivery_end, but transfer
                            // a newly materialized input instead of cloning it.
                            handler(materialized.unwrap_or_else(||message.into_owned()), work_id.map(str::to_owned))
                                .await
                                .map(DispatchResult::Accepted)
                        } else {
                            let input = materialized.as_ref().unwrap_or(message.as_ref());
                            handlers.handlers[&family](input, work_id).map(DispatchResult::Accepted)
                        }
                    },
                    "transport handler panicked",
                )
                .await;
                diagnostic.mark("handler_returned");
                if needs_end {
                    if let Some(end) = &handlers.async_delivery_end {
                        end(end_event.unwrap().into_owned(), work_id.map(str::to_owned)).await?;
                    } else if let Some(end) = &handlers.delivery_end {
                        end(end_event.as_ref().unwrap().as_ref(), work_id)?;
                    }
                }
                result
            },
            "transport handler panicked",
        )
        .await;
        let (mut outcome, removed) = if outcome.is_ok() && finish {
            let mut state = self.state.write();
            let mut outcome = outcome;
            let mut removed = vec![];
            let status = terminal_status;
            match state.lifecycle.mark_terminal(request, status, self.now()) {
                Ok(ids) => {
                    removed = ids
                        .into_iter()
                        .filter_map(|id| state.handlers.remove(&id))
                        .collect()
                }
                Err(error) => outcome = Err(error),
            }
            (outcome, removed)
        } else {
            (outcome, vec![])
        };
        drop(removed);
        if outcome.is_err() {
            if let Some(rollback) = rollback {
                if let Err(error) = rollback() {
                    outcome = Err(error);
                }
            }
        }
        if finish && outcome.is_ok() {
            self.cancel_bootstrap(request);
        }
        self.wake_retirement(request);
        outcome
    }
}

// Bootstrap has not invoked the business handler. Keep retryable admission
// errors intact and distinguish a confirmed rejection from a handler failure.
fn pre_handler_rejection(error: Error) -> Error {
    match error {
        Error::ResourceBusy(_)
        | Error::RpcBusy(_)
        | Error::Settled
        | Error::DeliveryRejected(_) => error,
        error => Error::DeliveryRejected(error.to_string()),
    }
}

pub fn public_config(raw: &Value) -> Result<Duration> {
    let values = raw
        .as_object()
        .ok_or_else(|| Error::Protocol("transport config must be a mapping".into()))?;
    for key in values.keys() {
        if !matches!(key.as_str(), "terminal_ttl_s" | "bootstrap_timeout_s") {
            return Err(Error::Protocol(format!(
                "unknown transport config field: {key}"
            )));
        }
    }
    let ttl = match values.get("terminal_ttl_s") {
        None => 300.0,
        Some(value) => value
            .as_f64()
            .filter(|ttl| ttl.is_finite() && *ttl > 0.0)
            .ok_or_else(|| Error::Protocol("terminal_ttl_s must be finite and positive".into()))?,
    };
    crate::support::deadline::duration_from_seconds(ttl)
}

#[cfg(test)]
mod callback_owner_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn cleanup_observer_retains_proof_past_idle_ttl_until_owner_cleanup() {
        let registry = HandlerRegistry::new(Duration::from_millis(2)).unwrap();
        let request = RequestKey::new("long-graph", "early-participant").unwrap();
        registry.bind_graph(&request, "graph", None).unwrap();
        let lease = registry.begin_retiring(&request).unwrap();
        registry.retire_request_confirmed(&request, Some(&lease), "graph").unwrap();
        std::thread::sleep(Duration::from_millis(10));
        assert!(crate::support::task::block_on(registry.wait_cleanup_confirmed(&request, "graph")).unwrap());
        assert!(!crate::support::task::block_on(registry.wait_cleanup_confirmed(&request, "other")).unwrap());
        registry.acknowledge_cleanup(&request, "graph");
        registry.cleanup_request(&request).unwrap();
        std::thread::sleep(Duration::from_millis(10));
        assert!(!crate::support::task::block_on(registry.wait_cleanup_confirmed(&request, "graph")).unwrap());
    }

    #[test]
    fn cleanup_observer_joins_retirement_cas_without_inventing_proof() {
        use std::future::Future;
        use std::task::{Context, Poll, Wake, Waker};
        struct WakeCount(AtomicUsize);
        impl Wake for WakeCount {
            fn wake(self: Arc<Self>) { self.0.fetch_add(1, Ordering::SeqCst); }
        }
        let wake = Arc::new(WakeCount(AtomicUsize::new(0)));
        let waker = Waker::from(wake.clone());
        let mut cx = Context::from_waker(&waker);
        let registry = HandlerRegistry::new(Duration::from_secs(300)).unwrap();
        for confirmed in [false, true] {
            let request = RequestKey::new("cleanup-cas", if confirmed {"confirmed"} else {"abandoned"}).unwrap();
            registry.bind_graph(&request, "graph", None).unwrap();
            let lease = registry.begin_retiring(&request).unwrap();
            let mut observing = Box::pin(registry.wait_cleanup_confirmed(&request, "graph"));
            assert!(observing.as_mut().poll(&mut cx).is_pending());
            assert_eq!(registry.state.read().retirement_waiters[&request].len(), 1);
            if confirmed {
                registry.retire_request_confirmed(&request, Some(&lease), "graph").unwrap();
            } else {
                registry.cancel_retiring(&request, &lease);
            }
            assert!(matches!(observing.as_mut().poll(&mut cx), Poll::Ready(Ok(value)) if value == confirmed));
            drop(observing);
            assert!(!registry.state.read().retirement_waiters.contains_key(&request));
            let mut wrong_graph = Box::pin(registry.wait_cleanup_confirmed(&request, "different"));
            assert!(matches!(wrong_graph.as_mut().poll(&mut cx), Poll::Ready(Ok(false))));
        }
        // A new incarnation may retire before an old observer is scheduled.
        // Its successful proof must not complete the cancelled old lease.
        let rebound = RequestKey::new("cleanup-cas", "rebound").unwrap();
        registry.bind_graph(&rebound, "graph", None).unwrap();
        let old_lease = registry.begin_retiring(&rebound).unwrap();
        let mut old_observer = Box::pin(registry.wait_cleanup_confirmed(&rebound, "graph"));
        assert!(old_observer.as_mut().poll(&mut cx).is_pending());
        registry.cancel_retiring(&rebound, &old_lease);
        registry.bind_graph(&rebound, "graph", None).unwrap();
        let new_lease = registry.begin_retiring(&rebound).unwrap();
        registry.retire_request_confirmed(&rebound, Some(&new_lease), "graph").unwrap();
        assert!(matches!(old_observer.as_mut().poll(&mut cx), Poll::Ready(Ok(false))));
        // Cancelling an observer only unregisters its notification. The same
        // native retirement lease remains owned and may complete afterwards.
        let cancelled = RequestKey::new("cleanup-cas", "observer-dropped").unwrap();
        registry.bind_graph(&cancelled, "graph", None).unwrap();
        let lease = registry.begin_retiring(&cancelled).unwrap();
        let mut observer = Box::pin(registry.wait_cleanup_confirmed(&cancelled, "graph"));
        assert!(observer.as_mut().poll(&mut cx).is_pending());
        drop(observer);
        assert!(!registry.state.read().retirement_waiters.contains_key(&cancelled));
        assert!(registry.state.read().lifecycle.owns_retirement(&cancelled, &lease));
        registry.retire_request_confirmed(&cancelled, Some(&lease), "graph").unwrap();
        let mut late = Box::pin(registry.wait_cleanup_confirmed(&cancelled, "graph"));
        assert!(matches!(late.as_mut().poll(&mut cx), Poll::Ready(Ok(true))));
        assert!(wake.0.load(Ordering::SeqCst) >= 2);
        let unknown = RequestKey::new("cleanup-cas", "unknown").unwrap();
        let mut missing = Box::pin(registry.wait_cleanup_confirmed(&unknown, "graph"));
        assert!(matches!(missing.as_mut().poll(&mut cx), Poll::Ready(Ok(false))));
    }

    struct OnDrop(Option<Box<dyn FnOnce() + Send + Sync>>);
    impl Drop for OnDrop {
        fn drop(&mut self) {
            (self.0.take().unwrap())();
        }
    }
    struct Permit;
    impl AdmissionPermit for Permit {
        fn commit(&mut self) {}
    }

    #[test]
    fn terminal_during_bootstrap_rechecks_exact_control_tail_policy() {
        use crate::protocol::WorkBatch;
        for (terminal, status, opened, accepted) in [
            (TerminalStatus::Cancelled, Some(TerminalStatus::Cancelled), vec![], true),
            (TerminalStatus::Cancelled, Some(TerminalStatus::Failed), vec![], true),
            (TerminalStatus::Succeeded, Some(TerminalStatus::Cancelled), vec![], false),
            (TerminalStatus::Cancelled, None, vec!["new-work".to_string()], false),
        ] {
            let registry = HandlerRegistry::new(Duration::from_secs(300)).unwrap();
            let request = RequestKey::new("terminal-race", "request").unwrap();
            registry.bind_graph(&request, "graph", None).unwrap();
            registry.set_bootstrap(Arc::new(move |registry, request, _, graph, generation| {
                registry.mark_terminal(request, Some(terminal))?;
                // The terminal fence must still reject a stale bootstrap.
                registry.bind_graph(request, graph, Some(generation))?;
                panic!("terminal request was revived");
            }));
            let event = Event::WorkBatch(WorkBatch {
                request: request.clone(), message_id: "fence".into(), opened,
                closed: vec![], terminal_status: status,
                reason: if status.is_some() { "cancel".into() } else { String::new() },
            });
            event.validate().unwrap();
            let result = registry.dispatch(&event, "__work_owner__", "graph", None);
            if accepted { assert_eq!(result.unwrap(), DispatchResult::Accepted(Value::Null)); }
            else { assert!(result.is_err(), "new work or conflicting terminal was acknowledged"); }
            assert!(registry.state.read().lifecycle.is_terminal(&request));
            assert!(registry.delivery_flight_keys().is_empty());
        }
    }

    #[test]
    fn replaced_callback_destructors_can_reenter_registry_setters() {
        let registry = Arc::new(HandlerRegistry::new(Duration::from_secs(300)).unwrap());
        let completed = Arc::new(AtomicUsize::new(0));
        let probe = || {
            let weak = Arc::downgrade(&registry);
            let completed = completed.clone();
            OnDrop(Some(Box::new(move || {
                let registry = weak.upgrade().unwrap();
                // A failure is immediate, rather than hanging this regression
                // if a destructor ever runs under one of these mutexes.
                assert!(registry.bootstrap.try_lock().is_ok());
                assert!(registry.async_bootstrap.try_lock().is_ok());
                assert!(registry.admission_bindings.try_lock().is_ok());
                registry.set_bootstrap(Arc::new(|_, _, _, _, _| Ok(())));
                registry.set_admission(Arc::new(|_, _, _| Ok(Box::new(Permit))));
                completed.fetch_add(1, Ordering::SeqCst);
            })))
        };
        let owner = probe();
        registry.set_bootstrap(Arc::new(move |_, _, _, _, _| {
            let _ = &owner;
            Ok(())
        }));
        registry.set_bootstrap(Arc::new(|_, _, _, _, _| Ok(())));
        let owner = probe();
        registry.set_admission(Arc::new(move |_, _, _| {
            let _ = &owner;
            Ok(Box::new(Permit))
        }));
        registry.set_admission(Arc::new(|_, _, _| Ok(Box::new(Permit))));
        let owner = probe();
        registry.set_admission_async(Arc::new(move |_, _, _| {
            let _ = &owner;
            Box::pin(async { Ok(Box::new(Permit) as Box<dyn AdmissionPermit>) })
        }));
        registry.set_admission_async(Arc::new(|_, _, _| {
            Box::pin(async { Ok(Box::new(Permit) as Box<dyn AdmissionPermit>) })
        }));
        let owner = probe();
        registry.set_admission_async(Arc::new(move |_, _, _| {
            let _ = &owner;
            Box::pin(async { Ok(Box::new(Permit) as Box<dyn AdmissionPermit>) })
        }));
        // Switching to synchronous admission also releases the old async owner.
        registry.set_admission(Arc::new(|_, _, _| Ok(Box::new(Permit))));
        let owner = probe();
        registry.set_bootstrap_async(Arc::new(move |_, _, _, _, _| {
            let _ = &owner;
            Box::pin(async { Ok(()) })
        }));
        registry.set_bootstrap_async(Arc::new(|_, _, _, _, _| Box::pin(async { Ok(()) })));
        assert_eq!(completed.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn registration_rollback_waits_for_physical_delivery() {
        let registry = HandlerRegistry::new(Duration::from_secs(300)).unwrap();
        let request = RequestKey::new("rollback", "active").unwrap();
        let generation = registry.bind_graph(&request, "graph", None).unwrap();
        let key = DeliveryKey {
            request: request.clone(),
            family: MessageFamily::Data,
            message_id: "active".into(),
        };
        registry.flights[flight_shard_index(&request)].lock().insert(key.clone());
        registry.ingress.begin(&request);
        assert!(!registry.rollback_registration(&request, "graph", generation, None));
        registry.flights[flight_shard_index(&request)].lock().remove(&key);
        registry.ingress.end(&request).unwrap();
        assert!(registry.rollback_registration(&request, "graph", generation, None));
    }

    fn materialized_fixture(width:usize)->Event {
        let fixtures:Value=serde_json::from_str(include_str!("../../../tests/fixtures/protocol.json")).unwrap();
        let mut wire=fixtures["events"].as_array().unwrap().iter()
            .find(|wire|wire["message_type"]=="data_event").unwrap().clone();
        for i in 0..width {
            wire["payload"].as_object_mut().unwrap().insert(format!("field_{i}"),
                serde_json::json!({"text":"materialized payload 雪".repeat(8),"array":[1,true,null,3.25]}));
        }
        crate::protocol::codec::event_from_wire_owned(wire).unwrap()
    }

    #[test]
    fn materialized_input_stays_owned_across_handler_wait_and_original_end_hook() {
        use std::future::Future;
        let registry=HandlerRegistry::new(Duration::from_secs(300)).unwrap();
        let original=materialized_fixture(32);
        let node=match &original {Event::DataEvent(data)=>data.target_node.clone(),_=>unreachable!()};
        registry.bind_graph(original.request(),"graph",None).unwrap();
        let materialized_storage=Arc::new(AtomicUsize::new(0));
        let entered=Arc::new(AtomicUsize::new(0));
        let ended=Arc::new(AtomicUsize::new(0));
        let (release,waiting)=crate::support::promise::promise::<()>();
        let waiting=Arc::new(Mutex::new(Some(waiting)));
        let mut handlers=HandlerSet::default();
        handlers.async_delivery_begin=Some(Arc::new(|_,_|Box::pin(async {Ok(())})));
        let storage=materialized_storage.clone();
        handlers.async_materialize=Some(Arc::new(move |mut input| {
            let Event::DataEvent(data)=&mut input else {unreachable!()};
            data.payload.insert("materialized_storage".into(),Value::String("retained materialized input".repeat(4096)));
            storage.store(data.payload["materialized_storage"].as_str().unwrap().as_ptr() as usize,Ordering::SeqCst);
            Box::pin(async move {Ok(input)})
        }));
        let storage=materialized_storage.clone();let observed=entered.clone();
        handlers.async_handlers.insert(MessageFamily::Data,Arc::new(move |input,_| {
            let Event::DataEvent(data)=&input else {unreachable!()};
            assert_eq!(data.payload["materialized_storage"].as_str().unwrap().as_ptr() as usize,storage.load(Ordering::SeqCst));
            observed.fetch_add(1,Ordering::SeqCst);
            let wait=waiting.lock().unwrap().take().unwrap();
            Box::pin(async move {
                wait.await.ok_or_else(||Error::Runtime("test release owner stopped".into()))?;
                let Event::DataEvent(data)=input else {unreachable!()};
                assert!(data.payload["materialized_storage"].as_str().unwrap().starts_with("retained materialized input"));
                Ok(Value::Null)
            })
        }));
        let end=ended.clone();
        handlers.async_delivery_end=Some(Arc::new(move |input,_| {
            let Event::DataEvent(data)=input else {unreachable!()};
            assert!(!data.payload.contains_key("materialized_storage"),"delivery_end lost its original event");
            end.fetch_add(1,Ordering::SeqCst);
            Box::pin(async {Ok(())})
        }));
        registry.register(original.request(),&node,handlers,None).unwrap();
        let mut operation=Box::pin(registry.dispatch_scoped_async(&original,&node,"graph",None,None,0));
        let waker=futures_util::task::noop_waker();
        let mut cx=std::task::Context::from_waker(&waker);
        assert!(operation.as_mut().poll(&mut cx).is_pending());
        assert_eq!(entered.load(Ordering::SeqCst),1);
        assert_eq!(ended.load(Ordering::SeqCst),0);
        assert_eq!(registry.snapshot()["delivery_flights"],1);
        release.resolve(());
        assert!(matches!(operation.as_mut().poll(&mut cx),std::task::Poll::Ready(Ok(DispatchResult::Accepted(_)))));
        assert_eq!(ended.load(Ordering::SeqCst),1);
        assert_eq!(registry.snapshot()["delivery_flights"],0);
    }

    #[test]
    #[ignore="manual actual HandlerRegistry materialization/dispatch CPU comparison"]
    fn materialized_dispatch_cost() {
        #[cfg(target_os="linux")]
        fn cpu()->u64 {
            #[repr(C)] struct Time {sec:std::os::raw::c_long,ns:std::os::raw::c_long}
            unsafe extern "C" {fn clock_gettime(clock:std::os::raw::c_int,time:*mut Time)->std::os::raw::c_int;}
            let mut time=Time{sec:0,ns:0};assert_eq!(unsafe{clock_gettime(3,&mut time)},0);
            time.sec as u64*1_000_000_000+time.ns as u64
        }
        #[cfg(not(target_os="linux"))] fn cpu()->u64 {0}
        for width in [0,32,256] {
            let event=materialized_fixture(width);
            let node=match &event {Event::DataEvent(data)=>data.target_node.clone(),_=>unreachable!()};
            let registry=HandlerRegistry::new(Duration::from_secs(300)).unwrap();
            registry.bind_graph(event.request(),"graph",None).unwrap();
            let called=Arc::new(AtomicUsize::new(0));let count_calls=called.clone();
            let mut handlers=HandlerSet::default();
            handlers.async_delivery_begin=Some(Arc::new(|_,_|Box::pin(async {Ok(())})));
            handlers.async_delivery_end=Some(Arc::new(|_,_|Box::pin(async {Ok(())})));
            handlers.async_materialize=Some(Arc::new(|input|Box::pin(async move {Ok(input)})));
            handlers.async_handlers.insert(MessageFamily::Data,Arc::new(move |input,_| {
                count_calls.fetch_add(1,Ordering::Relaxed);
                Box::pin(async move {std::hint::black_box(input);Ok(Value::Null)})
            }));
            registry.register(event.request(),&node,handlers,None).unwrap();
            let count=if width==256 {256}else{2000};
            for round in 0..6 {
                let before=called.load(Ordering::Relaxed);let cpu_start=cpu();let start=Instant::now();
                for _ in 0..count {
                    let result=registry.dispatch(&event,&node,"graph",None).unwrap();
                    std::hint::black_box(result);
                }
                let wall=start.elapsed().as_nanos();let used=cpu()-cpu_start;
                assert_eq!(called.load(Ordering::Relaxed)-before,count);
                println!("materialized_dispatch width={width} round={round} count={count} wall_ns={:.1} cpu_ns={:.1}",wall as f64/count as f64,used as f64/count as f64);
            }
        }
    }

    #[test]
    #[ignore="manual actual HandlerRegistry snapshot/dispatch CPU comparison"]
    fn registered_handler_snapshot_cost() {
        fn cpu()->u64 {
            #[repr(C)] struct Time {sec:std::os::raw::c_long,ns:std::os::raw::c_long}
            unsafe extern "C" {fn clock_gettime(clock:std::os::raw::c_int,time:*mut Time)->std::os::raw::c_int;}
            let mut time=Time{sec:0,ns:0};assert_eq!(unsafe{clock_gettime(3,&mut time)},0);
            time.sec as u64*1_000_000_000+time.ns as u64
        }
        let families=[MessageFamily::Data,MessageFamily::Settlement,MessageFamily::Lease,MessageFamily::Result,MessageFamily::Work];
        for family_count in [1,3,5] {
            let event=materialized_fixture(0);
            let node=match &event {Event::DataEvent(data)=>data.target_node.clone(),_=>unreachable!()};
            let registry=HandlerRegistry::new(Duration::from_secs(300)).unwrap();
            registry.bind_graph(event.request(),"graph",None).unwrap();
            let mut handlers=HandlerSet::default();
            for family in families.iter().take(family_count) {
                handlers.handlers.insert(*family,Arc::new(|_,_|Ok(Value::Null)));
                handlers.async_handlers.insert(*family,Arc::new(|input,_|Box::pin(async move {std::hint::black_box(input);Ok(Value::Null)})));
            }
            handlers.async_delivery_begin=Some(Arc::new(|_,_|Box::pin(async {Ok(())})));
            handlers.async_delivery_end=Some(Arc::new(|_,_|Box::pin(async {Ok(())})));
            registry.register(event.request(),&node,handlers,None).unwrap();
            for round in 0..8 {
                for mode in if round%2==0 {[0,1]}else{[1,0]} {
                    let count=if mode==0 {40000}else{4000};let c0=cpu();let t0=Instant::now();
                    if mode==0 {for _ in 0..count {std::hint::black_box(crate::support::task::block_on(registry.ensure_handler_async(event.request(),&node,"graph")).unwrap());}}
                    else {for _ in 0..count {std::hint::black_box(registry.dispatch(&event,&node,"graph",None).unwrap());}}
                    println!("HANDLER_SNAPSHOT_COST {}",serde_json::json!({"family_count":family_count,"round":round,"mode":mode,"count":count,"wall_ns":t0.elapsed().as_nanos() as f64/count as f64,"cpu_ns":(cpu()-c0) as f64/count as f64}));
                }
            }
        }
    }


    #[test]
    fn registered_handler_snapshot_retains_exact_callbacks_through_replacement_and_failure() {
        use std::future::Future;
        struct CallbackOwner {registry:std::sync::Weak<HandlerRegistry>,dropped:Arc<AtomicUsize>}
        impl Drop for CallbackOwner {fn drop(&mut self) {
            let registry=self.registry.upgrade().unwrap();
            assert!(registry.state.try_write().is_some(),"last callback owner dropped under registry state lock");
            self.dropped.fetch_add(1,Ordering::SeqCst);
        }}
        for fail in [false,true] {
            let registry=Arc::new(HandlerRegistry::new(Duration::from_secs(300)).unwrap());
            let original=materialized_fixture(0);
            let node=match &original {Event::DataEvent(data)=>data.target_node.clone(),_=>unreachable!()};
            registry.bind_graph(original.request(),"graph",None).unwrap();
            let dropped=Arc::new(AtomicUsize::new(0));
            let owner=Arc::new(CallbackOwner{registry:Arc::downgrade(&registry),dropped:dropped.clone()});
            let end_count=Arc::new(AtomicUsize::new(0));let end=end_count.clone();
            let (release,wait)=crate::support::promise::promise::<()>();let wait=Mutex::new(Some(wait));
            let mut first=HandlerSet{owner_identity:11,..Default::default()};
            first.async_delivery_begin=Some(Arc::new(|_,_|Box::pin(async {Ok(())})));
            first.async_delivery_end=Some(Arc::new(move |_,_| {end.fetch_add(1,Ordering::SeqCst);Box::pin(async {Ok(())})}));
            first.async_handlers.insert(MessageFamily::Data,Arc::new(move |_,_| {
                let owner=owner.clone();let wait=wait.lock().unwrap().take().unwrap();
                Box::pin(async move {wait.await.unwrap();std::hint::black_box(owner);if fail {Err(Error::Runtime("actual old callback failed".into()))}else {Ok(Value::from(11))}})
            }));
            registry.register(original.request(),&node,first,None).unwrap();
            let (snapshot, _)=crate::support::task::block_on(registry.ensure_handler_async(original.request(),&node,"graph")).unwrap();
            let (same, _)=crate::support::task::block_on(registry.ensure_handler_async(original.request(),&node,"graph")).unwrap();
            assert!(Arc::ptr_eq(&snapshot,&same));drop(same);drop(snapshot);
            let waker=futures_util::task::noop_waker();let mut cx=std::task::Context::from_waker(&waker);
            let mut operation=Box::pin(registry.dispatch_scoped_async(&original,&node,"graph",None,None,11));
            assert!(operation.as_mut().poll(&mut cx).is_pending());
            let mut second=HandlerSet{owner_identity:22,..Default::default()};
            second.handlers.insert(MessageFamily::Data,Arc::new(|_,_|Ok(Value::from(22))));
            registry.register(original.request(),&node,second,None).unwrap();
            assert_eq!(dropped.load(Ordering::SeqCst),0);
            assert_eq!(end_count.load(Ordering::SeqCst),0);
            assert_eq!(registry.snapshot()["delivery_flights"],1);
            let (current, _)=crate::support::task::block_on(registry.ensure_handler_async(original.request(),&node,"graph")).unwrap();
            assert_eq!(current.owner_identity,22);
            assert_eq!(current.handlers[&MessageFamily::Data](&original,None).unwrap(),Value::from(22));drop(current);
            release.resolve(());
            match operation.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(Ok(DispatchResult::Accepted(value))) if !fail=>assert_eq!(value,Value::from(11)),
                std::task::Poll::Ready(Err(error)) if fail=>assert!(error.to_string().contains("actual old callback failed")),
                _=>panic!("old physical delivery did not finish with its original callback result"),
            }
            drop(operation);
            assert_eq!(end_count.load(Ordering::SeqCst),1);
            assert_eq!(dropped.load(Ordering::SeqCst),1);
            assert_eq!(registry.snapshot()["delivery_flights"],0);
            registry.unregister(original.request(),&node);
        }
    }

}
