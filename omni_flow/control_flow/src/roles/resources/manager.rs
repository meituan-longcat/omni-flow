//! Generation-scoped physical resource release, holds and session barriers.
use crate::protocol::RequestKey;
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};
use std::collections::{HashMap, HashSet};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Condvar, Mutex, Weak,
};
#[cfg(test)]
use std::{thread, sync::mpsc};

#[derive(Clone, Copy)]
pub enum ReleasePhase {Request, Preloads, Capacity}
pub type ResourceReleaseFuture=std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send>>;
/// Every release phase returns native physical completion; no synchronous fallback.
pub trait ResourceRelease: Send + Sync + 'static {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED
    }
    /// True only when `begin_release` and its returned future never block on
    /// synchronous work or acquire the Python GIL on first poll.
    fn nonblocking_release(&self) -> bool {
        false
    }
    fn native_snapshot(&self) -> Result<Arc<dyn ResourceRelease>> {
        Err(Error::Runtime("resource release has no native snapshot binding".into()))
    }
    fn native_scope(&self, _request: &RequestKey) -> Result<Box<dyn Send + Sync>> {
        self.execution_contract().require_native_framework("request resource release", false)
            .map_err(Error::Runtime)?;
        Ok(Box::new(()))
    }
    fn begin_release(&self, request: &RequestKey, generation: u64,
                     phase: ReleasePhase) -> Result<ResourceReleaseFuture>;
}
type Completion = Box<dyn FnOnce(Result<()>) + Send>;
struct FlightState {
    completing: bool,
    result: Option<Result<()>>,
    waiters: Vec<Resolver<Result<()>>>,
    callbacks: Vec<Completion>,
}
pub struct ReleaseFlight {
    state: Mutex<FlightState>,
    ready: Condvar,
    scheduled: AtomicBool,
}
impl ReleaseFlight {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(FlightState {
                completing: false,
                result: None,
                waiters: vec![],
                callbacks: vec![],
            }),
            ready: Condvar::new(),
            scheduled: AtomicBool::new(false),
        })
    }
    pub fn result(&self) -> Option<Result<()>> {
        self.state.lock().unwrap().result.clone()
    }
    pub fn is_scheduled(&self) -> bool {
        self.scheduled.load(Ordering::Acquire)
    }
    pub fn blocking_wait(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        while state.result.is_none() {
            state = self.ready.wait(state).unwrap();
        }
        state.result.as_ref().unwrap().clone()
    }
    pub fn wait(&self) -> Promise<Result<()>> {
        let (ready, future) = promise();
        let result = {
            let mut state = self.state.lock().unwrap();
            if let Some(result) = &state.result {
                result.clone()
            } else {
                state.waiters.push(ready);
                return future;
            }
        };
        ready.resolve(result);
        future
    }
    pub fn subscribe(&self, callback: Completion) {
        let result = {
            let mut state = self.state.lock().unwrap();
            if let Some(result) = &state.result {
                result.clone()
            } else {
                state.callbacks.push(callback);
                return;
            }
        };
        callback(result);
    }
    pub fn complete(&self, result: Result<()>) {
        {
            let mut state = self.state.lock().unwrap();
            if state.result.is_some() || state.completing {
                return;
            }
            state.completing = true;
        }
        // Publish physical completion to existing SDK observers before a
        // session barrier can consume/remove this flight. Registrations made
        // during publication join this same owner rather than racing past it.
        let waiters = loop {
            let callbacks = {
                let mut state = self.state.lock().unwrap();
                if state.callbacks.is_empty() {
                    state.result = Some(result.clone());
                    state.completing = false;
                    self.ready.notify_all();
                    break std::mem::take(&mut state.waiters);
                }
                std::mem::take(&mut state.callbacks)
            };
            for callback in callbacks {
                let result = result.clone();
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(result)));
            }
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
    }
}
pub struct ReleaseGate {
    pub request: RequestKey,
    pub generation: u64,
    manager: Weak<Inner>,
    retired: AtomicBool,
    terminal: Mutex<Option<Arc<ReleaseFlight>>>,
    current: Mutex<Option<Arc<ReleaseFlight>>>,
    capacity_releaser: Mutex<Option<Arc<dyn Fn() -> Result<()> + Send + Sync>>>,
    native: Option<Arc<NativeResourcePolicy>>,
}
impl ReleaseGate {
    pub fn terminal_requested(&self) -> bool {
        self.terminal.lock().unwrap().is_some()
    }
}
struct GateRecord {
    gate: Arc<ReleaseGate>,
    current: Option<Arc<ReleaseFlight>>,
}
struct State {
    gates: HashMap<u64, GateRecord>,
    session_flights: HashMap<String, HashMap<u64, Arc<ReleaseFlight>>>,
    holds: HashMap<RequestKey, usize>,
    held: HashMap<RequestKey, Vec<(Arc<ReleaseGate>, Arc<ReleaseFlight>)>>,
    physical: HashMap<RequestKey, Arc<ReleaseFlight>>,
    quarantine: HashMap<RequestKey, String>,
    origins: HashSet<RequestKey>,
    native_scopes: HashMap<RequestKey, NativeScopeEntry>,
}
pub type ResourceJob = Box<dyn FnOnce() + Send>;
/// Admission of a release continuation. Calling the job may be synchronous;
/// physical release starts only after submit returns Ok. Rejection/panic keeps
/// the same native release flight retryable and never authorizes MM IO.
pub trait ResourceScheduler: Send + Sync {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED
    }
    fn submit(&self, job: ResourceJob) -> Result<()>;
}
struct Inner {
    state: Mutex<State>,
    backend: Arc<dyn ResourceRelease>,
    generation: AtomicU64,
    scheduler: Mutex<Option<Arc<dyn ResourceScheduler>>>,
}
#[derive(Clone)]
pub struct RequestResourceCoordinator {
    inner: Arc<Inner>,
    native: Option<NativeResourceBinding>,
}
#[derive(Clone)]
struct NativeResourceBinding {
    backend: Arc<dyn ResourceRelease>,
    scheduler: Option<Arc<dyn ResourceScheduler>>,
}
impl NativeResourceBinding {
    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.backend, &other.backend) && match (&self.scheduler, &other.scheduler) {
            (None, None) => true,
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}
struct NativeResourcePolicy {
    binding: NativeResourceBinding,
    _guard: Box<dyn Send + Sync>,
}
struct NativeScopeEntry { policy: Arc<NativeResourcePolicy>, users: usize }
/// An execution capability on the existing request ledger, never a second
/// allocation/release owner. Gates retain the policy through physical drain.
pub struct NativeResourceScope {
    owner: Weak<Inner>, request: RequestKey, policy: Arc<NativeResourcePolicy>,
}
fn remove_native_scope(state: &mut State, request: &RequestKey) -> Option<NativeScopeEntry> {
    if state.native_scopes.get(request).is_some_and(|entry| entry.users == 0)
        && !state.holds.contains_key(request)
        && !state.gates.values().any(|record| &record.gate.request == request) {
        state.native_scopes.remove(request)
    } else { None }
}
impl Drop for NativeResourceScope {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.upgrade() {
            let retired = {
                let mut state = owner.state.lock().unwrap();
                if let Some(entry) = state.native_scopes.get_mut(&self.request) {
                    if Arc::ptr_eq(&entry.policy, &self.policy) { entry.users -= 1; }
                }
                remove_native_scope(&mut state, &self.request)
            };
            drop(retired);
        }
    }
}
struct HoldOperation {media:Option<Box<dyn FnOnce()->ResourceReleaseFuture+Send>>,result:Option<Result<()>>}
struct HoldState {
    manager:RequestResourceCoordinator,request:RequestKey,released:AtomicBool,
    operation:omni_native_runtime::io::StateMutex<HoldOperation>,
}
#[derive(Clone)]
pub struct RequestResourceHold {inner:Arc<HoldState>}
impl RequestResourceHold {
    #[cfg(test)]
    fn release(&self)->Result<()> {crate::support::task::block_on(self.release_async())}

    pub fn try_release_sync(&self)->Option<Result<()>> {
        let mut operation=self.inner.operation.try_lock()?;
        if let Some(result)=&operation.result {return Some(result.clone());}
        if operation.media.is_some() {return None;}
        let result=self.inner.manager.release_hold(&self.inner.request);
        operation.result=Some(result.clone());
        self.inner.released.store(true,Ordering::Release);
        Some(result)
    }

    pub async fn release_async(&self)->Result<()> {
        if let Some(result)=self.try_release_sync() {return result;}
        // Accepted release belongs to this original hold, not to an observer.
        // Retry joins the same operation mutex/result even after the first
        // waiter drops. Rejected submission never takes its media continuation.
        let hold=self.clone();
        let completion=omni_native_runtime::task::submit_owned(async move {hold.release_owned().await})
            .map_err(|error|Error::Runtime(error.into()))?;
        completion.await.ok_or_else(||Error::Runtime("resource hold release owner stopped".into()))?
    }
    async fn release_owned(&self)->Result<()> {
        let mut operation=self.inner.operation.lock_async().await;
        if let Some(result)=&operation.result {return result.clone();}
        let media=operation.media.take();
        let media_result=match media {
            None=>Ok(()),
            Some(release)=>crate::support::task::catch_result(async {release().await},"resource media release panicked").await,
        };
        if let Err(error)=&media_result {self.inner.manager.quarantine(&self.inner.request,error.to_string());}
        let released=self.inner.manager.release_hold(&self.inner.request);
        let result=combine(media_result,released);operation.result=Some(result.clone());
        self.inner.released.store(true,Ordering::Release);result
    }
    pub fn is_released(&self)->bool {self.inner.released.load(Ordering::Acquire)}
}
impl RequestResourceCoordinator {
    pub fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        let scheduler = self.native.as_ref().map(|binding| binding.scheduler.clone())
            .unwrap_or_else(|| self.inner.scheduler.lock().unwrap().clone());
        let mut effects = self.native.as_ref().map(|binding| binding.backend.execution_contract())
            .unwrap_or_else(|| self.inner.backend.execution_contract());
        if let Some(scheduler) = scheduler { effects = effects.union(scheduler.execution_contract()); }
        effects
    }
    pub fn new(backend: Arc<dyn ResourceRelease>) -> Result<Self> {
        Ok(Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State {
                    gates: HashMap::new(),
                    session_flights: HashMap::new(),
                    holds: HashMap::new(),
                    held: HashMap::new(),
                    physical: HashMap::new(),
                    quarantine: HashMap::new(),
                    origins: HashSet::new(),
                    native_scopes: HashMap::new(),
                }),
                backend,
                generation: AtomicU64::new(1),
                scheduler: Mutex::new(None),
            }),
            native: None,
        })
    }
    pub fn native_snapshot(&self) -> Result<Self> {
        if self.native.is_some() { return Ok(self.clone()); }
        let backend = self.inner.backend.native_snapshot()?;
        backend.execution_contract().require_native_framework("request resource release", false)
            .map_err(Error::Runtime)?;
        let scheduler = self.inner.scheduler.lock().unwrap().clone();
        if let Some(scheduler) = &scheduler {
            scheduler.execution_contract().require_native_framework("resource release scheduler", false)
                .map_err(Error::Runtime)?;
        }
        Ok(Self { inner: self.inner.clone(), native: Some(NativeResourceBinding {backend, scheduler}) })
    }
    pub fn native_scope(&self, request: &RequestKey) -> Result<NativeResourceScope> {
        let binding = self.native.as_ref().ok_or_else(||
            Error::Runtime("native resource scope requires an exported native binding".into()))?.clone();
        {
            let mut state = self.inner.state.lock().unwrap();
            if let Some(entry) = state.native_scopes.get_mut(request) {
                if !entry.policy.binding.same(&binding) {
                    return Err(Error::Runtime("request already has another native resource binding".into()));
                }
                entry.users += 1;
                return Ok(NativeResourceScope {owner: Arc::downgrade(&self.inner),
                    request: request.clone(), policy: entry.policy.clone()});
            }
            if state.holds.contains_key(request)
                || state.gates.values().any(|record| &record.gate.request == request) {
                return Err(Error::Runtime("native resource scope cannot replace live unscoped resources".into()));
            }
        }
        // Provider acquisition and rejected-guard destruction can reenter this
        // original coordinator. Neither may run under its state lock.
        let guard = binding.backend.native_scope(request)?;
        let candidate = Arc::new(NativeResourcePolicy {binding, _guard: guard});
        let policy = {
            let mut state = self.inner.state.lock().unwrap();
            if let Some(entry) = state.native_scopes.get_mut(request) {
                if !entry.policy.binding.same(&candidate.binding) {
                    return Err(Error::Runtime("request acquired another native resource binding".into()));
                }
                entry.users += 1;
                entry.policy.clone()
            } else {
                if state.holds.contains_key(request)
                    || state.gates.values().any(|record| &record.gate.request == request) {
                    return Err(Error::Runtime("request acquired unscoped resources during native scope preparation".into()));
                }
                state.native_scopes.insert(request.clone(), NativeScopeEntry {policy: candidate.clone(), users: 1});
                candidate.clone()
            }
        };
        Ok(NativeResourceScope {owner: Arc::downgrade(&self.inner), request: request.clone(), policy})
    }
    pub fn start_generation(&self, request: RequestKey) -> Result<Arc<ReleaseGate>> {
        let mut state = self.inner.state.lock().unwrap();
        let native = match (&self.native, state.native_scopes.get(&request)) {
            (Some(binding), Some(entry)) if binding.same(&entry.policy.binding) => Some(entry.policy.clone()),
            (Some(_), _) => return Err(Error::Runtime("native resource generation requires its own request scope".into())),
            (None, Some(_)) => return Err(Error::Runtime("ordinary generation cannot enter a native resource scope".into())),
            (None, None) => None,
        };
        let generation = self.inner.generation.fetch_add(1, Ordering::Relaxed);
        let gate = Arc::new(ReleaseGate {
            request,
            generation,
            manager: Arc::downgrade(&self.inner),
            retired: AtomicBool::new(false),
            terminal: Mutex::new(None),
            current: Mutex::new(None),
            capacity_releaser: Mutex::new(None),
            native,
        });
        state.gates.insert(
            generation,
            GateRecord {
                gate: gate.clone(),
                current: None,
            },
        );
        Ok(gate)
    }
    fn validate_gate(&self, gate: &ReleaseGate) -> Result<()> {
        if !gate.manager.ptr_eq(&Arc::downgrade(&self.inner)) {
            return Err(Error::Runtime(
                "resource gate belongs to another coordinator".into(),
            ));
        }
        Ok(())
    }
    pub fn set_capacity_release(
        &self,
        gate: &Arc<ReleaseGate>,
        release: Arc<dyn Fn() -> Result<()> + Send + Sync>,
    ) -> Result<()> {
        self.set_capacity_release_with_contract(gate, release,
            omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED)
    }
    pub fn set_capacity_release_with_contract(
        &self, gate: &Arc<ReleaseGate>, release: Arc<dyn Fn() -> Result<()> + Send + Sync>,
        contract: omni_native_runtime::service_abi::ExecutionContract,
    ) -> Result<()> {
        if gate.native.is_some() {
            contract.require_native_framework("request capacity release", false).map_err(Error::Runtime)?;
        }
        self.validate_gate(gate)?;
        if gate.retired.load(Ordering::Acquire) {
            return Err(Error::Settled);
        }
        let old = gate.capacity_releaser.lock().unwrap().replace(release);
        drop(old);
        Ok(())
    }
    pub fn mark_origin_active(&self, request: &RequestKey, active: bool) {
        let mut state = self.inner.state.lock().unwrap();
        if active {
            state.origins.insert(request.clone());
        } else {
            state.origins.remove(request);
        }
    }
    pub fn set_scheduler(&self, scheduler: Option<Arc<dyn ResourceScheduler>>) {
        let old = std::mem::replace(&mut *self.inner.scheduler.lock().unwrap(), scheduler);
        drop(old);
    }
    pub fn quarantine(&self, request: &RequestKey, reason: String) {
        self.inner
            .state
            .lock()
            .unwrap()
            .quarantine
            .insert(request.clone(), reason);
    }
    pub fn quarantine_reason(&self, request: &RequestKey) -> Option<String> {
        self.inner
            .state
            .lock()
            .unwrap()
            .quarantine
            .get(request)
            .cloned()
    }
    pub fn acquire_hold(
        &self,
        request: &RequestKey,
        media: Option<Box<dyn FnOnce() -> ResourceReleaseFuture + Send>>,
    ) -> Result<RequestResourceHold> {
        self.acquire_hold_with_contract(request, media,
            omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED)
    }
    pub fn acquire_hold_with_contract(
        &self, request: &RequestKey,
        media: Option<Box<dyn FnOnce() -> ResourceReleaseFuture + Send>>,
        contract: omni_native_runtime::service_abi::ExecutionContract,
    ) -> Result<RequestResourceHold> {
        {
            let mut state = self.inner.state.lock().unwrap();
            if media.is_some() && state.native_scopes.contains_key(request) {
                contract.require_native_framework("request resource hold release", false).map_err(Error::Runtime)?;
            }
            if state.physical.contains_key(request) {
                return Err(Error::Runtime(
                    "cannot acquire resources during physical release".into(),
                ));
            }
            if state.quarantine.contains_key(request) {
                return Err(Error::Runtime(
                    "cannot acquire quarantined request resources".into(),
                ));
            }
            *state.holds.entry(request.clone()).or_default() += 1;
        }
        Ok(RequestResourceHold {inner:Arc::new(HoldState {
            manager:self.clone(),request:request.clone(),released:AtomicBool::new(false),
            operation:omni_native_runtime::io::StateMutex::new(HoldOperation {media,result:None}),
        })})
    }

    pub fn release_hold(&self, request: &RequestKey) -> Result<()> {
        let (pending, retired) = {
            let mut state = self.inner.state.lock().unwrap();
            let count = state
                .holds
                .get_mut(request)
                .ok_or_else(|| Error::Runtime("request resource hold underflow".into()))?;
            if *count > 1 {
                *count -= 1;
                return Ok(());
            }
            state.holds.remove(request);
            let retired = remove_native_scope(&mut state, request);
            // Reserve the physical release before another holder can acquire.
            let pending = state.held.remove(request).unwrap_or_default();
            (self.reserve_locked(&mut state, pending), retired)
        };
        drop(retired);
        self.launch(pending);
        Ok(())
    }
    pub fn idle_release(&self, gate: &Arc<ReleaseGate>) -> Result<Arc<ReleaseFlight>> {
        self.release(gate, true)
    }
    pub fn release(
        &self,
        gate: &Arc<ReleaseGate>,
        new_idle_epoch: bool,
    ) -> Result<Arc<ReleaseFlight>> {
        let (flight, owner) = self.claim_release(gate, new_idle_epoch)?;
        if owner {
            self.schedule_release(gate, &flight)?;
        }
        Ok(flight)
    }
    /// Publish the session barrier before handing work to a native or injected SDK executor.
    pub fn claim_release(
        &self,
        gate: &Arc<ReleaseGate>,
        new_idle_epoch: bool,
    ) -> Result<(Arc<ReleaseFlight>, bool)> {
        self.validate_gate(gate)?;
        if new_idle_epoch && gate.retired.load(Ordering::Acquire) {
            return Err(Error::Settled);
        }
        let flight = {
            let mut state = self.inner.state.lock().unwrap();
            let record = state
                .gates
                .get_mut(&gate.generation)
                .ok_or(Error::Settled)?;
            if let Some(flight) = &record.current {
                match flight.result() {
                    None => return Ok((flight.clone(), false)),
                    Some(Ok(())) if !new_idle_epoch => return Ok((flight.clone(), false)),
                    _ => {}
                }
            }
            let flight = ReleaseFlight::new();
            record.current = Some(flight.clone());
            *gate.current.lock().unwrap() = Some(flight.clone());
            state
                .session_flights
                .entry(gate.request.session_id().into())
                .or_default()
                .insert(gate.generation, flight.clone());
            flight
        };
        Ok((flight, true))
    }
    pub fn schedule_release(
        &self,
        gate: &Arc<ReleaseGate>,
        flight: &Arc<ReleaseFlight>,
    ) -> Result<()> {
        self.validate_gate(gate)?;
        if flight.result().is_some() {
            return Ok(());
        }
        if flight.scheduled.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let pending = {
            let mut state = self.inner.state.lock().unwrap();
            if state
                .holds
                .get(&gate.request)
                .is_some_and(|count| *count > 0)
            {
                state
                    .held
                    .entry(gate.request.clone())
                    .or_default()
                    .push((gate.clone(), flight.clone()));
                vec![]
            } else {
                let pending = self.reserve_locked(&mut state, vec![(gate.clone(), flight.clone())]);
                pending
            }
        };
        self.launch(pending);
        Ok(())
    }
    fn reserve_locked(
        &self,
        state: &mut State,
        pending: Vec<(Arc<ReleaseGate>, Arc<ReleaseFlight>)>,
    ) -> Vec<(
        Arc<ReleaseGate>,
        Arc<ReleaseFlight>,
        Option<Arc<ReleaseFlight>>,
    )> {
        let mut reserved = vec![];
        for (gate, flight) in pending {
            let leader = state.physical.get(&gate.request).cloned();
            if leader.is_none() {
                state.physical.insert(gate.request.clone(), flight.clone());
            }
            reserved.push((gate, flight, leader));
        }
        reserved
    }
    fn launch(
        &self,
        pending: Vec<(
            Arc<ReleaseGate>,
            Arc<ReleaseFlight>,
            Option<Arc<ReleaseFlight>>,
        )>,
    ) {
        for (gate, flight, leader) in pending {
            if let Some(leader) = leader {
                if !Arc::ptr_eq(&leader, &flight) {
                    leader.subscribe(Box::new(move |result| flight.complete(result)));
                }
                continue;
            }
            let scheduler = gate.native.as_ref().map(|policy| policy.binding.scheduler.clone())
                .unwrap_or_else(|| self.inner.scheduler.lock().unwrap().clone());
            if let Some(scheduler) = scheduler {
                // An explicitly installed scheduler is an actual hook. Keep
                // its admission/error contract; default native work needs no
                // worker just to submit another asynchronous continuation.
                let owner = self.clone();
                let job_gate = gate.clone();
                let job_flight = flight.clone();
                let (accepted, admission) = promise();
                let submitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                    scheduler.submit(Box::new(move ||
                        owner.run_release_after(job_gate, job_flight, Some(admission))))
                )).unwrap_or_else(|_| Err(Error::Runtime("resource scheduler submission panicked".into())));
                accepted.resolve(submitted.clone());
                if let Err(error) = submitted {
                    // Even a scheduler that invoked/retained the job before
                    // failing cannot have started IO: the native owner joins
                    // the admission receipt before advancing any release phase.
                    self.complete_physical(&gate, &flight, Err(error));
                }
            } else {
                self.run_release(gate, flight);
            }
        }
    }
    fn release_phase(&self, gate: &ReleaseGate, phase: ReleasePhase) -> Result<ResourceReleaseFuture> {
        gate.native.as_ref().map(|policy| &policy.binding.backend).unwrap_or(&self.inner.backend)
            .begin_release(&gate.request, gate.generation, phase)
    }
    fn run_release(&self, gate: Arc<ReleaseGate>, flight: Arc<ReleaseFlight>) {
        self.run_release_after(gate, flight, None);
    }
    fn run_release_after(&self, gate: Arc<ReleaseGate>, flight: Arc<ReleaseFlight>,
        admission: Option<Promise<Result<()>>>) {
        let eager = admission.is_none()
            && gate
                .native
                .as_ref()
                .is_some_and(|policy| {
                    policy.binding.scheduler.is_none()
                        && policy.binding.backend.nonblocking_release()
                        && policy
                            .binding
                            .backend
                            .execution_contract()
                            .require_native_framework("eager physical release", false)
                            .is_ok()
                });
        let owner=self.clone();
        let failed_gate = gate.clone();
        let failed_flight = flight.clone();
        let operation = async move {
            let result=crate::support::task::catch_result(async {
                if let Some(admission) = admission {
                    admission.await.ok_or_else(|| Error::Runtime("resource scheduler admission stopped".into()))??;
                }
                let reason=owner.inner.state.lock().unwrap().quarantine.get(&gate.request).cloned();
                if let Some(reason)=reason {return Err(Error::Runtime(format!("resource release quarantined: {reason}")));}
                owner.release_phase(&gate,ReleasePhase::Request)?.await?;
                let origin=owner.inner.state.lock().unwrap().origins.contains(&gate.request);
                if !origin {
                    let release=gate.capacity_releaser.lock().unwrap().clone();
                    if let Some(release)=release {release()?;}
                    else {owner.release_phase(&gate,ReleasePhase::Capacity)?.await?;}
                }
                Ok(())
            },"physical resource release panicked").await;
            owner.complete_physical(&gate,&flight,result);
        };
        let spawn_result = if eager {
            crate::support::task::Task::try_spawn(operation)
        } else {
            crate::support::task::Task::try_spawn_background(operation)
        };
        if let Err(error) = spawn_result {
            self.complete_physical(&failed_gate, &failed_flight, Err(Error::Runtime(error.into())));
        }
    }
    fn complete_physical(
        &self,
        gate: &ReleaseGate,
        flight: &Arc<ReleaseFlight>,
        result: Result<()>,
    ) {
        {
            let mut state = self.inner.state.lock().unwrap();
            if state
                .physical
                .get(&gate.request)
                .is_some_and(|old| Arc::ptr_eq(old, flight))
            {
                state.physical.remove(&gate.request);
            }
        }
        flight.complete(result);
    }
    pub fn terminal_release(&self, gate: &Arc<ReleaseGate>) -> Result<Arc<ReleaseFlight>> {
        self.validate_gate(gate)?;
        {
            let terminal = gate.terminal.lock().unwrap();
            if let Some(flight) = &*terminal {
                if flight.result().is_none() || gate.retired.load(Ordering::Acquire) {
                    return Ok(flight.clone());
                }
            }
        }
        // The gate lock is the terminal single-flight linearization point.
        let mut terminal = gate.terminal.lock().unwrap();
        if let Some(flight) = &*terminal {
            if flight.result().is_none() || gate.retired.load(Ordering::Acquire) {
                return Ok(flight.clone());
            }
        }
        let flight = ReleaseFlight::new();
        flight.scheduled.store(true, Ordering::Release);
        *terminal = Some(flight.clone());
        drop(terminal);
        let idle = match self.release(gate, false) {
            Ok(idle) => idle,
            Err(error) => {
                flight.complete(Err(error));
                return Ok(flight);
            }
        };
        let owner = self.clone();
        let gate = gate.clone();
        let completed = flight.clone();
        idle.subscribe(Box::new(move |idle_result| {
            let job_owner = owner.clone();
            let job_gate = gate.clone();
            let job_flight = completed.clone();
            crate::support::task::Task::spawn_background(async move {
                let preloads=crate::support::task::catch_result(async {
                    job_owner.release_phase(&job_gate,ReleasePhase::Preloads)?.await
                },"preload release panicked").await;
                let result=combine(idle_result,preloads);
                if result.is_ok() {
                    job_gate.retired.store(true,Ordering::Release);
                    let retired = {
                        let mut state=job_owner.inner.state.lock().unwrap();
                        state.gates.remove(&job_gate.generation);
                        let retired=remove_native_scope(&mut state, &job_gate.request);
                        job_owner.remove_session_flight_locked(&mut state,&job_gate,None);
                        retired
                    };
                    drop(retired);
                }
                job_flight.complete(result);
            });
        }));
        Ok(flight)
    }
    fn remove_session_flight_locked(
        &self,
        state: &mut State,
        gate: &ReleaseGate,
        expected: Option<&Arc<ReleaseFlight>>,
    ) {
        if let Some(flights) = state.session_flights.get_mut(gate.request.session_id()) {
            if expected.is_none_or(|expected| {
                flights
                    .get(&gate.generation)
                    .is_some_and(|old| Arc::ptr_eq(old, expected))
            }) {
                flights.remove(&gate.generation);
            }
            if flights.is_empty() {
                state.session_flights.remove(gate.request.session_id());
            }
        }
    }
    pub async fn wait_session_releases(&self, session: &str) -> Result<()> {
        loop {
            let pending = {
                let state = self.inner.state.lock().unwrap();
                state
                    .session_flights
                    .get(session)
                    .into_iter()
                    .flatten()
                    .filter_map(|(generation, flight)| {
                        state
                            .gates
                            .get(generation)
                            .map(|record| (record.gate.clone(), flight.clone()))
                    })
                    .collect::<Vec<_>>()
            };
            if pending.is_empty() {
                return Ok(());
            }
            let mut failed = vec![];
            for (gate, flight) in &pending {
                match flight.wait().await.unwrap_or_else(|| {
                    Err(Error::Runtime("resource release observer stopped".into()))
                }) {
                    Ok(()) => {
                        let mut state = self.inner.state.lock().unwrap();
                        self.remove_session_flight_locked(&mut state, gate, Some(flight));
                    }
                    Err(error) => failed.push((gate.clone(), error)),
                }
            }
            let mut errors = vec![];
            for (gate, _) in failed {
                match self.release(&gate, false) {
                    Ok(retry) => {
                        if let Some(Err(error)) = retry.wait().await {
                            errors.push(format!("{}: {error}", gate.request.gc_id()));
                        }
                    }
                    Err(error) => errors.push(format!("{}: {error}", gate.request.gc_id())),
                }
            }
            if !errors.is_empty() {
                return Err(Error::Runtime(format!(
                    "same-session resource release retry failed: {}",
                    errors.join("; ")
                )));
            }
        }
    }
    /// Shutdown calls this after graph-producing admissions and engines drain.
    /// Release observers may have been cancelled while their physical SDK work
    /// still owns memory, so infrastructure cannot stop at observer completion.
    pub async fn wait_all_releases(&self) -> Result<()> {
        let sessions = self
            .inner
            .state
            .lock()
            .unwrap()
            .session_flights
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        for session in sessions {
            self.wait_session_releases(&session).await?;
        }
        Ok(())
    }
    pub async fn finish_all_generations(&self) -> Result<()> {
        self.wait_all_releases().await?;
        for gate in self.gate_snapshot() {
            self.terminal_release(&gate)?
                .wait()
                .await
                .ok_or_else(|| Error::Runtime("terminal resource observer stopped".into()))??;
        }
        Ok(())
    }
    pub async fn wait_physical_release(&self, request: &RequestKey) -> Result<()> {
        loop {
            let flight = self
                .inner
                .state
                .lock()
                .unwrap()
                .physical
                .get(request)
                .cloned();
            let Some(flight) = flight else { return Ok(()) };
            flight
                .wait()
                .await
                .ok_or_else(|| Error::Runtime("physical release observer stopped".into()))??;
            // The physical owner removes the index before publishing done.
            // Explicit SDK indices can be retained; consume that same epoch.
            let mut state = self.inner.state.lock().unwrap();
            if state
                .physical
                .get(request)
                .is_some_and(|current| Arc::ptr_eq(current, &flight))
            {
                state.physical.remove(request);
            }
        }
    }
    pub fn hold_count(&self, request: &RequestKey) -> usize {
        self.inner
            .state
            .lock()
            .unwrap()
            .holds
            .get(request)
            .copied()
            .unwrap_or_default()
    }
    pub fn physical_count(&self) -> usize {
        self.inner.state.lock().unwrap().physical.len()
    }
    pub fn quarantined_count(&self) -> usize {
        self.inner.state.lock().unwrap().quarantine.len()
    }
    pub fn session_flight_count(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap()
            .session_flights
            .values()
            .map(HashMap::len)
            .sum()
    }
    pub fn generation_count(&self) -> usize {
        self.inner.state.lock().unwrap().gates.len()
    }
    pub fn current_flight(&self, gate: &Arc<ReleaseGate>) -> Result<Option<Arc<ReleaseFlight>>> {
        self.validate_gate(gate)?;
        Ok(gate.current.lock().unwrap().clone())
    }
    pub fn gate_snapshot(&self) -> Vec<Arc<ReleaseGate>> {
        self.inner
            .state
            .lock()
            .unwrap()
            .gates
            .values()
            .map(|record| record.gate.clone())
            .collect()
    }
    pub fn session_snapshot(
        &self,
        session: Option<&str>,
    ) -> Vec<(String, Vec<(Arc<ReleaseGate>, Arc<ReleaseFlight>)>)> {
        let state = self.inner.state.lock().unwrap();
        let snapshot = |name: &String, flights: &HashMap<u64, Arc<ReleaseFlight>>| {
            (
                name.clone(),
                flights
                    .iter()
                    .filter_map(|(generation, flight)| {
                        state
                            .gates
                            .get(generation)
                            .map(|record| (record.gate.clone(), flight.clone()))
                    })
                    .collect(),
            )
        };
        if let Some(session) = session {
            return state
                .session_flights
                .get_key_value(session)
                .map(|(name, flights)| vec![snapshot(name, flights)])
                .unwrap_or_default();
        }
        state
            .session_flights
            .iter()
            .map(|(name, flights)| snapshot(name, flights))
            .collect()
    }
    pub fn terminal_snapshot(&self) -> Vec<(Arc<ReleaseGate>, Arc<ReleaseFlight>)> {
        self.inner
            .state
            .lock()
            .unwrap()
            .gates
            .values()
            .filter_map(|record| {
                record
                    .gate
                    .terminal
                    .lock()
                    .unwrap()
                    .clone()
                    .filter(|flight| flight.result().is_none())
                    .map(|flight| (record.gate.clone(), flight))
            })
            .collect()
    }
    pub fn terminal_flight(&self, gate: &Arc<ReleaseGate>) -> Result<Option<Arc<ReleaseFlight>>> {
        self.validate_gate(gate)?;
        Ok(gate.terminal.lock().unwrap().clone())
    }
    pub fn set_session_flights(
        &self,
        session: String,
        flights: Vec<(Arc<ReleaseGate>, Arc<ReleaseFlight>)>,
    ) -> Result<()> {
        for (gate, _) in &flights {
            self.validate_gate(gate)?;
            if gate.request.session_id() != session {
                return Err(Error::Protocol("resource gate session mismatch".into()));
            }
        }
        let mut state = self.inner.state.lock().unwrap();
        state.session_flights.remove(&session);
        for (gate, flight) in flights {
            state
                .gates
                .get_mut(&gate.generation)
                .ok_or(Error::Settled)?
                .current = Some(flight.clone());
            *gate.current.lock().unwrap() = Some(flight.clone());
            state
                .session_flights
                .entry(session.clone())
                .or_default()
                .insert(gate.generation, flight);
        }
        Ok(())
    }
    pub fn edit_session_flight(
        &self,
        session: &str,
        gate: &Arc<ReleaseGate>,
        flight: Option<Arc<ReleaseFlight>>,
    ) -> Result<()> {
        self.validate_gate(gate)?;
        if gate.request.session_id() != session {
            return Err(Error::Protocol("resource gate session mismatch".into()));
        }
        let mut state = self.inner.state.lock().unwrap();
        if let Some(flight) = flight {
            state
                .gates
                .get_mut(&gate.generation)
                .ok_or(Error::Settled)?
                .current = Some(flight.clone());
            *gate.current.lock().unwrap() = Some(flight.clone());
            state
                .session_flights
                .entry(session.into())
                .or_default()
                .insert(gate.generation, flight);
        } else {
            self.remove_session_flight_locked(&mut state, gate, None);
        }
        Ok(())
    }
    pub fn physical_snapshot(&self) -> Vec<(RequestKey, Arc<ReleaseFlight>)> {
        self.inner
            .state
            .lock()
            .unwrap()
            .physical
            .iter()
            .map(|(request, flight)| (request.clone(), flight.clone()))
            .collect()
    }
    pub fn holds_snapshot(&self) -> Vec<(RequestKey, usize)> {
        self.inner
            .state
            .lock()
            .unwrap()
            .holds
            .iter()
            .map(|(request, count)| (request.clone(), *count))
            .collect()
    }
    pub fn quarantine_snapshot(&self) -> Vec<(RequestKey, String)> {
        self.inner
            .state
            .lock()
            .unwrap()
            .quarantine
            .iter()
            .map(|(request, reason)| (request.clone(), reason.clone()))
            .collect()
    }
    pub fn publish_flight(
        &self,
        gate: &Arc<ReleaseGate>,
        flight: Arc<ReleaseFlight>,
    ) -> Result<()> {
        self.validate_gate(gate)?;
        let mut state = self.inner.state.lock().unwrap();
        state
            .gates
            .get_mut(&gate.generation)
            .ok_or(Error::Settled)?
            .current = Some(flight.clone());
        *gate.current.lock().unwrap() = Some(flight.clone());
        state
            .session_flights
            .entry(gate.request.session_id().into())
            .or_default()
            .insert(gate.generation, flight);
        Ok(())
    }
    pub fn remove_session_flight(
        &self,
        gate: &Arc<ReleaseGate>,
        flight: &Arc<ReleaseFlight>,
    ) -> Result<()> {
        self.validate_gate(gate)?;
        self.remove_session_flight_locked(
            &mut self.inner.state.lock().unwrap(),
            gate,
            Some(flight),
        );
        Ok(())
    }
    pub fn edit_physical(&self, request: RequestKey, flight: Option<Arc<ReleaseFlight>>) {
        let mut state = self.inner.state.lock().unwrap();
        if let Some(flight) = flight {
            state.physical.insert(request, flight);
        } else {
            state.physical.remove(&request);
        }
    }
    pub fn edit_hold_count(&self, request: RequestKey, count: Option<usize>) {
        let mut state = self.inner.state.lock().unwrap();
        if let Some(count) = count {
            state.holds.insert(request, count);
        } else {
            state.holds.remove(&request);
        }
    }
    pub fn edit_quarantine(&self, request: RequestKey, reason: Option<String>) {
        let mut state = self.inner.state.lock().unwrap();
        if let Some(reason) = reason {
            state.quarantine.insert(request, reason);
        } else {
            state.quarantine.remove(&request);
        }
    }
    pub fn edit_terminal(
        &self,
        gate: &Arc<ReleaseGate>,
        flight: Option<Arc<ReleaseFlight>>,
    ) -> Result<()> {
        self.validate_gate(gate)?;
        *gate.terminal.lock().unwrap() = flight;
        Ok(())
    }
}
fn combine(first: Result<()>, second: Result<()>) -> Result<()> {
    match (first, second) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
        (Err(first), Err(second)) => Err(Error::Runtime(format!("{first}; {second}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::sync::{atomic::AtomicUsize, Condvar};
    use std::task::{Context, Poll, Wake, Waker};
    use std::time::{Duration, Instant};
    struct ThreadWake(thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    fn wait<F: Future>(future: F) -> F::Output {
        let mut future = Box::pin(future);
        let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
        let mut context = Context::from_waker(&waker);
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if let Poll::Ready(result) = future.as_mut().poll(&mut context) {
                return result;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "native resource future timed out");
            thread::park_timeout(remaining);
        }
    }
    fn key(gc: &str) -> RequestKey {
        RequestKey::new("session", gc).unwrap()
    }
    struct Backend {
        release: Arc<dyn Fn(&RequestKey, u64) -> Result<()> + Send + Sync>,
        preloads: AtomicUsize,
        capacity: AtomicUsize,
    }
    impl ResourceRelease for Backend {
        fn begin_release(&self, request: &RequestKey, generation: u64, phase: ReleasePhase) -> Result<ResourceReleaseFuture> {
            match phase {
                ReleasePhase::Request => {
                    let callback=self.release.clone(); let request=request.clone();
                    let (ready,future)=promise();
                    thread::spawn(move || ready.resolve(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(&request,generation)))
                        .unwrap_or_else(|_|Err(Error::Runtime("test release panicked".into())))));
                    Ok(Box::pin(async move {future.await.unwrap()}))
                },
                ReleasePhase::Preloads => {self.preloads.fetch_add(1,Ordering::Relaxed);Ok(Box::pin(async {Ok(())}))},
                ReleasePhase::Capacity => {self.capacity.fetch_add(1,Ordering::Relaxed);Ok(Box::pin(async {Ok(())}))},
            }
        }
    }
    fn backend(release: Arc<dyn Fn(&RequestKey, u64) -> Result<()> + Send + Sync>) -> Arc<Backend> {
        Arc::new(Backend {
            release,
            preloads: AtomicUsize::new(0),
            capacity: AtomicUsize::new(0),
        })
    }
    fn verify_dropped_hold_observer(physical_error: bool) {
        let releases = Arc::new(AtomicUsize::new(0));
        let count = releases.clone();
        let manager = RequestResourceCoordinator::new(backend(Arc::new(move |_, _| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }))).unwrap();
        let gate = manager.start_generation(key("dropped-hold-observer")).unwrap();
        let media_calls = Arc::new(AtomicUsize::new(0));
        let media_count = media_calls.clone();
        let (physical, receipt) = promise::<Result<()>>();
        let (entered, observed) = mpsc::channel();
        let hold = manager.acquire_hold(&gate.request, Some(Box::new(move || Box::pin(async move {
            media_count.fetch_add(1, Ordering::SeqCst);
            entered.send(()).unwrap();
            receipt.await.unwrap_or_else(|| Err(Error::Runtime("media receipt stopped".into())))
        })))).unwrap();
        let terminal = manager.terminal_release(&gate).unwrap();
        let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
        let mut context = Context::from_waker(&waker);
        let mut observer = Box::pin(hold.release_async());
        assert!(observer.as_mut().poll(&mut context).is_pending());
        observed.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(observer);
        let mut retry = Box::pin(hold.release_async());
        assert!(retry.as_mut().poll(&mut context).is_pending(),
            "retry bypassed the original media physical receipt after its observer was dropped");
        assert_eq!(manager.holds_snapshot(), vec![(gate.request.clone(), 1)]);
        assert_eq!(manager.generation_count(), 1);
        assert_eq!(releases.load(Ordering::SeqCst), 0);
        assert!(!hold.is_released());
        assert!(terminal.result().is_none());
        if physical_error {
            physical.resolve(Err(crate::roles::media_scopes::failure(
                omni_native_runtime::media_scope::Failure::unknown("media physical completion unconfirmed"))));
            let error = wait(retry).unwrap_err();
            assert!(matches!(&error, Error::Sdk {uncertain: true, ..}));
            assert_eq!(wait(hold.release_async()).unwrap_err().to_string(), error.to_string());
            assert!(manager.quarantine_reason(&gate.request).unwrap().contains("media physical completion unconfirmed"));
            assert!(wait(terminal.wait()).unwrap().is_err());
            assert_eq!(manager.generation_count(), 1, "quarantine lost the original release gate");
            assert_eq!(releases.load(Ordering::SeqCst), 0);
        } else {
            physical.resolve(Ok(()));
            wait(retry).unwrap();
            wait(terminal.wait()).unwrap().unwrap();
            wait(hold.release_async()).unwrap();
            assert_eq!(manager.generation_count(), 0);
            assert_eq!(manager.physical_snapshot().len(), 0);
            assert_eq!(releases.load(Ordering::SeqCst), 1);
        }
        assert_eq!(media_calls.load(Ordering::SeqCst), 1);
        assert!(hold.is_released());
        assert!(manager.holds_snapshot().is_empty());
    }
    #[test]
    fn dropped_hold_release_observer_retry_joins_original_media_physical_receipt() {
        verify_dropped_hold_observer(false);
    }
    #[test]
    fn dropped_hold_release_observer_preserves_unknown_media_error_and_original_quarantine() {
        verify_dropped_hold_observer(true);
    }
    fn gate() -> Arc<(Mutex<bool>, Condvar)> {
        Arc::new((Mutex::new(false), Condvar::new()))
    }
    fn block(gate: &(Mutex<bool>, Condvar)) {
        let (ready, wake) = (&gate.0, &gate.1);
        let mut value = ready.lock().unwrap();
        while !*value {
            value = wake.wait(value).unwrap();
        }
    }
    fn unblock(gate: &(Mutex<bool>, Condvar)) {
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
    }
    #[derive(Clone)]
    struct NativeScopeBackend { releases: Arc<std::sync::atomic::AtomicUsize> }
    impl ResourceRelease for NativeScopeBackend {
        fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
            // This fixture executes only an owned Rust atomic increment.
            omni_native_runtime::service_abi::ExecutionContract::NATIVE
        }
        fn native_snapshot(&self) -> Result<Arc<dyn ResourceRelease>> { Ok(Arc::new(self.clone())) }
        fn begin_release(&self, _: &RequestKey, _: u64, phase: ReleasePhase) -> Result<ResourceReleaseFuture> {
            let releases = self.releases.clone();
            Ok(Box::pin(async move {
                if matches!(phase, ReleasePhase::Request) { releases.fetch_add(1, Ordering::Relaxed); }
                Ok(())
            }))
        }
    }
    fn native_scope_manager() -> RequestResourceCoordinator {
        RequestResourceCoordinator::new(Arc::new(NativeScopeBackend {
            releases: Arc::new(std::sync::atomic::AtomicUsize::new(0)) })).unwrap()
    }
    #[test]
    fn native_scope_uses_original_gate_and_rejects_unverified_resource_callbacks() {
        use omni_native_runtime::service_abi::ExecutionContract;
        let owner = native_scope_manager();
        let native = owner.native_snapshot().unwrap();
        assert!(Arc::ptr_eq(&owner.inner, &native.inner));
        let request = key("native-scope");
        assert!(native.start_generation(request.clone()).is_err());
        let scope = native.native_scope(&request).unwrap();
        let second = native.clone().native_scope(&request).unwrap();
        assert!(owner.start_generation(request.clone()).is_err());
        let gate = native.start_generation(request.clone()).unwrap();
        assert_eq!(owner.generation_count(), 1);
        assert!(owner.acquire_hold(&request, Some(Box::new(|| Box::pin(async { Ok(()) })))).is_err());
        assert!(owner.set_capacity_release(&gate, Arc::new(|| Ok(()))).is_err());
        native.set_capacity_release_with_contract(&gate, Arc::new(|| Ok(())), ExecutionContract::NATIVE).unwrap();
        let hold = owner.acquire_hold_with_contract(&request,
            Some(Box::new(|| Box::pin(async { Ok(()) }))), ExecutionContract::NATIVE).unwrap();
        let physical = native.idle_release(&gate).unwrap();
        drop(scope); drop(second);
        assert!(physical.result().is_none());
        assert!(owner.start_generation(request.clone()).is_err());
        crate::support::task::block_on(hold.release_async()).unwrap();
        physical.blocking_wait().unwrap();
        wait(owner.finish_all_generations()).unwrap();
        assert_eq!(owner.generation_count(), 0);
        assert!(!owner.inner.state.lock().unwrap().native_scopes.contains_key(&request));
        owner.start_generation(request).unwrap();
        wait(owner.finish_all_generations()).unwrap();
    }
    #[test]
    fn native_scope_provider_and_rejected_guard_can_reenter_original_owner() {
        #[derive(Clone)]
        struct Reentrant {
            owner: Arc<Mutex<Option<RequestResourceCoordinator>>>,
            dropped: Arc<AtomicUsize>,
        }
        struct Guard { owner: RequestResourceCoordinator, dropped: Arc<AtomicUsize> }
        impl Drop for Guard {
            fn drop(&mut self) {
                assert_eq!(self.owner.generation_count(), 1);
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        impl ResourceRelease for Reentrant {
            fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
                omni_native_runtime::service_abi::ExecutionContract::NATIVE
            }
            fn native_snapshot(&self) -> Result<Arc<dyn ResourceRelease>> { Ok(Arc::new(self.clone())) }
            fn native_scope(&self, request: &RequestKey) -> Result<Box<dyn Send + Sync>> {
                let owner = self.owner.lock().unwrap().as_ref().unwrap().clone();
                assert_eq!(owner.generation_count(), 0);
                owner.start_generation(request.clone())?;
                Ok(Box::new(Guard {owner, dropped: self.dropped.clone()}))
            }
            fn begin_release(&self, _: &RequestKey, _: u64, _: ReleasePhase) -> Result<ResourceReleaseFuture> {
                Ok(Box::pin(async { Ok(()) }))
            }
        }
        let binding = Reentrant {owner: Arc::new(Mutex::new(None)), dropped: Arc::new(AtomicUsize::new(0))};
        let owner = RequestResourceCoordinator::new(Arc::new(binding.clone())).unwrap();
        *binding.owner.lock().unwrap() = Some(owner.clone());
        let native = owner.native_snapshot().unwrap();
        assert!(native.native_scope(&key("reentrant-scope")).is_err());
        assert_eq!(binding.dropped.load(Ordering::Relaxed), 1);
        wait(owner.finish_all_generations()).unwrap();
        binding.owner.lock().unwrap().take();
    }
    #[test]
    fn native_scope_snapshot_preserves_scheduler_and_refuses_live_unscoped_owner() {
        struct PythonScheduler;
        impl ResourceScheduler for PythonScheduler {
            fn submit(&self, _: ResourceJob) -> Result<()> { panic!("native scope used a later scheduler") }
        }
        let owner = native_scope_manager();
        let native = owner.native_snapshot().unwrap();
        let request = key("native-scheduler");
        let live = owner.start_generation(request.clone()).unwrap();
        assert!(native.native_scope(&request).is_err());
        owner.terminal_release(&live).unwrap().blocking_wait().unwrap();
        let _scope = native.native_scope(&request).unwrap();
        owner.set_scheduler(Some(Arc::new(PythonScheduler)));
        assert!(owner.native_snapshot().is_err());
        let gate = native.start_generation(request).unwrap();
        native.idle_release(&gate).unwrap().blocking_wait().unwrap();
        native.terminal_release(&gate).unwrap().blocking_wait().unwrap();
        owner.set_scheduler(None);
        assert_eq!(owner.generation_count(), 0);
    }
    #[test]
    fn native_release_has_no_callback_pool_and_keeps_physical_flight() {
        struct Native {
            ack: Mutex<Option<Promise<()>>>,
            entered: mpsc::Sender<()>,
        }
        impl ResourceRelease for Native {
            fn begin_release(&self,_:&RequestKey,_:u64,phase:ReleasePhase)->Result<ResourceReleaseFuture> {
                let ack=if matches!(phase,ReleasePhase::Request) {self.ack.lock().unwrap().take()} else {None};
                let entered=self.entered.clone();
                Ok(Box::pin(async move {
                    if let Some(ack)=ack {entered.send(()).unwrap();ack.await.unwrap();}
                    Ok(())
                }))
            }



        }
        let (ack,physical)=promise();let (entered,started)=mpsc::channel();
        let manager=RequestResourceCoordinator::new(Arc::new(Native {ack:Mutex::new(Some(physical)),entered})).unwrap();
        let context=manager.start_generation(key("native")).unwrap();
        let flight=manager.idle_release(&context).unwrap();
        started.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert_eq!(manager.physical_count(),1);
        assert!(flight.result().is_none());
        ack.resolve(());
        flight.blocking_wait().unwrap();
        wait(manager.finish_all_generations()).unwrap();
        assert_eq!(manager.physical_count(),0);
    }
    #[test]
    fn deferred_publication_and_replacement_keep_the_target_session_barrier() {
        let backend = backend(Arc::new(|_, _| panic!("deferred flight ran physical SDK")));
        let manager = RequestResourceCoordinator::new(backend).unwrap();
        let context = manager.start_generation(key("deferred")).unwrap();
        let (first, owner) = manager.claim_release(&context, false).unwrap();
        assert!(owner);
        assert_eq!(manager.session_flight_count(), 1);
        assert_eq!(manager.physical_count(), 0);
        first.complete(Ok(()));
        let (second, owner) = manager.claim_release(&context, true).unwrap();
        assert!(owner);
        manager.remove_session_flight(&context, &first).unwrap();
        let snapshot = manager.session_snapshot(Some("session"));
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot[0].1.len(), 1);
        assert!(Arc::ptr_eq(&snapshot[0].1[0].1, &second));
        wait(manager.wait_session_releases("unrelated")).unwrap();
        assert_eq!(manager.session_flight_count(), 1);
        second.complete(Ok(()));
        wait(manager.wait_session_releases("session")).unwrap();
        assert_eq!(manager.session_flight_count(), 0);
    }
    #[test]
    fn scheduler_cannot_start_io_before_acceptance_or_after_rejection() {
        struct StartedThenFailed { panic: bool }
        impl ResourceScheduler for StartedThenFailed {
            fn submit(&self, job: ResourceJob) -> Result<()> {
                job();
                assert!(!self.panic, "scheduler panicked after invoking the job");
                Err(Error::Runtime("scheduler rejected after invoking the job".into()))
            }
        }
        for panic in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let observed = calls.clone();
            let manager = RequestResourceCoordinator::new(backend(Arc::new(move |_, _| {
                observed.fetch_add(1, Ordering::Relaxed); Ok(())
            }))).unwrap();
            manager.set_scheduler(Some(Arc::new(StartedThenFailed { panic })));
            let gate = manager.start_generation(key("submission-order")).unwrap();
            let flight = manager.idle_release(&gate).unwrap();
            assert!(flight.blocking_wait().is_err());
            assert_eq!(manager.physical_count(), 0);
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            manager.set_scheduler(None);
            wait(manager.wait_session_releases("session")).unwrap();
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            wait(manager.finish_all_generations()).unwrap();
        }
    }
    #[test]
    fn sdk_scheduler_failure_keeps_a_retryable_barrier_without_a_physical_owner() {
        struct Reject(bool);
        impl ResourceScheduler for Reject {
            fn submit(&self, _: ResourceJob) -> Result<()> {
                assert!(!self.0, "SDK submission panicked");
                Err(Error::Runtime("SDK submission rejected".into()))
            }
        }
        for panic in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let manager = RequestResourceCoordinator::new(
            backend(Arc::new(move |_, _| {
                observed.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })))
        .unwrap();
        manager.set_scheduler(Some(Arc::new(Reject(panic))));
        let context = manager.start_generation(key("rejected")).unwrap();
        let flight = manager.idle_release(&context).unwrap();
        assert!(flight.blocking_wait().is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(manager.physical_count(), 0);
        assert_eq!(manager.session_flight_count(), 1);
        manager.set_scheduler(None);
        wait(manager.wait_session_releases("session")).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(manager.session_flight_count(), 0);
        wait(manager.finish_all_generations()).unwrap();
        assert_eq!(manager.generation_count(), 0);
        }
    }
    #[test]
    fn shutdown_retires_completed_idle_generations_without_duplicate_mm_release() {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let backend = backend(Arc::new(move |_, _| {
            observed.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));
        let manager = RequestResourceCoordinator::new(backend.clone()).unwrap();
        let context = manager.start_generation(key("idle")).unwrap();
        manager
            .idle_release(&context)
            .unwrap()
            .blocking_wait()
            .unwrap();
        wait(manager.finish_all_generations()).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(backend.preloads.load(Ordering::Relaxed), 1);
        assert_eq!(manager.generation_count(), 0);
        assert_eq!(manager.physical_count(), 0);
        assert_eq!(manager.session_flight_count(), 0);
    }
    #[test]
    fn idle_epochs_and_terminal_join_one_generation_without_duplicate_mm_release() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let blocked = gate();
        let release_gate = blocked.clone();
        let (entered, received) = mpsc::channel();
        let backend = backend(Arc::new(move |_, _| {
            counter.fetch_add(1, Ordering::Relaxed);
            entered.send(()).unwrap();
            block(&release_gate);
            Ok(())
        }));
        let manager = RequestResourceCoordinator::new(backend.clone()).unwrap();
        let context = manager.start_generation(key("g")).unwrap();
        let first = manager.idle_release(&context).unwrap();
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(Arc::ptr_eq(
            &first,
            &manager.idle_release(&context).unwrap()
        ));
        let terminal = manager.terminal_release(&context).unwrap();
        assert!(terminal.result().is_none());
        unblock(&blocked);
        wait(terminal.wait()).unwrap().unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(backend.preloads.load(Ordering::Relaxed), 1);
        assert_eq!(manager.generation_count(), 0);
        assert!(manager.idle_release(&context).is_err());
        assert!(Arc::ptr_eq(
            &terminal,
            &manager.terminal_release(&context).unwrap()
        ));
    }
    #[test]
    fn physical_holds_release_media_before_mm_and_do_not_occupy_workers() {
        let order = Arc::new(Mutex::new(vec![]));
        let mm_order = order.clone();
        let backend = backend(Arc::new(move |_, _| {
            mm_order.lock().unwrap().push("mm");
            Ok(())
        }));
        let manager = RequestResourceCoordinator::new(backend).unwrap();
        let context = manager.start_generation(key("g")).unwrap();
        let media_order = order.clone();
        let hold = manager
            .acquire_hold(
                &context.request,
                Some(Box::new(move || Box::pin(async move {
                    media_order.lock().unwrap().push("media");
                    Ok(())
                }))),
            )
            .unwrap();
        let other = manager.acquire_hold(&context.request, None).unwrap();
        let flight = manager.idle_release(&context).unwrap();
        assert!(flight.result().is_none());
        assert_eq!(manager.physical_count(), 0);
        hold.release().unwrap();
        hold.release().unwrap();
        assert!(flight.result().is_none());
        other.release().unwrap();
        wait(flight.wait()).unwrap().unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["media", "mm"]);
        wait(manager.terminal_release(&context).unwrap().wait())
            .unwrap()
            .unwrap();
    }
    #[test]
    fn failed_session_release_retries_once_and_waiter_cancellation_keeps_physical_flight() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let backend = backend(Arc::new(move |_, _| {
            if counter.fetch_add(1, Ordering::Relaxed) == 0 {
                Err(Error::Runtime("first MM release fails".into()))
            } else {
                Ok(())
            }
        }));
        let manager = RequestResourceCoordinator::new(backend).unwrap();
        let context = manager.start_generation(key("g")).unwrap();
        let flight = manager.idle_release(&context).unwrap();
        drop(flight.wait());
        assert!(wait(flight.wait()).unwrap().is_err());
        wait(manager.wait_session_releases("another-session")).unwrap();
        wait(manager.wait_session_releases("session")).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        wait(manager.wait_session_releases("session")).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        wait(manager.terminal_release(&context).unwrap().wait())
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
    #[test]
    fn generations_share_physical_mm_owner_but_keep_independent_terminal_preloads() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let blocked = gate();
        let mm_gate = blocked.clone();
        let (entered, received) = mpsc::channel();
        let backend = backend(Arc::new(move |_, _| {
            counter.fetch_add(1, Ordering::Relaxed);
            entered.send(()).unwrap();
            block(&mm_gate);
            Ok(())
        }));
        let manager = RequestResourceCoordinator::new(backend.clone()).unwrap();
        let one = manager.start_generation(key("same")).unwrap();
        let two = manager.start_generation(key("same")).unwrap();
        assert_ne!(one.generation, two.generation);
        let first = manager.idle_release(&one).unwrap();
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(manager.acquire_hold(&one.request, None).is_err());
        let second = manager.idle_release(&two).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        unblock(&blocked);
        wait(first.wait()).unwrap().unwrap();
        wait(second.wait()).unwrap().unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        wait(manager.terminal_release(&one).unwrap().wait())
            .unwrap()
            .unwrap();
        wait(manager.terminal_release(&two).unwrap().wait())
            .unwrap()
            .unwrap();
        assert_eq!(backend.preloads.load(Ordering::Relaxed), 2);
        assert_eq!(manager.generation_count(), 0);
    }
    #[test]
    fn quarantine_prevents_mm_recycling_and_failed_terminal_still_attempts_preload_cleanup() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let backend = backend(Arc::new(move |_, _| {
            counter.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }));
        let manager = RequestResourceCoordinator::new(backend.clone()).unwrap();
        let context = manager.start_generation(key("g")).unwrap();
        manager.quarantine(&context.request, "reader unconfirmed".into());
        assert!(manager.acquire_hold(&context.request, None).is_err());
        let result = wait(manager.terminal_release(&context).unwrap().wait()).unwrap();
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("reader unconfirmed"));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(backend.preloads.load(Ordering::Relaxed), 1);
        assert!(wait(manager.wait_session_releases("session")).is_err());
    }
    #[test]
    fn release_barriers_wait_for_physical_completion_observer_publication() {
        let flight = ReleaseFlight::new();
        let before = flight.wait();
        let (entered, seen) = mpsc::channel();
        let (release, allowed) = mpsc::channel();
        let nested = flight.clone();
        flight.subscribe(Box::new(move |result| {
            result.unwrap();
            // A Future callback may reenter completion; it cannot take over
            // this physical owner's publication or complete twice.
            nested.complete(Ok(()));
            entered.send(()).unwrap();
            allowed.recv_timeout(Duration::from_secs(1)).unwrap();
        }));
        let owner = flight.clone();
        let worker = thread::spawn(move || owner.complete(Ok(())));
        seen.recv_timeout(Duration::from_secs(1)).unwrap();
        let during = flight.wait();
        assert!(!before.is_ready());
        assert!(!during.is_ready());
        release.send(()).unwrap();
        worker.join().unwrap();
        wait(before).unwrap().unwrap();
        wait(during).unwrap().unwrap();
        assert!(flight.result().unwrap().is_ok());
    }
    #[test]
    fn origin_capacity_and_completion_callbacks_reenter_without_state_mutex() {
        let backend = backend(Arc::new(|_, _| Ok(())));
        let manager = RequestResourceCoordinator::new(backend.clone()).unwrap();
        let context = manager.start_generation(key("g")).unwrap();
        manager.mark_origin_active(&context.request, true);
        let first = manager.idle_release(&context).unwrap();
        wait(first.wait()).unwrap().unwrap();
        assert_eq!(backend.capacity.load(Ordering::Relaxed), 0);
        manager.mark_origin_active(&context.request, false);
        let release = manager.idle_release(&context).unwrap();
        let owner = manager.clone();
        let request = context.request.clone();
        let (done, received) = mpsc::channel();
        release.subscribe(Box::new(move |result| {
            result.unwrap();
            owner
                .acquire_hold(&request, None)
                .unwrap()
                .release()
                .unwrap();
            done.send(()).unwrap();
        }));
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(backend.capacity.load(Ordering::Relaxed), 1);
        wait(manager.terminal_release(&context).unwrap().wait())
            .unwrap()
            .unwrap();
    }
}
