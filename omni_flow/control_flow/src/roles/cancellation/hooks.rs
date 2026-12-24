//! Exact active business-hook windows and loop-neutral cancellation flights.
//! Redis publication and user callbacks run outside the membership mutex.
use super::cancellation::{
    ActivationCancelCache, CancelHookLedger, HookAdmission, HookKey, HookOutcome, HookResult,
    InterfaceCancelContext,
};
use crate::execution::invocation::CancellationToken;
use crate::roles::cancel_owner::OwnerGeneration;
use crate::protocol::RequestKey;
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub trait CancelEndpointRegistry: Send + Sync + 'static {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED
    }
    fn validate_async(&self) -> Result<()> {
        Err(Error::Runtime("registry lacks native asynchronous cancel checks".into()))
    }
    /// Publish the first active interface and read its tombstone atomically.
    fn register(&self, request: &RequestKey, interface: &str) -> Result<bool>;
    fn is_cancelled(&self, request: &RequestKey) -> Result<bool>;
    fn checks(self: Arc<Self>, _rows: Vec<(RequestKey, Option<String>)>)
        -> std::pin::Pin<Box<dyn std::future::Future<Output=Result<Vec<bool>>> + Send>> {
        Box::pin(async { Err(Error::Runtime("registry lacks native asynchronous cancel checks".into())) })
    }
}
impl CancelEndpointRegistry for crate::discovery::ServiceRegistry {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn validate_async(&self)->Result<()> {Ok(())}
    fn checks(self: Arc<Self>, rows: Vec<(RequestKey, Option<String>)>)
        -> std::pin::Pin<Box<dyn std::future::Future<Output=Result<Vec<bool>>> + Send>> {
        Box::pin(async move { self.cancel_checks_async(&rows).await.map_err(|e|Error::Runtime(e.to_string())) })
    }

    fn register(&self, request: &RequestKey, interface: &str) -> Result<bool> {
        self.register_cancel_interface(
            request.session_id(),
            request.gc_id(),
            interface,
            crate::protocol::constants::ROUTE_CANCEL_GRAPH_CALL,
            crate::hyperparams::roles::CANCEL_RESIDENT_ROUTE_TTL_S,
        )
        .map_err(|error| Error::Runtime(error.to_string()))
    }
    fn is_cancelled(&self, request: &RequestKey) -> Result<bool> {
        self.is_cancelled_graph_call(request.session_id(), request.gc_id())
            .map_err(|error| Error::Runtime(error.to_string()))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelInterfaceMember {
    pub node_key: String,
    pub activation_id: String,
    pub dp_idx: Option<i64>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CancelInterfaceAdmission {
    pub token: Option<u64>,
    pub first: bool,
    pub cancelled: bool,
    /// The legacy forward boundary logs registration failures and proceeds.
    pub control_error: Option<String>,
}
struct ActiveEntry {
    published: bool,
    members: IndexMap<u64, CancelInterfaceMember>,
    waiters: Vec<Resolver<()>>,
}
#[derive(Default)]
struct MembershipState {
    next_token: u64,
    published: HashMap<RequestKey, usize>,
    entries: HashMap<(RequestKey, String), ActiveEntry>,
}
struct ControlEntry {
    token:CancellationToken,
    waiters:Vec<Resolver<()>>,
    generation:Option<OwnerGeneration>,
    // Startup cancellation may abort preparation. Once startup returns, actual
    // business policy owns forward cancellation; this token must stay silent.
    starting:bool,
    context:Option<Arc<crate::execution::GraphCallContext>>,
    request_scope:Option<omni_flow_data_flow_v2::sdk::bridge::RequestScope>,
    physical:Option<omni_native_runtime::io::receipt::Receipt<Result<()>>>,
}
#[derive(Default)]
struct Controls {
    next:u64,
    // Identity, cancellation token and physical waiters share one live owner.
    entries:HashMap<RequestKey,HashMap<u64,ControlEntry>>,
}
#[derive(Clone)]
pub struct ActiveCancelInterfaces {
    role: Arc<str>,
    checks: Arc<omni_native_runtime::io::ordered::KeyedOrderedLanes>,
    state: Arc<Mutex<MembershipState>>,
    published_count: Arc<AtomicUsize>,
    registry: Option<Arc<dyn CancelEndpointRegistry>>,
    probe: Arc<Mutex<ActivationCancelCache>>,
    reasons: Arc<Mutex<HashMap<RequestKey, String>>>,
    controls: Arc<Mutex<Controls>>,
}
impl ActiveCancelInterfaces {
    pub fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        self.registry.as_ref().map_or(omni_native_runtime::service_abi::ExecutionContract::NATIVE,
            |registry| registry.execution_contract())
    }
    pub fn new(role: impl Into<String>, registry: Option<Arc<dyn CancelEndpointRegistry>>) -> Self {
        // Preserve same-session submission order and total admission, while
        // independent sessions no longer wait for a timer or another batch.
        let checks=omni_native_runtime::io::ordered::KeyedOrderedLanes::new(crate::hyperparams::roles::CANCEL_KEYED_LANE_CAPACITY)
            .expect("nonzero cancellation admission capacity");
        Self {
            checks,
            role: Arc::from(role.into()),
            state: Arc::new(Mutex::new(MembershipState::default())),
            published_count: Arc::new(AtomicUsize::new(0)),
            registry,
            probe: Arc::new(Mutex::new(ActivationCancelCache::new(
                crate::hyperparams::roles::CANCEL_ACTIVE_CACHE_MS,
                crate::hyperparams::roles::CANCEL_CACHE_TTL_S,
                crate::hyperparams::roles::CANCEL_CACHE_LIMIT,
            ))),
            reasons: Arc::new(Mutex::new(HashMap::new())),
            controls: Arc::new(Mutex::new(Controls::default())),
        }
    }
    /// A successful atomic endpoint publication covers cancellation push for
    /// this membership. No window is inferred from a queued Redis operation.
    pub fn try_probe_local(&self, request: &RequestKey) -> Option<bool> {
        let mut probe = self.probe.lock().unwrap();
        if probe.is_marked_cancelled(request) {
            return Some(true);
        }
        if let Some(value) = probe.lookup(request) {
            return Some(value);
        }
        drop(probe);
        if self.published_count.load(Ordering::Acquire) > 0
            && self.state.lock().unwrap().published.contains_key(request)
        {
            return Some(self.probe.lock().unwrap().is_marked_cancelled(request));
        }
        None
    }
    fn needs_publication(&self, request: &RequestKey, interface: &str, token: Option<u64>) -> bool {
        token.is_some() && self.state.lock().unwrap().entries
            .get(&(request.clone(), interface.to_owned())).is_some_and(|entry| !entry.published)
    }
    fn mark_published(&self, request: &RequestKey, interface: &str, token: Option<u64>) {
        let Some(token) = token else { return; };
        let mut state = self.state.lock().unwrap();
        if let Some(entry) = state.entries.get_mut(&(request.clone(), interface.to_owned())) {
            // A late receipt cannot publish a replacement membership.
            if entry.members.contains_key(&token) && !entry.published {
                entry.published = true;
                *state.published.entry(request.clone()).or_default() += 1;
                self.published_count.fetch_add(1, Ordering::Release);
            }
        }
    }
    pub fn validate_async_queries(&self)->Result<()> {
        self.registry.as_ref().map_or(Ok(()),|registry|registry.validate_async())
    }
    fn enter_local(
        &self,
        request: &RequestKey,
        interface: &str,
        has_hook: bool,
        member: CancelInterfaceMember,
        locally_cancelled: bool,
    ) -> Result<CancelInterfaceAdmission> {
        if interface.is_empty() {
            return Err(Error::Protocol("interface_name must not be empty".into()));
        }
        let marked_locally = self.probe.lock().unwrap().is_marked_cancelled(request);
        if locally_cancelled || marked_locally {
            return Ok(CancelInterfaceAdmission {
                token: None,
                first: false,
                cancelled: true,
                control_error: None,
            });
        }
        let (token, first) = if has_hook {
            let mut state = self.state.lock().unwrap();
            state.next_token = state
                .next_token
                .checked_add(1)
                .ok_or_else(|| Error::Runtime("cancel interface token exhausted".into()))?;
            let token = state.next_token;
            let key = (request.clone(), interface.to_owned());
            let first = !state.entries.contains_key(&key);
            state
                .entries
                .entry(key)
                .or_insert_with(|| ActiveEntry {
                    published: false,
                    members: IndexMap::new(),
                    waiters: Vec::new(),
                })
                .members
                .insert(token, member);
            (Some(token), first)
        } else {
            (None, false)
        };
        Ok(CancelInterfaceAdmission {
            token,
            first,
            cancelled: false,
            control_error: None,
        })
    }
    pub fn enter(&self, request:&RequestKey, interface:&str, has_hook:bool,
        member:CancelInterfaceMember, locally_cancelled:bool)->Result<CancelInterfaceAdmission> {
        let mut admission=self.enter_local(request,interface,has_hook,member,locally_cancelled)?;
        if admission.cancelled {return Ok(admission);}
        let publish=self.needs_publication(request,interface,admission.token);
        let result=match &self.registry {
            Some(registry) if publish=>registry.register(request,interface),
            _=>self.probe(request),
        };
        match result {
            Ok(value)=>{
                admission.cancelled=value || self.probe.lock().unwrap().is_marked_cancelled(request);
                if publish && !admission.cancelled { self.mark_published(request,interface,admission.token); }
                if admission.cancelled && admission.token.is_some() {
                    let token = admission.token.take();
                    self.leave(request, interface, token);
                }
            },
            Err(error)=>{admission.control_error=Some(error.to_string());}
        }
        Ok(admission)
    }
    /// Membership is installed before native IO; a dropped observer cannot leak
    /// a token or suppress a locally received cancellation mark.
    pub async fn enter_async(&self, request:&RequestKey, interface:&str, has_hook:bool,
        member:CancelInterfaceMember, locally_cancelled:bool)->Result<CancelInterfaceAdmission> {
        let diagnostic=crate::observability::first_output::FirstOutput::once("cancel_check",request);
        self.validate_async_queries()?;
        if interface.is_empty() {
            return Err(Error::Protocol("interface_name must not be empty".into()));
        }
        // Fast path when no cancel hook is registered: check the local cache
        // under a single mutex lock instead of locking probe/state 3-4 times.
        if !has_hook {
            if locally_cancelled {
                return Ok(CancelInterfaceAdmission {
                    token: None,
                    first: false,
                    cancelled: true,
                    control_error: None,
                });
            }
            let (cached, started) = {
                let mut probe = self.probe.lock().unwrap();
                let now = probe.now();
                if probe.is_marked_cancelled(request) {
                    (Some(true), now)
                } else {
                    (probe.lookup_at(request, now), now)
                }
            };
            let cached = match cached {
                Some(value) => Some(value),
                None => {
                    if self.published_count.load(Ordering::Acquire) > 0
                        && self.state.lock().unwrap().published.contains_key(request)
                    {
                        Some(self.probe.lock().unwrap().is_marked_cancelled(request))
                    } else {
                        None
                    }
                }
            };
            diagnostic.mark("local_ready");
            if let Some(value) = cached {
                diagnostic.mark("observed");
                return Ok(CancelInterfaceAdmission {
                    token: None,
                    first: false,
                    cancelled: value,
                    control_error: None,
                });
            }
            let result = if self.published_count.load(Ordering::Acquire) == 0
                && self.state.lock().unwrap().entries.is_empty()
            {
                diagnostic.mark("submitted");
                diagnostic.mark("owner_running");
                let query: Result<bool> = async {
                    let values = match &self.registry {
                        Some(registry) => registry.clone().checks(vec![(request.clone(), None)]).await?,
                        None => vec![false],
                    };
                    diagnostic.mark("backend_returned");
                    if values.len() != 1 {
                        return Err(Error::Protocol("cancel check cardinality mismatch".into()));
                    }
                    let cancelled = self
                        .probe
                        .lock()
                        .unwrap()
                        .observe_started(request.clone(), values[0], started);
                    Ok(cancelled)
                }
                .await;
                query
            } else {
                let registry = self.registry.clone();
                let owner = self.clone();
                let req = request.clone();
                let trace = diagnostic.clone();
                diagnostic.mark("submitted");
                match self.checks.submit(request.session_id(), async move {
                    trace.mark("owner_running");
                    if let Some(cached_now) = owner.try_probe_local(&req) {
                        trace.mark("backend_returned");
                        return Ok(cached_now);
                    }
                    let values = match registry {
                        Some(registry) => registry.checks(vec![(req.clone(), None)]).await?,
                        None => vec![false],
                    };
                    trace.mark("backend_returned");
                    if values.len() != 1 {
                        return Err(Error::Protocol("cancel check cardinality mismatch".into()));
                    }
                    let cancelled = owner
                        .probe
                        .lock()
                        .unwrap()
                        .observe_started(req, values[0], started);
                    Ok(cancelled)
                }) {
                    Ok(done) => done
                        .await
                        .unwrap_or_else(|| Err(Error::Runtime("cancel query owner stopped".into()))),
                    Err(reason) => Err(Error::Runtime(reason.to_string())),
                }
            };
            diagnostic.mark("observed");
            return Ok(match result {
                Ok(cancelled) => CancelInterfaceAdmission {
                    token: None,
                    first: false,
                    cancelled,
                    control_error: None,
                },
                Err(error) => CancelInterfaceAdmission {
                    token: None,
                    first: false,
                    cancelled: true,
                    control_error: Some(error.to_string()),
                },
            });
        }
        let mut admission=self.enter_local(request,interface,has_hook,member,locally_cancelled)?;
        if admission.cancelled {return Ok(admission);}
        struct Guard<'a>(&'a ActiveCancelInterfaces, &'a RequestKey, &'a str, Option<u64>);
        impl Drop for Guard<'_> {fn drop(&mut self){self.0.leave(self.1,self.2,self.3);}}
        let mut guard=Guard(self,request,interface,admission.token);
        let publish=self.needs_publication(request,interface,admission.token);
        let cached=self.try_probe_local(request);
        diagnostic.mark("local_ready");
        let result=if !publish && cached.is_some() {
            Ok(cached.unwrap())
        }else{
            let started=self.probe.lock().unwrap().now();
            let registry=self.registry.clone();
            let owner = self.clone();
            let req = request.clone();
            let iface = interface.to_owned();
            let token = admission.token;
            let trace=diagnostic.clone();diagnostic.mark("submitted");
            match self.checks.submit(request.session_id(),async move {
                trace.mark("owner_running");
                let publish_now = owner.needs_publication(&req, &iface, token);
                if !publish_now {
                    if let Some(cached_now) = owner.try_probe_local(&req) {
                        trace.mark("backend_returned");
                        let cancelled = owner.probe.lock().unwrap().observe_started(req, cached_now, started);
                        return Ok(cancelled);
                    }
                }
                let row = (req.clone(), publish_now.then(|| iface.clone()));
                let values=match registry {
                    Some(registry)=>registry.checks(vec![row]).await?,
                    None=>vec![false],
                };
                trace.mark("backend_returned");
                if values.len()!=1 {return Err(Error::Protocol("cancel check cardinality mismatch".into()));}
                let cancelled = owner.probe.lock().unwrap().observe_started(req.clone(), values[0], started);
                if publish_now && !cancelled {
                    owner.mark_published(&req, &iface, token);
                }
                Ok(cancelled)
            }) {
                Ok(done)=>done.await.unwrap_or_else(||Err(Error::Runtime("cancel query owner stopped".into()))),
                Err(reason)=>Err(Error::Runtime(reason.to_string())),
            }
        };
        diagnostic.mark("observed");
        match result {
            Ok(value)=>{
                admission.cancelled = value;
            },
            Err(error)=>{admission.control_error=Some(error.to_string());admission.cancelled=true;}
        }
        if admission.cancelled {
            admission.token = None;
            // Drop guard automatically calls `self.leave(...)` to retire membership.
        } else {
            guard.3 = None;
        }
        Ok(admission)
    }
    pub fn leave(&self, request: &RequestKey, interface: &str, token: Option<u64>) {
        let Some(token) = token else {
            return;
        };
        let removed = {
            let mut state = self.state.lock().unwrap();
            let key = (request.clone(), interface.to_owned());
            match state.entries.get_mut(&key) {
                Some(entry) => {
                    entry.members.shift_remove(&token);
                    if entry.members.is_empty() {
                        let removed=state.entries.remove(&key);
                        if removed.as_ref().is_some_and(|entry|entry.published) {
                            let count=state.published.get_mut(request).expect("published membership count");
                            *count-=1;
                            self.published_count.fetch_sub(1, Ordering::Release);
                            if *count==0 {state.published.remove(request);}
                        }
                        removed
                    } else {
                        None
                    }
                }
                None => None,
            }
        };
        if let Some(entry) = removed {
            for waiter in entry.waiters {
                waiter.resolve(());
            }
        }
    }
    pub fn context(&self, base: &InterfaceCancelContext) -> InterfaceCancelContext {
        let members: Vec<CancelInterfaceMember> = self
            .state
            .lock()
            .unwrap()
            .entries
            .get(&(base.request.clone(), base.interface_name.clone()))
            .map(|entry| entry.members.values().cloned().collect())
            .unwrap_or_default();
        let mut node_keys = Vec::new();
        let mut activation_ids = Vec::new();
        let mut dp_indices = Vec::new();
        let mut nodes = HashSet::new();
        let mut activations = HashSet::new();
        let mut dps = HashSet::new();
        for member in members {
            if !member.node_key.is_empty() && nodes.insert(member.node_key.clone()) {
                node_keys.push(member.node_key);
            }
            if !member.activation_id.is_empty() && activations.insert(member.activation_id.clone())
            {
                activation_ids.push(member.activation_id);
            }
            if let Some(dp) = member.dp_idx {
                if dps.insert(dp) {
                    dp_indices.push(dp);
                }
            }
        }
        InterfaceCancelContext {
            request: base.request.clone(),
            cancel_id: base.cancel_id.clone(),
            reason: base.reason.clone(),
            release_session:base.release_session,
            role: self.role.to_string(),
            interface_name: base.interface_name.clone(),
            node_keys,
            activation_ids,
            dp_indices,
        }
    }
    pub fn wait_done(&self, request: &RequestKey, interface: &str) -> Promise<()> {
        let (resolver, future) = promise();
        let resolver = {
            let mut state = self.state.lock().unwrap();
            if let Some(entry) = state
                .entries
                .get_mut(&(request.clone(), interface.to_owned()))
            {
                entry.waiters.push(resolver);
                None
            } else {
                Some(resolver)
            }
        };
        if let Some(resolver) = resolver {
            resolver.resolve(());
        }
        future
    }
    pub fn contains(&self, request: &RequestKey, interface: &str) -> bool {
        self.state
            .lock()
            .unwrap()
            .entries
            .contains_key(&(request.clone(), interface.to_owned()))
    }
    pub fn probe(&self, request: &RequestKey) -> Result<bool> {
        if let Some(cached)=self.try_probe_local(request) {return Ok(cached);}
        let (cached, started) = self.probe.lock().unwrap().probe(request);
        if let Some(cached) = cached {
            return Ok(cached);
        }
        let Some(registry) = &self.registry else {
            return Ok(false);
        };
        let cancelled = registry.is_cancelled(request)?;
        Ok(self
            .probe
            .lock()
            .unwrap()
            .observe_started(request.clone(), cancelled, started))
    }
    pub fn mark_cancelled(&self, request: &RequestKey) {
        self.probe.lock().unwrap().mark_cancelled(request.clone());
        let tokens = self.controls.lock().unwrap().entries.get(request).map(|entries|
            entries.values().filter(|entry|entry.starting).map(|entry|entry.token.clone()).collect::<Vec<_>>()).unwrap_or_default();
        for token in tokens { token.cancel(); }
    }
    pub fn observe_active(&self, request: &RequestKey) {
        let mut probe = self.probe.lock().unwrap();
        let started = probe.now();
        probe.observe_started(request.clone(), false, started);
    }
    pub fn mark_cancelled_reason(&self, request: &RequestKey, reason: &str) {
        let mut reasons = self.reasons.lock().unwrap();
        reasons.insert(request.clone(), reason.into());
        let needs_prune = reasons.len() > crate::hyperparams::roles::CANCEL_CACHE_LIMIT;
        drop(reasons);
        self.mark_cancelled(request);
        if needs_prune {
            let probe = self.probe.lock().unwrap();
            self.reasons
                .lock()
                .unwrap()
                .retain(|request, _| probe.is_marked_cancelled(request));
        }
    }
    pub fn reason(&self, request: &RequestKey) -> Option<String> {
        if self.probe.lock().unwrap().lookup(request) == Some(true) {
            self.reasons.lock().unwrap().get(request).cloned()
        } else {
            self.reasons.lock().unwrap().remove(request);
            None
        }
    }
    pub fn wait_matching(&self, session: &str, gc: Option<&str>) -> Vec<Promise<()>> {
        let keys = self
            .state
            .lock()
            .unwrap()
            .entries
            .keys()
            .filter(|(request, _)| {
                request.session_id() == session && gc.is_none_or(|gc| request.gc_id() == gc)
            })
            .cloned()
            .collect::<Vec<_>>();
        keys.into_iter()
            .map(|(request, interface)| self.wait_done(&request, &interface))
            .collect()
    }
    pub fn requests(&self, session: &str, gc: Option<&str>) -> Vec<RequestKey> {
        let mut requests = self
            .state
            .lock()
            .unwrap()
            .entries
            .keys()
            .filter(|(request, _)| {
                request.session_id() == session && gc.is_none_or(|gc| request.gc_id() == gc)
            })
            .map(|(request, _)| request.clone())
            .collect::<Vec<_>>();
        requests.extend(
            self.controls
                .lock()
                .unwrap()
                .entries
                .keys()
                .filter(|request| {
                    request.session_id() == session && gc.is_none_or(|gc| request.gc_id() == gc)
                })
                .cloned(),
        );
        requests.sort_by(|a, b| a.gc_id().cmp(b.gc_id()));
        requests.dedup();
        requests
    }
    pub fn begin_control(&self, request: &RequestKey) -> Result<(u64, CancellationToken)> {
        let (id, token) = {
            let mut controls = self.controls.lock().unwrap();
            if controls.entries.get(request).is_some_and(|entries|entries.values().any(|entry|entry.starting)) {
                return Err(Error::Protocol(format!(
                    "duplicate active RequestKey {request:?}"
                )));
            }
            controls.next=controls.next.checked_add(1)
                .ok_or_else(||Error::Runtime("cancel control identity exhausted".into()))?;
            let id=controls.next;
            let token=CancellationToken::default();
            controls.entries.entry(request.clone()).or_default().insert(id,ControlEntry {token:token.clone(),waiters:vec![],generation:None,starting:true,context:None,request_scope:None,physical:None});
            (id, token)
        };
        if self.probe.lock().unwrap().lookup(request) == Some(true) {
            token.cancel();
        }
        Ok((id, token))
    }
    /// Bind a native registry boot exactly once to the original live owner.
    /// This identity alone never grants permission to omit a cancellation query.
    pub(crate) fn bind_control_generation(&self,request:&RequestKey,id:u64,boot:&str)->Result<OwnerGeneration> {
        let generation=OwnerGeneration::new(boot,id)?;
        let mut controls=self.controls.lock().unwrap();
        let entry=controls.entries.get_mut(request).and_then(|entries|entries.get_mut(&id))
            .ok_or_else(||Error::Protocol("cancel owner generation is no longer live".into()))?;
        if entry.generation.as_ref().is_some_and(|bound|bound!=&generation) {
            return Err(Error::Protocol("cancel owner boot identity is already bound".into()));
        }
        entry.generation=Some(generation.clone());
        Ok(generation)
    }
    pub(crate) fn control_generation(&self,request:&RequestKey,id:u64)->Option<OwnerGeneration> {
        self.controls.lock().unwrap().entries.get(request).and_then(|entries|entries.get(&id)).and_then(|entry|entry.generation.clone())
    }
    /// Matching returns only the original token. A stale notification cannot
    /// mark the RequestKey cache or touch a replacement generation.
    pub(crate) fn owner_token(&self,request:&RequestKey,generation:&OwnerGeneration)->Option<CancellationToken> {
        self.controls.lock().unwrap().entries.get(request)
            .and_then(|entries|entries.values().find(|entry|entry.generation.as_ref()==Some(generation))).map(|entry|entry.token.clone())
    }
    /// Retain the actual original native begin receipt on the same owner.
    /// Presence is not a physical-drain receipt or query-omission proof.
    pub(crate) fn bind_control_scope(&self,request:&RequestKey,id:u64,scope:omni_flow_data_flow_v2::sdk::bridge::RequestScope)->Result<()> {
        if !scope.matches(request.gc_id(),Some(request.session_id())) {
            return Err(Error::Protocol("cancel owner native request scope mismatch".into()));
        }
        let mut controls=self.controls.lock().unwrap();
        let entry=controls.entries.get_mut(request).and_then(|entries|entries.get_mut(&id))
            .ok_or_else(||Error::Protocol("cancel owner native request is no longer live".into()))?;
        if entry.request_scope.as_ref().is_some_and(|bound|!bound.same_owner(&scope)) {
            return Err(Error::Protocol("cancel owner native request is already bound".into()));
        }
        entry.request_scope=Some(scope);Ok(())
    }
    pub(crate) fn control_scope(&self,request:&RequestKey,id:u64)->Option<omni_flow_data_flow_v2::sdk::bridge::RequestScope> {
        self.controls.lock().unwrap().entries.get(request).and_then(|entries|entries.get(&id)).and_then(|entry|entry.request_scope.clone())
    }
    /// Observe the original owned body's receipt. Controls never produces a
    /// physical result from its own count, removal or startup status.
    pub(crate) fn bind_control_physical(&self,request:&RequestKey,id:u64,receipt:omni_native_runtime::io::receipt::Receipt<Result<()>>)->Result<()> {
        let mut controls=self.controls.lock().unwrap();
        let entry=controls.entries.get_mut(request).and_then(|entries|entries.get_mut(&id))
            .ok_or_else(||Error::Protocol("cancel owner physical receipt is no longer live".into()))?;
        if entry.physical.is_some() {return Err(Error::Protocol("cancel owner physical receipt is already bound".into()));}
        entry.physical=Some(receipt);Ok(())
    }
    pub(crate) fn control_physical(&self,request:&RequestKey,id:u64)->Option<omni_native_runtime::io::receipt::Receipt<Result<()>>> {
        self.controls.lock().unwrap().entries.get(request).and_then(|entries|entries.get(&id)).and_then(|entry|entry.physical.clone())
    }
    /// Bind only the actual context installed by this original start. The
    /// startup token is not subscribed to its forward beyond startup itself.
    pub(crate) fn bind_control_context(&self,request:&RequestKey,id:u64,context:Arc<crate::execution::GraphCallContext>)->Result<()> {
        if &context.request != request {return Err(Error::Protocol("cancel owner context request mismatch".into()));}
        let mut controls=self.controls.lock().unwrap();
        let entry=controls.entries.get_mut(request).and_then(|entries|entries.get_mut(&id))
            .ok_or_else(||Error::Protocol("cancel owner context is no longer live".into()))?;
        if entry.context.as_ref().is_some_and(|bound|!Arc::ptr_eq(bound,&context)) {
            return Err(Error::Protocol("cancel owner context is already bound".into()));
        }
        entry.context=Some(context);Ok(())
    }
    pub(crate) fn finish_control_start(&self,request:&RequestKey,id:u64)->Result<()> {
        let mut controls=self.controls.lock().unwrap();
        let entry=controls.entries.get_mut(request).and_then(|entries|entries.get_mut(&id))
            .ok_or_else(||Error::Protocol("cancel owner startup is no longer live".into()))?;
        if entry.context.is_none() {return Err(Error::Protocol("cancel owner startup has no actual context".into()));}
        entry.starting=false;Ok(())
    }
    pub fn complete_control(&self,request:&RequestKey,id:u64) {
        let removed={
            let mut controls=self.controls.lock().unwrap();
            let removed=controls.entries.get_mut(request).and_then(|entries|entries.remove(&id));
            if controls.entries.get(request).is_some_and(HashMap::is_empty) {controls.entries.remove(request);}
            removed
        };
        // Context/token destruction and waiter wakeups can reenter; neither
        // is allowed under the Controls mutex.
        if let Some(entry)=removed {for waiter in entry.waiters {waiter.resolve(());}}
    }
    pub fn wait_controls(&self,session:&str,gc:Option<&str>)->Vec<Promise<()>> {
        let mut controls=self.controls.lock().unwrap();
        controls.entries.iter_mut()
            .filter(|(request,_)|request.session_id()==session && gc.is_none_or(|gc|request.gc_id()==gc))
            .flat_map(|(_,entries)|entries.values_mut())
            .map(|entry|{let (ready,future)=promise();entry.waiters.push(ready);future}).collect()
    }
    pub fn control_count(&self) -> usize {
        self.controls.lock().unwrap().entries.values().map(HashMap::len).sum()
    }
    pub fn active_count(&self) -> usize {
        self.state.lock().unwrap().entries.len()
    }
    pub fn member_count(&self) -> usize {
        self.state
            .lock()
            .unwrap()
            .entries
            .values()
            .map(|entry| entry.members.len())
            .sum()
    }
}

#[derive(Default)]
struct FlightState {
    ledger: CancelHookLedger,
    waiters: HashMap<HookKey, Vec<Resolver<HookResult>>>,
}
/// One physical user hook per canonical cancel/request/interface, even when
/// callers run on different Python loops or cancel their individual waiters.
#[derive(Clone, Default)]
pub struct CancelHookFlights {
    state: Arc<Mutex<FlightState>>,
}
pub struct HookFlightAdmission {
    pub owner: bool,
    pub result: Promise<HookResult>,
}
impl CancelHookFlights {
    pub fn begin(&self, key: HookKey, configured: bool) -> HookFlightAdmission {
        let (resolver, future) = promise();
        if !configured {
            resolver.resolve(HookResult {
                outcome: HookOutcome::NotConfigured,
                detail: String::new(),
            });
            return HookFlightAdmission {
                owner: false,
                result: future,
            };
        }
        let (owner, immediate) = {
            let mut state = self.state.lock().unwrap();
            match state.ledger.begin(key.clone()) {
                HookAdmission::Completed(result) => (false, Some((resolver, result))),
                admission => {
                    state.waiters.entry(key).or_default().push(resolver);
                    (matches!(admission, HookAdmission::Owner), None)
                }
            }
        };
        if let Some((resolver, result)) = immediate {
            resolver.resolve(result);
        }
        HookFlightAdmission {
            owner,
            result: future,
        }
    }
    pub fn finish(&self, key: &HookKey, result: HookResult) -> bool {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            if !state.ledger.finish(key, result.clone()) {
                return false;
            }
            state.waiters.remove(key).unwrap_or_default()
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
        true
    }
    pub fn abandon(&self, key: &HookKey) -> bool {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            if !state.ledger.abandon(key) {
                return false;
            }
            state.waiters.remove(key).unwrap_or_default()
        };
        let result = HookResult {
            outcome: HookOutcome::Failed,
            detail: "cancel hook invocation cancelled".into(),
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
        true
    }
    pub fn running_count(&self) -> usize {
        self.state.lock().unwrap().ledger.running_len()
    }
    pub fn completed_count(&self) -> usize {
        self.state.lock().unwrap().ledger.completed_len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::task::{Context, Poll, Wake, Waker};

    struct Noop;
    impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    #[test]
    fn synchronous_only_registry_is_rejected_for_async_admission() {
        struct Legacy;
        impl CancelEndpointRegistry for Legacy {
            fn register(&self,_:&RequestKey,_:&str)->Result<bool>{panic!("must fail before synchronous IO")}
            fn is_cancelled(&self,_:&RequestKey)->Result<bool>{panic!("must fail before synchronous IO")}
        }
        let active=ActiveCancelInterfaces::new("role",Some(Arc::new(Legacy)));
        assert!(active.validate_async_queries().is_err());
        let request=RequestKey::new("s","g").unwrap();
        let error=omni_native_runtime::task::block_on(active.enter_async(&request,"run",true,
            CancelInterfaceMember::default(),false)).unwrap_err();
        assert!(error.to_string().contains("native asynchronous"));
        assert!(!active.contains(&request,"run"));
    }
    struct BatchRegistry {calls:AtomicUsize,fail:AtomicBool,hold:Mutex<Option<Promise<()>>>}
    impl CancelEndpointRegistry for BatchRegistry {
        fn validate_async(&self)->Result<()> {Ok(())}
        fn register(&self,_:&RequestKey,_:&str)->Result<bool>{panic!("synchronous registration used")}
        fn is_cancelled(&self,_:&RequestKey)->Result<bool>{panic!("synchronous lookup used")}
        fn checks(self:Arc<Self>,rows:Vec<(RequestKey,Option<String>)>)
            ->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Vec<bool>>>+Send>> {
            self.calls.fetch_add(1,Ordering::SeqCst);
            Box::pin(async move {
                let hold=self.hold.lock().unwrap().take();
                if let Some(hold)=hold {hold.await;}
                if self.fail.load(Ordering::SeqCst) {Err(Error::Runtime("injected batch failure".into()))}
                else {Ok(rows.iter().map(|(r,_)|r.gc_id()=="cancelled").collect())}})
        }
    }
    #[test]
    fn role_queries_preserve_cache_and_local_cancellation_race() {
        let registry=Arc::new(BatchRegistry {calls:AtomicUsize::new(0),fail:AtomicBool::new(false),hold:Mutex::new(None)});
        let active=ActiveCancelInterfaces::new("worker",Some(registry.clone()));
        let requests=(0..32).map(|i|RequestKey::new("s",format!("g-{i}")).unwrap()).collect::<Vec<_>>();
        let admissions=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(
            requests.iter().map(|request| {
                let active=active.clone();let request=request.clone();
                Box::pin(async move {active.enter_async(&request,"run",true,CancelInterfaceMember::default(),false).await.unwrap()})
                    as std::pin::Pin<Box<dyn Future<Output=CancelInterfaceAdmission>+Send>>
            }).collect::<Vec<_>>(),std::num::NonZeroUsize::new(64).unwrap()));
        assert_eq!(registry.calls.load(Ordering::SeqCst),32);
        assert_eq!(active.member_count(),32);
        for (request,admission) in requests.iter().zip(admissions) {assert!(!admission.cancelled);active.leave(request,"run",admission.token);}
        let request=RequestKey::new("s","local-race").unwrap();
        let (release,wait)=promise();*registry.hold.lock().unwrap()=Some(wait);
        let mut pending=Box::pin(active.enter_async(&request,"run",true,CancelInterfaceMember::default(),false));
        let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
        assert!(pending.as_mut().poll(&mut cx).is_pending());
        active.mark_cancelled(&request);release.resolve(());
        let admission=omni_native_runtime::task::block_on(pending).unwrap();assert!(admission.cancelled);
        active.leave(&request,"run",admission.token);
        assert_eq!(active.member_count(),0);
        registry.fail.store(true,Ordering::SeqCst);
        let admission=omni_native_runtime::task::block_on(active.enter_async(&requests[0],"run",true,CancelInterfaceMember::default(),false)).unwrap();
        assert!(admission.cancelled);assert!(admission.control_error.unwrap().contains("injected batch failure"));
        active.leave(&requests[0],"run",admission.token);
        let request=RequestKey::new("s","dropped").unwrap();
        let (release,wait)=promise();*registry.hold.lock().unwrap()=Some(wait);
        let mut pending=Box::pin(active.enter_async(&request,"run",true,CancelInterfaceMember::default(),false));
        assert!(pending.as_mut().poll(&mut cx).is_pending());drop(pending);
        assert_eq!(active.member_count(),0);release.resolve(());
    }
    #[test]
    fn pending_check_keeps_physical_owner_without_blocking_other_sessions() {
        struct Held {
            wait:Mutex<Option<Promise<()>>>,
            entered:Mutex<Option<Resolver<()>>>,
            finished:Mutex<Option<Resolver<()>>>,
        }
        impl CancelEndpointRegistry for Held {
            fn validate_async(&self)->Result<()> {Ok(())}
            fn register(&self,_:&RequestKey,_:&str)->Result<bool>{unreachable!()}
            fn is_cancelled(&self,_:&RequestKey)->Result<bool>{unreachable!()}
            fn checks(self:Arc<Self>,rows:Vec<(RequestKey,Option<String>)>)
                ->std::pin::Pin<Box<dyn Future<Output=Result<Vec<bool>>>+Send>> {
                Box::pin(async move {
                    if rows[0].0.session_id()=="held" {
                        let wait=self.wait.lock().unwrap().take().unwrap();
                        self.entered.lock().unwrap().take().unwrap().resolve(());
                        wait.await;
                        self.finished.lock().unwrap().take().unwrap().resolve(());
                    }
                    Ok(vec![false;rows.len()])
                })
            }
        }
        let (release,wait)=promise();let (entered,started)=promise();let (finished,done)=promise();
        let active=ActiveCancelInterfaces::new("worker",Some(Arc::new(Held {
            wait:Mutex::new(Some(wait)),entered:Mutex::new(Some(entered)),finished:Mutex::new(Some(finished))})));
        let request=RequestKey::new("held","g").unwrap();
        let mut pending=Box::pin(active.enter_async(&request,"run",true,CancelInterfaceMember::default(),false));
        assert!(pending.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
        started.blocking_wait().unwrap();drop(pending);
        assert_eq!(active.member_count(),0);assert!(!done.is_ready());
        let other=active.clone();
        let reply=omni_native_runtime::io::submit(async move {
            let request=RequestKey::new("independent","g").unwrap();
            let admission=omni_native_runtime::io::timeout(std::time::Duration::from_secs(2),
                other.enter_async(&request,"run",true,CancelInterfaceMember::default(),false)).await.unwrap().unwrap();
            assert!(!admission.cancelled);other.leave(&request,"run",admission.token);
        }).unwrap();
        reply.blocking_wait().unwrap();
        assert!(!done.is_ready());drop(active);release.resolve(());done.blocking_wait().unwrap();
    }
    #[test]
    fn unpublished_members_wait_for_receipts_even_with_negative_cache() {
        struct Registry(AtomicUsize);
        impl CancelEndpointRegistry for Registry {
            fn validate_async(&self)->Result<()> {Ok(())}
            fn register(&self,_:&RequestKey,_:&str)->Result<bool>{unreachable!()}
            fn is_cancelled(&self,_:&RequestKey)->Result<bool>{unreachable!()}
            fn checks(self:Arc<Self>,rows:Vec<(RequestKey,Option<String>)>)
                ->std::pin::Pin<Box<dyn Future<Output=Result<Vec<bool>>>+Send>> {
                Box::pin(async move {
                    assert!(rows.iter().all(|(_,i)|i.as_deref()==Some("run")));
                    self.0.fetch_add(rows.len(),Ordering::SeqCst);
                    Ok(vec![false;rows.len()])
                })
            }
        }
        let registry=Arc::new(Registry(AtomicUsize::new(0)));
        let active=ActiveCancelInterfaces::new("worker",Some(registry.clone()));
        let request=request();
        let started=active.probe.lock().unwrap().now();
        active.probe.lock().unwrap().observe_started(request.clone(),false,started);
        let a=active.enter_local(&request,"run",true,CancelInterfaceMember::default(),false).unwrap();
        // A second member must publish/await a receipt even though it isn't first.
        let b=omni_native_runtime::task::block_on(active.enter_async(&request,"run",true,CancelInterfaceMember::default(),false)).unwrap();
        assert!(!b.first && !b.cancelled);
        assert_eq!(registry.0.load(Ordering::SeqCst),1);
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert_eq!(active.try_probe_local(&request),Some(false));
        active.mark_cancelled(&request);
        assert_eq!(active.try_probe_local(&request),Some(true));
        active.leave(&request,"run",a.token);active.leave(&request,"run",b.token);
        assert!(active.state.lock().unwrap().published.is_empty());
    }
    #[test]
    fn stale_publication_receipt_cannot_cover_replacement_membership() {
        let active=ActiveCancelInterfaces::new("worker",Some(registry(false)));
        let request=request();
        let a=active.enter_local(&request,"run",true,CancelInterfaceMember::default(),false).unwrap();
        active.leave(&request,"run",a.token);
        let b=active.enter_local(&request,"run",true,CancelInterfaceMember::default(),false).unwrap();
        active.mark_published(&request,"run",a.token);
        assert!(active.needs_publication(&request,"run",b.token));
        assert!(active.state.lock().unwrap().published.is_empty());
        active.leave(&request,"run",b.token);
    }
    #[test]
    fn pending_control_rejects_reuse_until_its_physical_owner_completes() {
        let active = ActiveCancelInterfaces::new("entry", None);
        let request = RequestKey::new("same", "stable").unwrap();
        let (owner, _) = active.begin_control(&request).unwrap();
        assert!(
            matches!(active.begin_control(&request), Err(Error::Protocol(message))
            if message.contains("duplicate active RequestKey"))
        );
        assert_eq!(active.control_count(), 1);
        active.complete_control(&request, owner);
        assert_eq!(active.control_count(), 0);
        let (successor, _) = active.begin_control(&request).unwrap();
        assert_ne!(successor, owner);
        // A late callback for the former owner cannot retire its successor.
        active.complete_control(&request, owner);
        assert_eq!(active.control_count(), 1);
        active.complete_control(&request, successor);
        assert_eq!(active.control_count(), 0);
    }
    #[test]
    fn control_generation_cannot_rebind_or_cancel_a_replacement() {
        let active=ActiveCancelInterfaces::new("entry",None);let request=request();
        let (first,old_token)=active.begin_control(&request).unwrap();
        assert!(active.control_generation(&request,first).is_none());
        assert!(active.bind_control_generation(&request,first+1,"boot").is_err());
        let generation=active.bind_control_generation(&request,first,"boot").unwrap();
        assert_eq!(active.bind_control_generation(&request,first,"boot").unwrap(),generation);
        assert!(active.bind_control_generation(&request,first,"other-boot").is_err());
        let old=active.owner_token(&request,&generation).unwrap();
        active.complete_control(&request,first);
        let (second,new_token)=active.begin_control(&request).unwrap();
        let replacement=active.bind_control_generation(&request,second,"boot").unwrap();
        assert_ne!(generation,replacement);assert!(active.owner_token(&request,&generation).is_none());
        old.cancel();assert!(old_token.is_cancelled());assert!(!new_token.is_cancelled());
        let mut waits=active.wait_controls(request.session_id(),Some(request.gc_id()));
        assert_eq!(waits.len(),1);assert!(!waits[0].is_ready());
        active.complete_control(&request,first);assert!(!waits[0].is_ready());
        active.complete_control(&request,second);assert!(waits.pop().unwrap().is_ready());
        assert!(active.control_generation(&request,first).is_none());
    }
    struct Registry {
        registrations: AtomicUsize,
        probes: AtomicUsize,
        cancelled: AtomicBool,
        fail: bool,
    }
    impl CancelEndpointRegistry for Registry {
        fn register(&self, _: &RequestKey, _: &str) -> Result<bool> {
            self.registrations.fetch_add(1, Ordering::Relaxed);
            if self.fail {
                Err(Error::Runtime("redis failed".into()))
            } else {
                Ok(self.cancelled.load(Ordering::Acquire))
            }
        }
        fn is_cancelled(&self, _: &RequestKey) -> Result<bool> {
            self.probes.fetch_add(1, Ordering::Relaxed);
            if self.fail {
                Err(Error::Runtime("redis failed".into()))
            } else {
                Ok(self.cancelled.load(Ordering::Acquire))
            }
        }
    }
    fn request() -> RequestKey {
        RequestKey::new("session", "gc").unwrap()
    }
    fn member(node: &str, activation: &str, dp: Option<i64>) -> CancelInterfaceMember {
        CancelInterfaceMember {
            node_key: node.into(),
            activation_id: activation.into(),
            dp_idx: dp,
        }
    }
    fn registry(fail: bool) -> Arc<Registry> {
        Arc::new(Registry {
            registrations: AtomicUsize::new(0),
            probes: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            fail,
        })
    }
    fn context() -> InterfaceCancelContext {
        InterfaceCancelContext {release_session:false,
            request: request(),
            cancel_id: "cancel".into(),
            reason: "stop".into(),
            role: "other".into(),
            interface_name: "run".into(),
            node_keys: vec!["ignored".into()],
            activation_ids: Vec::new(),
            dp_indices: Vec::new(),
        }
    }
    #[test]
    fn first_member_publishes_once_and_aggregates_active_members_in_order() {
        let registry = registry(false);
        let active = ActiveCancelInterfaces::new("worker", Some(registry.clone()));
        let a = active
            .enter(&request(), "run", true, member("one", "a", Some(0)), false)
            .unwrap();
        let b = active
            .enter(&request(), "run", true, member("two", "a", Some(2)), false)
            .unwrap();
        let c = active
            .enter(&request(), "run", true, member("one", "c", Some(0)), false)
            .unwrap();
        assert!(a.first && !b.first && !c.first);
        assert_eq!(registry.registrations.load(Ordering::Relaxed), 1);
        assert_eq!(registry.probes.load(Ordering::Relaxed), 0);
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert!(!active.probe(&request()).unwrap());
        assert_eq!(registry.probes.load(Ordering::Relaxed), 0);
        let snapshot = active.context(&context());
        assert_eq!(snapshot.role, "worker");
        assert_eq!(snapshot.node_keys, ["one", "two"]);
        assert_eq!(snapshot.activation_ids, ["a", "c"]);
        assert_eq!(snapshot.dp_indices, [0, 2]);
        let done_a = active.wait_done(&request(), "run");
        let done_b = active.wait_done(&request(), "run");
        active.leave(&request(), "run", b.token);
        active.leave(&request(), "run", a.token);
        assert!(!done_a.is_ready() && !done_b.is_ready());
        active.leave(&request(), "run", c.token);
        assert_eq!(done_a.blocking_wait(), Some(()));
        assert_eq!(done_b.blocking_wait(), Some(()));
        assert_eq!(active.active_count(), 0);
        assert_eq!(active.member_count(), 0);
        let new = active
            .enter(&request(), "run", true, member("one", "new", None), false)
            .unwrap();
        assert!(new.first);
        assert_eq!(registry.registrations.load(Ordering::Relaxed), 2);
    }
    #[test]
    fn registration_failure_is_permissive_but_explicit_probe_failure_propagates() {
        let active = ActiveCancelInterfaces::new("worker", Some(registry(true)));
        let admission = active
            .enter(&request(), "run", true, member("", "", None), false)
            .unwrap();
        assert!(!admission.cancelled);
        assert!(admission.control_error.unwrap().contains("redis failed"));
        assert!(active.probe(&request()).is_err());
        active.leave(&request(), "run", admission.token);
    }
    #[test]
    fn tombstone_and_local_fence_preempt_without_a_business_hook_window() {
        let registry = registry(false);
        registry.cancelled.store(true, Ordering::Release);
        let active = ActiveCancelInterfaces::new("worker", Some(registry.clone()));
        let fenced = active
            .enter(&request(), "run", true, member("n", "a", None), true)
            .unwrap();
        assert!(fenced.cancelled && fenced.token.is_none());
        assert_eq!(registry.registrations.load(Ordering::Relaxed), 0);
        let cancelled = active
            .enter(&request(), "run", true, member("n", "a", None), false)
            .unwrap();
        assert!(cancelled.cancelled);
        active.leave(&request(), "run", cancelled.token);
        assert_eq!(active.active_count(), 0);
        let no_hook = active
            .enter(&request(), "run", false, member("n", "a", None), false)
            .unwrap();
        assert!(no_hook.cancelled && no_hook.token.is_none());
        let without_registry = ActiveCancelInterfaces::new("worker", None);
        without_registry.mark_cancelled(&request());
        let marked = without_registry
            .enter(&request(), "run", true, member("n", "a", None), false)
            .unwrap();
        assert!(marked.cancelled && marked.token.is_none());
        assert_eq!(without_registry.member_count(), 0);
    }
    fn key() -> HookKey {
        HookKey {
            cancel_id: "cancel".into(),
            request: request(),
            interface_name: "run".into(),
        }
    }
    fn success() -> HookResult {
        HookResult {
            outcome: HookOutcome::Succeeded,
            detail: String::new(),
        }
    }
    #[test]
    fn hook_flights_settle_every_loop_neutral_waiter_and_retry_abandoned_owner() {
        let flights = CancelHookFlights::default();
        let owner = flights.begin(key(), true);
        let waiter = flights.begin(key(), true);
        assert!(owner.owner && !waiter.owner);
        assert_eq!(flights.running_count(), 1);
        assert!(flights.finish(&key(), success()));
        assert_eq!(owner.result.blocking_wait(), Some(success()));
        assert_eq!(waiter.result.blocking_wait(), Some(success()));
        let cached = flights.begin(key(), true);
        assert!(!cached.owner);
        assert_eq!(cached.result.blocking_wait(), Some(success()));
        let mut other = key();
        other.cancel_id = "other".into();
        let owner = flights.begin(other.clone(), true);
        let waiter = flights.begin(other.clone(), true);
        assert!(flights.abandon(&other));
        assert_eq!(
            owner.result.blocking_wait().unwrap().outcome,
            HookOutcome::Failed
        );
        assert_eq!(
            waiter.result.blocking_wait().unwrap().outcome,
            HookOutcome::Failed
        );
        assert!(flights.begin(other, true).owner);
    }
    struct ReentrantWake {
        flights: CancelHookFlights,
        count: AtomicUsize,
    }
    impl Wake for ReentrantWake {
        fn wake(self: Arc<Self>) {
            self.flights.running_count();
            self.count.fetch_add(1, Ordering::Relaxed);
        }
    }
    #[test]
    fn flight_wakers_can_reenter_coordinator_and_dropped_waiters_do_not_cancel_hook() {
        let flights = CancelHookFlights::default();
        let owner = flights.begin(key(), true);
        let mut waiting = Box::pin(flights.begin(key(), true).result);
        let wake = Arc::new(ReentrantWake {
            flights: flights.clone(),
            count: AtomicUsize::new(0),
        });
        let waker = Waker::from(wake.clone());
        assert!(matches!(
            waiting.as_mut().poll(&mut Context::from_waker(&waker)),
            Poll::Pending
        ));
        drop(owner.result);
        assert!(flights.finish(&key(), success()));
        assert_eq!(wake.count.load(Ordering::Relaxed), 1);
        assert_eq!(
            waiting.as_mut().poll(&mut Context::from_waker(&waker)),
            Poll::Ready(Some(success()))
        );
    }
    #[test]
    fn cancelled_enter_and_enter_async_release_membership_without_stranding_wait_done() {
        let reg = registry(false);
        reg.cancelled.store(true, Ordering::Release);
        let active = ActiveCancelInterfaces::new("worker", Some(reg));
        let sync_adm = active
            .enter(&request(), "run", true, member("n", "a", None), false)
            .unwrap();
        assert!(sync_adm.cancelled && sync_adm.token.is_none());
        assert_eq!(active.active_count(), 0);
        assert!(active.wait_done(&request(), "run").blocking_wait().is_some());

        let batch_reg = Arc::new(BatchRegistry {
            calls: AtomicUsize::new(0),
            fail: AtomicBool::new(false),
            hold: Mutex::new(None),
        });
        let active_async = ActiveCancelInterfaces::new("worker", Some(batch_reg));
        let req = RequestKey::new("s", "cancelled").unwrap();
        let async_adm = omni_native_runtime::task::block_on(active_async.enter_async(
            &req,
            "run",
            true,
            CancelInterfaceMember::default(),
            false,
        ))
        .unwrap();
        assert!(async_adm.cancelled && async_adm.token.is_none());
        assert_eq!(active_async.active_count(), 0);
        assert!(active_async.wait_done(&req, "run").blocking_wait().is_some());
    }
}
