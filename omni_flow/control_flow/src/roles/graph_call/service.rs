//! Role admission and allocation generation ownership, independent of Python.
use crate::graph::CompiledGraph;
use crate::protocol::ids::RequestKey;
use crate::support::promise::{promise, Promise, Resolver};
use crate::support::request_limit::{RequestCountLease, RequestCountLimiter};
use crate::{Error, Result};
use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{Number, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex, Weak,
};
use std::time::{Duration, Instant};
#[path = "admission_probe.rs"]
pub mod admission_probe;

const BACKPRESSURE_WAITER_TTL: Duration =
    Duration::from_millis(crate::hyperparams::roles::BACKPRESSURE_WAITER_TTL_MS);
const BACKPRESSURE_WAITER_MAX_ENTRIES: usize =
    crate::hyperparams::roles::BACKPRESSURE_WAITER_MAX_ENTRIES;

/// Resolve the shared capacity retry DTO without an embedding-side policy.
pub fn backpressure_values(config: &Value, global: &Value, environment: &Value) -> Result<Value> {
    let mut result = serde_json::Map::new();
    for (name, default) in [
        ("poll_interval_ms", crate::hyperparams::roles::BACKPRESSURE_POLL_INTERVAL_MS),
        ("warn_after_ms", crate::hyperparams::roles::BACKPRESSURE_WARN_AFTER_MS),
        ("warn_interval_ms", crate::hyperparams::roles::BACKPRESSURE_WARN_INTERVAL_MS),
    ] {
        let mut value = Value::from(default);
        if let Some(raw) = environment.get(name) {
            // Environment text is converted before config.update in Python.
            // Finiteness is checked after all higher-priority overrides.
            let number = match raw {
                Value::Number(number) => number.as_f64(),
                Value::String(number) => number.parse::<f64>().ok(),
                _ => None,
            }
            .ok_or_else(|| {
                Error::Protocol(format!("backpressure.{name} must be finite and positive"))
            })?;
            value = Number::from_f64(number)
                .map(Value::Number)
                .unwrap_or(Value::Null);
        }
        for layer in [global, config] {
            if let Some(raw) = layer.get("backpressure").and_then(|value| value.get(name)) {
                value = raw.clone();
            }
        }
        let value = value
            .as_f64()
            .filter(|number| number.is_finite() && *number > 0.0)
            .ok_or_else(|| {
                Error::Protocol(format!("backpressure.{name} must be finite and positive"))
            })?;
        result.insert(name.into(), Value::from(value));
    }
    for layer in [global.get("backpressure"), config.get("backpressure")]
        .into_iter()
        .flatten()
    {
        if let Some(fields) = layer.as_object() {
            if let Some(name) = fields.keys().find(|name| !result.contains_key(*name)) {
                return Err(Error::Protocol(format!(
                    "unknown backpressure field {name}"
                )));
            }
        } else if !(layer.is_null()
            || layer == &Value::Bool(false)
            || layer.as_str().is_some_and(str::is_empty)
            || layer.as_array().is_some_and(Vec::is_empty)
            || layer.as_f64() == Some(0.0))
        {
            return Err(Error::Protocol("backpressure must be a mapping".into()));
        }
    }
    Ok(Value::Object(result))
}

#[derive(Clone, Debug, Serialize)]
pub struct ForwardBinding {
    pub node_key: String,
    pub interface_name: String,
    pub adapter: String,
    pub max_batch_size: Number,
    pub max_wait_ms: f64,
    pub max_concurrent_batches: usize,
}
/// Resolve graph-call names from injected native plans in their declared order.
pub fn plan_name_to_gid(plans: &IndexMap<String, CompiledGraph>) -> IndexMap<String, String> {
    let mut names = IndexMap::new();
    for (gid, plan) in plans {
        for node in plan.graph_call_nodes.keys() {
            names.insert(
                node.rsplit('.').next().unwrap_or(node).to_owned(),
                gid.clone(),
            );
        }
    }
    names
}
fn batch_integer(value: Option<&Value>, default: usize) -> Result<usize> {
    let Some(value) = value else {
        return Ok(default);
    };
    let number = match value {
        Value::Bool(value) => usize::from(*value),
        Value::Number(value) => value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .or_else(|| {
                value
                    .as_f64()
                    .filter(|value| {
                        value.is_finite() && *value >= 0.0 && *value < usize::MAX as f64
                    })
                    .map(|value| value as usize)
            })
            .ok_or_else(|| Error::Runtime("invalid batching integer setting".into()))?,
        Value::String(value) => value
            .trim()
            .parse()
            .map_err(|_| Error::Runtime("invalid batching integer setting".into()))?,
        _ => return Err(Error::Runtime("invalid batching integer setting".into())),
    };
    Ok(number)
}
fn batch_size_integer(value: Option<&Value>) -> Result<Number> {
    let integer = match value {
        None => "32".into(),
        Some(Value::Bool(value)) => usize::from(*value).to_string(),
        Some(Value::String(value)) => value.trim().to_owned(),
        Some(Value::Number(value)) => {
            let raw = value.to_string();
            if raw.parse::<num_bigint::BigInt>().is_ok() {
                raw
            } else {
                let number = value
                    .as_f64()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| Error::Runtime("invalid batching integer setting".into()))?;
                format!("{:.0}", number.trunc())
            }
        }
        _ => return Err(Error::Runtime("invalid batching integer setting".into())),
    };
    let integer = integer
        .parse::<num_bigint::BigInt>()
        .map_err(|_| Error::Runtime("invalid batching integer setting".into()))?;
    integer
        .to_string()
        .parse()
        .map_err(|_| Error::Runtime("invalid batching integer setting".into()))
}
/// Resolve the interface adapter and settings once from the native plans.
pub fn forward_bindings(
    role: &str,
    plans: &IndexMap<String, CompiledGraph>,
    config: &Value,
) -> Result<Vec<ForwardBinding>> {
    forward_bindings_refs(role, plans.values(), config)
}
/// Reuse immutable native graph storage without serializing or cloning plans.
pub fn forward_bindings_refs<'a>(
    role: &str,
    plans: impl IntoIterator<Item = &'a CompiledGraph>,
    config: &Value,
) -> Result<Vec<ForwardBinding>> {
    let mut bindings = IndexMap::new();
    for plan in plans {
        for (node_key, node) in &plan.interface_nodes {
            if (role != "*" && node.role != role) || bindings.contains_key(node_key) {
                continue;
            }
            let adapter = match plan.batching_strategy(node_key) {
                "DynamicBatching" => "dynamic",
                "ContinueBatching" => "continue",
                _ => "plain",
            };
            let mut binding = if adapter == "dynamic" {
                batch_settings(&node.interface_name, config)?
            } else {
                ForwardBinding {
                    node_key: String::new(),
                    interface_name: node.interface_name.clone(),
                    adapter: adapter.into(),
                    max_batch_size: 32.into(),
                    max_wait_ms: 20.0,
                    max_concurrent_batches: 1,
                }
            };
            binding.node_key = node_key.clone();
            bindings.insert(node_key.clone(), binding);
        }
    }
    Ok(bindings.into_values().collect())
}

#[derive(Clone, Debug, Serialize)]
pub struct BatchResourceContext {
    pub batch_rid: String,
    pub member_requests: Vec<RequestKey>,
}
pub fn batch_settings(interface: &str, config: &Value) -> Result<ForwardBinding> {
    let settings = config
        .get("dynamic_batching")
        .and_then(|value| value.get(interface));
    let max_wait_ms = match settings.and_then(|value| value.get("max_wait_ms")) {
        None => 20.0,
        Some(Value::Number(value)) => value
            .as_f64()
            .ok_or_else(|| Error::Runtime("invalid max_wait_ms".into()))?,
        Some(Value::String(value)) => value
            .trim()
            .parse()
            .map_err(|_| Error::Runtime("invalid max_wait_ms".into()))?,
        Some(Value::Bool(value)) => {
            if *value {
                1.0
            } else {
                0.0
            }
        }
        _ => return Err(Error::Runtime("invalid max_wait_ms".into())),
    };
    Ok(ForwardBinding {
        node_key: String::new(),
        interface_name: interface.into(),
        adapter: "dynamic".into(),
        max_batch_size: batch_size_integer(settings.and_then(|value| value.get("max_batch_size")))?,
        max_wait_ms,
        max_concurrent_batches: batch_integer(
            settings.and_then(|value| {
                value
                    .get("max_concurrent_batches")
                    .or_else(|| value.get("max_inflight_batches"))
            }),
            1,
        )?,
    })
}
pub fn batch_resource_context(
    interface: &str,
    members: &IndexMap<String, RequestKey>,
) -> Result<BatchResourceContext> {
    let Some(first) = members.first().map(|(key, _)| key) else {
        return Err(Error::Runtime(format!(
            "dynamic batch {interface} has no request owners"
        )));
    };
    let mut unique = std::collections::HashSet::new();
    let member_requests = members
        .values()
        .filter(|request| unique.insert((*request).clone()))
        .cloned()
        .collect();
    Ok(BatchResourceContext {
        batch_rid: format!("batch::{interface}::{first}::{}", members.len()),
        member_requests,
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct MediaOptions {
    pub enabled: bool,
    pub root: Value,
    pub capacity_bytes: String,
    pub fetch_host: String,
    pub fetch_port: usize,
}
use crate::support::value::python_truthy as truthy;
pub fn media_options(config: &Value) -> Result<MediaOptions> {
    let raw = config.get("attachments").filter(|value| truthy(value));
    if raw.is_some_and(|value| !value.is_object()) {
        return Err(Error::Protocol(
            "role attachments config must be a mapping".into(),
        ));
    }
    let get = |key: &str| raw.and_then(|value| value.get(key));
    let capacity = match get("capacity_gb") {
        None => 2.0,
        Some(Value::Bool(value)) => {
            if *value {
                1.0
            } else {
                0.0
            }
        }
        Some(Value::Number(value)) => value
            .as_f64()
            .ok_or_else(|| Error::Protocol("invalid media capacity_gb".into()))?,
        Some(Value::String(value)) => value
            .trim()
            .parse()
            .map_err(|_| Error::Protocol("invalid media capacity_gb".into()))?,
        _ => return Err(Error::Protocol("invalid media capacity_gb".into())),
    } * 1024.0f64.powi(3);
    if !capacity.is_finite() {
        return Err(Error::Protocol("invalid media capacity_gb".into()));
    }
    let fetch_host = match get("fetch_host") {
        None => "0.0.0.0".into(),
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) => "None".into(),
        Some(Value::Bool(value)) => if *value { "True" } else { "False" }.into(),
        Some(value) => value.to_string(),
    };
    Ok(MediaOptions {
        enabled: get("enabled").is_some_and(truthy),
        root: get("root").cloned().unwrap_or(Value::Null),
        capacity_bytes: format!("{:.0}", capacity.trunc()),
        fetch_host,
        fetch_port: batch_integer(get("fetch_port"), 0)?,
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct AdmissionGrant {
    pub request: RequestKey,
    pub graph_id: String,
    pub generation: u64,
}
struct Record {
    routed_dps: std::collections::BTreeSet<i64>,
    grant: AdmissionGrant,
    session: Option<Arc<RequestCountLease>>,
    running: Option<Arc<RequestCountLease>>,
    waiting: Option<Resolver<Result<AdmissionGrant>>>,
    inbound_refs: usize,
    context_committed: bool,
    data_admitted: bool,
    hook_admitted: bool,
    probe: Option<Arc<admission_probe::ProbeControl>>,
}
struct State {
    status: String,
    role_status: String,
    accepting: bool,
    generation: u64,
    records: HashMap<RequestKey, Record>,
    queue: VecDeque<RequestKey>,
    backpressure_waiters: HashMap<RequestKey, Instant>,
}
struct CapacityWake {
    state: Weak<Mutex<State>>,
    running: RequestCountLimiter,
    pending: AtomicBool,
    queued: AtomicBool,
    changes: AtomicU64,
}
impl CapacityWake {
    fn notify(self: &Arc<Self>) {
        self.changes.fetch_add(1, Ordering::AcqRel);
        self.schedule();
    }
    fn schedule(self: &Arc<Self>) {
        if !self.pending.load(Ordering::Acquire) || self.queued.swap(true, Ordering::AcqRel) {
            return;
        }
        let wake = self.clone();
        crate::support::task::Task::spawn_background(async move {
            let observed = wake.changes.load(Ordering::Acquire);
            if let Some(state) = wake.state.upgrade() {
                let resolved = {
                    let mut state = state.lock().unwrap();
                    let resolved = RoleAdmission::pump_limiter(&wake.running, &mut state);
                    wake.pending
                        .store(!state.queue.is_empty(), Ordering::Release);
                    resolved
                };
                for (waiting, grant) in resolved {
                    waiting.resolve(Ok(grant));
                }
            }
            wake.queued.store(false, Ordering::Release);
            // A release racing the last failed acquisition cannot lose its
            // notification merely because this pump was already queued.
            if wake.changes.load(Ordering::Acquire) != observed {
                wake.schedule();
            }
        });
    }
}
#[derive(Clone)]
pub struct RoleAdmission {
    state: Arc<Mutex<State>>,
    session_limiter: RequestCountLimiter,
    running_limiter: RequestCountLimiter,
    capacity_wake: Arc<CapacityWake>,
    waiting_downstream: Arc<std::sync::atomic::AtomicUsize>,
}

pub struct DownstreamWaitGuard {
    counter: Arc<std::sync::atomic::AtomicUsize>,
}
impl DownstreamWaitGuard {
    #[inline]
    pub fn enter(counter: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter }
    }
}
impl Drop for DownstreamWaitGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}
pub struct InboundAdmission {
    routed_dp: Option<i64>,
    admission: RoleAdmission,
    request: RequestKey,
    generation: u64,
    active: bool,
}
impl InboundAdmission {
    pub fn bind_dp(&mut self, dp: i64) -> Result<()> {
        if dp < 0 { return Err(Error::Protocol("negative routed DP".into())); }
        self.routed_dp = Some(dp);
        Ok(())
    }
    pub fn commit(&mut self) {
        if self.active {
            if let Some(dp) = self.routed_dp {
                let mut state = self.admission.state.lock().unwrap();
                if let Some(record) = state.records.get_mut(&self.request)
                    .filter(|record| record.grant.generation == self.generation) {
                    record.routed_dps.insert(dp);
                }
            }
            self.admission
                .finish_inbound(&self.request, self.generation, true);
            self.active = false;
        }
    }
    pub fn grant(&self) -> Option<AdmissionGrant> {
        self.admission
            .state
            .lock()
            .unwrap()
            .records
            .get(&self.request)
            .filter(|record| record.grant.generation == self.generation)
            .map(|record| record.grant.clone())
    }
}
impl crate::transport::registry::AdmissionPermit for InboundAdmission {
    fn bind_dp(&mut self, dp:i64)->Result<()> { InboundAdmission::bind_dp(self,dp) }
    fn commit(&mut self) {
        InboundAdmission::commit(self);
    }
}
impl Drop for InboundAdmission {
    fn drop(&mut self) {
        if self.active {
            self.admission
                .finish_inbound(&self.request, self.generation, false);
        }
    }
}
impl RoleAdmission {
    pub fn new(running_limit: i64, session_limit: i64, test_mode: bool) -> Self {
        let state = Arc::new(Mutex::new(State {
            status: if test_mode { "healthy" } else { "initializing" }.into(),
            role_status: "initializing".into(),
            accepting: test_mode,
            generation: 0,
            records: HashMap::new(),
            queue: VecDeque::new(),
            backpressure_waiters: HashMap::new(),
        }));
        let running_limiter = RequestCountLimiter::new(running_limit, false);
        let capacity_wake = Arc::new(CapacityWake {
            state: Arc::downgrade(&state),
            running: running_limiter.clone(),
            pending: AtomicBool::new(false),
            queued: AtomicBool::new(false),
            changes: AtomicU64::new(0),
        });
        let weak = Arc::downgrade(&capacity_wake);
        running_limiter.on_capacity_change(Arc::new(move || {
            if let Some(wake) = weak.upgrade() {
                wake.notify();
            }
        }));
        Self {
            state,
            session_limiter: RequestCountLimiter::new(session_limit, true),
            running_limiter,
            capacity_wake,
            waiting_downstream: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
    pub fn open(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if !matches!(state.status.as_str(), "initializing" | "healthy") {
            return Err(Error::Runtime("role cannot restart after shutdown".into()));
        }
        state.accepting = true;
        state.status = "healthy".into();
        state.role_status = "ready".into();
        Ok(())
    }
    pub fn try_admit(&self, request: &RequestKey, graph_id: &str) -> Result<AdmissionGrant> {
        self.try_admit_owned(request, graph_id)
            .map(|(grant, _)| grant)
    }
    pub fn try_admit_owned(
        &self,
        request: &RequestKey,
        graph_id: &str,
    ) -> Result<(AdmissionGrant, bool)> {
        let mut state = self.state.lock().unwrap();
        self.try_admit_locked(&mut state, request, graph_id)
    }
    /// CONTROL bootstrap retains the resource owner without consuming DATA
    /// admission. A later DATA envelope acquires both real capacity leases.
    pub fn retain_context(&self, request: &RequestKey, graph_id: &str) -> Result<AdmissionGrant> {
        let mut state = self.state.lock().unwrap();
        if let Some(record) = state.records.get(request) {
            if record.grant.graph_id != graph_id {
                return Err(Error::Protocol(
                    "request graph identity changed during admission".into(),
                ));
            }
            return Ok(record.grant.clone());
        }
        if !state.accepting {
            return Err(Error::ResourceBusy("role is not accepting new work".into()));
        }
        state.generation += 1;
        let grant = AdmissionGrant {
            request: request.clone(),
            graph_id: graph_id.into(),
            generation: state.generation,
        };
        state.records.insert(
            request.clone(),
            Record {
                routed_dps: Default::default(),
                grant: grant.clone(),
                session: None,
                running: None,
                waiting: None,
                inbound_refs: 0,
                context_committed: false,
                data_admitted: false,
                hook_admitted: false,
                probe: None,
            },
        );
        Ok(grant)
    }
    fn try_admit_locked(
        &self,
        state: &mut State,
        request: &RequestKey,
        graph_id: &str,
    ) -> Result<(AdmissionGrant, bool)> {
        if let Some(record) = state.records.get_mut(request) {
            if record.grant.graph_id != graph_id {
                return Err(Error::Protocol(
                    "request graph identity changed during admission".into(),
                ));
            }
            if record.probe.is_some() {
                return Err(Error::ResourceBusy(
                    "request is waiting for running capacity".into(),
                ));
            }
            if record.hook_admitted {
                return Ok((record.grant.clone(), false));
            }
            if record.running.is_none() && record.waiting.is_none() {
                let session = if record.session.is_none() {
                    Some(self.session_limiter.try_acquire(request).ok_or_else(|| {
                        Error::ResourceBusy("session request count limit reached".into())
                    })?)
                } else {
                    None
                };
                record.running = self.running_limiter.try_acquire(request);
                if record.running.is_some() {
                    if let Some(session) = session {
                        record.session = Some(session);
                    }
                } else if let Some(session) = session {
                    session.release();
                }
            }
            let admitted_grant = record.running.as_ref().map(|_| record.grant.clone());
            return if let Some(grant) = admitted_grant {
                if !state.backpressure_waiters.is_empty() {
                    state.backpressure_waiters.remove(request);
                }
                Ok((grant, false))
            } else {
                Self::record_backpressure_waiter_locked(state, request);
                Err(Error::ResourceBusy(
                    "request is waiting for running capacity".into(),
                ))
            };
        }
        if !state.accepting {
            return Err(Error::ResourceBusy("role is not accepting new work".into()));
        }
        let session = self
            .session_limiter
            .try_acquire(request)
            .ok_or_else(|| Error::ResourceBusy("session request count limit reached".into()))?;
        let Some(running) = self.running_limiter.try_acquire(request) else {
            session.release();
            Self::record_backpressure_waiter_locked(state, request);
            return Err(Error::ResourceBusy(
                "running request capacity reached".into(),
            ));
        };
        if !state.backpressure_waiters.is_empty() {
            state.backpressure_waiters.remove(request);
        }
        state.generation += 1;
        let grant = AdmissionGrant {
            request: request.clone(),
            graph_id: graph_id.into(),
            generation: state.generation,
        };
        state.records.insert(
            request.clone(),
            Record {
                routed_dps: Default::default(),
                grant: grant.clone(),
                session: Some(session),
                running: Some(running),
                waiting: None,
                inbound_refs: 0,
                context_committed: false,
                data_admitted: false,
                hook_admitted: false,
                probe: None,
            },
        );
        Ok((grant, true))
    }
    /// CONTROL bootstrap alone is not DATA admission. Once DATA has committed,
    /// retain continuation eligibility across idle activation gaps until the
    /// original request owner retires, even when its running lease is released.
    pub fn has_admitted_data(&self,request:&RequestKey)->bool {
        self.state.lock().unwrap().records.get(request).is_some_and(|record|
            record.data_admitted || record.running.is_some() || record.hook_admitted)
    }
    fn record_backpressure_waiter_locked(state: &mut State, request: &RequestKey) {
        let now = Instant::now();
        if let Some(seen) = state.backpressure_waiters.get_mut(request) {
            *seen = now;
            return;
        }
        if state.backpressure_waiters.len() < BACKPRESSURE_WAITER_MAX_ENTRIES {
            state
                .backpressure_waiters
                .insert(request.clone(), now);
        }
    }
    pub async fn check_data_pressure<F>(&self,request:&RequestKey,probe:impl FnOnce()->F)->Result<()>
    where F:std::future::Future<Output=Result<()>> {
        if self.has_admitted_data(request) {return Ok(());}
        match probe().await {
            Err(Error::ResourceBusy(_)) if self.has_admitted_data(request)=>Ok(()),
            Err(Error::ResourceBusy(reason)) => {
                let mut state = self.state.lock().unwrap();
                Self::record_backpressure_waiter_locked(&mut state, request);
                Err(Error::ResourceBusy(reason))
            }
            result=>result,
        }
    }
    pub fn begin_inbound(&self, request: &RequestKey, graph_id: &str) -> Result<InboundAdmission> {
        let mut state = self.state.lock().unwrap();
        let (grant, _) = self.try_admit_locked(&mut state, request, graph_id)?;
        state.records.get_mut(request).unwrap().inbound_refs += 1;
        Ok(InboundAdmission {
            routed_dp: None,
            admission: self.clone(),
            request: request.clone(),
            generation: grant.generation,
            active: true,
        })
    }
    /// Adopt the actual SDK hook's lease; acquiring another slot here would
    /// bypass explicit admission policy and would lose its physical owner.
    pub fn begin_inbound_with_lease(
        &self,
        request: &RequestKey,
        graph_id: &str,
        running: Arc<RequestCountLease>,
    ) -> Result<InboundAdmission> {
        if running.request_key != *request
            || !self.running_limiter.owns(&running)
            || running.is_released()
        {
            return Err(Error::Protocol(
                "running lease does not belong to this role request".into(),
            ));
        }
        self.adopt_inbound_hook(request, graph_id, Some(running))
    }
    /// The historical SDK ignored the hook's return value. Resolve only the
    /// actual limiter owner for this request, and never acquire a running slot
    /// on behalf of an explicit hook that chose not to acquire one.
    pub fn begin_inbound_after_hook(
        &self,
        request: &RequestKey,
        graph_id: &str,
    ) -> Result<InboundAdmission> {
        self.adopt_inbound_hook(
            request,
            graph_id,
            self.running_limiter.current_lease(request),
        )
    }
    fn adopt_inbound_hook(
        &self,
        request: &RequestKey,
        graph_id: &str,
        running: Option<Arc<RequestCountLease>>,
    ) -> Result<InboundAdmission> {
        let outcome = (|| {
            let mut state = self.state.lock().unwrap();
            if let Some(record) = state.records.get_mut(request) {
                if record.grant.graph_id != graph_id {
                    return Err(Error::Protocol(
                        "request graph identity changed during admission".into(),
                    ));
                }
                if record.waiting.is_some() || record.probe.is_some() {
                    return Err(Error::ResourceBusy(
                        "request is waiting for running capacity".into(),
                    ));
                }
                if record.session.is_none() {
                    record.session =
                        Some(self.session_limiter.try_acquire(request).ok_or_else(|| {
                            Error::ResourceBusy("session request count limit reached".into())
                        })?);
                }
                record.running = running.clone();
                record.hook_admitted = true;
                record.inbound_refs += 1;
                let generation = record.grant.generation;
                if !state.backpressure_waiters.is_empty() {
                    state.backpressure_waiters.remove(request);
                }
                return Ok(InboundAdmission {
                    routed_dp: None,
                    admission: self.clone(),
                    request: request.clone(),
                    generation,
                    active: true,
                });
            }
            if !state.accepting {
                return Err(Error::ResourceBusy("role is not accepting new work".into()));
            }
            let session = self
                .session_limiter
                .try_acquire(request)
                .ok_or_else(|| Error::ResourceBusy("session request count limit reached".into()))?;
            state.generation += 1;
            let generation = state.generation;
            if !state.backpressure_waiters.is_empty() {
                state.backpressure_waiters.remove(request);
            }
            let grant = AdmissionGrant {
                request: request.clone(),
                graph_id: graph_id.into(),
                generation,
            };
            state.records.insert(
                request.clone(),
                Record {
                    routed_dps: Default::default(),
                    grant,
                    session: Some(session),
                    running: running.clone(),
                    waiting: None,
                    inbound_refs: 1,
                    context_committed: false,
                    data_admitted: false,
                    hook_admitted: true,
                    probe: None,
                },
            );
            Ok(InboundAdmission {
                routed_dp: None,
                admission: self.clone(),
                request: request.clone(),
                generation,
                active: true,
            })
        })();
        if outcome.is_err() {
            if let Some(running) = running {
                let already_owned = self
                    .state
                    .lock()
                    .unwrap()
                    .records
                    .get(request)
                    .and_then(|record| record.running.as_ref())
                    .is_some_and(|owner| Arc::ptr_eq(owner, &running));
                if !already_owned {
                    running.release();
                }
            }
        }
        outcome
    }
    pub fn commit_context(&self, request: &RequestKey, generation: u64) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let record = state
            .records
            .get_mut(request)
            .filter(|record| record.grant.generation == generation)
            .ok_or_else(|| {
                Error::Runtime(
                    "role admission generation retired during context initialization".into(),
                )
            })?;
        record.context_committed = true;
        Ok(())
    }
    fn finish_inbound(&self, request: &RequestKey, generation: u64, committed: bool) {
        let resolved = {
            let mut state = self.state.lock().unwrap();
            let Some(record) = state
                .records
                .get_mut(request)
                .filter(|record| record.grant.generation == generation)
            else {
                return;
            };
            debug_assert!(record.inbound_refs > 0);
            record.inbound_refs = record.inbound_refs.saturating_sub(1);
            record.context_committed |= committed;
            record.data_admitted |= committed;
            if record.inbound_refs != 0 || record.context_committed {
                return;
            }
            let record = state.records.remove(request).unwrap();
            if let Some(session) = record.session {
                session.release();
            }
            if let Some(running) = record.running {
                running.release_without_capacity_notification();
            }
            self.pump_locked(&mut state)
        };
        for (waiting, grant) in resolved {
            waiting.resolve(Ok(grant));
        }
    }
    pub fn admit(&self, request: RequestKey, graph_id: String) -> Promise<Result<AdmissionGrant>> {
        self.admit_reserved(request, graph_id).1
    }
    pub fn admit_reserved(
        &self,
        request: RequestKey,
        graph_id: String,
    ) -> (Option<AdmissionGrant>, Promise<Result<AdmissionGrant>>) {
        let (resolver, future) = promise();
        let mut reservation = None;
        let resolved = {
            let mut state = self.state.lock().unwrap();
            if !state.accepting {
                Some((
                    resolver,
                    Err(Error::Runtime("role is not accepting graph calls".into())),
                ))
            } else if state.records.contains_key(&request) {
                Some((
                    resolver,
                    Err(Error::Runtime("duplicate active RequestKey".into())),
                ))
            } else if let Some(session) = self.session_limiter.try_acquire(&request) {
                state.generation += 1;
                let grant = AdmissionGrant {
                    request: request.clone(),
                    graph_id,
                    generation: state.generation,
                };
                reservation = Some(grant.clone());
                self.capacity_wake.pending.store(true, Ordering::Release);
                let running = self.running_limiter.try_acquire(&request);
                let ready = running.is_some();
                let mut record = Record {
                    routed_dps: Default::default(),
                    grant: grant.clone(),
                    session: Some(session),
                    running,
                    waiting: Some(resolver),
                    inbound_refs: 0,
                    context_committed: false,
                    data_admitted: false,
                    hook_admitted: false,
                    probe: None,
                };
                let resolved = if ready {
                    Some((record.waiting.take().unwrap(), Ok(grant)))
                } else {
                    state.queue.push_back(request.clone());
                    None
                };
                state.records.insert(request, record);
                self.capacity_wake
                    .pending
                    .store(!state.queue.is_empty(), Ordering::Release);
                resolved
            } else {
                Some((
                    resolver,
                    Err(Error::Capacity(
                        "session request count limit reached".into(),
                    )),
                ))
            }
        };
        if let Some((resolver, result)) = resolved {
            resolver.resolve(result);
        }
        (reservation, future)
    }
    fn pump_locked(
        &self,
        state: &mut State,
    ) -> Vec<(Resolver<Result<AdmissionGrant>>, AdmissionGrant)> {
        let resolved = Self::pump_limiter(&self.running_limiter, state);
        self.capacity_wake
            .pending
            .store(!state.queue.is_empty(), Ordering::Release);
        resolved
    }
    fn pump_limiter(
        running_limiter: &RequestCountLimiter,
        state: &mut State,
    ) -> Vec<(Resolver<Result<AdmissionGrant>>, AdmissionGrant)> {
        let mut resolved = vec![];
        while let Some(request) = state.queue.front().cloned() {
            if !state.records.contains_key(&request) {
                state.queue.pop_front();
                continue;
            }
            let Some(running) = running_limiter.try_acquire(&request) else {
                break;
            };
            state.queue.pop_front();
            let record = state.records.get_mut(&request).unwrap();
            record.running = Some(running);
            if let Some(waiting) = record.waiting.take() {
                resolved.push((waiting, record.grant.clone()));
            }
        }
        resolved
    }
    pub fn release(&self, request: &RequestKey, generation: u64) -> bool {
        if self.cancel_probe(request, Some(generation), "request admission was released") {
            return true;
        }
        let (abandoned, resolved) = {
            let mut state = self.state.lock().unwrap();
            if !state
                .records
                .get(request)
                .is_some_and(|record| record.grant.generation == generation)
            {
                return false;
            }
            let record = state.records.remove(request).unwrap();
            if let Some(session) = record.session {
                session.release();
            }
            if let Some(running) = record.running {
                running.release_without_capacity_notification();
            }
            let abandoned = record.waiting;
            state.queue.retain(|key| key != request);
            (abandoned, self.pump_locked(&mut state))
        };
        if let Some(waiting) = abandoned {
            waiting.resolve(Err(Error::Runtime("request admission was released".into())));
        }
        for (waiting, grant) in resolved {
            waiting.resolve(Ok(grant));
        }
        true
    }
    /// A terminal cleanup keeps its session reservation until SDK finalizers
    /// finish. Only a genuine idle epoch releases the session reservation.
    pub fn release_running(&self, request: &RequestKey, generation: u64) -> bool {
        self.release_capacity(request, generation, false)
    }
    /// Retain context identity after physical idle cleanup, while
    /// releasing business capacity. Retained remote contexts can outlive
    /// thousands of completed sessions; they must not occupy session slots.
    /// The next DATA admission reacquires both capacity leases.
    pub fn release_idle_capacity(&self, request: &RequestKey, generation: u64) -> bool {
        self.release_capacity(request, generation, true)
    }
    fn release_capacity(&self, request: &RequestKey, generation: u64, idle: bool) -> bool {
        let (released, resolved) = {
            let mut state = self.state.lock().unwrap();
            let Some(record) = state
                .records
                .get_mut(request)
                .filter(|record| record.grant.generation == generation)
            else {
                return false;
            };
            record.hook_admitted = false;
            record.routed_dps.clear();
            let mut released = false;
            if idle {
                if let Some(session) = record.session.take() {
                    session.release();
                    released = true;
                }
            }
            let resolved = if let Some(running) = record.running.take() {
                running.release_without_capacity_notification();
                released = true;
                self.pump_locked(&mut state)
            } else {
                vec![]
            };
            (released, resolved)
        };
        for (waiting, grant) in resolved {
            waiting.resolve(Ok(grant));
        }
        released
    }
    pub fn abort_uncommitted(&self, request: &RequestKey) -> bool {
        self.abort_uncommitted_owned(request, None)
    }
    pub fn abort_uncommitted_owned(&self, request: &RequestKey, generation: Option<u64>) -> bool {
        if self.cancel_probe(
            request,
            generation,
            "request cancelled before context ownership",
        ) {
            return true;
        }
        let (waiting, resolved) = {
            let mut state = self.state.lock().unwrap();
            if !state.records.get(request).is_some_and(|record| {
                !record.context_committed
                    && record.inbound_refs == 0
                    && generation.is_none_or(|generation| record.grant.generation == generation)
            }) {
                return false;
            }
            let record = state.records.remove(request).unwrap();
            if let Some(session) = record.session {
                session.release();
            }
            if let Some(running) = record.running {
                running.release_without_capacity_notification();
            }
            state.queue.retain(|key| key != request);
            (record.waiting, self.pump_locked(&mut state))
        };
        if let Some(waiting) = waiting {
            waiting.resolve(Err(Error::Runtime(
                "request cancelled before context ownership".into(),
            )));
        }
        for (waiting, grant) in resolved {
            waiting.resolve(Ok(grant));
        }
        true
    }
    pub fn cancel_pending(&self, request: &RequestKey) -> bool {
        if self.cancel_probe(request, None, "request cancelled before admission") {
            return true;
        }
        let (waiting, resolved) = {
            let mut state = self.state.lock().unwrap();
            if !state
                .records
                .get(request)
                .is_some_and(|record| record.waiting.is_some())
            {
                return false;
            }
            let record = state.records.remove(request).unwrap();
            if let Some(session) = record.session {
                session.release();
            }
            state.queue.retain(|key| key != request);
            (record.waiting, self.pump_locked(&mut state))
        };
        if let Some(waiting) = waiting {
            waiting.resolve(Err(Error::Runtime(
                "request cancelled before admission".into(),
            )));
        }
        for (waiting, grant) in resolved {
            waiting.resolve(Ok(grant));
        }
        true
    }
    pub fn draining_is_idle(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.status == "draining" && state.records.is_empty()
    }
    pub fn begin_draining(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        match state.status.as_str() {
            "healthy" | "draining" => {}
            _ => return Err(Error::Runtime("only a healthy role can begin draining".into())),
        }
        state.accepting = false;
        state.status = "draining".into();
        state.role_status = "draining".into();
        Ok(())
    }
    /// Safely reopen admission ONLY when transitioning back from `draining`
    /// after a conversion aborted before physical teardown. Never overrides
    /// `stopping` / `stopped`.
    pub fn abort_draining(&self) -> Result<bool> {
        let mut state = self.state.lock().unwrap();
        if state.status != "draining" {
            return Ok(false);
        }
        state.accepting = true;
        state.status = "healthy".into();
        state.role_status = "ready".into();
        Ok(true)
    }
    pub fn close_admission(&self) {
        let (waiting, probes) = {
            let mut state = self.state.lock().unwrap();
            state.accepting = false;
            state.status = "stopping".into();
            state.role_status = "stopping".into();
            let queued = std::mem::take(&mut state.queue);
            state.backpressure_waiters.clear();
            let mut waiting = vec![];
            self.capacity_wake.pending.store(false, Ordering::Release);
            for request in queued {
                if let Some(record) = state.records.remove(&request) {
                    if let Some(session) = record.session {
                        session.release();
                    }
                    if let Some(resolver) = record.waiting {
                        waiting.push(resolver);
                    }
                }
            }
            let mut probes = vec![];
            for record in state.records.values_mut() {
                if let Some(probe) = &record.probe {
                    probes.push(probe.clone());
                    if let Some(resolver) = record.waiting.take() {
                        waiting.push(resolver);
                    }
                }
            }
            (waiting, probes)
        };
        for probe in probes {
            probe.cancel();
        }
        for waiting in waiting {
            waiting.resolve(Err(Error::Runtime("role is shutting down".into())));
        }
    }
    pub fn mark_stopped(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if !state.records.is_empty() {
            return Err(Error::Runtime("role shutdown still owns requests".into()));
        }
        state.accepting = false;
        state.status = "stopped".into();
        state.role_status = "stopped".into();
        Ok(())
    }
    pub fn status(&self) -> String {
        self.state.lock().unwrap().status.clone()
    }
    pub fn role_status(&self, shutdown: &str) -> String {
        if matches!(shutdown, "stopping" | "failed" | "stopped") {
            return shutdown.into();
        }
        self.state.lock().unwrap().role_status.clone()
    }
    pub fn set_role_status(&self, status: &str) -> Result<()> {
        if !matches!(
            status,
            "initializing" | "ready" | "stopping" | "failed" | "stopped"
        ) {
            return Err(Error::Protocol("invalid Role status".into()));
        }
        self.state.lock().unwrap().role_status = status.into();
        Ok(())
    }
    /// Count each request once per routed DP, including multi-DP fanout. The
    /// original admission record and running lease remain the lifecycle owner.
    pub fn dp_request_counts(&self, dp_size:i64) -> Result<Vec<usize>> {
        if dp_size < 1 { return Err(Error::Protocol("invalid reporting DP size".into())); }
        let mut counts=vec![0;dp_size as usize];
        for record in self.state.lock().unwrap().records.values() {
            if !record.running.as_ref().is_some_and(|lease| !lease.is_released()) {continue;}
            if record.routed_dps.is_empty() {
                // Origin-only admissions have no inbound route. Only DP=1 is
                // unambiguous; multi-DP origins need an explicit route.
                if dp_size==1 {counts[0]+=1;} else {return Err(Error::Protocol("active request has no routed DP binding".into()));}
                continue;
            }
            for &dp in &record.routed_dps {
                let count=counts.get_mut(dp as usize).ok_or_else(||Error::Protocol("routed DP outside reporting topology".into()))?;
                *count+=1;
            }
        }
        Ok(counts)
    }
    pub fn active_request_count(&self) -> usize {
        self.running_limiter.active_request_count()
    }
    pub fn completed_request_count(&self) -> u64 {
        self.running_limiter.completed_request_count()
    }
    pub fn active_session_count(&self) -> usize {
        self.session_limiter.active_session_count()
    }
    pub fn waiting_downstream_count(&self) -> usize {
        self.waiting_downstream.load(Ordering::Relaxed)
    }
    pub fn downstream_wait_counter(&self) -> Arc<std::sync::atomic::AtomicUsize> {
        self.waiting_downstream.clone()
    }
    pub fn enter_downstream_wait(&self) -> DownstreamWaitGuard {
        DownstreamWaitGuard::enter(self.waiting_downstream.clone())
    }
    pub fn pending_count(&self) -> usize {
        let mut state = self.state.lock().unwrap();
        if !state.backpressure_waiters.is_empty() {
            let now = Instant::now();
            state
                .backpressure_waiters
                .retain(|_, seen_at| now.saturating_duration_since(*seen_at) <= BACKPRESSURE_WAITER_TTL);
        }
        state.queue.len()
            + state
                .records
                .values()
                .filter(|record| record.probe.is_some() && record.waiting.is_some())
                .count()
            + state.backpressure_waiters.len()
    }
    pub fn retained_count(&self) -> usize {
        self.state.lock().unwrap().records.len()
    }
    pub fn session_limiter(&self) -> RequestCountLimiter {
        self.session_limiter.clone()
    }
    pub fn running_limiter(&self) -> RequestCountLimiter {
        self.running_limiter.clone()
    }
    /// Snapshot all owned requests, including admission and resource waiters.
    pub fn request_keys(&self, session: &str, gc_id: Option<&str>) -> Vec<RequestKey> {
        let mut requests: Vec<_> = self
            .state
            .lock()
            .unwrap()
            .records
            .keys()
            .filter(|request| {
                request.session_id() == session && gc_id.is_none_or(|gc| request.gc_id() == gc)
            })
            .cloned()
            .collect();
        requests.sort_by(|left, right| left.gc_id().cmp(right.gc_id()));
        requests
    }
    pub fn prior_requests(&self, request: &RequestKey) -> Vec<RequestKey> {
        let state = self.state.lock().unwrap();
        let own = state
            .records
            .get(request)
            .map(|record| record.grant.generation)
            .unwrap_or(u64::MAX);
        let mut prior = state
            .records
            .values()
            .filter(|record| {
                record.grant.request.session_id() == request.session_id()
                    && record.grant.generation < own
            })
            .map(|record| (record.grant.generation, record.grant.request.clone()))
            .collect::<Vec<_>>();
        prior.sort_by_key(|(generation, _)| *generation);
        prior.into_iter().map(|(_, request)| request).collect()
    }
    pub fn context_committed(&self, request: &RequestKey) -> bool {
        self.state
            .lock()
            .unwrap()
            .records
            .get(request)
            .is_some_and(|record| record.context_committed)
    }
}
pub fn new_gc_id(name: &str, session_id: &str) -> Result<String> {
    // The historical uuid4().hex[:10] suffix contains five uniformly random
    // bytes; none of them includes the UUID version or variant bits.
    let mut suffix = [0_u8; 5];
    getrandom::fill(&mut suffix).map_err(|error| Error::Runtime(error.to_string()))?;
    let suffix = suffix
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    Ok(format!("{name}_{session_id}_{suffix}"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn routed_dp_counts_follow_deduplication_rollback_idle_and_release() {
        let role=RoleAdmission::new(8,-1,true);let request=key("dp");
        let mut first=role.begin_inbound(&request,"g").unwrap();let grant=first.grant().unwrap();
        first.bind_dp(1).unwrap();first.commit();
        let mut repeated=role.begin_inbound(&request,"g").unwrap();repeated.bind_dp(1).unwrap();repeated.commit();
        assert_eq!(role.dp_request_counts(2).unwrap(),vec![0,1]);
        let mut rolled_back=role.begin_inbound(&request,"g").unwrap();rolled_back.bind_dp(0).unwrap();drop(rolled_back);
        assert_eq!(role.dp_request_counts(2).unwrap(),vec![0,1]);
        let mut fanout=role.begin_inbound(&request,"g").unwrap();fanout.bind_dp(0).unwrap();fanout.commit();
        assert_eq!(role.dp_request_counts(2).unwrap(),vec![1,1]);
        assert!(role.release_idle_capacity(&request,grant.generation));
        assert_eq!(role.dp_request_counts(2).unwrap(),vec![0,0]);
        let mut next=role.begin_inbound(&request,"g").unwrap();next.bind_dp(0).unwrap();next.commit();
        assert_eq!(role.dp_request_counts(2).unwrap(),vec![1,0]);
        assert!(role.release(&request,grant.generation));assert_eq!(role.dp_request_counts(2).unwrap(),vec![0,0]);
    }
    #[test]
    fn graph_call_ids_preserve_public_prefix_and_parallel_random_suffix() {
        let threads = (0..16)
            .map(|_| {
                std::thread::spawn(|| {
                    (0..128)
                        .map(|_| super::new_gc_id("entry-name", "session_id").unwrap())
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        let mut ids = std::collections::HashSet::new();
        for thread in threads {
            for id in thread.join().unwrap() {
                let suffix = id.strip_prefix("entry-name_session_id_").unwrap();
                assert_eq!(suffix.len(), 10);
                assert!(suffix
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)));
                assert!(ids.insert(id));
            }
        }
        assert_eq!(ids.len(), 2048);
    }

    #[test]
    fn backpressure_validates_effective_override_and_config_numeric_types() {
        let policy = super::backpressure_values(
            &serde_json::json!({"backpressure": {"poll_interval_ms": 5}}),
            &serde_json::json!({"backpressure": {"poll_interval_ms": 0}}),
            &serde_json::json!({"poll_interval_ms": "-1"}),
        )
        .unwrap();
        assert_eq!(policy["poll_interval_ms"], 5.0);
        for invalid in [
            serde_json::json!(0),
            serde_json::json!(true),
            serde_json::json!("5"),
        ] {
            assert!(super::backpressure_values(
                &serde_json::json!({"backpressure": {"poll_interval_ms": invalid}}),
                &serde_json::json!({}),
                &serde_json::json!({}),
            )
            .is_err());
        }
    }
    #[test]
    fn backpressure_empty_layers_keep_python_or_empty_mapping_semantics() {
        for empty in [
            Value::Null,
            serde_json::json!(false),
            serde_json::json!(""),
            serde_json::json!([]),
            serde_json::json!(0),
        ] {
            let policy = super::backpressure_values(
                &serde_json::json!({"backpressure": empty}),
                &serde_json::json!({"backpressure": empty}),
                &serde_json::json!({}),
            )
            .unwrap();
            assert_eq!(policy["poll_interval_ms"], 5.0);
        }
    }
    #[test]
    fn batch_size_preserves_signed_and_large_public_integers() {
        for raw in [
            serde_json::json!(-4),
            serde_json::json!("-4"),
            serde_json::json!(-4.9),
        ] {
            let binding = super::batch_settings(
                "generate",
                &serde_json::json!({
                    "dynamic_batching": {"generate": {"max_batch_size": raw}}
                }),
            )
            .unwrap();
            assert_eq!(binding.max_batch_size, serde_json::Number::from(-4));
        }
        let huge = "1267650600228229401496703205376";
        let binding = super::batch_settings(
            "generate",
            &serde_json::json!({
                "dynamic_batching": {"generate": {"max_batch_size": huge}}
            }),
        )
        .unwrap();
        assert_eq!(binding.max_batch_size.to_string(), huge);
    }
    fn actual_grant(
        future: super::Promise<super::Result<super::AdmissionGrant>>,
    ) -> super::AdmissionGrant {
        let (send, wait) = std::sync::mpsc::channel();
        crate::support::task::Task::spawn_background(async move {
            send.send(future.await.unwrap()).unwrap();
        });
        wait.recv_timeout(std::time::Duration::from_secs(2))
            .unwrap()
            .unwrap()
    }
    #[test]
    fn public_limiter_release_wakes_default_admission_without_retry_polling() {
        let role = super::RoleAdmission::new(1, -1, true);
        let limiter = role.running_limiter();
        let holder = super::RequestKey::new("holder", "g").unwrap();
        let waiting = super::RequestKey::new("waiting", "g").unwrap();
        let lease = limiter.try_acquire(&holder).unwrap();
        let promise = role.admit(waiting.clone(), "graph".into());
        assert!(!promise.is_ready());
        assert_eq!(role.pending_count(), 1);
        assert!(limiter.release(&holder));
        assert!(lease.is_released());
        let grant = actual_grant(promise);
        assert_eq!(grant.request, waiting);
        assert_eq!(role.pending_count(), 0);
        assert_eq!(role.active_request_count(), 1);
        role.release(&grant.request, grant.generation);
        assert_eq!(role.retained_count(), 0);
    }
    #[test]
    fn public_limiter_capacity_increase_wakes_default_admission_without_new_python_callbacks() {
        let role = super::RoleAdmission::new(1, -1, true);
        let limiter = role.running_limiter();
        let holder = super::RequestKey::new("holder", "g").unwrap();
        let lease = limiter.try_acquire(&holder).unwrap();
        let request = super::RequestKey::new("waiting", "g").unwrap();
        let promise = role.admit(request.clone(), "graph".into());
        assert!(!promise.is_ready());
        limiter.set_limit(1);
        assert!(!promise.is_ready());
        limiter.set_limit(2);
        let grant = actual_grant(promise);
        assert_eq!(grant.request, request);
        assert_eq!(role.active_request_count(), 2);
        role.release(&grant.request, grant.generation);
        lease.release();
        assert_eq!(role.retained_count(), 0);
        assert_eq!(role.active_request_count(), 0);
    }
    #[test]
    fn sdk_inbound_lease_is_adopted_into_control_context_and_released_by_actual_owner() {
        let role = super::RoleAdmission::new(1, 1, true);
        let request = super::RequestKey::new("s", "g").unwrap();
        let grant = role.retain_context(&request, "graph").unwrap();
        role.commit_context(&request, grant.generation).unwrap();
        assert_eq!(
            (role.active_request_count(), role.active_session_count()),
            (0, 0)
        );
        let lease = role.running_limiter().try_acquire(&request).unwrap();
        let mut ticket = role
            .begin_inbound_with_lease(&request, "graph", lease.clone())
            .unwrap();
        ticket.commit();
        drop(ticket);
        assert_eq!(
            (role.active_request_count(), role.active_session_count()),
            (1, 1)
        );
        assert!(role.release(&request, grant.generation));
        assert!(lease.is_released());
        assert_eq!(role.retained_count(), 0);
        assert_eq!(
            (role.active_request_count(), role.active_session_count()),
            (0, 0)
        );
    }
    #[test]
    fn sdk_inbound_ticket_drop_rolls_back_failed_bootstrap_real_capacity() {
        let role = super::RoleAdmission::new(1, 1, true);
        let request = super::RequestKey::new("s", "g").unwrap();
        let lease = role.running_limiter().try_acquire(&request).unwrap();
        let ticket = role
            .begin_inbound_with_lease(&request, "graph", lease.clone())
            .unwrap();
        assert_eq!(role.retained_count(), 1);
        drop(ticket);
        assert!(lease.is_released());
        assert_eq!(role.retained_count(), 0);
        assert_eq!(role.active_request_count(), 0);
        assert_eq!(role.active_session_count(), 0);
    }
    #[test]
    fn sdk_inbound_rejects_foreign_lease_without_releasing_other_role_owner() {
        let role = super::RoleAdmission::new(1, 1, true);
        let request = super::RequestKey::new("s", "g").unwrap();
        let foreign = super::RoleAdmission::new(1, 1, true).running_limiter();
        let lease = foreign.try_acquire(&request).unwrap();
        assert!(role
            .begin_inbound_with_lease(&request, "graph", lease.clone())
            .is_err());
        assert!(!lease.is_released());
        assert_eq!(foreign.active_request_count(), 1);
        lease.release();
    }
    #[test]
    fn sdk_inbound_ignored_return_keeps_native_ticket_with_or_without_actual_running_lease() {
        for acquire in [false, true] {
            let role = super::RoleAdmission::new(1, 1, true);
            let request = super::RequestKey::new("s", "g").unwrap();
            let actual = acquire.then(|| role.running_limiter().try_acquire(&request).unwrap());
            let ticket = role.begin_inbound_after_hook(&request, "graph").unwrap();
            assert_eq!(role.retained_count(), 1);
            assert_eq!(role.active_session_count(), 1);
            assert_eq!(role.active_request_count(), usize::from(acquire));
            drop(ticket);
            assert_eq!(
                (
                    role.retained_count(),
                    role.active_session_count(),
                    role.active_request_count()
                ),
                (0, 0, 0)
            );
            if let Some(lease) = actual {
                assert!(lease.is_released());
            }
        }
    }
    use super::*;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Wake, Waker};
    struct NoWake;
    impl Wake for NoWake {
        fn wake(self: Arc<Self>) {}
    }
    fn result<T>(future: &mut Promise<T>) -> Option<T> {
        let waker = Waker::from(Arc::new(NoWake));
        match Pin::new(future).poll(&mut Context::from_waker(&waker)) {
            Poll::Ready(value) => value,
            Poll::Pending => None,
        }
    }
    fn key(gc: &str) -> RequestKey {
        RequestKey::new("s", gc).unwrap()
    }
    #[test]
    fn pressure_only_gates_new_data_and_preserves_idle_continuations() {
        let role=RoleAdmission::new(4,4,true);let request=key("pressure");
        let probe=||async {Err(Error::ResourceBusy("global_param_capacity_pressure".into()))};
        assert!(crate::support::task::block_on(role.check_data_pressure(&request,probe)).is_err());
        let control=role.retain_context(&request,"g").unwrap();
        role.commit_context(&request,control.generation).unwrap();
        assert!(!role.has_admitted_data(&request),"CONTROL is not DATA admission");
        assert!(crate::support::task::block_on(role.check_data_pressure(&request,probe)).is_err());
        let mut inbound=role.begin_inbound(&request,"g").unwrap();inbound.commit();
        assert!(role.release_idle_capacity(&request,control.generation));
        assert_eq!(role.running_limiter().active_request_count(),0);
        crate::support::task::block_on(role.check_data_pressure(&request,||async {
            panic!("continuation must not query pressure")
        })).unwrap();
        assert!(role.release(&request,control.generation));
        assert!(crate::support::task::block_on(role.check_data_pressure(&request,probe)).is_err());
        // Concurrent DATA may commit while the read-only probe is suspended.
        crate::support::task::block_on(role.check_data_pressure(&request,||async {
            let mut ticket=role.begin_inbound(&request,"g")?;ticket.commit();
            Err(Error::ResourceBusy("late pressure snapshot".into()))
        })).unwrap();
    }

    #[test]
    fn control_context_bootstrap_does_not_consume_data_admission_capacity() {
        let role = RoleAdmission::new(1, 1, true);
        let holder = role.try_admit(&key("holder"), "g").unwrap();
        let control = role.retain_context(&key("control"), "g").unwrap();
        role.commit_context(&control.request, control.generation)
            .unwrap();
        assert_eq!(role.running_limiter().active_request_count(), 1);
        assert_eq!(role.session_limiter().active_request_count(), 1);
        assert!(matches!(
            role.begin_inbound(&control.request, "g"),
            Err(Error::ResourceBusy(_))
        ));
        assert_eq!(role.session_limiter().active_request_count(), 1);
        assert!(role.release(&holder.request, holder.generation));
        let mut data = role.begin_inbound(&control.request, "g").unwrap();
        data.commit();
        assert_eq!(role.running_limiter().active_request_count(), 1);
        assert_eq!(role.session_limiter().active_request_count(), 1);
        assert!(role.release(&control.request, control.generation));
        assert_eq!(role.running_limiter().active_request_count(), 0);
        assert_eq!(role.session_limiter().active_request_count(), 0);
        assert_eq!(role.retained_count(), 0);
    }
    #[test]
    fn capacity_fifo_and_generation_safe_release() {
        let role = RoleAdmission::new(1, -1, true);
        let one = result(&mut role.admit(key("one"), "g".into()))
            .unwrap()
            .unwrap();
        let mut two = role.admit(key("two"), "g".into());
        let mut three = role.admit(key("three"), "g".into());
        assert!(!two.is_ready() && !three.is_ready());
        assert_eq!(role.pending_count(), 2);
        assert!(role.release(&one.request, one.generation));
        let two = result(&mut two).unwrap().unwrap();
        assert!(!three.is_ready());
        assert!(!role.release(&two.request, one.generation));
        assert!(role.release(&two.request, two.generation));
        let three = result(&mut three).unwrap().unwrap();
        assert!(role.release(&three.request, three.generation));
        assert_eq!(role.retained_count(), 0);
    }
    #[test]
    fn shutdown_cancels_pending_and_retains_active_until_drain() {
        let role = RoleAdmission::new(1, -1, false);
        assert!(result(&mut role.admit(key("early"), "g".into()))
            .unwrap()
            .is_err());
        role.open().unwrap();
        let one = result(&mut role.admit(key("one"), "g".into()))
            .unwrap()
            .unwrap();
        let mut two = role.admit(key("two"), "g".into());
        role.close_admission();
        assert!(result(&mut two).unwrap().is_err());
        assert!(role.mark_stopped().is_err());
        role.release(&one.request, one.generation);
        role.mark_stopped().unwrap();
        assert_eq!(role.status(), "stopped");
        assert!(role.open().is_err());
    }
    #[test]
    fn inbound_failed_owner_cannot_release_a_committed_retry() {
        let role = RoleAdmission::new(1, -1, true);
        let owner = role.begin_inbound(&key("one"), "g").unwrap();
        let mut retry = role.begin_inbound(&key("one"), "g").unwrap();
        retry.commit();
        drop(owner);
        assert_eq!(role.active_request_count(), 1);
        let grant = role.try_admit(&key("one"), "g").unwrap();
        role.release(&grant.request, grant.generation);
        let one = role.begin_inbound(&key("two"), "g").unwrap();
        let two = role.begin_inbound(&key("two"), "g").unwrap();
        drop(one);
        assert_eq!(role.active_request_count(), 1);
        drop(two);
        assert_eq!(role.active_request_count(), 0);
    }
    #[test]
    fn remote_idle_reacquires_same_generation_without_releasing_context_identity() {
        let role = RoleAdmission::new(1, -1, true);
        let first = role.try_admit(&key("remote"), "g").unwrap();
        role.commit_context(&first.request, first.generation)
            .unwrap();
        assert!(role.release_running(&first.request, first.generation));
        assert_eq!(role.active_request_count(), 0);
        assert_eq!(role.retained_count(), 1);
        let other = role.try_admit(&key("other"), "g").unwrap();
        assert!(role.begin_inbound(&first.request, "g").is_err());
        role.release(&other.request, other.generation);
        let mut ticket = role.begin_inbound(&first.request, "g").unwrap();
        ticket.commit();
        assert_eq!(
            role.try_admit(&first.request, "g").unwrap().generation,
            first.generation
        );
        assert!(!role.abort_uncommitted(&first.request));
        assert!(role.release(&first.request, first.generation));
        assert_eq!(role.retained_count(), 0);
    }
    #[test]
    fn retained_remote_contexts_do_not_exhaust_finite_session_capacity() {
        let role = RoleAdmission::new(1, 2, true);
        let mut retained = vec![];
        for index in 0..64 {
            let request = RequestKey::new(format!("session-{index}"), "g").unwrap();
            let grant = role.retain_context(&request, "graph").unwrap();
            role.commit_context(&request, grant.generation).unwrap();
            let mut ticket = role.begin_inbound(&request, "graph").unwrap();
            ticket.commit();
            assert_eq!(role.active_request_count(), 1);
            assert_eq!(role.session_limiter().active_session_count(), 1);
            assert!(role.release_idle_capacity(&request, grant.generation));
            assert_eq!(role.active_request_count(), 0);
            assert_eq!(role.session_limiter().active_session_count(), 0);
            retained.push(grant);
        }
        assert_eq!(role.retained_count(), 64);
        let grant = &retained[0];
        let mut ticket = role.begin_inbound(&grant.request, "graph").unwrap();
        ticket.commit();
        assert_eq!(
            role.try_admit(&grant.request, "graph").unwrap().generation,
            grant.generation
        );
        assert_eq!(role.session_limiter().active_session_count(), 1);
        for grant in retained {
            assert!(role.release(&grant.request, grant.generation));
        }
        assert_eq!(role.retained_count(), 0);
        assert_eq!(role.session_limiter().active_session_count(), 0);
    }
    #[test]
    fn idle_release_reports_a_session_only_sdk_admission_and_keeps_generation() {
        let role = RoleAdmission::new(1, 1, true);
        let request = key("session-only");
        // An explicit SDK policy may accept without acquiring a running lease.
        let mut ticket = role.begin_inbound_after_hook(&request, "graph").unwrap();
        let grant = ticket.grant().unwrap();
        ticket.commit();
        assert_eq!(role.active_request_count(), 0);
        assert_eq!(role.session_limiter().active_session_count(), 1);
        assert!(!role.release_idle_capacity(&request, grant.generation + 1));
        assert_eq!(role.session_limiter().active_session_count(), 1);
        assert!(role.release_idle_capacity(&request, grant.generation));
        assert!(!role.release_idle_capacity(&request, grant.generation));
        assert_eq!(role.session_limiter().active_session_count(), 0);
        assert_eq!(role.retained_count(), 1);
        let mut ticket = role.begin_inbound(&request, "graph").unwrap();
        assert_eq!(ticket.grant().unwrap().generation, grant.generation);
        ticket.commit();
        assert_eq!(role.active_request_count(), 1);
        assert_eq!(role.session_limiter().active_session_count(), 1);
        assert!(role.release(&request, grant.generation));
        assert_eq!(role.retained_count(), 0);
    }
    #[test]
    fn cancelled_ready_admission_before_context_creation_releases_capacity() {
        let role = RoleAdmission::new(1, -1, true);
        let grant = result(&mut role.admit(key("source"), "g".into()))
            .unwrap()
            .unwrap();
        assert!(role.abort_uncommitted(&grant.request));
        assert_eq!(role.active_request_count(), 0);
        assert_eq!(role.retained_count(), 0);
    }

    #[test]
    fn inbound_resource_busy_tracks_upstream_backpressure_waiters_and_clears_on_admit() {
        let role = RoleAdmission::new(1, -1, true);
        let mut first = role.begin_inbound(&key("req-0"), "g").unwrap();
        let first_grant = first.grant().unwrap();
        first.commit();
        assert_eq!(role.pending_count(), 0);

        assert!(role.begin_inbound(&key("req-1"), "g").is_err());
        assert!(role.begin_inbound(&key("req-2"), "g").is_err());
        assert!(role.begin_inbound(&key("req-1"), "g").is_err());
        assert_eq!(role.pending_count(), 2);

        assert!(role.release(&first_grant.request, first_grant.generation));
        let mut second = role.begin_inbound(&key("req-1"), "g").unwrap();
        second.commit();
        assert_eq!(role.pending_count(), 1);
    }

    #[test]
    fn data_pressure_resource_busy_also_tracks_backpressure_waiters() {
        let role = RoleAdmission::new(4, -1, true);
        let req_mm = key("req-mm-busy");
        let outcome = crate::support::task::block_on(role.check_data_pressure(&req_mm, || async {
            Err(Error::ResourceBusy("global_param_capacity_pressure".into()))
        }));
        assert!(matches!(outcome, Err(Error::ResourceBusy(_))));
        assert_eq!(role.pending_count(), 1);

        let mut admitted = role.begin_inbound(&req_mm, "g").unwrap();
        admitted.commit();
        assert_eq!(role.pending_count(), 0);
    }
}

/// Validate the declared SDK metadata before an explicit factory is invoked.
/// Executable native graphs also validate their compiled node ownership.
pub enum BootstrapNodeError {
    Unknown(String),
    Foreign(String),
}
pub fn validate_bootstrap_node(
    role: &str,
    node: &str,
    declared: &[String],
) -> std::result::Result<(), BootstrapNodeError> {
    if !declared.iter().any(|candidate| candidate == node) {
        return Err(BootstrapNodeError::Unknown(format!(
            "target node {node:?} is not in the declared graph"
        )));
    }
    if node.split('.').next() != Some(role) {
        return Err(BootstrapNodeError::Foreign(format!(
            "target node {node:?} is not owned by role {role:?}"
        )));
    }
    Ok(())
}
