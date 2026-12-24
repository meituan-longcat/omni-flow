//! Distributed Role cancellation policy, native RPC and typed receipts.
//! Hooks are accepted before owner fencing, and ACK never implies physical drain.
use super::cancellation::{
    CancelReceipt, CancelReceiptState, EndpointDrainTicket, HookKey, HookResult, InterfaceCancelContext,
};
use crate::protocol::RequestKey;
use crate::support::promise::{promise, Promise, Resolver};
use crate::transport::rpc::{self, Encoding};
use crate::{Error, Result};
use indexmap::IndexMap;
use omni_native_runtime::service_abi::ExecutionContract;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    Arc, Mutex,
};
use std::task::Poll;
#[cfg(test)]
use std::{thread, sync::{mpsc,atomic::Ordering}};
use std::time::Duration;

pub type CancelIo<'a,T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;
pub type CancelFuture<T> = Pin<Box<dyn Future<Output = Result<T>> + Send>>;

pub(crate) fn clamp_cancel_drain_timeout_s(timeout_s: f64) -> f64 {
    if timeout_s.is_finite() && timeout_s > 0.0 {
        timeout_s.clamp(
            crate::hyperparams::roles::CANCEL_PHYSICAL_DRAIN_MIN_TIMEOUT_S,
            crate::hyperparams::roles::CANCEL_PHYSICAL_DRAIN_MAX_TIMEOUT_S,
        )
    } else {
        crate::hyperparams::roles::CANCEL_PHYSICAL_DRAIN_MAX_TIMEOUT_S
    }
}

async fn acquire_hook_slot(
    slots: &Arc<omni_native_runtime::io::Semaphore>,
    label: &str,
) -> Result<omni_native_runtime::io::OwnedSemaphorePermit> {
    let timeout_s = crate::hyperparams::roles::CANCEL_HOOK_SLOT_ACQUIRE_TIMEOUT_S;
    let mut acquire = Box::pin(slots.clone().acquire_owned());
    let closed = |_| Error::Runtime("cancel hook admission closed".into());
    match omni_native_runtime::io::timeout_future(Duration::from_secs_f64(timeout_s), &mut acquire) {
        Ok(timed) => timed
            .await
            .map_err(|_| Error::RpcTimeout(format!("{label} timed out after {timeout_s:.1}s")))?
            .map_err(closed),
        Err(_) => acquire.await.map_err(closed),
    }
}
pub struct EndpointHookOutcome {
    pub active: bool,
    pub hook: Result<HookResult>,
    /// Only an original, retained native scope may supply a failure drain.
    pub physical: Option<CancelFuture<()>>,
    pub generations: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CancelSpec {
    #[serde(default)]
    pub release_session: bool,
    pub session_id: String,
    pub gc_id: Option<String>,
    pub cancel_id: String,
    pub reason: String,
    pub timeout_s: f64,
    pub wait: bool,
}
impl CancelSpec {
    fn validate(&mut self) -> Result<()> {
        if self.session_id.is_empty() {
            return Err(Error::Protocol("session_id must not be empty".into()));
        }
        if self.gc_id.as_deref() == Some("") {
            return Err(Error::Protocol("gc_id must not be empty".into()));
        }
        if !self.timeout_s.is_finite() || self.timeout_s <= 0.0 {
            return Err(Error::Protocol("timeout_s must be positive".into()));
        }
        if self.reason.is_empty() {
            self.reason = "cancelled".into();
        }
        Ok(())
    }
}
pub trait CancelDiscovery: Send + Sync + 'static {
    /// Include every reachable provider; an adapter is not inherently native.
    fn execution_contract(&self) -> ExecutionContract { ExecutionContract::UNVERIFIED }
    fn graph_calls<'a>(&'a self, session: &'a str, gc: Option<&'a str>) -> CancelIo<'a,Vec<String>>;
    fn mark<'a>(&'a self, session: &'a str, ids: &'a [String]) -> CancelIo<'a,()>;
    fn resident_interfaces<'a>(&'a self, _session:&'a str, _gc:Option<&'a str>)->CancelIo<'a,Vec<Value>> {Box::pin(async {Ok(vec![])})}
    fn remove_resident_session<'a>(&'a self, _session: &'a str) -> CancelIo<'a, ()> {
        Box::pin(async { Ok(()) })
    }
    fn interfaces<'a>(&'a self, session: &'a str, gc: Option<&'a str>) -> CancelIo<'a,Vec<Value>>;
    fn endpoint_alive<'a>(&'a self, _endpoint: &'a CancelEndpoint) -> CancelIo<'a, Option<bool>> {
        Box::pin(async { Ok(None) })
    }
}
impl CancelDiscovery for crate::discovery::ServiceRegistry {
    fn execution_contract(&self) -> ExecutionContract { ExecutionContract::NATIVE }
    fn resident_interfaces<'a>(&'a self,session:&'a str,gc:Option<&'a str>)->CancelIo<'a,Vec<Value>> {
        Box::pin(async move {self.get_resident_cancel_interfaces_async(session,gc).await.map_err(|e|Error::Runtime(e.to_string()))})
    }
    fn remove_resident_session<'a>(&'a self, session: &'a str) -> CancelIo<'a, ()> {
        Box::pin(async move {
            self.remove_resident_cancel_async(session)
                .await
                .map_err(|e| Error::Runtime(e.to_string()))
        })
    }
    fn graph_calls<'a>(&'a self, session: &'a str, gc: Option<&'a str>) -> CancelIo<'a,Vec<String>> {
        Box::pin(async move {self.get_cancel_graph_calls_async(session,gc).await.map_err(|e|Error::Runtime(e.to_string()))})
    }
    fn mark<'a>(&'a self, session: &'a str, ids: &'a [String]) -> CancelIo<'a,()> {
        Box::pin(async move {
            self.mark_cancelled_graph_calls_async(session, ids, crate::hyperparams::roles::CANCEL_MARK_TTL_S)
                .await
                .map_err(|e| Error::Runtime(e.to_string()))
        })
    }
    fn interfaces<'a>(&'a self, session: &'a str, gc: Option<&'a str>) -> CancelIo<'a,Vec<Value>> {
        Box::pin(async move {self.get_cancel_interfaces_async(session,gc).await.map_err(|e|Error::Runtime(e.to_string()))})
    }
    fn endpoint_alive<'a>(&'a self, endpoint: &'a CancelEndpoint) -> CancelIo<'a, Option<bool>> {
        Box::pin(async move {
            if endpoint.role.is_empty() || endpoint.ip.is_empty() || endpoint.port <= 0 {
                return Ok(None);
            }
            let roles = self
                .get_roles_by_name_async(&endpoint.role)
                .await
                .map_err(|e| Error::Runtime(e.to_string()))?;
            let alive = roles
                .values()
                .any(|meta| meta.ip == endpoint.ip && i64::from(meta.port) == endpoint.port);
            Ok(Some(alive))
        })
    }
}
/// The SDK boundary returns native request identities and loop-neutral callback
/// futures. This coordinator owns selection, fanout, ordering and aggregation.
pub trait CancelDriver: Send + Sync + 'static {
    /// Include every reachable provider; an adapter is not inherently native.
    fn execution_contract(&self) -> ExecutionContract { ExecutionContract::UNVERIFIED }
    /// Freeze executable bindings while retaining the original cancellation,
    /// resource and receipt owners. Unknown drivers cannot assert this proof.
    fn native_snapshot(&self) -> Result<Arc<dyn CancelDriver>> {
        Err(Error::Protocol("cancel driver does not support a verified native binding snapshot".into()))
    }
    fn local_requests(&self, session: &str, gc: Option<&str>) -> Result<Vec<RequestKey>>;
    fn local_hook(&self, context: InterfaceCancelContext) -> CancelFuture<HookResult>;
    fn endpoint_hook_owned(&self, context: InterfaceCancelContext) -> CancelFuture<EndpointHookOutcome> {
        let hook = self.local_hook(context);
        Box::pin(async move {
            Ok(EndpointHookOutcome {active:true, hook:Ok(hook.await?), physical:None, generations:vec![]})
        })
    }
    /// Continue an already accepted operation without readmitting it during stop.
    /// Adapters can lend this same physical activity to actual business super().
    fn local_hook_with_activity(&self, context: InterfaceCancelContext, _activity: Arc<omni_native_runtime::activity::Activity>) -> CancelFuture<HookResult> {
        self.local_hook(context)
    }
    fn endpoint_hook_owned_with_activity(&self, context: InterfaceCancelContext, _activity: Arc<omni_native_runtime::activity::Activity>) -> CancelFuture<EndpointHookOutcome> {
        self.endpoint_hook_owned(context)
    }
    fn cancel_local(&self, spec: CancelSpec) -> CancelFuture<()>;
    /// Endpoint receipts join the engine drain ACK; owner cancellation may
    /// additionally join local SDK invocation windows.
    fn cancel_endpoint_local(&self, spec: CancelSpec) -> CancelFuture<()> {
        self.cancel_local(spec)
    }
}
#[derive(Clone, Debug)]
pub struct CancelEndpoint {
    pub gc_id: String,
    pub role: String,
    pub ip: String,
    pub port: i64,
    pub interface: String,
    pub route_path: String,
    pub ipc_path: String,
    pub label: String,
}
impl CancelEndpoint {
    fn from_value(value: Value) -> Result<Option<Self>> {
        let Some(raw) = value.as_object() else {
            return Ok(None);
        };
        let text = |name: &str| {
            raw.get(name)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        };
        let port = match raw.get("port") {
            Some(Value::String(value)) if !value.is_empty() => value
                .parse::<i64>()
                .map_err(|_| Error::Protocol("invalid cancel endpoint port".into()))?,
            Some(Value::Number(value)) => value
                .as_i64()
                .ok_or_else(|| Error::Protocol("invalid cancel endpoint port".into()))?,
            Some(Value::Bool(value)) => i64::from(*value),
            _ => 0,
        };
        let role = raw.get("role").and_then(Value::as_str).unwrap_or("role");
        let label_ip = raw.get("ip").and_then(Value::as_str).unwrap_or("None");
        let label_port = raw.get("port").map_or("None".into(), |value| {
            value
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| value.to_string())
        });
        let interface = text("interface");
        let gc_id = text("gc_id");
        let route_path = match text("route_path") {
            value if value.is_empty() => crate::protocol::constants::ROUTE_CANCEL_GRAPH_CALL.into(),
            value => value,
        };
        Ok(Some(Self {
            gc_id: gc_id.clone(),
            role: text("role"),
            ip: text("ip"),
            port,
            interface: interface.clone(),
            route_path,
            ipc_path: text("ipc_path"),
            label: format!("{role}@{label_ip}:{label_port}/{interface}/{gc_id}"),
        }))
    }
    fn key(&self) -> (String, String, i64, String) {
        (
            self.gc_id.clone(),
            self.ip.clone(),
            self.port,
            self.interface.clone(),
        )
    }
}
pub trait CancelRemote: Send + Sync + 'static {
    /// Include every reachable provider; an adapter is not inherently native.
    fn execution_contract(&self) -> ExecutionContract { ExecutionContract::UNVERIFIED }
    fn call<'a>(&'a self, endpoint: &'a CancelEndpoint, spec: &'a CancelSpec, drain: Option<&'a EndpointDrainTicket>) -> CancelIo<'a,Value>;
}
pub struct NativeCancelRpc {
    pub local_ip: String,
}
impl CancelRemote for NativeCancelRpc {
    fn execution_contract(&self) -> ExecutionContract { ExecutionContract::NATIVE }
    fn call<'a>(&'a self, endpoint: &'a CancelEndpoint, spec: &'a CancelSpec, drain: Option<&'a EndpointDrainTicket>) -> CancelIo<'a,Value> {
        Box::pin(async move {
        let (address, encoding) = if endpoint.ip == self.local_ip && !endpoint.ipc_path.is_empty() {
            (
                format!("ipc://{}", endpoint.ipc_path.trim_start_matches("ipc://")),
                Encoding::MessagePack,
            )
        } else {
            (
                format!("tcp://{}:{}", endpoint.ip, endpoint.port),
                Encoding::Json,
            )
        };
        if address.starts_with("tcp://") {
            if let Ok(socket_addr) = format!("{}:{}", endpoint.ip, endpoint.port).parse::<std::net::SocketAddr>() {
                let probe_timeout = crate::support::deadline::duration_from_seconds(spec.timeout_s)?
                    .min(Duration::from_secs(2));
                if let Err(io_err) = omni_native_runtime::io::tcp::connect(socket_addr, probe_timeout).await {
                    if matches!(
                        io_err.kind(),
                        std::io::ErrorKind::ConnectionRefused
                            | std::io::ErrorKind::HostUnreachable
                            | std::io::ErrorKind::NetworkUnreachable
                            | std::io::ErrorKind::AddrNotAvailable
                    ) {
                        return Err(Error::RpcConnection(format!(
                            "cancel endpoint {address} unreachable: {io_err}"
                        )));
                    }
                }
            }
        }
        rpc::request_async(
            &address,
            &endpoint.route_path,
            json!({
                "session_id":spec.session_id,"gc_id":endpoint.gc_id,"interface":endpoint.interface,
                "cancel_id":spec.cancel_id,"reason":spec.reason,"wait_for_drain":drain.is_some(),"drain_ticket":drain,"release_session":spec.release_session,
            }),
            crate::support::deadline::duration_from_seconds(spec.timeout_s)?,
            encoding,
        ).await
        })
    }
}
struct Plan {
    ids: Vec<String>,
    local: Vec<CancelEndpoint>,
    remote: Vec<CancelEndpoint>,
}
struct Timer { alarms: omni_native_runtime::io::timer::AlarmGroup }
impl Timer {
    fn new() -> Result<Self> {
        Ok(Self {alarms:omni_native_runtime::io::timer::AlarmGroup::new().map_err(|error|Error::Runtime(error.to_string()))?})
    }
    fn deadline(&self, timeout: Duration) -> Result<Deadline> {
        Ok(Deadline {future:self.alarms.schedule(timeout).map_err(|error|Error::Runtime(error.to_string()))?})
    }
    fn expire(&self, timeout: Duration, operation: impl FnOnce() + Send + 'static) {
        if let Ok(alarm)=self.alarms.schedule(timeout) {
            let _=crate::support::task::Task::try_spawn_background(async move {
                if alarm.await.is_some() {operation();}
            });
        }
    }
}
struct Deadline { future: omni_native_runtime::io::timer::Alarm }
struct EndpointDrainState {
    detail: Option<String>,
    waiters: Vec<Resolver<String>>,
}
struct EndpointDrain {
    ticket: EndpointDrainTicket,
    hook_failure: Option<String>,
    state: Mutex<EndpointDrainState>,
}
type EndpointDrainKey = (HookKey, Vec<String>);
impl EndpointDrain {
    fn new(ticket: EndpointDrainTicket, hook_failure: Option<String>) -> Self {
        Self {
            ticket,
            hook_failure,
            state: Mutex::new(EndpointDrainState {
                detail: None,
                waiters: vec![],
            }),
        }
    }
    fn wait(&self) -> Promise<String> {
        let (ready, future) = promise();
        let immediate = {
            let mut state = self.state.lock().unwrap();
            if let Some(detail) = &state.detail {
                Some((ready, detail.clone()))
            } else {
                state.waiters.push(ready);
                None
            }
        };
        if let Some((ready, detail)) = immediate {
            ready.resolve(detail);
        }
        future
    }
    fn complete(&self, detail: String) {
        let waiters = {
            let mut state = self.state.lock().unwrap();
            if state.detail.is_some() {
                return;
            }
            state.detail = Some(detail.clone());
            std::mem::take(&mut state.waiters)
        };
        for ready in waiters {
            ready.resolve(detail.clone());
        }
    }
}
#[derive(Clone)]
pub struct CancelCoordinator {
    registry: Option<Arc<dyn CancelDiscovery>>,
    driver: Arc<dyn CancelDriver>,
    remote: Arc<dyn CancelRemote>,
    local_ip: Arc<str>,
    local_port: i64,
    timer: Arc<Timer>,
    role: Arc<str>,
    endpoint_drains: Arc<Mutex<HashMap<EndpointDrainKey, Arc<EndpointDrain>>>>,
    active: Arc<omni_native_runtime::activity::ActivityGroup>,
    hook_slots: Arc<omni_native_runtime::io::Semaphore>,
    drain_owner: Arc<str>,
    next_drain: Arc<std::sync::atomic::AtomicU64>,
}
impl CancelCoordinator {
    /// Report actual discovery, callback and transport effects. Query mutable
    /// providers at each boundary rather than freezing a startup-time claim.
    pub fn execution_contract(&self) -> ExecutionContract {
        self.registry.as_ref().map_or(ExecutionContract::NATIVE, |registry| registry.execution_contract())
            .union(self.driver.execution_contract())
            .union(self.remote.execution_contract())
    }
    /// A binding view only: active requests, hook slots, drain tickets and
    /// endpoint receipts keep the exact same native owner as the SDK service.
    pub fn native_snapshot(&self) -> Result<Self> {
        if let Some(registry)=&self.registry {
            registry.execution_contract().require_native_framework("cancel discovery",false).map_err(Error::Protocol)?;
        }
        self.remote.execution_contract().require_native_framework("cancel transport",false).map_err(Error::Protocol)?;
        let driver=self.driver.native_snapshot()?;
        driver.execution_contract().require_native_framework("cancel driver snapshot",true).map_err(Error::Protocol)?;
        Ok(Self {driver,..self.clone()})
    }
    pub fn new(
        role: String,
        local_ip: String,
        local_port: i64,
        registry: Option<Arc<dyn CancelDiscovery>>,
        driver: Arc<dyn CancelDriver>,
        remote: Arc<dyn CancelRemote>,
    ) -> Result<Self> {
        Self::new_with_hook_limit(
            role,
            local_ip,
            local_port,
            registry,
            driver,
            remote,
            crate::hyperparams::roles::CANCEL_MAX_CONCURRENT_HOOKS,
        )
    }
    /// A role-wide hook budget, independent of forward admission. A slot is
    /// held through physical callback completion, even after observer timeout.
    pub fn new_with_hook_limit(
        role: String, local_ip: String, local_port: i64,
        registry: Option<Arc<dyn CancelDiscovery>>, driver: Arc<dyn CancelDriver>,
        remote: Arc<dyn CancelRemote>, max_concurrent_hooks: usize,
    ) -> Result<Self> {
        if max_concurrent_hooks == 0 || max_concurrent_hooks > omni_native_runtime::io::Semaphore::MAX_PERMITS {
            return Err(Error::Protocol("max_concurrent_cancel_hooks must be positive and within native capacity".into()));
        }
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).map_err(|error| Error::Runtime(error.to_string()))?;
        let drain_owner: String = nonce.iter().map(|byte| format!("{byte:02x}")).collect();
        Ok(Self {
            role: role.into(),
            local_ip: local_ip.into(),
            local_port,
            registry,
            driver,
            remote,
            timer: Arc::new(Timer::new()?),
            endpoint_drains: Arc::new(Mutex::new(HashMap::new())),
            active:Arc::default(),
            hook_slots:Arc::new(omni_native_runtime::io::Semaphore::new(max_concurrent_hooks)),
            drain_owner:drain_owner.into(),
            next_drain:Arc::new(std::sync::atomic::AtomicU64::new(1)),
        })
    }
    pub fn endpoint(
        &self,
        mut spec: CancelSpec,
        interface: String,
        wait_for_drain: bool,
        drain_ticket: Option<EndpointDrainTicket>,
    ) -> CancelFuture<Value> {
        let this = self.clone();
        let admission=match self.admit_hook() {
            Ok(admission)=>admission,
            Err(error)=>return Box::pin(async move {Err(error)}),
        };
        // The endpoint is accepted before returning its observer. Hook results
        // may carry the exact original physical drain; observer cancellation
        // must not discard that result before its receipt worker owns it.
        let physical_activity=admission.clone();
        let operation=async move {
            let _admission=admission;
            if spec.session_id.is_empty()
                || spec.gc_id.as_deref().unwrap_or("").is_empty()
                || interface.is_empty()
            {
                return Ok(
                    json!({"success":false,"error":"session_id, gc_id and interface are required"}),
                );
            }
            let request = RequestKey::new(&spec.session_id, spec.gc_id.as_ref().unwrap())?;
            let key = HookKey {
                cancel_id: spec.cancel_id.clone(),
                request: request.clone(),
                interface_name: interface.clone(),
            };
            if wait_for_drain {
                let Some(expected) = drain_ticket.as_ref().filter(|ticket|ticket.valid()) else {
                    return Ok(json!({"success":false,"error":"cancel drain ticket required"}));
                };
                let key = (key, expected.generations.clone());
                let drain = this.endpoint_drains.lock().unwrap().get(&key).cloned();
                let Some(drain) = drain else {
                    return Ok(json!({"success":false,"error":"cancel drain status not found"}));
                };
                if drain_ticket.as_ref() != Some(&drain.ticket) {
                    return Ok(json!({"success":false,"error":"cancel drain ticket mismatch"}));
                }
                let wait_budget_s = clamp_cancel_drain_timeout_s(spec.timeout_s);
                let wait_budget = Duration::from_secs_f64(wait_budget_s);
                let mut drain_wait = drain.wait();
                let detail = match omni_native_runtime::io::timeout_future(wait_budget, &mut drain_wait) {
                    Ok(timed) => match timed.await {
                        Ok(Some(detail)) => detail,
                        Ok(None) => "cancel drain worker stopped".into(),
                        Err(_) => {
                            return Ok(json!({
                                "cancel_protocol": 1,
                                "success": false,
                                "error": format!("cancel drain wait timed out after {wait_budget_s:.1}s"),
                                "cancelled_gc_ids": [request.gc_id()],
                                "accepted": true,
                                "drained": false,
                                "physical_drain": {"ticket": drain.ticket, "state": "failed"},
                            }));
                        }
                    },
                    Err(_) => drain_wait
                        .await
                        .unwrap_or_else(|| "cancel drain worker stopped".into()),
                };
                {
                    let mut drains = this.endpoint_drains.lock().unwrap();
                    if drains
                        .get(&key)
                        .is_some_and(|entry| Arc::ptr_eq(entry, &drain))
                    {
                        drains.remove(&key);
                    }
                }
                let failure = drain.hook_failure.clone().into_iter().chain((!detail.is_empty()).then_some(detail.clone())).collect::<Vec<_>>().join("; ");
                return Ok(json!({"cancel_protocol":1,"success":failure.is_empty(),"error":failure,"cancelled_gc_ids":[request.gc_id()],
                    "accepted":true,"drained":detail.is_empty(),
                    "physical_drain":{"ticket":drain.ticket,"state":if detail.is_empty(){"drained"}else{"failed"}}}));
            }
            let context = InterfaceCancelContext {
                request: request.clone(),
                cancel_id: spec.cancel_id.clone(),
                reason: spec.reason.clone(),
                release_session: spec.release_session,
                role: this.role.to_string(),
                interface_name: interface,
                node_keys: vec![],
                activation_ids: vec![],
                dp_indices: vec![],
            };
            let EndpointHookOutcome {active, hook, physical, generations} = match this.invoke_endpoint_hook(context,_admission.clone()).await {
                Ok(result) => result,
                Err(error) => return Ok(json!({"success":false,"error":error.to_string()})),
            };
            let key = (key, generations.clone());
            let active = active || physical.is_some();
            let hook_failure = match hook {
                Ok(hook) if hook.ok() => None,
                Ok(hook) => Some(format!("RuntimeError: {}",if hook.detail.is_empty(){"cancel hook failed"}else{&hook.detail})),
                Err(error) => Some(error.to_string()),
            };
            // Unknown hook errors cannot manufacture a physical receipt.
            if hook_failure.is_some() && physical.is_none() {
                return Ok(json!({"success":false,"error":hook_failure}));
            }
            let mut ticket = None;
            if active {
                let drain = {
                    let mut drains = this.endpoint_drains.lock().unwrap();
                    if let Some(drain) = drains.get(&key) {
                        ticket = Some(drain.ticket.clone());
                        None
                    } else {
                        let sequence = this.next_drain.try_update(std::sync::atomic::Ordering::Relaxed,std::sync::atomic::Ordering::Relaxed,|id|id.checked_add(1))
                            .map_err(|_|Error::Runtime("cancel drain ticket exhausted".into()))?;
                        let value = EndpointDrainTicket {version:1,owner:this.drain_owner.to_string(),sequence,generations};
                        ticket = Some(value.clone());
                        let drain = Arc::new(EndpointDrain::new(value, hook_failure.clone()));
                        drains.insert(key.clone(), drain.clone());
                        Some(drain)
                    }
                };
                if let Some(drain) = drain {
                    spec.wait = true;
                    let driver = this.driver.clone();
                    let entries = Arc::downgrade(&this.endpoint_drains);
                    let retained = Arc::downgrade(&drain);
                    let timer = this.timer.clone();
                    let admission=_admission.clone();
                    let rejected = drain.clone();
                    let rejected_key = key.clone();
                    if let Err(error) = crate::support::task::Task::try_spawn_background(async move {
                        let _admission=admission;
                        let drain_timeout_s = clamp_cancel_drain_timeout_s(spec.timeout_s);
                        let drain_timeout = Duration::from_secs_f64(drain_timeout_s);
                        // Capture both Future construction and polling panics.
                        // Every accepted receipt must reach a physical outcome.
                        let mut body = Box::pin(crate::support::task::catch_result(
                            async move { match physical {Some(future)=>future.await,None=>driver.cancel_endpoint_local(spec).await} },
                            "cancel endpoint drain panicked",
                        ));
                        let detail = match omni_native_runtime::io::timeout_future(drain_timeout, &mut body) {
                            Ok(timed) => match timed.await {
                                Ok(result) => result.err().map(|error| error.to_string()).unwrap_or_default(),
                                Err(_) => format!(
                                    "cancel endpoint physical drain timed out after {drain_timeout_s:.1}s"
                                ),
                            },
                            Err(_) => body.await.err().map(|error| error.to_string()).unwrap_or_default(),
                        };
                        drain.complete(detail);
                        timer.expire(
                            Duration::from_secs(crate::hyperparams::roles::CANCEL_ENDPOINT_DRAIN_EXPIRE_S),
                            move || {
                            let (Some(entries), Some(retained)) =
                                (entries.upgrade(), retained.upgrade())
                            else {
                                return;
                            };
                            let mut entries = entries.lock().unwrap();
                            if entries
                                .get(&key)
                                .is_some_and(|entry| Arc::ptr_eq(entry, &retained))
                            {
                                entries.remove(&key);
                            }
                        });
                    }) {
                        rejected.complete(error.into());
                        this.forget_endpoint_drain(&rejected_key, &rejected);
                        return Err(Error::Runtime(error.into()));
                    }
                }
            }
            Ok(
                json!({"cancel_protocol":1,"success":hook_failure.is_none(),"error":hook_failure,"cancelled_gc_ids":if active{vec![request.gc_id()]}else{vec![]},"accepted":active,"drain_pending":active,
                    "physical_drain":ticket.map(|ticket|json!({"ticket":ticket,"state":"pending"}))}),
            )
        };
        // A drain-status read observes an already-owned physical worker. Its
        // cancellation must not consume that worker's receipt in the background.
        if wait_for_drain { return Box::pin(operation); }
        let completion=Self::io_owned(physical_activity,operation);
        Box::pin(async move {completion.await.ok_or_else(||Error::Runtime("cancel endpoint physical owner stopped".into()))?})
    }
    fn forget_endpoint_drain(&self, key: &EndpointDrainKey, expected: &Arc<EndpointDrain>) {
        let removed = {
            let mut drains = self.endpoint_drains.lock().unwrap();
            if drains.get(key).is_some_and(|actual| Arc::ptr_eq(actual, expected)) {
                drains.remove(key)
            } else { None }
        };
        // A concurrent status reader may already have retired this receipt;
        // never remove a newer owner admitted with the same protocol key.
        drop(removed);
    }
    pub fn stop(&self)->Result<()> {self.active.stop().map_err(Error::Runtime)}
    pub fn wait_closed(&self)->Result<omni_native_runtime::promise::Promise<()>> {
        self.active.drained().map_err(Error::Runtime)
    }
    pub fn endpoint_drain_count(&self) -> usize {
        self.endpoint_drains.lock().unwrap().len()
    }
    pub fn endpoint_tasks(&self) -> Vec<Promise<String>> {
        let drains = self
            .endpoint_drains
            .lock()
            .unwrap()
            .values()
            .filter(|drain| drain.state.lock().unwrap().detail.is_none())
            .cloned()
            .collect::<Vec<_>>();
        drains.into_iter().map(|drain| drain.wait()).collect()
    }
    pub(crate) fn admit_hook(&self) -> Result<Arc<omni_native_runtime::activity::Activity>> {
        self.active.enter().map(Arc::new).map_err(Error::Runtime)
    }
    #[cfg(test)]
    fn io<T: Send + 'static>(&self, operation: impl Future<Output=Result<T>> + Send + 'static) -> Promise<Result<T>> {
        match self.admit_hook() {
            Ok(activity)=>Self::io_owned(activity,operation),
            Err(error)=>{let (ready,future)=promise();ready.resolve(Err(error));future},
        }
    }
    pub(crate) fn io_owned<T: Send + 'static>(activity:Arc<omni_native_runtime::activity::Activity>,
        operation:impl Future<Output=Result<T>> + Send + 'static)->Promise<Result<T>> {
        let (ready,future)=promise();
        let _=crate::support::task::Task::try_spawn_background(async move {
            let _activity=activity;
            let result=crate::support::task::catch_result(operation,"cancel I/O operation panicked").await;
            ready.resolve(result);
        });
        future
    }
    #[cfg(test)]
    fn invoke_hook(&self,context:InterfaceCancelContext,endpoint:bool)->CancelFuture<(bool,HookResult)> {
        match self.admit_hook() {
            Ok(activity)=>self.invoke_hook_owned(context,endpoint,activity),
            Err(error)=>Box::pin(async move {Err(error)}),
        }
    }
    fn invoke_hook_owned(&self,context:InterfaceCancelContext,endpoint:bool,
        activity:Arc<omni_native_runtime::activity::Activity>)->CancelFuture<(bool,HookResult)> {
        let driver=self.driver.clone();let slots=self.hook_slots.clone();let accepted=activity.clone();
        let completion=Self::io_owned(activity,async move {
            let _slot = acquire_hook_slot(&slots, "cancel hook slot wait").await?;
            if endpoint {
                let outcome=driver.endpoint_hook_owned_with_activity(context,accepted).await?;
                Ok((outcome.active,outcome.hook?))
            } else {
                driver.local_hook_with_activity(context,accepted).await.map(|result|(true,result))
            }
        });
        Box::pin(async move {completion.await.ok_or_else(||Error::Runtime("cancel hook owner closed".into()))?})
    }
    fn invoke_endpoint_hook(&self,context:InterfaceCancelContext,
        activity:Arc<omni_native_runtime::activity::Activity>)->CancelFuture<EndpointHookOutcome> {
        let driver=self.driver.clone();let slots=self.hook_slots.clone();let accepted=activity.clone();
        let completion=Self::io_owned(activity,async move {
            let _slot = acquire_hook_slot(&slots, "cancel endpoint hook slot wait").await?;
            driver.endpoint_hook_owned_with_activity(context,accepted).await
        });
        Box::pin(async move {completion.await.ok_or_else(||Error::Runtime("cancel hook owner closed".into()))?})
    }
    async fn prepare(&self, spec: &CancelSpec) -> Result<Plan> {
        let mut ids = BTreeSet::new();
        if let Some(registry) = &self.registry {
            ids.extend(registry.graph_calls(&spec.session_id, spec.gc_id.as_deref()).await?);
        }
        for request in self
            .driver
            .local_requests(&spec.session_id, spec.gc_id.as_deref())?
        {
            if request.session_id() == spec.session_id
                && spec.gc_id.as_deref().is_none_or(|gc| request.gc_id() == gc)
            {
                ids.insert(request.gc_id().to_owned());
            }
        }
        let resident=if spec.release_session {
            if let Some(registry)=&self.registry {registry.resident_interfaces(&spec.session_id,spec.gc_id.as_deref()).await?} else {vec![]}
        } else {vec![]};
        for endpoint in &resident {if let Some(gc)=endpoint.get("gc_id").and_then(Value::as_str) {ids.insert(gc.into());}}
        if ids.is_empty() {
            return Ok(Plan {
                ids: vec![],
                local: vec![],
                remote: vec![],
            });
        }
        let targets: Vec<_> = ids.iter().cloned().collect();
        let endpoints = if let Some(registry) = &self.registry {
            registry.mark(&spec.session_id, &targets).await?;
            registry.interfaces(&spec.session_id, spec.gc_id.as_deref()).await?
        } else {
            vec![]
        };
        let mut dedup = IndexMap::new();
        for raw in endpoints.into_iter().chain(resident) {
            if let Some(endpoint) = CancelEndpoint::from_value(raw)? {
                if ids.contains(&endpoint.gc_id) {
                    dedup.insert(endpoint.key(), endpoint);
                }
            }
        }
        let (mut local, mut remote) = (vec![], vec![]);
        for endpoint in dedup.into_values() {
            if endpoint.ip == self.local_ip.as_ref() && endpoint.port == self.local_port {
                local.push(endpoint);
            } else {
                remote.push(endpoint);
            }
        }
        Ok(Plan {
            ids: targets,
            local,
            remote,
        })
    }
    pub fn cancel(&self, mut spec: CancelSpec) -> CancelFuture<CancelReceipt> {
        let this = self.clone();
        let admission=match self.admit_hook() {
            Ok(admission)=>admission,
            Err(error)=>return Box::pin(async move {Err(error)}),
        };
        // Discovery can suspend after publishing cancellation metadata. Keep
        // the full accepted transition to dispatch alive if its observer goes
        // away, including during shutdown. All phases share this one activity.
        let completion=Self::io_owned(admission.clone(),async move {
            let _admission=admission;
            spec.validate()?;
            let mut deadline =
                this.timer
                    .deadline(crate::support::deadline::duration_from_seconds(
                        spec.timeout_s,
                    )?)?;
            let preparing = this.clone();
            let preparing_spec = spec.clone();
            let mut prepare_op = Self::io_owned(_admission.clone(),async move {preparing.prepare(&preparing_spec).await});
            let plan = std::future::poll_fn(|cx| {
                if Pin::new(&mut deadline.future).poll(cx).is_ready() {
                    return Poll::Ready(Err(Error::RpcTimeout(format!(
                        "cancel timed out during discovery after {}s: session_id={:?}, gc_id={:?}, cancel_id={:?}, wait={}",
                        spec.timeout_s,spec.session_id,spec.gc_id,spec.cancel_id,if spec.wait{"True"}else{"False"},
                    ))));
                }
                match Pin::new(&mut prepare_op).poll(cx) {
                    Poll::Ready(Some(result))=>Poll::Ready(result),
                    Poll::Ready(None)=>Poll::Ready(Err(Error::Runtime("cancel preparation owner closed".into()))),
                    Poll::Pending=>Poll::Pending,
                }
            }).await?;
            if plan.ids.is_empty() {
                return Ok(CancelReceipt {
                    cancel_id: spec.cancel_id,
                    state: CancelReceiptState::NotFound,
                    target_gc_ids: vec![],
                    expected_instances: vec![],
                    acked_instances: vec![],
                    failures: IndexMap::new(),
                });
            }
            let ids = plan.ids.clone();
            let dispatch_owner=this.clone();let dispatch_spec=spec.clone();let accepted=_admission.clone();
            // A deadline abandons only this observer. Original hook, local
            // cleanup and accepted remote receipts keep the same physical body.
            let mut dispatch=Self::io_owned(_admission.clone(),async move {dispatch_owner.dispatch(dispatch_spec,plan,accepted).await});
            std::future::poll_fn(move |cx| {
                if Pin::new(&mut deadline.future).poll(cx).is_ready() {
                    return Poll::Ready(Err(Error::RpcTimeout(format!(
                        "cancel timed out after {}s: session_id={:?}, gc_ids={:?}, cancel_id={:?}, wait={}",
                        spec.timeout_s,spec.session_id,ids,spec.cancel_id,if spec.wait{"True"}else{"False"},
                    ))));
                }
                match Pin::new(&mut dispatch).poll(cx) {
                    Poll::Ready(Some(result))=>Poll::Ready(result),
                    Poll::Ready(None)=>Poll::Ready(Err(Error::Runtime("cancel dispatch physical owner stopped".into()))),
                    Poll::Pending=>Poll::Pending,
                }
            }).await
        });
        Box::pin(async move {completion.await.ok_or_else(||Error::Runtime("cancel physical owner stopped".into()))?})
    }
    async fn dispatch(&self, spec: CancelSpec, plan: Plan,activity:Arc<omni_native_runtime::activity::Activity>) -> Result<CancelReceipt> {
        let mut expected = vec![];
        let mut acked = vec![];
        let mut failures = IndexMap::new();
        let mut local_hooks = vec![];
        for endpoint in &plan.local {
            expected.push(endpoint.label.clone());
            let context = InterfaceCancelContext {
                request: RequestKey::new(&spec.session_id, &endpoint.gc_id)?,
                cancel_id: spec.cancel_id.clone(),
                reason: spec.reason.clone(),
                release_session: spec.release_session,
                role: self.role.to_string(),
                interface_name: endpoint.interface.clone(),
                node_keys: vec![],
                activation_ids: vec![],
                dp_indices: vec![],
            };
            let hook = self.invoke_hook_owned(context, false,activity.clone());
            local_hooks.push(Box::pin(async move { hook.await.map(|(_, result)| result) }) as CancelFuture<HookResult>);
        }
        let mut remote_hooks = vec![];
        for endpoint in &plan.remote {
            expected.push(endpoint.label.clone());
            remote_hooks.push(self.remote_call_owned(endpoint.clone(), spec.clone(), None,activity.clone()));
        }
        // Fan out local and remote cancel hooks concurrently before owner fence.
        let (local_results, remote_results) = tokio::join!(join_all(local_hooks), join_all(remote_hooks));
        for (endpoint, result) in plan.local.iter().zip(local_results) {
            match result {
                Ok(result) if result.ok() => acked.push(endpoint.label.clone()),
                Ok(result) => {
                    failures.insert(
                        endpoint.label.clone(),
                        format!("RuntimeError: {}", result.detail),
                    );
                }
                Err(error) => {
                    failures.insert(endpoint.label.clone(), error.to_string());
                }
            }
        }
        let mut accepted = vec![];
        for (endpoint, result) in plan.remote.iter().zip(remote_results) {
            match result.and_then(|value| parse_endpoint_ack(value, None)) {
                Ok(ack) => {
                    match ack.business {
                        Ok(()) => acked.push(endpoint.label.clone()),
                        Err(error) => {failures.insert(endpoint.label.clone(),error.to_string());},
                    }
                    if let Some((ticket, state)) = ack.physical {
                        if state == "pending" {accepted.push((endpoint.clone(),ticket));}
                        else if state == "failed" {failures.insert(endpoint.label.clone(),"remote physical cleanup failed".into());}
                    }
                }
                Err(error) => {
                    failures.insert(endpoint.label.clone(), error.to_string());
                }
            }
        }
        // Hooks have reached every discovered endpoint before the owner can
        // close active windows or wait for remote work/finalizers.
        if let Err(error)=self.driver.cancel_local(spec.clone()).await {
            // A local cleanup failure cannot abandon already accepted remote
            // physical drains. Preserve every outcome in the same receipt.
            failures.insert(format!("{}@{}:{}/__owner__",self.role,self.local_ip,self.local_port),error.to_string());
        }
        if spec.wait {
            let futures = accepted
                .iter()
                .map(|(endpoint,ticket)| self.remote_call_owned(endpoint.clone(), spec.clone(), Some(ticket.clone()),activity.clone()))
                .collect();
            for ((endpoint,ticket), result) in accepted.iter().zip(join_all(futures).await) {
                match result.and_then(|value|parse_endpoint_ack(value,Some(ticket))) {
                    Ok(ack) => {
                        if let Err(error) = ack.business {failures.insert(endpoint.label.clone(),error.to_string());}
                        if ack.physical.as_ref().is_none_or(|(_,state)|state!="drained") {
                            failures.entry(endpoint.label.clone()).and_modify(|detail|detail.push_str("; remote physical drain unconfirmed"))
                                .or_insert_with(||"remote physical drain unconfirmed".into());
                        }
                    },
                    Err(error) => {failures.insert(endpoint.label.clone(),error.to_string());},
                }
            }
        }
        if spec.release_session && spec.gc_id.is_none() {
            let only_unreachable = failures.values().all(|msg| {
                msg.contains("unreachable") || msg.contains("Connection refused")
            });
            if failures.is_empty() || only_unreachable {
                if let Some(registry) = &self.registry {
                    let _ = registry.remove_resident_session(&spec.session_id).await;
                }
            }
        }
        Ok(CancelReceipt {
            cancel_id: spec.cancel_id,
            state: if !failures.is_empty() {
                CancelReceiptState::Partial
            } else if spec.wait {
                CancelReceiptState::Drained
            } else {
                CancelReceiptState::Accepted
            },
            target_gc_ids: plan.ids,
            expected_instances: expected,
            acked_instances: acked,
            failures,
        })
    }
    #[cfg(test)]
    fn remote_call(
        &self,
        endpoint: CancelEndpoint,
        spec: CancelSpec,
        drain: Option<EndpointDrainTicket>,
    ) -> CancelFuture<Value> {
        match self.admit_hook() {
            Ok(activity)=>self.remote_call_owned(endpoint,spec,drain,activity),
            Err(error)=>Box::pin(async move {Err(error)}),
        }
    }
    fn remote_call_owned(&self,endpoint:CancelEndpoint,spec:CancelSpec,drain:Option<EndpointDrainTicket>,activity:Arc<omni_native_runtime::activity::Activity>)->CancelFuture<Value> {
        let remote = self.remote.clone();
        let registry = self.registry.clone();
        let local_ip = self.local_ip.clone();
        let future = Self::io_owned(activity, async move {
            let mut rpc_future = remote.call(&endpoint, &spec, drain.as_ref());
            let ipc_probe_path = if endpoint.ip == local_ip.as_ref() && !endpoint.ipc_path.is_empty() {
                Some(endpoint.ipc_path.trim_start_matches("ipc://").to_owned())
            } else {
                None
            };
            let tcp_probe_addr = if endpoint.ip != local_ip.as_ref() || endpoint.ipc_path.is_empty() {
                format!("{}:{}", endpoint.ip, endpoint.port)
                    .parse::<std::net::SocketAddr>()
                    .ok()
            } else {
                None
            };
            let monitor_liveness = registry.is_some() || tcp_probe_addr.is_some() || ipc_probe_path.is_some();
            if !monitor_liveness {
                return rpc_future.await;
            }
            let probe_interval = Duration::from_millis(
                crate::hyperparams::roles::CANCEL_REMOTE_PROBE_INTERVAL_MS,
            );
            let mut consecutive_dead = 0u8;
            loop {
                match omni_native_runtime::io::timeout_future(probe_interval, &mut rpc_future) {
                    Ok(timed) => match timed.await {
                        Ok(result) => return result,
                        Err(_) => {
                            let mut peer_dead = false;
                            #[cfg(unix)]
                            if let Some(ref sock_path) = ipc_probe_path {
                                if let Err(io_err) = std::os::unix::net::UnixStream::connect(sock_path) {
                                    if matches!(
                                        io_err.kind(),
                                        std::io::ErrorKind::NotFound
                                            | std::io::ErrorKind::ConnectionRefused
                                    ) {
                                        peer_dead = true;
                                    }
                                }
                            }
                            if let Some(addr) = tcp_probe_addr {
                                if let Err(io_err) = omni_native_runtime::io::tcp::connect(
                                    addr,
                                    Duration::from_millis(500),
                                )
                                .await
                                {
                                    if matches!(
                                        io_err.kind(),
                                        std::io::ErrorKind::ConnectionRefused
                                            | std::io::ErrorKind::HostUnreachable
                                            | std::io::ErrorKind::NetworkUnreachable
                                            | std::io::ErrorKind::AddrNotAvailable
                                    ) {
                                        peer_dead = true;
                                    }
                                }
                            }
                            if !peer_dead {
                                if let Some(discovery) = &registry {
                                    if matches!(discovery.endpoint_alive(&endpoint).await, Ok(Some(false))) {
                                        peer_dead = true;
                                    }
                                }
                            }
                            if peer_dead {
                                consecutive_dead = consecutive_dead.saturating_add(1);
                                if consecutive_dead >= 2 {
                                    return Err(Error::RpcConnection(format!(
                                        "cancel endpoint {} became unreachable while awaiting reply",
                                        endpoint.label
                                    )));
                                }
                            } else {
                                consecutive_dead = 0;
                            }
                        }
                    },
                    Err(_) => return rpc_future.await,
                }
            }
        });
        Box::pin(async move {
            future
                .await
                .ok_or_else(|| Error::Runtime("cancel RPC owner closed".into()))?
        })
    }
}
fn response_body(mut response: Value) -> Result<Value> {
    if response
        .as_object()
        .is_some_and(|object| object.keys().all(|key| key == "result" || key == "error"))
    {
        if response
            .get("error")
            .is_some_and(crate::observability::config::value_truthy)
        {
            return Err(Error::Runtime(format!(
                "RuntimeError: {}",
                response["error"]
                    .as_str()
                    .unwrap_or("cancel endpoint rejected request")
            )));
        }
        response = response
            .get_mut("result")
            .map(Value::take)
            .unwrap_or(Value::Null);
    }
    Ok(response)
}
fn parse_ack(response: Value) -> Result<bool> {
    let response = response_body(response)?;
    if !response
        .get("success")
        .is_some_and(crate::observability::config::value_truthy)
    {
        return Err(Error::Runtime(format!(
            "RuntimeError: {}",
            response
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or(if response.is_object() {
                    "cancel endpoint rejected request"
                } else {
                    "invalid cancel endpoint response"
                })
        )));
    }
    Ok(response.get("drain_pending") == Some(&Value::Bool(true)))
}
struct EndpointAck {
    business: Result<()>,
    physical: Option<(EndpointDrainTicket, String)>,
}
fn parse_endpoint_ack(response: Value, expected: Option<&EndpointDrainTicket>) -> Result<EndpointAck> {
    let response = response_body(response)?;
    let business = parse_ack(response.clone()).map(|_|());
    if response.get("cancel_protocol") != Some(&json!(1)) {
        return match business {
            Err(error) => Err(error),
            Ok(()) => Err(Error::Protocol("cancel endpoint has no confirmed physical-drain protocol".into())),
        };
    }
    let physical = match response.get("physical_drain").filter(|value|!value.is_null()) {
        Some(value) => {
            let ticket: EndpointDrainTicket = serde_json::from_value(value.get("ticket").cloned().unwrap_or(Value::Null))
                .map_err(|error|Error::Protocol(format!("invalid cancel drain ticket: {error}")))?;
            if !ticket.valid() || expected.is_some_and(|expected|expected!=&ticket) {
                return Err(Error::Protocol("cancel drain ticket mismatch".into()));
            }
            let state = value.get("state").and_then(Value::as_str).unwrap_or("");
            if !matches!(state,"pending"|"drained"|"failed") || (expected.is_some() && state=="pending") {
                return Err(Error::Protocol("unconfirmed cancel drain state".into()));
            }
            Some((ticket,state.into()))
        },
        None if expected.is_none() && response.get("accepted")==Some(&Value::Bool(false))
            && response.get("drain_pending")==Some(&Value::Bool(false)) => None,
        None => return Err(Error::Protocol("cancel endpoint omitted its physical drain receipt".into())),
    };
    Ok(EndpointAck {business,physical})
}
async fn join_all<T: Send + 'static>(futures: Vec<CancelFuture<T>>) -> Vec<Result<T>> {
    let count = futures.len();
    let mut futures: Vec<_> = futures.into_iter().map(Some).collect();
    let mut results: Vec<Option<Result<T>>> = (0..count).map(|_| None).collect();
    std::future::poll_fn(move |cx| {
        for index in 0..count {
            if let Some(future) = &mut futures[index] {
                if let Poll::Ready(result) = future.as_mut().poll(cx) {
                    results[index] = Some(result);
                    futures[index] = None;
                }
            }
        }
        if futures.iter().all(Option::is_none) {
            Poll::Ready(
                results
                    .iter_mut()
                    .map(|result| result.take().unwrap())
                    .collect(),
            )
        } else {
            Poll::Pending
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::super::cancellation::HookOutcome;
    use super::*;
    fn ticket(ack: &Value) -> EndpointDrainTicket { serde_json::from_value(ack["physical_drain"]["ticket"].clone()).unwrap() }
    #[test]
    fn cancellation_ack_keeps_python_truthiness_and_exact_drain_flag() {
        for error in [
            Value::Null,
            json!(false),
            json!(0),
            json!(0.0),
            json!(-0.0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            assert!(!parse_ack(json!({"result": {"success": true}, "error": error})).unwrap());
        }
        for success in [
            json!(true),
            json!(1),
            json!("accepted"),
            json!([1]),
            json!({"accepted": true}),
        ] {
            assert!(!parse_ack(json!({"success": success, "drain_pending": 1})).unwrap());
            assert!(parse_ack(json!({"success": success, "drain_pending": true})).unwrap());
        }
        assert!(parse_ack(json!({"success": false})).is_err());
        assert!(parse_ack(json!({"result": {"success": true}, "error": "failed"})).is_err());
    }
    #[test]
    fn failed_hook_and_physical_receipt_are_independent_and_legacy_is_not_proof() {
        let ticket = EndpointDrainTicket {version:1,owner:"original-boot".into(),sequence:7,generations:vec!["work-generation".into()]};
        let ack = parse_endpoint_ack(json!({"cancel_protocol":1,"success":false,"error":"business failed",
            "accepted":true,"drain_pending":true,"physical_drain":{"ticket":ticket,"state":"pending"}}),None).unwrap();
        assert!(ack.business.unwrap_err().to_string().contains("business failed"));
        assert_eq!(ack.physical,Some((ticket.clone(),"pending".into())));
        assert!(parse_endpoint_ack(json!({"success":true,"drain_pending":true}),None).is_err());
        assert!(parse_endpoint_ack(json!({"cancel_protocol":1,"success":true,"drain_pending":true}),None).is_err());
        let mut foreign=ticket.clone();foreign.generations=vec!["new-work".into()];
        assert!(parse_endpoint_ack(json!({"cancel_protocol":1,"success":true,
            "physical_drain":{"ticket":foreign,"state":"drained"}}),Some(&ticket)).is_err());
        assert!(parse_endpoint_ack(json!({"cancel_protocol":1,"success":true,
            "physical_drain":{"ticket":ticket,"state":"pending"}}),Some(&ticket)).is_err());
    }
    #[test]
    fn same_external_cancel_key_keeps_distinct_original_generation_drains() {
        struct Scoped {completions:Mutex<Vec<(String,Promise<Result<()>>)>>}
        impl CancelDriver for Scoped {
            fn local_requests(&self,_:&str,_:Option<&str>)->Result<Vec<RequestKey>> {Ok(vec![])}
            fn local_hook(&self,_:InterfaceCancelContext)->CancelFuture<HookResult> {unreachable!()}
            fn cancel_local(&self,_:CancelSpec)->CancelFuture<()> {panic!("must use the original native scope")}
            fn endpoint_hook_owned(&self,_:InterfaceCancelContext)->CancelFuture<EndpointHookOutcome> {
                let (generation,done)=self.completions.lock().unwrap().remove(0);
                Box::pin(async move {Ok(EndpointHookOutcome {active:true,
                    hook:Err(Error::Runtime("business hook failed".into())),generations:vec![generation],
                    physical:Some(Box::pin(async move {done.await.unwrap()}))})})
            }
        }
        let (first_done,first)=promise();let (second_done,second)=promise();
        let coordinator=CancelCoordinator::new("worker".into(),"local".into(),123,None,
            Arc::new(Scoped {completions:Mutex::new(vec![("first".into(),first),("second".into(),second)])}),
            Arc::new(Remote {log:Arc::default()})).unwrap();
        let mut spec=spec(true);spec.gc_id=Some("gc".into());
        let first=wait(coordinator.endpoint(spec.clone(),"run".into(),false,None)).unwrap();
        let second=wait(coordinator.endpoint(spec.clone(),"run".into(),false,None)).unwrap();
        assert!(!first["success"].as_bool().unwrap());
        assert_ne!(ticket(&first),ticket(&second));
        assert_eq!(coordinator.endpoint_drain_count(),2);
        let mut wrong=ticket(&first);wrong.owner="different-boot".into();
        let rejected=wait(coordinator.endpoint(spec.clone(),"run".into(),true,Some(wrong))).unwrap();
        assert_eq!(rejected["error"],"cancel drain ticket mismatch");
        first_done.resolve(Ok(()));
        let first_status=wait(coordinator.endpoint(spec.clone(),"run".into(),true,Some(ticket(&first)))).unwrap();
        assert_eq!(first_status["drained"],true);
        assert_eq!(first_status["success"],false,"physical drain must preserve business failure");
        assert_eq!(coordinator.endpoint_drain_count(),1);
        let new_owner=coordinator.endpoint_drains.lock().unwrap().values().next().unwrap().clone();
        assert!(new_owner.state.lock().unwrap().detail.is_none(),"old status completed the replacement");
        second_done.resolve(Ok(()));
        let second_status=wait(coordinator.endpoint(spec,"run".into(),true,Some(ticket(&second)))).unwrap();
        assert_eq!(second_status["drained"],true);
        assert_eq!(coordinator.endpoint_drain_count(),0);
    }
    #[test]
    fn hook_budget_is_role_wide_and_retained_until_physical_completion() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Limited {
            entered: mpsc::Sender<(String, Resolver<()>)>,
            running: Arc<AtomicUsize>, peak: Arc<AtomicUsize>,
        }
        impl CancelDriver for Limited {
            fn local_requests(&self, _: &str, _: Option<&str>) -> Result<Vec<RequestKey>> {Ok(vec![])}
            fn local_hook(&self, context: InterfaceCancelContext) -> CancelFuture<HookResult> {
                let (release, completion)=promise();
                let active=self.running.fetch_add(1,Ordering::SeqCst)+1;
                self.peak.fetch_max(active,Ordering::SeqCst);
                self.entered.send((context.cancel_id,release)).unwrap();
                let running=self.running.clone();
                Box::pin(async move {
                    completion.await.expect("test callback released");
                    running.fetch_sub(1,Ordering::SeqCst);
                    Ok(HookResult {outcome:HookOutcome::Succeeded,detail:String::new()})
                })
            }
            fn cancel_local(&self, _: CancelSpec)->CancelFuture<()> {Box::pin(async {Ok(())})}
        }
        let (entered, entry)=mpsc::channel();
        let running=Arc::new(AtomicUsize::new(0));let peak=Arc::new(AtomicUsize::new(0));
        let driver=Arc::new(Limited {entered,running:running.clone(),peak:peak.clone()});
        let coordinator=CancelCoordinator::new_with_hook_limit("role".into(),"local".into(),123,None,
            driver,Arc::new(Remote {log:Arc::default()}),2).unwrap();
        let context=|id:&str|InterfaceCancelContext {
            request:RequestKey::new("s",id).unwrap(),cancel_id:id.into(),reason:"cancelled".into(),
            release_session:false,role:"role".into(),interface_name:"run".into(),
            node_keys:vec![],activation_ids:vec![],dp_indices:vec![],
        };
        let first=coordinator.invoke_hook(context("first"),false);
        let (_,release_first)=entry.recv_timeout(Duration::from_secs(2)).unwrap();
        let second=coordinator.clone().invoke_hook(context("second"),true);
        let (_,release_second)=entry.recv_timeout(Duration::from_secs(2)).unwrap();
        let third=coordinator.clone().invoke_hook(context("third"),false);
        drop(first); // RPC timeout/drop is only observation cancellation.
        assert!(entry.recv_timeout(Duration::from_millis(20)).is_err());
        assert_eq!(running.load(Ordering::SeqCst),2);
        release_first.resolve(());
        let (id,release_third)=entry.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(id,"third");assert_eq!(peak.load(Ordering::SeqCst),2);
        release_second.resolve(());release_third.resolve(());
        omni_native_runtime::task::block_on(second).unwrap();
        omni_native_runtime::task::block_on(third).unwrap();
        coordinator.stop().unwrap();coordinator.wait_closed().unwrap().blocking_wait().unwrap();
        assert_eq!(running.load(Ordering::SeqCst),0);
    }
    #[test]
    fn zero_cancel_hook_capacity_is_rejected() {
        assert!(CancelCoordinator::new_with_hook_limit("role".into(),"local".into(),123,None,
            Arc::new(PanickingEndpoint {during_creation:false}),
            Arc::new(Remote {log:Arc::default()}),0).is_err());
    }
    struct PanickingEndpoint { during_creation: bool }
    impl CancelDriver for PanickingEndpoint {
        fn local_requests(&self, _: &str, _: Option<&str>) -> Result<Vec<RequestKey>> { Ok(vec![]) }
        fn local_hook(&self, _: InterfaceCancelContext) -> CancelFuture<HookResult> {
            Box::pin(async { Ok(HookResult { outcome: HookOutcome::Succeeded, detail: String::new() }) })
        }
        fn cancel_local(&self, _: CancelSpec) -> CancelFuture<()> {
            assert!(!self.during_creation, "drain constructor panicked");
            Box::pin(async { panic!("drain future panicked") })
        }
    }
    async fn check_panicking_endpoint(during_creation: bool) {
        let coordinator = CancelCoordinator::new("worker".into(), "local".into(), 123, None,
            Arc::new(PanickingEndpoint { during_creation }),
            Arc::new(Remote { log: Arc::default() })).unwrap();
        let mut spec = spec(true); spec.gc_id = Some("gc".into());
        let ack = coordinator.endpoint(spec.clone(), "run".into(), false, None).await.unwrap();
        assert_eq!(ack["drain_pending"], true);
        let status = tokio::time::timeout(Duration::from_millis(200),
            coordinator.endpoint(spec, "run".into(), true, Some(ticket(&ack)))).await
            .expect("panic stranded the physical drain receipt").unwrap();
        assert_eq!(status["success"], false);
        assert!(status["error"].as_str().unwrap().contains("panicked"));
        assert_eq!(coordinator.endpoint_drain_count(), 0);
        coordinator.stop().unwrap();
        tokio::time::timeout(Duration::from_millis(200), coordinator.wait_closed().unwrap())
            .await.expect("panic stranded the coordinator activity");
    }
    #[tokio::test]
    async fn endpoint_constructor_panic_completes_physical_receipt() { check_panicking_endpoint(true).await; }
    #[tokio::test]
    async fn endpoint_future_panic_completes_physical_receipt() { check_panicking_endpoint(false).await; }

    #[tokio::test]
    async fn final_cancel_discovers_resident_interfaces_without_active_graph_calls() {
        struct Resident {
            removed: Arc<Mutex<Vec<String>>>,
        }
        impl CancelDiscovery for Resident {
            fn graph_calls<'a>(&'a self,_:&'a str,_:Option<&'a str>)->CancelIo<'a,Vec<String>> {Box::pin(async {Ok(vec![])})}
            fn interfaces<'a>(&'a self,_:&'a str,_:Option<&'a str>)->CancelIo<'a,Vec<Value>> {Box::pin(async {Ok(vec![])})}
            fn mark<'a>(&'a self,_:&'a str,_:&'a [String])->CancelIo<'a,()> {Box::pin(async {Ok(())})}
            fn resident_interfaces<'a>(&'a self,_:&'a str,gc:Option<&'a str>)->CancelIo<'a,Vec<Value>> {Box::pin(async move {
                Ok(if gc.is_some_and(|gc|gc!="idle") {vec![]} else {vec![json!({"gc_id":"idle","ip":"local","port":123,"interface":"generate"})]})
            })}
            fn remove_resident_session<'a>(&'a self, session: &'a str) -> CancelIo<'a, ()> {
                let removed = self.removed.clone();
                let session = session.to_owned();
                Box::pin(async move {
                    removed.lock().unwrap().push(session);
                    Ok(())
                })
            }
        }
        struct Held;
        impl CancelDriver for Held {
            fn local_requests(&self,_:&str,_:Option<&str>)->Result<Vec<RequestKey>> {Ok(vec![])}
            fn local_hook(&self,context:InterfaceCancelContext)->CancelFuture<HookResult> {Box::pin(async move {
                assert!(context.release_session);assert_eq!(context.request.gc_id(),"idle");
                Ok(HookResult {outcome:HookOutcome::Succeeded,detail:String::new()})
            })}
            fn cancel_local(&self,_:CancelSpec)->CancelFuture<()> {Box::pin(async {Ok(())})}
        }
        let removed = Arc::new(Mutex::new(Vec::new()));
        let coordinator=CancelCoordinator::new("worker".into(),"local".into(),123,Some(Arc::new(Resident { removed: removed.clone() })),Arc::new(Held),Arc::new(Remote {log:Arc::default()})).unwrap();
        assert!(coordinator.cancel(spec(true)).await.unwrap().target_gc_ids.is_empty());
        assert!(removed.lock().unwrap().is_empty());
        let mut final_close=spec(true);final_close.release_session=true;
        assert_eq!(coordinator.cancel(final_close).await.unwrap().target_gc_ids,vec!["idle"]);
        assert_eq!(*removed.lock().unwrap(), vec!["s".to_string()]);
    }

    type Log = Arc<Mutex<Vec<String>>>;
    struct EndpointDriver {
        completion: Mutex<Option<Promise<Result<()>>>>,
        calls: std::sync::atomic::AtomicUsize,
        active: bool,
    }
    impl CancelDriver for EndpointDriver {
        fn local_requests(&self, _: &str, _: Option<&str>) -> Result<Vec<RequestKey>> {
            Ok(vec![])
        }
        fn local_hook(&self, _: InterfaceCancelContext) -> CancelFuture<HookResult> {
            Box::pin(async {
                Ok(HookResult {
                    outcome: HookOutcome::Succeeded,
                    detail: String::new(),
                })
            })
        }
        fn endpoint_hook_owned(
            &self,
            context: InterfaceCancelContext,
        ) -> CancelFuture<EndpointHookOutcome> {
            let active = self.active;
            let hook = self.local_hook(context);
            Box::pin(async move { Ok(EndpointHookOutcome {active, hook:Ok(hook.await?), physical:None, generations:vec![]}) })
        }
        fn cancel_local(&self, spec: CancelSpec) -> CancelFuture<()> {
            assert!(spec.wait);
            assert_eq!(spec.gc_id.as_deref(), Some("gc"));
            self.calls.fetch_add(1, Ordering::Relaxed);
            let ready = self
                .completion
                .lock()
                .unwrap()
                .take()
                .expect("one physical drain");
            Box::pin(async move { ready.await.unwrap() })
        }
    }
    struct Discovery {
        log: Log,
        endpoints: Vec<Value>,
        ids: Vec<String>,
    }
    impl CancelDiscovery for Discovery {
        fn graph_calls<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CancelIo<'a,Vec<String>> {Box::pin(async move {
            self.log.lock().unwrap().push("discover".into());
            Ok(self.ids.clone())
        })}
        fn mark<'a>(&'a self, _: &'a str, ids: &'a [String]) -> CancelIo<'a,()> {Box::pin(async move {
            self.log.lock().unwrap().push(format!("mark:{ids:?}"));
            Ok(())
        })}
        fn interfaces<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CancelIo<'a,Vec<Value>> {Box::pin(async move {
            self.log.lock().unwrap().push("snapshot".into());
            Ok(self.endpoints.clone())
        })}
    }
    struct Driver {
        log: Log,
        requests: Vec<RequestKey>,
        stalled: bool,
    }
    impl CancelDriver for Driver {
        fn local_requests(&self, _: &str, _: Option<&str>) -> Result<Vec<RequestKey>> {
            Ok(self.requests.clone())
        }
        fn local_hook(&self, context: InterfaceCancelContext) -> CancelFuture<HookResult> {
            let log = self.log.clone();
            Box::pin(async move {
                log.lock()
                    .unwrap()
                    .push(format!("local-hook:{}", context.interface_name));
                Ok(HookResult {
                    outcome: HookOutcome::Succeeded,
                    detail: String::new(),
                })
            })
        }
        fn cancel_local(&self, spec: CancelSpec) -> CancelFuture<()> {
            let log = self.log.clone();
            let stalled = self.stalled;
            Box::pin(async move {
                log.lock()
                    .unwrap()
                    .push(format!("local-cancel:{}", spec.wait));
                if stalled {
                    std::future::pending::<()>().await;
                }
                Ok(())
            })
        }
    }
    struct Remote {
        log: Log,
    }
    impl CancelRemote for Remote {
        fn call<'a>(&'a self, endpoint: &'a CancelEndpoint, _: &'a CancelSpec, receipt: Option<&'a EndpointDrainTicket>) -> CancelIo<'a,Value> {Box::pin(async move {
            let drain = receipt.is_some();
            self.log
                .lock()
                .unwrap()
                .push(format!("remote:{}:{drain}", endpoint.interface));
            if endpoint.interface == "bad" {
                return Ok(
                    json!({"result":{"success":false,"error":"SDK abort failed"},"error":null}),
                );
            }
            if drain && endpoint.interface == "drain-error" {
                return Ok(json!({"cancel_protocol":1,"success":false,"error":"physical cleanup failed","accepted":true,"physical_drain":{"ticket":receipt,"state":"failed"}}));
            }
            Ok(
                json!({"result":{"cancel_protocol":1,"success":true,"accepted":endpoint.interface!="gone","drain_pending":!drain && endpoint.interface!="gone",
                    "physical_drain":(endpoint.interface!="gone").then(||json!({"ticket":receipt.cloned().unwrap_or_else(||EndpointDrainTicket {version:1,owner:"test-owner".into(),sequence:1,generations:vec![]}),"state":if drain{"drained"}else{"pending"}}))},"error":null}),
            )
        })}
    }
    fn endpoint(interface: &str, ip: &str, gc: &str) -> Value {
        json!({"role":"worker","ip":ip,"port":123,"gc_id":gc,"interface":interface})
    }
    fn coordinator(
        ids: Vec<String>,
        endpoints: Vec<Value>,
        stalled: bool,
    ) -> (CancelCoordinator, Log) {
        let log = Arc::new(Mutex::new(vec![]));
        let discovery = Arc::new(Discovery {
            log: log.clone(),
            endpoints,
            ids,
        });
        let driver = Arc::new(Driver {
            log: log.clone(),
            requests: vec![
                RequestKey::new("s", "local").unwrap(),
                RequestKey::new("other", "ignored").unwrap(),
            ],
            stalled,
        });
        let remote = Arc::new(Remote { log: log.clone() });
        (
            CancelCoordinator::new(
                "owner".into(),
                "local-ip".into(),
                123,
                Some(discovery),
                driver,
                remote,
            )
            .unwrap(),
            log,
        )
    }
    #[test]
    fn session_cancel_preserves_each_interface_and_graph_call() {
        let (coordinator, log)=coordinator(vec!["g1".into(),"g2".into()],vec![
            endpoint("encode","local-ip","g1"),
            endpoint("generate","local-ip","g1"),
            endpoint("encode","local-ip","g2"),
            endpoint("encode","local-ip","g1"), // Duplicate route only.
            endpoint("decode","remote-ip","g1"),
            endpoint("output","remote-ip","g1"),
        ],false);
        let mut request=spec(false);request.gc_id=None;
        let result=omni_native_runtime::task::block_on(coordinator.cancel(request)).unwrap();
        assert_eq!(result.expected_instances.len(),5);
        assert_eq!(result.acked_instances.len(),5);
        assert!(result.failures.is_empty());
        let log=log.lock().unwrap();
        assert_eq!(log.iter().filter(|entry|entry.as_str()=="local-hook:encode").count(),2);
        for entry in ["local-hook:generate","remote:decode:false","remote:output:false"] {
            assert_eq!(log.iter().filter(|actual|actual.as_str()==entry).count(),1);
        }
    }
    #[test]
    fn shutdown_joins_physical_io_and_rejects_new_unpolled_requests() {
        let (coordinator,_)=coordinator(vec![],vec![],false);
        let unpolled=coordinator.cancel(spec(false));
        let (entered_tx,entered_rx)=std::sync::mpsc::channel();
        let (release_tx,release_rx)=promise();
        let body=coordinator.io(async move {entered_tx.send(()).unwrap();release_rx.await.unwrap();Ok(())});
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        coordinator.stop().unwrap();
        let drained=coordinator.wait_closed().unwrap();
        drop(unpolled);assert!(!drained.is_ready());
        release_tx.resolve(());
        assert!(body.blocking_wait().unwrap().is_ok());
        assert!(drained.blocking_wait().is_some());
        let rejected=omni_native_runtime::task::block_on(coordinator.cancel(spec(false)));
        assert!(rejected.is_err());
    }
    #[test]
    fn native_discovery_mark_survives_observer_drop_and_shutdown_joins_dispatch() {
        struct HeldDiscovery {
            log: Log,
            entered: mpsc::Sender<()>,
            release: Mutex<Option<Promise<()>>>,
        }
        impl CancelDiscovery for HeldDiscovery {
            fn graph_calls<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CancelIo<'a,Vec<String>> {
                Box::pin(async move {self.log.lock().unwrap().push("discover".into());Ok(vec!["gc".into()])})
            }
            fn mark<'a>(&'a self, _: &'a str, _: &'a [String]) -> CancelIo<'a,()> {
                let release=self.release.lock().unwrap().take().unwrap();
                Box::pin(async move {
                    self.log.lock().unwrap().push("mark-start".into());
                    self.entered.send(()).unwrap();release.await.unwrap();
                    self.log.lock().unwrap().push("mark-done".into());Ok(())
                })
            }
            fn interfaces<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CancelIo<'a,Vec<Value>> {
                Box::pin(async move {self.log.lock().unwrap().push("snapshot".into());Ok(vec![])})
            }
        }
        struct HeldDispatch { log:Log, entered:mpsc::Sender<()>, release:Mutex<Option<Promise<()>>> }
        impl CancelDriver for HeldDispatch {
            fn local_requests(&self,_:&str,_:Option<&str>)->Result<Vec<RequestKey>> {Ok(vec![])}
            fn local_hook(&self,_:InterfaceCancelContext)->CancelFuture<HookResult> {unreachable!("no discovered hooks")}
            fn cancel_local(&self,spec:CancelSpec)->CancelFuture<()> {
                let release=self.release.lock().unwrap().take().unwrap();let log=self.log.clone();
                self.entered.send(()).unwrap();
                Box::pin(async move {
                    release.await.unwrap();log.lock().unwrap().push(format!("local-cancel:{}",spec.wait));Ok(())
                })
            }
        }
        let log=Arc::new(Mutex::new(vec![]));
        let (entered,started)=mpsc::channel();let (release,physical)=promise();
        let (dispatch_entered,dispatch_started)=mpsc::channel();let (release_dispatch,dispatch_body)=promise();
        let coordinator=CancelCoordinator::new("owner".into(),"local-ip".into(),123,
            Some(Arc::new(HeldDiscovery {log:log.clone(),entered,release:Mutex::new(Some(physical))})),
            Arc::new(HeldDispatch {log:log.clone(),entered:dispatch_entered,release:Mutex::new(Some(dispatch_body))}),
            Arc::new(Remote {log:log.clone()})).unwrap();
        let mut observer=coordinator.cancel(spec(false));
        let mut context=std::task::Context::from_waker(std::task::Waker::noop());
        assert!(observer.as_mut().poll(&mut context).is_pending());
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        drop(observer);coordinator.stop().unwrap();
        let drained=coordinator.wait_closed().unwrap();
        assert!(!drained.is_ready());
        assert_eq!(*log.lock().unwrap(),vec!["discover","mark-start"]);
        release.resolve(());
        dispatch_started.recv_timeout(Duration::from_secs(2)).expect("observer drop abandoned dispatch after discovery");
        assert!(!drained.is_ready(),"shutdown passed an accepted physical cleanup body");
        release_dispatch.resolve(());assert!(drained.blocking_wait().is_some());
        assert_eq!(*log.lock().unwrap(),vec!["discover","mark-start","mark-done","snapshot","local-cancel:false"],
            "a dropped observer during discovery must not abandon the accepted cancellation dispatch");
    }
    #[test]
    fn c32_owned_cancel_io_suspends_without_workers_and_drains_dropped_observers() {
        let (coordinator,_) = coordinator(vec![],vec![],false);
        let (entered,started) = mpsc::channel();
        let mut completions=Vec::new();
        let mut observers=Vec::new();
        for _ in 0..32 {
            let (ack,physical)=promise();
            let entered=entered.clone();
            observers.push(coordinator.io(async move {entered.send(()).unwrap();physical.await.unwrap();Ok(())}));
            completions.push(ack);
        }
        for _ in 0..32 {started.recv_timeout(Duration::from_secs(2)).unwrap();}
        coordinator.stop().unwrap();
        let drained=coordinator.wait_closed().unwrap();
        drop(observers);
        assert!(!drained.is_ready());
        for ack in completions {ack.resolve(());}
        assert!(drained.blocking_wait().is_some());
    }
    #[test]
    fn c32_native_cancel_rpc_reaches_all_peers_before_any_reply_and_drains() {
        let (entered,received)=mpsc::channel();
        let mut server=rpc::RpcServer::start_deferred("tcp://127.0.0.1:*", Encoding::Json,1,64,
            Arc::new(move |_,_,reply| {entered.send(reply).unwrap();Ok(())})).unwrap();
        let port=server.endpoint().rsplit(':').next().unwrap().parse().unwrap();
        let (mut coordinator,_)=coordinator(vec![],vec![],false);
        coordinator.remote=Arc::new(NativeCancelRpc {local_ip:"127.0.0.1".into()});
        let endpoint=CancelEndpoint {gc_id:"gc".into(),role:String::new(),ip:"127.0.0.1".into(),port,
            interface:"run".into(),route_path:"/cancel".into(),ipc_path:String::new(),label:"peer".into()};
        let mut request=spec(false);request.timeout_s=10.0;
        let observers=(0..32).map(|_|coordinator.remote_call(endpoint.clone(),request.clone(),None)).collect::<Vec<_>>();
        let replies=(0..32).map(|_|received.recv_timeout(Duration::from_secs(2)).unwrap()).collect::<Vec<_>>();
        coordinator.stop().unwrap();
        let drained=coordinator.wait_closed().unwrap();
        drop(observers);
        assert!(!drained.is_ready());
        for reply in replies {reply.complete(json!({"success":true})).unwrap();}
        drained.blocking_wait().unwrap();
        server.stop();
    }
    fn spec(wait: bool) -> CancelSpec {
        CancelSpec {
            release_session:false,
            session_id: "s".into(),
            gc_id: None,
            cancel_id: "cancel".into(),
            reason: "stop".into(),
            timeout_s: 2.0,
            wait,
        }
    }
    fn wait<T>(mut future: Pin<Box<dyn Future<Output = T> + Send>>) -> T {
        struct ThreadWake(thread::Thread);
        impl std::task::Wake for ThreadWake {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = std::task::Waker::from(Arc::new(ThreadWake(thread::current())));
        let mut context = std::task::Context::from_waker(&waker);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(value) => return value,
                Poll::Pending => thread::park(),
            }
        }
    }
    #[test]
    fn endpoint_ack_is_before_physical_drain_and_shared_status_survives_waiter_drop() {
        let (ready, completed) = promise();
        let driver = Arc::new(EndpointDriver {
            completion: Mutex::new(Some(completed)),
            calls: std::sync::atomic::AtomicUsize::new(0),
            active: true,
        });
        let coordinator = CancelCoordinator::new(
            "worker".into(),
            "local".into(),
            123,
            None,
            driver.clone(),
            Arc::new(Remote {
                log: Arc::new(Mutex::new(vec![])),
            }),
        )
        .unwrap();
        let mut spec = spec(true);
        spec.gc_id = Some("gc".into());
        let ack = wait(coordinator.endpoint(spec.clone(), "run".into(), false, None)).unwrap();
        assert_eq!(ack["drain_pending"], true);
        assert_eq!(coordinator.endpoint_drain_count(), 1);
        assert!(
            wait(coordinator.endpoint(spec.clone(), "run".into(), false, None)).unwrap()["accepted"]
                .as_bool()
                .unwrap()
        );
        struct NoWake;
        impl std::task::Wake for NoWake {
            fn wake(self: Arc<Self>) {}
        }
        let waker = std::task::Waker::from(Arc::new(NoWake));
        let mut cx = std::task::Context::from_waker(&waker);
        let mut cancelled_waiter = coordinator.endpoint(spec.clone(), "run".into(), true, Some(ticket(&ack)));
        assert!(cancelled_waiter.as_mut().poll(&mut cx).is_pending());
        drop(cancelled_waiter);
        ready.resolve(Err(Error::Runtime("MM tail failed".into())));
        let drained = wait(coordinator.endpoint(spec.clone(), "run".into(), true, Some(ticket(&ack)))).unwrap();
        assert_eq!(drained["success"], false);
        assert!(drained["error"]
            .as_str()
            .unwrap()
            .contains("MM tail failed"));
        assert_eq!(coordinator.endpoint_drain_count(), 0);
        // Admission is asynchronous; validate single-flight after physical ACK.
        assert_eq!(driver.calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            wait(coordinator.endpoint(spec, "run".into(), true, Some(ticket(&ack)))).unwrap()["error"],
            "cancel drain status not found"
        );
    }
    #[test]
    fn inactive_endpoint_never_starts_or_advertises_a_drain() {
        let (_, completed) = promise();
        let driver = Arc::new(EndpointDriver {
            completion: Mutex::new(Some(completed)),
            calls: std::sync::atomic::AtomicUsize::new(0),
            active: false,
        });
        let coordinator = CancelCoordinator::new(
            "worker".into(),
            "local".into(),
            123,
            None,
            driver.clone(),
            Arc::new(Remote {
                log: Arc::new(Mutex::new(vec![])),
            }),
        )
        .unwrap();
        let mut spec = spec(true);
        spec.gc_id = Some("gc".into());
        let ack = wait(coordinator.endpoint(spec, "run".into(), false, None)).unwrap();
        assert_eq!(ack["accepted"], false);
        assert_eq!(ack["cancelled_gc_ids"], json!([]));
        assert_eq!(driver.calls.load(Ordering::Relaxed), 0);
        assert_eq!(coordinator.endpoint_drain_count(), 0);
    }
    #[test]
    fn tombstones_precede_snapshot_and_hooks_precede_owner_fence_then_confirmed_remote_drain() {
        let (coordinator, log) = coordinator(
            vec!["remote".into()],
            vec![
                endpoint("first", "local-ip", "local"),
                endpoint("second", "remote-ip", "remote"),
                endpoint("gone", "remote-ip", "remote"),
                endpoint("ignored", "remote-ip", "unknown"),
                endpoint("second", "remote-ip", "remote"),
            ],
            false,
        );
        let receipt = wait(coordinator.cancel(spec(true))).unwrap();
        assert_eq!(receipt.state, CancelReceiptState::Drained);
        assert_eq!(receipt.target_gc_ids, ["local", "remote"]);
        assert_eq!(receipt.expected_instances.len(), 3);
        assert_eq!(receipt.acked_instances.len(), 3);
        let log = log.lock().unwrap();
        assert_eq!(log[0], "discover");
        assert_eq!(log[1], "mark:[\"local\", \"remote\"]");
        assert_eq!(log[2], "snapshot");
        let hook = log
            .iter()
            .position(|value| value == "local-hook:first")
            .unwrap();
        let remote = log
            .iter()
            .position(|value| value == "remote:second:false")
            .unwrap();
        let owner = log
            .iter()
            .position(|value| value == "local-cancel:true")
            .unwrap();
        let drain = log
            .iter()
            .position(|value| value == "remote:second:true")
            .unwrap();
        assert!(hook < owner && remote < owner && owner < drain);
        assert!(!log.iter().any(|value| value == "remote:gone:true"));
    }
    #[test]
    fn endpoint_failure_receipt_keeps_owner_drain_and_accepted_remote_cleanup_errors() {
        let (coordinator, log) = coordinator(
            vec!["remote".into()],
            vec![
                endpoint("bad", "remote-ip", "remote"),
                endpoint("drain-error", "remote-ip", "remote"),
            ],
            false,
        );
        let receipt = wait(coordinator.cancel(spec(true))).unwrap();
        assert_eq!(receipt.state, CancelReceiptState::Partial);
        assert_eq!(receipt.failures.len(), 2);
        assert_eq!(receipt.acked_instances.len(), 1);
        assert!(receipt
            .failures
            .values()
            .any(|value| value.contains("SDK abort failed")));
        assert!(receipt
            .failures
            .values()
            .any(|value| value.contains("physical cleanup failed")));
        assert!(log.lock().unwrap().contains(&"local-cancel:true".into()));
    }
    #[test]
    fn wait_false_still_acknowledges_hooks_without_polling_remote_physical_drain() {
        let (coordinator, log) = coordinator(
            vec!["remote".into()],
            vec![endpoint("second", "remote-ip", "remote")],
            false,
        );
        let receipt = wait(coordinator.cancel(spec(false))).unwrap();
        assert_eq!(receipt.state, CancelReceiptState::Accepted);
        assert_eq!(
            log.lock()
                .unwrap()
                .iter()
                .filter(|value| value.starts_with("remote:"))
                .count(),
            1
        );
    }
    #[test]
    fn local_cleanup_error_still_joins_accepted_remote_physical_drains() {
        struct FailedOwner(Arc<dyn CancelDriver>);
        impl CancelDriver for FailedOwner {
            fn local_requests(&self,session:&str,gc:Option<&str>)->Result<Vec<RequestKey>> {self.0.local_requests(session,gc)}
            fn local_hook(&self,context:InterfaceCancelContext)->CancelFuture<HookResult> {self.0.local_hook(context)}
            fn cancel_local(&self,spec:CancelSpec)->CancelFuture<()> {
                let original=self.0.cancel_local(spec);
                Box::pin(async move {original.await?;Err(Error::Runtime("local MM cleanup failed".into()))})
            }
        }
        let (mut coordinator,log)=coordinator(vec!["remote".into()],vec![endpoint("second","remote-ip","remote")],false);
        coordinator.driver=Arc::new(FailedOwner(coordinator.driver.clone()));
        let receipt=wait(coordinator.cancel(spec(true))).unwrap();
        assert_eq!(receipt.state,CancelReceiptState::Partial);
        assert!(receipt.failures.values().any(|error|error.contains("local MM cleanup failed")));
        assert!(log.lock().unwrap().contains(&"remote:second:true".into()),"local failure skipped remote physical join");
    }
    #[test]
    fn wait_false_failure_is_partial_rather_than_accepted() {
        let (coordinator,_)=coordinator(vec!["remote".into()],vec![endpoint("bad","remote-ip","remote")],false);
        let receipt=wait(coordinator.cancel(spec(false))).unwrap();
        assert_eq!(receipt.state,CancelReceiptState::Partial);
        assert!(receipt.checked_targets().is_err());
    }
    #[test]
    fn absent_target_returns_not_found_without_installing_tombstones() {
        let (coordinator, log) = coordinator(vec![], vec![], false);
        let mut spec = spec(true);
        spec.gc_id = Some("missing".into());
        assert_eq!(
            wait(coordinator.cancel(spec)).unwrap().state,
            CancelReceiptState::NotFound
        );
        assert_eq!(*log.lock().unwrap(), vec!["discover"]);
    }
    #[test]
    fn deadline_wakes_stalled_owner_without_a_polling_or_request_thread() {
        let log=Arc::new(Mutex::new(vec![]));let (release,completion)=promise();
        let driver=Arc::new(EndpointDriver {completion:Mutex::new(Some(completion)),calls:std::sync::atomic::AtomicUsize::new(0),active:false});
        let coordinator=CancelCoordinator::new("owner".into(),"local-ip".into(),123,
            Some(Arc::new(Discovery {log:log.clone(),ids:vec!["gc".into()],endpoints:vec![]})),
            driver.clone(),Arc::new(Remote {log})).unwrap();
        let mut spec=spec(true);spec.gc_id=Some("gc".into());spec.timeout_s=0.01;
        let error=wait(coordinator.cancel(spec)).unwrap_err();
        assert!(matches!(error,Error::RpcTimeout(_)));
        assert_eq!(driver.calls.load(Ordering::Relaxed),1);
        coordinator.stop().unwrap();let drained=coordinator.wait_closed().unwrap();
        assert!(!drained.is_ready(),"deadline abandoned the accepted local physical body");
        release.resolve(Ok(()));assert!(drained.blocking_wait().is_some());
    }
    #[test]
    fn large_finite_deadline_does_not_panic_or_expire_before_real_cancellation() {
        let (coordinator, log) = coordinator(vec![], vec![], false);
        let mut spec = spec(true);
        spec.timeout_s = 1e300;
        let receipt = wait(coordinator.cancel(spec)).unwrap();
        assert_eq!(receipt.state, CancelReceiptState::Drained);
        assert_eq!(receipt.target_gc_ids, ["local"]);
        assert!(log.lock().unwrap().contains(&"local-cancel:true".into()));
        let timer = Timer::new().unwrap();
        let future = timer.deadline(Duration::MAX).unwrap();
        assert!(!future.future.is_ready());
        drop(timer);
        assert!(future.future.is_ready());
    }
    #[test]
    fn malformed_or_failed_remote_replies_never_fabricate_an_ack() {
        assert!(parse_ack(Value::Null).is_err());
        assert!(parse_ack(json!({"result":{},"error":"network failed"})).is_err());
        assert!(parse_ack(json!({"success":false,"error":"denied"})).is_err());
        assert!(!parse_ack(json!({"success":true,"drain_pending":false})).unwrap());
    }
    #[test]
    fn cancellation_contract_defaults_deny_and_aggregates_each_actual_provider() {
        // Ordinary trait implementations remain unverified unless reviewed.
        let log = Arc::new(Mutex::new(vec![]));
        assert_eq!(CancelDriver::execution_contract(&Driver {log:log.clone(),requests:vec![],stalled:false}), ExecutionContract::UNVERIFIED);
        assert_eq!(CancelDiscovery::execution_contract(&Discovery {log:log.clone(),endpoints:vec![],ids:vec![]}), ExecutionContract::UNVERIFIED);
        assert_eq!(CancelRemote::execution_contract(&Remote {log}), ExecutionContract::UNVERIFIED);
        assert_eq!(CancelRemote::execution_contract(&NativeCancelRpc {local_ip:String::new()}), ExecutionContract::NATIVE);

        struct Effects(Arc<std::sync::atomic::AtomicBool>);
        impl Effects {
            fn contract(&self) -> ExecutionContract {
                if self.0.load(Ordering::Acquire) { ExecutionContract::PYTHON_RUNTIME }
                else { ExecutionContract::NATIVE }
            }
        }
        impl CancelDriver for Effects {
            fn execution_contract(&self) -> ExecutionContract { self.contract() }
            fn local_requests(&self, _: &str, _: Option<&str>) -> Result<Vec<RequestKey>> { unreachable!() }
            fn local_hook(&self, _: InterfaceCancelContext) -> CancelFuture<HookResult> { unreachable!() }
            fn cancel_local(&self, _: CancelSpec) -> CancelFuture<()> { unreachable!() }
        }
        impl CancelDiscovery for Effects {
            fn execution_contract(&self) -> ExecutionContract { self.contract() }
            fn graph_calls<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CancelIo<'a, Vec<String>> { unreachable!() }
            fn mark<'a>(&'a self, _: &'a str, _: &'a [String]) -> CancelIo<'a, ()> { unreachable!() }
            fn interfaces<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CancelIo<'a, Vec<Value>> { unreachable!() }
        }
        impl CancelRemote for Effects {
            fn execution_contract(&self) -> ExecutionContract { self.contract() }
            fn call<'a>(&'a self, _: &'a CancelEndpoint, _: &'a CancelSpec, _: Option<&'a EndpointDrainTicket>) -> CancelIo<'a, Value> { unreachable!() }
        }
        let flags:Vec<_> = (0..3).map(|_| Arc::new(std::sync::atomic::AtomicBool::new(false))).collect();
        let coordinator = CancelCoordinator::new("role".into(), String::new(), 0,
            Some(Arc::new(Effects(flags[0].clone()))), Arc::new(Effects(flags[1].clone())),
            Arc::new(Effects(flags[2].clone()))).unwrap();
        assert!(coordinator.execution_contract().require_native_framework("cancel", false).is_ok());
        for flag in flags {
            // A previously exported owner must observe later provider changes.
            flag.store(true, Ordering::Release);
            assert_eq!(coordinator.execution_contract(), ExecutionContract::PYTHON_RUNTIME);
            assert!(coordinator.execution_contract().require_native_framework("cancel", true).is_err());
            flag.store(false, Ordering::Release);
        }
        assert_eq!(coordinator.execution_contract(), ExecutionContract::NATIVE);
    }

    #[test]
    fn native_cancel_binding_snapshot_keeps_original_receipt_and_request_owners() {
        struct NativeDriver(Arc<Driver>);
        impl CancelDriver for NativeDriver {
            fn execution_contract(&self) -> ExecutionContract { ExecutionContract::NATIVE }
            fn native_snapshot(&self) -> Result<Arc<dyn CancelDriver>> { Ok(Arc::new(Self(self.0.clone()))) }
            fn local_requests(&self, session: &str, gc: Option<&str>) -> Result<Vec<RequestKey>> { self.0.local_requests(session,gc) }
            fn local_hook(&self, context: InterfaceCancelContext) -> CancelFuture<HookResult> { self.0.local_hook(context) }
            fn cancel_local(&self, spec: CancelSpec) -> CancelFuture<()> { self.0.cancel_local(spec) }
        }
        let log=Arc::new(Mutex::new(vec![]));
        let original=CancelCoordinator::new("role".into(),String::new(),0,None,
            Arc::new(NativeDriver(Arc::new(Driver {log:log.clone(),requests:vec![RequestKey::new("s","local").unwrap()],stalled:false}))),
            Arc::new(NativeCancelRpc {local_ip:String::new()})).unwrap();
        let view=original.native_snapshot().unwrap();
        assert!(Arc::ptr_eq(&original.active,&view.active));
        assert!(Arc::ptr_eq(&original.endpoint_drains,&view.endpoint_drains));
        assert!(Arc::ptr_eq(&original.hook_slots,&view.hook_slots));
        assert!(Arc::ptr_eq(&original.next_drain,&view.next_drain));
        assert_eq!(view.execution_contract(),ExecutionContract::NATIVE);
        let receipt=wait(view.cancel(spec(true))).unwrap();
        assert_eq!(receipt.state,CancelReceiptState::Drained);
        assert_eq!(receipt.target_gc_ids,["local"]);
        assert_eq!(*log.lock().unwrap(),["local-cancel:true"]);
        original.stop().unwrap();
        assert!(wait(view.cancel(spec(true))).is_err());
        let unknown=CancelCoordinator::new("role".into(),String::new(),0,None,
            Arc::new(Driver {log:Arc::new(Mutex::new(vec![])),requests:vec![],stalled:false}),
            Arc::new(NativeCancelRpc {local_ip:String::new()})).unwrap();
        assert!(unknown.native_snapshot().err().unwrap().to_string().contains("verified native binding snapshot"));
    }
    #[test]
    fn discovery_prepare_respects_cancel_timeout_deadline() {
        struct StalledDiscovery(Mutex<Option<Promise<()>>>);
        impl CancelDiscovery for StalledDiscovery {
            fn graph_calls<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CancelIo<'a, Vec<String>> {
                let wait = self.0.lock().unwrap().take().unwrap();
                Box::pin(async move {
                    let _ = wait.await;
                    Ok(vec![])
                })
            }
            fn mark<'a>(&'a self, _: &'a str, _: &'a [String]) -> CancelIo<'a, ()> {
                Box::pin(async { Ok(()) })
            }
            fn interfaces<'a>(&'a self, _: &'a str, _: Option<&'a str>) -> CancelIo<'a, Vec<Value>> {
                Box::pin(async { Ok(vec![]) })
            }
        }
        let (release, gate) = promise();
        let log = Arc::new(Mutex::new(vec![]));
        let coordinator = CancelCoordinator::new(
            "owner".into(),
            "local-ip".into(),
            123,
            Some(Arc::new(StalledDiscovery(Mutex::new(Some(gate))))),
            Arc::new(Driver { log: log.clone(), requests: vec![], stalled: false }),
            Arc::new(Remote { log }),
        )
        .unwrap();
        let mut s = spec(true);
        s.timeout_s = 0.02;
        let err = wait(coordinator.cancel(s)).unwrap_err();
        assert!(
            matches!(err, Error::RpcTimeout(ref message) if message.contains("during discovery")),
            "unexpected error: {err:?}"
        );
        release.resolve(());
    }
    #[test]
    fn local_and_remote_hooks_fan_out_concurrently_before_owner_fence() {
        let (release_local, local_gate) = promise();
        let (remote_seen_tx, remote_seen_rx) = mpsc::channel();
        struct BlockingLocalDriver {
            gate: Mutex<Option<Promise<()>>>,
        }
        impl CancelDriver for BlockingLocalDriver {
            fn local_requests(&self, _: &str, _: Option<&str>) -> Result<Vec<RequestKey>> {
                Ok(vec![RequestKey::new("s", "gc").unwrap()])
            }
            fn local_hook(&self, _: InterfaceCancelContext) -> CancelFuture<HookResult> {
                let gate = self.gate.lock().unwrap().take().unwrap();
                Box::pin(async move {
                    let _ = gate.await;
                    Ok(HookResult { outcome: HookOutcome::Succeeded, detail: String::new() })
                })
            }
            fn cancel_local(&self, _: CancelSpec) -> CancelFuture<()> {
                Box::pin(async { Ok(()) })
            }
        }
        struct SignalRemote(Mutex<Option<mpsc::Sender<()>>>);
        impl CancelRemote for SignalRemote {
            fn call<'a>(&'a self, _: &'a CancelEndpoint, _: &'a CancelSpec, _: Option<&'a EndpointDrainTicket>) -> CancelIo<'a, Value> {
                if let Some(tx) = self.0.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                Box::pin(async {
                    Ok(json!({"cancel_protocol":1,"success":true,"accepted":false,"drain_pending":false}))
                })
            }
        }
        let log = Arc::new(Mutex::new(vec![]));
        let coordinator = CancelCoordinator::new(
            "owner".into(),
            "local-ip".into(),
            123,
            Some(Arc::new(Discovery {
                log,
                ids: vec!["gc".into()],
                endpoints: vec![
                    endpoint("local-if", "local-ip", "gc"),
                    endpoint("remote-if", "remote-ip", "gc"),
                ],
            })),
            Arc::new(BlockingLocalDriver { gate: Mutex::new(Some(local_gate)) }),
            Arc::new(SignalRemote(Mutex::new(Some(remote_seen_tx)))),
        )
        .unwrap();
        let handle = thread::spawn(move || wait(coordinator.cancel(spec(true))).unwrap());
        remote_seen_rx.recv_timeout(Duration::from_secs(2)).expect("remote hook blocked on local hook");
        release_local.resolve(());
        let receipt = handle.join().unwrap();
        assert_eq!(receipt.state, CancelReceiptState::Drained);
    }

    #[test]
    fn dead_remote_cancel_endpoint_fails_fast_without_waiting_full_timeout() {
        let unused_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let closed_port = unused_listener.local_addr().unwrap().port() as i64;
        drop(unused_listener);
        let (mut coordinator, _) = coordinator(
            vec!["gc".into()],
            vec![json!({
                "session_id": "s",
                "gc_id": "gc",
                "role": "dead-peer",
                "ip": "127.0.0.1",
                "port": closed_port,
                "interface": "generate",
                "route_path": "/_cancel_graph_call_",
            })],
            false,
        );
        coordinator.remote = Arc::new(NativeCancelRpc {
            local_ip: "127.0.0.1".into(),
        });
        let mut request = spec(true);
        request.timeout_s = 30.0;
        let started = std::time::Instant::now();
        let receipt = wait(coordinator.cancel(request)).unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "dead remote cancel endpoint should fail fast instead of waiting 30s (took {elapsed:?})"
        );
        assert_eq!(receipt.state, CancelReceiptState::Partial);
        assert!(
            receipt.failures.values().any(|msg| msg.contains("unreachable")),
            "expected unreachable detail, got {:?}",
            receipt.failures
        );
    }

    #[test]
    fn remote_cancel_endpoint_dying_mid_wait_fails_fast_via_liveness_monitor() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port() as i64;
        let (entered_tx, entered_rx) = mpsc::channel();
        struct HangingRemote {
            entered: Mutex<Option<mpsc::Sender<()>>>,
        }
        impl CancelRemote for HangingRemote {
            fn call<'a>(
                &'a self,
                _: &'a CancelEndpoint,
                _: &'a CancelSpec,
                _: Option<&'a EndpointDrainTicket>,
            ) -> CancelIo<'a, Value> {
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                Box::pin(async { std::future::pending::<Result<Value>>().await })
            }
        }
        let (mut coordinator, _) = coordinator(
            vec!["gc".into()],
            vec![json!({
                "session_id": "s",
                "gc_id": "gc",
                "role": "ephemeral-peer",
                "ip": "127.0.0.1",
                "port": port,
                "interface": "generate",
                "route_path": "/_cancel_graph_call_",
            })],
            false,
        );
        coordinator.remote = Arc::new(HangingRemote {
            entered: Mutex::new(Some(entered_tx)),
        });
        let mut request = spec(true);
        request.timeout_s = 30.0;
        let started = std::time::Instant::now();
        let cancel_handle = thread::spawn(move || wait(coordinator.cancel(request)));
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        // Drop the listening socket to simulate peer process death while RPC is in-flight.
        drop(listener);
        let receipt = cancel_handle.join().unwrap().unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "crashed remote peer mid-cancel should fail fast (took {elapsed:?})"
        );
        assert_eq!(receipt.state, CancelReceiptState::Partial);
        assert!(
            receipt.failures.values().any(|msg| msg.contains("unreachable")),
            "expected unreachable detail, got {:?}",
            receipt.failures
        );
    }

    #[test]
    fn endpoint_physical_drain_timeout_releases_activity_and_allows_shutdown() {
        struct HangingDrainDriver;
        impl CancelDriver for HangingDrainDriver {
            fn local_requests(&self, _: &str, _: Option<&str>) -> Result<Vec<RequestKey>> {
                Ok(vec![])
            }
            fn local_hook(&self, _: InterfaceCancelContext) -> CancelFuture<HookResult> {
                Box::pin(async {
                    Ok(HookResult {
                        outcome: HookOutcome::Succeeded,
                        detail: String::new(),
                    })
                })
            }
            fn endpoint_hook_owned(
                &self,
                _: InterfaceCancelContext,
            ) -> CancelFuture<EndpointHookOutcome> {
                Box::pin(async {
                    Ok(EndpointHookOutcome {
                        active: true,
                        hook: Ok(HookResult {
                            outcome: HookOutcome::Succeeded,
                            detail: String::new(),
                        }),
                        physical: Some(Box::pin(async {
                            std::future::pending::<()>().await;
                            Ok(())
                        })),
                        generations: vec!["g1".into()],
                    })
                })
            }
            fn cancel_local(&self, _: CancelSpec) -> CancelFuture<()> {
                Box::pin(async { Ok(()) })
            }
        }
        let coordinator = CancelCoordinator::new(
            "role".into(),
            "127.0.0.1".into(),
            9999,
            None,
            Arc::new(HangingDrainDriver),
            Arc::new(Remote { log: Arc::default() }),
        )
        .unwrap();
        let mut req = spec(true);
        req.gc_id = Some("gc".into());
        req.timeout_s = 1.0;
        let ack = wait(coordinator.endpoint(req.clone(), "generate".into(), false, None)).unwrap();
        let tk = ticket(&ack);
        let drained = wait(coordinator.endpoint(req, "generate".into(), true, Some(tk))).unwrap();
        assert_eq!(drained["drained"], json!(false));
        assert_eq!(drained["physical_drain"]["state"], json!("failed"));
        coordinator.stop().unwrap();
        coordinator.wait_closed().unwrap().blocking_wait().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn remote_cancel_ipc_endpoint_missing_socket_fails_fast() {
        let (entered_tx, entered_rx) = mpsc::channel();
        struct HangingRemote {
            entered: Mutex<Option<mpsc::Sender<()>>>,
        }
        impl CancelRemote for HangingRemote {
            fn call<'a>(
                &'a self,
                _: &'a CancelEndpoint,
                _: &'a CancelSpec,
                _: Option<&'a EndpointDrainTicket>,
            ) -> CancelIo<'a, Value> {
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                Box::pin(async { std::future::pending::<Result<Value>>().await })
            }
        }
        let missing_sock = format!("/tmp/omni-nonexistent-cancel-{}.sock", std::process::id());
        let (mut coordinator, _) = coordinator(
            vec!["gc".into()],
            vec![json!({
                "session_id": "s",
                "gc_id": "gc",
                "role": "local-ipc-peer",
                "ip": "local-ip",
                "port": 456,
                "ipc_path": missing_sock,
                "interface": "generate",
                "route_path": "/_cancel_graph_call_",
            })],
            false,
        );
        coordinator.remote = Arc::new(HangingRemote {
            entered: Mutex::new(Some(entered_tx)),
        });
        let mut request = spec(true);
        request.timeout_s = 30.0;
        let started = std::time::Instant::now();
        let handle = thread::spawn(move || wait(coordinator.cancel(request)));
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let receipt = handle.join().unwrap().unwrap();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(receipt.state, CancelReceiptState::Partial);
        assert!(receipt.failures.values().any(|msg| msg.contains("unreachable")));
    }

}
