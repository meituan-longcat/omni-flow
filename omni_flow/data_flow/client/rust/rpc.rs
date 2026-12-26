use crate::{service::{owner::OwnerHandle, protocol::{control_socket, observation_socket, ServiceRequest}},
    lifecycle::OwnerToken, types::{DataFlowError, Result}};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::Value;
use std::{path::{Path, PathBuf}, sync::atomic::{AtomicBool, AtomicU64,Ordering}, time::Duration};

#[derive(Clone, Copy)]
pub struct RpcLimits {
    pub data_connections: usize,
    pub control_connections: usize,
    /// Outstanding read-only subscriptions, independent of socket counts.
    pub max_observations: usize,
    pub max_frame_bytes: usize,
    /// Connection framing only; never a request execution deadline.
    pub framing_timeout: Duration,
    /// Startup allocation/pinning reply bound; expiry does not prove rollback.
    pub registration_timeout: Duration,
}
impl Default for RpcLimits {
    fn default() -> Self {
        Self {data_connections: 32, control_connections: 4, max_observations:1024, max_frame_bytes: omni_native_runtime::DEFAULT_MAX_FRAME_BYTES,
            framing_timeout: Duration::from_secs(30), registration_timeout: Duration::from_secs(300)}
    }
}
use std::sync::Arc;
use omni_native_runtime::io::framed::Pool;

/// Routing retains only protocol decisions, never a second decoded copy of
/// tensor/history payloads across network IO. Full validation remains mandatory.
struct RpcRoute {
    observation:bool, control:bool, data_preferred_control:bool, registration:bool, verified_release:bool, release:Option<(OwnerToken,u64)>,
}
fn fast_route(request: &Value) -> Option<RpcRoute> {
    let obj = request.as_object()?;
    let method = obj.get("method")?.as_str()?;
    match method {
        "acquire_request_resources" => Some(RpcRoute {
            observation: true, control: false, data_preferred_control: false, registration: false, verified_release: false, release: None,
        }),
        "publish_request_resources" => Some(RpcRoute {
            observation: false, control: false, data_preferred_control: false, registration: false, verified_release: false, release: None,
        }),
        "release_request_resources" => {
            let release_req = obj.get("release_request").and_then(Value::as_bool).unwrap_or(false);
            let verify_integrity = obj.get("verify_global_integrity").and_then(Value::as_bool).unwrap_or(false);
            let release = if release_req {
                let owner_obj = obj.get("owner")?.as_object()?;
                let epoch = owner_obj.get("epoch")?.as_u64()?;
                let id = owner_obj.get("id")?.as_u64()?;
                let req_id = obj.get("request")?.as_u64()?;
                Some((OwnerToken { epoch, id }, req_id))
            } else {
                None
            };
            Some(RpcRoute {
                observation: false, control: release_req, data_preferred_control: false, registration: false,
                verified_release: verify_integrity, release,
            })
        }
        "peer_session" => {
            let inner = obj.get("request")?.as_object()?;
            let op = inner.get("operation")?.as_str()?;
            let is_control = matches!(op, "release" | "stats");
            Some(RpcRoute {
                observation: false,
                control: is_control,
                data_preferred_control: false,
                registration: false,
                verified_release: false,
                release: None,
            })
        }
        "observe_operations" | "observe_tensor_producer" | "observe_request_release" => Some(RpcRoute {
            observation: true, control: false, data_preferred_control: false, registration: false, verified_release: false, release: None,
        }),
        "transfer" => {
            let inner = obj.get("request")?.as_object()?;
            let op = inner.get("operation")?.as_str()?;
            match op {
                "prepare_resources" | "prepare_checkpoint_resources"
                | "acquire_checkpoint_staging" | "next_checkpoint_staging"
                | "wait_serving_drained" => Some(RpcRoute {
                    observation: true, control: false, data_preferred_control: false, registration: false, verified_release: false, release: None,
                }),
                "submit_native_producer" | "seal_native_producer" | "seal_native_producer_batch"
                | "submit_sequence_allocation" | "submit_sequence_output" | "submit_sequence_prepare"
                | "release_prepared_allocation" | "release_prepared_resources" | "submit_prefix_match" | "submit_allocation_groups"
                | "submit_joint" | "submit_staged_joint" => Some(RpcRoute {
                    observation: false, control: false, data_preferred_control: false, registration: false, verified_release: false, release: None,
                }),
                "retire_native_operations" | "consume_joint_publications" | "retire_sequence_snapshot"
                | "release_sequence_snapshots" | "forget" | "forget_batch" => Some(RpcRoute {
                    observation: false, control: true, data_preferred_control: true, registration: false, verified_release: false, release: None,
                }),
                "status" | "status_batch" | "poll_request" | "cancel" | "cancel_batch"
                | "cancel_request" | "interrupt_request_capacity_waits" | "private_native_producer_retired" => Some(RpcRoute {
                    observation: false, control: true, data_preferred_control: false, registration: false, verified_release: false, release: None,
                }),
                "release_request" => {
                    let owner_obj = inner.get("owner")?.as_object()?;
                    let epoch = owner_obj.get("epoch")?.as_u64()?;
                    let id = owner_obj.get("id")?.as_u64()?;
                    let req_id = inner.get("request")?.as_u64()?;
                    let verify_integrity = inner.get("verify_global_integrity").and_then(Value::as_bool).unwrap_or(false);
                    Some(RpcRoute {
                        observation: false, control: true, data_preferred_control: false, registration: false,
                        verified_release: verify_integrity,
                        release: Some((OwnerToken { epoch, id }, req_id)),
                    })
                }
                _ => None,
            }
        }
        "tmp" => {
            let inner = obj.get("request")?.as_object()?;
            let _ = inner.get("operation")?.as_str()?;
            Some(RpcRoute {
                observation: false, control: false, data_preferred_control: false, registration: false, verified_release: false, release: None,
            })
        }
        "admission_pressure" => Some(RpcRoute {
            observation: false, control: true, data_preferred_control: true, registration: false, verified_release: false, release: None,
        }),
        "liveness" | "health" | "pool_load" | "transport_limits" | "observe" => Some(RpcRoute {
            observation: false, control: true, data_preferred_control: false, registration: false, verified_release: false, release: None,
        }),
        _ => None,
    }
}
#[derive(Default)]
struct RpcTrace {
    method:String,operation:String,request:u64,owner_epoch:u64,owner_id:u64,operation_id:String,
}
impl RpcTrace {
    fn capture(request:&Value)->Self {
        let raw=request.get("request").filter(|value|value.is_object()).unwrap_or(request);
        Self {method:request["method"].as_str().unwrap_or("").into(),
            operation:raw["operation"].as_str().unwrap_or("").into(),
            request:raw["request"].as_u64().unwrap_or(0),
            owner_epoch:raw["owner"]["epoch"].as_u64().unwrap_or(0),
            owner_id:raw["owner"]["id"].as_u64().unwrap_or(0),
            operation_id:["producer_operation","snapshot_operation","operation_id","allocation_operation","operation"]
                .iter().find_map(|name|raw.get(*name).and_then(Value::as_u64))
                .map(|id|id.to_string()).unwrap_or_else(||"null".into())}
    }
}

/// One process-owned client. No automatic owner reconnect or mutation retry.
/// Separate control capacity permits cancellation while data calls are busy.
const OBSERVATION_SHARDS: usize = 4;
pub struct RpcClient {
    socket: PathBuf, endpoint:String, pid: u32, owner: Mutex<Option<OwnerHandle>>, token: OwnerToken,
    frame_limit:omni_native_runtime::io::AsyncMutex<Option<usize>>,
    limits: RpcLimits, data: Arc<Pool>, control: Arc<Pool>, closed: AtomicBool,
    sequence:AtomicU64,
    request_sequence:AtomicU64,
    operation_sequences:Mutex<std::collections::HashMap<u64,std::sync::Arc<AtomicU64>>>,
    pub(super) requests:Mutex<std::collections::HashMap<(String,Option<String>),super::requests::NamedRequest>>,
    observation: [Mutex<Option<Arc<omni_native_runtime::io::multiplex::Client>>>; OBSERVATION_SHARDS],
    observation_connect: [omni_native_runtime::io::AsyncMutex<()>; OBSERVATION_SHARDS],
    observation_next: std::sync::atomic::AtomicUsize,
    observation_failed: AtomicBool,
    pub(super) load_models:Mutex<(Vec<(String,String)>,Option<std::collections::BTreeSet<u32>>)>,
    pub(super) admission_pools:Mutex<std::collections::BTreeMap<(bool,String),usize>>,
    pub(super) compute_obs_disabled_until:Mutex<std::collections::HashMap<String,std::time::Instant>>,
    pub(super) requests_changed:omni_native_runtime::io::Notify,
    pub(super) routing_announced:AtomicBool,
    pool_registry:Mutex<Option<std::sync::Weak<super::pool_owner::NativePoolRegistry>>>,
    pub(super) early_kv_prefetch_bindings:Mutex<std::collections::HashMap<u32,(super::sequence::NativeKvConfig,usize)>>,
    pub(super) active_resident_sessions:Mutex<std::collections::HashMap<String,usize>>,
}
#[derive(Debug, PartialEq)]
enum Reply {Ok {data: Value}, Error {kind: String, message: String}}
// Decode the envelope directly into its payload instead of materializing
// serde's internally-tagged Content tree and then allocating Value again.
mod reply;
/// Transport provenance of this exact call, not a resource completion fence.
/// A decoded server error may still describe an unconfirmed physical operation.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum RpcCallProgress { NotSubmitted, Submitted, ReplyDecoded }
pub struct RpcCallOutcome {
    pub progress: RpcCallProgress,
    pub result: Result<Value>,
}
impl RpcClient {
    pub fn connect(socket: &Path, limits: RpcLimits) -> Result<Self> {
        Self::validate_connection(socket,limits)?;
        Self::from_owner(socket,limits,OwnerHandle::connect(socket,limits.framing_timeout)?)
    }
    /// Native async owner handshake for request-time connections. Startup
    /// callers may keep connect; neither entry retries an uncertain admission.
    pub async fn connect_async(socket:&Path,limits:RpcLimits)->Result<Self> {
        Self::validate_connection(socket,limits)?;
        Self::from_owner(socket,limits,OwnerHandle::connect_async(socket,limits.framing_timeout).await?)
    }
    /// Resolve a discovered local socket only after confirming the MM endpoint
    /// and the epoch of this very owner handshake. A reused IPC path is not an
    /// authority for a different provider; mismatch closes the admitted owner.
    pub async fn connect_endpoint_async(socket:&Path,limits:RpcLimits,endpoint:&str)->Result<Self> {
        if endpoint.is_empty() {return Err(DataFlowError::Invalid("native client endpoint absent".into()));}
        let client=Self::connect_async(socket,limits).await?;
        let health=client.call_async(serde_json::json!({"method":"health"})).await?;
        let epoch=health.get("epoch").and_then(Value::as_str).and_then(|value|value.parse::<u64>().ok());
        if health.get("endpoint").and_then(Value::as_str)!=Some(endpoint) || epoch!=Some(client.token.epoch) {
            return Err(DataFlowError::Stale("local socket does not match original MM endpoint/owner epoch".into()));
        }
        if health.get("ready").and_then(Value::as_bool)!=Some(true) {
            return Err(DataFlowError::RemoteBusy("local MM is not ready".into()));
        }
        Ok(client)
    }
    /// Data-lane framing preflight on the shared CPU runtime, before mutation.
    pub(crate) async fn check_data_frame_async(&self,request:Value)->Result<(bool,Value)> {
        // Immutable transport capacity belongs to this original client/owner.
        // Serialize only cold discovery; no per-request owner or resource state.
        let server_limit={let mut known=self.frame_limit.lock().await;
            if let Some(limit)=*known {limit} else {
                let reply=self.call_async(serde_json::json!({"method":"transport_limits"})).await?;
                let limit=reply["max_frame_bytes"].as_u64().and_then(|n|usize::try_from(n).ok())
                    .filter(|n|(1024..=omni_native_runtime::DEFAULT_MAX_FRAME_BYTES).contains(n))
                    .ok_or_else(||DataFlowError::Invalid("MM transport frame limit".into()))?;
                *known=Some(limit);limit
            }
        };
        let limit=self.limits.max_frame_bytes.min(server_limit);
        omni_native_runtime::task::submit_cpu(move || {
            struct Count(usize);
            impl std::io::Write for Count {
                fn write(&mut self,bytes:&[u8])->std::io::Result<usize> {self.0=self.0.saturating_add(bytes.len());Ok(bytes.len())}
                fn flush(&mut self)->std::io::Result<()> {Ok(())}
            }
            let mut count=Count(0);serde_json::to_writer(&mut count,&request)?;
            Ok::<_,DataFlowError>((count.0<limit,request))
        }).map_err(|_|DataFlowError::Stopping)?.await.ok_or(DataFlowError::Stopping)?
    }
    fn validate_connection(socket:&Path,limits:RpcLimits)->Result<()> {
        if !socket.is_absolute() || !(1..=256).contains(&limits.data_connections)
            || !(1..=32).contains(&limits.control_connections)
            || !(1..=65536).contains(&limits.max_observations)
            || !(1024..=omni_native_runtime::DEFAULT_MAX_FRAME_BYTES).contains(&limits.max_frame_bytes)
            || limits.framing_timeout.is_zero() || limits.framing_timeout > Duration::from_secs(60)
            || limits.registration_timeout.is_zero() || limits.registration_timeout > Duration::from_secs(3600) {
            return Err(DataFlowError::Invalid("native client bounds".into()));
        }
        Ok(())
    }
    fn from_owner(socket:&Path,limits:RpcLimits,owner:OwnerHandle)->Result<Self> {
        let token = owner.token();
        Ok(Self {socket: socket.into(), endpoint:owner.endpoint().into(), pid: std::process::id(), owner: Mutex::new(Some(owner)), token, frame_limit:omni_native_runtime::io::AsyncMutex::new(None), limits,
            observation: std::array::from_fn(|_| Mutex::new(None)), observation_connect: std::array::from_fn(|_| omni_native_runtime::io::AsyncMutex::new(())), observation_next: std::sync::atomic::AtomicUsize::new(0), observation_failed: AtomicBool::new(false),
            data: Pool::new(socket.into(), limits.data_connections, limits.data_connections*64, limits.max_frame_bytes, limits.framing_timeout)?,
            control: Pool::new(control_socket(socket), limits.control_connections, limits.control_connections*64, limits.max_frame_bytes, limits.framing_timeout)?, closed: AtomicBool::new(false),sequence:AtomicU64::new(1),request_sequence:AtomicU64::new(1),
            operation_sequences:Mutex::new(std::collections::HashMap::new()),requests:Mutex::new(std::collections::HashMap::new()),admission_pools:Mutex::default(),load_models:Mutex::default(),compute_obs_disabled_until:Mutex::default(),requests_changed:omni_native_runtime::io::Notify::new(),routing_announced:AtomicBool::new(false),pool_registry:Mutex::new(None),early_kv_prefetch_bindings:Mutex::default(),active_resident_sessions:Mutex::default()})
    }
    /// Record that a compute session owner currently holds a retained resident
    /// execution for `session` (reference-counted across owners sharing this
    /// `RpcClient`). Inbound opportunistic early KV prefetch skips active
    /// resident sessions because continuation turns reuse retained private KV.
    pub fn mark_resident_session_active(&self, session: &str) {
        let mut active = self.active_resident_sessions.lock();
        *active.entry(session.to_owned()).or_insert(0) += 1;
    }
    /// Decrement the retained resident execution count for `session` on reset,
    /// eviction, release, or owner shutdown.
    pub fn mark_resident_session_inactive(&self, session: &str) {
        let mut active = self.active_resident_sessions.lock();
        if let Some(count) = active.get_mut(session) {
            if *count <= 1 {
                active.remove(session);
            } else {
                *count -= 1;
            }
        }
    }
    pub fn is_resident_session_active(&self, session: &str) -> bool {
        self.active_resident_sessions.lock().contains_key(session)
    }
    pub(crate) fn register_pool_registry(&self, registry: &Arc<super::pool_owner::NativePoolRegistry>) {
        *self.pool_registry.lock() = Some(Arc::downgrade(registry));
    }
    pub fn pool_registry(&self) -> Option<Arc<super::pool_owner::NativePoolRegistry>> {
        self.pool_registry.lock().as_ref().and_then(std::sync::Weak::upgrade)
    }
    pub fn endpoint(&self)->Result<&str> {self.check()?;Ok(&self.endpoint)}
    pub fn socket(&self) -> &Path {&self.socket}
    pub fn owner(&self) -> Result<OwnerToken> {self.check()?; Ok(self.token)}
    pub fn registration_timeout(&self) -> Duration {self.limits.registration_timeout}
    /// Raw wire IDs and external-name suffixes. Native workflows instead use
    /// next_operation_id so unrelated requests cannot fragment their ACK sets.
    pub fn next_id(&self)->Result<u64> {
        self.reserve_operation_ids(1)
    }
    /// Reserve an exclusive operation range for an explicitly delegated native
    /// producer. Unused operation IDs do not admit requests or hold resources.
    pub fn reserve_operation_ids(&self,count:u64)->Result<u64> {
        self.check()?;
        if count==0 {return Err(DataFlowError::Invalid("empty operation range".into()));}
        self.sequence.try_update(Ordering::AcqRel,Ordering::Acquire,|value|value.checked_add(count).filter(|end|*end<=1u64<<63))
            .map_err(|_|DataFlowError::Exhausted("native request/operation identity".into()))
    }
    /// Native workflows issue contiguous IDs within the original request.
    /// Names and raw wire callers retain the low half of the ID space; native
    /// operations use the high half, so mixing those APIs cannot collide.
    /// This is only issuance bookkeeping, not a second admission authority.
    pub fn next_operation_id(&self,request:u64)->Result<u64> {
        self.reserve_request_operation_ids(request,1)
    }
    pub fn reserve_request_operation_ids(&self,request:u64,count:u64)->Result<u64> {
        self.check()?;
        if request==0 || count==0 {return Err(DataFlowError::Invalid("request operation range".into()));}
        let counter={let mut counters=self.operation_sequences.lock();
            if !counters.contains_key(&request) && counters.len()>=65536 {
                return Err(DataFlowError::Exhausted("native operation request issuers".into()));
            }
            counters.entry(request).or_insert_with(||std::sync::Arc::new(AtomicU64::new(1u64<<63))).clone()
        };
        counter.try_update(Ordering::AcqRel,Ordering::Acquire,|value|value.checked_add(count))
            .map_err(|_|DataFlowError::Exhausted("native request operation identity".into()))
    }
    /// Requests use a distinct continuous namespace. Operation IDs interleaved
    /// here would leave permanent holes in the MM's retired-request watermark.
    /// Every issued ID must be explicitly released, including failed setup.
    pub fn next_request_id(&self)->Result<u64> {
        self.check()?;
        self.request_sequence.try_update(Ordering::AcqRel,Ordering::Acquire,|value|
            value.checked_add(1))
            .map_err(|_|DataFlowError::Exhausted("native request identity".into()))
    }
    fn check(&self) -> Result<()> {
        if self.pid != std::process::id() {return Err(DataFlowError::Stale("native client inherited across fork".into()));}
        if self.closed.load(Ordering::Acquire) {return Err(DataFlowError::Stopping);}
        Ok(())
    }
    /// One bounded metadata/control exchange. Tensor payloads use native views.
    /// A failed exchange is not retried: the caller must reconcile its exact
    /// operation ID, since loss of a response is not proof of non-commit.
    pub fn call(&self, request: Value) -> Result<Value> {
        omni_native_runtime::task::block_on(self.call_async(request))
    }
    /// Native async exchange shared by every MM method. Compatibility callers
    /// above still block their calling thread; async Python uses this directly.
    pub async fn call_async(&self, request: Value) -> Result<Value> {
        self.call_observed_async(request).await.result
    }
    /// Preserve the original admission/exchange/response; do not infer whether
    /// bytes were submitted from an error's type or diagnostic text. Callers
    /// still validate their operation-specific physical receipt before release.
    pub async fn call_observed_async(&self,request:Value)->RpcCallOutcome {
        let mut progress=RpcCallProgress::NotSubmitted;
        let result=self.call_with_progress(request,&mut progress).await;
        RpcCallOutcome {progress,result}
    }
    async fn call_with_progress(&self,request:Value,progress:&mut RpcCallProgress)->Result<Value> {
        self.check()?;
        let bounded=super::history_diagnostics::enabled();
        let raw=request.get("request").filter(|value|value.is_object()).unwrap_or(&request);
        let diagnostic_request=if bounded {raw.get("request").and_then(Value::as_u64).unwrap_or(0)} else {0};
        let diagnostic_operation=if bounded {["producer_operation","snapshot_operation","operation_id","allocation_operation"].iter().find_map(|name|raw.get(*name).and_then(Value::as_u64)).unwrap_or(0)} else {0};
        let operation_name=if bounded {match raw.get("operation").and_then(Value::as_str) {
            Some("prepare_resources")=>"rpc.prepare_resources",
            Some("prepare_checkpoint_resources")=>"rpc.prepare_checkpoint_resources",
            Some("submit_sequence_allocation")=>"rpc.submit_sequence_allocation",
            Some("submit_native_producer")=>"rpc.submit_native_producer",
            Some("release_prepared_allocation")=>"rpc.release_prepared_allocation",
            Some("retire_operation")=>"rpc.retire_operation",
            Some("retire_operations")=>"rpc.retire_operations",
            Some("retire_native_operations")=>"rpc.retire_native_operations",
            Some("retire_sequence_snapshot")=>"rpc.retire_sequence_snapshot",
            Some("submit_sequence_output")=>"rpc.submit_sequence_output",
            Some("release_sequence_snapshot")=>"rpc.release_sequence_snapshot",
            Some("seal_native_producer")=>"rpc.seal_native_producer",
            Some("submit_sequence_prepare")=>"rpc.submit_sequence_prepare",
            _=>match request.get("method").and_then(Value::as_str) {
                Some("observe_operations")=>"rpc.observe_operations",
                Some("observe_tensor_producer")=>"rpc.observe_tensor_producer",
                _=>"rpc.other",
            },
        }} else {"rpc.other"};
        let bounded_timer=super::history_diagnostics::Timer::wall(diagnostic_request,diagnostic_operation,operation_name);
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"))
            && request.get("method").and_then(Value::as_str)==Some("transfer")
            && matches!(request.get("request").and_then(|r|r.get("operation")).and_then(Value::as_str),Some("submit_prefix_match"|"submit_allocation_groups"))
            || std::env::var_os("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let begin_mono=if trace {crate::service::observability::monotonic_ns() as f64/1_000_000_000.0}else{0.0};
        let started=std::time::Instant::now();
        let max_frame_bytes=self.limits.max_frame_bytes;
        let (mut frame,route,request,routed,encoded)=omni_native_runtime::task::submit_cpu(move || {
            let route = if let Some(route) = fast_route(&request) {
                route
            } else {
                let parsed:ServiceRequest=ServiceRequest::deserialize(&request)?;
                let route=RpcRoute {
                    observation:matches!(
                        &parsed,
                        ServiceRequest::ObserveTensorProducer {..}
                            | ServiceRequest::ObserveOperations {..}
                            | ServiceRequest::ObserveRequestRelease {..}
                            | ServiceRequest::Transfer {
                                request: crate::service::transfers::TransferRequest::PrepareResources {..}
                                    | crate::service::transfers::TransferRequest::PrepareCheckpointResources {..}
                                    | crate::service::transfers::TransferRequest::AcquireCheckpointStaging {..}
                                    | crate::service::transfers::TransferRequest::NextCheckpointStaging {..}
                                    | crate::service::transfers::TransferRequest::WaitServingDrained {..}
                            }
                    ),
                    control:parsed.is_control(),data_preferred_control:parsed.prefers_data_capacity(),registration:matches!(&parsed,ServiceRequest::Register {..}),
                    verified_release:matches!(
                        &parsed,
                        ServiceRequest::ReleaseRequestResources { verify_global_integrity: true, .. }
                            | ServiceRequest::Transfer { request: crate::service::transfers::TransferRequest::ReleaseRequest { verify_global_integrity: true, .. } }
                    ),
                    release:match &parsed {ServiceRequest::Transfer {request:crate::service::transfers::TransferRequest::ReleaseRequest {owner,request,..}}=>Some((*owner,*request)),_=>None},
                };
                drop(parsed);
                route
            };
            let routed=started.elapsed();
            let frame=serde_json::to_vec(&request)?;
            let encoded=started.elapsed();
            if frame.len()>=max_frame_bytes {return Err(DataFlowError::Invalid("native request frame bound".into()));}
            let diagnostic=if trace {RpcTrace::capture(&request)} else {RpcTrace::default()};
            drop(request);
            Ok((frame,route,diagnostic,routed,encoded))
        }).map_err(|_|DataFlowError::Stopping)?.await.ok_or(DataFlowError::Stopping)??;
        if route.observation {
            let client=self.observation_client().await?;
            let connected=started.elapsed();
            let frame_bytes=frame.len();
            let pending=client.exchange(frame).map_err(transport_error)?;
            *progress=RpcCallProgress::Submitted;
            let submitted=started.elapsed();
            let bytes=pending.await.ok_or(DataFlowError::Stopping)?.map_err(transport_error)?;
            let received=started.elapsed();
            let reply=omni_native_runtime::task::submit_cpu(move ||serde_json::from_slice::<Reply>(&bytes))
                .map_err(|_|DataFlowError::Stopping)?.await.ok_or(DataFlowError::Stopping)?
                .map_err(|error| {self.observation_failed.store(true,Ordering::Release);client.close();DataFlowError::Protocol(error)})?;
            *progress=RpcCallProgress::ReplyDecoded;
            if trace {
                use std::io::Write;
                let decoded=started.elapsed();
                let line=format!("[ttft.v2.rpc.multiplex] pid={} method={} operation={} request={} owner_epoch={} owner_id={} operation_id={} bytes={} begin_mono={:.9} end_mono={:.9} route_ms={:.3} encode_ms={:.3} connect_ms={:.3} submit_ms={:.3} queued_io_reply_ms={:.3} decode_cpu_and_queue_ms={:.3} total_ms={:.3}\n",
                    std::process::id(),request.method,request.operation,request.request,request.owner_epoch,request.owner_id,request.operation_id,frame_bytes,
                    begin_mono,begin_mono+decoded.as_secs_f64(),routed.as_secs_f64()*1000.0,(encoded-routed).as_secs_f64()*1000.0,
                    (connected-encoded).as_secs_f64()*1000.0,(submitted-connected).as_secs_f64()*1000.0,
                    (received-submitted).as_secs_f64()*1000.0,(decoded-received).as_secs_f64()*1000.0,decoded.as_secs_f64()*1000.0);
                let _=std::io::stderr().write_all(line.as_bytes());
            }
            if bounded {
                use super::history_diagnostics::observe;
                observe("rpc.cpu_route_wall",diagnostic_request,diagnostic_operation,routed,true);
                observe("rpc.cpu_encode_wall",diagnostic_request,diagnostic_operation,encoded-routed,true);
                observe("rpc.multiplex_reply_wall",diagnostic_request,diagnostic_operation,received-submitted,true);
                observe("rpc.multiplex_decode_wall",diagnostic_request,diagnostic_operation,started.elapsed()-received,true);
            }
            let result=match reply {
                Reply::Ok {data}=>Ok(data),
                Reply::Error {kind,message}=>Err(DataFlowError::from_wire(&kind,message)),
            };bounded_timer.finish(result.is_ok());return result;
        }
        frame.push(b'\n');
        let frame_bytes=frame.len();
        let pool = if route.control {&self.control} else {&self.data};
        let io_started=started.elapsed();
        // Startup registration can allocate and pin large physical arenas.
        // Its execution time is not a wire-framing timeout. Keep the same
        // owned IO/fence and never retry an ambiguously committed mutation.
        let reply_wait=if route.registration {
            omni_native_runtime::io::framed::ReplyWait::OperationDeadline(self.limits.registration_timeout)
        } else if route.verified_release {
            // Verified request release awaits MM global-integrity handoff before
            // returning; keep client reply deadline strictly above MM's bounded
            // integrity wait so server rejections are decoded instead of racing framing_timeout.
            omni_native_runtime::io::framed::ReplyWait::OperationDeadline(self.limits.framing_timeout.saturating_add(Duration::from_secs(15)))
        } else {omni_native_runtime::io::framed::ReplyWait::FramingDeadline};
        let pending=if route.data_preferred_control {
            self.data.exchange_either_async(&self.control,frame,reply_wait).await
        }else{pool.exchange_async(frame,reply_wait).await}.map_err(transport_error)?;
        *progress=RpcCallProgress::Submitted;
        let mut response=pending.await.ok_or_else(||DataFlowError::Stale("native IO runtime stopped".into()))?
            .map_err(transport_error)?;
        let borrowed=io_started+response.borrowed;
        let written=io_started+response.written;
        let received=io_started+response.received;
        let reply: Reply = serde_json::from_slice(&response.bytes)?;
        *progress=RpcCallProgress::ReplyDecoded;
        let decoded=started.elapsed();
        if trace {
            use std::io::Write;
            let line=format!("[ttft.v2.rpc] pid={} method={} operation={} request={} owner_epoch={} owner_id={} operation_id={} bytes={} begin_mono={:.9} end_mono={:.9} route_ms={:.3} encode_ms={:.3} borrow_ms={:.3} pool_entry_ms={:.3} admission_ms={:.3} dispatch_ms={:.3} connection_permit_ms={:.3} connection_setup_ms={:.3} reused={} write_ms={:.3} reply_ms={:.3} post_receive_ms={:.3} total_ms={:.3}\n",
                std::process::id(),request.method,request.operation,request.request,request.owner_epoch,request.owner_id,request.operation_id,frame_bytes,begin_mono,begin_mono+decoded.as_secs_f64(),
                routed.as_secs_f64()*1000.0,(encoded-routed).as_secs_f64()*1000.0,
                (borrowed-encoded).as_secs_f64()*1000.0,((borrowed-encoded)-response.borrowed).as_secs_f64()*1000.0,response.admitted.as_secs_f64()*1000.0,
                (response.dispatched-response.admitted).as_secs_f64()*1000.0,
                (response.permitted-response.dispatched).as_secs_f64()*1000.0,
                (response.borrowed-response.permitted).as_secs_f64()*1000.0,response.reused,
                (written-borrowed).as_secs_f64()*1000.0,
                (received-written).as_secs_f64()*1000.0,(decoded-received).as_secs_f64()*1000.0,decoded.as_secs_f64()*1000.0);
            let _=std::io::stderr().write_all(line.as_bytes());
        }
        if bounded {
            use super::history_diagnostics::observe;
            observe("rpc.cpu_route_wall",diagnostic_request,diagnostic_operation,routed,true);
            observe("rpc.cpu_encode_wall",diagnostic_request,diagnostic_operation,encoded-routed,true);
            observe("rpc.pool_entry_wall",diagnostic_request,diagnostic_operation,(borrowed-encoded).saturating_sub(response.borrowed),true);
            observe("rpc.admission_wall",diagnostic_request,diagnostic_operation,response.admitted,true);
            observe("rpc.dispatch_wall",diagnostic_request,diagnostic_operation,response.dispatched-response.admitted,true);
            observe("rpc.connection_permit_wall",diagnostic_request,diagnostic_operation,response.permitted-response.dispatched,true);
            observe("rpc.connection_setup_wall",diagnostic_request,diagnostic_operation,response.borrowed-response.permitted,true);
            observe("rpc.reply_wall",diagnostic_request,diagnostic_operation,received-written,true);
        }
        if let Reply::Ok {data}=&reply {
            if route.release.is_some()
                && data.get("released").and_then(Value::as_bool).is_none() {
                // A framed success envelope is not a release acknowledgement.
                // Keep local ownership bookkeeping when its evidence is invalid.
                return Err(DataFlowError::Invalid("native release acknowledgement".into()));
            }
        }
        if !self.closed.load(Ordering::Acquire) { response.accept(); }
        let result=match reply {
            Reply::Ok {data} => {
                if let Some((owner,request))=route.release {
                    if owner==self.token {self.operation_sequences.lock().remove(&request);}
                }
                Ok(data)
            },
            Reply::Error {kind, message} => Err(DataFlowError::from_wire(&kind,message)),
        };bounded_timer.finish(result.is_ok());result
    }
    /// One bounded, event-driven observation. Expiry returns a ledger snapshot;
    /// it does not impose an execution deadline or replay a mutation.
    pub async fn release_native_readers_async(&self,owner:OwnerToken,request:u64,operations:&[u64])->Result<()> {
        let wait_ms=(self.limits.framing_timeout.as_millis()/2).clamp(1,1000) as u64;
        for batch in operations.chunks(256) {
            loop {
                let response=self.call_async(serde_json::json!({"method":"transfer","request":{
                    "operation":"release_native_readers","owner":owner,"request":request,
                    "operations":batch,"wait_ms":wait_ms}})).await?;
                match response["released"].as_bool() {
                    Some(true)=>break,
                    Some(false)=>{},
                    None=>return Err(DataFlowError::Invalid("reader release acknowledgement".into())),
                }
            }
        }
        Ok(())
    }
    /// Event-driven allocation release with optional atomic receipt retirement.
    /// Bounded wait_ms avoids client sleep/retry loops without adding a timeout.
    pub async fn release_prepared_allocation_async(&self,owner:OwnerToken,request:u64,
        allocation_operation:u64,retire_receipt:bool)->Result<()> {
        let wait_ms=(self.limits.framing_timeout.as_millis()/2).clamp(1,1000) as u64;
        loop {
            let response=self.call_async(serde_json::json!({"method":"transfer","request":{
                "operation":"release_prepared_allocation","owner":owner,"request":request,
                "allocation_operation":allocation_operation,"retire_receipt":retire_receipt,
                "wait_ms":wait_ms}})).await?;
            match response["released"].as_bool() {
                Some(true)=>return Ok(()),
                Some(false)=>{},
                None=>return Err(DataFlowError::Invalid("allocation release acknowledgement".into())),
            }
        }
    }
    /// Unified MM request resource acquisition (tmp + global_param in one RPC).
    pub async fn acquire_request_resources_async(&self, body: Value) -> Result<Value> {
        let mut payload = body;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("method".into(), Value::String("acquire_request_resources".into()));
        }
        self.call_async(payload).await
    }
    /// Unified MM request resource publication (tmp + global_param in one RPC).
    pub async fn publish_request_resources_async(&self, body: Value) -> Result<Value> {
        let mut payload = body;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("method".into(), Value::String("publish_request_resources".into()));
        }
        self.call_async(payload).await
    }
    /// Unified MM request resource release (retire ops + snapshots + allocations + tmp + optional request release).
    pub async fn release_request_resources_async(&self, body: Value) -> Result<Value> {
        let mut payload = body;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("method".into(), Value::String("release_request_resources".into()));
        }
        self.call_async(payload).await
    }
    /// Batch-release sequence snapshots and prepared allocations for the same
    /// request in a single RPC round-trip, retrying only remaining allocations.
    pub async fn release_prepared_resources_async(
        &self,
        owner: OwnerToken,
        request: u64,
        mut snapshot_operations: Vec<u64>,
        mut allocation_operations: Vec<u64>,
        retire_receipt: bool,
    ) -> Result<()> {
        if snapshot_operations.is_empty() && allocation_operations.is_empty() {
            return Ok(());
        }
        let wait_ms = (self.limits.framing_timeout.as_millis() / 2).clamp(1, 1000) as u64;
        loop {
            let response = self.call_async(serde_json::json!({"method":"transfer","request":{
                "operation":"release_prepared_resources","owner":owner,"request":request,
                "snapshot_operations":snapshot_operations,
                "allocation_operations":allocation_operations,
                "retire_receipt":retire_receipt,
                "wait_ms":wait_ms}})).await?;
            snapshot_operations.clear();
            if allocation_operations.is_empty() {
                return Ok(());
            }
            let released: std::collections::HashSet<u64> = response["released_allocations"]
                .as_array()
                .ok_or_else(|| DataFlowError::Invalid("prepared resource release acknowledgement".into()))?
                .iter()
                .filter_map(Value::as_u64)
                .collect();
            allocation_operations.retain(|op| !released.contains(op));
            if allocation_operations.is_empty() {
                return Ok(());
            }
        }
    }
    async fn observation_client(&self)->Result<Arc<omni_native_runtime::io::multiplex::Client>> {
        if self.observation_failed.load(Ordering::Acquire) {return Err(DataFlowError::Stale("observation channel connection failed".into()));}
        let shard_count=self.limits.data_connections.clamp(1,OBSERVATION_SHARDS);
        let shard=self.observation_next.fetch_add(1,Ordering::Relaxed)%shard_count;
        if let Some(client)=self.observation[shard].lock().clone() {return Ok(client);}
        let _connect=self.observation_connect[shard].lock().await;
        self.check()?;
        if self.observation_failed.load(Ordering::Acquire) {return Err(DataFlowError::Stale("observation channel connection failed".into()));}
        if let Some(client)=self.observation[shard].lock().clone() {return Ok(client);}
        let client=omni_native_runtime::io::multiplex::Client::connect(observation_socket(&self.socket),
            omni_native_runtime::io::multiplex::Limits {max_in_flight:self.limits.max_observations,
                max_frame_bytes:self.limits.max_frame_bytes,framing_timeout:self.limits.framing_timeout}).await.map_err(|error| {self.observation_failed.store(true,Ordering::Release);transport_error(error)})?;
        let mut slot=self.observation[shard].lock();
        if self.closed.load(Ordering::Acquire) {client.close();return Err(DataFlowError::Stopping);}
        *slot=Some(client.clone());Ok(client)
    }
    // Multiplexing gives each observation independent completion; a pending
    // ledger wait never leases a serial response connection.
    fn observation_wait_ms(&self)->u64 {0}
    pub async fn observe_operations_async(&self,owner:OwnerToken,request:u64,operations:&[u64])->Result<Value> {
        self.observe_operations_projection_async(owner,request,operations,false).await
    }
    pub async fn observe_operations_projection_async(&self,owner:OwnerToken,request:u64,operations:&[u64],native_completion:bool)->Result<Value> {
        let wait_ms=self.observation_wait_ms();
        self.call_async(serde_json::json!({"method":"observe_operations","owner":owner,
            "request":request,"operations":operations,"wait_ms":wait_ms,"native_completion":native_completion})).await
    }
    pub async fn tensor_producer_layout_async(&self,owner:OwnerToken,request:u64,operation:u64)->Result<Value> {
        // The ordinary, uncontended path retains one layout RPC. Only pending
        // allocation uses the bounded native observation lane.
        match self.call_async(serde_json::json!({"method":"tmp","request":{"operation":"producer_layout",
            "owner":owner,"request":request,"operation_id":operation}})).await {
            Err(DataFlowError::Busy(_))=>{},result=>return result,
        }
        let wait_ms=self.observation_wait_ms();
        loop {
            let result=self.call_async(serde_json::json!({"method":"observe_tensor_producer",
                "owner":owner,"request":request,"operation":operation,"wait_ms":wait_ms})).await?;
            if !result["views"].is_null() {return Ok(result);}
        }
    }
    pub async fn observe_request_release_async(&self,owner:OwnerToken,request:u64)->Result<Value> {
        // Keep release observation bounded per poll (<= 1000ms) so caller-side
        // `wait_request_release_async` deadlines execute and report pending
        // operation diagnostics instead of blocking indefinitely on wait_ms=0.
        let wait_ms=match self.observation_wait_ms() {0=>1000,ms=>ms.min(1000)};
        self.call_async(serde_json::json!({"method":"observe_request_release","owner":owner,
            "request":request,"wait_ms":wait_ms})).await
    }
    /// True only for loss of this MM incarnation; local close is a normal
    /// completion (false). Request errors and timeouts never feed this path.
    pub async fn wait_disconnect_async(&self)->Result<bool> {
        if self.pid!=std::process::id() {return Err(DataFlowError::Stale("native client inherited across fork".into()));}
        let observation={
            let owner=self.owner.lock();
            if self.closed.load(Ordering::Acquire) {return Ok(false);}
            match owner.as_ref() {Some(owner)=>owner.observe_disconnect()?,None=>return Ok(false)}
        };
        let result=observation.await.ok_or_else(||DataFlowError::Stopping)?;
        if self.closed.load(Ordering::Acquire) {return Ok(false);}
        result?;
        Ok(true)
    }
    pub fn close(&self) {
        if self.pid!=std::process::id() {return;}
        if self.closed.swap(true, Ordering::AcqRel) {return;}
        {let _requests=self.requests.lock();self.requests_changed.notify_waiters();}
        self.operation_sequences.lock().clear();
        self.data.close(); self.control.close();
        for slot in &self.observation {
            if let Some(client)=slot.lock().take() {client.close();}
        }
        drop(self.owner.lock().take());
    }
}
impl Drop for RpcClient {fn drop(&mut self) {self.close();}}

#[cfg(test)]
mod tests;

fn transport_error(error: std::io::Error) -> DataFlowError {
    if error.get_ref().is_some_and(|e|e.is::<omni_native_runtime::io::framed::Closed>()) { return DataFlowError::Stopping; }
    match error.kind() {
        std::io::ErrorKind::InvalidInput | std::io::ErrorKind::InvalidData => DataFlowError::Invalid(error.to_string()),
        std::io::ErrorKind::WouldBlock => DataFlowError::Busy(error.to_string()),
        _ => DataFlowError::Io(error),
    }
}

impl RpcClient {
    /// Bounded multi-input metadata reads, preserving caller order. Descriptors
    /// are validated again by the original MM operation when actually borrowed.
    pub async fn tensor_layouts_async(&self,owner:OwnerToken,request:u64,names:&[String])->Result<Vec<Value>> {
        let mut layouts=Vec::with_capacity(names.len());
        for names in names.chunks(256) {
            let reply=self.call_async(serde_json::json!({"method":"tmp","request":{
                "operation":"read_tensors","owner":owner,"request":request,"names":names}})).await?;
            let batch=reply["layouts"].as_array().filter(|v|v.len()==names.len())
                .ok_or_else(||DataFlowError::Invalid("tensor layout batch coverage".into()))?;
            layouts.extend(batch.iter().cloned());
        }
        Ok(layouts)
    }
}
