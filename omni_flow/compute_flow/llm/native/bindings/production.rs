//! Native KV generate lifecycle. Capture/preparation is supplied
//! by the original typed provider; accepted output and resource IO never call a
//! Python orchestration callback. Business tensor hooks need a separate adapter.
use std::{collections::BTreeMap,future::Future,pin::Pin,sync::{Arc,Mutex,atomic::{AtomicBool,Ordering}}};
use omni_flow_llm_engine::{self as engine,generate::{self,CompletedIds,Prepared,Scheduled},
    graph_service::GraphOutput,output::GenerationFrame,TokenOutput};
use omni_flow_data_flow_v2::{DataFlowError,Result,sdk::forward_owner::{Lease,Producer,ProducerGuard}};
use omni_native_runtime::io::StateMutex;
use crate::resources::prepared_output::PreparedOutputGroup;
#[path="production_prepare.rs"]
pub(crate) mod preparation;
type PublicationCompletion=omni_flow_data_flow_v2::global_param::transfers::PublicationCompletion;
type PublicationContext=omni_flow_data_flow_v2::sdk::publication_context::NativePublicationContext;
type Index=Arc<StateMutex<engine::proofs::ProofIndex<Producer>>>;
// Original guards are retained before preparation IO, including partial
// preparation failures. Each guard owns its existing MM completion state.
type Writers=Arc<StateMutex<Vec<ProducerGuard>>>;
pub(crate) type Preparation=Pin<Box<dyn Future<Output=Result<Ready>>+Send>>;
pub(crate) type Assembly=Pin<Box<dyn Future<Output=Result<Option<Assembled>>>+Send>>;
#[path="output_timing.rs"]
mod output_timing;
/// Assembly completes before scheduler/history preparation. The preparation is
/// lazy: constructing it must not start resource IO. Assembly's accepted IO and
/// input views remain in the original provider/cursor through activation finish.
pub(crate) struct Assembled {
    pub outputs:engine::assembly_fields::Exports<serde_json::Value>,
    pub inputs:crate::resources::graph_inputs::Fields,
    pub preparation:Preparation,
}
/// Native assembly cursor. Captured input owners live in this cursor until the
/// activation drains; each invocation advances only after the previous round's
/// scheduler fence and selected publication policy. No Python framework callback is permitted.
pub(crate) type Preparations=Box<dyn FnMut()->Assembly+Send>;
fn combine_shared_errors(errors:Vec<Arc<DataFlowError>>)->Arc<DataFlowError> {
    if errors.len()==1 {return errors.into_iter().next().unwrap();}
    if !errors.is_empty() && errors.iter().all(|e|matches!(&**e,DataFlowError::Cancelled)) {
        return Arc::new(DataFlowError::Cancelled);
    }
    let message=errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ");
    if errors.iter().any(|e|matches!(&**e,DataFlowError::Quarantined(_))) {
        Arc::new(DataFlowError::Quarantined(message))
    } else if errors.iter().all(|e|matches!(&**e,DataFlowError::Exhausted(_)|DataFlowError::Cancelled)) {
        Arc::new(DataFlowError::Exhausted(message))
    } else if errors.iter().all(|e|matches!(&**e,DataFlowError::Exhausted(_)|DataFlowError::OperationFailed(_)|DataFlowError::Cancelled)) {
        Arc::new(DataFlowError::OperationFailed(message))
    } else {
        Arc::new(DataFlowError::Quarantined(message))
    }
}

fn invalid(e:impl ToString)->DataFlowError {DataFlowError::Invalid(e.to_string())}
fn uncertain(e:impl ToString)->DataFlowError {DataFlowError::Quarantined(e.to_string())}
fn is_definite_settled_error(error:&DataFlowError)->bool {
    matches!(
        error,
        DataFlowError::Exhausted(_)
            | DataFlowError::OperationFailed(_)
            | DataFlowError::Cancelled
    ) || matches!(
        error,
        DataFlowError::Metadata(msg) | DataFlowError::Transfer(msg)
            if msg.contains("command not allowed when used memory > 'maxmemory'")
                || msg.contains("OOM command not allowed")
                || msg.contains("OOM: command not allowed")
                || msg.contains("OOM_ROLLED_BACK:")
                || msg.contains("provider heartbeat is not confirmed")
    )
}
fn clone_definite_settled_error(error:&DataFlowError)->DataFlowError {
    match error {
        DataFlowError::Cancelled=>DataFlowError::Cancelled,
        DataFlowError::Exhausted(msg)=>DataFlowError::Exhausted(msg.clone()),
        _=>DataFlowError::OperationFailed(error.to_string()),
    }
}
fn collapse_settled_errors(errors:&[DataFlowError])->DataFlowError {
    let message=errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ");
    if !errors.is_empty() && errors.iter().all(is_definite_settled_error) {
        if errors.iter().all(|error|matches!(error,DataFlowError::Cancelled)) {return DataFlowError::Cancelled;}
        if errors.iter().all(|error|matches!(error,DataFlowError::Exhausted(_)|DataFlowError::Cancelled)) {return DataFlowError::Exhausted(message);}
        return DataFlowError::OperationFailed(message);
    }
    uncertain(message)
}
fn trace_failure(stage:&str,error:&impl std::fmt::Display) {
    if std::env::var("OMNI_FLOW_RPC_STAGE_DIAGNOSTICS").as_deref()==Ok("1") {
        eprintln!("[detail.llm.cleanup] pid={} stage={stage} error={error}",std::process::id());
    }
}

/// Embedding preparation is model computation with parent-owned outputs,
/// independent of tokenization. Both fixed token rows and dynamic conditioning
/// use the same describe/allocate/write/drain transaction.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EmbeddingRequest {
    rid:String,request:u64,rows:Vec<Vec<i32>>,replicas:std::num::NonZeroUsize,
    #[serde(default)] aux:serde_json::Map<String,serde_json::Value>,
    #[serde(default)] declaration:Option<EmbeddingDeclaration>,
    #[serde(default)] serving:Option<(u64,u64)>,
}
use engine::request::EmbeddingDeclaration;

/// Direct Rust business callers share the SDK transaction and its original MM
/// owner. This service is an ABI adapter, not a new scheduling/ownership layer.
pub(crate) struct EmbeddingService {
    pub transport:Arc<engine::TokenEngine>,
    pub resources:crate::resources::NativeResources,
    pub replicas:std::num::NonZeroUsize,
    pub serving:Option<(u64,u64)>,
}
impl omni_native_runtime::service_abi::Service for EmbeddingService {
    fn call(&self,bytes:Vec<u8>)->omni_native_runtime::service_abi::ServiceFuture {
        let transport=self.transport.clone();let resources=self.resources.clone();
        let replicas=self.replicas;let serving=self.serving;
        Box::pin(async move {
            let result=async {
                let input:engine::request::EmbeddingInput=serde_json::from_slice(&bytes)?;
                if input.version!=1 {return Err(invalid("unsupported native embedding service version"));}
                let request=resources.native_client().resolve_named_request(&input.request,input.session.as_deref())?;
                embedding_outputs(transport,resources,EmbeddingRequest {
                    rid:input.request,request,rows:input.rows,replicas,aux:input.aux,
                    declaration:input.declaration,serving,
                }).await
            }.await;
            let reply=match result {
                Ok(data)=>serde_json::json!({"status":"ok","data":data}),
                Err(error)=>serde_json::to_value(omni_flow_data_flow_v2::protocol::Response::error(&error))
                    .expect("native embedding error"),
            };
            serde_json::to_vec(&reply).expect("native embedding response")
        })
    }
}
pub(crate) async fn embedding_outputs(
    transport:Arc<engine::TokenEngine>,resources:crate::resources::NativeResources,
    mut input:EmbeddingRequest,
)->Result<serde_json::Value> {
    use serde_json::{json,Value};
    let client=resources.native_client();
    if input.rid.is_empty() || input.replicas.get()>256 || input.rows.iter().flatten().any(|id|*id<0) {
        return Err(invalid("invalid embedding lookup request"));
    }
    if ["native_serving_computation","native_action","native_embedding_phase","bundle"]
        .iter().any(|field|input.aux.contains_key(*field)) {
        return Err(invalid("embedding business metadata cannot override resource authority"));
    }
    let dynamic=input.declaration.is_none();
    let operation=if let Some((serving,epoch))=input.serving {
        let operation=client.next_operation_id(input.request)?;
        client.submit_serving_computation_async(input.request,operation,serving,epoch,if dynamic{2}else{1}).await?;
        input.aux.insert("native_serving_computation".into(),json!({
            "owner":client.owner()?,"request":input.request,"operation":operation}).to_string().into());
        Some(operation)
    } else {None};
    let lookup=|aux| {
        let transport=transport.clone();let rid=input.rid.clone();let rows=input.rows.clone();let replicas=input.replicas;
        async move {
            let failure=|error:std::io::Error|if error.kind()==std::io::ErrorKind::InvalidData {
                uncertain(error)
            }else{DataFlowError::OperationFailed(error.to_string())};
            let replies=transport.embedding_lookup(rid,rows,aux,replicas).map_err(failure)?.join().await.map_err(failure)?;
            replies.into_iter().next().ok_or_else(||uncertain("embedding lookup returned no physical reply"))
        }
    };
    let result=async {
        let declaration=match input.declaration.take() {
            Some(declaration)=>declaration,
            None=>{
                let mut aux=input.aux.clone();aux.insert("native_action".into(),"describe_embedding_outputs".into());
                serde_json::from_value::<EmbeddingDeclaration>(lookup(aux).await?)?
            },
        };
        let names=declaration.names.clone();
        let bundle=resources.prepare_external_outputs_serving_owned(input.request,declaration.names,
            declaration.specs,"cpu",1,None).await?;
        let work=async {
            let mut aux=input.aux.clone();aux.insert("native_action".into(),"write_embedding_outputs".into());
            aux.insert("native_embedding_phase".into(),usize::from(dynamic).into());
            aux.insert("bundle".into(),serde_json::to_value(&bundle)?);
            lookup(aux).await?;
            let sources:Value=serde_json::from_str(&resources.await_external_outputs_owned(bundle.clone()).await?)?;
            Ok(json!({"logical_names":names,"device":"cpu","sources":sources}))
        }.await;
        if let Err(error)=&work {
            // An invalid wire response cannot authorize retiring worker buffers.
            // Original MM owners stay live for the enclosing quarantine path.
            if !matches!(error,DataFlowError::Quarantined(_)) {
                if let Err(cleanup)=resources.release_external_outputs_owned(bundle).await {
                    return Err(uncertain(format!("{error}; embedding output rollback: {cleanup}")));
                }
            }
        }
        work
    }.await;
    if matches!(&result,Err(DataFlowError::Quarantined(_))) {return result;}
    if let Some(operation)=operation {
        if let Err(cleanup)=client.finish_serving_computation_async(input.request,operation,result.is_err()).await {
            return Err(uncertain(format!("embedding computation fence: {cleanup}; result: {}",
                result.as_ref().err().map(ToString::to_string).unwrap_or_default())));
        }
    }
    result
}

/// Join worker retirement and original parent allocations in one owned call.
/// The capability roster must describe these exact owners; a successful release
/// for an unrelated workspace cannot authorize their retirement. KV writers
/// remain owned by their separate session/execution scope.
pub(crate) async fn release_external_workspace(
    client:engine::control::ControlClient,
    capabilities:Vec<Vec<serde_json::Value>>,
    workspaces:Vec<(crate::resources::workspace::NativeWorkspace,Option<u64>)>,
)->Result<()> {
    validate_external_workspaces(&capabilities,&workspaces)?;
    // Failed preparation already retired these exact owners after worker
    // rollback. A cancelled observer can safely repeat cleanup without issuing
    // a second remote release. Never infer this from a Python exception type.
    let mut retired=0;
    for (owner,_) in &workspaces {if owner.is_retired_owned().await {retired+=1;}}
    if retired==workspaces.len() {return Ok(());}
    if retired!=0 {return Err(uncertain("external workspace owners partially retired"));}
    client.exchange("external_workspace_release",serde_json::Map::from_iter([
        ("capabilities_by_consumer".into(),serde_json::to_value(capabilities)?),
    ])).await?;
    // Even a known worker error does not authorize parent reuse. Only success
    // reaches this point; join all local siblings before reporting any error.
    retire_external_workspaces(workspaces).await
}

/// Preparation and settled rollback retain the same original local owners.
/// Unknown physical outcomes retain them; only the worker's confirmed rollback
/// authorizes local retirement. No separate allocation registry is introduced.
pub(crate) async fn prepare_external_workspace(
    client:engine::control::ControlClient,
    parameters:serde_json::Map<String,serde_json::Value>,
    workspaces:Vec<(crate::resources::workspace::NativeWorkspace,Option<u64>)>,
)->Result<()> {
    let capabilities:Vec<Vec<serde_json::Value>>=serde_json::from_value(parameters.get("capabilities_by_consumer")
        .cloned().ok_or_else(||invalid("workspace preparation has no capabilities"))?)?;
    validate_external_workspaces(&capabilities,&workspaces)?;
    for (owner,_) in &workspaces {
        if owner.is_retired_owned().await {return Err(invalid("cannot prepare a retired workspace"));}
    }
    match client.prepare_external_workspace(parameters).await {
        Err(DataFlowError::OperationFailed(failure))=>{
            retire_external_workspaces(workspaces).await.map_err(|cleanup|
                uncertain(format!("{failure}; workspace preparation retirement: {cleanup}")))?;
            Err(DataFlowError::OperationFailed(failure))
        },
        result=>result,
    }
}
fn validate_external_workspaces(
    capabilities:&[Vec<serde_json::Value>],
    workspaces:&[(crate::resources::workspace::NativeWorkspace,Option<u64>)],
)->Result<()> {
    let mut expected=std::collections::BTreeSet::new();
    for (owner,stream) in workspaces {
        owner.validate_retirement_stream(*stream)?;
        for capability in owner.peer_capabilities_owned() {
            if !expected.insert(serde_json::to_string(capability)?) {
                return Err(invalid("duplicate external workspace owner"));
            }
        }
    }
    let mut actual=std::collections::BTreeSet::new();
    if capabilities.is_empty() || capabilities.len()>256 || workspaces.is_empty() {
        return Err(invalid("external workspace requires original owners and consumers"));
    }
    for row in capabilities {
        if row.is_empty() {return Err(invalid("empty external workspace consumer"));}
        for capability in row {
            if !actual.insert(serde_json::to_string(capability)?) {
                return Err(invalid("duplicate external workspace consumer capability"));
            }
        }
    }
    if actual!=expected {return Err(invalid("external workspace capabilities differ from original owners"));}
    Ok(())
}
async fn retire_external_workspaces(
    workspaces:Vec<(crate::resources::workspace::NativeWorkspace,Option<u64>)>,
)->Result<()> {
    let results=omni_native_runtime::task::collect_bounded(
        workspaces.into_iter().map(|(owner,stream)|async move {owner.retire_owned(stream).await}),
        std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await;
    let failures=results.into_iter().filter_map(Result::err).map(|error|error.to_string()).collect::<Vec<_>>();
    if failures.is_empty() {Ok(())}else{Err(uncertain(format!("external workspace retirement: {}",failures.join("; "))))}
}

pub(crate) struct PrefillHandoff {
    pub text:Option<String>,
    pub tokens:Vec<i64>,
    pub step:Vec<usize>,
}

/// Original owners captured by typed preparation, before scheduler dispatch.
/// Preparing code must retain partial allocations in its existing provider
/// registry; no allocation or object identity is reconstructed here.
pub(crate) struct Ready {
    pub execution:Prepared,
    pub prefill_handoff:Option<PrefillHandoff>,
    pub text_stop:Option<engine::text_stop::Stream>,
    checkpoint:Option<Arc<preparation::CheckpointCapture>>,
    pub content_cursor:Option<engine::emission::ContentCursor>,
    pub prefill_input:serde_json::Map<String,serde_json::Value>,
    pub identity_fields:(String,String),
    owner:Option<Arc<Execution>>,
    peer_sync_start:usize,
    pub outputs:Option<PreparedOutputGroup>,
    pub server_fields:Vec<String>,
    pub auxiliary:Option<PreparedOutputGroup>,
    pub auxiliary_fields:Vec<engine::output::AuxiliaryField>,
    pub auxiliary_server_fields:Vec<String>,
    pub forward_only:bool,
    pub only_prefill:bool,
    pub policy:engine::emission::Policy,
    pub triggers:BTreeMap<i64,String>,
    pub history_defaults:BTreeMap<String,serde_json::Value>,
    pub request_metadata_output_fields:BTreeMap<String,String>,
    pub kv_capacity_output_field:Option<String>,
    pub completion_metadata:serde_json::Map<String,serde_json::Value>,
    pub metadata:serde_json::Map<String,serde_json::Value>,
    pub pp:usize,
    pub tp:usize,
}
/// Persistent execution data contains only original resource owners and logical
/// cursors. Graph inputs, output grants, ACKs and emission buffers stay in the
/// activation below. Accepted IO receipts retain their backing until drained.
pub(crate) struct PeerSessionBinding {
    pub client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    pub request:u64,
    pub session_id:String,
    pub parameter:String,
    pub revision:String,
    pub domain_key:String,
    pub incarnation:u64,
    pub peers:Vec<omni_flow_data_flow_v2::global_param::peer_session::PeerParticipant>,
    pub last_epoch:Mutex<u64>,
    pub synced_pages:Mutex<usize>,
    pub synced_kv_end:Mutex<usize>,
    pub tail_history:Mutex<BTreeMap<String,serde_json::Map<String,serde_json::Value>>>,
    pub release_gate:omni_native_runtime::io::AsyncMutex<bool>,
}
impl PeerSessionBinding {
    pub(crate) async fn release(&self,cancel:bool,reason:&str)->Result<()> {
        let mut released=self.release_gate.lock().await;
        if *released {
            return Ok(());
        }
        match self.client
            .release_peer_session_incarnation_async(
                self.request,
                self.session_id.clone(),
                self.parameter.clone(),
                self.revision.clone(),
                self.domain_key.clone(),
                cancel,
                reason.to_owned(),
                (self.incarnation > 0).then_some(self.incarnation),
            )
            .await
        {
            Ok(_)=>{*released=true;Ok(())}
            Err(DataFlowError::NotFound(_))=>{*released=true;Ok(())}
            Err(error)=>Err(error),
        }
    }
}

#[derive(Clone,Copy,Default)]
pub(super) struct CommittedCursor {
    pub(super) kv:usize,
    pub(super) pending_token:Option<(i128,i128)>,
}
pub(crate) struct Execution {
    prompt_tail:Mutex<Option<(usize,serde_json::Map<String,serde_json::Value>)>>,
    feedback_fields:Vec<String>,
    pending_feedback:Mutex<BTreeMap<String,(omni_flow_data_flow_v2::tmp_param::TensorSpec,Arc<[u8]>)>>,
    peer_session:Option<Arc<PeerSessionBinding>>,
    lease:Lease,
    page_size:usize,
    lookahead:usize,
    kv_enabled:bool,
    bookkeeping:crate::compute_bookkeeping::State,
    prefill:Arc<engine::prefill::PrefillLedger>,
    proofs:Index,
    publications:StateMutex<Vec<Arc<Publication>>>,
    publication_lane:Option<Arc<omni_native_runtime::io::ordered::OrderedLane>>,
    publication_stride:usize,
    failed_inputs:StateMutex<Vec<crate::resources::graph_inputs::ForwardInputs>>,
    confirmed:Mutex<Option<(usize,usize)>>,
    context_published_slots:Mutex<std::collections::BTreeSet<u32>>,
    submission:StateMutex<()>,
    publication_failure:Mutex<Option<Arc<DataFlowError>>>,
    writers:Writers,
    policy:Mutex<(engine::emission::Policy,bool)>,
    metadata:Mutex<serde_json::Map<String,serde_json::Value>>,
    retained:bool,
    sampling:std::sync::OnceLock<Mutex<engine::sampling_state::Slot>>,
    spans:StateMutex<Vec<HeldSpan>>,
    temporary_spans:StateMutex<Vec<engine::writers::Span>>,
    retirement:std::sync::OnceLock<Arc<engine::writers::HeldWriters>>,
    routed_dp_rank:Option<u32>,
    committed:Mutex<CommittedCursor>,
    cursor_rewound:AtomicBool,
}
struct HeldSpan {
    span:engine::writers::Span,
    lease:Lease,
    retirement:engine::retirement::Retirement,
}
/// The session owner invokes this exact native execution, including idle
/// disconnect. No Python projection/capture/confirmation callback exists.
#[derive(Clone)]
pub(crate) struct SessionFinalizer;
impl engine::sessions::SessionFinalizer for SessionFinalizer {
    type State=Execution;
    async fn quiesce(&self,value:Option<Arc<Execution>>)->Result<()> {
        let Some(value)=value else {return Ok(());};
        // Sessions has freshly drained every original scheduler writer. Join
        // accepted publication/input IO without sealing partial-page writers,
        // closing their publication lane or dropping content bookkeeping.
        let mut errors=vec![];
        if let Err(error)=value.join_publications().await {errors.push(error);}
        let publications=value.publications.lock_async().await.clone();
        if let Err(error)=value.drain_selected(false,&value.plan(false),&publications,false,false,None).await {errors.push(error);}
        let mut packets=value.failed_inputs.lock_async().await;
        let mut failed=false;
        for packet in packets.iter_mut() {if let Err(error)=packet.finish().await {failed=true;errors.push(error);}}
        if !failed {packets.clear();}
        if errors.is_empty(){Ok(())}else{Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))}
    }
    async fn run(&self,session:String,gc:String,value:Option<Arc<Execution>>,
        cancelled:bool,truncate_to:Option<usize>,_end_business:bool)->Result<()> {
        let trace=engine::generate::GenerateTrace::new(&gc,&session,"session_publication");
        if trace.is_some() {
            if let Some(value)=&value {
                let lengths={let book=value.bookkeeping.inner.lock().unwrap();
                    (book.expected_history,book.submitted_history,book.expected_kv,book.submitted_kv,book.terminal_submitted)};
                trace.as_ref().unwrap().details("state",serde_json::json!({"pid":std::process::id(),
                    "request":gc,"session":session,"cancelled":cancelled,"truncate":truncate_to,
                    "expected_history":lengths.0,"submitted_history":lengths.1,"expected_kv":lengths.2,
                    "submitted_kv":lengths.3,"terminal_submitted":lengths.4,"held":serde_json::Value::Null}));
            }
        }
        match value {Some(value)=>value.finish(cancelled,truncate_to,trace.as_ref()).await,None=>Ok(())}
    }
}
// The backend only distinguishes the original receipt type at the IO boundary.
// Planning, proof consumption, accounting and draining remain shared.
enum Publication {
    Kv(omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt,usize),
}
impl Publication {
    async fn confirmed(&self)->Result<(usize,usize)> {
        match self {
            Self::Kv(receipt,end)=>{
                receipt.confirm().await.map_err(|error|match error.as_ref() {
                    DataFlowError::Cancelled=>DataFlowError::Cancelled,
                    other if is_definite_settled_error(other)=>clone_definite_settled_error(other),
                    _=>uncertain(error),
                })?;
                Ok((0,*end))
            },
        }
    }
}
/// Preserve the worker's existing aligned/grouped handoff protocol. Resource
/// names and pools come from the actual allocation, never model identity.
fn writer_handoffs(rows:Vec<(serde_json::Value,Vec<String>,Option<BTreeMap<String,String>>)>,held:bool)
    ->Result<(String,serde_json::Value)> {
    if rows.iter().any(|(_,_,group)|group.is_some()) {
        // Each handoff already is an owned JSON tree. Serializing it through
        // json! again would rebuild every template/slot at each envelope level.
        let groups=rows.into_iter().map(|(handoff,pools,resource_group)| {
            let resource_group=resource_group.ok_or_else(||invalid("mixed aligned and grouped writer geometry"))?;
            Ok(serde_json::Value::Object(serde_json::Map::from_iter([
                ("handoff".into(),handoff),
                ("pools".into(),serde_json::Value::Array(pools.into_iter().map(serde_json::Value::String).collect())),
                ("resource_group".into(),serde_json::Value::Object(resource_group.into_iter()
                    .map(|(key,value)|(key,serde_json::Value::String(value))).collect())),
            ])))
        }).collect::<Result<Vec<_>>>()?;
        Ok(("native_forward_handoff".into(),serde_json::Value::Object(serde_json::Map::from_iter([
            ("version".into(),2.into()),("groups".into(),serde_json::Value::Array(groups)),
        ]))))
    }else if held {
        Ok(("native_forward_handoffs".into(),rows.into_iter().map(|(value,_,_)|value).collect::<Vec<_>>().into()))
    }else {
        if rows.len()!=1 {return Err(invalid("aligned forward requires one original writer"));}
        Ok(("native_forward_handoff".into(),rows.into_iter().next().unwrap().0))
    }
}
/// Temporary writers use the same allocation-group projection for history and
/// direct input. Register before IO so partial group failures remain drainable.
async fn prepare_handoffs(client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,lease:Lease,
    first:usize,writers:&Writers,temporary_spans:&StateMutex<Vec<engine::writers::Span>>)->Result<(String,serde_json::Value)> {
    let spans=engine::writers::capture_spans(client,lease,first).await?;
    if spans.is_empty() {return writer_handoffs(Vec::new(),false);}
    {
        let mut roster=writers.lock_async().await;
        for span in &spans {roster.push(span.guard.clone());}
    }
    let limit=std::num::NonZeroUsize::new(spans.len().min(crate::client::NATIVE_IO_CONCURRENCY)).unwrap();
    let guards:Vec<_>=spans.iter().map(|span|span.guard.clone()).collect();
    let results=omni_native_runtime::task::collect_bounded(
        guards.into_iter().map(|guard| async move { guard.prepare().await }),
        limit,
    ).await;
    for result in results {result?;}
    let mut handoffs=Vec::with_capacity(spans.len());
    for span in spans {
        let (authority,ticket,capabilities)=span.guard.handoff().await?;
        let completions=if span.publishable {Some(span.guard.completion_templates().await?)}else{None};
        handoffs.push((serde_json::json!({"authority":authority,"ticket":ticket,"capabilities":capabilities,
            "first":span.first,"slots":span.slots,"completion_templates":completions}),span.pools.clone(),span.resource_group.clone()));
        temporary_spans.lock_async().await.push(span);
    }
    writer_handoffs(handoffs,false)
}
impl Execution {
    async fn add_spans(&self,client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
        lease:Lease,first:usize,hold:&Hold)->Result<()> {
        self.prefill.retain_allocation(lease.clone()).await?;
        let spans=engine::writers::capture_spans(client,lease.clone(),first).await?;
        if spans.is_empty() {return Ok(());}
        {
            let mut roster=self.writers.lock_async().await;
            for span in &spans {roster.push(span.guard.clone());}
        }
        let limit=std::num::NonZeroUsize::new(spans.len().min(crate::client::NATIVE_IO_CONCURRENCY)).unwrap();
        let guards:Vec<_>=spans.iter().map(|span|span.guard.clone()).collect();
        let results=omni_native_runtime::task::collect_bounded(
            guards.into_iter().map(|guard| async move { guard.prepare().await }),
            limit,
        ).await;
        for result in results {result?;}
        for span in spans {
            let retirement=engine::retirement::Retirement::for_writer_with_tp_size(hold.rpc.clone(),hold.rpc_participants.clone(),hold.rpc_tp_size,span.guard.clone())?;
            let retirement=hold.sessions.register_writer(hold.session.clone(),hold.gc.clone(),retirement).await?;
            self.spans.lock_async().await.push(HeldSpan {span,lease:lease.clone(),retirement});
        }
        Ok(())
    }
    async fn continue_input(&self,client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,hold:&Hold,
        mut change:engine::bookkeeping::InputChange,total:usize,budget:i64,chunk:usize)->Result<()> {
        let checkpoint=hold.checkpoint.lock_async().await.clone();
        if let Some(span)=hold.sessions.core().grow(hold.session.clone(),hold.gc.clone(),total,budget,chunk,None,checkpoint).await? {
            let (assignment,ranks,pools)=match &span {
                crate::compute_sessions::ResidentLease::Kv {lease,..}=>{
                    let views=lease.allocation_slot_views()?;
                    (lease.allocation_assignment()?,views.ranks.into_iter().map(|(rank,slots)|(rank.to_string(),slots)).collect(),views.pools)
                },
            };
            let first=self.bookkeeping.inner.lock().unwrap().extend_input_allocation(&mut change,&assignment,ranks,pools).map_err(invalid)?;
            self.add_spans(client,span.forward(),first,hold).await?;
        }
        self.bookkeeping.inner.lock().unwrap().commit_model_input(change).map_err(invalid)?;
        Ok(())
    }
    async fn handoffs(&self,trace:Option<&engine::generate::GenerateTrace>)->Result<(String,serde_json::Value)> {
        let spans=self.spans.lock_async().await;
        let mut handoffs=Vec::new();
        for binding in spans.iter() {
            if let Some(trace)=trace {trace.mark("descriptor_begin");}
            let (authority,ticket,capabilities)=binding.span.guard.handoff().await?;
            if let Some(trace)=trace {trace.mark("descriptor_returned");}
            let completions=if binding.span.publishable {Some(binding.span.guard.completion_templates().await?)}else{None};
            if let Some(trace)=trace {trace.mark("templates_returned");}
            handoffs.push((serde_json::json!({"authority":authority,"ticket":ticket,"capabilities":capabilities,
                "first":binding.span.first,"slots":binding.span.slots,"completion_templates":completions}),binding.span.pools.clone(),binding.span.resource_group.clone()));
            if let Some(trace)=trace {trace.mark("projection_returned");}
        }
        writer_handoffs(handoffs,true)
    }
    async fn bind_activation(&self,hold:&Hold,info:&mut serde_json::Map<String,serde_json::Value>)->Result<()> {
        let trace=engine::generate::GenerateTrace::new(&hold.gc,&hold.session,"activation_preparation");
        if let Some(trace)=&trace {trace.mark("handoffs_begin");}
        info.insert("session_hold".into(),true.into());
        if self.cursor_rewound.swap(false,Ordering::AcqRel) {
            info.insert("native_cursor_rewind".into(),true.into());
        }
        if self.peer_session.is_some() {
            info.insert("peer_session_hold".into(),true.into());
            info.insert("native_publication_stride".into(),1usize.into());
            info.insert("native_publication_start".into(),0usize.into());
            info.insert("native_publication_limit".into(),0usize.into());
        } else {
            info.insert("native_publication_stride".into(),self.publication_stride.into());
            info.insert("native_publication_start".into(),self.bookkeeping.inner.lock().unwrap().submitted_kv.into());
            let (policy,_)=*self.policy.lock().unwrap();
            if policy.max_new_tokens>=0 {
                let limit=if policy.max_new_tokens==0 {policy.prefill}else{policy.prefill.saturating_add(policy.max_new_tokens as usize - 1)};
                info.insert("native_publication_limit".into(),limit.into());
            }
        }
        let (name,handoffs)=self.handoffs(trace.as_ref()).await?;
        info.insert(name,handoffs);
        if let Some(trace)=&trace {trace.mark("handoffs_returned");}
        let activation=self.activation(hold.serving).await?;
        if let Some(trace)=&trace {trace.mark("capture_returned");}
        hold.activations.lock_async().await.push(activation.clone());
        let capabilities=activation.prepare().await.map_err(|errors|uncertain(
            errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))?;
        if let Some(trace)=&trace {trace.mark("prepare_returned");}
        info.insert("native_activation_fences".into(),capabilities.into_iter()
            .map(|capabilities|serde_json::json!({"capabilities":capabilities})).collect::<Vec<_>>().into());
        Ok(())
    }
    async fn activation(&self,serving:(u64,u64))->Result<Arc<engine::activation::Preparation>> {
        let first_private=if self.peer_session.is_some() {
            0
        } else {
            self.bookkeeping.inner.lock().unwrap().submitted_kv/self.page_size
        };
        let spans=self.spans.lock_async().await;
        let inputs=spans.iter().filter_map(|binding| {
            // Completed token pages have transferred to immutable storage.
            // Anchor this activation on the remaining private suffix; wholly
            // published spans are read-only. State/workspace stays private.
            let skip=if binding.span.publishable {first_private.saturating_sub(binding.span.first)}else{0};
            binding.span.slots.get(skip).map(|slot|
                engine::activation::FenceInput {lease:binding.lease.clone(),
                    guard:binding.span.guard.clone(),slot:*slot,pool:binding.span.pools[0].clone()})
        }).collect();
        Ok(Arc::new(engine::activation::Preparation::new(inputs,serving.0,serving.1)?))
    }
    fn plan(&self,terminal:bool)->engine::publication_plan::PublicationPlan {
        let (policy,prefill_only)=*self.policy.lock().unwrap();
        self.bookkeeping.inner.lock().unwrap().publication_plan(self.page_size,
            self.lookahead,
            // Intermediate/held activations batch whole pages while the
            // execution lives. Its final close must publish the partial tail
            // before completion metadata can hand KV to a downstream consumer.
            !terminal && (self.retained || (policy.intermediate && !policy.prefill_role && !prefill_only)),
            false,self.kv_enabled,policy.prefill)
    }
    async fn held_writers(&self)->Result<Arc<engine::writers::HeldWriters>> {
        if let Some(writers)=self.retirement.get(){return Ok(writers.clone());}
        let spans=self.spans.lock_async().await;
        let writers=spans.iter().map(|binding|engine::writers::Writer::new(binding.span.first,
            binding.span.slots.len(),binding.span.publishable,binding.span.guard.clone(),
            binding.lease.clone(),Some(binding.retirement.clone())))
            .collect::<Result<Vec<_>>>()?;
        let _=self.retirement.set(Arc::new(engine::writers::HeldWriters::new(writers)));
        Ok(self.retirement.get().unwrap().clone())
    }
    async fn sync_peer_session_after_fence(
        &self,
        sync_start:usize,
        wait_for_sync:bool,
        full_pages_only:bool,
    )->Result<Option<u64>> {
        let Some(peer)=self.peer_session.as_ref() else {return Ok(None);};
        let page_size=self.page_size.max(1);
        let (sync_target,token_offset,token_len,meta)={
            let book=self.bookkeeping.inner.lock().unwrap();
            let kv_end=book.expected_kv;
            let prev_synced=*peer.synced_kv_end.lock().unwrap();
            let prompt_tail_snapshot=self.prompt_tail.lock().unwrap().clone();
            let (prompt_tail_len,prompt_tail)=match prompt_tail_snapshot {
                Some((tail_len,tails))=>(tail_len,Some(tails)),
                None=>(0,None),
            };
            let local_tail_history={
                let mut history=peer.tail_history.lock().unwrap();
                if let (Some(tails),true)=(prompt_tail.as_ref(),prompt_tail_len>0) {
                    history.insert(prompt_tail_len.to_string(),tails.clone());
                }
                omni_flow_data_flow_v2::global_param::peer_session::bound_tail_history(&mut history,kv_end);
                if full_pages_only {
                    BTreeMap::new()
                } else {
                    history.clone()
                }
            };
            let target_end=if full_pages_only {
                (kv_end/page_size)*page_size
            } else {
                kv_end
            };
            if full_pages_only {
                let dirty_floor=sync_start.min(prev_synced);
                if target_end<=dirty_floor {
                    if sync_start<prev_synced {
                        *peer.synced_kv_end.lock().unwrap()=sync_start;
                    }
                    let last_epoch=*peer.last_epoch.lock().unwrap();
                    return Ok(Some(last_epoch));
                }
            }
            let effective_start=sync_start.min(prev_synced).min(target_end);
            let len=target_end.saturating_sub(effective_start);
            let pending_token_id=if full_pages_only {
                None
            } else {
                book.model_ids.get(kv_end).copied()
            };
            let pending_token_hash=pending_token_id.and(book.pending_hash);
            let token_delta=book.model_ids.get(effective_start..target_end).map(|slice|slice.to_vec()).unwrap_or_default();
            let hash_delta=book.dependencies.as_ref()
                .and_then(|deps|deps.get(effective_start..target_end))
                .map(|slice|slice.to_vec())
                .unwrap_or_default();
            let mut extra=serde_json::Map::new();
            if !full_pages_only {
                if let Some(prompt_meta)=self.metadata.lock().unwrap().get("_peer_prompt_hook_metadata").cloned() {
                    extra.insert("prompt_hook_metadata".into(),prompt_meta);
                }
                let feedback_snapshot=self.pending_feedback.lock().unwrap().clone();
                if !feedback_snapshot.is_empty() {
                    let mut encoded_feedback=serde_json::Map::new();
                    for (name,(spec,bytes)) in &feedback_snapshot {
                        let b64=base64::encode(bytes);
                        encoded_feedback.insert(
                            name.clone(),
                            serde_json::json!({
                                "spec": spec,
                                "b64": b64,
                            }),
                        );
                    }
                    extra.insert("pending_feedback".into(),serde_json::Value::Object(encoded_feedback));
                }
            }
            let meta=omni_flow_data_flow_v2::global_param::peer_session::PeerSessionMeta {
                kv_len:target_end,
                pending_token_id,
                pending_token_hash,
                prompt_tail_len:if full_pages_only {0} else {prompt_tail_len},
                prompt_tail:if full_pages_only {None} else {prompt_tail},
                tail_history:local_tail_history,
                delta_offset:effective_start,
                token_delta,
                hash_delta,
                extra,
            };
            (target_end,effective_start,len,meta)
        };
        let sync_mode=if wait_for_sync {
            omni_flow_data_flow_v2::global_param::peer_session::PeerSyncMode::Wait
        } else {
            omni_flow_data_flow_v2::global_param::peer_session::PeerSyncMode::Async
        };
        let receipt=peer.client.sync_peer_range_async(
            peer.request,
            peer.session_id.clone(),
            peer.parameter.clone(),
            peer.revision.clone(),
            peer.domain_key.clone(),
            token_offset,
            token_len,
            0,
            sync_mode,
            meta,
        ).await?;
        *peer.last_epoch.lock().unwrap()=receipt.epoch;
        *peer.synced_kv_end.lock().unwrap()=sync_target;
        Ok(Some(receipt.epoch))
    }

    async fn finish(&self,cancelled:bool,truncate:Option<usize>,trace:Option<&engine::generate::GenerateTrace>)->Result<()> {
        // Sessions already stopped admission and joins the original retirement
        // RPCs. Keep failures attached to the same execution for cleanup retry.
        let mut errors=Vec::new();
        if let Some(peer)=&self.peer_session {
            let writers=match self.held_writers().await {
                Ok(writers)=>Some(writers),Err(error)=>{errors.push(error);None}
            };
            if let Some(writers)=&writers {
                if let Err(error)=writers.drain_workers().await {errors.push(uncertain(error));}
            }
            let cancel_writers=cancelled || !errors.is_empty();
            if let Some(writers)=writers {
                if let Err(error)=writers.finish(cancel_writers).await {
                    trace_failure("execution.peer_held_writers",&error);
                    if is_definite_settled_error(&error) {errors.push(clone_definite_settled_error(&error));} else {errors.push(uncertain(error));}
                }
            }
            if let Err(error)=close_writers(&self.writers,cancelled || !errors.is_empty()).await {trace_failure("execution.peer_close_writers",&error);errors.push(error);}
            let mut packets=self.failed_inputs.lock_async().await;
            let mut failed=false;
            for packet in packets.iter_mut() {if let Err(error)=packet.finish().await {failed=true;errors.push(error);}}
            if !failed {packets.clear();}
            let span_leases: Vec<Lease> = self
                .spans
                .lock_async()
                .await
                .iter()
                .map(|binding| binding.lease.clone())
                .collect();
            for lease in span_leases {
                let Lease::Kv(kv_lease) = lease;
                let _ = kv_lease.close_async().await;
            }
            let Lease::Kv(primary_lease) = &self.lease;
            let _ = primary_lease.close_async().await;
            let reason=if cancelled {"session_cancelled"} else if truncate.is_some() {"session_reset"} else {"session_closed"};
            if let Err(error)=peer.release(cancelled,reason).await {
                trace_failure("execution.peer_release",&error);
                if !matches!(error,DataFlowError::NotFound(_)|DataFlowError::Cancelled) {
                    errors.push(error);
                }
            }
            if errors.is_empty(){return Ok(());}
            else if !failed {return Err(collapse_settled_errors(&errors));}
            else {return Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")));}
        }
        if let Some(trace)=trace {trace.mark("completion_join_begin");}
        if let Some(lane)=&self.publication_lane {lane.close();}
        if let Err(error)=self.join_publications().await {
            if !cancelled || !matches!(error,DataFlowError::Cancelled) {errors.push(error);}
        }
        if let Some(trace)=trace {trace.mark("completion_join_returned");}
        let writers=match self.held_writers().await {
            Ok(writers)=>Some(writers),Err(error)=>{errors.push(error);None}
        };
        if let Some(writers)=&writers {
            if let Some(trace)=trace {trace.mark("tail_submission_begin");}
            // Failure in tail staging must still join accepted IO and close the
            // original writers. Propagate it only after attempting every fence.
            let publication=async {
                let terminal_submitted=self.bookkeeping.inner.lock().unwrap().terminal_submitted;
                if cancelled || terminal_submitted {
                    if let Some(trace)=trace {trace.details("tail_skipped",serde_json::json!({"cancelled":cancelled,"terminal_submitted":terminal_submitted,"truncate":truncate}));}
                    return Ok(());
                }
                if let Some(trace)=trace {trace.mark("tail_eligible");}
                let discarded = false;
                if let Some(trace)=trace {trace.details("tail_reset_decision",serde_json::json!({"discarded":discarded,"truncate":truncate}));}
                if !discarded {
                    let matched_only={
                        let book=self.bookkeeping.inner.lock().unwrap();
                        book.matched_terminal_prefix().is_some()
                    };
                    if matched_only && self.proofs.lock_async().await.is_empty() {
                        let metadata=self.metadata.lock().unwrap().clone();
                        return self.publish(&self.plan(true),metadata,true,true,None).await;
                    }
                    // Frozen full-page children still borrow the retained
                    // parent. Publish and join them before sealing that parent
                    // for its partial tail; replacing their proofs would leave
                    // the parent's physical fence waiting for its own readers.
                    let mut plan=self.plan(false);
                    let slots={let book=self.bookkeeping.inner.lock().unwrap();
                        let count=(plan.expected_lengths().map_err(invalid)?.1/self.page_size*self.page_size)
                            .saturating_sub(plan.submitted_kv)/self.page_size;
                        book.writable_slots.iter().skip(book.next_slot).take(count)
                            .map(|slot|u32::try_from(*slot).map_err(invalid)).collect::<Result<Vec<_>>>()?
                    };
                    // Only frozen children must publish before their parent.
                    // The remaining private suffix has no child publication IO;
                    // stage_tail below uses its original parent once at exit.
                    let covered=self.proofs.lock_async().await.covered_prefix(&slots);
                    if self.kv_enabled && covered!=0 {
                        plan.expected_kv=plan.submitted_kv+covered*self.page_size;
                        self.publish(&plan,Default::default(),false,true,None).await?;
                        let receipts=self.publications.lock_async().await.clone();
                        self.drain_selected(false,&plan,&receipts,false,false,None).await?;
                    }
                    let (slots,start,end)={let book=self.bookkeeping.inner.lock().unwrap();
                        (book.slots.iter().copied().map(u32::try_from).collect::<std::result::Result<Vec<_>,_>>().map_err(invalid)?,
                        book.submitted_kv,book.expected_kv)};
                    writers.stage_tail(&self.proofs,&slots,start,end,self.page_size).await?;
                }
                let metadata=self.metadata.lock().unwrap().clone();
                self.publish(&self.plan(true),metadata,true,true,None).await
            }.await;
            if let Some(trace)=trace {trace.details("tail_submission_returned",serde_json::json!({"error":publication.as_ref().err().map(ToString::to_string)}));}
            if let Err(error)=publication {errors.push(error);}
        }
        if let Some(writers)=&writers {
            if let Err(error)=writers.drain_workers().await {errors.push(uncertain(error));}
        }
        if let Some(trace)=trace {trace.mark("final_drain_begin");}
        if let Err(error)=self.drain(cancelled || !errors.is_empty(),&self.plan(true)).await {trace_failure("execution.drain",&error);errors.push(error);}
        if let Some(trace)=trace {trace.mark("final_drain_returned");}
        if let Some(writers)=writers {
            if let Err(error)=writers.finish(cancelled || !errors.is_empty()).await {
                trace_failure("execution.held_writers",&error);
                if is_definite_settled_error(&error) {errors.push(clone_definite_settled_error(&error));} else {errors.push(uncertain(error));}
            }
        }
        if let Err(error)=close_writers(&self.writers,cancelled || !errors.is_empty()).await {trace_failure("execution.close_writers",&error);errors.push(error);}
        let mut packets=self.failed_inputs.lock_async().await;
        let mut failed=false;
        for packet in packets.iter_mut() {if let Err(error)=packet.finish().await {failed=true;errors.push(error);}}
        if !failed {packets.clear();}
        if errors.is_empty(){Ok(())}
        else if !failed {Err(collapse_settled_errors(&errors))}
        else {Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))}
    }

    async fn publish(&self,plan:&engine::publication_plan::PublicationPlan,
        metadata:serde_json::Map<String,serde_json::Value>,finalized:bool,flush:bool,context:Option<&PublicationContext>)->Result<()> {
        if self.peer_session.is_some() {
            return Ok(());
        }
        let _submission=self.submission.lock_async().await;
        if let Some(error)=self.publication_failure.lock().unwrap().as_ref() {
            return Err(crate::sequence_common::PreparationFailure::from(error.clone()).into_native());
        }
        // A failed submission can have accepted IO. Never replay that logical
        // batch: retain its receipts and let the ordinary final fence drain it.
        let result=self.publish_locked(plan,metadata,finalized,flush,context).await;
        match result {
            Ok(())=>Ok(()),
            Err(error)=>{
                let error=Arc::new(error);
                self.record_publication_failure(error.clone());
                Err(crate::sequence_common::PreparationFailure::from(error).into_native())
            },
        }
    }
    async fn publish_locked(&self,plan:&engine::publication_plan::PublicationPlan,
        metadata:serde_json::Map<String,serde_json::Value>,finalized:bool,flush:bool,context:Option<&PublicationContext>)->Result<()> {
        let _ = metadata;
        let matched_only={
            let book=self.bookkeeping.inner.lock().unwrap();
            self.kv_enabled && book.matched_terminal_prefix().is_some()
                && plan.prefill_len==book.expected_history
        };
        if matched_only && self.proofs.lock_async().await.is_empty() {
            if finalized {
                self.bookkeeping.inner.lock().unwrap().set_scalar("_terminal_publication_submitted",Some(1)).map_err(invalid)?;
            }
            return Ok(());
        }
        let (residual,pages,transition,start)={
            let state=self.bookkeeping.inner.lock().unwrap();
            let mut residual=plan.residual(state.pending_pages.len(),state.hashes.len(),state.prefix_hashes,0,true)
                .map_err(invalid)?.ok_or_else(||invalid("terminal residual absent"))?;
            if !finalized {
                let stride=(self.retained && !flush).then_some(self.publication_stride);
                residual.kv_rows=plan.complete_kv_rows(residual.kv_rows,stride).map_err(invalid)?;
                residual.rows=residual.kv_rows;
                residual.prefix_rows=residual.rows.min(state.prefix_hashes);
                residual.regular_history_rows=residual.rows-residual.prefix_rows;
            }
            let pages=plan.pages(&residual,&state.pending_pages.iter().map(|v|*v as u64).collect::<Vec<_>>(),
                &state.hashes,state.dependencies.as_deref().unwrap_or(&[]),state.last_page,
                &state.writable_slots.iter().map(|v|*v as u32).collect::<Vec<_>>(),state.next_slot).map_err(invalid)?;
            let transition=plan.transition(&residual,finalized,pages.page_ids.len(),state.next_slot,
                state.pending_pages.len(),state.prefix_hashes,0).map_err(invalid)?;
            (residual,pages,transition,state.submitted_kv)
        };
        let selection=if context.is_some() {None} else {Some(self.proofs.lock_async().await.select(&pages.slots)?)};
        if !pages.slots.is_empty() && context.is_some() {
            let context=context.unwrap();
            let mut leases=vec![];
            if let Lease::Kv(lease)=&self.lease {leases.push(lease.clone());}
            for span in self.spans.lock_async().await.iter() {
                if let Lease::Kv(lease)=&span.lease {
                    if !leases.iter().any(|original|original.same_allocation(lease)) {leases.push(lease.clone());}
                }
            }
            let mut covered=std::collections::BTreeSet::new();
            let (policy, prefill_only) = *self.policy.lock().unwrap();
            for lease in leases {
                let allowed=lease.allocation_assignment()?.writable_slots();
                let selected=pages.slots.iter().zip(&pages.page_ids).filter(|(slot,_)|allowed.contains(slot))
                    .map(|(slot,id)|(*slot,*id)).collect::<Vec<_>>();
                if selected.is_empty(){continue;}
                for (slot,_) in &selected {if !covered.insert(*slot) {return Err(invalid("publication allocations overlap"));}}
                let (slots,ids):(Vec<u32>,Vec<u64>)=selected.into_iter().unzip();
                let local_only_pages = trailing_local_only_pages(
                    &policy,
                    prefill_only,
                    transition.batch_end,
                    self.page_size,
                    &slots,
                    &pages.slots,
                    &ids,
                );
                let publication=lease.publish_token_context_scoped_async(context.lane(0)?,slots,ids,start,transition.batch_end,local_only_pages).await?;
                self.publications.lock_async().await.push(Arc::new(Publication::Kv(
                    omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt::from_publication(lease,publication,false),transition.submitted_kv)));
            }
            if covered.len()!=pages.slots.len() {return Err(invalid("publication allocation coverage incomplete"));}
        } else if !pages.slots.is_empty() {

            let producers=selection.as_ref().map(|selection|selection.publication_proofs()).transpose()?.unwrap_or_default().into_iter().map(|proof|match proof {
                Producer::Kv(producer)=>Ok(producer),_=>Err(invalid("KV publication received foreign proof layout")),
            }).collect::<Result<Vec<_>>>()?;
            let mut groups:Vec<(Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvLease>,Vec<omni_flow_data_flow_v2::sdk::kv_sequence::KvProducer>)>=vec![];
            for producer in producers {
                if let Some((_,group))=groups.iter_mut().find(|(lease,_)|lease.same_allocation(&producer.lease)) {group.push(producer);}
                else {groups.push((producer.lease.clone(),vec![producer]));}
            }
            // Split only at original allocation boundaries, keeping the same
            // page plan and final confirmation fence for the whole execution.
            let mut covered=std::collections::BTreeSet::new();let mut batches=vec![];
            for (lease,producers) in groups {
                let slots=lease.allocation_assignment()?.writable_slots();
                let selected=pages.slots.iter().zip(&pages.page_ids).filter(|(slot,_)|slots.contains(slot)).map(|(slot,id)|(*slot,*id)).collect::<Vec<_>>();
                for (slot,_) in &selected {if !covered.insert(*slot) {return Err(invalid("publication allocations overlap"));}}
                let (slots,ids)=selected.into_iter().unzip();batches.push((lease,producers,slots,ids));
            }
            if covered.len()!=pages.slots.len() {return Err(invalid("publication allocation coverage incomplete"));}
            for (lease,producers,slots,ids) in batches {
                let pending=lease.submit_token_publication(producers,slots,ids)?;
                self.publications.lock_async().await.push(Arc::new(Publication::Kv(
                    omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt::from_submission(lease,pending,None),transition.submitted_kv)));
            }
        }
        // Match the Python publisher: accepted terminal submission closes the
        // logical execution before proof consumption or cursor updates can fail.
        // Receipt verification still belongs to finish_round's physical fence.
        if finalized {self.bookkeeping.inner.lock().unwrap().set_scalar("_terminal_publication_submitted",Some(1)).map_err(invalid)?;}
        if let Some(selection)=&selection {self.proofs.lock_async().await.consume(selection)?;}
        self.bookkeeping.inner.lock().unwrap().commit_residual(pages.last_page_id,transition.submitted_kv,
            transition.submitted_history,transition.next_slot,transition.consumed_hashes,
            transition.consumed_pages,transition.prefix_rows,finalized).map_err(invalid)?;
        let _=residual;
        Ok(())
    }
    async fn stage_final_context_tail(&self,plan:&engine::publication_plan::PublicationPlan,context:&PublicationContext,rpc:&engine::control::ControlClient,cancelled:Option<&AtomicBool>)->Result<()> {
        let mut slots={
            let book=self.bookkeeping.inner.lock().unwrap();
            let end=plan.submission_kv_end().map_err(invalid)?;
            if !self.kv_enabled || end<=book.submitted_kv {vec![]}else{
                // Temporary workers have already admitted complete prefill
                // children. Held workers publish complete-page strides each round.
                let start=if self.retained {book.submitted_kv}else{
                    book.submitted_kv.max(plan.prefill_len.saturating_sub(self.lookahead)/self.page_size*self.page_size)
                }.min(end);
                let count=end.div_ceil(self.page_size)-start/self.page_size;
                let skip=start/self.page_size-book.submitted_kv/self.page_size;
                book.writable_slots.iter().skip(book.next_slot+skip).take(count)
                    .map(|slot|u32::try_from(*slot).map_err(invalid)).collect::<Result<Vec<_>>>()?
            }
        };
        if !slots.is_empty() {
            let published=self.context_published_slots.lock().unwrap();
            if !published.is_empty() {
                slots.retain(|slot|!published.contains(slot));
            }
        }
        if slots.is_empty() {return Ok(());}
        let mut guards=Vec::new();
        for binding in self.spans.lock_async().await.iter() {
            if binding.span.publishable {guards.push((binding.span.guard.clone(),binding.span.slots.clone()));}
        }
        for span in self.temporary_spans.lock_async().await.iter() {
            if span.publishable {guards.push((span.guard.clone(),span.slots.clone()));}
        }
        for (guard,allowed) in guards {
            let selected=slots.iter().filter(|slot|allowed.contains(slot)).copied().collect::<Vec<_>>();
            if selected.is_empty(){continue;}
            for selected in selected.chunks(256) {
            if cancelled.is_some_and(|flag|flag.load(Ordering::Acquire)) {return Ok(());}
            let plan=guard.plan_context_completion(selected.to_vec()).await?;
            if cancelled.is_some_and(|flag|flag.load(Ordering::Acquire)) {return Ok(());}
            let mut parameters=serde_json::Map::from_iter([
                ("ticket".into(),guard.producer()?.ticket_json()?.into()),("quiesce".into(),true.into()),
                ("final_publication".into(),serde_json::json!({"context":context.lane(0)?,"plan":plan})),
            ]);
            if let Some(dp_rank)=self.routed_dp_rank {
                parameters.insert("dp_rank".into(),dp_rank.into());
            }
            rpc.exchange("drain_session_writer",parameters).await?;
            }
        }
        Ok(())
    }
    fn record_publication_failure(&self,error:Arc<DataFlowError>) {
        let mut stored=self.publication_failure.lock().unwrap();
        // A later cancelled batch must never replace an earlier physical failure.
        let failures=stored.take().into_iter().chain(std::iter::once(error)).collect();
        *stored=Some(combine_shared_errors(failures));
    }
    fn check_publications(&self)->Result<()> {

        match self.publication_failure.lock().unwrap().as_ref() {
            Some(error)=>Err(crate::sequence_common::PreparationFailure::from(error.clone()).into_native()),None=>Ok(()),
        }
    }
    async fn join_publications(&self)->Result<()> {
        if let Some(lane)=&self.publication_lane {lane.drain().await?;}
        self.check_publications()
    }
    /// The caller has joined the original scheduler stream. Retained worker
    /// checkpoints preserve parent grants, so cancellation must submit their
    /// original final compute drain before waiting for the MM parent fence.
    /// Worker release and producer/publication retirement remain later fences.
    async fn drain_scheduler_writers(&self)->Result<()> {
        let retirements=self.spans.lock_async().await.iter()
            .map(|span|span.retirement.clone()).collect::<Vec<_>>();
        let mut errors=Vec::new();
        for retirement in retirements {
            if let Err(error)=retirement.run().await {errors.push(error);}
        }
        if errors.is_empty(){Ok(())}else{Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))}
    }
    async fn retire_context_writers(&self,rpc:&engine::control::ControlClient,cancelled:bool)->Result<()> {
        // Reuse the session's original retirement progress. Cancellation and
        // finalization may overlap, but must not send a second drain/release
        // for a guard that already has a registered retirement owner.
        let original=self.spans.lock_async().await.iter()
            .map(|span|span.retirement.clone()).collect::<Vec<_>>();
        let empty = std::collections::HashSet::new();
        retire_context_writers(&self.writers,rpc,cancelled,&original,&empty).await
    }
    /// Accepted work owns its original receipts and current input borrows on
    /// the shared bounded native lane. No per-activation completion registry.
    async fn defer_publications(self:&Arc<Self>,plan:engine::publication_plan::PublicationPlan,
        packets:Vec<crate::resources::graph_inputs::ForwardInputs>,preserve_writers:bool,context_rpc:Option<engine::control::ControlClient>)->Result<()> {
        let publications=self.publications.lock_async().await.clone();
        let execution=self.clone();
        let packets=Arc::new(Mutex::new(Some(packets)));
        let accepted=packets.clone();
        let result=self.publication_lane.as_ref().ok_or_else(||invalid("held publication lane absent"))?
            .submit_wait(async move {
                let mut packets=accepted.lock().unwrap().take().unwrap();
                let mut errors=Vec::new();
                if let Err(error)=execution.drain_selected(false,&plan,&publications,false,preserve_writers,context_rpc.as_ref()).await {errors.push(error);}
                let mut failed=false;
                for packet in &mut packets {if let Err(error)=packet.finish().await {failed=true;errors.push(error);}}
                if failed {execution.failed_inputs.lock_async().await.extend(packets);}
                if !errors.is_empty() {
                    execution.record_publication_failure(
                        combine_shared_errors(errors.into_iter().map(Arc::new).collect()));
                }
            }).await;
        if let Err(error)=result {
            let rejected=packets.lock().unwrap().take();
            if let Some(mut rejected)=rejected {
                let mut failed=false;
                for packet in &mut rejected {if packet.finish().await.is_err() {failed=true;}}
                if failed {self.failed_inputs.lock_async().await.extend(rejected);}
            }
            return Err(error.into());
        }
        // Dropping an observer never cancels accepted native work.
        Ok(())
    }

    /// Join every original receipt even when an earlier one failed. A logical
    /// cancellation is not proof that the GPU writer or input copy has stopped.
    async fn drain(&self,cancelled:bool,plan:&engine::publication_plan::PublicationPlan)->Result<()> {
        let publications=self.publications.lock_async().await.clone();
        self.drain_selected(cancelled,plan,&publications,true,false,None).await
    }
    async fn drain_selected(&self,cancelled:bool,plan:&engine::publication_plan::PublicationPlan,
        publications:&[Arc<Publication>],validate:bool,preserve_writers:bool,context_rpc:Option<&engine::control::ControlClient>)->Result<()> {
        let requested_cancel=cancelled;
        let mut cancelled=cancelled;
        let mut errors=Vec::new();
        let mut confirmed=*self.confirmed.lock().unwrap();
        for publication in publications {
            match publication.confirmed().await {
                Ok(lengths)=>confirmed=Some(lengths),
                // A cancel may arrive after normal finalization entered this
                // await. Its typed receipt upgrades the physical drain below;
                // the caller still observes Cancelled after every fence joins.
                Err(DataFlowError::Cancelled)=>cancelled=true,
                Err(error)=>errors.push(error),
            }
        }
        if cancelled {
            // Cancellation confirmation is distinct from publication. Join
            // actual GPU producers and compute copies before accepting a
            // cancelled publication result; unknown fences still fail closed.
            let result=if preserve_writers {
                match context_rpc {
                    Some(rpc)=>self.retire_context_writers(rpc,true).await,
                    None=>Err(invalid("context cancellation lacks original worker transport")),
                }
            }else{close_writers(&self.writers,true).await};
            if let Err(error)=result {errors.push(error);}
        }
        let prefill=if cancelled && errors.is_empty() {self.prefill.finish_cancelled().await}
            else {self.prefill.finish().await};
        match prefill {
            Ok(verified)=>{let mut book=self.bookkeeping.inner.lock().unwrap();book.verified_kv=book.verified_kv.max(verified);},
            Err(error)=>{trace_failure("execution.prefill_receipts",&error);errors.push(crate::sequence_common::PreparationFailure::from(error).into_native());},
        }
        if !preserve_writers && (!self.retained || self.bookkeeping.inner.lock().unwrap().terminal_submitted || cancelled) {
            if let Err(error)=engine::proofs::PrivateDrain::new(self.proofs.clone()).finish(cancelled).await {trace_failure("execution.private_proofs",&error);errors.push(uncertain(error));}
        }
        // The observed prefill ledger can advance the verified frontier even
        // without a new publication. Validate against that actual confirmation.
        let mut plan=plan.clone();
        plan.verified_kv=self.bookkeeping.inner.lock().unwrap().verified_kv;
        if validate && errors.is_empty() && !cancelled {
            if let Err(error)=plan.check_confirmed(confirmed.map(|v|v.0),confirmed.map(|v|v.1)) {
                errors.push(invalid(error));
            }
        }
        if !self.retained && !preserve_writers {
            if let Err(error)=close_writers(&self.writers,cancelled || !errors.is_empty()).await {trace_failure("execution.close_writers",&error);errors.push(error);}
        }
        if errors.is_empty(){
            *self.confirmed.lock().unwrap()=confirmed;
            self.publications.lock_async().await.retain(|value|!publications.iter().any(|done|Arc::ptr_eq(value,done)));
            if cancelled && !requested_cancel {Err(DataFlowError::Cancelled)}else{Ok(())}
        }else if errors.iter().all(is_definite_settled_error) {
            self.publications.lock_async().await.retain(|value|!publications.iter().any(|done|Arc::ptr_eq(value,done)));
            Err(collapse_settled_errors(&errors))
        }else{
            Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))
        }
    }
}
async fn retire_context_writers(owners:&Writers,rpc:&engine::control::ControlClient,cancelled:bool,
    original:&[engine::retirement::Retirement],
    worker_retired:&std::collections::HashSet<String>)->Result<()> {
    // Drop the roster guard before awaiting retirement or reacquiring it below.
    // A temporary guard in the for iterable lives through the entire loop.
    let writers=owners.lock_async().await.clone();
    if writers.is_empty() {return Ok(());}
    let limit=std::num::NonZeroUsize::new(writers.len().min(crate::client::NATIVE_IO_CONCURRENCY)).unwrap();
    let results=omni_native_runtime::task::collect_bounded(writers.into_iter().map(|writer| {
        let already_closed_on_workers=!cancelled
            && !worker_retired.is_empty()
            && writer.producer().ok()
                .and_then(|producer|producer.ticket_json().ok())
                .is_some_and(|ticket|worker_retired.contains(&ticket));
        let retirement=if !already_closed_on_workers && writer.producer().is_ok() {
            let retirement=original.iter().find(|retirement|retirement.writer.as_ref()
                .is_some_and(|binding|binding.guard.same_owner(&writer))).cloned();
            Some(retirement.map(Ok).unwrap_or_else(||rpc.writer_retirement(writer.clone())))
        }else{None};
        async move {
            let result=match retirement {
                // Context publications finish child producers. The original
                // private writer still needs its own seal before receipt drain.
                Some(Ok(retirement))=>if cancelled {retirement.complete_writer_fused(true).await}
                    else {retirement.retire_writer().await},
                Some(Err(error))=>Err(error),
                None=>if already_closed_on_workers {
                    // Worker terminal completion already drained, closed and
                    // unmounted this non-held writer across all TP ranks; seal
                    // its MM private producer directly without no-op RPCs.
                    writer.retire_private().await
                        .map_err(|error|DataFlowError::Quarantined(error.to_string()))
                } else {
                    writer.close(cancelled).await
                },
            };
            (writer,result)
        }
    }),limit).await;
    let mut errors=Vec::new();
    let mut retired=Vec::new();
    for (writer,result) in results {
        match result {
            Ok(())=>retired.push(writer),
            Err(error)=>errors.push(error),
        }
    }
    if !retired.is_empty() {
        owners.lock_async().await.retain(|original|!retired.iter().any(|done|original.same_owner(done)));
    }
    if errors.is_empty(){Ok(())}else{Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))}
}
async fn close_writers(owners:&Writers,cancelled:bool)->Result<()> {

    let writers=owners.lock_async().await.clone();
    if writers.is_empty() {return Ok(());}
    let limit=std::num::NonZeroUsize::new(writers.len().min(crate::client::NATIVE_IO_CONCURRENCY)).unwrap();
    let results=omni_native_runtime::task::collect_bounded(
        writers.into_iter().map(|writer| async move { writer.close(cancelled).await }),
        limit,
    ).await;
    let mut errors=Vec::new();
    for result in results {
        if let Err(error)=result {errors.push(error);}
    }
    owners.lock_async().await.retain(|writer|!writer.closed());
    if errors.is_empty(){Ok(())}else{
        Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))
    }
}
struct Running {
    rpc:engine::control::ControlClient,
    publication_context:Option<PublicationContext>,
    publication_geometry:Arc<Mutex<Option<((usize,usize),(usize,usize))>>>,
    output_timing:Option<Box<output_timing::Timing>>,
    content_cursor:StateMutex<Option<engine::emission::ContentCursor>>,
    completion_metadata:serde_json::Map<String,serde_json::Value>,
    checkpoint:Option<Arc<preparation::CheckpointCapture>>,
    identity_fields:(String,String),
    execution:Option<Arc<Execution>>,
    peer_sync_start:usize,
    peer_sync_epoch:Mutex<Option<u64>>,
    history_defaults:BTreeMap<String,serde_json::Value>,
    request_metadata_output_fields:BTreeMap<String,String>,
    inputs:Mutex<crate::resources::graph_inputs::Fields>,
    assembly_outputs:engine::assembly_fields::Exports<serde_json::Value>,
    prefill_input:Mutex<serde_json::Map<String,serde_json::Value>>,
    prefill_handoff:Mutex<Option<PrefillHandoff>>,
    outputs:Option<PreparedOutputGroup>, server_fields:Vec<String>, policy:engine::emission::Policy,
    metadata:serde_json::Map<String,serde_json::Value>, pp:usize,tp:usize,
    auxiliary:Option<PreparedOutputGroup>, auxiliary_fields:Vec<engine::output::AuxiliaryField>,auxiliary_server_fields:Vec<String>,forward_only:bool,
    vocab_size:u32,
    session:engine::sessions::SessionLock<engine::sessions::GenerationState>,
    submission:StateMutex<bool>, stopped:AtomicBool,
    // An observation of this round's original scheduler terminal, never an MM
    // completion proof. Cancel and finish pair SeqCst observations below.
    scheduler_drained:AtomicBool,
    text_stop:StateMutex<Option<engine::text_stop::Stream>>,
    settled:StateMutex<bool>,
}
#[derive(Clone)]
struct Hold {
    sessions:crate::compute_sessions::Sessions,
    session:String,
    gc:String,
    request:u64,
    rpc:engine::control::ControlTransport,
    rpc_participants:Option<Vec<u64>>,
    rpc_tp_size:usize,
    serving:(u64,u64),
    activations:Arc<StateMutex<Vec<Arc<engine::activation::Preparation>>>>,
    checkpoint:Arc<StateMutex<Option<engine::sessions::CheckpointActivation<crate::compute_sessions::ResidentLease,SessionFinalizer>>>>,
}
impl Hold {
    // An explicit cursor equal to the already confirmed head means append.
    // It must not retire the current writer or manufacture a new MM snapshot.
    async fn changed_truncate(&self,target:Option<usize>)->Result<Option<usize>> {
        Ok(target)
    }
    async fn reset(&self,truncate:Option<usize>)->Result<()> {
        self.sessions.finish(&self.session,&self.gc).await?;
        self.sessions.reset_execution(&self.session,&self.gc,truncate).await?;
        self.sessions.begin(&self.session,&self.gc).await?;
        self.sessions.core().set_finalizer(&self.session,&self.gc,SessionFinalizer).await
    }
    async fn finish_activation(&self,cancelled:bool)->Result<()> {
        let mut errors=Vec::new();
        for activation in self.activations.lock_async().await.iter() {
            errors.extend(activation.finish(cancelled).await.into_iter().map(uncertain));
        }
        if let Some(checkpoint)=self.checkpoint.lock_async().await.as_ref() {
            if let Err(error)=checkpoint.finish_owned().await {errors.push(error);}
        }
        if errors.is_empty(){
            self.activations.lock_async().await.clear();
            self.checkpoint.lock_async().await.take();
            Ok(())
        }else{Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))}
    }
}
#[derive(Clone)]
pub(crate) struct Scope {
    pub provider:crate::sequence_provider_state::ProviderState,
    pub publications:crate::publication::PublicationRegistry,
    key:(String,String),
    /// Captured from the admitted Control request, before preparation IO.
    client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    request_id:u64,
    writers:Writers,
    worker_retired_context_writers:Arc<Mutex<std::collections::HashSet<String>>>,
    hold:Arc<StateMutex<Option<Hold>>>,
    kv_leases:Arc<StateMutex<Vec<Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvLease>>>>,
    input_packets:Arc<StateMutex<Vec<crate::resources::graph_inputs::ForwardInputs>>>,
    completion_inputs:Arc<Mutex<serde_json::Map<String,serde_json::Value>>>,
    publication_context:Arc<StateMutex<Option<PublicationContext>>>,
    rpc:engine::control::ControlClient,
    final_tail_started:Arc<AtomicBool>,
    // Independent compute contract: initial matched boundary and required end.
    publication_geometry:Arc<Mutex<Option<((usize,usize),(usize,usize))>>>,
    /// Optional per-domain `(page_stripe, page_size)` metadata for striped
    /// (`PageStripe`) KV token components so `finish_publications` emits exact
    /// per-owned-page `PublicationRange`s instead of expecting unowned gaps.
    publication_stripes:Arc<Mutex<Option<(usize, std::collections::BTreeMap<(u32, String), omni_flow_data_flow_v2::service::models::PageStripe>)>>>,
}
fn extend_publication_requirement(geometry:&mut ((usize,usize),(usize,usize)),kv_start:usize,history_start:usize) {
    geometry.0.0=geometry.0.0.min(kv_start);
    geometry.0.1=geometry.0.1.min(history_start);
}

fn extend_publication_end(required:&mut (usize,usize),kv_end:usize,history_end:usize) {
    // Earlier accepted rounds remain obligations even after explicit clipping.
    required.0=required.0.max(kv_end);
    required.1=required.1.max(history_end);
}

impl Scope {
    pub(crate) async fn set_publication_context(&self,context:PublicationContext,kv_start:usize,history_start:usize)->Result<()> {
        self.set_publication_context_with_stripes(context, kv_start, history_start, None).await
    }
    pub(crate) async fn set_publication_context_with_stripes(
        &self,
        context: PublicationContext,
        kv_start: usize,
        history_start: usize,
        stripes: Option<(usize, &omni_flow_data_flow_v2::service::models::NativeKvConfig)>,
    ) -> Result<()> {
        let mut current=self.publication_context.lock_async().await;
        if let Some(original)=current.as_ref() {
            if original.reference()!=context.reference() {return Err(invalid("generate publication context changed"));}
            let mut geometry=self.publication_geometry.lock().unwrap();
            extend_publication_requirement(geometry.as_mut().ok_or_else(||invalid("generate publication geometry absent"))?,kv_start,history_start);
        } else {
            *self.publication_geometry.lock().unwrap()=Some(((kv_start,history_start),(kv_start,history_start)));
            *current=Some(context);
        }
        if let Some((page_size, cfg)) = stripes {
            if cfg.has_striped_token_components() {
                let mut map = std::collections::BTreeMap::new();
                if let Ok(token_indices) = cfg.token_component_indices() {
                    for idx in token_indices {
                        if let Some(comp) = cfg.components.get(idx) {
                            let s = comp.effective_page_stripe();
                            if !s.is_full() {
                                map.insert((comp.rank.rank, comp.component.clone()), s);
                            }
                        }
                    }
                }
                if !map.is_empty() {
                    *self.publication_stripes.lock().unwrap() = Some((page_size, map));
                }
            }
        }
        Ok(())
    }
    async fn finish_publications(&self,failed:bool,cancelled:bool)->Result<Option<PublicationCompletion>> {
        let Some(context)=self.publication_context.lock_async().await.clone() else {return Ok(None);};
        let ((kv_start,history_start),(kv_end,history_end))=self.publication_geometry.lock().unwrap()
            .ok_or_else(||invalid("generate publication geometry absent"))?;
        let stripes_meta = self.publication_stripes.lock().unwrap().clone();
        use omni_flow_data_flow_v2::global_param::transfers::{PublicationKind,PublicationRange};
        let domains=context.declaration().lanes.iter().flat_map(|lane|lane.domains.iter().cloned())
            .collect::<std::collections::BTreeSet<_>>();
        let mut expected = Vec::with_capacity(domains.len());
        for domain in domains {
            let (start,end)=match domain.kind {PublicationKind::Kv=>(kv_start,kv_end),PublicationKind::History=>(history_start,history_end)};
            if end<start {return Err(invalid("generate publication end precedes matched boundary"));}
            if domain.kind == PublicationKind::Kv {
                if let Some((page_size, ref stripe_map)) = stripes_meta {
                    if let Some(stripe) = stripe_map.get(&(domain.rank, domain.component.clone())) {
                        expected.extend(stripe.expected_publication_ranges(&domain, start, end, page_size));
                        continue;
                    }
                }
            }
            expected.push(PublicationRange {domain,start:start as u64,end:end as u64});
        }
        match context.finish_with_cancellation_async(expected,failed,cancelled).await {
            Ok(completion)=>Ok(Some(completion)),
            // `finish_with_cancellation_async` only returns `Invalid("MM publication...")`
            // AFTER confirming `completion.drained == true` and zero quarantined jobs.
            // Preserve that definite non-quarantined failure as `OperationFailed` so
            // clean failures (e.g. Redis OOM) do not poison admission slots.
            Err(DataFlowError::Invalid(msg))
                if msg.starts_with("MM publication failed:") || msg == "MM publication did not commit" =>
            {
                Err(DataFlowError::OperationFailed(msg))
            }
            Err(error)=>Err(error),
        }
    }
    /// Pure local capture of the already admitted Control request. Callers
    /// cannot supply an unrelated numeric request ID for cleanup or cancellation.
    pub(crate) fn capture(
        provider:crate::sequence_provider_state::ProviderState,
        publications:crate::publication::PublicationRegistry,
        client:Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
        key:(String,String),rpc:engine::control::ControlClient,
    )->Result<Self> {
        let request_id=client.resolve_named_request(&key.0,Some(&key.1))?;
        Ok(Self {provider,publications,client,key,request_id,rpc,final_tail_started:Default::default(),writers:Default::default(),worker_retired_context_writers:Default::default(),hold:Default::default(),kv_leases:Default::default(),input_packets:Default::default(),completion_inputs:Default::default(),publication_context:Default::default(),publication_geometry:Default::default(),publication_stripes:Default::default()})
    }
}
pub(crate) struct Invocation {
    coupling:Option<Arc<preparation::Coupling>>,
    preparations:StateMutex<Preparations>, single_round:bool, running:StateMutex<Option<Arc<Running>>>,
    output:Arc<GraphOutput>, cancelled:Arc<AtomicBool>, scope:Scope, entered:AtomicBool,
    finalized:StateMutex<bool>,
    business:Option<Arc<engine::assembly_fields::BusinessAdapter>>,
    content_exports:Vec<engine::emission::ContentExport>,
    completion_output:Option<StateMutex<Vec<serde_json::Map<String,serde_json::Value>>>>,
}
impl Invocation {
    pub(crate) fn new(preparations:Preparations,output:Arc<GraphOutput>,scope:Scope,
        business:Option<Arc<engine::assembly_fields::BusinessAdapter>>,cancelled:Arc<AtomicBool>,
        content_exports:Vec<engine::emission::ContentExport>,output_after_completion:bool,coupling:Option<Arc<preparation::Coupling>>,single_round:bool)->Self {
        Self {coupling,preparations:StateMutex::new(preparations),single_round,running:StateMutex::new(None),output,cancelled,scope,entered:AtomicBool::new(false),finalized:StateMutex::new(false),business,content_exports,completion_output:output_after_completion.then(Default::default)}
    }
    fn private_outputs(&self)->bool {self.coupling.as_ref().is_some_and(|coupling|coupling.private_outputs())}
    async fn running(&self)->Result<Arc<Running>> {
        self.running.lock_async().await.clone().ok_or_else(||invalid("native generate not prepared"))
    }
}
impl Invocation {
    async fn advance(&self)->Result<Option<Prepared>> {
        self.entered.store(true,Ordering::SeqCst);
        // Paired SeqCst store/load prevents both sides missing the other flag.
        // Cancel may have run before prepare acquired its activation. Do not
        // start new MM work after that signal was intentionally scoped away.
        if self.cancelled.load(Ordering::SeqCst) {return Err(DataFlowError::Cancelled);}
        let trace=generate::GenerateTrace::new(&self.scope.key.0,&self.scope.key.1,"preparation");
        if let Some(trace)=&trace {trace.mark("assembly_begin");}
        let assembly={let mut cursor=self.preparations.lock_async().await; cursor()};
        let assembled=assembly.await;
        if let Some(trace)=&trace {trace.mark(if assembled.is_ok() {"assembly_returned"}else{"assembly_failed"});}
        let Some(mut row)=assembled? else {return Ok(None);};
        // Python emits sequence side inputs before _generate_with_inputs starts
        // history/KV preparation. Preserve this order, including failure cases.
        if let Some(fields)=row.outputs.sequence.take() {
            if let Some(trace)=&trace {trace.mark("sequence_delivery_begin");}
            let delivered=self.output.emit(fields.into_iter().collect()).await;
            if let Some(trace)=&trace {trace.mark(if delivered.is_ok() {"sequence_delivery_returned"}else{"sequence_delivery_failed"});}
            delivered?;
        }
        if self.cancelled.load(Ordering::SeqCst) {return Err(DataFlowError::Cancelled);}
        if let Some(trace)=&trace {trace.mark("resource_prepare_begin");}
        let prepared=row.preparation.await;
        if let Some(trace)=&trace {trace.mark(if prepared.is_ok() {"resource_prepare_returned"}else{"resource_prepare_failed"});}
        let mut ready=prepared?;
        // A non-generating intermediate activation completes its input KV
        // boundary too. Keep it in final metadata so downstream consumers
        // cannot observe the boundary before publication/resource fences.
        if is_kv_handoff_policy(&ready.policy, ready.only_prefill) {
            ready.completion_metadata.insert("kv_prefix_len".into(),ready.policy.prefill.into());
        }
        let mut session=engine::sessions::GenerationState::new(ready.policy,ready.triggers);
        if let Prepared::Scheduled(scheduled)=&mut ready.execution {
            let boundary=scheduled.request.options.as_mut().and_then(|options|
                options.input_extra_infos.as_mut()).and_then(|extra|extra.remove(engine::sampling_state::CONTROL))
                .map(serde_json::from_value::<engine::sampling_state::Boundary>).transpose()?;
            let allows_prefill_restore = ready.policy.prefill_role
                && boundary.as_ref().is_some_and(|b| !b.requires_retained());
            let can_sample = !ready.policy.suppress_sample && !ready.forward_only
                && (!ready.policy.prefill_role || allows_prefill_restore);
            engine::sampling_state::require_sampling(boundary.is_some(), can_sample).map_err(invalid)?;
            if can_sample {
                let requires_retained = boundary
                    .as_ref()
                    .is_some_and(engine::sampling_state::Boundary::requires_retained);
                if let Some(owner)=&ready.owner {
                    if requires_retained && !owner.retained {return Err(invalid("sampling continuity requires original held execution"));}
                    if boundary.is_some() || owner.sampling.get().is_some() {
                        let sampling=owner.sampling.get_or_init(||Mutex::new(Default::default()));
                        let (history,range)=sampling.lock().unwrap().begin(boundary,ready.policy.prefill).map_err(invalid)?;
                        scheduled.request.sampling_state=range;
                        session.sampling=history;
                    }
                }else if requires_retained {
                    return Err(invalid("sampling continuity requires original held execution"));
                }else if let Some(boundary) = boundary {
                    let (history, range) = engine::sampling_state::Slot::default()
                        .begin(Some(boundary), ready.policy.prefill)
                        .map_err(invalid)?;
                    scheduled.request.sampling_state = range;
                    session.sampling = history;
                }
            }
        }

        if let Some(name)=ready.kv_capacity_output_field {
            let capacity=match &ready.owner {
                Some(owner) if owner.kv_enabled=>owner.bookkeeping.inner.lock().unwrap().slots.len()
                    .checked_mul(owner.page_size).ok_or_else(||invalid("KV capacity overflow"))?,
                _=>0,
            };
            session.first_output_metadata.insert(name,capacity.into());
        }
        // Freeze the input identity before any scheduler output can publish
        // into the same leased history. A terminal publication may advance the
        // lease before emission; deriving the cursor there shifts it by a token.
        let content_cursor=if self.content_exports.is_empty() {None}else{ready.content_cursor};
        let running=Arc::new(Running {rpc:self.scope.rpc.clone(),publication_context:self.scope.publication_context.lock_async().await.clone(),publication_geometry:self.scope.publication_geometry.clone(),output_timing:output_timing::Timing::new(&self.scope.key.0,&self.scope.key.1),content_cursor:StateMutex::new(content_cursor),completion_metadata:ready.completion_metadata,checkpoint:ready.checkpoint,identity_fields:ready.identity_fields,execution:ready.owner,history_defaults:ready.history_defaults,request_metadata_output_fields:ready.request_metadata_output_fields,
            peer_sync_start:ready.peer_sync_start,peer_sync_epoch:Mutex::new(None),
            inputs:Mutex::new(row.inputs),assembly_outputs:row.outputs,prefill_input:Mutex::new(ready.prefill_input),prefill_handoff:Mutex::new(ready.prefill_handoff),
            outputs:ready.outputs,server_fields:ready.server_fields,policy:ready.policy,metadata:ready.metadata,pp:ready.pp,tp:ready.tp,
            auxiliary:ready.auxiliary,auxiliary_fields:ready.auxiliary_fields,auxiliary_server_fields:ready.auxiliary_server_fields,forward_only:ready.forward_only,
            vocab_size:match &ready.execution {Prepared::Scheduled(row)=>row.request.vocab_size,_=>0},
            session:engine::sessions::SessionLock::new(session),
            submission:StateMutex::new(false),stopped:AtomicBool::new(false),scheduler_drained:AtomicBool::new(false),text_stop:StateMutex::new(ready.text_stop),settled:StateMutex::new(false)});
        *self.running.lock_async().await=Some(running.clone());
        if let Some(capture)=&running.checkpoint {capture.start()?;}
        if let Some(coupling)=&self.coupling {coupling.prepare(&mut ready.execution).await?;}
        Ok(Some(ready.execution))
    }
    async fn content_references(&self,state:&Running,tokens:&[i64],rows:usize)->Result<serde_json::Map<String,serde_json::Value>> {
        if self.content_exports.is_empty() {return Ok(Default::default());}
        if tokens.len()!=rows {return Err(invalid("hidden output and sampled token row counts differ"));}
        let mut cursor=state.content_cursor.lock_async().await;
        let cursor=cursor.as_mut().ok_or_else(||invalid("content output requires a nonempty prepared input identity"))?;
        let ids=cursor.advance(tokens).map_err(invalid)?;
        let mut fields=serde_json::Map::new();
        for export in &self.content_exports {
            fields.insert(export.target.clone(),serde_json::Value::Array(vec![
                omni_flow_data_flow_v2::sdk::graph_output::value(cursor.reference(&export.output,&ids))?]));
        }
        Ok(fields)
    }
    async fn emit_round(&self,state:&Running,fields:serde_json::Map<String,serde_json::Value>)->Result<()> {
        use output_timing::{Stage,complete};
        let timing=state.output_timing.as_deref();let first=timing.is_some_and(|t|t.begin_emit());
        let prepare=timing.map(|t|t.start(Stage::EmitPrepare,first));
        let mut fields:std::collections::BTreeMap<_,_>=fields.into_iter().collect();
        {
            let mut session=state.session.lock_async().await;
            for (name,value) in session.request_metadata.iter().chain(session.first_output_metadata.iter()) {
                fields.insert(name.clone(),serde_json::Value::Array(vec![
                    omni_flow_data_flow_v2::sdk::graph_output::value(value.clone())?]));
            }
            session.first_output_metadata.clear();
        }
        {
            let mut input=state.prefill_input.lock().unwrap();
            if input.keys().any(|name|fields.contains_key(name)) {return Err(invalid("prefill input output collision"));}
            fields.extend(std::mem::take(&mut *input));
        }
        state.assembly_outputs.complete(&mut fields).map_err(invalid)?;
        // The completed-input boundary is carried by the final frame
        // after the original publication/resource fence. Sample/text frames
        // continue immediately, but cannot also advertise that boundary early.
        let peer_prefill_synced=state.execution.as_ref().is_some_and(|execution|execution.peer_session.is_some())
            && state.policy.prefill_role;
        if state.completion_metadata.contains_key("kv_prefix_len") && !peer_prefill_synced {
            fields.remove("kv_prefix_len");
        }
        let fields=fields.into_iter().collect();
        // Completion-only policies must not commit business state before the
        // same publication/resource fence that protects their outward output.
        if let Some(pending)=&self.completion_output {
            pending.lock_async().await.push(fields);
            complete(prepare);
            return Ok(());
        }
        complete(prepare);
        match &self.business {
            Some(business)=>{
                let transform=timing.map(|t|t.start(Stage::Business,first));
                let result=business.output(fields).await.map_err(invalid);complete(transform);
                for frame in result? {
                    // Every transformed occurrence uses the original ACK and
                    // cancellation gate. No model adapter owns a second pump.
                    let ack=timing.map(|t|t.start(Stage::Ack,first));
                    let result=self.output.emit(frame).await;complete(ack);result?;
                }
                Ok(())
            },
            None=>{
                let ack=timing.map(|t|t.start(Stage::Ack,first));
                let result=self.output.emit(fields).await;complete(ack);result
            },
        }
    }
    async fn can_preserve_on_cancel(&self)->bool {
        match self.scope.hold.lock_async().await.as_ref() {
            Some(hold)=>hold.sessions.core().can_preserve_on_cancel(&hold.session,&hold.gc).await,
            None=>false,
        }
    }
    async fn finish_round(&self,cancelled:bool,defer_buffered:bool)->Result<()> {
        let cancelled=cancelled || self.cancelled.load(Ordering::SeqCst);
        let Some(state)=self.running.lock_async().await.clone() else {return Ok(());};
        let trace=generate::GenerateTrace::new(&self.scope.key.0,&self.scope.key.1,"round_finish");
        if let Some(trace)=&trace {trace.mark("begin");}
        let _timing_flush=state.output_timing.as_deref().map(output_timing::Flush);
        // GenerateOwner has joined the original scheduler. Before permitting
        // cancellation to retire its writers, preserve history corresponding to
        // accepted samples: a streamed output may already be used by a successor
        // even though the scheduler never delivered a normal terminal callback.
        let mut settled=state.settled.lock_async().await;
        if *settled {return Ok(());}
        let mut errors=Vec::new();
        let preserve_session=cancelled && self.can_preserve_on_cancel().await;
        let accepted_samples=!state.session.lock_async().await.emission.ids().is_empty();
        if cancelled && accepted_samples && !self.private_outputs() && !preserve_session {
            let preserve=async {
                state.submit().await?;
                if let (Some(execution),Some(context))=(&state.execution,&state.publication_context) {
                    if let Some(hold)=self.scope.hold.lock_async().await.as_ref() {
                        hold.finish_activation(false).await?;
                    }
                    execution.join_publications().await?;
                    let plan=execution.plan(!execution.retained);
                    // Temporary execution submit() already publishes its final
                    // tail. Only a retained execution can leave staged history
                    // pending behind the complete-page publication policy.
                    if execution.retained {
                        execution.stage_final_context_tail(&plan,context,&state.rpc,None).await?;
                        let metadata=execution.metadata.lock().unwrap().clone();
                        execution.publish(&plan,metadata,false,true,Some(context)).await?;
                    }
                    let publications=execution.publications.lock_async().await.clone();
                    execution.drain_selected(false,&plan,&publications,false,true,Some(&state.rpc)).await?;
                }
                Ok::<(),DataFlowError>(())
            }.await;
            if let Err(error)=preserve {errors.push(uncertain(error));}
        }
        // Paired SeqCst flags allow a late cancel to advance the original
        // retirement only after the accepted-output publication above settles.
        state.scheduler_drained.store(true,Ordering::SeqCst);
        if (cancelled || self.cancelled.load(Ordering::SeqCst)) && !preserve_session {
            if let Err(error)=state.drain_cancelled_writers().await {errors.push(error);}
        }
        // Cancellation suppresses delivery, not accepted completed history/KV.
        // A prepared prompt length alone is not evidence of executed prefill:
        // before the first accepted response, only existing submitted receipts
        // may advance. Client rollback is an explicit later request_step.
        let publish_completed=if self.private_outputs() || preserve_session {false} else if !cancelled {true} else {
            // submit() takes submission before session. Drop this read guard
            // before observing submission, preserving that original lock order.
            let has_samples={!state.session.lock_async().await.emission.ids().is_empty()};
            has_samples || *state.submission.lock_async().await
        };
        // Context cancellation drains accepted receipts only. Starting another
        // publication after worker retirement would reuse a draining parent.
        if publish_completed && !(cancelled && state.publication_context.is_some()) {if let Err(e)=state.submit().await{trace_failure("round.submit",&e);errors.push(e);}}
        if let Some(trace)=&trace {trace.mark("submission_returned");}
        let mut checkpoint_through=0;
        if let Some(capture)=&state.checkpoint {
            if !cancelled && errors.is_empty() {
                if let Some(execution)=&state.execution {
                    let end=execution.bookkeeping.inner.lock().unwrap().expected_kv;
                    let decode_hashes=state.session.lock_async().await.hashes.clone();
                    if let Err(error)=capture.authorize_staging(end,&decode_hashes).await {errors.push(error);}
                }
            }
            let end=state.execution.as_ref().map_or(0,|execution|execution.bookkeeping.inner.lock().unwrap().expected_kv);
            match capture.close_staging(end,cancelled || !errors.is_empty()).await {
                Ok(through)=>checkpoint_through=through,
                Err(error)=>errors.push(error),
            }
        }
        // The scheduler round has physically drained. Submit publication before
        // the prefill handoff, but keep its completion in this final fence.
        // Buffering combines split token/terminal callbacks only; it must not
        // put a publication acknowledgement on the first-output path.
        if let Some(trace)=&trace {trace.mark("checkpoint_staging_returned");}
        let mut delivery_error=None;
        let is_peer_session=state.execution.as_ref().is_some_and(|execution|execution.peer_session.is_some());
        let should_defer_buffered=defer_buffered
            && !is_peer_session
            && !cancelled
            && errors.is_empty()
            && self.completion_output.is_none()
            && state.publication_context.is_some()
            && state.checkpoint.is_none()
            && self.scope.hold.lock_async().await.is_none();
        if !is_peer_session && !cancelled && errors.is_empty() && !should_defer_buffered {
            let buffered=std::mem::take(&mut state.session.lock_async().await.buffered);
            for fields in buffered {
                if let Err(error)=self.emit_round(&state,fields).await {
                    delivery_error=Some(error);
                    break;
                }
            }
        }
        // Activation children still borrow their parent's original writer.
        // Complete their physical fences before flushing the parent's tail;
        // publication cannot retire that parent while its children are open.
        if let Some(hold)=self.scope.hold.lock_async().await.as_ref() {
            let finish_activation_cancel=(cancelled && !preserve_session && (!publish_completed || state.publication_context.is_some())) || !errors.is_empty();
            if let Err(error)=hold.finish_activation(finish_activation_cancel).await {trace_failure("round.hold_finish_activation",&error);errors.push(error);}
        }
        if is_peer_session {
            if !cancelled && errors.is_empty() {
                let should_sync=state.policy.prefill_role || state.policy.max_new_tokens>0;
                if let Some(execution)=&state.execution {
                    if should_sync {
                        let full_pages_only=state.policy.prefill_role && state.policy.max_new_tokens==0;
                        match execution.sync_peer_session_after_fence(state.peer_sync_start,false,full_pages_only).await {
                            Ok(Some(epoch))=>{
                                *state.peer_sync_epoch.lock().unwrap()=Some(epoch);
                            }
                            Ok(None)=>{}
                            Err(error)=>{
                                trace_failure("round.peer_session_sync",&error);
                                errors.push(error);
                            }
                        }
                    }
                }
            }
            if !cancelled && errors.is_empty() {
                let buffered=std::mem::take(&mut state.session.lock_async().await.buffered);
                let peer_epoch=*state.peer_sync_epoch.lock().unwrap();
                let kv_prefix_len=state.policy.prefill_role.then(||state.completion_metadata.get("kv_prefix_len").cloned()).flatten();
                for mut fields in buffered {
                    if let Some(epoch)=peer_epoch {
                        if let Ok(encoded)=omni_flow_data_flow_v2::sdk::graph_output::value(serde_json::json!(epoch)) {
                            fields.insert("peer_sync_epoch".into(),serde_json::Value::Array(vec![encoded]));
                        }
                    }
                    if let Some(prefix_val)=kv_prefix_len.as_ref() {
                        if let Ok(encoded)=omni_flow_data_flow_v2::sdk::graph_output::value(prefix_val.clone()) {
                            fields.insert("kv_prefix_len".into(),serde_json::Value::Array(vec![encoded]));
                        }
                    }
                    if let Err(error)=self.emit_round(&state,fields).await {
                        delivery_error=Some(error);
                        break;
                    }
                }
            }
        }
        if cancelled && publish_completed && errors.is_empty() && state.publication_context.is_none() {
            if let Some(execution)=&state.execution {
                if let Err(error)=execution.finish(false,None,None).await {errors.push(error);}
            }
        }
        if let Some(trace)=&trace {trace.mark("activation_returned");}
        let deferred_publication=!is_peer_session && !cancelled && errors.is_empty() && state.execution.as_ref()
            .is_some_and(|execution|execution.retained && execution.publication_lane.is_some());
        let barrier_handles_publication=!is_peer_session && !self.private_outputs() && !cancelled && errors.is_empty() && state.execution.as_ref()
            .is_some_and(|execution|!execution.retained && state.publication_context.is_some() && state.checkpoint.is_none());
        if let Some(execution)=state.execution.as_ref().filter(|_|!is_peer_session && !deferred_publication && !barrier_handles_publication) {
            if let Err(error)=execution.join_publications().await {errors.push(error);}
            let mut plan=execution.plan(!execution.retained);
            if self.private_outputs() {plan.history_enabled=false;plan.kv_enabled=false;}
            let drain_cancel=(cancelled && !preserve_session) || !errors.is_empty();
            let result=if state.publication_context.is_some() {
                let publications=execution.publications.lock_async().await.clone();
                execution.drain_selected(drain_cancel,&plan,&publications,false,true,Some(&state.rpc)).await
            }else{execution.drain(drain_cancel,&plan).await};
            if let Err(error)=result {trace_failure("round.execution_drain",&error);errors.push(error);}

        }
        if let Some(trace)=&trace {trace.mark("publication_returned");}
        if !cancelled && errors.is_empty() {
            if let (Some(checkpoint),Some(execution))=(&state.checkpoint,&state.execution) {
                let decode_hashes=state.session.lock_async().await.hashes.clone();
                if let Err(error)=checkpoint.finish(execution,&decode_hashes,checkpoint_through).await {errors.push(error);}
            }
        }
        if let Some(trace)=&trace {trace.mark("checkpoint_returned");}
        // The scheduler round, publications and checkpoint continuation have
        // physically completed. Old exported history cursors can retire; the
        // canonical lease keeps its current cursor, allocation and writers.
        if errors.is_empty() {
            // Only global history/KV writers survive held rounds. Current
            // input bridges are per-round borrows, not session resources.
            let mut packets=self.scope.input_packets.lock_async().await;
            if deferred_publication {
                let execution=state.execution.as_ref().unwrap();
                if let Err(error)=execution.defer_publications(execution.plan(false),std::mem::take(&mut *packets),state.publication_context.is_some(),state.publication_context.as_ref().map(|_|state.rpc.clone())).await {errors.push(error);}
            }
            if !barrier_handles_publication {
                for packet in packets.iter_mut() {
                    if let Err(error)=packet.finish().await {errors.push(error);}
                }
                if errors.is_empty(){packets.clear();}
            }
        }
        // A cancellation can arrive while normal terminal submission awaits
        // native IO. Only typed cancellation is expected after the same drain;
        // every other failure still retains the original owner.
        if cancelled || self.cancelled.load(Ordering::Acquire) {
            errors.retain(|error|!matches!(error,DataFlowError::Cancelled));
        }
        let definite_settled_only=!errors.is_empty() && errors.iter().all(is_definite_settled_error);
        if !errors.is_empty() && !definite_settled_only {
            return Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")));
        }
        state.inputs.lock().unwrap().clear();
        *settled=true;
        if let Some(trace)=&trace {trace.mark("completed");}
        if definite_settled_only {return Err(collapse_settled_errors(&errors));}
        // Delivery failure is not permission to abandon publication/private IO.
        // Preserve its category only after all original physical fences joined.
        match delivery_error {Some(error)=>Err(error),None=>Ok(())}
    }
}

/// A prefill sample and its terminal text may arrive in separate callbacks.
/// Complete the same graph occurrence; do not create a second decode activation.
fn finish_prefill_handoff(buffered:&mut Vec<serde_json::Map<String,serde_json::Value>>,
    terminal:serde_json::Map<String,serde_json::Value>,text:&str,suppress_sample:bool)->Result<()> {
    use omni_flow_data_flow_v2::sdk::graph_output::value;
    if let Some(last)=buffered.last_mut() {
        last.insert("finish".into(),serde_json::Value::Array(vec![value(true.into())?]));
        if !suppress_sample {
            last.insert("output_text".into(),serde_json::Value::Array(vec![value(text.into())?]));
        }
    } else {buffered.push(terminal);}
    Ok(())
}

#[cfg(test)]
mod handoff_tests {
    use super::*;
    #[test]
    fn resource_handoffs_use_the_existing_group_protocol() {
        let rows=vec![(serde_json::json!({"ticket":"original","first":0,"slots":[7]}),vec!["pool".into()],
            Some(BTreeMap::from([("group_id".into(),"kv".into()),("kind".into(),"token_pages".into())])))];
        for held in [false,true] {
            let (name,value)=writer_handoffs(rows.clone(),held).unwrap();
            assert_eq!(name,"native_forward_handoff");assert_eq!(value["version"],2);
            assert_eq!(value["groups"][0]["handoff"]["ticket"],"original");
            assert_eq!(value["groups"][0]["pools"],serde_json::json!(["pool"]));
        }
        let mut mixed=rows;mixed.push((serde_json::json!({}),vec![],None));
        assert!(writer_handoffs(mixed,false).is_err());
    }

    use serde_json::json;
    use omni_flow_data_flow_v2::sdk::graph_output::fields;
    #[test]
    fn delayed_prefill_terminal_keeps_one_occurrence_and_original_tensor_descriptor() {
        let mut pending=vec![fields(json!({"output_tokens":[7],"step":[9],"prefill_len":9,
            "kv_prefix_len":8,"max_new_tokens":3,"output_text":"你"}).as_object().unwrap().clone()).unwrap()];
        // A tensor capability already exported by the original MM owner must
        // survive the completion merge without wrapping/copying it again.
        let original=json!([{"__omni_transport_adapter_v1__":"omni.tensor-meta/v1",
            "value":{"source":{"operation":31},"shape":[1,4]}}]);
        pending[0].insert("model_output".into(),original.clone());
        let terminal=fields(json!({"finish":true,"step":9,"prefill_len":9,"kv_prefix_len":8})
            .as_object().unwrap().clone()).unwrap();
        finish_prefill_handoff(&mut pending,terminal,"你好🙂",false).unwrap();
        assert_eq!(pending.len(),1);
        assert_eq!(pending[0]["model_output"],original);
        assert_eq!(pending[0]["output_text"][0]["value"]["value"],"你好🙂");
        assert_eq!(pending[0]["finish"][0]["value"]["value"],true);
        assert_eq!(pending[0]["prefill_len"][0]["value"]["value"],9);
        assert_eq!(pending[0]["kv_prefix_len"][0]["value"]["value"],8);
    }
    #[test]
    fn tokenless_prefill_keeps_terminal_contract_and_suppressed_text() {
        let terminal=fields(json!({"finish":true,"step":8,"prefill_len":8,"kv_prefix_len":8})
            .as_object().unwrap().clone()).unwrap();
        let mut pending=vec![];
        finish_prefill_handoff(&mut pending,terminal.clone(),"ignored",true).unwrap();
        assert_eq!(pending,vec![terminal.clone()]);
        finish_prefill_handoff(&mut pending,terminal,"ignored",true).unwrap();
        assert_eq!(pending.len(),1);
        assert!(!pending[0].contains_key("output_text"));
    }
}

fn metadata(output:&TokenOutput)->Result<Option<&engine::forward_metadata::Value>> {
    let columns=output.batch.as_array().ok_or_else(||invalid("scheduler batch type"))?;
    match columns.get(engine::output::NATIVE_OUTPUT_METADATA_COLUMN) {
        None|Some(engine::forward_metadata::Value::Nil)=>Ok(None),
        Some(value)=>{
            let value=value.as_array().and_then(|rows|rows.get(output.row)).ok_or_else(||invalid("native metadata row absent"))?;
            if value.is_nil(){Ok(None)} else {Ok(Some(value))}
        }
    }
}
fn json(value:&engine::forward_metadata::Value)->Result<serde_json::Value> {
    engine::wire::metadata_json(value).map_err(invalid)
}

impl Running {
    async fn drain_cancelled_writers(&self)->Result<()> {
if self.publication_context.is_some() {
    return match &self.execution {
        Some(execution)=>execution.retire_context_writers(&self.rpc,true).await,
        None=>Ok(()),
    };
}
match self.execution.as_ref().filter(|execution|execution.retained) {

            Some(execution)=>execution.drain_scheduler_writers().await,
            None=>Ok(()),
        }
    }
    async fn auxiliary_exports(&self,output:&TokenOutput,all:bool)->Result<serde_json::Map<String,serde_json::Value>> {
        let mut fields=serde_json::Map::new();
        if let Some(group)=&self.auxiliary {
            for field in &self.auxiliary_fields {
                if !all && !self.auxiliary_server_fields.iter().any(|name|name==field.name()) {continue;}
                let packets=field.packets(output).map_err(invalid)?.into_iter()
                    .map(|packet|Ok(serde_json::from_value(json(packet)?)?))
                    .collect::<Result<Vec<omni_flow_data_flow_v2::sdk::output_rows::AuxiliaryNotification>>>()?;
                if all && field.name()=="hidden_states" {
                    let end=packets.last().and_then(|packet|packet.shape.first()
                        .and_then(|rows|packet.start.checked_add(*rows)));
                    if packets.first().map(|packet|packet.start)!=Some(0) || end!=Some(self.policy.prefill) {
                        return Err(invalid("full-prompt forward did not complete every hidden-state row"));
                    }
                }
                if !packets.is_empty() {
                    fields.insert(field.name().into(),group.export_auxiliary_graph(field.name(),&packets,field.single()).await?);
                }
            }
        }
        Ok(fields)
    }
    async fn submit(&self)->Result<()> {
        let Some(execution)=&self.execution else {return Ok(());};
        let mut submitted=self.submission.lock_async().await;
        if *submitted {return Ok(());}
        let plan=execution.plan(!execution.retained);
        if self.publication_context.is_some() {
            let ends=plan.expected_lengths().map_err(invalid)?;
            let mut geometry=self.publication_geometry.lock().unwrap();
            let (_,required)=geometry.as_mut().ok_or_else(||invalid("generate publication geometry absent"))?;
            extend_publication_end(required,ends.1,ends.0);
        }
        if let Some(context)=self.publication_context.as_ref().filter(|_|!execution.retained) {
            execution.stage_final_context_tail(&plan,context,&self.rpc,None).await?;
        }
        execution.publish(&plan,self.metadata.clone(),!execution.retained,
            self.publication_context.is_some() && !execution.retained,self.publication_context.as_ref()).await?;


        *submitted=true;
        Ok(())
    }
}
impl generate::Lifecycle for Invocation {
    fn cancellation(&self)->Option<generate::Cancellation> {self.coupling.as_ref().and_then(|coupling|coupling.cancellation())}
    fn observe_prefill_compute(
        &self,
        prefix_tokens: usize,
        extend_tokens: usize,
        compute_us: f64,
        active_inflight: usize,
    ) {
        let client = self.scope.client.clone();
        let kv_leases = self.scope.kv_leases.clone();
        let _ = omni_native_runtime::io::submit(async move {
            let resources: std::collections::BTreeSet<String> = kv_leases
                .lock_async()
                .await
                .iter()
                .map(|lease| lease.resource().to_owned())
                .collect();
            if !resources.is_empty() {
                let compute_us_u64 = if compute_us.is_finite() && compute_us > 0.0 {
                    compute_us.round().min(u64::MAX as f64) as u64
                } else {
                    0
                };
                for resource in resources {
                    let _ = client
                        .record_compute_observation_async(
                            None,
                            Some(resource),
                            prefix_tokens,
                            extend_tokens,
                            compute_us_u64,
                            active_inflight,
                        )
                        .await;
                }
            }
        });
    }
    async fn prepare(&self,_:&Arc<engine::admission::Lease>)->Result<Prepared> {
        Ok(self.advance().await?.unwrap_or_else(||Prepared::Exhausted {request:self.scope.key.0.clone()}))
    }
    async fn prepare_next(&self,_:&Arc<engine::admission::Lease>)->Result<Option<Prepared>> {
        if self.single_round {
            return Ok(None);
        }
        self.finish_round(false,false).await?;
        // Advance replaces a completed round only when another row is ready.
        // Keep the final round's JSON completion fields through scope cleanup.
        self.advance().await
    }
    async fn completed_rows(&self,output:&TokenOutput)->Result<Option<usize>> {
        let state=self.running().await?;
        if engine::generate::GenerateTrace::output_diagnostics_enabled() {
            let observed=metadata(output)?.map(json).transpose()?;
            engine::generate::GenerateTrace::output_event("ingest_resource_metadata",serde_json::json!({
                "present":observed.is_some(),"keys":observed.as_ref().and_then(serde_json::Value::as_object).map(|m|m.keys().collect::<Vec<_>>()),
                "proof_count":observed.as_ref().and_then(|m|m.get("native_complete_proofs")).and_then(serde_json::Value::as_array).map(Vec::len),
                "proof_bounds":observed.as_ref().and_then(|m|m.get("native_complete_proofs")).and_then(serde_json::Value::as_array).map(|rows|rows.iter().map(|r|serde_json::json!({"start":r.get("start"),"end":r.get("end"),"slots":r.get("slots").and_then(serde_json::Value::as_array).map(Vec::len)})).collect::<Vec<_>>())}));
        }
        if let Some(info)=metadata(output)? {
            let decoded=if let Some(execution)=&state.execution {
            let ingest=engine::forward_ingest::Ingest::prepare_bookkeeping(info,state.pp,state.tp,
                state.policy.prefill,execution.page_size,execution.bookkeeping.inner.clone(),
                execution.lease.clone(),execution.prefill.clone(),execution.proofs.clone())?;
            ingest.join().await.map_err(uncertain)?;
            // Preserve ingestion and validation order. The same immutable
            // native row feeds both private-writer and output notifications.
            let decoded=json(info)?;
            if let Some(tickets)=decoded.get("native_private_producers") {
                let tickets=tickets.as_array().ok_or_else(||invalid("private writer receipts must be an array"))?;
                let writers=execution.writers.lock_async().await;
                for ticket in tickets {
                    let ticket=ticket.as_str().filter(|s|!s.is_empty()).ok_or_else(||invalid("private writer ticket must be nonempty"))?;
                    let mut matched=false;
                    for writer in writers.iter() {
                        if writer.defer_private_retirement(ticket)? {matched=true;break;}
                    }
                    if !matched {return Err(invalid("private writer receipt is not an original request writer"));}
                    // Terminal no-tail metadata revokes only this validated
                    // parent's earlier output projection. Its original guard
                    // still owns private retirement and every physical fence.
                    let retired=execution.proofs.lock_async().await.remove_ticket_projection(ticket);
                    drop(retired);
                }
            }
            if let Some(slots)=decoded.get("native_context_published_slots").and_then(serde_json::Value::as_array) {
                let mut published=execution.context_published_slots.lock().unwrap();
                for slot in slots {
                    if let Some(slot)=slot.as_u64().and_then(|v|u32::try_from(v).ok()) {
                        published.insert(slot);
                    }
                }
            }
            if state.pp == 1 && !execution.retained {
                if let Some(tickets)=decoded.get("native_retired_context_writers") {
                    let validated = validate_retired_context_writer_tickets(
                        tickets,
                        &execution.writers.lock_async().await,
                    )?;
                    self.scope.worker_retired_context_writers.lock().unwrap().extend(validated);
                }
            }

            decoded
            } else {json(info)?};
            if let (Some(group),Some(packets))=(&state.outputs,decoded.get("native_output_rows")) {
                let packets:Vec<omni_flow_data_flow_v2::sdk::output_rows::Notification>=serde_json::from_value(packets.clone()).map_err(invalid)?;
                group.consume(&packets)?;
            }
        }
        if let Some(group)=&state.auxiliary {
            for field in &state.auxiliary_fields {
                let packets=field.packets(output).map_err(invalid)?.into_iter()
                    .map(|packet|Ok(serde_json::from_value(json(packet)?)?))
                    .collect::<Result<Vec<omni_flow_data_flow_v2::sdk::output_rows::AuxiliaryNotification>>>()?;
                if !packets.is_empty(){group.consume_auxiliary(field.name(),&packets,field.cumulative())?;}
            }
        }
        state.outputs.as_ref().map(PreparedOutputGroup::completed).transpose()
    }
    async fn completed_ids(&self,_:&TokenOutput,start:usize,count:usize)->Result<CompletedIds> {
        let state=self.running().await?;
        match &state.outputs {
            Some(group)=>Ok(CompletedIds {
                ids:group.read_identity(start,count,&state.identity_fields.0).await?,
                hashes:group.read_identity(start,count,&state.identity_fields.1).await?,
            }),
            _=>Ok(CompletedIds::default()),
        }
    }
    async fn consume(&self,frame:GenerationFrame)->Result<()> {
        use output_timing::{Stage,complete};
        let began=generate::GenerateTrace::enabled().then(std::time::Instant::now);
        // A private companion has no output history/cache consumer. Physical
        // receipts were ingested by completed_rows and still join at finish.
        if self.private_outputs() {return Ok(());}
        let state=self.running().await?;
        let timing=state.output_timing.as_deref();let first=timing.is_some_and(|t|t.begin_consume());
        if let Some((timing,began))=timing.zip(began) {timing.record(Stage::State,first,began.elapsed().as_nanos().min(u64::MAX as u128) as u64,true);}
        let metadata_timing=timing.map(|t|t.start(Stage::Metadata,first));
        if !state.request_metadata_output_fields.is_empty() {
            let metadata=frame.request_metadata().map_err(invalid)?;
            let metadata=metadata.as_ref().map(|value|value.as_map().ok_or_else(||invalid("request metadata must be a map"))).transpose()?;
            let mut selected=serde_json::Map::new();
            for (source,target) in &state.request_metadata_output_fields {
                // Optional exports of already parsed scheduler accounting. No
                // observer callbacks or additional request/restore ownership.
                let usage=match source.as_str() {
                    "usage.cached_tokens"=>Some(frame.cached_tokens),
                    "usage.prompt_tokens"=>Some(frame.prompt_tokens),
                    "usage.reasoning_tokens"=>Some(frame.reasoning_tokens),
                    _=>None,
                };
                let mut matches=metadata.into_iter().flatten().filter(|(key,_)|key.as_str()==Some(source.as_str()));
                let extra=matches.next();
                if matches.next().is_some() || (usage.is_some() && extra.is_some()) {
                    return Err(invalid("duplicate request metadata export"));
                }
                if let Some(value)=usage {selected.insert(target.clone(),serde_json::json!(value));}
                else if let Some((_,value))=extra {selected.insert(target.clone(),json(value)?);}
            }
            state.session.lock_async().await.request_metadata.extend(selected);
        }
        complete(metadata_timing);
        let content_tokens=if self.content_exports.is_empty() {Vec::new()}else{frame.token_ids.clone()};
        let scheduler_terminal=frame.source.terminal;
        let text_timing=timing.map(|t|t.start(Stage::Text,first));
        let mut text_stop=state.text_stop.lock_async().await;
        let native_text=if let Some(mut stream)=text_stop.take() {
            let ids=frame.token_ids.clone();
            let flush=scheduler_terminal && !state.policy.prefill_role;
            let stream=omni_native_runtime::task::submit_cpu(move|| {
                stream.append(&ids,flush).map(|()|stream)
            }).map_err(invalid)?.await.ok_or(DataFlowError::Stopping)?.map_err(invalid)?;
            let text=stream.text.clone();
            let hit=stream.matched();
            *text_stop=Some(stream);
            Some((text,hit))
        }else{None};
        drop(text_stop);
        complete(text_timing);
        let text_stopped=native_text.as_ref().is_some_and(|(_,hit)|*hit);
        let terminal=scheduler_terminal || text_stopped;
        let terminal_finish_reason=if terminal {
            if text_stopped {
                Some(serde_json::json!("stop"))
            } else {
                match frame.finish_reason().map_err(invalid)? {
                    v if !v.is_nil() => Some(json(v)?),
                    _ => None,
                }
            }
        } else {
            None
        };
        let output_start=frame.boundaries.output_start;
        let output_count=frame.boundaries.output_count;
        let text=native_text.map(|(text,_)|text).unwrap_or(frame.decoded_text().map_err(invalid)?.to_owned());
        let lookahead=state.execution.as_ref().map_or(0,|execution|execution.lookahead);
        let bookkeeping_timing=timing.map(|t|t.start(Stage::Bookkeeping,first));
        let update={
            let mut session=state.session.lock_async().await;
            let mut book=state.execution.as_ref().map(|execution|execution.bookkeeping.inner.lock().unwrap());
            let sampling=session.sampling.clone();
            let mut sampling=sampling.as_ref().map(|state|state.lock().unwrap());
            let sample_start=session.emission.step();
            if let Some(sampling)=&sampling {
                sampling.validate(&frame.token_ids,sample_start,frame.boundaries.step_end,
                    state.vocab_size).map_err(invalid)?;
            }
            if let Some(book)=&mut book {
                if let Some(change)=book.prepare_decode(frame.hash_ids.clone(),&[],lookahead).map_err(invalid)? {
                    book.commit_model_decode(change,&frame.token_ids.iter().copied().map(i128::from).collect::<Vec<_>>()).map_err(invalid)?;
                }
            }
            let update=session.emission.observe(frame.token_ids,frame.boundaries.step_end,
                Some(&text),terminal,false).map_err(invalid)?;
            if let Some(sampling)=&mut sampling {sampling.commit(session.emission.step());}
            session.hashes.extend(frame.hash_ids);
            update
        };
        complete(bookkeeping_timing);
        if update.triggered.is_some() || text_stopped {state.stopped.store(true,Ordering::Release);}
        let merged=update.finish_merged;
        let exports_auxiliary=(terminal && state.forward_only) || (!state.policy.intermediate
            && (update.frame.is_some() || (terminal && !merged && !state.stopped.load(Ordering::Acquire))));
        let auxiliary_timing=timing.map(|t|t.start(Stage::Auxiliary,first));
        let mut auxiliary=if exports_auxiliary {state.auxiliary_exports(&frame.source,state.forward_only).await?}
            else {Default::default()};
        complete(auxiliary_timing);
        if scheduler_terminal {
            let submit_timing=timing.map(|t|t.start(Stage::Submit,first));
            let result=state.submit().await;complete(submit_timing);result?;
        }
        if let (Some(capture),Some(execution))=(&state.checkpoint,&state.execution) {
            let end=execution.bookkeeping.inner.lock().unwrap().expected_kv;
            let decode_hashes=state.session.lock_async().await.hashes.clone();
            capture.authorize_staging(end,&decode_hashes).await?;
        }
        let delivery_timing=timing.map(|t|t.start(Stage::Delivery,first));
        // Zero-token scoring still has requested business output. Keep the
        // ordinary empty sample/history cursor and emit its forward metadata
        // through the same graph ACK path, before the final publication fence.
        if terminal && state.policy.intermediate {
            let fields={
                let session=state.session.lock_async().await;
                (!session.request_metadata.is_empty()).then(|| {
                    let mut fields=session.emission.terminal();
                    fields.insert("output_tokens".into(),serde_json::json!([]));
                    fields.insert("output_text".into(),serde_json::json!(""));
                    fields
                })
            };
            if let Some(fields)=fields {
                self.emit_round(&state,omni_flow_data_flow_v2::sdk::graph_output::fields(fields)?).await?;
            }
        }
        if let Some(mut fields)=update.frame {
            if text_stopped && state.policy.prefill_role {
                // A stop sampled by prefill completes the logical generation;
                // decode must consume the handoff without sampling another token.
                fields.insert("max_new_tokens".into(),serde_json::json!(0));
            }
            if output_count!=0 && terminal {
                if let (Some(group),Some(execution))=(&state.outputs,&state.execution) {
                    if execution.retained && !execution.feedback_fields.is_empty() {
                        let rows=group.read_row_bytes(output_start+output_count-1,&execution.feedback_fields).await?;
                        if !rows.is_empty() {
                            *execution.pending_feedback.lock().unwrap()=rows;
                        }
                    }
                }
            }
            if !state.policy.intermediate {
                let mut fields=omni_flow_data_flow_v2::sdk::graph_output::fields(fields)?;
                if output_count!=0 && !state.server_fields.is_empty() {
                    let group=state.outputs.as_ref().ok_or_else(||invalid("server outputs require prepared buffers"))?;
                    fields.extend(group.export_graph_slices(output_start,output_count,&state.server_fields).await?);
                    let references=self.content_references(&state,&content_tokens,output_count).await?;
                    if references.keys().any(|name|fields.contains_key(name)) {return Err(invalid("content reference output collision"));}
                    fields.extend(references);
                }
                fields.extend(std::mem::take(&mut auxiliary));
                // Match Python: server tensors precede actual trigger fields,
                // then completion fields win collisions with either source.
                if let Some((name,id))=update.triggered {
                    fields.insert(name,serde_json::Value::Array(vec![omni_flow_data_flow_v2::sdk::graph_output::value(id.into())?]));
                }
                if let Some(completion)=update.completion {
                    fields.extend(omni_flow_data_flow_v2::sdk::graph_output::fields(completion)?);
                }
                if terminal && !state.policy.prefill_role {
                    if let Some(reason)=&terminal_finish_reason {
                        fields.insert("finish_reason".into(),omni_flow_data_flow_v2::sdk::graph_output::value(reason.clone())?);
                    }
                }
                if state.policy.prefill_role {state.session.lock_async().await.buffered.push(fields);}
                else {self.emit_round(&state,fields).await?;}
            }
        }
        if terminal && state.forward_only {
            let mut fields=omni_flow_data_flow_v2::sdk::graph_output::fields(
                serde_json::json!({"finish":true,"output_ids":[]}).as_object().unwrap().clone())?;
            fields.extend(std::mem::take(&mut auxiliary));
            self.emit_round(&state,fields).await?;
        }
        if terminal && !state.forward_only && !merged && !state.policy.intermediate && (text_stopped || !state.stopped.load(Ordering::Acquire)) {
            let mut terminal_fields=state.session.lock_async().await.emission.terminal();
            if let Some(reason)=&terminal_finish_reason {
                terminal_fields.insert("finish_reason".into(),reason.clone());
            }
            if !state.policy.prefill_role {
                if let Some(handoff)=state.prefill_handoff.lock().unwrap().take() {
                    terminal_fields.insert("output_tokens".into(),serde_json::json!(handoff.tokens));
                    if let Some(prefix_text)=handoff.text {
                        terminal_fields.insert("output_text".into(),serde_json::json!(prefix_text));
                    }
                }
            }
            let mut fields=omni_flow_data_flow_v2::sdk::graph_output::fields(terminal_fields)?;
            if state.policy.prefill_role {
                let mut session=state.session.lock_async().await;
                if state.policy.suppress_sample {
                    fields.insert("max_new_tokens".into(),serde_json::Value::Array(vec![omni_flow_data_flow_v2::sdk::graph_output::value(serde_json::json!(0))?]));
                    if !session.request_metadata.is_empty() {
                        fields.insert("output_tokens".into(),serde_json::Value::Array(vec![omni_flow_data_flow_v2::sdk::graph_output::value(serde_json::json!([]))?]));
                        fields.insert("output_text".into(),serde_json::Value::Array(vec![omni_flow_data_flow_v2::sdk::graph_output::value(serde_json::json!(""))?]));
                    }
                }
                if !state.policy.suppress_sample && state.policy.max_new_tokens==1 {
                    if let Some(last)=session.buffered.last_mut() {
                        if !last.contains_key("max_new_tokens") {
                            last.insert("max_new_tokens".into(),serde_json::Value::Array(vec![omni_flow_data_flow_v2::sdk::graph_output::value(serde_json::json!(0))?]));
                        }
                    }
                }
                finish_prefill_handoff(&mut session.buffered,fields,&text,state.policy.suppress_sample)?;
                if let Some(last)=session.buffered.last_mut() {last.extend(auxiliary);}
            } else {fields.extend(auxiliary);self.emit_round(&state,fields).await?;}
        }
        complete(delivery_timing);
        Ok(())
    }
    async fn stop_after_output(&self)->bool {
        self.running.lock_async().await.as_ref().is_some_and(|state|state.stopped.load(Ordering::Acquire))
    }
    async fn on_submitted(&self)->Result<()> {
        let Some(state)=self.running.lock_async().await.clone() else {return Ok(());};
        if !state.policy.prefill_role && !state.policy.intermediate && !state.forward_only {
            let handoff={state.prefill_handoff.lock().unwrap().take()};
            if let Some(handoff)=handoff {
                let mut fields=serde_json::Map::new();
                fields.insert("output_tokens".into(),serde_json::json!(handoff.tokens));
                fields.insert("step".into(),serde_json::json!(handoff.step));
                fields.insert("output_text".into(),serde_json::json!(handoff.text.unwrap_or_default()));
                let fields=omni_flow_data_flow_v2::sdk::graph_output::fields(fields)?;
                self.emit_round(&state,fields).await?;
            }
        }
        Ok(())
    }
    async fn consume_deferred(&self,frame:generate::Deferred)->Result<()> {
        let state=self.running().await?;
        if state.completion_metadata.get("kv_prefix_len").and_then(serde_json::Value::as_u64).is_some_and(|length|length>0)
            && frame.reason==generate::DeferredReason::HistoryMissing {
            return Err(invalid("completed prefill output requires an available input history"));
        }
        if state.execution.as_ref().is_some_and(|execution|execution.peer_session.is_some())
            || (state.execution.is_none() && state.policy.intermediate && state.policy.suppress_sample && !state.policy.prefill_role) {
            return Ok(());
        }
        // Already-cached is evidence from the leased snapshot, not a scheduler
        // terminal or an acknowledgement of this activation's publication.
        // Submit metadata/residual work now; prepare_next/finish join its exact
        // receipt even if delivery fails or the graph is cancelled.
        state.submit().await?;
        self.emit_round(&state,omni_flow_data_flow_v2::sdk::graph_output::fields(frame.fields().as_object().unwrap().clone())?).await
    }
    async fn cancel(&self)->Result<()> {
        let trace=engine::generate::GenerateTrace::new(&self.scope.key.0,&self.scope.key.1,"activation_cancel");
        if let Some(trace)=&trace {trace.details("received",serde_json::json!({"entered":self.entered.load(Ordering::Acquire)}));}
        if let Some(coupling)=&self.coupling {coupling.cancel.cancel();}
        self.cancelled.store(true,Ordering::SeqCst);
        // Request-key cancellation can arrive without a graph Cancel command.
        // Retain delivered frames until the original consumer settles them.
        self.output.cancel();
        let mut failures=Vec::new();
        if self.entered.load(Ordering::SeqCst) {
            if let Some(business)=&self.business {
                if let Some(trace)=&trace {trace.mark("business_begin");}
                if let Err(error)=business.cancel().await {failures.push(error.to_string());}
                if let Some(trace)=&trace {trace.mark("business_returned");}
            }
            // Ordinary activation IO and retained serving IO are distinct
            // requests. Stop capacity waits in both without retracting valid
            // completed data. Neither signal is an IO or publication ACK.
            if let Some(trace)=&trace {trace.mark("capacity_interrupt_begin");}
            let request=self.scope.client.interrupt_named_request_capacity_waits_async(
                &self.scope.key.0,Some(&self.scope.key.1),Some(self.scope.request_id)).await;
            if let Some(trace)=&trace {trace.mark("capacity_interrupt_returned");}
            let retained=self.scope.provider.signal_request_native(&self.scope.key).await;
            if let Some(trace)=&trace {trace.details("session_signal_returned",serde_json::json!({"signalled":retained.as_ref().ok(),"error":retained.as_ref().err().map(ToString::to_string)}));}
            failures.extend(request.err().into_iter().chain(retained.err()).map(|e|e.to_string()));
        }
        // Cancellation can arrive after finish(false) already started waiting
        // for publication. Its scheduler fence is then settled, so advance the
        // same worker drain here as well. A live scheduler is never retired by
        // this path; finish_round observes the paired cancelled flag instead.
        let state=self.running.lock_async().await.clone();
        if let Some(state)=state {
            if state.scheduler_drained.load(Ordering::SeqCst) && !self.can_preserve_on_cancel().await {
                if let Err(error)=state.drain_cancelled_writers().await {failures.push(error.to_string());}
            }
        }
        if let Some(trace)=&trace {trace.details("completed",serde_json::json!({"errors":failures}));}
        if failures.is_empty(){Ok(())}else{Err(uncertain(failures.join("; ")))}
    }
    async fn finish(&self,cancelled:bool)->Result<()> {
        let trace=engine::generate::GenerateTrace::new(&self.scope.key.0,&self.scope.key.1,"activation_finish");
        if let Some(trace)=&trace {trace.mark("begin");}
        let mut finalized=self.finalized.lock_async().await;
        if *finalized {return Ok(());}
        if !self.entered.load(Ordering::Acquire){return Ok(());}
        let cancel_requested=||cancelled || self.cancelled.load(Ordering::Acquire);
        let mut errors=Vec::new();
        // Keep settled graph delivery outcomes distinct from resource fences.
        // Requested cancellation may discard a frame after the scheduler has
        // drained; it must not erase a failed native IO or business cleanup.
        let mut delivery_errors=Vec::new();
        if let Some(coupling)=&self.coupling {if let Err(error)=coupling.finish(cancel_requested()).await {errors.push(error);}}
        if let Err(error)=self.finish_round(cancel_requested(),true).await {
            trace_failure("invocation.finish_round",&error);
            // finish_round exposes unwrapped Cancelled only after its original
            // physical fences settled and its graph delivery was discarded.
            if matches!(error,DataFlowError::Cancelled) {delivery_errors.push(error);}
            else {errors.push(error);}
        }
        if let Some(trace)=&trace {trace.details("round_returned",serde_json::json!({"errors":errors.iter().map(ToString::to_string).collect::<Vec<_>>(),"delivery_errors":delivery_errors.iter().map(ToString::to_string).collect::<Vec<_>>() }));}
        if let Err(error)=self.output.drain_pending().await {
            if matches!(error,DataFlowError::Cancelled) {delivery_errors.push(error);}
            else {errors.push(error);}
        }
        // Preparation can fail before Running exists. Its original guards must
        // still drain before the provider releases the underlying sequence.
        let hold=self.scope.hold.lock_async().await.clone();
        let round_ran=self.running.lock_async().await.is_some();
        let preserve_session=cancel_requested()
            && round_ran
            && errors.is_empty()
            && !delivery_errors.iter().any(|error|!matches!(error,DataFlowError::Cancelled))
            && self.can_preserve_on_cancel().await;
        if let Some(hold)=&hold {
            let cancel_activation=(cancel_requested() && !preserve_session) || !errors.is_empty() || delivery_errors.iter().any(|error|!matches!(error,DataFlowError::Cancelled));
            if let Err(error)=hold.finish_activation(cancel_activation).await {trace_failure("round.hold_finish_activation",&error);errors.push(error);}
        }
        if let Some(context)=self.scope.publication_context.lock_async().await.clone() {
            if let Some(state)=self.running.lock_async().await.as_ref() {
                if let Some(execution)=&state.execution {
                    if !self.private_outputs() && !cancel_requested() && errors.is_empty() && delivery_errors.is_empty()
                        && !self.scope.final_tail_started.swap(true,Ordering::AcqRel) {
                        let result=async {
                            execution.join_publications().await?;
                            if cancel_requested() || execution.bookkeeping.inner.lock().unwrap().terminal_submitted {return Ok(());}
                            // An invocation ending does not finalize a retained
                            // execution. Use the same publishable frontier for
                            // worker proofs, joint submission and the MM barrier.
                            let plan=execution.plan(!execution.retained);
                            execution.stage_final_context_tail(&plan,&context,&self.scope.rpc,Some(&self.cancelled)).await?;
                            if cancel_requested() {return Ok(());}
                            let metadata=execution.metadata.lock().unwrap().clone();
                            execution.publish(&plan,metadata,!execution.retained,true,Some(&context)).await
                        }.await;
                        if let Err(error)=result {
                            let failure=Arc::new(error);
                            execution.record_publication_failure(failure.clone());
                            record_publication_failure(crate::sequence_common::PreparationFailure::from(failure).into_native(),
                                cancel_requested(),&mut errors,&mut delivery_errors);
                        }
                    }
                }
            }
        }
        // Retained writers live in Execution; this scope holds activation-only

        // guards, including those accepted before preparation failed.
        if self.scope.publication_context.lock_async().await.is_none() {
            if let Err(error)=close_writers(&self.scope.writers,cancel_requested() || !errors.is_empty() || !delivery_errors.is_empty()).await {errors.push(error);}
        }
        if let Some(trace)=&trace {trace.details("writers_returned",serde_json::json!({"errors":errors.iter().map(ToString::to_string).collect::<Vec<_>>(),"delivery_errors":delivery_errors.iter().map(ToString::to_string).collect::<Vec<_>>() }));}
        // All original worker terminal ACKs have closed submission. Drain the
        // engine's queued submissions before the single MM completion barrier.
        if let Some(state)=self.running.lock_async().await.as_ref() {
            if let Some(execution)=&state.execution {
                if let Err(error)=execution.join_publications().await {
                    record_publication_failure(error,cancel_requested(),&mut errors,&mut delivery_errors);
                }
            }
        }
        if let Some(trace)=&trace {trace.mark("publication_barrier_begin");}
        let preserve_session_barrier=preserve_session
            && errors.is_empty()
            && !delivery_errors.iter().any(|error|!matches!(error,DataFlowError::Cancelled));
        let barrier_cancelled=cancel_requested() && !preserve_session_barrier;
        let barrier_failed=publication_submission_failed(&errors,&delivery_errors,cancel_requested());
        let deferred_buffered=if let Some(running_state)=self.running.lock_async().await.clone() {
            let frames=std::mem::take(&mut running_state.session.lock_async().await.buffered);
            if !frames.is_empty() && !barrier_failed && !barrier_cancelled {
                Some((running_state,frames))
            } else {
                None
            }
        } else {
            None
        };
        // Failed preparation may own grants before Running exists. Advance MM
        // cancellation and original worker drain together, retaining both outcomes.
        let finish=self.scope.finish_publications(barrier_failed,barrier_cancelled);
        let results=if (barrier_failed || barrier_cancelled)
            && self.scope.publication_context.lock_async().await.is_some() {
            let fences:Vec<std::pin::Pin<Box<dyn std::future::Future<Output=Result<Option<PublicationCompletion>>>+Send+'_>>>=vec![
                Box::pin(finish),
                Box::pin(async {
                    let empty = std::collections::HashSet::new();
                    retire_context_writers(&self.scope.writers,&self.scope.rpc,true,&[],&empty).await.map(|_|None)
                }),
            ];
            omni_native_runtime::task::collect_bounded(fences,std::num::NonZeroUsize::new(2).unwrap()).await
        } else if let Some((running_state,frames))=deferred_buffered {
            enum BarrierStep {
                Publication(Result<Option<PublicationCompletion>>),
                BufferedDelivery(Option<DataFlowError>),
            }
            let steps:Vec<std::pin::Pin<Box<dyn std::future::Future<Output=BarrierStep>+Send+'_>>>=vec![
                Box::pin(async move {BarrierStep::Publication(finish.await)}),
                Box::pin(async move {
                    for fields in frames {
                        if let Err(error)=self.emit_round(&running_state,fields).await {
                            return BarrierStep::BufferedDelivery(Some(error));
                        }
                    }
                    if let Err(error)=self.output.drain_pending().await {
                        return BarrierStep::BufferedDelivery(Some(error));
                    }
                    BarrierStep::BufferedDelivery(None)
                }),
            ];
            let outcomes=omni_native_runtime::task::collect_bounded(steps,std::num::NonZeroUsize::new(2).unwrap()).await;
            let mut publication_results=Vec::with_capacity(1);
            for outcome in outcomes {
                match outcome {
                    BarrierStep::Publication(result)=>publication_results.push(result),
                    BarrierStep::BufferedDelivery(Some(error))=>{
                        if matches!(error,DataFlowError::Cancelled) {delivery_errors.push(error);}
                        else {errors.push(error);}
                    }
                    BarrierStep::BufferedDelivery(None)=>{}
                }
            }
            publication_results
        }else{vec![finish.await]};
        for result in results {match result {
            Ok(Some(_completion))=>{
                if let Some(state)=self.running.lock_async().await.as_ref() {
                    if let Some(execution)=&state.execution {
                        // The final tail is submitted after the deferred lane
                        // captured its receipts. Observe those original receipts
                        // after the MM barrier so the next retained activation
                        // starts at acknowledged history/KV, not submitted rows.
                        let publications=execution.publications.lock_async().await.clone();
                        let plan=execution.plan(!execution.retained);
                        if let Err(error)=execution.drain_selected(false,&plan,&publications,false,true,Some(&self.scope.rpc)).await {
                            if let Some(trace)=&trace {trace.details("post_barrier_drain_error",serde_json::json!({"error":error.to_string(),"cancelled":cancel_requested()}));}
                            record_publication_failure(error,cancel_requested(),&mut errors,&mut delivery_errors);
                        }
                    }
                }
            }
            Ok(None)=>{},
            Err(error)=>{
                // SDK returns Cancelled only after original physical drain and
                // only when MM reports no failed operation or submission lane.
                if let Some(trace)=&trace {trace.details("publication_barrier_error",serde_json::json!({"error":error.to_string(),"cancelled":cancel_requested()}));}
                record_publication_failure(error,cancel_requested(),&mut errors,&mut delivery_errors);
            }
        }
        }
        if let Some(trace)=&trace {trace.details("publication_barrier_returned",serde_json::json!({"errors":errors.iter().map(ToString::to_string).collect::<Vec<_>>(),"delivery_errors":delivery_errors.iter().map(ToString::to_string).collect::<Vec<_>>() }));}
        let has_publication_context=self.scope.publication_context.lock_async().await.is_some();
        let retire_cancelled=(cancel_requested() && !preserve_session_barrier) || !errors.is_empty() || delivery_errors.iter().any(|error|!matches!(error,DataFlowError::Cancelled));
        let retire_writers=async {
            let mut local_errors=Vec::new();
            if has_publication_context {
                if let Some(trace)=&trace {trace.mark("context_writers_retire_begin");}
                let worker_retired = self.scope.worker_retired_context_writers.lock().unwrap().clone();
                if let Err(error)=retire_context_writers(&self.scope.writers,&self.scope.rpc,retire_cancelled,&[],&worker_retired).await {
                    local_errors.push(error);
                }
                if let Some(trace)=&trace {trace.details("context_writers_retire_returned",serde_json::json!({"errors":local_errors.iter().map(ToString::to_string).collect::<Vec<_>>()}));}
            }
            local_errors
        };
        let kv_leases=self.scope.kv_leases.lock_async().await.clone();
        let finish_inputs=async {
            let mut local_errors=Vec::new();
            for (index,packet) in self.scope.input_packets.lock_async().await.iter_mut().enumerate() {
                if let Some(trace)=&trace {trace.details("input_packet_finish_begin",serde_json::json!({"index":index}));}
                if let Err(error)=packet.finish().await {local_errors.push(error);}
                if let Some(trace)=&trace {trace.details("input_packet_finish_returned",serde_json::json!({"index":index}));}
            }
            local_errors
        };
        let close_kv=async {
            let mut local_errors=Vec::new();
            if let Some(limit)=std::num::NonZeroUsize::new(kv_leases.len().min(crate::client::NATIVE_IO_CONCURRENCY)) {
                if let Some(trace)=&trace {trace.details("kv_lease_close_begin",serde_json::json!({"count":kv_leases.len()}));}
                let results=omni_native_runtime::task::collect_bounded(
                    kv_leases.into_iter().map(|lease| async move { lease.close_async().await }),
                    limit,
                ).await;
                for result in results {
                    if let Err(error)=result {local_errors.push(error);}
                }
                if let Some(trace)=&trace {trace.details("kv_lease_close_returned",serde_json::json!({"errors":local_errors.len()}));}
            }
            local_errors
        };
        let mut completion=std::mem::take(&mut *self.scope.completion_inputs.lock().unwrap());
        let mut early_completion_delivery=false;
        if self.completion_output.is_none() && !cancelled && !self.cancelled.load(Ordering::Acquire)
            && errors.is_empty() && delivery_errors.is_empty() {
            if let Some(state)=self.running.lock_async().await.clone() {
                let peer_prefill_synced=state.execution.as_ref().is_some_and(|execution|execution.peer_session.is_some())
                    && state.policy.prefill_role;
                let mut completion_meta=state.completion_metadata.clone();
                if peer_prefill_synced {
                    completion_meta.remove("kv_prefix_len");
                    completion_meta.remove("turn_done");
                }
                match omni_flow_data_flow_v2::sdk::graph_output::fields(completion_meta) {
                    Ok(fields)=>{
                        if fields.keys().any(|name|completion.contains_key(name)) {
                            errors.push(invalid("completion output field collision"));
                        }else{completion.extend(fields);}
                    },
                    Err(error)=>errors.push(error),
                }
                early_completion_delivery=errors.is_empty() && !completion.is_empty();
            }
        }
        let early_completion=if early_completion_delivery {std::mem::take(&mut completion)} else {Default::default()};
        let emit_completion=async {
            if !early_completion_delivery {return Vec::new();}
            if let Some(trace)=&trace {trace.mark("completion_delivery_begin");}
            let delivered=self.output.emit(early_completion).await;
            if let Some(trace)=&trace {trace.mark("completion_delivery_returned");}
            delivered.err().into_iter().collect::<Vec<_>>()
        };
        let retire_and_close=async {
            let mut local_errors=retire_writers.await;
            let close_tasks:[std::pin::Pin<Box<dyn std::future::Future<Output=Vec<DataFlowError>>+Send+'_>>;2]=[
                Box::pin(finish_inputs),
                Box::pin(close_kv),
            ];
            for batch in omni_native_runtime::task::collect_bounded(close_tasks,std::num::NonZeroUsize::new(2).unwrap()).await {
                local_errors.extend(batch);
            }
            local_errors
        };
        let teardown:[std::pin::Pin<Box<dyn std::future::Future<Output=(bool,Vec<DataFlowError>)>+Send+'_>>;2]=[
            Box::pin(async move {(false,retire_and_close.await)}),
            Box::pin(async move {(true,emit_completion.await)}),
        ];
        for (is_delivery,batch) in omni_native_runtime::task::collect_bounded(teardown,std::num::NonZeroUsize::new(2).unwrap()).await {
            if is_delivery {delivery_errors.extend(batch);} else {errors.extend(batch);}
        }
        if let Some(trace)=&trace {trace.details("inputs_returned",serde_json::json!({"errors":errors.iter().map(ToString::to_string).collect::<Vec<_>>(),"delivery_errors":delivery_errors.iter().map(ToString::to_string).collect::<Vec<_>>() }));}
        if let Err(error)=self.scope.provider.finish_owned(self.scope.key.clone(),&self.scope.publications,cancel_requested() || !errors.is_empty() || !delivery_errors.is_empty(),None,true).await {
            let error=error.into_native();trace_failure("invocation.provider_finish",&error);errors.push(error);
        }
        if let Some(trace)=&trace {trace.details("provider_returned",serde_json::json!({"errors":errors.iter().map(ToString::to_string).collect::<Vec<_>>(),"delivery_errors":delivery_errors.iter().map(ToString::to_string).collect::<Vec<_>>() }));}
        if let Some(pending)=&self.completion_output {
            // The original request, publication and worker fences above are
            // authoritative. Failure/cancel discards output without notifying
            // consumers; normal streams do not enter this completion buffer.
            let mut frames=std::mem::take(&mut *pending.lock_async().await);
            if !cancelled && !self.cancelled.load(Ordering::Acquire) && errors.is_empty() && delivery_errors.is_empty() {
                if !frames.is_empty() {
                    if let Some(state)=self.running.lock_async().await.clone() {
                        let peer_prefill_synced=state.execution.as_ref().is_some_and(|execution|execution.peer_session.is_some())
                            && state.policy.prefill_role;
                        let mut completion_meta=state.completion_metadata.clone();
                        if peer_prefill_synced {
                            completion_meta.remove("kv_prefix_len");
                            completion_meta.remove("turn_done");
                        }
                        match omni_flow_data_flow_v2::sdk::graph_output::fields(completion_meta) {
                            Ok(fields)=>{
                                if fields.keys().any(|name|completion.contains_key(name)) {
                                    errors.push(invalid("completion output field collision"));
                                }else{completion.extend(fields);}
                            },
                            Err(error)=>errors.push(error),
                        }
                        if errors.is_empty() && !completion.is_empty() {
                            let last=frames.last_mut().expect("nonempty pending completion frames");
                            if completion.keys().any(|name|last.contains_key(name)) {
                                errors.push(invalid("completion output field collision"));
                            }else{
                                last.extend(std::mem::take(&mut completion));
                                early_completion_delivery=true;
                            }
                        }
                    }
                }
                if errors.is_empty() {
                for frame in frames {
                    let transformed=match &self.business {
                        Some(business)=>business.output(frame).await.map_err(invalid),
                        None=>Ok(vec![frame]),
                    };
                    match transformed {
                        Ok(frames)=>{for frame in frames {
                            if let Some(trace)=&trace {trace.mark("completion_delivery_begin");}
                            let delivered=self.output.emit(frame).await;
                            if let Some(trace)=&trace {trace.mark("completion_delivery_returned");}
                            if let Err(error)=delivered {delivery_errors.push(error);break;}
                        }},
                        Err(error)=>errors.push(error),
                    }
                    if !errors.is_empty() || !delivery_errors.is_empty(){break;}
                }
                }
            }
        }
        // Merge copied side inputs and actual completed geometry into one
        // occurrence after every original resource fence has settled.
        if !early_completion_delivery && !cancelled && !self.cancelled.load(Ordering::Acquire) && errors.is_empty() && delivery_errors.is_empty() {
            if let Some(state)=self.running.lock_async().await.clone() {
                let peer_prefill_synced=state.execution.as_ref().is_some_and(|execution|execution.peer_session.is_some())
                    && state.policy.prefill_role;
                let mut completion_meta=state.completion_metadata.clone();
                if peer_prefill_synced {
                    completion_meta.remove("kv_prefix_len");
                    completion_meta.remove("turn_done");
                }
                match omni_flow_data_flow_v2::sdk::graph_output::fields(completion_meta) {
                    Ok(fields)=>{
                        if fields.keys().any(|name|completion.contains_key(name)) {
                            errors.push(invalid("completion output field collision"));
                        }else{completion.extend(fields);}
                    },
                    Err(error)=>errors.push(error),
                }
                if errors.is_empty() && delivery_errors.is_empty() && !completion.is_empty() {
                    if let Some(trace)=&trace {trace.mark("completion_delivery_begin");}
                    let delivered=self.output.emit(completion).await;
                    if let Some(trace)=&trace {trace.mark("completion_delivery_returned");}
                    if let Err(error)=delivered {delivery_errors.push(error);}
                }
            }
        }
        if let Err(error)=self.output.drain_pending().await {
            if matches!(error,DataFlowError::Cancelled) {delivery_errors.push(error);}
            else {errors.push(error);}
        }
        // Business state also observes final-output/ACK failures. Its accepted
        // IO shares this activation's fence even when Prepare never installed
        // Running, or a coupled peer failed during completion.
        if let Some(business)=&self.business {
            if let Err(error)=business.finish(cancelled || self.cancelled.load(Ordering::Acquire) || !errors.is_empty() || !delivery_errors.is_empty()).await {errors.push(uncertain(error));}
        }
        let non_cancel_delivery_errors=delivery_errors.iter().any(|error|!matches!(error,DataFlowError::Cancelled));
        if let Some(hold)=hold {
            if !cancel_requested() && errors.is_empty() && delivery_errors.is_empty() {
                if let Ok(Some(execution))=hold.sessions.core().execution_state_for_gc(&hold.session,&hold.gc).await {
                    let committed={
                        let book=execution.bookkeeping.inner.lock().unwrap();
                        let pending_token=(book.model_ids.len()==book.expected_kv+1)
                            .then(||book.model_ids.get(book.expected_kv).copied().zip(book.pending_hash))
                            .flatten();
                        CommittedCursor {
                            kv:book.expected_kv,
                            pending_token,
                        }
                    };
                    *execution.committed.lock().unwrap()=committed;
                }
            } else if cancel_requested()
                && round_ran
                && errors.is_empty()
                && !non_cancel_delivery_errors
                && hold.sessions.core().can_preserve_on_cancel(&hold.session,&hold.gc).await
            {
                let rewound=match hold.sessions.core().execution_state_for_gc(&hold.session,&hold.gc).await {
                    Ok(Some(execution))=>{
                        let committed=*execution.committed.lock().unwrap();
                        let rewind_target={
                            let mut book=execution.bookkeeping.inner.lock().unwrap();
                            let target=committed.kv.max(book.submitted_kv);
                            let restore_pending=(target==committed.kv).then_some(committed.pending_token).flatten();
                            if target<=book.expected_kv {
                                book.rewind_private_suffix(target,execution.page_size,restore_pending).ok().map(|()|target)
                            } else {
                                None
                            }
                        };
                        if let Some(target)=rewind_target {
                            if execution.prefill.rewind_verified(target).await.is_ok() {
                                {
                                    let mut policy=execution.policy.lock().unwrap();
                                    policy.0.prefill=policy.0.prefill.min(target);
                                }
                                execution.cursor_rewound.store(true,Ordering::Release);
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    _=>false,
                };
                if rewound {
                    if let Err(error)=hold.sessions.finish(&hold.session,&hold.gc).await {
                        trace_failure("invocation.sessions_finish",&error);
                        errors.push(error);
                    }
                } else if let Err(error)=hold.sessions.core().abort_invocation(&hold.session,&hold.gc).await {
                    trace_failure("invocation.sessions_release",&error);
                    errors.push(error);
                }
            } else if cancel_requested() || !errors.is_empty() || !delivery_errors.is_empty() {
                if let Err(error)=hold.sessions.core().abort_invocation(&hold.session,&hold.gc).await {
                    trace_failure("invocation.sessions_release",&error);
                    errors.push(error);
                }
            }
        }
        // Only a typed graph Discard from an actually cancelled request can
        // be a successful cleanup fence. GenerateOwner retains the original
        // cancellation outcome; unknown delivery and all IO errors still fail.
        if cancelled || self.cancelled.load(Ordering::Acquire) {
            delivery_errors.retain(|error|!matches!(error,DataFlowError::Cancelled));
        }
        errors.extend(delivery_errors);
        // Definite non-quarantined failures (e.g. Redis OOM returning
        // `Exhausted` or `OperationFailed` with `quarantined: false`) where
        // every physical teardown fence above succeeded must release per-round
        // GPU/KV owners cleanly rather than poisoning the session and leaking HBM.
        let definite_settled_only = !errors.is_empty() && errors.iter().all(is_definite_settled_error);
        if !errors.is_empty() && !definite_settled_only {
            return Err(uncertain(errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")));
        }
        // Completion can be observed while the lifecycle Arc still lives in
        // its caller. Release per-round output/input views before that ACK;
        // only the session's original global history/KV owners may survive.
        let previous=self.running.lock_async().await.take();
        let output_diagnostics=engine::generate::GenerateTrace::output_diagnostics_enabled();
        if output_diagnostics {
            if let Some(state)=&previous {
                engine::generate::GenerateTrace::output_event("running_owner_release",serde_json::json!({
                    "request":self.scope.key.0,"session":self.scope.key.1,"running_refs":Arc::strong_count(state),
                    "primary":state.outputs.as_ref().map(PreparedOutputGroup::diagnostics),
                    "auxiliary":state.auxiliary.as_ref().map(PreparedOutputGroup::diagnostics)}));
            }
        }
        drop(previous);
        if output_diagnostics {
            engine::generate::GenerateTrace::output_event("running_owner_released",serde_json::json!({
                "request":self.scope.key.0,"session":self.scope.key.1}));
        }
        *finalized=true;
        if let Some(trace)=&trace {trace.mark("completed");}
        if definite_settled_only {
            return Err(collapse_settled_errors(&errors));
        }
        Ok(())
    }
}


#[cfg(test)]
mod writer_group_protocol_tests {
    use super::writer_handoffs;
    use crate::request_plan::{RequestPlan, WorkerBinding};
    use serde_json::{json, Value};
    use std::collections::BTreeMap;

    // Exercise the actual production envelope, not a full MM registration
    // schema substituted by a fixture. No allocation/receipt is synthesized.
    fn envelope(kind: &str) -> Value {
        envelope_for_pools(kind, &["keys", "values"])
    }
    fn envelope_for_pools(kind: &str, pools: &[&str]) -> Value {
        // Match ProducerGuard::handoff -> producer.capabilities(): these are
        // parser-only wire values, never attached as actual MM authority.
        let capabilities=pools.iter().map(|pool|json!({
            "owner":{"epoch":7,"id":9},"request":3,"operation":11,
            "participant":{"rank":0,"component":if *pool=="keys" {0}else{1}},"pool":pool,
        })).collect::<Vec<_>>();
        let label = BTreeMap::from([
            ("group_id".into(), "registered-group".into()),
            ("kind".into(), kind.into()),
        ]);
        let (_, value) = writer_handoffs(vec![(json!({
            "authority":"{\"original-allocation\":7}",
            "ticket":"{\"publication_delegate\":0}",
            "capabilities":serde_json::to_string(&capabilities).unwrap(), "first":0, "slots":[5,6],
            "completion_templates":"[]"
        }), pools.iter().map(|pool|(*pool).to_owned()).collect(), Some(label))], false).unwrap();
        value
    }
    fn binding() -> WorkerBinding {
        WorkerBinding {rank:0, page_size:64, kv_pools:vec!["keys".into(),"values".into()],
            kv_enabled:true,tp_size:1,attn_tp_size:1,default_cuda_ordinal:0}
    }
    fn parse(envelope: Value, history: bool) -> omni_flow_data_flow_v2::Result<RequestPlan> {
        let info = json!({"prefill_len":128,"prefix_len":0,"slots":[5,6],
            "sequence_has_history":history,"native_forward_handoff":envelope});
        RequestPlan::parse(info.as_object().unwrap(), &binding())
    }
    #[test]
    fn production_writer_group_labels_roundtrip_for_history_and_direct_kv() {
        for history in [false,true] {
            let wire=envelope("token_pages");
            assert_eq!(wire["groups"][0]["resource_group"],
                json!({"group_id":"registered-group","kind":"token_pages"}));
            let plan=parse(wire,history).unwrap();
            assert_eq!(plan.writers.len(),1);
            let writer=&plan.writers[0];
            assert_eq!(writer.local_pools,vec!["keys","values"]);
            assert_eq!(writer.original_authority,"{\"original-allocation\":7}");
            assert_eq!(writer.original_ticket,"{\"publication_delegate\":0}");
            assert_eq!(writer.resource_group.as_ref().unwrap().group_id,"registered-group");
            assert!(writer.publishable);
            assert_eq!(writer.capabilities.len(),2);
            assert_eq!(writer.capabilities.iter().map(|cap|cap["pool"].as_str().unwrap()).collect::<Vec<_>>(),vec!["keys","values"]);
            assert!(writer.capabilities.iter().all(|cap|cap["owner"]==json!({"epoch":7,"id":9})
                && cap["request"]==3 && cap["operation"]==11 && cap["participant"]["rank"]==0));
        }
    }
    #[test]
    fn production_writer_group_labels_preserve_independent_state_and_window_geometry() {
        for kind in ["state_slots","window_pages"] {
            let mut wire=envelope_for_pools("token_pages",&["keys"]);
            let mut state=envelope_for_pools(kind,&["values"])["groups"][0].clone();
            state["resource_group"]["group_id"]=format!("registered-{kind}").into();
            state["handoff"].as_object_mut().unwrap().remove("completion_templates");
            state["handoff"].as_object_mut().unwrap().remove("first");
            wire["groups"].as_array_mut().unwrap().push(state);
            let plan=parse(wire,false).unwrap();
            assert_eq!(plan.writers.len(),2);
            assert!(!plan.writers[1].publishable);
            assert!(plan.writers[1].completion.is_none());
            assert_eq!(plan.writers[1].local_pools,vec!["values"]);
            assert_eq!(plan.writers[0].capabilities.len(),1);
            assert_eq!(plan.writers[0].capabilities[0]["pool"],"keys");
            assert_eq!(plan.writers[1].capabilities.len(),1);
            assert_eq!(plan.writers[1].capabilities[0]["pool"],"values");
        }
    }
    #[test]
    fn production_writer_group_labels_reject_empty_or_malformed_capabilities() {
        for caps in [json!([]),json!([{"owner":{"epoch":7,"id":9},"request":3,"operation":0,
            "participant":{"rank":0,"component":0},"pool":"keys"}]),
            json!([{"owner":{"epoch":7,"id":9},"request":3,"operation":11,
                "participant":{"rank":0,"component":0},"pool":"keys","unexpected":true}])] {
            let mut wire=envelope("token_pages");
            wire["groups"][0]["handoff"]["capabilities"]=serde_json::to_string(&caps).unwrap().into();
            assert!(parse(wire,false).is_err());
        }
    }
    #[test]
    fn production_writer_group_labels_reject_wrong_schema_and_incomplete_pool_coverage() {
        for key in ["group_id","kind"] {
            let mut wire=envelope("token_pages");
            wire["groups"][0]["resource_group"].as_object_mut().unwrap().remove(key);
            assert!(parse(wire,false).is_err());
        }
        for (key,value) in [("components",json!([0,1])),("unexpected",json!(true))] {
            let mut wire=envelope("token_pages");
            wire["groups"][0]["resource_group"][key]=value;
            assert!(parse(wire,false).is_err());
        }
        let mut wire=envelope("token_pages");
        wire["groups"][0]["pools"]=json!(["keys"]);
        assert!(parse(wire,false).is_err());
        let mut wire=envelope("token_pages");
        wire["groups"][0]["pools"]=json!(["keys","keys","values"]);
        assert!(parse(wire,false).is_err());
    }
}

/// True when this activation hands off its input/prefill KV prefix to a
/// downstream consumer (explicit PD prefill role, prefill-only mode, or a
/// non-generating intermediate activation such as BAGEL T2I with
/// `max_new_tokens <= 0`). Such activations export `kv_prefix_len` and must
/// publish their trailing partial KV page globally rather than keeping it
/// local-only.
fn is_kv_handoff_policy(policy: &engine::emission::Policy, prefill_only: bool) -> bool {
    policy.prefill_role
        || prefill_only
        || (policy.intermediate && policy.suppress_sample && policy.max_new_tokens <= 0)
}

fn trailing_local_only_pages(
    policy: &engine::emission::Policy,
    prefill_only: bool,
    batch_end: usize,
    page_size: usize,
    selected_slots: &[u32],
    all_slots: &[u32],
    selected_ids: &[u64],
) -> Vec<u64> {
    let has_partial_tail = page_size > 0 && batch_end % page_size != 0;
    if has_partial_tail
        && !is_kv_handoff_policy(policy, prefill_only)
        && selected_slots.last() == all_slots.last()
    {
        selected_ids.last().copied().into_iter().collect()
    } else {
        Vec::new()
    }
}

#[cfg(test)]
mod publication_requirement_tests {
    use super::{
        engine,
        extend_publication_end,
        extend_publication_requirement,
        is_kv_handoff_policy,
        trailing_local_only_pages,
    };
    #[test]
    fn kv_handoff_policy_publishes_partial_tail_for_intermediate_zero_decode() {
        let bagel_t2i = engine::emission::Policy {
            prefill: 22,
            max_new_tokens: 0,
            prefill_role: false,
            intermediate: true,
            suppress_sample: true,
        };
        assert!(is_kv_handoff_policy(&bagel_t2i, false));
        assert!(trailing_local_only_pages(&bagel_t2i, false, 22, 128, &[0], &[0], &[101]).is_empty());

        let pd_prefill = engine::emission::Policy {
            prefill: 22,
            max_new_tokens: 1,
            prefill_role: true,
            intermediate: false,
            suppress_sample: false,
        };
        assert!(is_kv_handoff_policy(&pd_prefill, false));
        assert!(trailing_local_only_pages(&pd_prefill, false, 22, 128, &[0], &[0], &[101]).is_empty());

        let normal_decode = engine::emission::Policy {
            prefill: 22,
            max_new_tokens: 512,
            prefill_role: false,
            intermediate: false,
            suppress_sample: false,
        };
        assert!(is_kv_handoff_policy(&normal_decode, true));
        assert!(trailing_local_only_pages(&normal_decode, true, 150, 128, &[0, 1], &[0, 1], &[101, 102]).is_empty());
        assert!(!is_kv_handoff_policy(&normal_decode, false));
        // Trailing partial decode page stays local-only only on the final lease.
        assert_eq!(
            trailing_local_only_pages(&normal_decode, false, 150, 128, &[0, 1], &[0, 1], &[101, 102]),
            vec![102],
        );
        assert!(
            trailing_local_only_pages(&normal_decode, false, 150, 128, &[0], &[0, 1], &[101]).is_empty()
        );
        // Full page boundary has no partial tail.
        assert!(
            trailing_local_only_pages(&normal_decode, false, 256, 128, &[0, 1], &[0, 1], &[101, 102]).is_empty()
        );

        let generating_intermediate = engine::emission::Policy {
            prefill: 22,
            max_new_tokens: 4,
            prefill_role: false,
            intermediate: true,
            suppress_sample: false,
        };
        assert!(!is_kv_handoff_policy(&generating_intermediate, false));
        assert_eq!(
            trailing_local_only_pages(&generating_intermediate, false, 26, 128, &[0], &[0], &[201]),
            vec![201],
        );
    }
    #[test]
    fn shorter_round_preserves_both_independent_obligations() {
        let mut geometry=((8,12),(20,28));
        extend_publication_requirement(&mut geometry,4,3);
        extend_publication_end(&mut geometry.1,16,19);
        assert_eq!(geometry,((4,3),(20,28)));
        extend_publication_end(&mut geometry.1,24,21);
        assert_eq!(geometry,((4,3),(24,28)));
    }
    #[test]
    fn earlier_rewrite_expands_requirement_without_losing_original_end() {
        let mut geometry=((12,16),(24,28));
        extend_publication_requirement(&mut geometry,8,7);
        assert_eq!(geometry,((8,7),(24,28)));
        extend_publication_requirement(&mut geometry,20,24);
        assert_eq!(geometry,((8,7),(24,28)));
    }
    #[test]
    fn history_only_rewrite_preserves_empty_kv_requirement() {
        let mut geometry=((0,8),(0,12));
        extend_publication_requirement(&mut geometry,0,3);
        assert_eq!(geometry,((0,3),(0,12)));
    }
}

// Preserve a publication's native cancellation category across deferred
// submission, MM completion and receipt observation. The caller still executes
// its original MM barrier and every resource fence before filtering this
// cancellation; neither a queued submission nor cancellation alone proves IO
// completion. Unknown completion and real IO failures always remain fatal.
fn record_publication_failure(error:DataFlowError,cancelled:bool,
    errors:&mut Vec<DataFlowError>,delivery:&mut Vec<DataFlowError>) {
    if cancelled && matches!(error,DataFlowError::Cancelled) {delivery.push(error);}
    else {errors.push(error);}
}

fn publication_submission_failed(errors:&[DataFlowError],delivery:&[DataFlowError],cancelled:bool)->bool {
    !errors.is_empty() || delivery.iter().any(|error|!cancelled || !matches!(error,DataFlowError::Cancelled))
}

fn validate_retired_context_writer_tickets(
    tickets: &serde_json::Value,
    writers: &[omni_flow_data_flow_v2::sdk::forward_owner::ProducerGuard],
) -> Result<Vec<String>> {
    let entries = tickets
        .as_array()
        .ok_or_else(|| invalid("retired context writer receipts must be an array"))?;
    let original_tickets: std::collections::HashSet<String> = writers
        .iter()
        .filter_map(|writer| writer.producer().ok().and_then(|p| p.ticket_json().ok()))
        .collect();
    let mut validated = Vec::with_capacity(entries.len());
    for entry in entries {
        let ticket = entry
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("retired context writer ticket must be nonempty"))?;
        if !original_tickets.contains(ticket) {
            return Err(invalid("retired context writer receipt is not an original request writer"));
        }
        validated.push(ticket.to_owned());
    }
    Ok(validated)
}

#[cfg(test)]
mod publication_failure_intent_tests {
    use super::*;
    #[test]
    fn retired_context_writer_validation_rejects_non_array_and_forged_tickets() {
        assert!(validate_retired_context_writer_tickets(&serde_json::json!("bad"), &[]).is_err());
        assert!(validate_retired_context_writer_tickets(&serde_json::json!([""]), &[]).is_err());
        assert!(validate_retired_context_writer_tickets(&serde_json::json!(["forged"]), &[]).is_err());
        assert_eq!(
            validate_retired_context_writer_tickets(&serde_json::json!([]), &[]).unwrap(),
            Vec::<String>::new()
        );
    }
    #[test]
    fn late_cancel_after_publication_barrier_preserves_physical_failure() {
        for cancelled in [false,true] {
            let mut failures=vec![];
            let mut delivery=vec![];
            record_publication_failure(DataFlowError::Cancelled,cancelled,&mut failures,&mut delivery);
            assert_eq!(publication_submission_failed(&failures,&delivery,cancelled),!cancelled);
            // A physically unknown sibling cannot become successful cleanup
            // just because the first, fully joined receipt was cancelled.
            record_publication_failure(uncertain("original writer not joined"),cancelled,&mut failures,&mut delivery);
            assert!(publication_submission_failed(&failures,&delivery,cancelled));
            assert!(failures.iter().any(|error|matches!(error,DataFlowError::Quarantined(_))));
        }
    }
    #[test]
    fn requested_cancel_only_exempts_settled_graph_discard() {
        assert!(!publication_submission_failed(&[],&[DataFlowError::Cancelled],true));
        assert!(publication_submission_failed(&[],&[DataFlowError::Cancelled],false));
        assert!(publication_submission_failed(&[DataFlowError::Cancelled],&[],true));
    }
    #[test]
    fn mixed_io_or_delivery_failure_and_cancel_remains_failure() {
        assert!(publication_submission_failed(&[invalid("copy failed")],&[DataFlowError::Cancelled],true));
        assert!(publication_submission_failed(&[],&[DataFlowError::Cancelled,uncertain("delivery unknown")],true));
    }
}
