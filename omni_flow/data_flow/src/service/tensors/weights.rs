//! Explicit CPU weight service. JSON copies bytes; no CUDA or IPC fallback.
use crate::{lifecycle::OwnerToken, weight_share::{WeightShare, WeightKey, WeightSpec, LoadToken, LoadTicket}, types::Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{Arc, atomic::AtomicBool};
#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum WeightRequest {
    AcquireCpuLoadLock { owner: OwnerToken },
    ReleaseLoadLock { token: LoadToken },
    Begin { token: LoadToken, key: WeightKey, spec: WeightSpec },
    Status { key: WeightKey, spec: WeightSpec },
    Commit { key: WeightKey, ticket: LoadTicket, bytes: Vec<u8> },
    Read { key: WeightKey, spec: WeightSpec },
    Abort { key: WeightKey, ticket: LoadTicket },
    RetireRevision { token: LoadToken, model: String, revision: String },
    AcquireTensorLoadLock {owner:OwnerToken,pool:String},
    ReleaseTensorLoadLock {token:LoadToken,pool:String},
    BeginTensor {token:LoadToken,key:WeightKey,pool:String,spec:crate::tmp_param::TensorSpec},
    SubmitTensor {owner:OwnerToken,request:u64,operation_id:u64,key:WeightKey,pool:String,ticket:LoadTicket,spec:crate::tmp_param::TensorSpec,#[serde(default)] bytes:Option<Vec<u8>>},
    TensorStatus {key:WeightKey,pool:String,spec:crate::tmp_param::TensorSpec},
    ReadTensor {key:WeightKey,pool:String,spec:crate::tmp_param::TensorSpec},
    BorrowTensor {owner:OwnerToken,request:u64,operation_id:u64,key:WeightKey,pool:String,spec:crate::tmp_param::TensorSpec},
    AbortTensor {key:WeightKey,pool:String,ticket:LoadTicket},
    LookupTensor {key:WeightKey,pool:String},
    ProducerLayout {owner:OwnerToken,request:u64,operation_id:u64},
    ReconcileTensorPrefix {token:LoadToken,pool:String,scope_prefix:String,#[serde(default)] keep_prefix:Option<String>,#[serde(default)] keep_names:Option<Vec<String>>},
}
pub fn dispatch_registered(store:&Arc<WeightShare>,requests:&crate::global_param::transfers::PhysicalTransfers,request:WeightRequest,
    arena:impl Fn(&str)->Result<crate::tmp_param::TensorArena>)->Result<Value> {
    use crate::weight_share::TensorWeightKey;
    match request {
        WeightRequest::ProducerLayout {owner,request,operation_id}=>Ok(json!({"views":requests.tensor_producer_layout(owner,request,operation_id)?})),
        WeightRequest::LookupTensor {key,pool}=> {
            let arena=arena(&pool)?;let key=TensorWeightKey {key,location:arena.location().clone()};
            Ok(match store.lookup_tensor(&key) {Some(lease)=>json!({"spec":lease.tensor().spec(),"allocation":lease.tensor().allocation()}),None=>Value::Null})
        },
        WeightRequest::BorrowTensor {owner,request,operation_id,key,pool,spec}=> {
            let arena=arena(&pool)?;let key=TensorWeightKey {key,location:arena.location().clone()};
            Ok(json!({"operations":requests.submit_weight_tensor_reader(owner,request,operation_id,key,spec,arena,store.clone())?}))
        },
        WeightRequest::AcquireTensorLoadLock {owner,pool}=>Ok(json!({"token":store.try_tensor_load_lock(owner,arena(&pool)?.location())?})),
        WeightRequest::ReleaseTensorLoadLock {token,pool}=> {store.release_tensor_load_lock(arena(&pool)?.location(),token)?;Ok(json!({"released":true}))},
        WeightRequest::BeginTensor {token,key,pool,spec}=> {
            let arena=arena(&pool)?;let key=TensorWeightKey {key,location:arena.location().clone()};
            Ok(json!({"ticket":store.begin_tensor(token,key,spec,&arena)?}))
        },
        WeightRequest::SubmitTensor {owner,request,operation_id,key,pool,ticket,spec,bytes}=> {
            let arena=arena(&pool)?;let key=TensorWeightKey {key,location:arena.location().clone()};
            let plan=crate::global_param::transfers::WeightTensorPlan {key,ticket,spec,bytes};
            Ok(json!({"operations":requests.submit_weight_tensor(owner,request,operation_id,plan,arena,store.clone())?}))
        },
        WeightRequest::TensorStatus {key,pool,spec}=> {
            let arena=arena(&pool)?;let key=TensorWeightKey {key,location:arena.location().clone()};
            Ok(serde_json::to_value(store.tensor_status(&key,&spec)?)?)
        },
        WeightRequest::ReadTensor {key,pool,spec}=> {
            let arena=arena(&pool)?;let key=TensorWeightKey {key,location:arena.location().clone()};
            let lease=store.acquire_tensor(&key,&spec)?;
            Ok(json!({"spec":lease.tensor().spec(),"allocation":lease.tensor().allocation()}))
        },
        WeightRequest::AbortTensor {key,pool,ticket}=> {
            let arena=arena(&pool)?;let key=TensorWeightKey {key,location:arena.location().clone()};store.abort_tensor(&key,ticket)?;Ok(json!({"aborted":true}))
        },
        WeightRequest::ReconcileTensorPrefix {token,pool,scope_prefix,keep_prefix,keep_names}=> {
            let arena=arena(&pool)?;
            let keep_set=keep_names.map(|items|items.into_iter().collect::<std::collections::HashSet<String>>());
            let (evicted,kept)=store.reconcile_tensor_prefix_with_names(token,arena.location(),&scope_prefix,keep_prefix.as_deref(),keep_set.as_ref())?;
            Ok(json!({"evicted":evicted,"kept":kept}))
        },
        request=>dispatch(store,request),
    }
}
pub fn dispatch(store: &WeightShare, request: WeightRequest) -> Result<Value> {
    match request {
        WeightRequest::AcquireCpuLoadLock { owner } => Ok(json!({"token":store.try_load_lock_for(owner)?})),
        WeightRequest::ReleaseLoadLock {token} => {store.release_load_lock(token)?; Ok(json!({"released":true}))},
        WeightRequest::Begin {token,key,spec} => Ok(json!({"ticket":store.begin(token,key,spec)?})),
        WeightRequest::Status {key,spec} => Ok(serde_json::to_value(store.status(&key,&spec)?)?),
        WeightRequest::Commit {key,ticket,bytes} => {
            let lease = store.commit(&key,ticket,&bytes)?;
            Ok(json!({"state":"ready","spec":lease.spec()}))
        },
        WeightRequest::Read {key,spec} => {
            let lease = store.acquire(&key,&spec)?;
            Ok(json!({"bytes":lease.bytes()}))
        },
        WeightRequest::Abort {key,ticket} => {store.abort(&key,ticket)?; Ok(json!({"aborted":true}))},
        WeightRequest::RetireRevision {token,model,revision} => Ok(json!({"retired":store.retire_revision(token,&model,&revision)?})),
        _=>Err(crate::types::DataFlowError::Invalid("typed Weight requires registered physical pools".into())),
    }
}

struct Scope { store: Arc<WeightShare>, owner: OwnerToken }
impl Drop for Scope {
    fn drop(&mut self) { self.store.close_owner(self.owner); }
}
pub(super) fn bind(store: Arc<WeightShare>, owner: OwnerToken, closed: Arc<AtomicBool>) -> Result<Box<dyn Send+Sync>> {
    store.bind_owner(owner, closed)?;
    Ok(Box::new(Scope { store, owner }))
}
