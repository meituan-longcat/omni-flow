//! CPU byte-buffer wire adapter; contains no allocation or ownership policy.
use crate::{tmp_param::{OwnerId, TmpOutput, TmpParams, TmpBinding, ShareTarget, CachePublication, CacheQuery}, types::Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{Arc, atomic::AtomicBool};
use crate::global_param::transfers::PhysicalTransfers;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestTarget { pub owner: OwnerId, pub request: u64, pub names: Vec<String> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorRequestTarget {pub owner:OwnerId,pub request:u64,pub names:Vec<(String,String)>}
#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum TmpRequest {
    Publish { owner: OwnerId, request: u64, outputs: Vec<TmpOutput> },
    Read { owner: OwnerId, name: String },
    Handoff { source: OwnerId, target: OwnerId, target_request: u64, names: Vec<String> },
    Share { source: OwnerId, targets: Vec<RequestTarget> },
    Release { owner: OwnerId, bindings: Vec<TmpBinding> },
    ReleaseNames {owner:OwnerId,request:u64,names:Vec<String>},
    CancelProducers {owner:OwnerId,request:u64,operations:Vec<u64>},
    RetireOperations {owner:OwnerId,request:u64,operations:Vec<u64>},
    PublishCache { owner: OwnerId, items: Vec<CachePublication> },
    QueryCache { owner: OwnerId, request: u64, items: Vec<CacheQuery> },
    EvictCache { keys: Vec<String> },
    ClearCache,
    SubmitTensor {owner:OwnerId,request:u64,operation_id:u64,pool:String,names:Vec<String>,specs:Vec<crate::tmp_param::TensorSpec>,#[serde(default="single_participant")] participants:usize,#[serde(default)] bytes:Option<Vec<Vec<u8>>>,#[serde(default)] return_layout:bool},
    ReadTensor {owner:OwnerId,request:u64,name:String},
    ReadTensors {owner:OwnerId,request:u64,names:Vec<String>},
    ProducerLayout {owner:OwnerId,request:u64,operation_id:u64},
    PublishCompletedTensor {owner:OwnerId,request:u64,producer:u64,operation_id:u64,index:usize,name:String,spec:crate::tmp_param::TensorSpec},
    PublishCompletedTensors {owner:OwnerId,request:u64,producer:u64,operation_id:u64,items:Vec<(usize,String,crate::tmp_param::TensorSpec)>},
    BorrowTensors {owner:OwnerId,request:u64,operation_id:u64,pool:String,names:Vec<String>,#[serde(default)] return_layout:bool},
    BorrowTensorsBatch {owner:OwnerId,request:u64,pool:String,items:Vec<(u64,Vec<String>)>},
    PublishTensorCache {owner:OwnerId,request:u64,operation_id:u64,items:Vec<CachePublication>},
    QueryTensorCache {owner:OwnerId,request:u64,operation_id:u64,items:Vec<(CacheQuery,crate::tmp_param::TensorSpec)>},
    QueryTensorCacheAny {owner:OwnerId,request:u64,operation_id:u64,items:Vec<CacheQuery>},
    TransferTensors {owner:OwnerId,request:u64,operation_id:u64,targets:Vec<TensorRequestTarget>,moving:bool},
    CopyTensors {owner:OwnerId,request:u64,operation_id:u64,source:OwnerId,source_request:u64,names:Vec<(String,String)>,#[serde(default)] expected:Option<Vec<TmpBinding>>,#[serde(default)] slices:Option<Vec<Option<crate::tmp_param::TensorSpec>>>,pool:String},
    AliasTensors {owner:OwnerId,request:u64,operation_id:u64,source:OwnerId,source_request:u64,names:Vec<(String,String)>,expected:Vec<TmpBinding>,pool:String,#[serde(default)] auto_retire:bool},
    RemoteCopyTensors {owner:OwnerId,request:u64,operation_id:u64,address:std::net::SocketAddr,selectors:Vec<crate::global_param::transfers::RemoteTensorSelector>,names:Vec<String>,pool:String},
    PoolUsage {pools:Vec<String>},
}
fn single_participant()->usize {1}
pub fn dispatch_remote(store:&Arc<TmpParams>,requests:&PhysicalTransfers,request:TmpRequest,arena:impl Fn(&str)->Result<crate::tmp_param::TensorArena>,config:&super::remote::RemoteConfig,allowlist:Option<&super::remote::PeerAllowlist>,staging:Option<crate::tmp_param::TensorArena>)->Result<Value> {
    let TmpRequest::RemoteCopyTensors {owner,request,operation_id,address,selectors,names,pool}=request else {return Err(crate::types::DataFlowError::Invalid("expected remote tensor copy".into()));};
    let allowed=allowlist.map_or_else(||config.allowed_peers.contains(&address.ip()),|peers|peers.contains(&address.ip()));
    if !allowed {return Err(crate::types::DataFlowError::Invalid("remote tensor source peer not allowed".into()));}
    let token=std::env::var(&config.token_env).map_err(|_|crate::types::DataFlowError::Invalid("remote tensor credential unavailable".into()))?;
    Ok(json!({"operations":requests.submit_tmp_remote_tensor(owner,request,operation_id,address,selectors,names,arena(&pool)?,store.clone(),config.namespace.clone(),token,staging)?}))
}
pub fn dispatch_registered(store:&Arc<TmpParams>,requests:&PhysicalTransfers,request:TmpRequest,
    arena:impl Fn(&str)->Result<crate::tmp_param::TensorArena>)->Result<Value> {
    match request {
        TmpRequest::RetireOperations {owner,request,operations}=> {
            let retired=requests.retire_native_operations(owner,request,operations.clone())?;
            store.retire_tensor_receipts(owner,request,&operations)?;
            Ok(json!({"retired":retired}))
        },
        TmpRequest::ReleaseNames {owner,request,names}=>Ok(json!({"released":store.release_request_names(owner,request,&names)?})),
        TmpRequest::CancelProducers {owner,request,operations}=> {
            requests.cancel_tmp_producers(owner,request,&operations)?;Ok(json!({"cancelled":true}))
        },
        TmpRequest::CopyTensors {owner,request,operation_id,source,source_request,names,expected,slices,pool}=>Ok(json!({"operations":requests.submit_tmp_tensor_copy_sliced(owner,request,operation_id,source,source_request,names,expected,slices,arena(&pool)?,store.clone())?})),
        TmpRequest::PoolUsage {pools}=> {
            if pools.len()>64 {return Err(crate::types::DataFlowError::Invalid("pool usage query exceeds limit".into()));}
            let mut entries=Vec::with_capacity(pools.len());
            for pool_name in pools {
                let (free_bytes,capacity_bytes)=arena(&pool_name)?.usage_bytes()?;
                entries.push(json!({"pool":pool_name,"free_bytes":free_bytes,"capacity_bytes":capacity_bytes}));
            }
            Ok(json!({"pools":entries}))
        },
        TmpRequest::AliasTensors {owner,request,operation_id,source,source_request,names,expected,pool,auto_retire}=> {
            let (operations,retired)=requests.submit_tmp_tensor_alias_with_retire(owner,request,operation_id,source,source_request,names,expected,arena(&pool)?,store.clone(),auto_retire)?;
            Ok(json!({"operations":operations,"retired":retired}))
        },
        TmpRequest::PublishCompletedTensor {owner,request,producer,operation_id,index,name,spec}=>
            Ok(serde_json::to_value(unsafe {requests.publish_completed_tensor(owner,request,producer,operation_id,index,name,spec)}?)?),
        TmpRequest::PublishCompletedTensors {owner,request,producer,operation_id,items}=>
            Ok(serde_json::to_value(unsafe {requests.publish_completed_tensors(owner,request,producer,operation_id,items)}?)?),
        TmpRequest::ProducerLayout {owner,request,operation_id}=>Ok(json!({"views":requests.tensor_producer_layout(owner,request,operation_id)?})),
        TmpRequest::BorrowTensors {owner,request,operation_id,pool,names,return_layout}=> {
            if !return_layout {return Ok(json!({"operations":requests.submit_tmp_tensor_reader(owner,request,operation_id,names,arena(&pool)?,store.clone())?}));}
            let (operations,receipt)=requests.submit_tmp_tensor_reader_described(owner,request,operation_id,names,arena(&pool)?,store.clone())?;
            let layouts=receipt.map(|receipt|receipt.bindings.into_iter().zip(receipt.views)
                .map(|(binding,view)|tensor_layout(&binding,&view.spec,&view.allocation,view.compact)).collect::<Vec<_>>());
            Ok(json!({"operations":operations,"layouts":layouts}))
        },
        TmpRequest::BorrowTensorsBatch {owner,request,pool,items}=>Ok(json!({"operations":requests.submit_tmp_tensor_readers(owner,request,items,arena(&pool)?,store.clone())?})),
        TmpRequest::SubmitTensor {owner,request,operation_id,pool,names,specs,bytes,participants,return_layout}=> {
            let arena=arena(&pool)?;
            let plan=crate::global_param::transfers::TmpTensorPlan {location:arena.location().clone(),names,specs,bytes,participants};
            let native=plan.bytes.is_none();
            let operations=requests.submit_tmp_tensor(owner,request,operation_id,plan,arena,store.clone())?;
            let (producer_pending,views)=if native {
                requests.tensor_producer_pending_and_layout(owner,request,operation_id,return_layout)?
            } else {(false,None)};
            Ok(json!({"operations":operations,"producer_pending":producer_pending,"views":views}))
        },
        TmpRequest::ReadTensor {owner,request,name}=> {
            Ok(read_tensor_layouts(store,requests,owner,request,&[name])?.remove(0))
        },
        TmpRequest::ReadTensors {owner,request,names}=> {
            Ok(json!({"layouts":read_tensor_layouts(store,requests,owner,request,&names)?}))
        },
        TmpRequest::PublishTensorCache {owner,request,operation_id,items}=> {
            Ok(json!({"operations":requests.submit_tmp_mutation(owner,request,operation_id,crate::global_param::transfers::TmpTensorMutation::Cache {items},store.clone())?}))
        },
        TmpRequest::QueryTensorCache {owner,request,operation_id,items}=> {
            Ok(json!({"operations":requests.submit_tmp_mutation(owner,request,operation_id,crate::global_param::transfers::TmpTensorMutation::Query {items},store.clone())?}))
        },
        TmpRequest::QueryTensorCacheAny {owner,request,operation_id,items}=> {
            Ok(json!({"operations":requests.submit_tmp_mutation(owner,request,operation_id,crate::global_param::transfers::TmpTensorMutation::QueryAny {items},store.clone())?}))
        },
        TmpRequest::TransferTensors {owner,request,operation_id,targets,moving}=> {
            let targets=targets.into_iter().map(|t|crate::global_param::transfers::TensorRefTarget {owner:t.owner,request:t.request,names:t.names}).collect();
            Ok(json!({"operations":requests.submit_tmp_mutation(owner,request,operation_id,crate::global_param::transfers::TmpTensorMutation::Share {targets,moving},store.clone())?}))
        },
        request=>dispatch(store,requests,request),
    }
}
pub fn dispatch(store: &TmpParams, requests: &PhysicalTransfers, request: TmpRequest) -> Result<Value> {
    match request {
        TmpRequest::Publish { owner, request, outputs } => {
            let scope=requests.request_scopes(&[(owner,request)])?.remove(0);
            let leases = store.publish_request_batch(&scope, outputs)?;
            Ok(json!({"published": leases.len(), "bindings":leases.iter().map(|l|&l.binding).collect::<Vec<_>>()}))
        }
        TmpRequest::Read { owner, name } => {
            let lease = store.acquire(owner,&name)?;
            Ok(json!({"bytes":lease.read_bytes()?,"binding":lease.binding}))
        }
        TmpRequest::Handoff { source, target, target_request, names } => {
            let scopes=requests.request_scopes(&[(target,target_request)])?;
            let bindings = store.transfer_request_refs(source,&[ShareTarget {owner:target,names}],&scopes,true)?;
            Ok(json!({"moved":bindings.len(),"bindings":bindings}))
        }
        TmpRequest::Share { source, targets } => {
            let ids=targets.iter().map(|t|(t.owner,t.request)).collect::<Vec<_>>();
            let scopes=requests.request_scopes(&ids)?;
            let targets=targets.into_iter().map(|t|ShareTarget {owner:t.owner,names:t.names}).collect::<Vec<_>>();
            let bindings = store.transfer_request_refs(source,&targets,&scopes,false)?;
            Ok(json!({"shared":bindings.len(),"bindings":bindings}))
        }
        TmpRequest::Release { owner, bindings } => {
            let removed = store.release_batch(owner,&bindings)?;
            Ok(json!({"released":removed.iter().filter(|v|**v).count(),"removed":removed}))
        }
        TmpRequest::PublishCache { owner, items } => Ok(json!({"cached":store.publish_cache_batch(owner,items)?})),
        TmpRequest::QueryCache { owner, request, items } => {
            let scope=requests.request_scopes(&[(owner,request)])?.remove(0);
            Ok(json!({"outputs":store.query_request_cache_batch(&scope,items)?}))
        }
        TmpRequest::EvictCache { keys } => Ok(json!({"evicted":store.evict_cache_batch(&keys)?})),
        TmpRequest::ClearCache => Ok(json!({"evicted":store.clear_cache()})),
        _=>Err(crate::types::DataFlowError::Invalid("typed Tmp requires registered physical pools".into())),
    }
}

struct Scope { store: Arc<TmpParams>, owner: OwnerId }
impl Drop for Scope {
    fn drop(&mut self) { let _ = self.store.close(self.owner); }
}
pub(super) fn bind(store: Arc<TmpParams>, owner: OwnerId, closed: Arc<AtomicBool>) -> Result<Box<dyn Send+Sync>> {
    store.bind_owner(owner, closed)?;
    Ok(Box::new(Scope { store, owner }))
}

/// Resolve a bounded metadata batch under the original request authority.
/// Returned descriptions are not capabilities; consumers still validate bindings
/// at admission and retain the actual physical operation/grant through use.
fn read_tensor_layouts(store:&TmpParams,requests:&PhysicalTransfers,owner:OwnerId,request:u64,names:&[String])->Result<Vec<Value>> {
    if names.is_empty() || names.len()>256 {
        return Err(crate::types::DataFlowError::Invalid("tensor layout batch bound".into()));
    }
    let scope=requests.request_scopes(&[(owner,request)])?.remove(0);
    names.iter().map(|name| {
        let lease=store.acquire_tensor(&scope,name)?;let tensor=lease.tensor()?;
        Ok(tensor_layout(&lease.binding,tensor.spec(),tensor.allocation(),tensor.is_completed_subview()))
    }).collect()
}
fn tensor_layout(binding:&TmpBinding,spec:&crate::tmp_param::TensorSpec,allocation:&crate::memory::Allocation,compact:bool)->Value {
    if compact {
        json!({"binding":binding,"spec":spec,"allocation":allocation,"compact":true})
    } else {
        json!({"binding":binding,"spec":spec,"allocation":allocation})
    }
}
