//! Tmp/Weight tensor jobs use the existing scheduler, request reducer and native
//! event watcher. There is no resource-specific owner registry or worker.
use super::*;
use crate::global_param::request_refs::RankComponent;
use crate::{lifecycle::RequestScope,memory::{DeviceIpcDescriptor,Location,ProducerOutcome},
    tmp_param::{NamedTensor,TensorArena,TensorLease,TensorSpec,TensorWriteBatch,TmpBinding,TmpParams},
    weight_share::{LoadTicket,TensorWeightKey,TensorWeightWriter,WeightShare}};
use std::{os::unix::net::UnixStream,task::Poll,sync::{OnceLock,atomic::{AtomicBool,Ordering}}};
#[cfg(test)]
#[path="tensor_resources_tests.rs"] mod tests;

pub(crate) fn single_tensor_participant()->usize {1}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TmpTensorPlan {
    pub location:Location,pub names:Vec<String>,pub specs:Vec<TensorSpec>,
    /// Sequential native compute participants sharing one private allocation.
    /// Every declared peer has an independent terminal physical fence.
    #[serde(default="single_tensor_participant")] pub participants:usize,
    /// None grants native write access; Some is bounded host input/staging.
    #[serde(default)] pub bytes:Option<Vec<Vec<u8>>>}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightTensorPlan {
    pub key:TensorWeightKey,pub ticket:LoadTicket,pub spec:TensorSpec,
    #[serde(default)] pub bytes:Option<Vec<u8>>}
fn is_false(value:&bool)->bool {!*value}
#[derive(Clone,Debug,Serialize)]
pub struct TensorView {pub allocation:Allocation,pub spec:TensorSpec,#[serde(default,skip_serializing_if="is_false")] pub compact:bool}
#[derive(Clone,Debug,Serialize)]
pub struct TensorReceipt {pub bindings:Vec<TmpBinding>,pub views:Vec<TensorView>,pub cache_hits:Vec<crate::tmp_param::CacheHit>}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorRefTarget {pub owner:OwnerToken,pub request:u64,pub names:Vec<(String,String)>}
#[derive(Clone,Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum TmpTensorMutation {
    Share {targets:Vec<TensorRefTarget>,moving:bool},
    Query {items:Vec<(crate::tmp_param::CacheQuery,TensorSpec)>},
    QueryAny {items:Vec<crate::tmp_param::CacheQuery>},
    Cache {items:Vec<crate::tmp_param::CachePublication>}}

enum Io {Tmp(TensorWriteBatch),Weight(TensorWeightWriter),Read(crate::tmp_param::TensorRead),Remote(crate::tmp_param::TensorRemoteBatch)}
pub(super) struct TensorFence {io:Mutex<Option<Io>>}
impl TensorFence {
    pub fn export_host(&self,participant:RankComponent,channel:UnixStream)->Result<crate::memory::HostIpcDescriptor> {
        let mut io=self.io.lock();
        if participant.component!=0 || (participant.rank!=0 && !matches!(io.as_ref(),Some(Io::Tmp(_)))) {
            return Err(DataFlowError::Invalid("undeclared tensor participant".into()));
        }
        match io.as_mut() {
            Some(Io::Tmp(batch))=>batch.export_participant_host(participant.rank as usize,channel),Some(Io::Weight(writer))=>writer.batch.export_host(channel),Some(Io::Read(reader))=>reader.export_host(channel),
            Some(Io::Remote(_))=>Err(DataFlowError::Invalid("remote reads do not export local write grants".into())),
            None=>Err(DataFlowError::Stale("tensor producer consumed".into()))}
    }
    pub fn export(&self,participant:RankComponent,channel:UnixStream)->Result<DeviceIpcDescriptor> {
        let mut io=self.io.lock();
        if participant.component!=0 || (participant.rank!=0 && !matches!(io.as_ref(),Some(Io::Tmp(_)))) {
            return Err(DataFlowError::Invalid("undeclared tensor participant".into()));
        }
        match io.as_mut() {
            Some(Io::Tmp(batch))=>batch.export_participant_ipc(participant.rank as usize,channel),
            Some(Io::Weight(writer))=>writer.batch.export_ipc(channel),
            Some(Io::Read(reader))=>reader.export_ipc(channel),
            Some(Io::Remote(_))=>Err(DataFlowError::Invalid("remote reads do not export local write grants".into())),
            None=>Err(DataFlowError::Stale("tensor producer consumed".into()))}
    }
    pub fn poll(&self,cancelled:bool)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cancelled,cx))}
    pub(crate) fn poll_with(&self,cancelled:bool,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        let mut io=self.io.lock();let batch=match io.as_mut() {
            Some(Io::Tmp(batch))=>batch,
            Some(Io::Weight(writer))=>&mut writer.batch,
            Some(Io::Read(reader))=> {if cancelled {reader.cancel();}return reader.poll_with(cx);},
            Some(Io::Remote(reader))=>return cx.sample(reader.poll(cancelled)),
            None=>return Poll::Ready(ProducerOutcome::Unknown("tensor producer consumed".into()))};
        if cancelled {batch.cancel();}batch.poll_with(cx)
    }
}
enum Target {
    RemoteSource {store:Arc<TmpParams>,sources:Vec<Arc<TensorLease>>},
    RemoteCopy {store:Arc<TmpParams>,names:Vec<String>,staged:bool,connection:RemoteConnection},
    Copy {store:Arc<TmpParams>,sources:Vec<Arc<TensorLease>>,names:Vec<String>,alias:bool},
    Tmp {store:Arc<TmpParams>,names:Vec<String>,specs:Vec<TensorSpec>,bytes:Option<Vec<Vec<u8>>>,participants:usize},
    Weight {store:Arc<WeightShare>,plan:WeightTensorPlan},
    Reader(TensorReceipt),
    Mutation {store:Arc<TmpParams>,mutation:TmpTensorMutation,targets:Vec<Arc<RequestScope>>}}
pub(super) struct TensorWork {
    pub events:OnceLock<Arc<native_fence::NativeFence>>,pub arena:Option<TensorArena>,
    scope:Arc<RequestScope>,operation:u64,io:OnceLock<Arc<TensorFence>>,target:Target,
    fence_taken:AtomicBool}
struct RemoteConnection {address:std::net::SocketAddr,request:crate::service::remote::RemoteRequest,
    specs:Vec<TensorSpec>,sizes:Vec<usize>,arena:TensorArena,retry:Mutex<(Option<Instant>,u32)>,deadline:Mutex<Option<Instant>>,reserved:Mutex<Option<Vec<Arc<TensorLease>>>>}
impl TensorWork {
    pub(super) fn remote_source(scope:Arc<RequestScope>,operation:u64,store:Arc<TmpParams>,sources:Vec<Arc<TensorLease>>,arena:Option<TensorArena>)->Self {
        Self {events:OnceLock::new(),arena,scope,operation,io:OnceLock::new(),fence_taken:AtomicBool::new(false),target:Target::RemoteSource {store,sources}}
    }
    pub(super) fn is_remote_source(&self)->bool {matches!(&self.target,Target::RemoteSource {..})}
    pub(super) fn is_local_fast(&self)->bool {!matches!(&self.target,Target::RemoteCopy {..})}
    pub(super) fn blocks_pool_retirement(&self,locations:&[Location])->bool {
        match &self.target {
            // Parked immutable readers retain these exact physical allocations.
            // An unrelated live model's weights must not block a KV revision's
            // retirement; unknown targets and all producers remain conservative.
            Target::Reader(receipt)=>receipt.views.is_empty() || receipt.views.iter()
                .any(|view|locations.contains(&view.allocation.location)),
            _=>true}
    }
    pub fn retry_at(&self)->Option<Instant> {match &self.target {Target::RemoteCopy {connection,..}=>connection.retry.lock().0,_=>None}}
    pub fn capacity_tickets(&self,events:&CapacityEvents)->Option<Vec<CapacityTicket>> {
        if let Target::RemoteCopy {connection,..}=&self.target {if self.events.get().is_none() {
            return if connection.reserved.lock().is_none() {events.ticket(connection.arena.location()).map(|t|vec![t])}else{None};
        }}
        self.arena.as_ref().and_then(|a|events.ticket(a.location())).map(|t|vec![t])
    }
}
impl Drop for TensorWork {
    fn drop(&mut self) {
        // Drop actual grants/attempts before aborting the unfinished ticket.
        // Unknown jobs retain this entire Work in the canonical quarantine.
        drop(self.events.take());drop(self.io.take());
        if let Target::Weight {store,plan}=&self.target {let _=store.abort_tensor(&plan.key,plan.ticket);}
    }
}
fn receipt(tensors:&[Arc<TensorLease>],bindings:Vec<TmpBinding>)->TensorReceipt {
    TensorReceipt {bindings,views:tensors.iter().map(|t|TensorView {allocation:t.allocation().clone(),spec:t.spec().clone(),compact:t.is_completed_subview()}).collect(),cache_hits:vec![]}
}
impl PhysicalTransfers {
    /// Cancel exact Tmp producers or typed readers, never the enclosing request or Global jobs.
    pub fn cancel_tmp_producers(&self,owner:OwnerToken,request:u64,operations:&[u64])->Result<()> {
        if operations.len()>256 {return Err(DataFlowError::Invalid("temporary cancellation count".into()));}
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let ids=operations.iter().map(|operation|requests::operation_job(&state,owner,request,*operation)).collect::<Result<Vec<_>>>()?;
        for id in &ids {
            let job=&state.jobs[id];if job.releasable() || job.progress()==Progress::Quarantined {continue;}
            let pending=job.pending.as_ref().ok_or_else(||DataFlowError::Busy("temporary producer transitioning".into()))?;
            if !matches!(&pending.plan,WorkPlan::Tensor(work) if matches!(&work.target,Target::Tmp {..}|Target::Reader(_)|Target::Copy {..}|Target::RemoteCopy {..}|Target::Mutation {..})) {
                return Err(DataFlowError::Invalid("operation is not a temporary producer or typed reader".into()));
            }
        }
        for id in ids {state.jobs.get_mut(&id).unwrap().cancel();}
        drop(state);self.shared.events.notify();Ok(())
    }
    pub fn submit_tmp_remote_tensor(&self,owner:OwnerToken,request:u64,operation:u64,address:std::net::SocketAddr,
        selectors:Vec<super::tensor_remote::RemoteTensorSelector>,names:Vec<String>,arena:TensorArena,store:Arc<TmpParams>,namespace:String,token:String,staging:Option<TensorArena>)->Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"tmp_remote_tensor",vec![(operation,(address,selectors,names,arena.location().clone()))],|mut items| {
            let (address,selectors,names,_)=items.pop().unwrap().1;
            if names.is_empty() || names.len()>256 || names.len()!=selectors.len() || names.iter().any(|n|n.is_empty() || n.len()>480 || n.contains('\0'))
                || names.iter().collect::<HashSet<_>>().len()!=names.len() {return Err(DataFlowError::Invalid("remote tensor copy batch".into()));}
            let location=selectors[0].allocation().location.clone();
            if selectors.iter().any(|s|s.allocation().location.endpoint!=location.endpoint || s.allocation().location.epoch!=location.epoch) {return Err(DataFlowError::Invalid("remote tensor copy requires one source MM epoch".into()));}
            for selector in &selectors {
                selector.spec().validate(selector.allocation().bytes)?;
                selector.effective_spec().validate(selector.allocation().bytes)?;
            }
            let specs=selectors.iter().map(|s|s.transfer_spec()).collect::<Vec<_>>();let sizes=selectors.iter().map(|s|s.transfer_bytes()).collect::<Result<Vec<_>>>()?;
            store.tensor_batch_budget(&arena,&specs)?;
            for (spec,bytes) in specs.iter().zip(&sizes) {spec.validate(*bytes)?;}
            let mut bytes=sizes.iter().try_fold(0usize,|n,b|n.checked_add(b.div_ceil(arena.slot_bytes()).checked_mul(arena.slot_bytes())?))
                .ok_or_else(||DataFlowError::Exhausted("remote tensor copy byte budget".into()))?;
            if bytes>arena.capacity_bytes()? {return Err(DataFlowError::Exhausted("remote target footprint exceeds physical pool".into()));}
            let staged=!self.shared.store.remote_direct(arena.location())?;
            let io_arena=if staged {staging.as_ref().ok_or_else(||DataFlowError::Invalid("remote non-Host tensor requires registered Tmp Host staging pool".into()))?}else{&arena};
            if staged {bytes=bytes.checked_add(sizes.iter().try_fold(0usize,|n,b|n.checked_add(b.div_ceil(io_arena.slot_bytes()).checked_mul(io_arena.slot_bytes())?)).ok_or_else(||DataFlowError::Exhausted("remote staging byte budget".into()))?).ok_or_else(||DataFlowError::Exhausted("remote staging byte budget".into()))?;}
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("remote tensor copy byte budget".into()));}
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let remote=crate::service::remote::RemoteRequest {frozen:None,transfer_protocol:self.shared.store.remote_protocol(),allowed_source_media:None,allow_device:self.shared.store.remote_device_allowed(),speculative:false,namespace,token,provider:location.endpoint,epoch:location.epoch,pages:vec![],typed:Some(selectors)};
            let connection=RemoteConnection {address,request:remote,specs,sizes,arena:io_arena.clone(),retry:Mutex::new((None,0)),deadline:Mutex::new(None),reserved:Mutex::new(None)};
            Ok(vec![Pending {plan:WorkPlan::Tensor(TensorWork {events:OnceLock::new(),arena:Some(arena),scope,operation,io:OnceLock::new(),fence_taken:AtomicBool::new(false),target:Target::RemoteCopy {store,names,staged,connection}}),bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    pub fn submit_tmp_tensor_copy(&self,owner:OwnerToken,request:u64,operation:u64,source:OwnerToken,source_request:u64,names:Vec<(String,String)>,expected:Option<Vec<TmpBinding>>,arena:TensorArena,store:Arc<TmpParams>)->Result<Vec<OperationReport>> {
        self.submit_tmp_tensor_copy_mode(owner,request,operation,source,source_request,names,expected,None,arena,store,false)
    }
    pub fn submit_tmp_tensor_copy_sliced(&self,owner:OwnerToken,request:u64,operation:u64,source:OwnerToken,source_request:u64,names:Vec<(String,String)>,expected:Option<Vec<TmpBinding>>,slices:Option<Vec<Option<TensorSpec>>>,arena:TensorArena,store:Arc<TmpParams>)->Result<Vec<OperationReport>> {
        self.submit_tmp_tensor_copy_mode(owner,request,operation,source,source_request,names,expected,slices,arena,store,false)
    }
    // Zero-copy alias performs no physical IO, no pool reservation, and has no
    // queue dependencies: it binds existing immutable source leases under new
    // names in the same registered pool. Commit synchronously under the same
    // request/replay/retire/cancellation ledger so callers receive TensorReady
    // directly in the submission reply without a worker round-trip.
    pub fn submit_tmp_tensor_alias(&self,owner:OwnerToken,request:u64,operation:u64,source:OwnerToken,source_request:u64,names:Vec<(String,String)>,expected:Vec<TmpBinding>,arena:TensorArena,store:Arc<TmpParams>)->Result<Vec<OperationReport>> {
        self.submit_tmp_tensor_alias_with_retire(owner,request,operation,source,source_request,names,expected,arena,store,false).map(|(ops,_)|ops)
    }
    pub fn submit_tmp_tensor_alias_with_retire(&self,owner:OwnerToken,request:u64,operation:u64,source:OwnerToken,source_request:u64,names:Vec<(String,String)>,expected:Vec<TmpBinding>,arena:TensorArena,store:Arc<TmpParams>,auto_retire:bool)->Result<(Vec<OperationReport>,bool)> {
        let payload=(source,source_request,names,Some(expected),arena.location().clone(),true);
        let (digest,_)=crate::util::hash_json_bounded(&("tmp_tensor_copy",&payload),8*1024*1024)?;
        let specs=[(operation,digest)];
        {
            let state=self.shared.state.lock();
            let missing=self.check_submission(&state,owner,request,&specs)?;
            if missing.is_empty() {return Ok((Self::reports_for(&state,owner.id,request,&specs),false));}
        }
        let (source,source_request,names,expected,_,_)=payload;
        if names.is_empty() || names.len()>256 || names.iter().map(|(_,to)|to).collect::<HashSet<_>>().len()!=names.len() {
            return Err(DataFlowError::Invalid("tensor copy batch".into()));
        }
        let scopes=self.request_scopes(&[(owner,request),(source,source_request)])?;
        if expected.as_ref().is_some_and(|e|e.len()!=names.len()) {return Err(DataFlowError::Invalid("tensor copy binding coverage".into()));}
        let sources=names.iter().enumerate().map(|(i,(from,_))| {
            let lease=store.acquire_tensor(&scopes[1],from)?;
            if expected.as_ref().is_some_and(|e|e[i]!=lease.binding) {return Err(DataFlowError::Stale("tensor copy source binding changed".into()));}
            Ok(lease.tensor()?.clone())
        }).collect::<Result<Vec<_>>>()?;
        if sources.iter().any(|tensor|&tensor.allocation().location!=arena.location()) {
            return Err(DataFlowError::Invalid("zero-copy alias requires the same registered pool".into()));
        }
        let target_names:Vec<String>=names.into_iter().map(|(_,to)|to).collect();
        let scope=scopes[0].clone();
        let pending=Pending {plan:WorkPlan::Tensor(TensorWork {events:OnceLock::new(),arena:Some(arena),scope:scope.clone(),operation,io:OnceLock::new(),fence_taken:AtomicBool::new(false),
            target:Target::Copy {store:store.clone(),sources:sources.clone(),names:target_names.clone(),alias:true}}),bytes:0,waiting_for:None,after:vec![],frontier:vec![]};
        let (ops,retired)=self.submit_immediate_tensor_alias(owner,request,operation,digest,pending,auto_retire,|| {
            scope.check()?;
            let leases=store.publish_tensors(&scope,operation,target_names.iter().zip(&sources).map(|(name,tensor)|NamedTensor {name:name.clone(),tensor:tensor.clone()}).collect())?;
            Ok(receipt(&sources,leases.into_iter().map(|l|l.binding).collect()))
        })?;
        if retired {
            store.retire_tensor_receipts(owner,request,&[operation])?;
        }
        Ok((ops,retired))
    }
    fn submit_tmp_tensor_copy_mode(&self,owner:OwnerToken,request:u64,operation:u64,source:OwnerToken,source_request:u64,names:Vec<(String,String)>,expected:Option<Vec<TmpBinding>>,slices:Option<Vec<Option<TensorSpec>>>,arena:TensorArena,store:Arc<TmpParams>,alias:bool)->Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"tmp_tensor_copy",vec![(operation,(source,source_request,names,expected,slices,arena.location().clone(),alias))],|mut items| {
            let (source,source_request,names,expected,slices,_,alias)=items.pop().unwrap().1;
            if names.is_empty() || names.len()>256 || names.iter().map(|(_,to)|to).collect::<HashSet<_>>().len()!=names.len() {
                return Err(DataFlowError::Invalid("tensor copy batch".into()));
            }
            let scopes=self.request_scopes(&[(owner,request),(source,source_request)])?;
            if expected.as_ref().is_some_and(|e|e.len()!=names.len()) {return Err(DataFlowError::Invalid("tensor copy binding coverage".into()));}
            if slices.as_ref().is_some_and(|s|s.len()!=names.len()) {return Err(DataFlowError::Invalid("tensor copy slice coverage".into()));}
            let sources=names.iter().enumerate().map(|(i,(from,_))| {
                let lease=store.acquire_tensor(&scopes[1],from)?;
                if expected.as_ref().is_some_and(|e|e[i]!=lease.binding) {return Err(DataFlowError::Stale("tensor copy source binding changed".into()));}
                let tensor=lease.tensor()?.clone();
                if let Some(Some(sub_spec))=slices.as_ref().and_then(|s|s.get(i)) {
                    if alias {return Err(DataFlowError::Invalid("zero-copy alias does not accept subslice copy".into()));}
                    return tensor.view(sub_spec.clone());
                }
                Ok(tensor)
            }).collect::<Result<Vec<_>>>()?;
            if alias && sources.iter().any(|tensor|&tensor.allocation().location!=arena.location()) {
                return Err(DataFlowError::Invalid("zero-copy alias requires the same registered pool".into()));
            }
            let bytes=if alias {0}else{arena.copy_reservation_bytes(&sources)?};
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("tensor copy byte budget".into()));}
            Ok(vec![Pending {plan:WorkPlan::Tensor(TensorWork {events:OnceLock::new(),arena:Some(arena),scope:scopes[0].clone(),operation,io:OnceLock::new(),fence_taken:AtomicBool::new(false),
                target:Target::Copy {store,sources,names:names.into_iter().map(|(_,to)|to).collect(),alias}}),bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    /// Submission readiness is a boolean inspection of the canonical job; it
    /// must not clone/serialize layouts that the client will request separately.
    pub(crate) fn tensor_producer_pending(&self,owner:OwnerToken,request:u64,operation:u64)->Result<bool> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
        if job.cancelled() || job.progress().terminal() {return Ok(false);}
        Ok(match job.pending.as_ref().map(|p|&p.plan) {
            Some(WorkPlan::Tensor(work))=>work.io.get().is_none(),
            None=>true,_=>false})
    }
    pub(crate) fn tensor_producer_pending_and_layout(&self,owner:OwnerToken,request:u64,operation:u64,return_layout:bool)->Result<(bool,Option<Vec<TensorView>>)> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
        if job.cancelled() {
            return if return_layout {Err(DataFlowError::Cancelled)} else {Ok((false,None))};
        }
        if job.progress().terminal() {
            return if return_layout {
                Err(DataFlowError::Transfer(format!("tensor producer unavailable: {:?}",job.status())))
            } else {Ok((false,None))};
        }
        let pending=match job.pending.as_ref().map(|p|&p.plan) {
            Some(WorkPlan::Tensor(work))=>work.io.get().is_none(),
            None=>true,_=>false};
        if !return_layout || pending {return Ok((pending,None));}
        let Some(Pending {plan:WorkPlan::Tensor(work),..})=job.pending.as_ref() else {return Ok((false,None));};
        if !matches!(&work.target,Target::Tmp {bytes:None,..}|Target::Weight {plan:WeightTensorPlan {bytes:None,..},..}) {
            return Err(DataFlowError::Invalid("not a native tensor producer".into()));
        }
        let Some(fence)=work.io.get() else {return Ok((false,None));};
        let io=fence.io.lock();
        let batch=match io.as_ref() {
            Some(Io::Tmp(batch))=>batch,
            Some(Io::Weight(writer))=>&writer.batch,
            _=>return Err(DataFlowError::Invalid("not a native tensor producer".into()))};
        let views=batch.allocations().into_iter().zip(batch.specs()).map(|(allocation,spec)|TensorView {allocation,spec:spec.clone(),compact:false}).collect();
        Ok((false,Some(views)))
    }
    /// Publish an immutable range under the original request and producer.
    /// The safety contract is identical to `publish_completed_tensors`.
    pub unsafe fn publish_completed_tensor(&self,owner:OwnerToken,request:u64,producer:u64,
        operation:u64,index:usize,name:String,spec:TensorSpec)->Result<TensorReceipt> {
        unsafe {self.publish_completed_tensors(owner,request,producer,operation,vec![(index,name,spec)])}
    }
    /// Atomically publish ordered immutable ranges from one original producer.
    ///
    /// # Safety
    /// The caller has physically joined every participant's prior writes to
    /// every selected range (CPU join or actual CUDA checkpoint). No participant
    /// may subsequently modify published bytes. The enclosing producer remains
    /// live and retains all original physical completion obligations.
    pub unsafe fn publish_completed_tensors(&self,owner:OwnerToken,request:u64,producer:u64,
        operation:u64,items:Vec<(usize,String,TensorSpec)>)->Result<TensorReceipt> {
        if items.is_empty() || items.len()>256 {
            return Err(DataFlowError::Invalid("completed tensor batch requires 1..256 ranges".into()));
        }
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,producer)?;let job=&state.jobs[&id];
        if job.cancelled() {return Err(DataFlowError::Cancelled);}
        let Some(Pending {plan:WorkPlan::Tensor(work),..})=job.pending.as_ref() else {
            return Err(DataFlowError::Stale("completed range requires its live producer".into()));
        };
        work.scope.check()?;
        let Target::Tmp {store,names,bytes:None,..}=&work.target else {return Err(DataFlowError::Invalid("completed range requires a native Tmp producer".into()));};
        if operation==producer || items.iter().any(|(_,name,_)|names.contains(name)) {
            return Err(DataFlowError::Invalid("completed range cannot replace its producer identity".into()));
        }
        let mut io=work.io.get().ok_or_else(||DataFlowError::Busy("producer not prepared".into()))?.io.lock();
        let Some(Io::Tmp(batch))=io.as_mut() else {return Err(DataFlowError::Stale("producer consumed".into()));};
        // Preflight every view before the single canonical name commit. Creating
        // CompletedRead pins is harmless if a later view/name fails validation;
        // no snapshot binding becomes visible until publish_tensors succeeds.
        let mut tensors=Vec::with_capacity(items.len());let mut outputs=Vec::with_capacity(items.len());
        for (index,name,spec) in items {
            let tensor=unsafe {batch.completed_view(index,spec)}?;
            outputs.push(NamedTensor {name,tensor:tensor.clone()});tensors.push(tensor);
        }
        let leases=store.publish_tensors(&work.scope,operation,outputs)?;
        // This is a synchronous metadata commit, not a second physical job.
        // Its bindings own the leases; no terminal producer receipt is invented.
        store.retire_tensor_receipts(owner,request,&[operation])?;
        Ok(receipt(&tensors,leases.into_iter().map(|l|l.binding).collect()))
    }
    /// Metadata only; the caller still needs the matching native write grant.
    pub fn tensor_producer_layout(&self,owner:OwnerToken,request:u64,operation:u64)->Result<Vec<TensorView>> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
        if job.cancelled() {return Err(DataFlowError::Cancelled);}
        let Some(Pending {plan:WorkPlan::Tensor(work),..})=job.pending.as_ref() else {
            return if job.progress().terminal() {Err(DataFlowError::Transfer(format!("tensor producer unavailable: {:?}",job.status())))}
                else {Err(DataFlowError::Busy("tensor producer is preparing".into()))};
        };
        if !matches!(&work.target,Target::Tmp {bytes:None,..}|Target::Weight {plan:WeightTensorPlan {bytes:None,..},..}) {
            return Err(DataFlowError::Invalid("not a native tensor producer".into()));
        }
        let io=work.io.get().ok_or_else(||DataFlowError::Busy("tensor producer is waiting for capacity".into()))?.io.lock();
        let batch=match io.as_ref() {Some(Io::Tmp(batch))=>batch,Some(Io::Weight(writer))=>&writer.batch,_=>return Err(DataFlowError::Invalid("not a native tensor producer".into()))};
        Ok(batch.allocations().into_iter().zip(batch.specs()).map(|(allocation,spec)|TensorView {allocation,spec:spec.clone(),compact:false}).collect())
    }
    pub async fn wait_tensor_producer_layout(&self,owner:OwnerToken,request:u64,operation:u64)->Result<Vec<TensorView>> {
        loop {
            let observed=self.shared.events.observe();
            match self.tensor_producer_layout(owner,request,operation) {
                Err(DataFlowError::Busy(_))=>self.shared.events.wait_changed_async(observed).await,
                result=>return result}
        }
    }
    pub fn submit_tmp_mutation(&self,owner:OwnerToken,request:u64,operation:u64,mutation:TmpTensorMutation,store:Arc<TmpParams>)->Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"tmp_mutation",vec![(operation,mutation)],|mut items| {
            let mutation=items.pop().unwrap().1;let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let targets=if let TmpTensorMutation::Share {targets,..}=&mutation {
                self.request_scopes(&targets.iter().map(|t|(t.owner,t.request)).collect::<Vec<_>>())?
            } else {vec![]};
            Ok(vec![Pending {plan:WorkPlan::Tensor(TensorWork {events:OnceLock::new(),arena:None,scope,operation,io:OnceLock::new(),fence_taken:AtomicBool::new(false),target:Target::Mutation {store,mutation,targets}}),
                bytes:0,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    pub fn submit_tmp_tensor_reader(&self,owner:OwnerToken,request:u64,operation:u64,names:Vec<String>,arena:TensorArena,store:Arc<TmpParams>)->Result<Vec<OperationReport>> {
        self.submit_tmp_tensor_readers(owner,request,vec![(operation,names)],arena,store)
    }
    /// Return descriptions only for the exact read resources installed by this
    /// admission. Preparation can lose a concurrent replay, so its receipt alone
    /// is insufficient: confirm the original physical fence under scheduler ownership.
    /// Descriptions never replace attachment of that operation's native grant.
    pub fn submit_tmp_tensor_reader_described(&self,owner:OwnerToken,request:u64,operation:u64,names:Vec<String>,arena:TensorArena,store:Arc<TmpParams>)->Result<(Vec<OperationReport>,Option<TensorReceipt>)> {
        let mut captured=None;
        let operations=self.submit_request_work(owner,request,"tmp_tensor_reader",vec![(operation,(arena.location().clone(),names))],|mut items| {
            let (_,(_,names))=items.pop().unwrap();
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let leases=names.iter().map(|name|store.acquire_tensor(&scope,name)).collect::<Result<Vec<_>>>()?;
            let tensors=leases.iter().map(|lease|Ok(lease.tensor()?.clone())).collect::<Result<Vec<_>>>()?;
            let layouts=receipt(&tensors,leases.into_iter().map(|lease|lease.binding).collect());
            let pending=self.tensor_reader_work(scope,operation,arena,tensors)?;
            let WorkPlan::Tensor(work)=&pending[0].plan else {unreachable!()};
            captured=Some((work.io.get().unwrap().clone(),layouts));
            Ok(pending)
        })?;
        let layouts=captured.and_then(|(io,layouts)| {
            let state=self.shared.state.lock();
            let id=requests::operation_job(&state,owner,request,operation).ok()?;
            let job=&state.jobs[&id];
            if job.cancelled() {return None;}
            let Some(WorkPlan::Tensor(work))=job.pending.as_ref().map(|pending|&pending.plan) else {return None};
            (matches!(&work.target,Target::Reader(_)) && work.io.get().is_some_and(|installed|Arc::ptr_eq(installed,&io))).then_some(layouts)
        });
        Ok((operations,layouts))
    }
    /// One submission transaction; each consumer retains its original operation
    /// and physical read fence. No grants escape a failed preparation batch.
    pub fn submit_tmp_tensor_readers(&self,owner:OwnerToken,request:u64,operations:Vec<(u64,Vec<String>)>,arena:TensorArena,store:Arc<TmpParams>)->Result<Vec<OperationReport>> {
        let plans=operations.into_iter().map(|(operation,names)|(operation,(arena.location().clone(),names))).collect();
        self.submit_request_work(owner,request,"tmp_tensor_reader",plans,|items| {
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let mut pending=Vec::with_capacity(items.len());
            for (operation,(_,names)) in items {
                let tensors=names.iter().map(|n|store.acquire_tensor(&scope,n).and_then(|l|Ok(l.tensor()?.clone()))).collect::<Result<Vec<_>>>()?;
                pending.extend(self.tensor_reader_work(scope.clone(),operation,arena.clone(),tensors)?);
            }
            Ok(pending)
        })
    }
    pub fn submit_weight_tensor_reader(&self,owner:OwnerToken,request:u64,operation:u64,key:TensorWeightKey,spec:TensorSpec,arena:TensorArena,store:Arc<WeightShare>)->Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"weight_tensor_reader",vec![(operation,(key,spec))],|mut items| {
            let (key,spec)=items.pop().unwrap().1;let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let tensor=store.acquire_tensor_for_owner(owner,&key,&spec)?.tensor().clone();
            self.tensor_reader_work(scope,operation,arena,vec![tensor])
        })
    }
    fn tensor_reader_work(&self,scope:Arc<RequestScope>,operation:u64,arena:TensorArena,tensors:Vec<Arc<TensorLease>>)->Result<Vec<Pending>> {
        // Local readers alias already charged resident storage: no allocation,
        // staging or transfer bytes are introduced. Charging every read again
        // makes permanent model readers exhaust the unrelated IO byte budget.
        // Pins/fences and the bounded operation records still own every reader.
        let bytes=0;
        let output=receipt(&tensors,vec![]);
        let io=Arc::new(TensorFence {io:Mutex::new(Some(Io::Read(arena.prepare_read_batch(&tensors)?)))});
        let events=OnceLock::from(native_fence::NativeFence::tensor(scope.clone(),io.clone()));
        Ok(vec![Pending {plan:WorkPlan::Tensor(TensorWork {events,arena:Some(arena),scope,operation,io:OnceLock::from(io),fence_taken:AtomicBool::new(false),target:Target::Reader(output)}),
            bytes,waiting_for:None,after:vec![],frontier:vec![]}])
    }
    pub fn submit_tmp_tensor(&self,owner:OwnerToken,request:u64,operation:u64,plan:TmpTensorPlan,
        arena:TensorArena,store:Arc<TmpParams>)->Result<Vec<OperationReport>> {
        self.submit_request_work_with_scope(owner,request,"tmp_tensor",Vec::new(),false,vec![(operation,plan)],|mut items,existing_scope| {
            let plan=items.pop().unwrap().1;
            if operation==0 || plan.names.is_empty() || plan.names.len()>256 || plan.names.len()!=plan.specs.len()
                || plan.names.iter().any(|n|n.is_empty() || n.len()>480 || n.contains('\0'))
                || plan.names.iter().collect::<HashSet<_>>().len()!=plan.names.len()
                || &plan.location!=arena.location() {return Err(DataFlowError::Invalid("temporary tensor plan".into()));}
            if plan.participants==0 || plan.participants>256 || (plan.bytes.is_some() && plan.participants!=1) {
                return Err(DataFlowError::Invalid("native tensor participants must contain 1..256 peers; staged input requires one".into()));
            }
            for spec in &plan.specs {spec.validate(arena.capacity_bytes()?)?;}
            if plan.bytes.as_ref().is_some_and(|b|b.len()!=plan.specs.len()) {return Err(DataFlowError::Invalid("temporary tensor input count".into()));}
            let bytes=arena.batch_bytes(&plan.specs)?;
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("temporary tensor batch budget".into()));}
            let scope=match existing_scope {
                Some(scope)=>scope,
                None=>self.request_scopes(&[(owner,request)])?.remove(0)};
            // Keep the immediate grant when capacity is available. A shortage
            // becomes an admitted scheduler phase, not a failed submission.
            let io=if plan.bytes.is_none() {match store.prepare_tensor_batch(&scope,&arena,&plan.specs) {
                Ok(mut batch)=>{batch.declare_participants(plan.participants)?;Some(Arc::new(TensorFence {io:Mutex::new(Some(Io::Tmp(batch)))}))},
                Err(DataFlowError::Capacity(_))=> {
                    let grants={let state=self.shared.state.lock();state.jobs.values().filter_map(|job|job.pending.as_ref()).filter_map(|pending|match &pending.plan {
                        WorkPlan::Tensor(work) if Arc::ptr_eq(&work.scope,&scope) && matches!(&work.target,Target::Tmp {..})
                            && work.arena.as_ref().is_some_and(|a|a.location()==arena.location())=>work.io.get().cloned(),
                        _=>None}).collect()};
                    let held=retained_tmp_bytes(&store,std::slice::from_ref(&scope),grants,&arena)?;
                    if held.saturating_add(bytes)>arena.capacity_bytes()? {
                        return Err(DataFlowError::Exhausted("request's retained temporary tensors and new allocation exceed pool capacity".into()));
                    }
                    None
                },
                Err(error)=>return Err(error)}} else {None};
            let events=io.as_ref().map(|io|native_fence::NativeFence::tensor(scope.clone(),io.clone()));
            Ok(vec![Pending {plan:WorkPlan::Tensor(TensorWork {events:events.map(OnceLock::from).unwrap_or_default(),arena:Some(arena),scope,operation,io:io.map(OnceLock::from).unwrap_or_default(),fence_taken:AtomicBool::new(false),
                target:Target::Tmp {store,names:plan.names,specs:plan.specs,bytes:plan.bytes,participants:plan.participants}}),
                bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    pub fn submit_weight_tensor(&self,owner:OwnerToken,request:u64,operation:u64,plan:WeightTensorPlan,
        arena:TensorArena,store:Arc<WeightShare>)->Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"weight_tensor",vec![(operation,plan)],|mut items| {
            let plan=items.pop().unwrap().1;
            if operation==0 || &plan.key.location!=arena.location() || arena.reservation_bytes(&plan.spec)?>self.shared.limits.max_active_bytes {
                return Err(DataFlowError::Invalid("weight tensor plan".into()));
            }
            plan.spec.validate(arena.capacity_bytes()?)?;
            store.validate_tensor_producer(owner,&plan.key,plan.ticket,&plan.spec)?;
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let io=if plan.bytes.is_none() {Some(Arc::new(TensorFence {io:Mutex::new(Some(Io::Weight(store.prepare_tensor_device(&plan.key,plan.ticket,&arena)?)))}))} else {None};
            let events=io.as_ref().map(|io|native_fence::NativeFence::tensor(scope.clone(),io.clone()));
            let bytes=arena.reservation_bytes(&plan.spec)?;
            Ok(vec![Pending {plan:WorkPlan::Tensor(TensorWork {events:events.map(OnceLock::from).unwrap_or_default(),arena:Some(arena),scope,operation,io:io.map(OnceLock::from).unwrap_or_default(),fence_taken:AtomicBool::new(false),target:Target::Weight {store,plan}}),bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
}
fn retained_tmp_bytes(store:&TmpParams,scopes:&[Arc<RequestScope>],grants:Vec<Arc<TensorFence>>,arena:&TensorArena)->Result<usize> {
    let mut allocations=store.request_tensor_allocations(scopes,arena.location())?;
    for grant in grants {if let Some(Io::Tmp(batch))=grant.io.lock().as_ref() {allocations.extend(batch.allocations());}}
    let mut unique=HashSet::new();let mut held=0usize;
    for allocation in allocations {if unique.insert(allocation.slot_key()?) {held=held.saturating_add(allocation.reserved_slots()*arena.slot_bytes());}}
    Ok(held)
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,mut pending)=wave.pop().unwrap();let WorkPlan::Tensor(work)=&pending.plan else {unreachable!()};
    let mut result=omni_native_runtime::task::catch_unwind(async {
        if let Target::RemoteSource {store,sources}=&work.target {
            if work.events.get().is_none() {
                work.scope.check()?;
                let (mut physical,mut retained)=if let Some(arena)=&work.arena {
                    let staged=store.copy_tensor_leases(&work.scope,sources,arena).await?;
                    store.charge_tensor_leases(&staged)?;
                    let physical=TensorLease::prepare_remote_source(&staged)?;
                    (physical,staged)
                }else{(TensorLease::prepare_remote_source(sources)?,Vec::new())};
                physical.verify_before_export().await?;
                // Copy/read futures have joined their physical completion before
                // exposing any remote address. Cancellation cannot skip this IO.
                work.scope.check()?;retained.extend(sources.iter().cloned());
                let fence=super::tensor_remote::TensorRemoteFence::new(physical,retained);
                work.events.set(native_fence::NativeFence::tensor_remote(work.scope.clone(),fence))
                    .map_err(|_|DataFlowError::Stale("remote tensor fence already installed".into()))?;
                return Err(DataFlowError::Capacity("remote tensor source waiting for original consumer fence".into()));
            }
        }
        if let Target::RemoteCopy {store,connection,..}=&work.target {
            if work.events.get().is_none() {
                work.scope.check()?;connection.retry.lock().0=None;
                if connection.reserved.lock().is_none() {
                    let leases=connection.arena.reserve_remote_batch(&connection.specs,&connection.sizes)?;
                    store.charge_tensor_leases(&leases)?;
                    *connection.reserved.lock()=Some(leases);
                    // A new phase must not inherit the pre-reservation capacity
                    // snapshot when a remote Busy needs a deadline wake instead.
                    connection.retry.lock().0=Some(Instant::now());
                    return Err(DataFlowError::Capacity("remote storage reserved".into()));
                }
                let (descriptor,channel)=match crate::service::remote::connect(connection.address,&connection.request,Duration::from_secs(30)).await {
                    Err(error@DataFlowError::RemoteBusy(_))=> {
                        // Drop local staging/target reservation before backing off so
                        // bidirectional A<->B remote tmp transfers cannot deadlock on
                        // mutual staging saturation.
                        drop(connection.reserved.lock().take());
                        let now=Instant::now();
                        let total_deadline={
                            let mut dl=connection.deadline.lock();
                            *dl.get_or_insert_with(|| now + crate::global_param::limits::PEER_REMOTE_READ_TIMEOUT)
                        };
                        if now >= total_deadline {
                            return Err(DataFlowError::Exhausted(format!("remote tensor source busy until connect deadline: {error}")));
                        }
                        let mut retry=connection.retry.lock();let delay=10u64.saturating_mul(1u64<<retry.1.min(7)).min(1000);
                        let next_at=(now+Duration::from_millis(delay)).min(total_deadline);
                        retry.0=Some(next_at);retry.1=retry.1.saturating_add(1);return Err(error);
                    },result=>result?};
                let leases=connection.reserved.lock().take().unwrap();
                let batch=connection.arena.prepare_remote_batch(leases,descriptor,channel).map_err(|e|DataFlowError::Transfer(format!("admitted remote receiver preparation: {e}")))?;
                let io=Arc::new(TensorFence {io:Mutex::new(Some(Io::Remote(batch)))});
                let events=native_fence::NativeFence::tensor(work.scope.clone(),io.clone());
                work.io.set(io).map_err(|_|DataFlowError::Stale("remote IO already installed".into()))?;
                work.events.set(events).map_err(|_|DataFlowError::Stale("remote fence already installed".into()))?;
                return Err(DataFlowError::Capacity("waiting for actual remote completion".into()));
            }
        }
        if let Target::Tmp {store,specs,bytes:None,participants,..}=&work.target {
            if work.events.get().is_none() {
                work.scope.check()?;
                let mut batch=store.prepare_tensor_batch(&work.scope,work.arena.as_ref().unwrap(),specs)?;
                batch.declare_participants(*participants)?;
                let io=Arc::new(TensorFence {io:Mutex::new(Some(Io::Tmp(batch)))});
                let events=native_fence::NativeFence::tensor(work.scope.clone(),io.clone());
                work.io.set(io).map_err(|_|DataFlowError::Stale("tensor IO already installed".into()))?;
                work.events.set(events).map_err(|_|DataFlowError::Stale("tensor fence already installed".into()))?;
                {let mut state=shared.state.lock();let job=state.jobs.get_mut(&id).unwrap();
                    job.allocation_blocked.clear();job.allocation_growth=false;}
                return Err(DataFlowError::Capacity("waiting for actual tensor producer completion".into()));
            }
        }
        if let Some(events)=work.events.get() {if !work.fence_taken.load(Ordering::Acquire) {events.take()?;work.fence_taken.store(true,Ordering::Release);}}
        work.scope.check()?;
        let gate=|| {work.scope.check()?;if shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {Ok(())} else {Err(DataFlowError::Cancelled)}};
        match &work.target {
            Target::RemoteSource {..}=>{gate()?;Ok(receipt(&[],vec![]))},
            Target::RemoteCopy {store,names,staged,..}=> {
                let tensors={
                    let mut io=work.io.get().unwrap().io.lock();let Some(Io::Remote(batch))=io.as_mut() else {return Err(DataFlowError::Stale("remote tensor read consumed".into()));};
                    if *staged {batch.leases().to_vec()}else{let ready=batch.take_ready()?;io.take();ready}
                };
                let tensors=if *staged {
                    let copied=store.copy_tensor_leases(&work.scope,&tensors,work.arena.as_ref().unwrap()).await?;
                    work.io.get().unwrap().io.lock().take();copied
                }else{tensors};gate()?;
                let leases=store.publish_tensors(&work.scope,work.operation,names.iter().zip(&tensors).map(|(name,tensor)|NamedTensor {name:name.clone(),tensor:tensor.clone()}).collect())?;
                Ok(receipt(&tensors,leases.into_iter().map(|l|l.binding).collect()))
            },
            Target::Copy {store,sources,names,alias}=> {
                let tensors=if *alias {sources.clone()}else{store.copy_tensor_leases(&work.scope,sources,work.arena.as_ref().unwrap()).await?};gate()?;
                let leases=store.publish_tensors(&work.scope,work.operation,names.iter().zip(&tensors).map(|(name,tensor)|NamedTensor {name:name.clone(),tensor:tensor.clone()}).collect())?;
                Ok(receipt(&tensors,leases.into_iter().map(|l|l.binding).collect()))
            },
            Target::Mutation {store,mutation,targets}=> {
                gate()?;let mut result=receipt(&[],vec![]);
                match mutation {
                    TmpTensorMutation::Share {targets:items,moving}=> {
                        result.bindings=store.transfer_tensors(&work.scope,work.operation,&targets.iter().zip(items).map(|(scope,t)|(scope.clone(),t.names.clone())).collect::<Vec<_>>(),*moving)?;
                    },
                    TmpTensorMutation::Query {items}=> {result.cache_hits=store.query_tensor_cache(&work.scope,items.clone())?;},
                    TmpTensorMutation::QueryAny {items}=> {result.cache_hits=store.query_tensor_cache_any(&work.scope,items.clone())?;},
                    TmpTensorMutation::Cache {items}=> {store.publish_tensor_cache(&work.scope,items.clone())?;}}
                Ok(result)
            },
            Target::Reader(receipt)=> {gate()?;work.io.get().unwrap().io.lock().take();Ok(receipt.clone())},
            Target::Tmp {store,names,specs,bytes,..}=> {
                let tensors=if let Some(bytes)=bytes {store.write_tensor_batch(&work.scope,work.arena.as_ref().unwrap(),specs,bytes).await?} else {
                    let mut io=work.io.get().unwrap().io.lock();let Some(Io::Tmp(batch))=io.as_mut() else {return Err(DataFlowError::Stale("tensor producer consumed".into()));};
                    let tensors=batch.take_ready()?;io.take();tensors
                };
                gate()?;
                let leases=store.publish_tensors(&work.scope,work.operation,names.iter().zip(&tensors).map(|(name,tensor)|NamedTensor {name:name.clone(),tensor:tensor.clone()}).collect())?;
                Ok(receipt(&tensors,leases.into_iter().map(|l|l.binding).collect()))
            }
            Target::Weight {store,plan}=> {
                let lease=if let Some(bytes)=&plan.bytes {
                    store.write_tensor_with_gate(&plan.key,plan.ticket,work.arena.as_ref().unwrap(),bytes.clone(),gate).await?
                } else {
                    gate()?;let mut io=work.io.get().unwrap().io.lock();
                    let Some(Io::Weight(writer))=io.as_mut() else {return Err(DataFlowError::Stale("weight producer consumed".into()));};
                    let lease=store.finish_tensor_device(writer)?;io.take();lease
                };
                Ok(receipt(std::slice::from_ref(lease.tensor()),vec![]))
            }
        }
    }).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("tensor resource worker unwound".into())));
    if matches!(&result,Err(DataFlowError::Capacity(_))) && work.events.get().is_none() {
        let deadlock_target = match &work.target {
            Target::Tmp {store,..} => work.arena.as_ref().map(|arena| (store, arena)),
            Target::Copy {store,alias:false,..} => work.arena.as_ref().map(|arena| (store, arena)),
            Target::RemoteCopy {store,connection,..} if connection.reserved.lock().is_none() => Some((store, &connection.arena)),
            _ => None};
        if let Some((store, arena))=deadlock_target {
            let location=arena.location();
            if let Some(ticket)=shared.events.ticket(location) {
                let (scopes,grants,minimum_needed,family_scopes,family_grants)={
                    let mut state=shared.state.lock();let current=state.jobs.get_mut(&id).unwrap();
                    current.allocation_scope=Some(work.scope.clone());
                    current.allocation_blocked=vec![(location.clone(),ticket.clone())];
                    let mut scopes:Vec<Arc<RequestScope>>=Vec::new();let mut minimum_needed=pending.bytes;
                    for job in state.jobs.values().filter(|job|!job.cancelled() && !job.progress().terminal()
                        && job.progress()!=Progress::Quarantined && job.allocation_blocked.iter().any(|(pool,t)|pool==location && t.unchanged())) {
                        minimum_needed=minimum_needed.min(job.pending.as_ref().map(|p|p.bytes).unwrap_or(job.reserved_bytes()));
                        if let Some(scope)=&job.allocation_scope {if !scopes.iter().any(|s|Arc::ptr_eq(s,scope)) {scopes.push(scope.clone());}}
                    }
                    let grants=state.jobs.values().filter_map(|job|job.pending.as_ref()).filter_map(|pending|match &pending.plan {
                        WorkPlan::Tensor(other) if matches!(&other.target,Target::Tmp {..})
                            && scopes.iter().any(|scope|Arc::ptr_eq(scope,&other.scope))
                            && other.arena.as_ref().is_some_and(|a|a.location()==location)=>other.io.get().cloned(),
                        _=>None}).collect::<Vec<_>>();
                    let family=requests::family_scopes(&state,&work.scope);
                    let family_grants=state.jobs.values().filter_map(|job|job.pending.as_ref()).filter_map(|pending|match &pending.plan {
                        WorkPlan::Tensor(other) if matches!(&other.target,Target::Tmp {..})
                            && family.as_ref().is_some_and(|scopes|scopes.iter().any(|scope|Arc::ptr_eq(scope,&other.scope)))
                            && other.arena.as_ref().is_some_and(|a|a.location()==location)=>other.io.get().cloned(),
                        _=>None}).collect::<Vec<_>>();
                    (scopes,grants,minimum_needed,family,family_grants)
                };
                // No scheduler lock crosses owner or native-grant locks.
                // Reject only if even the smallest blocked demand cannot fit
                // after all progressing outsiders have released their bytes.
                let family_blocked=family_scopes.map(|scopes|retained_tmp_bytes(store,&scopes,family_grants,arena)
                    .and_then(|held|Ok(held.saturating_add(pending.bytes)>arena.capacity_bytes()?))).transpose();
                match family_blocked {
                    Ok(Some(true)) if ticket.unchanged()=>result=Err(DataFlowError::Exhausted(
                        "request family retains more temporary pool storage than its pending allocation can fit; release family outputs before retrying".into())),
                    Err(error)=>result=Err(error),_=>{}}
                let blocked=retained_tmp_bytes(store,&scopes,grants,arena)
                    .and_then(|held|Ok(held.saturating_add(minimum_needed)>arena.capacity_bytes()?));
                match blocked {
                    Ok(true) if ticket.unchanged() && matches!(&result,Err(DataFlowError::Capacity(_)))=>result=Err(DataFlowError::Exhausted("temporary requests holding this pool cannot finish their pending allocations; drain this request before retrying".into())),
                    Err(error)=>result=Err(error),_=>{}}
            }
        }
    }
    let (event,outcome)=match result {
        Ok(_) if work.is_remote_source()=>(Event::CommitConfirmed,Some(Outcome::NativeRead)),
        Ok(receipt)=>(Event::CommitConfirmed,Some(Outcome::TensorReady(receipt))),
        Err(DataFlowError::Capacity(_)|DataFlowError::RemoteBusy(_))=>(Event::CapacityUnavailable,None),
        Err(DataFlowError::DeviceCapacity(ticket))=> {pending.waiting_for=Some(vec![ticket]);(Event::CapacityUnavailable,None)},
        Err(error)=>(if matches!(error,DataFlowError::Quarantined(_)){Event::CompletionUnknown}else{Event::AbortConfirmed},Some(Outcome::from_error(error)))};
    vec![(id,pending,event,outcome)]
}
