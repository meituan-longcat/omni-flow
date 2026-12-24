//! Typed sources are resolved against immutable MM bindings. Only the existing
//! authenticated remote listener exports native addresses, never client DTOs.
use super::*;
use crate::{memory::{Location,RemoteDescriptor,RemoteSource,ProducerOutcome},
    tmp_param::{TmpParams,TmpBinding,TensorSpec,TensorLease},weight_share::{WeightShare,TensorWeightKey}};
use std::{net::TcpStream,task::Poll};

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorAllocationDescriptor {pub location:Location,pub slot:u32,pub generation:u64,pub bytes:usize}
impl TensorAllocationDescriptor {
    pub fn matches(&self,allocation:&Allocation)->bool {self.location==allocation.location && self.slot==allocation.slot && self.generation==allocation.generation && self.bytes==allocation.bytes}
}
fn is_false(value:&bool)->bool {!*value}
#[derive(Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(tag="resource",rename_all="snake_case",deny_unknown_fields)]
pub enum RemoteTensorSelector {
    Tmp {
        owner:OwnerToken,
        request:u64,
        name:String,
        binding:TmpBinding,
        spec:TensorSpec,
        allocation:TensorAllocationDescriptor,
        #[serde(default,skip_serializing_if="is_false")] compact:bool,
        /// Optional contiguous sub-slice inside `spec` for multi-segment RDMA
        /// transfer straight into per-GPU sharded tmp pools.
        #[serde(default,skip_serializing_if="Option::is_none")] slice:Option<TensorSpec>,
    },
    Weight {key:TensorWeightKey,spec:TensorSpec,allocation:TensorAllocationDescriptor},
}
impl RemoteTensorSelector {
    pub fn allocation(&self)->&TensorAllocationDescriptor {match self {Self::Tmp {allocation,..}|Self::Weight {allocation,..}=>allocation}}
    pub fn spec(&self)->&TensorSpec {match self {Self::Tmp {spec,..}|Self::Weight {spec,..}=>spec}}
    pub fn effective_spec(&self)->&TensorSpec {match self {Self::Tmp {slice:Some(sub),..}=>sub,_=>self.spec()}}
    pub fn is_compact(&self)->bool {match self {Self::Tmp {compact,..}=>*compact,Self::Weight {..}=>false}}
    pub fn is_subslice(&self)->bool {matches!(self,Self::Tmp {slice:Some(_),..})}
    pub fn transfer_spec(&self)->TensorSpec {
        if self.is_compact() || self.is_subslice() {
            let spec=self.effective_spec();
            TensorSpec::contiguous(spec.dtype,spec.shape.clone())
        } else {self.spec().clone()}
    }
    pub fn transfer_bytes(&self)->Result<usize> {
        if self.is_compact() || self.is_subslice() {
            Ok(self.effective_spec().byte_len()?.max(1))
        } else {Ok(self.allocation().bytes)}
    }
}
pub(super) struct TensorRemoteFence {source:Option<RemoteSource>,tensors:Option<Vec<Arc<TensorLease>>>,exported:bool,outcome:Option<ProducerOutcome>}
impl TensorRemoteFence {
    pub(super) fn new(source:RemoteSource,tensors:Vec<Arc<TensorLease>>)->Self {
        Self {source:Some(source),tensors:Some(tensors),exported:false,outcome:None}
    }
    pub fn export(&mut self,channel:TcpStream)->Result<RemoteDescriptor> {
        if self.exported || self.outcome.is_some() {return Err(DataFlowError::Stale("tensor remote source already consumed".into()));}
        let descriptor=self.source.as_mut().unwrap().export(channel)?;self.exported=true;Ok(descriptor)
    }
    pub fn poll(&mut self,cancelled:bool)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cancelled,cx))}
    pub(crate) fn poll_with(&mut self,cancelled:bool,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        if let Some(outcome)=&self.outcome {return Poll::Ready(outcome.clone());}
        let outcome=if cancelled && !self.exported {Poll::Ready(ProducerOutcome::Cancelled)}else{self.source.as_mut().unwrap().poll_with(cx)};
        if let Poll::Ready(outcome)=&outcome {self.outcome=Some(outcome.clone());}outcome
    }
    pub fn finish(&mut self)->Result<()> {
        if !matches!(self.outcome,Some(ProducerOutcome::Complete|ProducerOutcome::Cancelled)) {return Err(DataFlowError::Quarantined("remote tensor source lacks real completion".into()));}
        self.source.take();self.tensors.take();Ok(())
    }
}
impl Drop for TensorRemoteFence {
    fn drop(&mut self) {drop(self.source.take());if self.exported && !matches!(self.outcome,Some(ProducerOutcome::Complete)) {
        if let Some(tensors)=self.tensors.take() {std::mem::forget(tensors);}
    }}
}
impl PhysicalTransfers {
    pub fn resolve_tensor_sources(&self,selectors:&[RemoteTensorSelector],tmp:&TmpParams,weights:&WeightShare)->Result<Vec<Arc<TensorLease>>> {
        if selectors.is_empty() || selectors.len()>256 {return Err(DataFlowError::Invalid("remote tensor source batch".into()));}
        selectors.iter().map(|selector| {
            let tensor=match selector {
                RemoteTensorSelector::Tmp {owner,request,name,binding,..}=> {
                    let scope=self.request_scopes(&[(*owner,*request)])?.remove(0);let lease=tmp.acquire_tensor(&scope,name)?;
                    if &lease.binding!=binding {return Err(DataFlowError::Stale("remote tensor source binding changed".into()));}lease.tensor()?.clone()
                },
                RemoteTensorSelector::Weight {key,spec,..}=>weights.acquire_tensor(key,spec)?.tensor().clone(),
            };
            if !selector.allocation().matches(tensor.allocation()) || selector.spec()!=tensor.spec() {return Err(DataFlowError::Stale("remote tensor source layout/allocation changed".into()));}
            if tensor.is_completed_subview()!=selector.is_compact() {return Err(DataFlowError::Stale("remote tensor source compaction mode mismatch".into()));}
            if let RemoteTensorSelector::Tmp {slice:Some(sub_spec),..}=selector {
                if !sub_spec.is_contiguous()? {
                    return Err(DataFlowError::Invalid("remote tensor subslice must be contiguous".into()));
                }
                return tensor.view(sub_spec.clone());
            }
            Ok(tensor)
        }).collect()
    }
    pub fn submit_remote_tensor_source(&self,owner:OwnerToken,request:u64,operation:u64,selectors:Vec<RemoteTensorSelector>,tmp:Arc<TmpParams>,weights:Arc<WeightShare>,staging:Option<crate::tmp_param::TensorArena>)->Result<Vec<OperationReport>> {
        self.submit_remote_tensor_source_route(owner,request,operation,selectors,tmp,weights,staging,false)
    }
    fn submit_remote_tensor_source_route(&self,owner:OwnerToken,request:u64,operation:u64,selectors:Vec<RemoteTensorSelector>,tmp:Arc<TmpParams>,weights:Arc<WeightShare>,staging:Option<crate::tmp_param::TensorArena>,allow_device:bool)->Result<Vec<OperationReport>> {
        self.submit_request_work(owner,request,"remote_tensor_source",vec![(operation,selectors)],|mut items| {
            let selectors=items.pop().unwrap().1;let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let tensors=self.resolve_tensor_sources(&selectors,&tmp,&weights)?;
            let mut bytes=tensors.iter().try_fold(0usize,|n,t|n.checked_add(t.reserved_bytes())).ok_or_else(||DataFlowError::Exhausted("remote tensor source budget".into()))?;
            let staging=if tensors.iter().any(|t|t.is_completed_subview() || t.is_subrange_view()) || self.shared.store.remote_needs_staging(tensors.iter().map(|t|&t.allocation().location),allow_device)? {
                let arena=staging.ok_or_else(||DataFlowError::Invalid("remote non-Host tensor requires registered Tmp Host staging pool".into()))?;
                bytes=bytes.checked_add(arena.copy_reservation_bytes(&tensors)?).ok_or_else(||DataFlowError::Exhausted("remote tensor source staging budget".into()))?;
                Some(arena)
            }else{None};
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("remote tensor source budget".into()));}
            // Admission retains the original sources and charges the full
            // staging budget; actual IO runs in this original TensorWork.
            Ok(vec![Pending {plan:WorkPlan::Tensor(super::tensor_resources::TensorWork::remote_source(scope,operation,tmp,tensors,staging)),bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    pub async fn serve_tensor_source(&self,selectors:Vec<RemoteTensorSelector>,tmp:Arc<TmpParams>,weights:Arc<WeightShare>,channel:TcpStream,staging:Option<crate::tmp_param::TensorArena>)->Result<RemoteDescriptor> {
        self.serve_tensor_source_route(selectors,tmp,weights,channel,staging,false).await
    }
    pub async fn serve_tensor_source_route(&self,selectors:Vec<RemoteTensorSelector>,tmp:Arc<TmpParams>,weights:Arc<WeightShare>,channel:TcpStream,staging:Option<crate::tmp_param::TensorArena>,allow_device:bool)->Result<RemoteDescriptor> {
        let owner=self.open_owner()?;
        struct CloseOwner<'a>(&'a PhysicalTransfers,OwnerToken);
        impl Drop for CloseOwner<'_> {fn drop(&mut self) {let _=self.0.close_owner(self.1);}}
        // Observer cancellation revokes the existing owner; its original
        // scheduler jobs retain staging/fences until their physical drain.
        let _owner=CloseOwner(self,owner);
        self.submit_remote_tensor_source_route(owner,1,1,selectors,tmp,weights,staging,allow_device)?;
        self.wait_remote_source(owner,1,1,Duration::from_secs(4)).await?;
        self.export_remote_source(owner,1,1,channel)
    }
}
