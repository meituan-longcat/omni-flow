//! Receive into an existing request writer, under the original job reducer and
//! native materializer. Wire descriptors never manufacture target allocations.
use super::*;
use crate::global_param::{metadata::redis::PublishedReplica,
    request_refs::{GlobalRequestRefs,RankComponent}};
use crate::lifecycle::RequestScope;

/// A copy-only capability held by the original writer, not a second lease.
/// Never expose this value in logs: secret possession authorizes the delegate.
#[derive(Clone,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct RequestCopyGrant {
    pub owner:OwnerToken,pub request:u64,pub allocation_operation:u64,pub writer_operation:u64,
    pub master_endpoint:String,pub master_epoch:u64,pub secret:[u8;32],
}

impl RequestCopyGrant {
    pub(super) fn check(&self,grant:&Self)->Result<()> {
        let difference=self.secret.iter().zip(grant.secret).fold(0u8,|diff,(a,b)|diff|(*a^b));
        if difference!=0 || self.master_endpoint!=grant.master_endpoint || self.master_epoch!=grant.master_epoch
            || self.owner!=grant.owner || self.request!=grant.request
            || self.allocation_operation!=grant.allocation_operation || self.writer_operation!=grant.writer_operation {
            return Err(DataFlowError::Invalid("copy capability differs from original writer".into()));
        }
        Ok(())
    }
}

#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LandingCopy {
    pub page:PageIdentity,
    pub sources:Vec<PublishedReplica>,
    pub participant:RankComponent,
    pub branch:u64,
    pub index:usize,
    pub byte_offset:usize,
    pub byte_length:usize,
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LandingPlan {
    pub allocation_operation:u64,
    pub writer_operation:u64,
    pub copies:Vec<LandingCopy>,
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LandingSlot {pub participant:RankComponent,pub branch:u64,pub index:usize,
    #[serde(default,skip_serializing_if="landing_is_false")]pub readonly:bool}
fn landing_is_false(value:&bool)->bool {!*value}
#[derive(Clone,Debug,PartialEq,Eq,PartialOrd,Ord,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenSourceIndex {pub source:usize,pub range:usize}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenLandingTarget {
    pub slot:LandingSlot,pub sources:Vec<FrozenSourceIndex>,pub layout:crate::core::layout::LayoutSpec,
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenLandingPlan {
    pub allocation_operation:u64,pub writer_operation:u64,
    pub sources:Vec<crate::service::remote::FrozenRemoteSelector>,pub targets:Vec<FrozenLandingTarget>,
}
pub(super) struct LandingWork {
    pub allocation_operation:u64,
    pub events:std::sync::OnceLock<Arc<native_fence::NativeFence>>,
    scope:Arc<RequestScope>,
    _writer:Arc<producer::ProducerWork>,
    prepared:Mutex<Option<PreparedMaterialization>>,
}
impl PhysicalTransfers {
    /// Resolve copy destinations from the original allocation, never wire pool names.
    pub fn request_copy_pools(&self,owner:OwnerToken,request:u64,allocation_operation:u64,
        writer_operation:u64,refs:Arc<GlobalRequestRefs>)->Result<Vec<String>> {
        if !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("copy pool projection store".into()));}
        let writer=self.landing_writer(owner,request,allocation_operation,writer_operation,&[])?;
        writer.scope.check()?;
        let group=refs.borrow_allocation_group(&writer.scope,allocation_operation)?;
        let branches=group.branches()?;
        let mut pools=BTreeSet::new();
        for selection in writer.request_coverage.as_ref().unwrap() {
            let allocation=&branches.iter().find(|(branch,_)|*branch==selection.branch)
                .ok_or_else(||DataFlowError::Invalid("copy writer branch absent".into()))?.1;
            pools.insert(allocation.target()?.location.pool.clone());
        }
        if pools.is_empty() {return Err(DataFlowError::Invalid("empty copy writer coverage".into()));}
        Ok(pools.into_iter().collect())
    }
    pub fn authorize_request_copy(&self,owner:OwnerToken,request:u64,allocation_operation:u64,
        writer_operation:u64,master_endpoint:String,master_epoch:u64)->Result<RequestCopyGrant> {
        if master_endpoint.is_empty() || master_endpoint.len()>512 || master_epoch==0 {
            return Err(DataFlowError::Invalid("copy delegate endpoint/epoch".into()));
        }
        let writer=self.landing_writer(owner,request,allocation_operation,writer_operation,&[])?;
        writer.scope.check()?;
        let mut secret=[0u8;32];
        // Kernel entropy only; no Python bridge, worker, file or extra executor.
        let count=unsafe {libc::getrandom(secret.as_mut_ptr().cast(),secret.len(),0)};
        if count!=secret.len() as isize {return Err(DataFlowError::Invalid("copy grant entropy unavailable".into()));}
        let grant=writer.copy_delegate.get_or_init(||Arc::new(RequestCopyGrant {owner,request,allocation_operation,
            writer_operation,master_endpoint:master_endpoint.clone(),master_epoch,secret}));
        if grant.master_endpoint!=master_endpoint || grant.master_epoch!=master_epoch {
            return Err(DataFlowError::Invalid("original writer copy delegate cannot change".into()));
        }
        writer.scope.check()?;
        Ok(grant.as_ref().clone())
    }
    pub fn validate_request_copy_grant(&self,grant:&RequestCopyGrant)->Result<()> {
        let writer=self.landing_writer(grant.owner,grant.request,grant.allocation_operation,grant.writer_operation,&[])?;
        writer.scope.check()?;
        let expected=writer.copy_delegate.get().ok_or_else(||DataFlowError::Invalid("writer has no copy delegate".into()))?;
        expected.check(grant)?;
        Ok(())
    }
    fn landing_writer(&self,owner:OwnerToken,request:u64,allocation_operation:u64,writer_operation:u64,slots:&[LandingSlot])->Result<Arc<producer::ProducerWork>> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,writer_operation)?;let job=&state.jobs[&id];
        if job.cancelled() {return Err(DataFlowError::Cancelled);}
        let Some(WorkPlan::Producer(writer))=job.pending.as_ref().map(|pending|&pending.plan) else {
            return Err(DataFlowError::Stale("landing requires live request writer".into()));
        };
        let coverage=writer.request_coverage.as_ref().ok_or_else(||DataFlowError::Invalid("landing requires request writer authority".into()))?;
        if writer.allocation_operation!=allocation_operation || slots.iter().any(|slot|
            !coverage.iter().any(|held|held.participant==slot.participant && held.branch==slot.branch && (slot.readonly || held.indices.contains(&slot.index)))) {
            return Err(DataFlowError::Invalid("landing exceeds original writer authority".into()));
        }
        Ok(writer.clone())
    }
    /// Read-only registered-component projection from the same live writer
    /// authority used by submission. Wire pool/slot values are never inputs.
    pub fn describe_request_landing_targets(&self,owner:OwnerToken,request:u64,allocation_operation:u64,writer_operation:u64,
        slots:&[LandingSlot],refs:Arc<GlobalRequestRefs>)->Result<Vec<crate::service::remote::FrozenRangeDescriptor>> {
        if slots.is_empty() || slots.len()>65536 || !refs.uses_store(&self.shared.store) {
            return Err(DataFlowError::Invalid("landing projection coverage/store".into()));
        }
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        let _writer=self.landing_writer(owner,request,allocation_operation,writer_operation,slots)?;
        let group=refs.borrow_allocation_group(&scope,allocation_operation)?;
        let branches=group.branches()?;let mut seen=HashSet::new();let mut rows=Vec::with_capacity(slots.len());
        for slot in slots {
            if !seen.insert((slot.branch,slot.index,slot.readonly)) {return Err(DataFlowError::Invalid("overlapping landing projection".into()));}
            let allocation=&branches.iter().find(|(branch,_)|*branch==slot.branch)
                .ok_or_else(||DataFlowError::Invalid("landing projection branch".into()))?.1;
            if slot.readonly {
                let selection=crate::global_param::request_refs::RankSelection {participant:slot.participant,branch:slot.branch,indices:vec![slot.index]};
                let retained=group.retain_read_ranges(&[selection])?;
                rows.push(crate::service::remote::FrozenRangeDescriptor::from(retained.row(0).unwrap()));continue;
            }
            let physical=allocation.allocations()?.get(slot.index)
                .ok_or_else(||DataFlowError::Invalid("landing projection private index".into()))?;
            rows.push(crate::service::remote::FrozenRangeDescriptor::from(crate::global_param::request_refs::CompletedRequestRange {
                participant:slot.participant,branch:slot.branch,index:slot.index,immutable_identity:None,canonical_position:allocation.canonical_write_position(slot.index)?,replica:allocation.target()?,allocation:physical}));
        }
        scope.check()?;Ok(rows)
    }
    pub fn submit_frozen_request_landing(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:FrozenLandingPlan,refs:Arc<GlobalRequestRefs>,materializer:Arc<dyn SequenceMaterializer>)->Result<Vec<OperationReport>> {
        if operation==0 || plan.allocation_operation==0 || plan.writer_operation==0 || plan.sources.is_empty() || plan.targets.is_empty()
            || plan.sources.len()>256 || plan.targets.len()>65536 || !refs.uses_store(&self.shared.store) {
            return Err(DataFlowError::Invalid("frozen landing identity/coverage".into()));
        }
        self.submit_request_work(owner,request,"frozen_request_landing_v1",vec![(operation,plan)],|mut items| {
            let plan=items.pop().unwrap().1;let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let mut edges=0usize;
            for target in &plan.targets {
                if target.sources.is_empty() || target.sources.len()>256 {
                    return Err(DataFlowError::Invalid("frozen target source coverage".into()));
                }
                let mut seen=BTreeSet::new();
                for index in &target.sources {
                    if !seen.insert(index) || plan.sources.get(index.source).and_then(|source|source.ranges.get(index.range)).is_none() {
                        return Err(DataFlowError::Invalid("frozen target source index".into()));
                    }
                    edges+=1;
                    if edges>65536 {return Err(DataFlowError::Invalid("frozen landing edge bound".into()));}
                }
            }
            let slots=plan.targets.iter().map(|target|target.slot.clone()).collect::<Vec<_>>();
            let writer=self.landing_writer(owner,request,plan.allocation_operation,plan.writer_operation,&slots)?;
            let group=refs.borrow_allocation_group(&scope,plan.allocation_operation)?;
            let targets=group.prepare_mixed_landing_targets(&scope,slots.iter().map(|slot|(slot.branch,slot.index,slot.readonly)))?;
            let prepared=materializer.clone().prepare_frozen(scope.clone(),plan.sources,plan.targets,targets)?;
            let bytes=prepared.bytes();
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("frozen landing byte budget".into()));}
            Ok(vec![Pending {plan:WorkPlan::Landing(LandingWork {allocation_operation:plan.allocation_operation,events:std::sync::OnceLock::new(),scope,
                _writer:writer,prepared:Mutex::new(Some(prepared))}),
                bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
    pub fn submit_request_landing(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:LandingPlan,refs:Arc<GlobalRequestRefs>,materializer:Arc<dyn SequenceMaterializer>)->Result<Vec<OperationReport>> {
        if operation==0 || plan.allocation_operation==0 || plan.writer_operation==0
            || plan.copies.is_empty() || plan.copies.len()>65536 || !refs.uses_store(&self.shared.store) {
            return Err(DataFlowError::Invalid("request landing identity/coverage".into()));
        }
        self.submit_request_work(owner,request,"request_landing_v1",vec![(operation,plan)],|mut items| {
            let plan=items.pop().unwrap().1;
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let slots=plan.copies.iter().map(|copy|LandingSlot {participant:copy.participant,branch:copy.branch,index:copy.index,readonly:false}).collect::<Vec<_>>();
            let writer=self.landing_writer(owner,request,plan.allocation_operation,plan.writer_operation,&slots)?;
            let group=refs.borrow_allocation_group(&scope,plan.allocation_operation)?;
            let selected=plan.copies.iter().map(|copy|(copy.page.clone(),copy.branch,copy.index)).collect::<Vec<_>>();
            let targets=group.prepare_landing_targets(&scope,&selected)?;
            let mut pages=Vec::with_capacity(plan.copies.len());
            for (copy,(_,target,allocation)) in plan.copies.into_iter().zip(targets.targets()?) {
                if copy.byte_offset!=0 || copy.byte_length!=allocation.bytes || copy.sources.is_empty() {
                    return Err(DataFlowError::Invalid("landing requires exact full granted page extent".into()));
                }
                pages.push(SequencePageTarget {page:copy.page,sources:copy.sources,target:target.clone(),valid_bytes:None});
            }
            let bytes=materializer.estimate(&pages)?;
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("request landing byte budget".into()));}
            let io_scope=scope.clone();
            let prepared=PreparedMaterialization::new(bytes,Box::pin(async move {
                materializer.begin_into(io_scope,pages,targets).await
            }));
            Ok(vec![Pending {plan:WorkPlan::Landing(LandingWork {allocation_operation:plan.allocation_operation,events:std::sync::OnceLock::new(),scope,
                _writer:writer,prepared:Mutex::new(Some(prepared))}),
                bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
}
/// Borrow both sides from their original request authorities. This is physical
/// copy only: publication remains with the original writer and its real fence.
#[cfg(test)]
struct WriterMasterCopy {
    scope:Arc<RequestScope>,store:Arc<ReplicaStore>,_writer:Arc<producer::ProducerWork>,
    resources:Mutex<Option<(crate::global_param::request_refs::CompletedRangeRead,
        crate::global_param::request_refs::RequestLandingTargets)>>,
    dispatcher:Arc<dyn MasterCopyDispatch>,identity:Value,bytes:usize,
}
#[cfg(test)]
impl NativeRequestOperation for WriterMasterCopy {
    fn scope(&self)->&Arc<RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(self.identity.clone())}
    fn active_bytes(&self)->usize {self.bytes}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async move {
            let (mut source,mut target)=self.resources.lock().take()
                .ok_or_else(||DataFlowError::Stale("writer copy already executed".into()))?;
            self.scope.check()?;source.validate_read()?;target.check_scope(&self.scope)?;
            let mut allocations=Vec::with_capacity(source.rows().len()*2);let mut routes=Vec::new();
            for (source,(_,target)) in source.rows().zip(target.physical_targets()) {
                let index=allocations.len();allocations.push((source.allocation.clone(),crate::core::memory::Access::Read));
                allocations.push((target.clone(),crate::core::memory::Access::Write));routes.push((index,index+1));
            }
            let lease=self.store.prepare_master_copy(&allocations)?;
            source.arm()?;
            if let Err(error)=target.arm() {source.fenced();return Err(error);}
            let completion=unsafe {lease.dispatch(&routes,|batch|self.dispatcher.dispatch(batch))}.await;
            if !matches!(completion,crate::memory::Completion::Unknown(_)) {source.fenced();target.fenced();}
            super::native_operation::copy_receipt(completion,routes.len())
        })
    }
}
#[cfg(test)]
impl PhysicalTransfers {
    /// Exact whole-range copy. Layout redistribution and cross-MM source grants
    /// must be resolved separately; arbitrary physical allocations are not input.
    /// # Safety
    /// Dispatcher must authenticate member tasks and preserve actual physical
    /// completion, including failed submits/timeouts, as for submit_master_copy.
    pub(crate) unsafe fn submit_writer_master_copy(&self,owner:OwnerToken,request:u64,operation:u64,
        allocation_operation:u64,writer_operation:u64,
        sources:Arc<crate::global_param::request_refs::CompletedRequestRanges>,indices:Vec<usize>,
        slots:Vec<LandingSlot>,refs:Arc<GlobalRequestRefs>,dispatcher:Arc<dyn MasterCopyDispatch>)->Result<Vec<OperationReport>> {
        if slots.is_empty() || slots.len()>128 || slots.len()!=indices.len() || slots.iter().any(|slot|slot.readonly)
            || !refs.uses_store(&self.shared.store) {
            return Err(DataFlowError::Invalid("writer master copy coverage/store".into()));
        }
        let source_rows=indices.iter().map(|i|sources.row(*i)
            .ok_or_else(||DataFlowError::Invalid("writer copy source index".into()))).collect::<Result<Vec<_>>>()?;
        let identity=json!({"allocation":allocation_operation,"writer":writer_operation,"sources":source_rows,
            "slots":slots,"dispatcher":dispatcher.identity()?});
        self.submit_request_work(owner,request,"writer_master_copy",vec![(operation,identity.clone())],move |_| {
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let writer=self.landing_writer(owner,request,allocation_operation,writer_operation,&slots)?;
            let source=sources.retain(&indices)?;
            if !source.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("writer copy source store differs".into()));}
            let group=refs.borrow_allocation_group(&scope,allocation_operation)?;
            let target=group.prepare_private_landing_targets(&scope,&slots.iter().map(|slot|(slot.branch,slot.index)).collect::<Vec<_>>())?;
            let branches=group.branches()?;let mut bytes=0usize;
            for ((source,(key,allocation)),slot) in source.rows().zip(target.physical_targets()).zip(&slots) {
                let branch=&branches.iter().find(|(id,_)|*id==slot.branch).unwrap().1;
                if source.replica.layout!=key.layout || source.allocation.bytes!=allocation.bytes
                    || source.canonical_position!=branch.canonical_write_position(slot.index)? {
                    return Err(DataFlowError::Invalid("writer copy requires equal layout, extent and sequence position".into()));
                }
                bytes=bytes.checked_add(allocation.bytes).and_then(|n|n.checked_add(source.allocation.bytes))
                    .ok_or_else(||DataFlowError::Invalid("writer copy byte overflow".into()))?;
            }
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Invalid("writer copy exceeds byte budget".into()));}
            let work=Arc::new(WriterMasterCopy {scope,store:self.shared.store.clone(),_writer:writer,
                resources:Mutex::new(Some((source,target))),dispatcher,identity,bytes});
            Ok(vec![Pending {plan:WorkPlan::NativeOperation(Arc::new(super::native_operation::NativeOperationWork {operation:work})),
                bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
}

impl LandingWork {
    pub(super) fn copy_grant(&self)->Option<Arc<RequestCopyGrant>> {self._writer.copy_delegate.get().cloned()}

    async fn advance(&self)->Result<bool> {
        if let Some(events)=self.events.get() {
            return events.advance_sequence().await;
        }
        self.scope.check()?;
        let prepared=self.prepared.lock().take().ok_or_else(||DataFlowError::Stale("landing already submitted".into()))?;
        let io=prepared.start().await?;
        let io=sequence_materializer::SequenceFence::new(io);
        self.events.set(native_fence::NativeFence::sequence(self.scope.clone(),io))
            .map_err(|_|DataFlowError::Stale("landing IO submitted twice".into()))?;
        Ok(false)
    }
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,pending)=wave.pop().unwrap();let WorkPlan::Landing(work)=&pending.plan else {unreachable!()};
    let result=omni_native_runtime::task::catch_unwind(work.advance()).await
        .unwrap_or_else(|_|Err(DataFlowError::Quarantined("request landing unwound".into())));
    let (event,outcome)=match result {
        Ok(false)=>(Event::CapacityUnavailable,None),
        Ok(true)=>if shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {
            (Event::CommitConfirmed,Some(Outcome::NativeRead))
        } else {(Event::AbortConfirmed,None)},
        // The target capability is consumed exactly once. Failed submission
        // cannot silently replay IO, even for a capacity error.
        Err(error)=>(if matches!(error,DataFlowError::Quarantined(_)) {Event::CompletionUnknown} else {Event::AbortConfirmed},
            Some(Outcome::from_error(error))),
    };
    vec![(id,pending,event,outcome)]
}
