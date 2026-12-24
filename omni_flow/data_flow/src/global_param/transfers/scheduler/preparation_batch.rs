//! Cancellation of one original atomic preparation, without revoking its request.
use super::*;
use crate::global_param::request_refs::GlobalRequestRefs;

pub(crate) struct PreparationBatch {
    pub scope:Arc<crate::lifecycle::RequestScope>,
    pub parent:Option<Arc<PreparationBatch>>,
    pub coordinator_identity:Option<Arc<str>>,
    pub created_context:Option<PublicationContextRef>,
    pub receipt:u64,
    pub operations:Vec<u64>,
    pub allocations:Vec<u64>,
    pub cleanup_operations:Vec<u64>,
}

impl PreparationBatch {
    fn depth_below(&self,root:&Arc<Self>)->Option<usize> {
        let mut current=self;let mut depth=0;
        loop {
            if std::ptr::eq(current,root.as_ref()) {return Some(depth);}
            current=current.parent.as_deref()?;depth+=1;
        }
    }
}

pub(super) fn closed(state:&State,binding:Binding,batch:&PreparationBatch)->bool {
    let Some(record)=state.owners.get(&binding.owner).and_then(|owner|owner.requests.get(&binding.request)) else {return true;};
    batch.cleanup_operations.iter().any(|operation|record.operations.get(operation)
        .is_none_or(|entry|state.jobs[&entry.job].preparation_admission_closed()))
}
fn cleanup_live(state:&State,binding:Binding,batch:&PreparationBatch)->bool {
    state.owners.get(&binding.owner).and_then(|owner|owner.requests.get(&binding.request)).is_some_and(|record|
        batch.cleanup_operations.iter().any(|operation|record.operations.get(operation)
            .is_some_and(|entry|!state.jobs[&entry.job].releasable())))
}
/// Preserve actual dependency provenance before ready edges are consumed.
/// The original Job owns these references; there is no new registration or
/// lifetime reducer. Source batches without cleanup add no retained state.
pub(in super::super) fn retain_borrows(state:&mut State,id:u64) {
    let job=&state.jobs[&id];let Some(binding)=job.binding else {return;};
    let Some(pending)=job.pending.as_ref() else {return;};
    if pending.after.is_empty() && pending.frontier.is_empty() {return;}
    let dependencies=pending.after.iter().copied().chain(frontiers::dependency_jobs(state,&pending.frontier));
    let mut borrows=Vec::new();
    for parent in dependencies.filter_map(|id|state.jobs.get(&id)) {
        for batch in parent.preparation_batch.iter().chain(parent.preparation_borrows.iter()) {
            if job.preparation_batch.as_ref().is_some_and(|own|Arc::ptr_eq(own,batch))
                || batch.cleanup_operations.is_empty() || !cleanup_live(state,binding,batch)
                || job.preparation_borrows.iter().chain(borrows.iter()).any(|prior|Arc::ptr_eq(prior,batch)) {continue;}
            borrows.push(batch.clone());
        }
    }
    // At most one reference per original admitted cleanup batch, bounded by
    // the existing request operation quota. Physical Job retirement drops it.
    if !borrows.is_empty() {state.jobs.get_mut(&id).unwrap().preparation_borrows.extend(borrows);}
}
pub(super) fn has_active_external_borrow(state:&State,binding:Binding,batch:&PreparationBatch,jobs:&HashSet<u64>)->bool {
    state.owners.get(&binding.owner).and_then(|owner|owner.requests.get(&binding.request)).is_some_and(|record|
        record.operations.values().any(|entry|!jobs.contains(&entry.job) && !state.jobs[&entry.job].releasable()
            && state.jobs[&entry.job].preparation_borrows.iter().any(|borrow|std::ptr::eq(borrow.as_ref(),batch))))
}
pub(super) fn validate_external_borrows(state:&State,binding:Binding,batch:&PreparationBatch,jobs:&HashSet<u64>)->Result<()> {
    let Some(record)=state.owners.get(&binding.owner).and_then(|owner|owner.requests.get(&binding.request)) else {return Ok(());};
    let mut pending=false;
    for entry in record.operations.values() {
        let job=&state.jobs[&entry.job];
        if jobs.contains(&entry.job) || !job.preparation_borrows.iter().any(|borrow|std::ptr::eq(borrow.as_ref(),batch)) {continue;}
        if job.progress()==Progress::Quarantined {
            return Err(DataFlowError::Quarantined("preparation external consumer completion unknown".into()));
        }
        pending |= !job.releasable();
    }
    if pending {return Err(DataFlowError::Busy("preparation external consumer still physically active".into()));}
    Ok(())
}

fn retire_id(retired:&mut BTreeMap<u64,(u64,bool)>,operation:u64) {
    let (mut start,mut end)=(operation,operation);
    if let Some((&a,&(b,false)))=retired.range(..operation).next_back() {
        if b.checked_add(1)==Some(operation) {start=a;retired.remove(&a);}
    }
    if let Some((&a,&(b,false)))=retired.range(operation..).next() {
        if end.checked_add(1)==Some(a) {end=b;retired.remove(&a);}
    }
    retired.insert(start,(end,false));
}

fn validate_external_dependencies(state:&State,jobs:&HashSet<u64>)->Result<()> {
    if state.jobs.iter().any(|(id,job)|!jobs.contains(id) && job.pending.as_ref().is_some_and(|pending|
        pending.after.iter().any(|parent|jobs.contains(parent))
        || frontiers::dependency_jobs(state,&pending.frontier).iter().any(|parent|jobs.contains(parent)))) {
        return Err(DataFlowError::Busy("preparation dependent still observing original jobs".into()));
    }
    Ok(())
}

impl PhysicalTransfers {
    /// Check the immutable coordinator declaration under the SAME original
    /// admission lock that closes accepted stages or tombstones missing R.
    pub(crate) async fn cancel_preparation_identity_and_wait(&self,owner:OwnerToken,request:u64,receipt:u64,
        identity:&str,refs:&GlobalRequestRefs)->Result<PreparationCancellation> {
        self.cancel_preparation_declared_and_wait(owner,request,receipt,Some(identity),refs).await
    }
    pub async fn cancel_resource_preparation_and_wait(&self,owner:OwnerToken,request:u64,receipt:u64,
        refs:&GlobalRequestRefs)->Result<()> {
        self.cancel_preparation_declared_and_wait(owner,request,receipt,None,refs).await.map(|_|())
    }
    async fn cancel_preparation_declared_and_wait(&self,owner:OwnerToken,request:u64,receipt:u64,
        identity:Option<&str>,refs:&GlobalRequestRefs)->Result<PreparationCancellation> {
        if request==0 || receipt==0 {return Err(DataFlowError::Invalid("preparation cancellation identity".into()));}
        if !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("preparation cancellation store".into()));}
        let batches={
            let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
            if retired_request(&state,owner,request) {return Ok(PreparationCancellation::Drained);}
let record=state.owners[&owner.id].requests.get(&request);
let original=record.and_then(|record|record.operations.values().find_map(|entry|
    state.jobs[&entry.job].preparation_batch.as_ref().filter(|batch|batch.receipt==receipt).cloned()));
let batch=if let Some(batch)=original {
    if identity.is_some_and(|identity|batch.coordinator_identity.as_deref()!=Some(identity)) {
        return Ok(PreparationCancellation::DeclarationConflict);
    }
    batch
} else {

    if retired_native_operation(&state,owner,request,receipt) {return Ok(PreparationCancellation::Drained);}
    if record.is_some_and(|record|record.operations.contains_key(&receipt)) {
        return Err(DataFlowError::Invalid("operation is not a preparation receipt".into()));
    }
    // No original batch was admitted. Request cancellation already closes
    // all future admission under this same lock, so no additional tombstone
    // is needed. Existing batches above must still join their physical IO.
    if record.is_some_and(|record|record.cancelled) {
        return Ok(PreparationCancellation::Drained);
    }
    // Negative admission is an exact original ID tombstone, not ACK.
    self.check_submission(&state,owner,request,&[(receipt,[0;32])])?;
    let scope=state.owners.get_mut(&owner.id).unwrap();
    if !scope.requests.contains_key(&request) {
        scope.requests.insert(request,Request::default());scope.unreleased+=1;state.requests+=1;
    }
    retire_id(&mut state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap().retired_native,receipt);
    return Ok(PreparationCancellation::Drained);
};
            // Membership comes from the original request ledger and immutable
            // parent capabilities, including accepted stages whose after edges
            // have already been consumed. No coordinator-side success list.
            let record=&state.owners[&owner.id].requests[&request];
            let mut batches=vec![(0,batch.clone())];
            for entry in record.operations.values() {
                let Some(candidate)=&state.jobs[&entry.job].preparation_batch else {continue};
                if batches.iter().any(|(_,prior)|Arc::ptr_eq(prior,candidate)) {continue;}
                if let Some(depth)=candidate.depth_below(&batch) {batches.push((depth,candidate.clone()));}
            }
            batches.sort_by_key(|(depth,_)|std::cmp::Reverse(*depth));
            let batches=batches.into_iter().map(|(_,batch)|batch).collect::<Vec<_>>();
            let ids=batches.iter().flat_map(|batch|batch.operations.iter()).filter_map(|operation|
                state.owners[&owner.id].requests[&request].operations.get(operation).map(|entry|entry.job)).collect::<Vec<_>>();
            for batch in &batches {
                if let Some(reference)=batch.created_context {publication_context::close_preparation_context_locked(&mut state,reference)?;}
            }
            for id in &ids {
                if let Some(events)=state.jobs[id].pending.as_ref().and_then(|pending|pending.plan.native_events()) {events.reject();}
            }
            for id in &ids {state.jobs.get_mut(id).unwrap().close_preparation_admission();}
            let pending=cancel_jobs(&mut state,&ids);
            drop(state);pending.dispose(&self.shared);self.shared.events.notify();batches
        };
        loop {
            let observed=self.shared.events.observe();
            // Unknown retains its original owner, but does not excuse skipping
            // a sibling's known physical fence. Queued cleanup is intentionally
            // excluded: it cannot run until its unknown borrow is resolved.
            let (unknown,known_pending)={
                let state=self.shared.state.lock();let mut unknown=false;let mut known_pending=false;
                if let Some(record)=state.owners.get(&owner.id).and_then(|owner|owner.requests.get(&request)) {
                    for entry in record.operations.values() {
                        let job=&state.jobs[&entry.job];
                        let member=job.preparation_batch.as_ref().is_some_and(|owned|batches.iter().any(|batch|Arc::ptr_eq(batch,owned)))
                            || job.preparation_borrows.iter().any(|borrow|batches.iter().any(|batch|Arc::ptr_eq(batch,borrow)));
                        if !member {continue;}
                        if job.progress()==Progress::Quarantined {unknown=true;}
                        else if !job.releasable() && (!job.cleanup || job.pending.is_none()) {known_pending=true;}
                    }
                }
                (unknown,known_pending)
            };
            if unknown {
                if known_pending {self.shared.events.wait_changed_async(observed).await;continue;}
                return Err(DataFlowError::Quarantined("preparation stage completion unknown; known consumers drained".into()));
            }
            let result=batches.iter().try_for_each(|batch|self.finish_cancelled_preparation(owner,request,batch,refs));
            match result {
                Ok(())=>return Ok(PreparationCancellation::Drained),
                Err(DataFlowError::Busy(_))=>self.shared.events.wait_changed_async(observed).await,
                Err(error)=>return Err(error),
            }
        }
    }

    fn finish_cancelled_preparation(&self,owner:OwnerToken,request:u64,batch:&PreparationBatch,
        refs:&GlobalRequestRefs)->Result<()> {
        let mut releasing=Disposals::default();
        let scope={
            let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
            if retired_request(&state,owner,request) {return Ok(());}
            let record=&state.owners[&owner.id].requests[&request];
            let batch_jobs=batch.operations.iter().filter_map(|operation|record.operations.get(operation).map(|entry|entry.job)).collect::<HashSet<_>>();
            validate_external_borrows(&state,Binding {owner:owner.id,request},batch,&batch_jobs)?;
            for operation in &batch.operations {
                if let Some(entry)=record.operations.get(operation) {
                    let job=&state.jobs[&entry.job];
                    if job.progress()==Progress::Quarantined {return Err(DataFlowError::Quarantined("preparation sibling completion unknown".into()));}
                    if !job.releasable() {return Err(DataFlowError::Busy("preparation siblings still physically active".into()));}
                }
            }
let jobs=batch.operations.iter().filter_map(|operation|record.operations.get(operation).map(|entry|entry.job)).collect::<HashSet<_>>();
if jobs.is_empty() {return Ok(());}
validate_external_dependencies(&state,&jobs)?;
validate_external_borrows(&state,Binding {owner:owner.id,request},batch,&jobs)?;
if let Some(reference)=batch.created_context {publication_context::validate_preparation_context_retirement_locked(&state,reference,&jobs)?;}
let scope=record.scope.clone();
releasing.hold(&mut state,Some(Binding {owner:owner.id,request}));
scope

        };
        let result=(|| {
        if let Some(scope)=scope {
            for allocation in &batch.allocations {
                refs.release_cancelled_preparation_allocation(&scope,*allocation)?;
                refs.forget_retired_allocation(&scope,*allocation)?;
            }
        } else if !batch.allocations.is_empty() {
            return Err(DataFlowError::Stale("preparation allocation scope".into()));
        }
        let garbage={
            let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
            if retired_request(&state,owner,request) {return Ok(());}
            let record=&state.owners[&owner.id].requests[&request];
            let jobs=batch.operations.iter().filter_map(|operation|record.operations.get(operation).map(|entry|entry.job)).collect::<HashSet<_>>();
            for id in &jobs {
                if !state.jobs[id].releasable() || state.jobs[id].progress()==Progress::Quarantined {
                    return Err(DataFlowError::Busy("preparation cancellation changed while releasing".into()));
                }
            }
            if jobs.is_empty() {return Ok(());}
            validate_external_dependencies(&state,&jobs)?;
validate_external_borrows(&state,Binding {owner:owner.id,request},batch,&jobs)?;
            let evidence=publication_context::prepare_retired_evidence(&state,&jobs)?;
            if let Some(reference)=batch.created_context {publication_context::validate_preparation_context_retirement_locked(&state,reference,&jobs)?;}
            publication_context::commit_retired_evidence(&mut state,evidence);
            if let Some(reference)=batch.created_context {publication_context::retire_preparation_context_locked(&mut state,reference,&jobs)?;}
            let mut garbage=Disposals::default();
            let record=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap();
            for operation in &batch.operations {
                if let Some(entry)=record.operations.remove(operation) {garbage.entry(entry);
                    record.serving_borrows.remove(operation);retire_id(&mut record.retired_native,*operation);
                }
            }
            for id in jobs {let job=state.remove_job(id).unwrap();garbage.job(&mut state,job);}
            garbage
        };
        self.shared.events.batch_notifications(||garbage.dispose(&self.shared));self.shared.events.notify();Ok(())
        })();
        releasing.dispose(&self.shared);result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancelled_id_compaction_preserves_private_receipts_and_holes() {
        let mut retired=BTreeMap::from([(3,(3,true))]);
        for operation in [1,2,6,5] {retire_id(&mut retired,operation);}
        assert_eq!(retired,BTreeMap::from([(1,(2,false)),(3,(3,true)),(5,(6,false))]));
        retire_id(&mut retired,4);
        assert_eq!(retired,BTreeMap::from([(1,(2,false)),(3,(3,true)),(4,(6,false))]));
    }
}
