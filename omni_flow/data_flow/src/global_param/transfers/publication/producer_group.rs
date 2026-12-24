//! A declared producer roster uses one ordinary request-owned scheduler job.
//! Existing dependency edges establish completion; retained original result
//! cells preserve proofs if the caller acknowledges a completed predecessor.
use super::*;
use crate::{lifecycle::RequestScope,global_param::request_refs::StagedRankPages};

/// Logical publication size, independent of the 256-operation seal wire frame.
pub use crate::global_param::limits::DEFAULT_TABLE_LIMIT as MAX_PUBLICATION_BATCH_PRODUCERS;

/// Immutable declaration retained by the original producer jobs. The cached
/// receipt contains no page leases and survives retirement of the group job.
pub(super) struct PublicationBatchBinding {
    pub operation:u64,pub allocation_operation:u64,pub producers:Vec<u64>,
    pub job:std::sync::OnceLock<u64>,pub terminal:std::sync::OnceLock<TransferStatus>,
}
type ProducerResult=Arc<std::sync::OnceLock<Arc<StagedRankPages>>>;
pub(super) struct GroupWork {
    pub scope:Arc<RequestScope>,pub allocation_operation:u64,pub binding:Arc<PublicationBatchBinding>,
    producers:Vec<(u64,ProducerResult)>,
}
pub struct NativeProducerGroup {
    scope:Arc<RequestScope>,pub(crate) allocation_operation:u64,
    pub(super) binding:Arc<PublicationBatchBinding>,
    pub(crate) producers:Vec<(u64,Arc<StagedRankPages>)>,
}
impl NativeProducerGroup {
    pub fn producers(&self)->Result<&[(u64,Arc<StagedRankPages>)]> {self.scope.check()?;Ok(&self.producers)}
}
impl PhysicalTransfers {
    pub fn collect_native_producers(&self,owner:OwnerToken,request:u64,operation:u64,
        allocation_operation:u64,mut producers:Vec<u64>)->Result<Vec<OperationReport>> {
        if allocation_operation==0 || operation==0 || producers.is_empty() || producers.len()>MAX_PUBLICATION_BATCH_PRODUCERS
            || producers.iter().any(|id|*id==0 || *id==operation) {
            return Err(DataFlowError::Invalid("producer group identity/bounds".into()));
        }
        producers.sort_unstable();
        if producers.windows(2).any(|pair|pair[0]==pair[1]) {return Err(DataFlowError::Invalid("duplicate producer group member".into()));}
        let declaration=producers.clone();
        // No separate group registry: original operation digest, scope, quota,
        // cancellation and retirement are those of submit_request_work.
        let submitted=self.submit_request_work_with_scope(owner,request,"native_producer_group",Vec::new(),false,vec![(operation,(allocation_operation,producers))],|mut items,existing_scope| {
            let (_, (allocation_operation,operations))=items.pop().unwrap();
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let scope=match existing_scope {
                Some(scope)=>{scope.check()?;scope},
                None=>self.existing_request_scope_locked(&state,owner,request)?,
            };
            let mut producers=Vec::with_capacity(operations.len());
            for operation in &operations {
                let id=requests::operation_job(&state,owner,request,*operation)?;
                let job=&state.jobs[&id];
                if job.allocation_parent!=Some(allocation_operation) {
                    return Err(DataFlowError::Stale("producer group allocation differs".into()));
                }
                producers.push((*operation,job.producer_dependency()?));
            }
            drop(state);
            let binding=Arc::new(PublicationBatchBinding {operation,allocation_operation,producers:operations.clone(),
                job:std::sync::OnceLock::new(),terminal:std::sync::OnceLock::new()});
            Ok(vec![Pending {plan:WorkPlan::ProducerGroup(GroupWork {scope,allocation_operation,producers,binding}),
                bytes:0,waiting_for:None,after:operations,frontier:vec![]}])
        });
        // Another identical declaration may win between preparation and final
        // admission. Consult only the original members, never create a second job.
        if submitted.is_err() {
            if let Some(replay)=self.replay_native_producer_group(owner,request,operation,allocation_operation,&declaration)? {return Ok(replay);}
        }
        submitted
    }
    fn replay_native_producer_group(&self,owner:OwnerToken,request:u64,operation:u64,allocation:u64,producers:&[u64])->Result<Option<Vec<OperationReport>>> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let _scope=self.existing_request_scope_locked(&state,owner,request)?;
        if let Ok(id)=requests::operation_job(&state,owner,request,operation) {
            let job=&state.jobs[&id];
            let binding=job.publication_group.as_ref().ok_or_else(||DataFlowError::Invalid("publication batch operation already belongs to other work".into()))?;
            if binding.allocation_operation!=allocation || binding.producers!=producers {
                return Err(DataFlowError::Invalid("publication batch replay declaration differs".into()));
            }
            return Ok(Some(vec![OperationReport {operation,status:job.status()}]));
        }
        let mut binding:Option<Arc<PublicationBatchBinding>>=None;
        let mut missing=false;
        for operation in producers {
            let id=requests::operation_job(&state,owner,request,*operation)?;
            let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            if job.allocation_parent!=Some(allocation) {return Err(DataFlowError::Stale("producer group allocation differs".into()));}
            match &job.publication_batch {
                None=>missing=true,
                Some(found)=>{
                    let matches=match &binding {
                        Some(original)=>Arc::ptr_eq(original,found),
                        None=>found.allocation_operation==allocation && found.producers==producers,
                    };
                    if !matches {return Err(DataFlowError::Invalid("producer already belongs to a different publication batch".into()));}
                    if binding.is_none() {binding=Some(found.clone());}
                },
            }
        }
        let Some(binding)=binding else {return Ok(None)};
        if missing {return Err(DataFlowError::Invalid("incomplete original publication batch binding".into()));}
        let status=if let Some(job)=binding.job.get().and_then(|id|state.jobs.get(id)) {job.status()} else {
            binding.terminal.get().cloned().ok_or_else(||DataFlowError::Stale("original publication batch has no terminal receipt".into()))?
        };
        Ok(Some(vec![OperationReport {operation:binding.operation,status}]))
    }
    pub fn borrow_native_producer_group(&self,owner:OwnerToken,request:u64,operation:u64)->Result<Arc<NativeProducerGroup>> {
        let scope=self.existing_request_scope(owner,request)?;scope.check()?;
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,operation)?;
        let job=&state.jobs[&id];if job.cancelled() {return Err(DataFlowError::Cancelled);}
        let result=job.producer_group()?;
        if !Arc::ptr_eq(&scope,&result.scope) {return Err(DataFlowError::Stale("producer group request differs".into()));}
        Ok(result)
    }
}
// A roster only collects original completed proofs. Continue its existing
// job from the last member's completion; no IO, page lock or new executor.
// Admission, cancellation, replay and retirement still use the original job.
pub(super) fn take_ready(shared:&Shared,ids:&[u64])->Vec<(u64,Pending)> {
    let mut state=shared.state.lock();let mut ready=Vec::new();
    for &id in ids {
        if !state.queue.contains(&id) {continue;}
        let Some(job)=state.jobs.get(&id) else {continue;};
        let Some(pending)=job.pending.as_ref() else {continue;};
        if !matches!(pending.plan,WorkPlan::ProducerGroup(_)) || pending.bytes!=0
            || !pending.frontier.is_empty() || pending.waiting_for.is_some()
            || job.deadline.is_some_and(|deadline|deadline<=Instant::now()) {continue;}
        // Consume only terminal successes from the original dependency stack.
        // Each dependency is popped once: rescanning every member after each
        // completion would make a large roster quadratic. Original result
        // cells retain proofs even when an ACK retires a consumed member.
        while let Some(prior)=state.jobs[&id].pending.as_ref().unwrap().after.last().copied() {
            if !state.jobs.get(&prior).is_some_and(|job|job.progress()==Progress::Committed) {break;}
            state.jobs.get_mut(&id).unwrap().pending.as_mut().unwrap().after.pop();
        }
        if !state.jobs[&id].pending.as_ref().unwrap().after.is_empty() {continue;}
        let job=state.jobs.get_mut(&id).unwrap();job.launch();
        let pending=job.pending.take().unwrap();state.queue.remove(&id);state.begin_execution(id);
        ready.push((id,pending));
    }
    ready
}

pub(super) fn run(shared:&Shared,wave:Vec<(u64,Pending)>)->worker::Finished {
    wave.into_iter().map(|(id,pending)| {
        let WorkPlan::ProducerGroup(work)=&pending.plan else {unreachable!()};
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let began=trace.then(crate::util::monotonic_ns);
        let result=(|| {
            work.scope.check()?;
            let producers=work.producers.iter().map(|(operation,result)| {
                let rows=result.get().ok_or_else(||DataFlowError::Stale("producer dependency has no committed page proof".into()))?;
                if !Arc::ptr_eq(&rows.scope,&work.scope) || rows.allocation_operation!=work.allocation_operation {
                    return Err(DataFlowError::Stale("producer group proof scope/allocation differs".into()));
                }
                Ok((*operation,rows.clone()))
            }).collect::<Result<Vec<_>>>()?;
            if !shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {return Err(DataFlowError::Cancelled);}
            Ok(Arc::new(NativeProducerGroup {scope:work.scope.clone(),allocation_operation:work.allocation_operation,producers,binding:work.binding.clone()}))
        })();
        let (event,outcome)=match result {
            Ok(group)=>(Event::CommitConfirmed,Some(Outcome::NativeProducerGroup(group))),
            Err(error)=>(Event::AbortConfirmed,Some(Outcome::from_error(error))),
        };
        if let Some(began)=began {
            let ended=crate::util::monotonic_ns();
            eprintln!("[ttft.v2.producer.group] request={} job={} children={} begin_mono={} end_mono={} work_ms={:.6}",work.scope.request(),id,work.producers.len(),began,ended,(ended-began) as f64/1e6);
        }
        (id,pending,event,outcome)
    }).collect()
}
