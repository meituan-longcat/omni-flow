//! Native schema adapters run inside the canonical request scheduler. They do
//! not own queues, cancellation state, or a separate resource lifetime.
use super::*;
use crate::lifecycle::RequestScope;
use std::{future::Future,pin::Pin};

/// Immutable scheduling purpose, independent of schema or caller identity.
/// Admission includes its bounded result projection: owning allocated slots is
/// not useful until the caller can observe them. This grants no capacity and
/// does not bypass dependency, cancellation, byte-budget or FIFO checks.
#[derive(Clone,Copy,PartialEq,Eq)]
pub(crate) enum NativeOperationPriority { Demand, ResourceAdmission }
impl NativeOperationPriority {
    pub(super) fn rank(self)->u8 {match self {Self::Demand=>4,Self::ResourceAdmission=>5}}
}

/// Internal Rust-only ABI. The operation must await its actual IO, including
/// failure cleanup. It may not detach work or invoke Python business callbacks.
pub(crate) trait NativeRequestOperation:Send+Sync {
    fn scope(&self)->&Arc<RequestScope>;
    fn identity(&self)->Result<Value>;
    fn shared_identity(&self)->Result<requests::SharedIdentityValue> {
        Ok(requests::SharedIdentityValue::Owned(self.identity()?))
    }
    /// Only the bounded completion of resource admission uses ResourceAdmission;
    /// ordinary schema IO, publication and computation retain demand priority.
    fn priority(&self)->NativeOperationPriority {NativeOperationPriority::Demand}
    fn active_bytes(&self)->usize {0}
    /// Pure CPU resolution after original dependencies commit. It may read
    /// immutable owned receipts but must not perform IO, reserve resources,
    /// submit work or wait. Returning a successor requeues this SAME Job with
    /// its exact byte cost through the original capacity admission reducer.
    /// The returned operation must itself be ready to execute (default None).
    fn prepare_execution(&self)->Result<Option<Arc<dyn NativeRequestOperation>>> {Ok(None)}
    fn dependencies(&self)->Vec<u64> {vec![]}
    /// Exact original allocations whose writer admission closes atomically with this job.
    fn closing_allocations(&self)->Vec<u64> {vec![]}
    /// Only idempotent local release before new IO may park on a capacity ticket.
    fn allocation_release_retry(&self)->bool {false}
    /// Existing future producer loans, checked atomically without minting or consuming them.
    fn existing_serving_dependencies(&self)->Vec<(u64,ServingBorrow)> {vec![]}
    /// Original same-request operation whose explicit retirement also consumes
    /// this auxiliary receipt. This is independent of execution dependencies.
    fn retirement_owner(&self)->Option<u64> {None}
    /// Original preparation receipt whose owned native coordinator admits this
    /// stage. Implementations must include it in their immutable identity.
    /// This borrows the original batch; it never grants resource authority.
    fn preparation_parent(&self)->Option<u64> {None}
    fn preparation_identity(&self)->Option<Arc<str>> {None}
    fn publication_context_admission(&self)->Option<PublicationContextAdmission> {None}
    fn execute(&self)->Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>>;
    fn execute_receipt(&self)->Pin<Box<dyn Future<Output=Result<NativeReceipt>>+Send+'_>> {
        Box::pin(async move { Ok(NativeReceipt::from_value(self.execute().await?)) })
    }
}
/// An original-DAG source reference, not a second receipt or readiness flag.
/// It can name a source in the same pending atomic batch; admission resolves
/// its operation edge before any execution can read the result.
#[derive(Clone)]
pub(crate) struct NativePrefixSource {
    shared:std::sync::Weak<Shared>,scope:Arc<RequestScope>,operation:u64,page_size:usize,selection:Option<(Option<usize>,Option<usize>,crate::global_param::resource_prepare::PrefixConstraints)>}
impl NativePrefixSource {
    pub(crate) fn scope(&self)->&Arc<RequestScope> {&self.scope}
    pub(crate) fn operation(&self)->u64 {self.operation}
    pub(crate) fn identity(&self)->Value {json!({"operation":self.operation,"page_size":self.page_size,"selection":self.selection})}
    pub(crate) fn with_selection(mut self,total:Option<usize>,kv_end:Option<usize>,constraints:crate::global_param::resource_prepare::PrefixConstraints)->Self {
        self.selection=Some((total,kv_end,constraints));self
    }
    pub(crate) fn matched_rows(&self)->Result<usize> {

        self.scope.check()?;
        let shared=self.shared.upgrade().ok_or(DataFlowError::Stopping)?;
        let state=shared.state.lock();self.scope.check()?;
        let id=requests::operation_job(&state,self.scope.owner(),self.scope.request(),self.operation)?;
        let (available,source_total)=match state.jobs[&id].status() {
            TransferStatus::PrefixMatched {pages,cancel_requested:false}=>(pages.checked_mul(self.page_size)
                .ok_or_else(||DataFlowError::Invalid("checkpoint prefix row overflow".into()))?,None),
            TransferStatus::NativeOperation {receipt,cancel_requested:false} if receipt["kind"]=="empty_prefix"=>(0,None),
            _=>return Err(DataFlowError::Stale("checkpoint prefix dependency is not confirmed".into()))};
        if let Some((total,end,constraints))=&self.selection {
            let total=total.or(source_total).ok_or_else(||DataFlowError::Invalid("checkpoint source total absent".into()))?;
            constraints.select(total,end.map_or(available,|end|available.min(end)))
        }else{Ok(available)}

    }
}
impl PhysicalTransfers {
    pub(crate) fn native_prefix_source(&self,owner:OwnerToken,request:u64,operation:u64,page_size:usize)->Result<NativePrefixSource> {
        if operation==0 || page_size==0 {return Err(DataFlowError::Invalid("checkpoint prefix source geometry".into()));}
        Ok(NativePrefixSource {shared:Arc::downgrade(&self.shared),scope:self.existing_request_scope(owner,request)?,operation,page_size,selection:None})
    }
}
pub(super) struct NativeOperationWork {
    pub(super) operation:Arc<dyn NativeRequestOperation>}
impl PhysicalTransfers {
    pub(crate) fn native_replica_store(&self)->Arc<crate::global_param::replicas::ReplicaStore> {
        self.shared.store.clone()
    }

    pub(crate) fn native_producer_dependency(&self,owner:OwnerToken,request:u64,operation:u64)
        ->Result<Arc<std::sync::OnceLock<Arc<super::super::request_refs::StagedRankPages>>>> {
        let state=self.shared.state.lock();
        self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,operation)?;
        state.jobs[&id].producer_dependency()
    }

    /// Register IO and mandatory disposal atomically. Cleanup is selected by
    /// the existing request-family physical drain, even when admission is
    /// cancelled before the IO is launched. No native reader can lack cleanup.
    pub(crate) fn submit_native_request_operation(&self,owner:OwnerToken,request:u64,
        operation:u64,cleanup_operation:u64,work:Arc<dyn NativeRequestOperation>,
        cleanup:Arc<dyn RequestCleanup>)->Result<Vec<OperationReport>> {
        if operation==cleanup_operation {
            return Err(DataFlowError::Invalid("native operation and cleanup must be distinct".into()));
        }
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        if !Arc::ptr_eq(&scope,work.scope()) || !Arc::ptr_eq(&scope,cleanup.scope()) {
            return Err(DataFlowError::Stale("native operation request authority".into()));
        }
        let bytes=work.active_bytes();
        if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Invalid("native IO exceeds scheduler byte budget".into()));}
        let after=work.dependencies();
        if after.len()>256 || after.iter().copied().collect::<HashSet<_>>().len()!=after.len() {
            return Err(DataFlowError::Invalid("native operation dependency bound".into()));
        }
        let identity=json!({"work":work.identity()?,"cleanup":cleanup.identity()?,
            "operation":operation,"cleanup_operation":cleanup_operation,"after":after,"bytes":bytes});
        self.submit_request_work(owner,request,"native_schema_operation",
            vec![(operation,(false,identity.clone())),(cleanup_operation,(true,identity))],
            move |operations|Ok(operations.into_iter().map(|(_, (dispose,_))|Pending {
                plan:if dispose {WorkPlan::Cleanup(cleanup.clone())} else {
                    WorkPlan::NativeOperation(Arc::new(NativeOperationWork {operation:work.clone()}))
                },bytes:if dispose {0} else {bytes},waiting_for:None,after:if dispose {vec![]} else {after.clone()},frontier:vec![]}).collect()))
    }
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,mut pending)=wave.pop().unwrap();
    let WorkPlan::NativeOperation(work)=&pending.plan else {unreachable!()};
    // No IO has started. The zero-cost placeholder consumes a worker only for
    // local plan resolution; exact demand then waits in the canonical queue.
    let prepared=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        work.operation.scope().check()?;
        let Some(next)=work.operation.prepare_execution()? else {return Ok(None);};
        if !Arc::ptr_eq(work.operation.scope(),next.scope())
            || work.operation.priority()!=next.priority()
            || work.operation.dependencies()!=next.dependencies()
            || work.operation.retirement_owner()!=next.retirement_owner()
            || work.operation.preparation_parent()!=next.preparation_parent()
            || work.operation.preparation_identity()!=next.preparation_identity()
            || work.operation.closing_allocations()!=next.closing_allocations()
            || work.operation.allocation_release_retry()!=next.allocation_release_retry()
            || !next.existing_serving_dependencies().is_empty()
            || next.publication_context_admission().is_some() {
            return Err(DataFlowError::Invalid("native preparation changed original admission authority".into()));
        }
        let bytes=next.active_bytes();
        if bytes>shared.limits.max_active_bytes {
            return Err(DataFlowError::Invalid("prepared native IO exceeds scheduler byte budget".into()));
        }
        Ok(Some((next,bytes)))
    })).unwrap_or_else(|_|Err(DataFlowError::Invalid("native CPU preparation unwound before physical IO".into())));
    match prepared {
        Ok(Some((operation,bytes)))=> {
            pending.plan=WorkPlan::NativeOperation(Arc::new(NativeOperationWork {operation}));
            pending.bytes=bytes;pending.waiting_for=None;
            // Cancellation racing resolution is handled by the same original
            // complete_wave reducer before this plan can enter the queue.
            return vec![(id,pending,Event::CapacityUnavailable,None)];
        },
        Err(error)=>return vec![(id,pending,Event::AbortConfirmed,Some(Outcome::from_error(error)))],
        Ok(None)=>{}}
let retry=work.operation.allocation_release_retry();
// Idempotent local retirement can park before any new IO. Keep its
// original execution InFlight until the borrow ticket is satisfied;
// MetadataPending cannot transition back to capacity admission.
let admitted={let mut state=shared.state.lock();let job=state.jobs.get_mut(&id).unwrap();
    if retry {!job.cancelled()} else {job.admit_publication()}};
if !admitted {
        return vec![(id,pending,Event::AbortConfirmed,
            Some(Outcome::Cancelled))];
    }
    let result=omni_native_runtime::task::catch_unwind(work.operation.execute_receipt()).await
        .unwrap_or_else(|_|Err(DataFlowError::Quarantined("native schema operation unwound".into())));
    if work.operation.allocation_release_retry() {
        if let Err(DataFlowError::DeviceCapacity(ticket))=result {
            pending.waiting_for=Some(vec![ticket]);
            return vec![(id,pending,Event::CapacityUnavailable,None)];
        }
    }
if retry {
    let admitted=shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication();
    if !admitted && result.is_ok() {
    // Local release has already returned; cancellation cannot invent an
    // unfinished physical operation or publish a successful receipt.
    return vec![(id,pending,Event::AbortConfirmed,Some(Outcome::Cancelled))];
    }
}
let (event,outcome)=match result {
        Ok(receipt)=>(Event::CommitConfirmed,Outcome::NativeOperation(receipt)),
        Err(DataFlowError::Cancelled)=>(Event::AbortConfirmed,Outcome::Cancelled),
        Err(error @ (DataFlowError::OperationFailed(_) | DataFlowError::Invalid(_) | DataFlowError::Stale(_) | DataFlowError::NotFound(_)
            | DataFlowError::Busy(_) | DataFlowError::MissingReplica | DataFlowError::Exhausted(_)))=>
            (Event::AbortConfirmed,Outcome::from_error(error)),
        Err(error) if crate::global_param::replicas::is_definite_pre_execution_oom(&error)=>
            (Event::AbortConfirmed,Outcome::from_error(DataFlowError::Exhausted(error.to_string()))),
        Err(DataFlowError::Metadata(msg)) if msg.contains("provider heartbeat is not confirmed")=>
            (Event::AbortConfirmed,Outcome::from_error(DataFlowError::Metadata(msg))),
        // Unknown IO completion never permits the request to release pages.
        Err(error)=>(Event::CompletionUnknown,Outcome::from_error(error))};
    vec![(id,pending,event,Some(outcome))]
}

/// Physical-only native work owns everything until its execute Future returns;
/// unlike schema operations it leaves no published resource needing a separate
/// cleanup job. Replays, cancellation and unknown IO still use the same reducer.
impl PhysicalTransfers {
    pub(crate) fn submit_owned_native_io(&self,owner:OwnerToken,request:u64,operation:u64,
        work:Arc<dyn NativeRequestOperation>)->Result<Vec<OperationReport>> {
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        if !Arc::ptr_eq(&scope,work.scope()) {return Err(DataFlowError::Stale("native IO request authority".into()));}
        let after=work.dependencies();
        if after.len()>256 || after.iter().copied().collect::<HashSet<_>>().len()!=after.len() {
            return Err(DataFlowError::Invalid("native IO dependency bound".into()));
        }
        let bytes=work.active_bytes();
        if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Invalid("native IO exceeds scheduler byte budget".into()));}
        let identity=json!({"work":work.identity()?,"after":after,"bytes":bytes});
        self.submit_request_work(owner,request,"native_owned_io",vec![(operation,identity)],move |_| {
            Ok(vec![Pending {plan:WorkPlan::NativeOperation(Arc::new(NativeOperationWork {operation:work})),
                bytes,waiting_for:None,after,frontier:vec![]}])
        })
    }
}

/// Frozen native routing adapter. No slot ownership or independent task table.
/// Submission's unsafe contract requires authenticated member tasks and actual
/// physical completion; an RPC deadline or lost reply must return Unknown.
#[cfg(test)]
pub(crate) trait MasterCopyDispatch:Send+Sync {
    fn identity(&self)->Result<Value>;
    fn dispatch(&self,batch:crate::memory::CopyMemberBatch)->Pin<Box<dyn Future<Output=crate::memory::Completion>+Send+'_>>;
}
#[cfg(test)]
struct MasterCopyOperation {
    scope:Arc<RequestScope>,store:Arc<ReplicaStore>,
    allocations:Vec<(Allocation,crate::core::memory::Access)>,routes:Vec<(usize,usize)>,
    dispatcher:Arc<dyn MasterCopyDispatch>,identity:Value,after:Vec<u64>,bytes:usize,
    retention:Mutex<Option<crate::memory::AllocationRetention>>}
#[cfg(test)]
pub(super) fn copy_receipt(outcome:crate::memory::Completion,copied:usize)->Result<Value> {
    match outcome {
        crate::memory::Completion::Complete=>Ok(json!({"copied":copied})),
        crate::memory::Completion::FailedSafe(error)=>Err(DataFlowError::OperationFailed(error)),
        crate::memory::Completion::Unavailable(_)=>Err(DataFlowError::OperationFailed("copy execution capacity unavailable before IO".into())),
        crate::memory::Completion::Unknown(error)=>Err(DataFlowError::Quarantined(error))}
}
#[cfg(test)]
impl NativeRequestOperation for MasterCopyOperation {
    fn scope(&self)->&Arc<RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(self.identity.clone())}
    fn active_bytes(&self)->usize {self.bytes}
    fn dependencies(&self)->Vec<u64> {self.after.clone()}
    fn execute(&self)->Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async move {
            // Submission retains allocation identity without excluding IO.
            // Transfer that guard into this physical future; completion drops
            // it even while the original job keeps its replay receipt.
            let _retention=self.retention.lock().take()
                .ok_or_else(||DataFlowError::Stale("master copy already executed".into()))?;
            self.scope.check()?;
            // Pin only after original scheduler admission. Queueing, replay or
            // cancellation before execution never expose physical work.
            let lease=self.store.prepare_master_copy(&self.allocations)?;
            let outcome=unsafe {lease.dispatch(&self.routes,|batch|self.dispatcher.dispatch(batch))}.await;
            copy_receipt(outcome,self.routes.len())
        })
    }
}
#[cfg(test)]
impl PhysicalTransfers {
    /// Original master allocation capabilities, never wire-derived slot IDs.
    /// Original allocation retention is escrowed before enqueue; execution
    /// takes IO pins later. No caller-side lifetime promise substitutes for it.
    /// # Safety
    /// Dispatcher must authenticate each task against the original master and
    /// return a safe outcome only after physical completion. Timeout, lost reply
    /// or uncertain submit must be Unknown. It must not rely on observer lifetime.
    pub(crate) unsafe fn submit_master_copy(&self,owner:OwnerToken,request:u64,operation:u64,
        allocations:Vec<(Allocation,crate::core::memory::Access)>,
        routes:Vec<(usize,usize)>,after:Vec<u64>,dispatcher:Arc<dyn MasterCopyDispatch>)->Result<Vec<OperationReport>> {
        if allocations.is_empty() || allocations.len()>256 || routes.is_empty() || routes.len()>256 {
            return Err(DataFlowError::Invalid("master copy submission bounds".into()));
        }
        let bytes=allocations.iter().try_fold(0usize,|sum,(allocation,_)|sum.checked_add(allocation.bytes))
            .ok_or_else(||DataFlowError::Invalid("master copy byte count overflow".into()))?;
        let ranges=allocations.iter().map(|(allocation,access)|json!({"allocation":allocation,
            "access":match access {crate::core::memory::Access::Read=>"read",crate::core::memory::Access::Write=>"write"}})).collect::<Vec<_>>();
        let identity=json!({"kind":"master_copy","ranges":ranges,"routes":routes,"dispatcher":dispatcher.identity()?});
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Invalid("master copy exceeds scheduler byte budget".into()));}
        if after.len()>256 || after.iter().copied().collect::<HashSet<_>>().len()!=after.len() {
            return Err(DataFlowError::Invalid("master copy dependency bound".into()));
        }
        let envelope=json!({"work":identity,"after":after,"bytes":bytes});
        // The original replay check precedes retention. Completed copies may
        // already have freed their old allocations; replay must not touch them.
        let store=self.shared.store.clone();
        self.submit_request_work(owner,request,"native_owned_io",vec![(operation,envelope)],move |_| {
            let physical=allocations.iter().map(|(a,_)|a.clone()).collect::<Vec<_>>();
            let mut seen=HashSet::new();
            let mut indices=Vec::new();
            for (index,allocation) in physical.iter().enumerate() {
                if seen.insert((&allocation.location,allocation.slot_key()?)) {indices.push(index);}
            }
            let retention=store.retain_copy_allocations(&physical,&indices)?;
            let work=Arc::new(MasterCopyOperation {scope,store,allocations,routes,dispatcher,identity,
                after:after.clone(),bytes,retention:Mutex::new(Some(retention))});
            Ok(vec![Pending {plan:WorkPlan::NativeOperation(Arc::new(NativeOperationWork {operation:work})),
                bytes,waiting_for:None,after,frontier:vec![]}])
        })
    }
}

#[cfg(test)]
struct BackingCopyOperation {
    scope:Arc<RequestScope>,pools:Arc<crate::memory::MemoryPools>,
    ranges:Vec<crate::memory::CopyBackingRange>,routes:Vec<(usize,usize)>,bytes:usize}
#[cfg(test)]
impl NativeRequestOperation for BackingCopyOperation {
    fn scope(&self)->&Arc<RequestScope> {&self.scope}
    fn active_bytes(&self)->usize {self.bytes}
    fn identity(&self)->Result<Value> {
        let ranges=self.ranges.iter().map(|range|json!({"binding":range.binding,"location":range.location,
            "slot":range.slot,"bytes":range.bytes,"access":match range.access {
                crate::core::memory::Access::Read=>"read",crate::core::memory::Access::Write=>"write"}})).collect::<Vec<_>>();
        Ok(json!({"kind":"member_backing_copy","ranges":ranges,"routes":self.routes}))
    }
    fn execute(&self)->Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async move {
            self.scope.check()?;
            // submit_backing_copy's caller supplied the original master task
            // authorization; the member does not allocate/reconstruct SlotKeys.
            let copy=unsafe {self.pools.prepare_backing_copy(&self.ranges,&self.routes)}?;
            copy_receipt(copy.execute().await,self.routes.len())
        })
    }
}
#[cfg(test)]
impl PhysicalTransfers {
    /// Submit an already authorized member projection into its original request.
    /// # Safety
    /// The caller must authenticate the original master task and verify every
    /// exact range/access mode. Its master pins remain held until this member's
    /// physical report, including cancellation. Unknown completion is not drain.
    /// This Rust-only entry must not be exposed as an unauthenticated wire API.
    pub(crate) unsafe fn submit_backing_copy(&self,owner:OwnerToken,request:u64,operation:u64,
        pools:Arc<crate::memory::MemoryPools>,ranges:Vec<crate::memory::CopyBackingRange>,routes:Vec<(usize,usize)>)->Result<Vec<OperationReport>> {
        if ranges.is_empty() || ranges.len()>256 || routes.is_empty() || routes.len()>256 {
            return Err(DataFlowError::Invalid("member copy submission bounds".into()));
        }
        let bytes=ranges.iter().try_fold(0usize,|sum,range|sum.checked_add(range.bytes))
            .ok_or_else(||DataFlowError::Invalid("member copy byte count overflow".into()))?;
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        let work=Arc::new(BackingCopyOperation {scope,pools,ranges,routes,bytes});
        self.submit_owned_native_io(owner,request,operation,work)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize,Ordering};
    struct Controlled {
        scope:Arc<RequestScope>,started:Arc<omni_native_runtime::io::Notify>,resume:Arc<omni_native_runtime::io::Notify>,
        calls:AtomicUsize,after:Vec<u64>,failure:u8,bytes:usize}
    impl NativeRequestOperation for Controlled {
        fn scope(&self)->&Arc<RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"failure":self.failure,"after":self.after,"bytes":self.bytes}))}
        fn dependencies(&self)->Vec<u64> {self.after.clone()}
        fn active_bytes(&self)->usize {self.bytes}
        fn execute(&self)->Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {Box::pin(async move {
            self.calls.fetch_add(1,Ordering::SeqCst);self.started.notify_one();self.resume.notified().await;
            match self.failure {0=>Ok(json!({"complete":true})),1=>Err(DataFlowError::OperationFailed("confirmed physical failure".into())),
                _=>Err(DataFlowError::Quarantined("unknown physical completion".into()))}
        })}
    }
    fn fixture()->PhysicalTransfers {fixture_with(Arc::new(crate::global_param::local_transport::LocalTransport::default()))}
    fn fixture_with(transport:Arc<dyn crate::Transport>)->PhysicalTransfers {
        let store=Arc::new(ReplicaStore::new(transport));
        PhysicalTransfers::new(29,store,TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:64,
            max_active_bytes:32,aging_ms:1000}).unwrap()
    }
    fn operation(scheduler:&PhysicalTransfers,owner:OwnerToken,failure:u8,after:Vec<u64>)->Arc<Controlled> {
        Arc::new(Controlled {scope:scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0),
            started:Arc::default(),resume:Arc::default(),calls:AtomicUsize::new(0),after,failure,bytes:16})
    }
    fn started(work:&Arc<Controlled>) {
        let signal=work.started.clone();
        assert!(omni_native_runtime::task::block_on(omni_native_runtime::io::observe(async move {signal.notified().await},
            Some(Duration::from_secs(5)))).unwrap().is_some());
    }
    struct GroupDispatch {
        calls:AtomicUsize,gates:[omni_native_runtime::io::Notify;2],mode:u8}
    impl MasterCopyDispatch for GroupDispatch {
        fn identity(&self)->Result<Value> {Ok(json!({"mode":self.mode,"members":["a","b"]}))}
        fn dispatch(&self,batch:crate::memory::CopyMemberBatch)->Pin<Box<dyn Future<Output=crate::memory::Completion>+Send+'_>> {
            Box::pin(async move {
                let index=match batch.endpoint.as_str() {"a"=>0,"b"=>1,_=>panic!("foreign destination")};
                assert_eq!(batch.epoch,2);assert_eq!(batch.routes,[(0,1)]);
                self.calls.fetch_add(1,Ordering::SeqCst);self.gates[index].notified().await;
                if index==0 {match self.mode {
                    1=>return crate::memory::Completion::FailedSafe("safe member failure".into()),
                    2=>return crate::memory::Completion::Unknown("lost member result".into()),_=>{}}}
                crate::memory::Completion::Complete
            })
        }
    }
    fn master_allocations()->(Arc<crate::memory::MemoryPools>,Vec<(Allocation,crate::core::memory::Access)>) {
        use crate::memory::{MemoryPools,CopyBackingBinding,Location,StorageMedium};
        use crate::core::memory::Access;
        let pools=Arc::new(MemoryPools::new("master".into(),1).unwrap());let mut allocations=Vec::new();
        for endpoint in ["a","b"] {
            let loc=Location {endpoint:endpoint.into(),epoch:2,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
            pools.register_remote_slots(loc.clone(),4,8,CopyBackingBinding {deployment_id:"d".into(),group_id:"g".into(),layout_id:"l".into(),master_endpoint:"master".into(),master_epoch:1}).unwrap();
            allocations.extend(pools.allocate_batch(&loc,8,2).unwrap().into_iter().zip([Access::Read,Access::Write]));
        }
        (pools,allocations)
    }
    #[test]
    fn master_copy_uses_original_scheduler_budget_replay_and_physical_cancel_fence() {
        for mode in 0..3 {
            let (pools,allocations)=master_allocations();let scheduler=fixture_with(pools.clone());let owner=scheduler.open_owner().unwrap();
            let dispatch=Arc::new(GroupDispatch {calls:AtomicUsize::new(0),gates:Default::default(),mode});
            let submit=||unsafe {scheduler.submit_master_copy(owner,1,1,allocations.clone(),vec![(0,1),(2,3)],vec![],dispatch.clone())};
            submit().unwrap();let deadline=Instant::now()+Duration::from_secs(5);
            while dispatch.calls.load(Ordering::SeqCst)!=2 {assert!(Instant::now()<deadline);std::thread::yield_now();}
            assert_eq!(scheduler.shared.state.lock().bytes.active(),32);
            submit().unwrap();assert_eq!(dispatch.calls.load(Ordering::SeqCst),2);
            let all=allocations.iter().map(|(a,_)|a.clone()).collect::<Vec<_>>();
            assert!(pools.free_group(&all).is_err());
            scheduler.cancel_request(owner,1).unwrap();
            assert!(!scheduler.release_request(owner,1).unwrap());
            dispatch.gates[0].notify_one();
            assert!(pools.free_group(&all).is_err());assert!(!scheduler.release_request(owner,1).unwrap());
            dispatch.gates[1].notify_one();
            if mode==2 {
                let reports=omni_native_runtime::task::block_on(scheduler.wait_request_selected(owner,1,&[1])).unwrap();
                assert!(matches!(reports[0].status,TransferStatus::Failed {quarantined:true,..}));
                assert!(!scheduler.release_request(owner,1).unwrap());assert!(pools.free_group(&all).is_err());
                assert_eq!(scheduler.shared.state.lock().bytes.quarantined(),32);
            } else {
                while !scheduler.release_request(owner,1).unwrap() {assert!(Instant::now()<deadline);std::thread::yield_now();}
                pools.free_group(&all).unwrap();assert_eq!(scheduler.shared.state.lock().bytes.active(),0);
            }
            assert_eq!(dispatch.calls.load(Ordering::SeqCst),2);
        }
    }
    #[test]
    fn queued_master_copy_retains_allocation_without_io_pin_and_releases_on_cancellation() {
        let (pools,allocations)=master_allocations();let scheduler=fixture_with(pools.clone());let owner=scheduler.open_owner().unwrap();
        let first=operation(&scheduler,owner,0,vec![]);
        scheduler.submit_owned_native_io(owner,1,1,first.clone()).unwrap();started(&first);
        let dispatch=Arc::new(GroupDispatch {calls:AtomicUsize::new(0),gates:Default::default(),mode:0});
        unsafe {scheduler.submit_master_copy(owner,1,2,allocations.clone(),vec![(0,1),(2,3)],vec![1],dispatch.clone())}.unwrap();
        let all=allocations.iter().map(|(a,_)|a.clone()).collect::<Vec<_>>();
        assert!(pools.free_group(&all).is_err(),"queued copy owns retention until cancellation/drain");
        // Retention is not an exclusive writer: no IO has been admitted.
        drop(pools.pin_remote_copy(&allocations).unwrap());
        scheduler.cancel_request(owner,1).unwrap();first.resume.notify_one();
        let deadline=Instant::now()+Duration::from_secs(5);
        while !scheduler.release_request(owner,1).unwrap() {assert!(Instant::now()<deadline);std::thread::yield_now();}
        assert_eq!(dispatch.calls.load(Ordering::SeqCst),0);pools.free_group(&all).unwrap();
    }
    #[test]
    fn master_copy_rejects_foreign_allocator_despite_identical_public_descriptors() {
        let (pools,owned)=master_allocations();let (foreign,allocations)=master_allocations();
        for ((a,_),(b,_)) in owned.iter().zip(&allocations) {
            assert_eq!(serde_json::to_value(a).unwrap(),serde_json::to_value(b).unwrap());
        }
        let scheduler=fixture_with(pools.clone());let owner=scheduler.open_owner().unwrap();
        let dispatch=Arc::new(GroupDispatch {calls:AtomicUsize::new(0),gates:Default::default(),mode:0});
        assert!(unsafe {scheduler.submit_master_copy(owner,1,1,allocations.clone(),vec![(0,1),(2,3)],vec![],dispatch.clone())}.is_err());
        assert_eq!(dispatch.calls.load(Ordering::SeqCst),0);
        foreign.free_group(&allocations.iter().map(|(a,_)|a.clone()).collect::<Vec<_>>()).unwrap();
        pools.free_group(&owned.iter().map(|(a,_)|a.clone()).collect::<Vec<_>>()).unwrap();
    }
    #[test]
    fn rejected_master_submission_releases_escrow_and_does_not_register_prefix() {
        let (pools,allocations)=master_allocations();let scheduler=fixture_with(pools.clone());let owner=scheduler.open_owner().unwrap();
        let dispatch=Arc::new(GroupDispatch {calls:AtomicUsize::new(0),gates:Default::default(),mode:0});
        // Dependency validation occurs after escrow preparation. A rejected
        // insertion must drop that escrow outside the scheduler lock.
        assert!(unsafe {scheduler.submit_master_copy(owner,1,1,allocations.clone(),vec![(0,1),(2,3)],vec![999],dispatch.clone())}.is_err());
        pools.free_group(&allocations.iter().map(|(a,_)|a.clone()).collect::<Vec<_>>()).unwrap();
        assert_eq!(dispatch.calls.load(Ordering::SeqCst),0);
        assert!(scheduler.poll_request(owner,1).map_or(true,|reports|reports.is_empty()));
    }
    #[test]
    fn master_retention_failure_rolls_back_earlier_pool_and_duplicate_read_is_legal() {
        let (pools,allocations)=master_allocations();let scheduler=fixture_with(pools.clone());let owner=scheduler.open_owner().unwrap();
        let dispatch=Arc::new(GroupDispatch {calls:AtomicUsize::new(0),gates:Default::default(),mode:0});
        pools.free_batch(&[allocations[3].0.clone()]).unwrap();
        assert!(unsafe {scheduler.submit_master_copy(owner,1,1,allocations.clone(),vec![(0,1),(2,3)],vec![],dispatch)}.is_err());
        pools.free_group(&allocations[..3].iter().map(|(a,_)|a.clone()).collect::<Vec<_>>()).unwrap();
        // A repeated read descriptor is harmless and must not become a second
        // retention entry for the same allocation.
        let (pools,mut allocations)=master_allocations();let scheduler=fixture_with(pools.clone());let owner=scheduler.open_owner().unwrap();
        let spare=allocations[2].0.clone();allocations[2]=allocations[0].clone();
        let first=operation(&scheduler,owner,0,vec![]);scheduler.submit_owned_native_io(owner,1,1,first.clone()).unwrap();started(&first);
        let dispatch=Arc::new(GroupDispatch {calls:AtomicUsize::new(0),gates:Default::default(),mode:0});
        unsafe {scheduler.submit_master_copy(owner,1,2,allocations.clone(),vec![(0,1),(2,3)],vec![1],dispatch.clone())}.unwrap();
        scheduler.release_request(owner,1).unwrap();first.resume.notify_one();
        omni_native_runtime::task::block_on(scheduler.wait_request_released(owner,1)).unwrap();
        pools.free_group(&[allocations[0].0.clone(),allocations[1].0.clone(),spare,allocations[3].0.clone()]).unwrap();
        assert_eq!(dispatch.calls.load(Ordering::SeqCst),0);
    }
    #[test]
    fn master_copy_completed_replay_needs_no_live_allocation_or_dispatch() {
        let (pools,allocations)=master_allocations();let scheduler=fixture_with(pools.clone());let owner=scheduler.open_owner().unwrap();
        let dispatch=Arc::new(GroupDispatch {calls:AtomicUsize::new(0),gates:Default::default(),mode:0});
        dispatch.gates[0].notify_one();dispatch.gates[1].notify_one();
        let submit=||unsafe {scheduler.submit_master_copy(owner,1,1,allocations.clone(),vec![(0,1),(2,3)],vec![],dispatch.clone())};
        submit().unwrap();let reports=omni_native_runtime::task::block_on(scheduler.wait_request_selected(owner,1,&[1])).unwrap();
        assert!(matches!(reports[0].status,TransferStatus::NativeOperation {..}));
        pools.free_group(&allocations.iter().map(|(a,_)|a.clone()).collect::<Vec<_>>()).unwrap();
        assert!(matches!(submit().unwrap()[0].status,TransferStatus::NativeOperation {..}));
        assert!(unsafe {scheduler.submit_master_copy(owner,1,1,allocations,vec![(2,1),(0,3)],vec![],dispatch.clone())}.is_err());
        assert_eq!(dispatch.calls.load(Ordering::SeqCst),2);assert!(scheduler.release_request(owner,1).unwrap());
    }

    #[test]
    fn owned_io_cancel_drains_active_work_and_never_starts_queued_work() {
        for failure in [0,1] {
            let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
            let first=operation(&scheduler,owner,failure,vec![]);
            scheduler.submit_owned_native_io(owner,1,1,first.clone()).unwrap();started(&first);
            let second=operation(&scheduler,owner,0,vec![1]);
            scheduler.submit_owned_native_io(owner,1,2,second.clone()).unwrap();
            assert_eq!(scheduler.shared.state.lock().bytes.active(),16);
            scheduler.cancel_request(owner,1).unwrap();
            assert!(!scheduler.release_request(owner,1).unwrap(),"cancel is not a physical fence");
            assert_eq!(second.calls.load(Ordering::SeqCst),0);
            first.resume.notify_one();
            let deadline=Instant::now()+Duration::from_secs(5);
            while !scheduler.release_request(owner,1).unwrap() {
                assert!(Instant::now()<deadline);std::thread::yield_now();
            }
            assert_eq!(first.calls.load(Ordering::SeqCst),1);assert_eq!(second.calls.load(Ordering::SeqCst),0);
            assert_eq!(scheduler.shared.state.lock().bytes.active(),0);scheduler.close_owner(owner).unwrap();
        }
    }
    #[test]
    fn owned_io_unknown_completion_keeps_request_and_byte_charge() {
        let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let work=operation(&scheduler,owner,2,vec![]);
        scheduler.submit_owned_native_io(owner,1,1,work.clone()).unwrap();started(&work);work.resume.notify_one();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            if matches!(scheduler.poll_request(owner,1).unwrap()[0].status,TransferStatus::Failed {..}) {break;}
            assert!(Instant::now()<deadline);std::thread::yield_now();
        }
        assert!(!scheduler.release_request(owner,1).unwrap());
        assert_eq!(scheduler.shared.state.lock().bytes.quarantined(),16);
    }
    #[test]
    fn owned_io_rejects_cross_request_authority_and_oversized_work_before_enqueue() {
        let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let work=operation(&scheduler,owner,0,vec![]);
        assert!(scheduler.submit_owned_native_io(owner,2,1,work.clone()).is_err());
        let too_large=Arc::new(Controlled {scope:work.scope.clone(),started:Arc::default(),resume:Arc::default(),
            calls:AtomicUsize::new(0),after:vec![],failure:0,bytes:33});
        assert!(scheduler.submit_owned_native_io(owner,1,1,too_large).is_err());
        assert!(scheduler.poll_request(owner,1).unwrap().is_empty());scheduler.close_owner(owner).unwrap();
    }
}
