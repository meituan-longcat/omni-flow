//! Reader jobs share native event monitoring and the original request reducer.
use super::*;
use crate::global_param::request_refs::{GlobalRequestRefs,PageRef};
pub(super) struct ReaderWork {pub events:Arc<native_fence::NativeFence>,pub pool:bool,pub pool_location:Option<crate::memory::Location>}
impl PhysicalTransfers {
    pub fn export_native_host(&self,owner:OwnerToken,request:u64,operation:u64,participant:crate::global_param::request_refs::RankComponent,
        channel:std::os::unix::net::UnixStream)->Result<crate::memory::HostIpcDescriptor> {
        static DIAGNOSTICS:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        let started=DIAGNOSTICS.get_or_init(||std::env::var("OMNI_FLOW_MM_RPC_DIAGNOSTICS").as_deref()==Ok("1"))
            .then(std::time::Instant::now);
        let mono=started.map(|_|crate::util::monotonic_ns());
        let mut locked=None;let mut inventory=(0,0);
        let events={
            let state=self.shared.state.lock();
            if let Some(started)=started {locked=Some(started.elapsed());inventory=(state.jobs.len(),state.queue.len());}
            self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            job.pending.as_ref().and_then(|p|p.plan.native_events())
                .ok_or_else(||DataFlowError::Stale("Host grant no longer attachable".into()))?
        };
        let looked_up=started.map(|started|started.elapsed());
        let result=events.export_host(participant,channel);
        if let Some(started)=started {
            let locked=locked.unwrap();let looked_up=looked_up.unwrap();
            eprintln!("[detail.mm.host_export] owner={} request={} operation={} rank={} component={} begin_mono={:.9} jobs={} queued={} lock_wait_ms={:.6} lookup_ms={:.6} grant_ms={:.6}",
                owner.id,request,operation,participant.rank,participant.component,mono.unwrap() as f64/1e9,inventory.0,inventory.1,locked.as_secs_f64()*1000.,
                (looked_up-locked).as_secs_f64()*1000.,(started.elapsed()-looked_up).as_secs_f64()*1000.);
        }
        result
    }
    pub fn submit_pool_mappings(&self,owner:OwnerToken,request:u64,mappings:Vec<(u64,crate::memory::Location)>)->Result<Vec<OperationReport>> {
        if mappings.iter().any(|(operation,_)|*operation==0) {return Err(DataFlowError::Invalid("pool mapping operation".into()));}
        self.submit_request_work(owner,request,"pool_mapping",mappings,|items| {
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            items.into_iter().map(|(_,location)| {
                let pool=crate::memory::PoolGrant::new(self.shared.store.map_pool(&location)?);
                Ok(Pending {plan:WorkPlan::Reader(ReaderWork {events:native_fence::NativeFence::pool(scope.clone(),pool),pool:true,pool_location:Some(location)}),
                    bytes:0,waiting_for:None,after:vec![],frontier:vec![]})
            }).collect()
        })
    }
    pub fn export_pool_mapping(&self,owner:OwnerToken,request:u64,operation:u64,pool:&str,channel:std::os::unix::net::UnixStream)->Result<crate::memory::PoolDescriptor> {
        let events={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            let work=match job.pending.as_ref().map(|pending|&pending.plan) {
                Some(WorkPlan::Reader(work)) if work.pool=>work,
                _=>return Err(DataFlowError::Stale("pool mapping no longer attachable".into())),
            };
            if work.pool_location.as_ref().is_none_or(|location|location.pool!=pool) {
                return Err(DataFlowError::Invalid("pool mapping capability targets a different registered pool".into()));
            }
            work.events.clone()
        };
        events.export_pool(channel)
    }
    pub fn submit_native_reader(&self,owner:OwnerToken,request:u64,operation:u64,pages:Vec<PageRef>,refs:Arc<GlobalRequestRefs>)->Result<Vec<OperationReport>> {
        if operation==0 || !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("native reader identity/store".into()));}
        self.submit_request_work(owner,request,"native_reader",vec![(operation,pages)],|mut items| {
            let pages=items.pop().unwrap().1;
            if pages.is_empty() || pages.len()>256 {return Err(DataFlowError::Invalid("native reader batch".into()));}
            let bytes=pages.iter().try_fold(0usize,|n,(page,key)|n.checked_add(self.shared.store.ready_bytes(page,key)?)
                .ok_or_else(||DataFlowError::Exhausted("reader byte budget".into())))?;
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("reader byte budget".into()));}
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let reader=refs.prepare_native_read(&scope,&pages)?;
            Ok(vec![Pending {plan:WorkPlan::Reader(ReaderWork {events:native_fence::NativeFence::reader(scope,reader),pool:false,pool_location:None}),
                bytes,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
}
pub(super) fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,pending)=wave.pop().unwrap();let WorkPlan::Reader(work)=&pending.plan else {unreachable!()};
    let result=work.events.take().and_then(|_| {
        if shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {Ok(())} else {Err(DataFlowError::Cancelled)}
    });
    let (event,outcome)=match result {
        Ok(())=>(Event::CommitConfirmed,Some(if work.pool {Outcome::PoolClosed} else {Outcome::NativeRead})),
        Err(error)=>(if matches!(error,DataFlowError::Quarantined(_)){Event::CompletionUnknown}else{Event::AbortConfirmed},Some(Outcome::from_error(error))),
    };
    vec![(id,pending,event,outcome)]
}

/// Fixed original-DAG materialization. The readiness receipt realizes reader
/// jobs; it never waits for their externally owned Host/device completion.
struct PreparedReaderPlaceholder {scope:Arc<crate::lifecycle::RequestScope>,operation:u64}
impl NativeRequestOperation for PreparedReaderPlaceholder {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"kind":"prepared_reader","operation":self.operation}))}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async {Err(DataFlowError::Invalid("reader readiness did not install original fence".into()))})
    }
}
struct ReaderPreparation {
    shared:std::sync::Weak<Shared>,scope:Arc<crate::lifecycle::RequestScope>,refs:Arc<GlobalRequestRefs>,
    receipt:u64,parent:Option<u64>,prefixes:Vec<(u64,usize)>,
    readers:Vec<(u64,Vec<PageRef>,usize,Arc<dyn NativeRequestOperation>)>,identity:Value,output:Value,bytes:usize,
}
impl NativeRequestOperation for ReaderPreparation {
    fn preparation_parent(&self)->Option<u64> {self.parent}
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(self.identity.clone())}
    fn active_bytes(&self)->usize {self.bytes}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async move {
            self.scope.check()?;
            let shared=self.shared.upgrade().ok_or(DataFlowError::Stopping)?;
            let owner=self.scope.owner();let request=self.scope.request();
            {
                let state=shared.state.lock();
                for (operation,pages) in &self.prefixes {
                    let id=requests::operation_job(&state,owner,request,*operation)?;
                    if !matches!(state.jobs[&id].status(),TransferStatus::PrefixMatched {pages:actual,cancel_requested:false} if actual==*pages) {
                        return Err(DataFlowError::Stale("checkpoint materialization incomplete".into()));
                    }
                }
            }
            // Construct grants outside the scheduler mutex, without exposing
            // them. Every failed path drops them after unlocking.
            let mut prepared=Vec::with_capacity(self.readers.len());
            for (_,pages,expected_bytes,_) in &self.readers {
                self.scope.check()?;
                let bytes=pages.iter().try_fold(0usize,|sum,(page,key)|sum.checked_add(shared.store.ready_bytes(page,key)?)
                    .ok_or_else(||DataFlowError::Exhausted("reader byte budget".into())))?;
                if bytes!=*expected_bytes {return Err(DataFlowError::Stale("reader descriptor byte coverage changed".into()));}
                let reader=self.refs.prepare_native_read(&self.scope,pages)?;
                prepared.push(Pending {plan:WorkPlan::Reader(ReaderWork {events:native_fence::NativeFence::reader(self.scope.clone(),reader),pool:false,pool_location:None}),
                    bytes,waiting_for:None,after:vec![],frontier:vec![]});
            }
            let mut retired=Vec::new();
            {
                let mut state=shared.state.lock();self.scope.check()?;
                let receipt=requests::operation_job(&state,owner,request,self.receipt)?;
                let mut ids=Vec::with_capacity(self.readers.len());
                for (operation,_,_,placeholder) in &self.readers {
                    let id=requests::operation_job(&state,owner,request,*operation)?;
                    let job=&state.jobs[&id];
                    if job.cancelled() {return Err(DataFlowError::Cancelled);}
                    let pending=job.pending.as_ref().ok_or_else(||DataFlowError::Stale("prepared reader no longer queued".into()))?;
                    if pending.after!=[receipt] || !matches!(&pending.plan,WorkPlan::NativeOperation(work) if Arc::ptr_eq(&work.operation,placeholder)) {
                        return Err(DataFlowError::Stale("prepared reader original job changed".into()));
                    }
                    ids.push(id);
                }
// The original readiness job waited for the entire immutable
// descriptor byte demand. Transfer its charge, never reserve
// again while running or turn temporary capacity into failure.
let charge=state.jobs.get_mut(&receipt).and_then(|job|job.admission.as_mut())
    .ok_or_else(||DataFlowError::Stale("reader readiness byte admission absent".into()))?;
if charge.bytes()!=self.bytes {return Err(DataFlowError::Stale("reader readiness byte admission changed".into()));}
let charges=prepared.iter().map(|work|charge.split(work.bytes)).collect::<Vec<_>>();
                for ((id,mut work),charge) in ids.into_iter().zip(prepared.drain(..)).zip(charges) {
                    work.after=vec![receipt];
                    let job=state.jobs.get_mut(&id).unwrap();
                    job.native_reader=true;job.receipt_retirable=true;job.admission=Some(charge);
                    retired.push(job.pending.replace(work));
                    if !state.jobs[&id].pending.as_ref().unwrap().plan.native_ready() {
                        state.park_native(id);
                        if let Some(fence)=state.jobs[&id].pending.as_ref().and_then(|pending|pending.plan.native_events()) {shared.native_ready.register(id,&fence);}
                    }
                }
            }
            drop(retired);shared.events.notify();Ok(self.output.clone())
        })
    }
}
impl PhysicalTransfers {
    /// Called with original read-authorized descriptors; no caller readiness flag
    /// or receipt JSON authorizes pages. All IDs enter the original batch once.
    pub(crate) fn submit_materialized_readers(&self,owner:OwnerToken,request:u64,read_operation:u64,receipt_operation:u64,
        prefixes:Vec<(u64,Vec<PageRef>,Vec<u64>)>,readers:Vec<(u64,Vec<PageRef>,usize)>,output:Value,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<crate::global_param::metadata::redis::RedisMetadata>,
        materializer:Option<Arc<dyn sequence_materializer::SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        let identity=json!({"read":read_operation,"receipt":receipt_operation,"prefixes":prefixes,"readers":readers,"output":output});
        let operations=prefixes.iter().map(|(id,_,_)|*id).chain(std::iter::once(receipt_operation))
            .chain(readers.iter().map(|(id,_,_)|*id)).collect();
        self.submit_materialized_readers_declared(owner,request,read_operation,receipt_operation,operations,readers.len(),identity,
            ||Ok((prefixes,readers,output)),refs,metadata,materializer)
    }

    /// The original wire declaration is the replay identity. Read acquisition
    /// is resolved only for a new batch, never before exact-ledger replay.
    pub(crate) fn submit_materialized_readers_declared(&self,owner:OwnerToken,request:u64,read_operation:u64,receipt_operation:u64,
        operations:Vec<u64>,reader_count:usize,identity:Value,
        prepare:impl FnOnce()->Result<(Vec<(u64,Vec<PageRef>,Vec<u64>)>,Vec<(u64,Vec<PageRef>,usize)>,Value)>,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<crate::global_param::metadata::redis::RedisMetadata>,
        materializer:Option<Arc<dyn sequence_materializer::SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        self.submit_materialized_readers_staged(owner,request,read_operation,receipt_operation,operations,reader_count,identity,None,prepare,refs,metadata,materializer)
    }

    pub(crate) fn submit_materialized_readers_staged(&self,owner:OwnerToken,request:u64,read_operation:u64,receipt_operation:u64,
        operations:Vec<u64>,reader_count:usize,identity:Value,parent:Option<u64>,
        prepare:impl FnOnce()->Result<(Vec<(u64,Vec<PageRef>,Vec<u64>)>,Vec<(u64,Vec<PageRef>,usize)>,Value)>,
        refs:Arc<GlobalRequestRefs>,metadata:Arc<crate::global_param::metadata::redis::RedisMetadata>,
        materializer:Option<Arc<dyn sequence_materializer::SequenceMaterializer>>)->Result<Vec<OperationReport>> {
        if read_operation==0 || receipt_operation==0 || operations.is_empty() || operations.len()>256
            || !refs.uses_store(&self.shared.store) {return Err(DataFlowError::Invalid("materialized reader batch".into()));}
        let count=operations.len();
        if reader_count==0 || reader_count+1>=count || operations.iter().filter(|id|**id==receipt_operation).count()!=1 {
            return Err(DataFlowError::Invalid("materialized reader topology".into()));
        }
        // Wire order is prefix/readers/receipt; original admission requires
        // prefix/receipt/readers. Keep wire identity and reply order intact.
        let wire_order=operations.clone();
        let mut admission_order=operations.into_iter().filter(|id|*id!=receipt_operation).collect::<Vec<_>>();
        admission_order.insert(count-reader_count-1,receipt_operation);
        let identity=json!({"declaration":identity,"reader_count":reader_count,"parent":parent});
        let entries=admission_order.into_iter().map(|id|(id,identity.clone())).collect();

        let prepare=|entries:Vec<(u64,Value)>| {
            if entries.len()!=count {return Err(DataFlowError::Stale("partial materialized reader replay".into()));}
            let (prefixes,readers,output)=prepare()?;
            if prefixes.is_empty() || readers.len()!=reader_count || prefixes.len()+readers.len()+1!=count
                || readers.iter().any(|(_,pages,bytes)|pages.is_empty() || pages.len()>256 || *bytes==0) {
                return Err(DataFlowError::Invalid("materialized reader resolved batch".into()));
            }
            let bytes=readers.iter().try_fold(0usize,|sum,(_,_,bytes)|sum.checked_add(*bytes).ok_or_else(||DataFlowError::Exhausted("reader descriptor byte overflow".into())))?;
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("reader batch exceeds active byte budget".into()));}
            let resolved_ids=prefixes.iter().map(|(id,_,_)|*id).chain(std::iter::once(receipt_operation))
                .chain(readers.iter().map(|(id,_,_)|*id)).collect::<Vec<_>>();
            if !resolved_ids.iter().copied().eq(entries.iter().map(|(operation,_)|*operation)) {
                return Err(DataFlowError::Invalid("materialized reader resolved IDs changed".into()));
            }
            let scope=self.request_scopes(&[(owner,request)])?.remove(0);
            let placeholders=readers.iter().map(|(operation,_,_)|Arc::new(PreparedReaderPlaceholder {scope:scope.clone(),operation:*operation}) as Arc<dyn NativeRequestOperation>).collect::<Vec<_>>();
            let ready=Arc::new(ReaderPreparation {shared:Arc::downgrade(&self.shared),scope:scope.clone(),refs:refs.clone(),receipt:receipt_operation,parent,
                prefixes:prefixes.iter().map(|(id,_,pages)|(*id,pages.len())).collect(),
                readers:readers.iter().zip(&placeholders).map(|((id,pages,bytes),placeholder)|(*id,pages.clone(),*bytes,placeholder.clone())).collect(),identity,output,bytes});
            let mut pending=Vec::new();
            for (_,templates,ids) in &prefixes {
                let mut work=self.prepare_checkpoint_prefix_work(scope.clone(),templates.clone(),ids.clone(),refs.clone(),metadata.clone(),materializer.clone())?;
                work.after=vec![read_operation];pending.push(work);
            }
            pending.push(Pending {plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:ready})),bytes,waiting_for:None,
                after:std::iter::once(read_operation).chain(prefixes.iter().map(|(id,_,_)|*id)).collect(),frontier:vec![]});
            for placeholder in placeholders {pending.push(Pending {plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:placeholder})),bytes:0,waiting_for:None,after:vec![receipt_operation],frontier:vec![]});}
            // Factories resolve geometry in prefix/receipt/reader order; the
            // immutable wire IDs may place the receipt last. Return each Job
            // in the original admission entry's order without changing edges.
            let mut pending=resolved_ids.into_iter().zip(pending).map(Some).collect::<Vec<_>>();
            entries.into_iter().map(|(operation,_)| {
                let index=pending.iter().position(|entry|entry.as_ref().is_some_and(|(id,_)|*id==operation))
                    .ok_or_else(||DataFlowError::Invalid("materialized reader duplicate resolved ID".into()))?;
                Ok(pending[index].take().expect("resolved entry").1)
            }).collect()

        };
        let mut reports=if parent.is_some() {
            self.submit_request_work_with_context(owner,request,"materialized_readers",vec![],vec![],None,receipt_operation,vec![],entries,prepare)?
        }else {self.submit_request_work(owner,request,"materialized_readers",entries,prepare)?};
        reports.sort_by_key(|report|wire_order.iter().position(|operation|*operation==report.operation).expect("original materialization report"));
        Ok(reports)
    }
}
