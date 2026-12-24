//! Request-owned native producer staging. Completion proof stays in the real
//! operation result so later joint publication can borrow it without re-export.
use super::*;
use super::native_fence::NativeFence;
use crate::{global_param::request_refs::{GlobalRequestRefs,RankSelection,RankComponent,StagedRankPages,RequestRankWrites},
    lifecycle::RequestScope,memory::DeviceIpcDescriptor};
use std::os::unix::net::UnixStream;

#[derive(Clone,Serialize)]
pub struct ProducerPlan {
    pub allocation_operation:u64,
    pub ranks:Vec<RankSelection>,
    /// Same registration/selection order as the native rank batch.
    pub pages:Vec<PageIdentity>,
}
#[derive(Clone,Debug,Serialize)]
pub struct ProducedPage {pub page:PageIdentity,pub replica:ReplicaKey,pub allocation:Allocation}
/// Read-only projection of one original producer member, including empty
/// selections. Indices address the accompanying full producer receipt's pages.
/// This is local allocation provenance, not a global publication or lease.
#[derive(Clone,Debug,Serialize)]
pub struct ProducedMember {pub participant:RankComponent,pub replica:ReplicaKey,pub page_indices:Vec<usize>}
pub(super) struct ProducerSeal {pub freeze:bool,pub local_only_pages:std::collections::HashSet<u64>,pub pages:Vec<PageIdentity>,pub indices:Option<Vec<usize>>,pub actual_end_tokens:Option<u64>}
pub(super) struct ProducerWork {
    pub(super) copy_delegate:std::sync::OnceLock<Arc<super::landing::RequestCopyGrant>>,
    pub allocation_operation:u64,
    pub(super) selections:Vec<RankSelection>,
    pub(super) publication_context:std::sync::OnceLock<requests::publication_context::PublicationProducerBinding>,
    pub(super) request_coverage:Option<Vec<RankSelection>>,
    publication_delegate:Option<u32>,
    _parent:Option<Arc<ProducerWork>>,
    parent_operation:Option<u64>,
    submission_lane:Mutex<()>,
    pub events:Arc<NativeFence>, pub pages:std::sync::OnceLock<ProducerSeal>, pub scope:Arc<RequestScope>,
    pub page_count:usize,
    pub staging:bool,
    pub result:Arc<std::sync::OnceLock<Arc<StagedRankPages>>>,
    sealed_at:std::sync::OnceLock<Instant>,
    completed:omni_native_runtime::io::AsyncMutex<Option<RequestRankWrites>>,
    retry:Mutex<(Option<Instant>,u32)>,
}
impl ProducerWork {
    pub fn retry_at(&self)->Option<Instant> {self.retry.lock().0}
    pub fn publication_parent(&self)->Option<(u64,&Arc<Self>)> {self.parent_operation.zip(self._parent.as_ref())}
    pub fn accepts_publications(&self)->bool {self.request_coverage.is_some() && self.pages.get().is_none()}
}
impl PhysicalTransfers {
    /// Validate a distributed child before a worker attaches its physical
    /// completion event. Serialized operation numbers cannot assert ancestry.
    pub fn validate_publication_fence(&self,owner:OwnerToken,request:u64,allocation:u64,
        parent_operation:u64,child_operation:u64,participants:&[RankComponent])->Result<()> {
        let events={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let parent_id=requests::operation_job(&state,owner,request,parent_operation)?;
            let child_id=requests::operation_job(&state,owner,request,child_operation)?;
            let parent_job=&state.jobs[&parent_id];let child_job=&state.jobs[&child_id];
            if parent_job.cancelled() || child_job.cancelled() {return Err(DataFlowError::Cancelled);}
            let Some(WorkPlan::Producer(parent))=parent_job.pending.as_ref().map(|value|&value.plan) else {
                return Err(DataFlowError::Stale("publication parent no longer active".into()));
            };
            let Some(WorkPlan::Producer(child))=child_job.pending.as_ref().map(|value|&value.plan) else {
                return Err(DataFlowError::Stale("publication child no longer active".into()));
            };
            if parent.request_coverage.is_none() || parent.allocation_operation!=allocation
                || child.allocation_operation!=allocation
                || !child._parent.as_ref().is_some_and(|actual|Arc::ptr_eq(actual,parent)) {
                return Err(DataFlowError::Invalid("publication child does not belong to original writer".into()));
            }
            child.events.clone()
        };
        let expected=events.physical_participants()?.into_iter().collect::<std::collections::BTreeSet<_>>();
        let actual=participants.iter().copied().collect::<std::collections::BTreeSet<_>>();
        if expected.is_empty() || actual.len()!=participants.len() || expected!=actual {
            return Err(DataFlowError::Invalid("publication child physical participant coverage".into()));
        }
        Ok(())
    }
    pub fn submit_native_producer(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:ProducerPlan,refs:Arc<GlobalRequestRefs>)->Result<Vec<OperationReport>> {
        self.submit_native_producer_inner(owner,request,operation,plan,refs,false,false,None,None)
    }
    pub fn submit_native_staged_producer(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:ProducerPlan,refs:Arc<GlobalRequestRefs>)->Result<Vec<OperationReport>> {
        self.submit_native_producer_inner(owner,request,operation,plan,refs,true,false,None,None)
    }
    pub fn submit_request_writer(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool)->Result<Vec<OperationReport>> {
        self.submit_native_producer_inner(owner,request,operation,plan,refs,staging,true,None,None)
    }
    /// The original controller declares one submission participant per writer.
    /// All other participants retain their original physical completion grants.
    pub fn submit_delegated_request_writer(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool,delegate:Option<u32>)->Result<Vec<OperationReport>> {
        self.submit_native_producer_inner(owner,request,operation,plan,refs,staging,true,None,delegate)
    }
    pub fn request_writer_delegate(&self,owner:OwnerToken,request:u64,operation:u64)->Result<Option<u32>> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,operation)?;
        let job=&state.jobs[&id];
        if job.cancelled() {return Err(DataFlowError::Cancelled);}
        let Some(WorkPlan::Producer(work))=job.pending.as_ref().map(|value|&value.plan) else {
            return Err(DataFlowError::Stale("original writer no longer active".into()));
        };
        if work.request_coverage.is_none() {return Err(DataFlowError::Invalid("delegate requires original request writer".into()));}
        Ok(work.publication_delegate)
    }
    /// Canonical physical completion channels selected from validated local
    /// allocations, never inferred from a model name or client pool label.
    pub fn producer_participants(&self,owner:OwnerToken,request:u64,operation:u64)->Result<Vec<RankComponent>> {
        let events={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,operation)?;
            let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            let Some(WorkPlan::Producer(work))=job.pending.as_ref().map(|p|&p.plan) else {
                return Err(DataFlowError::Stale("request writer has already drained".into()));
            };
            if work.request_coverage.is_none() && work._parent.is_none() {return Err(DataFlowError::Invalid("not a completion-only producer".into()));}
            work.events.clone()
        };
        events.physical_participants()
    }
    pub fn submit_publication_fence(&self,owner:OwnerToken,request:u64,operation:u64,
        parent_operation:u64,plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool)->Result<Vec<OperationReport>> {
        self.submit_publication_fence_with_completion(owner,request,operation,parent_operation,plan,refs,staging,false)
    }
    pub fn submit_publication_fence_with_completion(&self,owner:OwnerToken,request:u64,operation:u64,
        parent_operation:u64,plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool,joined_completion:bool)->Result<Vec<OperationReport>> {
        self.submit_publication_fence_with_serving(owner,request,operation,parent_operation,plan,refs,staging,joined_completion,None)
    }
    /// Serving borrow and original producer job are committed atomically.
    pub fn submit_publication_fence_with_serving(&self,owner:OwnerToken,request:u64,operation:u64,
        parent_operation:u64,plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool,joined_completion:bool,
        serving:Option<ServingBorrow>)->Result<Vec<OperationReport>> {
        self.submit_publication_fence_with_context(owner,request,operation,parent_operation,plan,refs,staging,joined_completion,serving,None)
    }
    pub fn submit_publication_fence_with_context(&self,owner:OwnerToken,request:u64,operation:u64,
        parent_operation:u64,plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool,joined_completion:bool,
        serving:Option<ServingBorrow>,context:Option<PublicationContextLane>)->Result<Vec<OperationReport>> {
        let bindings=serving.map(|binding|(operation,binding)).into_iter().collect::<Vec<_>>();
        if let Some(context)=context {
            if context.owner!=owner || context.request!=request {return Err(DataFlowError::Invalid("publication context owner/request".into()));}
            return self.submit_context_fence(owner,request,operation,parent_operation,plan,refs,staging,joined_completion,bindings,context);
        }
        // A peer or controller may replay the same planned child after its
        // original writer has drained. Validate the immutable operation first;
        // changed plans and retired child IDs remain errors.
        if let Some(reports)=self.replay_request_work_serving(owner,request,"publication_fence_v1",&bindings,
            operation,&(Some((parent_operation,joined_completion)),staging,&plan))? {return Ok(reports);}
        let parent=(|| {
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,parent_operation)?;
            let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            let Some(WorkPlan::Producer(parent))=job.pending.as_ref().map(|p|&p.plan) else {
                return Err(DataFlowError::Stale("request writer has already drained".into()));
            };
            let coverage=parent.request_coverage.as_ref().ok_or_else(||DataFlowError::Invalid("publication requires request writer authority".into()))?;
            if parent.allocation_operation!=plan.allocation_operation || parent.staging!=staging || plan.ranks.iter().any(|rank| {
                !coverage.iter().any(|held|held.participant==rank.participant && held.branch==rank.branch
                    && rank.indices.iter().all(|index|held.indices.contains(index)))
            }) {return Err(DataFlowError::Invalid("publication exceeds original request allocation authority".into()));}
            Ok(parent.clone())
        })();
        let parent=match parent {Ok(parent)=>parent,Err(failure)=>{
            if let Some(reports)=self.replay_request_work_serving(owner,request,"publication_fence_v1",&bindings,
                operation,&(Some((parent_operation,joined_completion)),staging,&plan))? {return Ok(reports);}
            return Err(failure);
        }};
        // Seal and child admission share this original producer's lane. Never
        // hold scheduler state while acquiring it: submission takes state below.
        let _admission=parent.submission_lane.lock();
        self.submit_native_producer_inner_serving(owner,request,operation,plan,refs,staging,false,Some((parent_operation,parent.clone(),joined_completion)),None,bindings)
    }
    fn submit_native_producer_inner(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool,request_writer:bool,parent:Option<(u64,Arc<ProducerWork>,bool)>,publication_delegate:Option<u32>)->Result<Vec<OperationReport>> {
        self.submit_native_producer_inner_serving(owner,request,operation,plan,refs,staging,request_writer,parent,publication_delegate,vec![])
    }
    fn submit_native_producer_inner_serving(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool,request_writer:bool,parent:Option<(u64,Arc<ProducerWork>,bool)>,
        publication_delegate:Option<u32>,serving:Vec<(u64,ServingBorrow)>)->Result<Vec<OperationReport>> {
        if operation==0 || !refs.uses_store(&self.shared.store) {
            return Err(DataFlowError::Invalid("native producer identity/store".into()));
        }
        self.submit_request_work_with_scope(owner,request,if request_writer {"request_writer_v2"} else if parent.is_some() {"publication_fence_v1"} else if staging {"native_staged_producer"} else {"native_producer"},serving,true,vec![(operation,(parent.as_ref().map(|(operation,_,joined)|(*operation,*joined)),staging,plan))],|mut items,existing_scope| {
            let (_,(completion,_,plan))=items.pop().unwrap();
            let _=completion;
            Ok(vec![self.prepare_native_producer_work_with_scope(owner,request,plan,refs,staging,request_writer,parent,publication_delegate,existing_scope)?])
        })
    }
    pub(super) fn prepare_staged_producer_work(&self,owner:OwnerToken,request:u64,plan:ProducerPlan,
        refs:Arc<GlobalRequestRefs>)->Result<Pending> {
        self.prepare_native_producer_work_with_scope(owner,request,plan,refs,true,false,None,None,None)
    }
    pub(super) fn prepare_staged_producer_work_with_scope(&self,owner:OwnerToken,request:u64,plan:ProducerPlan,
        refs:Arc<GlobalRequestRefs>,scope:Arc<RequestScope>)->Result<Pending> {
        self.prepare_native_producer_work_with_scope(owner,request,plan,refs,true,false,None,None,Some(scope))
    }
    fn prepare_native_producer_work(&self,owner:OwnerToken,request:u64,plan:ProducerPlan,
        refs:Arc<GlobalRequestRefs>,staging:bool,request_writer:bool,parent:Option<(u64,Arc<ProducerWork>,bool)>,publication_delegate:Option<u32>)->Result<Pending> {
        self.prepare_native_producer_work_with_scope(owner,request,plan,refs,staging,request_writer,parent,publication_delegate,None)
    }
    fn prepare_native_producer_work_with_scope(&self,owner:OwnerToken,request:u64,plan:ProducerPlan,
        refs:Arc<GlobalRequestRefs>,staging:bool,request_writer:bool,parent:Option<(u64,Arc<ProducerWork>,bool)>,publication_delegate:Option<u32>,
        existing_scope:Option<Arc<RequestScope>>)->Result<Pending> {
            let parent_operation=parent.as_ref().map(|(operation,_,_)|*operation);
            let joined_completion=parent.as_ref().is_some_and(|(_,_,joined)|*joined);
            let parent=parent.map(|(_,parent,_)|parent);
            // This is after identical replay validation, so an admitted child
            // may still replay while its parent waits for physical retirement.
            if parent.as_ref().is_some_and(|parent|!parent.accepts_publications()) {
                return Err(DataFlowError::Stale("request writer publication admission is sealed".into()));
            }
            let page_count=plan.ranks.iter().map(|r|r.indices.len()).sum::<usize>();
            if plan.ranks.is_empty() || plan.ranks.len()>crate::types::MAX_MODEL_COMPONENTS || page_count==0 || page_count>if request_writer {1_048_576}else{65_536} || plan.ranks.iter().any(|r|r.indices.len()>if request_writer {65536}else{256})
                || (!plan.pages.is_empty() && page_count!=plan.pages.len()) {
                return Err(DataFlowError::Invalid("native rank/page coverage".into()));
            }
            for page in &plan.pages {page.validate()?;}
            let scope=match existing_scope {
                Some(scope)=>scope,
                None=>self.request_scopes(&[(owner,request)])?.remove(0),
            };
            let group=refs.borrow_allocation_group(&scope,plan.allocation_operation)?;
            let mut bytes=0usize;
            for rank in &plan.ranks {
                let branch=group.branches()?.iter().find(|(id,_)|*id==rank.branch)
                    .ok_or_else(||DataFlowError::Invalid("native allocation branch".into()))?;
                for index in &rank.indices {
                    let allocation=branch.1.allocations()?.get(*index)
                        .ok_or_else(||DataFlowError::Invalid("native allocation slot index".into()))?;
                    bytes=bytes.checked_add(allocation.bytes).ok_or_else(||DataFlowError::Exhausted("native byte count".into()))?;
                }
            }
            if bytes>self.shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("native producer byte budget".into()));}
            let selections=plan.ranks.clone();
            let request_coverage=request_writer.then(||plan.ranks.clone());
            let ranks=if request_writer {group.prepare_request_writes(plan.ranks)?}
                else if parent.is_some() {group.prepare_publication_fences(plan.ranks,joined_completion)?}
                else {group.prepare_rank_writes(plan.ranks)?};
            let events=NativeFence::new(scope.clone(),Some(ranks))?;
            if let Some(delegate)=publication_delegate {
                if !request_writer || !events.physical_participants()?.iter().any(|participant|participant.rank==delegate) {
                    return Err(DataFlowError::Invalid("publication delegate is not an original physical participant".into()));
                }
            }
            let pages=std::sync::OnceLock::new();
            if !plan.pages.is_empty() {let _=pages.set(ProducerSeal {freeze:false,local_only_pages:std::collections::HashSet::new(),pages:plan.pages,indices:None,actual_end_tokens:None});}
            Ok(Pending {plan:WorkPlan::Producer(Arc::new(ProducerWork {copy_delegate:std::sync::OnceLock::new(),allocation_operation:plan.allocation_operation,selections,publication_context:std::sync::OnceLock::new(),request_coverage,publication_delegate,_parent:parent,parent_operation,submission_lane:Mutex::new(()),events,pages,page_count,staging,scope,result:Arc::new(std::sync::OnceLock::new()),sealed_at:std::sync::OnceLock::new(),completed:omni_native_runtime::io::AsyncMutex::new(None),retry:Mutex::new((None,0))})),
                bytes,waiting_for:None,after:Vec::new(),frontier:Vec::new()})
    }
    /// Bind content identity to the already-authorized write operation. This
    /// never creates a grant and does not imply that the native fence completed.
    pub fn seal_native_producer(&self,owner:OwnerToken,request:u64,operation:u64,pages:Vec<PageIdentity>)->Result<()> {
        self.seal_native_producer_inner(owner,request,operation,pages,None)
    }
    pub fn seal_native_producer_subset(&self,owner:OwnerToken,request:u64,operation:u64,pages:Vec<PageIdentity>,indices:Vec<usize>)->Result<()> {
        self.seal_native_producer_inner(owner,request,operation,pages,Some(indices))
    }
    /// Validate the whole declared batch before assigning any content identity.
    /// This is atomic seal admission, not a claim that physical IO completed.
    pub fn seal_native_producer_batch(&self,owner:OwnerToken,request:u64,items:Vec<(u64,Vec<PageIdentity>,Vec<usize>)>)->Result<()> {
        if items.is_empty() || items.len()>256 || items.iter().map(|(_,pages,_)|pages.len()).sum::<usize>()>crate::global_param::limits::MAX_SEAL_FRAME_PAGES {
            return Err(DataFlowError::Invalid("native producer seal batch bounds".into()));
        }
        self.seal_native_producers_inner(owner,request,items.into_iter().map(|(id,pages,indices)|(id,pages,Some(indices),std::collections::HashSet::new())).collect())
    }
    fn seal_native_producer_inner(&self,owner:OwnerToken,request:u64,operation:u64,pages:Vec<PageIdentity>,indices:Option<Vec<usize>>)->Result<()> {
        self.seal_native_producers_inner(owner,request,vec![(operation,pages,indices,std::collections::HashSet::new())])
    }
    fn seal_native_producers_inner(&self,owner:OwnerToken,request:u64,mut items:Vec<(u64,Vec<PageIdentity>,Option<Vec<usize>>,std::collections::HashSet<u64>)>) ->Result<()> {
        for (_,pages,_,_) in &items {for page in pages {page.validate()?;}}
        items.sort_unstable_by_key(|(id,_,_,_)|*id);
        if items.windows(2).any(|pair|pair[0].0==pair[1].0) {
            return Err(DataFlowError::Invalid("duplicate producer seal".into()));
        }
        // Every path takes producer lanes before scheduler state. Sort lanes
        // by original operation so overlapping batches cannot invert the order.
        let producers={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            items.iter().map(|(operation,_,_,_)| {
                let id=requests::operation_job(&state,owner,request,*operation)?;
                Ok(match state.jobs[&id].pending.as_ref().map(|pending|&pending.plan) {
                    Some(WorkPlan::Producer(work))=>Some(work.clone()),_=>None,
                })
            }).collect::<Result<Vec<_>>>()?
        };
        let _admissions=producers.iter().flatten().map(|producer|producer.submission_lane.lock()).collect::<Vec<_>>();
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let mut pending=Vec::with_capacity(items.len());
        for (operation,pages,indices,local_only_pages) in &items {
            let id=requests::operation_job(&state,owner,request,*operation)?;
            let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            let work=match job.pending.as_ref().map(|p|&p.plan) {
                Some(WorkPlan::Producer(work))=>work,
                _=>{
                    let produced=job.produced()?;
                    let selection=indices.clone().unwrap_or_else(||(0..produced.granted_count).collect());
                    if produced.selection!=selection || !produced.rows.iter().map(|row|&row.0).eq(pages.iter()) {
                        return Err(DataFlowError::Stale("producer identity already committed".into()));
                    }
                    pending.push(None);continue;
                },
            };
            if indices.as_ref().map_or(pages.len()!=work.page_count,|indices|indices.len()!=pages.len() || indices.windows(2).any(|w|w[0]>=w[1]) || indices.last().is_some_and(|i|*i>=work.page_count)) {
                return Err(DataFlowError::Invalid("producer seal coverage".into()));
            }
            if let Some(previous)=work.pages.get() {
                if previous.freeze || previous.local_only_pages!=*local_only_pages || previous.pages!=*pages || previous.indices!=*indices {
                    return Err(DataFlowError::Stale("producer identity already sealed".into()));
                }
            }
            pending.push(Some((id,work.clone())));
        }
        let prior_staged=requests::request_sealed_staged_producers(&state,owner,request);
        let mut newly_sealed_staged:Vec<(u64,PageIdentity,u64)>=Vec::new();
        // No caller can seal/freeze under this scheduler lock, and all rows
        // have passed validation. Replay leaves the original identities intact.
        for ((operation,pages,indices,local_only_pages),work) in items.into_iter().zip(pending) {
            if let Some((id,work))=work {
                work.sealed_at.get_or_init(Instant::now);
                if work.pages.get().is_none() {
                    let min_page=(work.staging && work.request_coverage.is_none()).then(||pages.iter().min().cloned()).flatten();
                    assert!(work.pages.set(ProducerSeal {freeze:false,local_only_pages,pages,indices,actual_end_tokens:None}).is_ok(),"producer seal changed under scheduler lock");
                    if let Some(min_page)=min_page {newly_sealed_staged.push((id,min_page,operation));}
                }
            }
        }
        // Order staged producers within a request by canonical PageIdentity so
        // concurrent requests publishing overlapping pages cannot AB-BA deadlock
        // on ReplicaStore::adopt_inner's per-page publication_owner lock.
        if !newly_sealed_staged.is_empty() {
            newly_sealed_staged.sort_unstable_by(|a,b|(&a.1,a.2).cmp(&(&b.1,b.2)));
            let first_id=newly_sealed_staged[0].0;
            if let Some(job_pending)=state.jobs.get_mut(&first_id).and_then(|job|job.pending.as_mut()) {
                for prior_id in prior_staged {
                    if prior_id!=first_id && !job_pending.after.contains(&prior_id) {
                        job_pending.after.push(prior_id);
                    }
                }
            }
            for window in newly_sealed_staged.windows(2) {
                let (prev_id,next_id)=(window[0].0,window[1].0);
                if let Some(job_pending)=state.jobs.get_mut(&next_id).and_then(|job|job.pending.as_mut()) {
                    if !job_pending.after.contains(&prev_id) {
                        job_pending.after.push(prev_id);
                    }
                }
            }
        }
        drop(state);
        // Physical completion may precede identity submission. Wake the same
        // parked job when sealing makes it executable; keep its original fence.
        for producer in producers.iter().flatten() {producer.events.notify();}
        self.shared.events.notify();Ok(())
    }
    /// Freeze a child completion receipt without assigning cache identities.
    /// An ordinary zero-page private completion is deliberately not equivalent.
    pub fn seal_native_ranges_for_transfer(&self,owner:OwnerToken,request:u64,operation:u64)->Result<()> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,operation)?;let job=&state.jobs[&id];
        if job.cancelled() {return Err(DataFlowError::Cancelled);}
        let work=match job.pending.as_ref().map(|p|&p.plan) {
            Some(WorkPlan::Producer(work))=>work,
            _=>{job.frozen_ranges()?;return Ok(());},
        };
        if work._parent.is_none() || work.request_coverage.is_some() {
            return Err(DataFlowError::Invalid("private transfer freeze requires original writer child fence".into()));
        }
        if let Some(seal)=work.pages.get() {
            if !seal.freeze {return Err(DataFlowError::Stale("producer already sealed for another purpose".into()));}
        } else {
            work.pages.set(ProducerSeal {freeze:true,local_only_pages:std::collections::HashSet::new(),pages:vec![],indices:None,actual_end_tokens:None})
                .map_err(|_|DataFlowError::Stale("producer concurrently sealed".into()))?;
        }
        work.sealed_at.get_or_init(Instant::now);
        let events=work.events.clone();
        drop(state);events.notify();self.shared.events.notify();Ok(())
    }
    #[cfg(test)]
    pub(super) fn borrow_native_frozen_ranges(&self,owner:OwnerToken,request:u64,operation:u64)
        ->Result<Arc<crate::global_param::request_refs::CompletedRequestRanges>> {
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        let state=self.shared.state.lock();let id=requests::operation_job(&state,owner,request,operation)?;
        let ranges=state.jobs[&id].frozen_ranges()?;ranges.check_scope(&scope)?;Ok(ranges)
    }
    /// One attach per registered rank. Lookup and capability clone hold the
    /// scheduler lock briefly; CUDA export occurs only after releasing it.
    pub fn export_native_producer(&self,owner:OwnerToken,request:u64,operation:u64,
        participant:RankComponent,channel:UnixStream)->Result<DeviceIpcDescriptor> {
        let events={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,operation)?;
            let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            job.pending.as_ref().and_then(|p|p.plan.native_events())
                .ok_or_else(||DataFlowError::Stale("native producer no longer attachable".into()))?
        };
        events.export(participant,channel)
    }
    pub fn borrow_native_produced(&self,owner:OwnerToken,request:u64,operation:u64)->Result<Arc<StagedRankPages>> {
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        let state=self.shared.state.lock();let id=requests::operation_job(&state,owner,request,operation)?;
        let pages=state.jobs[&id].produced()?;
        if !Arc::ptr_eq(&scope,&pages.scope) {return Err(DataFlowError::Stale("produced request scope".into()));}
        Ok(pages)
    }
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,pending)=wave.pop().unwrap();let WorkPlan::Producer(work)=&pending.plan else {unreachable!()};
    let diagnostic_point=if crate::diagnostics::enabled() {
        let state=shared.state.lock();requests::diagnostic_point(&state,id)
    } else {None};
    let diagnostic=diagnostic_point.as_ref().map(crate::diagnostics::Point::identity);
    if let Some(point)=diagnostic_point {point.record("mm.producer.run_begin",true);}
    let identity=diagnostic.unwrap_or_default();
    let run_timer=crate::diagnostics::Timer::wall(identity.request,identity.operation,"mm.producer.run");
    let result=omni_native_runtime::task::catch_unwind(async {
        let started=Instant::now();
        let begin_mono=crate::util::monotonic_ns();
        let take_timer=crate::diagnostics::Timer::wall(identity.request,identity.operation,"mm.producer.take");
        let mut completed=work.completed.lock().await;
        if completed.is_none() {*completed=work.events.take()?;}
        let taken=Instant::now();
        take_timer.finish(true);
        let ranks=completed.as_mut().ok_or_else(||DataFlowError::Stale("native ranks already consumed".into()))?;
        work.scope.check()?;
        let seal=work.pages.get().ok_or_else(||DataFlowError::Stale("producer identity not sealed".into()))?;
        if seal.freeze {
            let ranges=ranks.freeze_for_transfer()?;
            if !shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {return Err(DataFlowError::Cancelled);}
            completed.take();
            return Ok(Outcome::NativeRangesFrozen(ranges));
        }
        shared.store.retain_request_pages(&work.scope,&seal.pages)?;
        if let Err(err) = shared.store.protect_request_published_pages(&work.scope, &seal.pages) {
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.producer.protect_err] request={} pages={} err={err}", work.scope.request(), seal.pages.len());
            }
        }
        let stage_timer=crate::diagnostics::Timer::wall(identity.request,identity.operation,"mm.producer.stage");
        let stage_result=if !seal.local_only_pages.is_empty() {
            ranks.stage_with_local_pages_and_tokens_gated_with_diagnostics(&shared.store,seal.pages.clone(),seal.indices.as_deref(),&seal.local_only_pages,seal.actual_end_tokens,|| {
                if shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {Ok(())} else {Err(DataFlowError::Cancelled)}
            },diagnostic).await
        } else {
            ranks.stage_with_tokens_gated_with_diagnostics(&shared.store,seal.pages.clone(),seal.indices.as_deref(),work.staging,seal.actual_end_tokens,|| {
                if shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {Ok(())} else {Err(DataFlowError::Cancelled)}
            },diagnostic).await
        };
        stage_timer.finish(stage_result.is_ok());
        let pages=Arc::new(stage_result?);
        if shared.store.external_kv().is_some_and(|ext| {
            ext.config().write_policy == crate::memory::ExternalKvWritePolicy::OnRequestFinish
        }) {
            shared.store.record_request_external_kv_candidates(
                work.scope.owner(),
                work.scope.request(),
                &pages.rows,
                &seal.local_only_pages,
            );
        }
        let staged_at=Instant::now();
        if std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"))
            && !seal.pages.is_empty() {
            eprintln!("[ttft.v2.producer.stage] request={} job={} begin_mono={} seal_to_run_ms={:.3} take_ms={:.3} stage_ms={:.3} total_run_ms={:.3} pages={} staging={}",
                work.scope.request(),id,begin_mono,work.sealed_at.get().map(|at|started.duration_since(*at).as_secs_f64()*1000.0).unwrap_or(0.0),
                taken.duration_since(started).as_secs_f64()*1000.0,staged_at.duration_since(taken).as_secs_f64()*1000.0,
                staged_at.duration_since(started).as_secs_f64()*1000.0,seal.pages.len(),work.staging);
        }
        completed.take();*work.retry.lock()=(None,0);
        work.result.set(pages.clone()).map_err(|_|DataFlowError::Stale("native result already installed".into()))?;
        Ok(Outcome::NativeProduced(pages))
    }).await.unwrap_or_else(|_|Err(DataFlowError::Quarantined("native staging unwound".into())));
    run_timer.finish(result.is_ok());
    let (event,outcome)=match result {
        Ok(outcome)=>(Event::CommitConfirmed,Some(outcome)),
        Err(DataFlowError::Busy(_))=>{
            let mut retry=work.retry.lock();retry.0=Some(Instant::now()+Duration::from_millis((10u64<<retry.1.min(7)).min(1000)));
            retry.1=retry.1.saturating_add(1);(Event::CapacityUnavailable,None)
        },
        Err(error)=>(if matches!(error,DataFlowError::Quarantined(_)){Event::CompletionUnknown}else{Event::AbortConfirmed},Some(Outcome::from_error(error))),
    };
    vec![(id,pending,event,outcome)]
}

#[cfg(test)]
#[path="request_writer_tests.rs"]
mod request_writer_tests;

impl PhysicalTransfers {
    fn submit_context_fence(&self,owner:OwnerToken,request:u64,operation:u64,parent_operation:u64,
        plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool,joined_completion:bool,
        serving:Vec<(u64,ServingBorrow)>,context:PublicationContextLane)->Result<Vec<OperationReport>> {
        let (affiliation,preloaded_parent,preloaded_scope)={
            let state=self.shared.state.lock();
            self.check_owner(&state,owner)?;
            let affiliation=requests::publication_context::validate_publication_submitter_locked(&state,context,&plan.ranks)?;
            let parent=(||->Result<Arc<ProducerWork>> {
                let id=requests::operation_job(&state,owner,request,parent_operation)?;let job=&state.jobs[&id];
                if job.cancelled() {return Err(DataFlowError::Cancelled);}
                let Some(WorkPlan::Producer(parent))=job.pending.as_ref().map(|p|&p.plan) else {
                    return Err(DataFlowError::Stale("publication original parent absent".into()));
                };
                let coverage=parent.request_coverage.as_ref().ok_or_else(||DataFlowError::Invalid("publication parent authority".into()))?;
                if parent.allocation_operation!=plan.allocation_operation || parent.staging!=staging || plan.ranks.iter().any(|rank|
                    !coverage.iter().any(|held|held.participant==rank.participant && held.branch==rank.branch
                        && rank.indices.iter().all(|index|held.indices.contains(index)))) {
                    return Err(DataFlowError::Invalid("publication exceeds original parent geometry".into()));
                }
                Ok(parent.clone())
            })();
            let scope=self.try_existing_request_scope_locked(&state,owner,request);
            (affiliation,parent,scope)
        };
        // Replay includes affiliation. All original parent/geometry and serving
        // checks still run on first admission; final scheduler lock checks close.
        self.submit_request_work_with_scope(owner,request,"publication_context_fence_v1",serving,true,
            vec![(operation,(affiliation,parent_operation,joined_completion,staging,plan))],|mut items,existing_scope| {
                let (_,(context,parent_operation,joined_completion,staging,plan))=items.pop().unwrap();
                let parent=preloaded_parent?;
                let _admission=parent.submission_lane.lock();
                let pending=self.prepare_native_producer_work_with_scope(owner,request,plan,refs,staging,false,
                    Some((parent_operation,parent.clone(),joined_completion)),None,existing_scope.or(preloaded_scope))?;
                let WorkPlan::Producer(work)=&pending.plan else {unreachable!()};
                work.publication_context.set(context).map_err(|_|DataFlowError::Invalid("publication context already bound".into()))?;
                Ok(vec![pending])
            })
    }
}

pub(crate) struct SelectedContextPublication {
    pub producers:Vec<u64>,seals:Vec<(u64,Vec<PageIdentity>,Vec<usize>)>,
    reference:PublicationContextRef,
    pub ranges:Vec<(u64,Vec<PublicationRange>)>,
}
impl SelectedContextPublication {
    /// The complete selection was bounded and authorized by the original
    /// context, not by a wire frame. Preserve atomic seal validation across all
    /// its producers; the smaller public seal-batch limit applies only to RPCs.
    pub(crate) fn seal(self,transfers:&PhysicalTransfers)->Result<(Vec<u64>,Vec<(u64,Vec<PublicationRange>)>)> {
        Self::seal_all(vec![self],transfers)
    }
    /// Multi-allocation joints validate every selection before sealing any
    /// producer. All parts retain the same original context authority.
    pub(crate) fn seal_all(parts:Vec<Self>,transfers:&PhysicalTransfers)->Result<(Vec<u64>,Vec<(u64,Vec<PublicationRange>)>)> {
        let Some(first)=parts.first() else {return Ok((vec![],vec![]));};
        let reference=first.reference;
        if parts.iter().any(|part|part.reference!=reference) {
            return Err(DataFlowError::Invalid("joint selections differ from original publication context".into()));
        }
        let mut producers=Vec::new();let mut ranges=Vec::new();let mut seals=Vec::new();
        for part in parts {
            producers.extend(part.producers);ranges.extend(part.ranges);
            seals.extend(part.seals.into_iter().map(|(id,pages,indices)|(id,pages,Some(indices),std::collections::HashSet::new())));
        }
        transfers.seal_native_producers_inner(reference.owner,reference.request,seals)?;
        Ok((producers,ranges))
    }
}
impl PhysicalTransfers {
    pub(crate) fn seal_context_publications(&self,parts:Vec<SelectedContextPublication>)
        ->Result<(Vec<u64>,Vec<(u64,Vec<PublicationRange>)>)> {
        SelectedContextPublication::seal_all(parts,self)
    }
    /// Select from original admitted jobs; the caller supplies content geometry,
    /// never a producer receipt roster. This is not a completion observation.
    pub(crate) fn select_context_publication(&self,reference:PublicationContextRef,allocation:u64,group:Option<u64>,
        selections:&[RankSelection],pages:&[PageIdentity],start:u64,end:u64)->Result<SelectedContextPublication> {
        self.select_context_publication_with_lane(reference,None,allocation,group,selections,pages,start,end)
    }
    fn select_context_publication_with_lane(&self,reference:PublicationContextRef,submitter_lane:Option<u32>,allocation:u64,group:Option<u64>,
        selections:&[RankSelection],pages:&[PageIdentity],start:u64,end:u64)->Result<SelectedContextPublication> {
        use std::collections::{HashMap,HashSet};
        let mut requested=HashMap::with_capacity(pages.len());let mut content=pages.iter();
        for selection in selections {for index in &selection.indices {
            let page=content.next().ok_or_else(||DataFlowError::Invalid("publication pages/selection cardinality".into()))?;
            page.validate()?;
            if requested.insert((selection.participant,selection.branch,*index),page.clone()).is_some() {
                return Err(DataFlowError::Invalid("duplicate publication slot".into()));
            }
        }}
        if requested.is_empty() || content.next().is_some() || requested.len()>65_536 {
            return Err(DataFlowError::Invalid("publication context content bounds".into()));
        }
        let state=self.shared.state.lock();self.check_owner(&state,reference.owner)?;
        if let Some(lane)=submitter_lane {
            requests::publication_context::validate_publication_submitter_locked(
                &state,PublicationContextLane {owner:reference.owner,request:reference.request,context:reference.context,lane},selections)?;
        }
        let operations=requests::publication_operation_jobs(&state,reference.owner,reference.request)?;
        let mut claimed=HashSet::with_capacity(requested.len());let mut chosen=SelectedContextPublication {reference,producers:vec![],seals:vec![],ranges:vec![]};
        for (operation,id) in &operations {
            let job=&state.jobs[id];
            let Some(attachment)=job.publication_context.as_ref().filter(|a|a.belongs_to(reference)) else {continue;};
            if job.allocation_parent!=Some(allocation) || attachment.selections.is_empty() {continue;}
            if job.publication_batch.as_ref().is_some_and(|binding|Some(binding.operation)!=group) {continue;}
            let mut selected_indices=Vec::new();
            let mut keys=Vec::new();
            let mut flat_index=0usize;
            for selection in &attachment.selections {
                for &index in &selection.indices {
                    let key=(selection.participant,selection.branch,index);
                    if requested.contains_key(&key) {
                        selected_indices.push(flat_index);
                        keys.push(key);
                    }
                    flat_index+=1;
                }
            }
            if keys.is_empty() {continue;}
            let selections=attachment.selections.iter().map(|selection|RankSelection {participant:selection.participant,branch:selection.branch,indices:selection.indices.iter().copied().filter(|index|requested.contains_key(&(selection.participant,selection.branch,*index))).collect()}).collect::<Vec<_>>();
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            if keys.iter().any(|key|!claimed.insert(*key)) {return Err(DataFlowError::Invalid("ambiguous original producers for publication slots".into()));}
            let ranges=requests::publication_context::content_ranges_locked(&state,reference,
                PublicationAllocation {request:reference.request,operation:allocation},&selections,&attachment.slots,start,end)?;
            let domain_set:std::collections::HashSet<(u32,&str,&str)>=ranges.iter()
                .map(|range|(range.domain.rank,range.domain.resource.as_str(),range.domain.component.as_str())).collect();
            for key in &keys {let page=&requested[key];if !domain_set.contains(&(key.0.rank,page.parameter.as_ref(),page.component.as_ref())) {return Err(DataFlowError::Invalid("publication content identity differs from canonical allocation domain".into()));}}
            chosen.producers.push(*operation);
            chosen.seals.push((*operation,keys.iter().map(|key|requested[key].clone()).collect(),selected_indices));
            chosen.ranges.push((*operation,ranges));
        }
        if claimed.len()!=requested.len() {return Err(DataFlowError::Busy("publication content has unsubmitted original producer slots".into()));}
        chosen.producers.sort_unstable();chosen.seals.sort_by_key(|row|row.0);chosen.ranges.sort_by_key(|row|row.0);
        Ok(chosen)
    }
    pub fn submit_context_publication(&self,reference:PublicationContextRef,lane:u32,allocation:u64,group:u64,
        selections:Vec<RankSelection>,pages:Vec<PageIdentity>,start:u64,end:u64,freeze:bool)->Result<Vec<OperationReport>> {
        self.submit_context_publication_scoped(reference,lane,allocation,group,selections,pages,start,end,freeze,Vec::new())
    }
    pub fn submit_context_publication_scoped(&self,reference:PublicationContextRef,lane:u32,allocation:u64,group:u64,
        selections:Vec<RankSelection>,pages:Vec<PageIdentity>,start:u64,end:u64,freeze:bool,local_only_pages:Vec<u64>)->Result<Vec<OperationReport>> {
        if freeze {return Err(DataFlowError::Invalid("content publication cannot use transfer-only freeze".into()));}
        let chosen=self.select_context_publication_with_lane(reference,Some(lane),allocation,Some(group),&selections,&pages,start,end)?;
        // Existing ordering is deliberate: group admission precedes immutable
        // seals. A later failure preserves the original job for replay/cancel.
        let mut reports=self.collect_native_producers(reference.owner,reference.request,group,allocation,chosen.producers.clone())?;
        let local_set:std::collections::HashSet<u64>=local_only_pages.into_iter().collect();
        let producer_reports=self.attach_and_seal_context_producers(reference,chosen,&local_set,Some(end))?;
        reports.extend(producer_reports);
        Ok(reports)
    }
    fn attach_and_seal_context_producers(&self,reference:PublicationContextRef,chosen:SelectedContextPublication,local_only_pages:&std::collections::HashSet<u64>,actual_end_tokens:Option<u64>)->Result<Vec<OperationReport>> {
        let owner=reference.owner;let request=reference.request;
        let mut items:Vec<(u64,Vec<PageIdentity>,Option<Vec<usize>>)>=chosen.seals.into_iter()
            .map(|(id,pages,indices)|(id,pages,Some(indices))).collect();
        for (_,pages,_) in &items {for page in pages {page.validate()?;}}
        items.sort_unstable_by_key(|(id,_,_)|*id);
        if items.windows(2).any(|pair|pair[0].0==pair[1].0) {
            return Err(DataFlowError::Invalid("duplicate producer seal".into()));
        }
        let producers={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            items.iter().map(|(operation,_,_)| {
                let id=requests::operation_job(&state,owner,request,*operation)?;
                Ok(match state.jobs[&id].pending.as_ref().map(|pending|&pending.plan) {
                    Some(WorkPlan::Producer(work))=>Some(work.clone()),_=>None,
                })
            }).collect::<Result<Vec<_>>>()?
        };
        let _admissions=producers.iter().flatten().map(|producer|producer.submission_lane.lock()).collect::<Vec<_>>();
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        // Validate content attachments before mutating any attachment or seal.
        for (operation,ranges) in &chosen.ranges {
            requests::publication_context::validate_content_locked(&state,reference,*operation,ranges)?;
        }
        let mut pending=Vec::with_capacity(items.len());
        for (operation,pages,indices) in &items {
            let id=requests::operation_job(&state,owner,request,*operation)?;
            let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            let work=match job.pending.as_ref().map(|p|&p.plan) {
                Some(WorkPlan::Producer(work))=>work.clone(),
                _=>{
                    let produced=job.produced()?;
                    let selection=indices.clone().unwrap_or_else(||(0..produced.granted_count).collect());
                    if produced.selection!=selection || !produced.rows.iter().map(|row|&row.0).eq(pages.iter()) {
                        return Err(DataFlowError::Stale("producer identity already committed".into()));
                    }
                    pending.push(None);continue;
                },
            };
            if indices.as_ref().map_or(pages.len()!=work.page_count,|indices|indices.len()!=pages.len() || indices.windows(2).any(|w|w[0]>=w[1]) || indices.last().is_some_and(|i|*i>=work.page_count)) {
                return Err(DataFlowError::Invalid("producer seal coverage".into()));
            }
            if let Some(previous)=work.pages.get() {
                if previous.freeze || previous.local_only_pages!=*local_only_pages || previous.pages!=*pages || previous.indices!=*indices {
                    return Err(DataFlowError::Stale("producer identity already sealed".into()));
                }
            }
            pending.push(Some(work));
        }
        for (operation,ranges) in chosen.ranges {
            requests::publication_context::attach_content_locked(&mut state,reference,operation,ranges)?;
        }
        for ((_,pages,indices),work) in items.into_iter().zip(pending) {
            if let Some(work)=work {
                work.sealed_at.get_or_init(Instant::now);
                if work.pages.get().is_none() {
                    assert!(work.pages.set(ProducerSeal {freeze:false,local_only_pages:local_only_pages.clone(),pages,indices,actual_end_tokens}).is_ok(),"producer seal changed under scheduler lock");
                }
            }
        }
        let mut reports=Vec::with_capacity(chosen.producers.len());
        for operation in chosen.producers {
            let id=requests::operation_job(&state,owner,request,operation)?;
            reports.push(OperationReport {operation,status:state.jobs[&id].status()});
        }
        drop(state);
        for producer in producers.iter().flatten() {producer.events.notify();}
        self.shared.events.notify();
        Ok(reports)
    }
}

impl PhysicalTransfers {
    /// Ordinary directly attached writers share the same context admission as
    /// delegated fences. Only their existing transport completion differs.
    pub(crate) fn submit_context_native_producer(&self,owner:OwnerToken,request:u64,operation:u64,
        plan:ProducerPlan,refs:Arc<GlobalRequestRefs>,staging:bool,serving:Option<ServingBorrow>,
        context:PublicationContextLane)->Result<Vec<OperationReport>> {
        if context.owner!=owner || context.request!=request || !plan.pages.is_empty() {
            return Err(DataFlowError::Invalid("context native producer requires original request and deferred content".into()));
        }
        let affiliation=self.validate_publication_submitter(context,&plan.ranks)?;
        self.submit_request_work_serving(owner,request,"publication_context_native_producer",serving.into_iter().map(|binding|(operation,binding)).collect(),
            vec![(operation,(affiliation,staging,plan))],|mut items| {
                let (_,(reference,staging,plan))=items.pop().unwrap();
                let pending=self.prepare_native_producer_work(owner,request,plan,refs,staging,false,None,None)?;
                let WorkPlan::Producer(work)=&pending.plan else {unreachable!()};
                work.publication_context.set(reference).map_err(|_|DataFlowError::Invalid("publication context already bound".into()))?;
                Ok(vec![pending])
            })
    }
}
