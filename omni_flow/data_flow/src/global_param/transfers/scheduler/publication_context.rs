//! Per-invocation publication coverage in the original Request.producers slot.
//! Jobs remain the only execution/physical-completion authority. This registry
//! contains immutable schema, submission closure and one final receipt only.
use super::*;
use crate::global_param::limits::{
    DEFAULT_INVENTORY_LIMIT as MAX_PUBLICATION_ALLOCATIONS,
    DEFAULT_INVENTORY_LIMIT as MAX_PUBLICATION_LANES,
    MAX_PUBLICATION_GEOMETRY_ROWS,
    REQUEST_OPERATION_LIMIT as MAX_PUBLICATION_DOMAINS,
};
const MAX_PUBLICATION_NAME_BYTES: usize = 1024;

#[path = "publication_geometry.rs"]
mod geometry;
pub use geometry::PublicationSlotRange;
use geometry::{
    project_borrowed_slot_domains, slot_domain_key};
#[cfg(test)]
use geometry::project_slot_domains;
#[cfg(test)]
use geometry::{merge_preparation_geometry, same_slot_domain};

#[derive(Clone,Debug,PartialEq,Eq,PartialOrd,Ord,Hash,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationDomain {
    pub kind:PublicationKind,pub resource:String,pub component:String,pub rank:u32,
    pub identity:Option<PublicationIdentity>}
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord,Hash,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum PublicationKind {Kv,History}
#[derive(Clone,Debug,PartialEq,Eq,PartialOrd,Ord,Hash,Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum PublicationIdentity {
    Session {epoch:u64,instance:u64,id:u64,version:u64},
    Request {owner_id:u64,owner_epoch:u64,request:u64,context:u64}}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationAllocationExpectation {pub allocation:PublicationAllocation,pub ranges:Vec<PublicationRange>}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationRange {pub domain:PublicationDomain,pub start:u64,pub end:u64}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationLane {pub lane:u32,pub domains:Vec<PublicationDomain>}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationContextDeclaration {pub lanes:Vec<PublicationLane>,pub allocations:Vec<PublicationAllocation>}
#[derive(Clone,Debug,Serialize)]
pub(crate) enum PublicationContextAdmission {
 Create {context:u64,declaration:PublicationContextDeclaration},
 Join {lane:PublicationContextLane,allocations:Vec<PublicationAllocation>}}
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord,Hash,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationAllocation {pub request:u64,pub operation:u64}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationContextLane {pub owner:OwnerToken,pub request:u64,pub context:u64,pub lane:u32}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationContextRef {pub owner:OwnerToken,pub request:u64,pub context:u64}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct PublicationCompletion {
    pub context:PublicationContextRef,pub ranges:Vec<PublicationRange>,#[serde(default)] pub expected_allocations:Vec<PublicationAllocationExpectation>,
    pub published:bool,pub drained:bool,pub cancelled:bool,pub failed_operations:Vec<(u64,u64)>,pub failed_lanes:Vec<u32>}
struct ContextIdentity {scope:Arc<RequestScope>,id:u64,declaration:PublicationContextDeclaration}
/// Not deserializable. Only an original registered preparation can produce it.
#[derive(Clone)]
pub(crate) struct PublicationContextHandle(Arc<ContextIdentity>);
impl PublicationContextHandle {
    pub(crate) fn reference(&self)->PublicationContextRef {
        PublicationContextRef {owner:self.0.scope.owner(),request:self.0.scope.request(),context:self.0.id}
    }
}
pub(in crate::global_param::transfers) struct WriterContext {
    identity:Arc<ContextIdentity>,allocations:Vec<PublicationAllocation>,canonical:Option<PublicationContextDeclaration>,sealed:BTreeMap<u32,bool>,
    expected:Option<Vec<PublicationRange>>,expected_allocations:Option<Vec<PublicationAllocationExpectation>>,completion:Option<PublicationCompletion>,terminal_error:Option<String>,cancel_requested:bool,
    retired_coverage:Vec<(Option<PublicationAllocation>,PublicationRange)>,retired_failure:Option<(u64,u64)>,retired_cancelled:bool}
pub(in crate::global_param::transfers) struct PublicationAttachment {
    submission_lanes:Vec<u32>,
    members:Vec<u64>,
    pub(in crate::global_param::transfers) selections:Vec<crate::global_param::request_refs::RankSelection>,
    pub(in crate::global_param::transfers) slots:Vec<PublicationSlotRange>,
    context:PublicationContextHandle,lane:u32,allocation:Option<PublicationAllocation>,ranges:Vec<PublicationRange>,
    // A physical-only job is awaited but contributes no publication evidence.
    physical_only:bool}
// Snapshot retirement retains proof geometry, never resource owners or a
// second completion ledger. Discard only contexts already completed in the
// original registry, and merge intervals only for the same original slot.
pub(in crate::global_param::transfers) fn compact_sequence_slots(state:&State,
    mut rows:Vec<(PublicationContextRef,PublicationSlotRange)>)->Result<Vec<(PublicationContextRef,PublicationSlotRange)>> {
    rows.retain(|(reference,slot)|slot.range.start<slot.range.end
        && context(state,*reference).is_ok_and(|value|value.completion.is_none()));
    let reference_key=|r:PublicationContextRef|(r.owner.id,r.owner.epoch,r.request,r.context);
    rows.sort_by(|a,b|reference_key(a.0).cmp(&reference_key(b.0))
        .then_with(||slot_domain_key(&a.1).cmp(&slot_domain_key(&b.1)))
        .then_with(||a.1.range.domain.identity.cmp(&b.1.range.domain.identity))
        .then_with(||(a.1.range.start,a.1.range.end).cmp(&(b.1.range.start,b.1.range.end))));
    let mut merged:Vec<(PublicationContextRef,PublicationSlotRange)>=Vec::new();
    for (reference,slot) in rows {
        if let Some((_,last))=merged.last_mut().filter(|(r,last)|*r==reference
            && slot_domain_key(last)==slot_domain_key(&slot)
            && last.range.domain.identity==slot.range.domain.identity && slot.range.start<=last.range.end) {
            last.range.end=last.range.end.max(slot.range.end);
        }else {merged.push((reference,slot));}
    }
    if merged.len()>MAX_PUBLICATION_GEOMETRY_ROWS {return Err(DataFlowError::Exhausted("resources publication ancestry slots".into()));}
    Ok(merged)
}
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}
fn canonical_declaration(mut value:PublicationContextDeclaration)->Result<PublicationContextDeclaration> {
    if value.lanes.is_empty() || value.lanes.len()>MAX_PUBLICATION_LANES {return Err(invalid("publication lane bounds"));}
    value.allocations.sort();
    if value.allocations.len()>MAX_PUBLICATION_ALLOCATIONS || value.allocations.iter().any(|a|a.request==0 || a.operation==0)
        || value.allocations.windows(2).any(|a|a[0]==a[1]) {return Err(invalid("publication allocation bindings"));}
    value.lanes.sort_by_key(|lane|lane.lane);
    if value.lanes.windows(2).any(|rows|rows[0].lane==rows[1].lane) {return Err(invalid("duplicate publication lane"));}
    let mut total=0usize;
    for lane in &mut value.lanes {
        lane.domains.sort();
        if lane.domains.is_empty() || lane.domains.windows(2).any(|rows|rows[0]==rows[1]) {return Err(invalid("publication lane domains"));}
        total=total.saturating_add(lane.domains.len());
        if total>MAX_PUBLICATION_DOMAINS || lane.domains.iter().any(|domain|
            [&domain.resource,&domain.component].iter().any(|value|value.is_empty() || value.len()>MAX_PUBLICATION_NAME_BYTES || value.contains('\0'))) {
            return Err(invalid("publication domain identity bounds"));
        }
    }
    Ok(value)
}
fn context_record<'a>(state:&'a State,reference:PublicationContextRef)->Result<(&'a requests::Request,&'a WriterContext)> {
    let owner=state.owners.get(&reference.owner.id).ok_or_else(||DataFlowError::NotFound("publication owner".into()))?;
    let record=owner.requests.get(&reference.request).ok_or_else(||DataFlowError::NotFound("publication request".into()))?;
    let value=record.producers.as_ref().and_then(|registry|registry.contexts.iter().find(|context|context.identity.id==reference.context))
        .ok_or_else(||DataFlowError::NotFound("publication context".into()))?;
    if value.identity.scope.owner()!=reference.owner || value.identity.id!=reference.context {return Err(DataFlowError::Stale("publication context incarnation".into()));}
    Ok((record,value))
}
fn context(state:&State,reference:PublicationContextRef)->Result<&WriterContext> {
    context_record(state,reference).map(|(_,value)|value)
}
fn context_mut<'a>(state:&'a mut State,reference:PublicationContextRef)->Result<&'a mut WriterContext> {
    context(state,reference)?;
    Ok(state.owners.get_mut(&reference.owner.id).unwrap().requests.get_mut(&reference.request).unwrap()
        .producers.as_mut().unwrap().contexts.iter_mut().find(|context|context.identity.id==reference.context).unwrap())
}
/// Stage while holding original scheduler state; commit alongside preparation.
/// No scope, participant or result is inserted before the final commit.
pub(in crate::global_param::transfers) struct StagedPublicationContext {reference:PublicationContextRef,value:WriterContext}
impl StagedPublicationContext {
    pub(in crate::global_param::transfers) fn commit(self,state:&mut State) {
        let record=state.owners.get_mut(&self.reference.owner.id).unwrap().requests.get_mut(&self.reference.request).unwrap();
        if let Some(registry)=&mut record.producers {
            registry.context_high=self.reference.context;registry.contexts.push(self.value);
        }else{record.producers=Some(producers::Registry::with_context(self.value));}
    }
}
impl PhysicalTransfers {
    pub(in crate::global_param::transfers) fn stage_publication_context_locked(&self,state:&State,scope:Arc<RequestScope>,id:u64,
        declaration:PublicationContextDeclaration)->Result<(PublicationContextHandle,Option<StagedPublicationContext>)> {
        self.check_owner(state,scope.owner())?;scope.check()?;
        if state.stopping {return Err(DataFlowError::Stopping);}
        if id==0 {return Err(invalid("publication context identity"));}
        let declaration=canonical_declaration(declaration)?;
        let record=state.owners[&scope.owner().id].requests.get(&scope.request()).ok_or_else(||DataFlowError::NotFound("publication scope".into()))?;
        if record.cancelled || record.releasing || record.released || record.scope.as_ref().is_none_or(|original|!Arc::ptr_eq(original,&scope)) {
            return Err(DataFlowError::Cancelled);
        }
        if let Some(registry)=&record.producers {
            if let Some(existing)=registry.contexts.iter().find(|value|value.identity.id==id) {
                if existing.identity.declaration!=declaration {return Err(invalid("publication context replay differs"));}
                return Ok((PublicationContextHandle(existing.identity.clone()),None));
            }
            if id<=registry.context_high {return Err(DataFlowError::Stale("publication context retired or out of order".into()));}
            if registry.contexts.len()>=self.shared.limits.max_records {return Err(DataFlowError::Exhausted("publication contexts awaiting retirement".into()));}
        }
        let canonical=declaration.lanes.iter().flat_map(|lane|&lane.domains).all(|domain|domain.identity.is_some()).then(||declaration.clone());
        let identity=Arc::new(ContextIdentity {scope,id,declaration});
        let handle=PublicationContextHandle(identity.clone());let reference=handle.reference();
        Ok((handle,Some(StagedPublicationContext {reference,value:WriterContext {allocations:identity.declaration.allocations.clone(),identity,canonical,sealed:BTreeMap::new(),expected:None,expected_allocations:None,completion:None,terminal_error:None,cancel_requested:false,retired_coverage:vec![],retired_failure:None,retired_cancelled:false}})))
    }
    /// Internal preparation adapter only. External RPC cannot mint a context
    /// with fabricated session/version/domain evidence.
    pub(crate) fn register_publication_context(&self,scope:Arc<RequestScope>,id:u64,declaration:PublicationContextDeclaration)->Result<PublicationContextHandle> {
        let mut state=self.shared.state.lock();
        reclaim_completed_contexts(&mut state,scope.owner(),scope.request());
        let (handle,stage)=self.stage_publication_context_locked(&state,scope,id,declaration)?;
        if let Some(stage)=stage {stage.commit(&mut state);}
        Ok(handle)
    }
    /// Bind canonical source identity after the original source operation has
    /// executed. Only native preparation adapters call this, never a wire body.
    pub(crate) fn bind_publication_context(&self,handle:&PublicationContextHandle,canonical:PublicationContextDeclaration)->Result<()> {
        let canonical=canonical_declaration(canonical)?;
        if canonical.lanes.iter().flat_map(|lane|&lane.domains).any(|domain|domain.identity.is_none()) {
            return Err(invalid("canonical publication source identity absent"));
        }
        let mut state=self.shared.state.lock();self.check_owner(&state,handle.0.scope.owner())?;
        let value=context_mut(&mut state,handle.reference())?;handle.0.scope.check()?;
        if !Arc::ptr_eq(&value.identity,&handle.0) {return Err(DataFlowError::Stale("publication source capability changed".into()));}
        let mut geometry=canonical.clone();
        for lane in &mut geometry.lanes {for domain in &mut lane.domains {domain.identity=None;}lane.domains.sort();}
        let mut declared=value.identity.declaration.clone();
        for lane in &mut declared.lanes {for domain in &mut lane.domains {domain.identity=None;}lane.domains.sort();}
        geometry.allocations.clear();declared.allocations.clear();
        if geometry!=declared {return Err(invalid("publication source binding changed declared geometry"));}
        if let Some(original)=&value.canonical {if original!=&canonical {return Err(DataFlowError::Stale("publication source binding changed".into()));}}
        else {value.canonical=Some(canonical);}
        Ok(())
    }
    pub(crate) fn publication_context_handle(&self,reference:PublicationContextRef)->Result<PublicationContextHandle> {
        let state=self.shared.state.lock();self.check_owner(&state,reference.owner)?;
        let value=context(&state,reference)?;value.identity.scope.check()?;
        Ok(PublicationContextHandle(value.identity.clone()))
    }
    pub(crate) fn publication_context_declaration(&self,reference:PublicationContextRef)->Result<PublicationContextDeclaration> {
        let state=self.shared.state.lock();self.check_owner(&state,reference.owner)?;
        context(&state,reference)?.canonical.clone().ok_or_else(||DataFlowError::Busy("publication source binding incomplete".into()))
    }
    pub fn seal_publication_lane(&self,reference:PublicationContextRef,lane:u32,failed:bool)->Result<()> {
        let mut state=self.shared.state.lock();self.check_owner(&state,reference.owner)?;
        let value=context_mut(&mut state,reference)?;
        value.identity.scope.check()?;
        if !value.identity.declaration.lanes.iter().any(|registered|registered.lane==lane) {return Err(invalid("unregistered publication lane"));}
        if let Some(prior)=value.sealed.get(&lane) {if *prior!=failed {return Err(invalid("publication lane terminal changed"));}}
        value.sealed.insert(lane,failed);
        let ids=if failed {context_operation_jobs(&state,reference)?.into_iter().map(|(_,id)|id).collect::<Vec<_>>()}else{vec![]};
        let retired=cancel_jobs(&mut state,&ids);drop(state);retired.dispose(&self.shared);self.shared.events.notify();Ok(())
    }
    pub async fn finish_publications(&self,reference:PublicationContextRef,expected:Vec<PublicationRange>,failed:bool)->Result<PublicationCompletion> {
        self.finish_publications_with_cancel(reference,expected,failed,false).await
    }
/// Final controller declaration for this invocation, after every accepted
/// scheduler round's original terminal ACK. Each ACK must close its exact
/// worker mount under the submission mutex and join all accepted submission
/// Futures, including tasks which have not yet sent their MM RPC. A later
/// round must not exist once this method is called. Thus one final call may
/// close the complete fixed roster without per-round/per-worker seal RPCs.
/// This closure declaration is not publication or physical-IO success:
/// original Jobs, retired evidence and independent expected ranges decide
/// that below. Failed/Unknown ACKs must be passed as failure/cancellation;
/// they never permit treating unconfirmed physical effects as drained.
    pub async fn finish_publications_with_cancel(&self,reference:PublicationContextRef,expected:Vec<PublicationRange>,failed:bool,cancelled:bool)->Result<PublicationCompletion> {
        self.finish_publications_with_allocation_expectations(reference,expected,vec![],failed,cancelled).await
    }
    pub async fn finish_publications_with_allocation_expectations(&self,reference:PublicationContextRef,mut expected:Vec<PublicationRange>,mut expected_allocations:Vec<PublicationAllocationExpectation>,failed:bool,cancelled:bool)->Result<PublicationCompletion> {
        for item in &mut expected_allocations {item.ranges.sort_by(|a,b|(&a.domain,a.start,a.end).cmp(&(&b.domain,b.start,b.end)));}
        expected_allocations.sort_by_key(|item|item.allocation);
        expected.sort_by(|a,b|(&a.domain,a.start,a.end).cmp(&(&b.domain,b.start,b.end)));
        loop {
            let observed=self.shared.events.observe();
            let mut cancelled_work=Disposals::default();
            let mut cancellation_changed=false;
            let ready=(|| -> Result<Option<PublicationCompletion>> {let mut state=self.shared.state.lock();self.check_owner(&state,reference.owner)?;
                let value=context_mut(&mut state,reference)?;
                validate_expected(value.canonical.as_ref().ok_or_else(||DataFlowError::Busy("publication context source binding incomplete".into()))?,&expected)?;
                validate_allocation_expectations(value,&expected_allocations)?;
                if let Some(original)=&value.expected_allocations {if original!=&expected_allocations {return Err(invalid("publication allocation expectations changed"));}}
                else {value.expected_allocations=Some(expected_allocations.clone());}
                if let Some(original)=&value.expected {if original!=&expected {return Err(invalid("publication finish expected ranges changed"));}}
                else {value.expected=Some(expected.clone());}
                if let Some(receipt)=&value.completion {return Ok(Some(receipt.clone()));}
                if let Some(error)=&value.terminal_error {return Err(DataFlowError::Stale(error.clone()));}
                value.cancel_requested|=cancelled;
                for lane in &value.identity.declaration.lanes {value.sealed.entry(lane.lane).and_modify(|prior| *prior |= failed).or_insert(failed);}
                let cancel=failed || value.cancel_requested;
                if cancel {let ids=context_operation_jobs(&state,reference)?.into_iter().map(|(_,id)|id).collect::<Vec<_>>();cancellation_changed=ids.iter().any(|id| {let job=&state.jobs[id];!job.cancelled() && job.accepts_cancellation()});cancelled_work=cancel_jobs(&mut state,&ids);cancellation_changed|=!cancelled_work.is_empty();}
                let ready=match project_completion(&state,reference,&expected) {
                    Err(DataFlowError::Stale(error))=>{context_mut(&mut state,reference)?.terminal_error=Some(error.clone());return Err(DataFlowError::Stale(error));},
                    result=>result?};
                if let Some(receipt)=&ready {context_mut(&mut state,reference)?.completion=Some(receipt.clone());}
                Ok(ready)})();
            // Release removed work outside the scheduler lock, then publish the
            // cancellation transition even when projection returned an error.
            // Do not notify on unchanged retries: that would wake our own wait.
            cancelled_work.dispose(&self.shared);
            if cancellation_changed {self.shared.events.notify();}
            let ready=ready?;
            if let Some(receipt)=ready {return Ok(receipt);}
            self.shared.events.wait_changed_async(observed).await;
        }
    }
}
fn validate_allocation_expectations(value:&WriterContext,expected:&[PublicationAllocationExpectation])->Result<()> {
    let canonical=value.canonical.as_ref().ok_or_else(||DataFlowError::Busy("publication source binding incomplete".into()))?;
    if expected.len()>65536 || expected.windows(2).any(|pair|pair[0].allocation==pair[1].allocation) {return Err(invalid("duplicate or excessive allocation expectations"));}
    if expected.iter().try_fold(0usize,|total,item|total.checked_add(item.ranges.len())).is_none_or(|total|total>65536) {return Err(invalid("total allocation expectation range bounds"));}
    for item in expected {
        if !value.allocations.contains(&item.allocation) || item.ranges.len()>65536 || item.ranges.iter().any(|range|range.start>range.end || !canonical.lanes.iter().any(|lane|lane.domains.contains(&range.domain))) {
            return Err(invalid("allocation expectation outside original context authority"));
        }
    }
    Ok(())
}
fn require_coverage(range:&PublicationRange,intervals:impl Iterator<Item=(u64,u64)>)->Result<()> {
    let mut intervals=intervals.collect::<Vec<_>>();intervals.sort_unstable();let mut cursor=range.start;
    for (start,end) in intervals {if start>cursor {break;}cursor=cursor.max(end);if cursor>=range.end {break;}}
    if cursor<range.end {return Err(DataFlowError::Stale(format!("allocation publication coverage gap {:?} [{cursor},{})",range.domain,range.end)));}Ok(())
}
fn allocation_evidence(attachment:&PublicationAttachment)->Vec<(Option<PublicationAllocation>,PublicationRange)> {
    if let Some(allocation)=attachment.allocation {return attachment.ranges.iter().cloned().map(|range|(Some(allocation),range)).collect();}
    // Joint geometry is retained on the original Job because its writers may
    // ACK first. Emit only scoped evidence when it fully covers the global row;
    // legacy/unscoped remnants still preserve the original global contract.
    let mut result=Vec::new();
    for range in &attachment.ranges {
        let first=result.len();
        for slot in &attachment.slots {
            if slot.range.domain==range.domain {let start=slot.range.start.max(range.start);let end=slot.range.end.min(range.end);
                if start<end {result.push((Some(slot.allocation),PublicationRange {domain:range.domain.clone(),start,end}));}
            }
        }
        if require_coverage(range,result[first..].iter().map(|(_,row)|(row.start,row.end))).is_err() {result.push((None,range.clone()));}
    }result

}
fn validate_expected(declaration:&PublicationContextDeclaration,expected:&[PublicationRange])->Result<()> {
    let domains: ahash::AHashSet<&PublicationDomain> = declaration.lanes.iter().flat_map(|lane|lane.domains.iter()).collect();
    if expected.len()>65536 || expected.iter().any(|range|range.start>range.end || !domains.contains(&range.domain))
        || expected.iter().map(|range|&range.domain).collect::<ahash::AHashSet<_>>()!=domains {
        return Err(invalid("expected publication domains/ranges must independently cover the complete declaration"));
    }
    Ok(())
}
/// Called by original producer/joint admission with a non-deserializable handle
/// borrowed from that preparation's original scope. Geometry/ranges must come
/// from the original MM descriptor, never from an observer's receipt list.
pub(in crate::global_param::transfers) fn prepare_attachment_locked(state:&State,handle:&PublicationContextHandle,lane:u32,
    allocation:PublicationAllocation,ranges:Vec<PublicationRange>,physical_only:bool)->Result<PublicationAttachment> {
    let value=context(state,handle.reference())?;handle.0.scope.check()?;
    if !Arc::ptr_eq(&value.identity,&handle.0) || value.completion.is_some() || value.sealed.contains_key(&lane) {
        return Err(DataFlowError::Stale("publication submission lane closed".into()));
    }
    if !value.allocations.contains(&allocation) {return Err(invalid("publication allocation is not bound to context"));}
    let canonical=value.canonical.as_ref().ok_or_else(||DataFlowError::Busy("publication source binding incomplete".into()))?;
    let domains=&canonical.lanes.iter().find(|item|item.lane==lane).ok_or_else(||invalid("publication lane absent"))?.domains;
    if ranges.len()>65536 || (physical_only && !ranges.is_empty()) || (!physical_only && ranges.is_empty())
        || ranges.iter().any(|range|range.start>=range.end || !domains.contains(&range.domain)) {
        return Err(invalid("publication coverage differs from original declared lane"));
    }
    Ok(PublicationAttachment {submission_lanes:vec![lane],members:vec![],slots:vec![],selections:vec![],context:handle.clone(),lane,allocation:Some(allocation),ranges,physical_only})
}
/// Final admission only; input was validated under this same scheduler lock.
pub(in crate::global_param::transfers) fn commit_attachment_locked(state:&mut State,job:u64,attachment:PublicationAttachment) {
    assert!(state.jobs[&job].publication_context.is_none());
    let original=&state.jobs[&job];
    assert!(original.binding.is_some_and(|binding|binding.owner==attachment.context.0.scope.owner().id && binding.request==attachment.context.reference().request && attachment.allocation.is_none_or(|allocation|binding.request==allocation.request)));
    assert!(original.allocation_parent.is_none_or(|allocation|attachment.allocation.is_some_and(|bound|allocation==bound.operation)));
    state.jobs.get_mut(&job).unwrap().publication_context=Some(attachment);
}
/// Original request admission assigns one fresh Job per operation (enqueue's
/// first..end range). Context attachments use that admission, not aliases.
/// Borrow the ordered index; no temporary membership set or allocation.
fn indexed_context_jobs<'a>(state:&'a State,record:&'a requests::Request,value:&'a WriterContext)->impl Iterator<Item=(u64,u64)>+'a {
    record.operations.iter().filter_map(move |(operation,entry)| {
        state.jobs[&entry.job].publication_context.as_ref()
            .filter(|attachment|Arc::ptr_eq(&attachment.context.0,&value.identity))
            .map(|_|(*operation,entry.job))
    })
}
pub(in crate::global_param::transfers) fn context_operation_jobs(state:&State,reference:PublicationContextRef)->Result<impl Iterator<Item=(u64,u64)>+'_> {
    let (record,value)=context_record(state,reference)?;
    Ok(indexed_context_jobs(state,record,value))
}
fn project_completion(state:&State,reference:PublicationContextRef,expected:&[PublicationRange])->Result<Option<PublicationCompletion>> {
    let (record,value)=context_record(state,reference)?;
    let mut cancelled=value.identity.scope.check().is_err() || value.cancel_requested || value.retired_cancelled;
    if !cancelled && value.sealed.len()!=value.identity.declaration.lanes.len() {return Err(DataFlowError::Busy("publication finish requires end-of-submission from every original lane".into()));}
    let mut pending=false;let mut unknown=false;
    let mut failed=value.retired_failure.into_iter().collect::<Vec<_>>();let mut coverage=ahash::AHashMap::<&PublicationDomain,Vec<(u64,u64)>>::new();
    for (_,range) in &value.retired_coverage {coverage.entry(&range.domain).or_default().push((range.start,range.end));}
    for (operation,id) in indexed_context_jobs(state,record,value) {
        let job=&state.jobs[&id];let attachment=job.publication_context.as_ref().unwrap();
        if job.progress()==Progress::Quarantined {unknown=true;continue;}
        pending|=!job.releasable();
        if job.publication_failed() || job.progress()==Progress::Failed {
            failed.push((reference.request,operation));
            continue;
        }
        if job.cancelled() || job.progress()==Progress::Cancelled {cancelled=true;continue;}
        if job.progress()!=Progress::Committed {pending=true;continue;}
        if !attachment.physical_only {
            if !publication_committed(job) {return Err(invalid("publication coverage requires original producer/group/joint commit"));}
            for range in &attachment.ranges {coverage.entry(&range.domain).or_default().push((range.start,range.end));}
        }
    }
    if pending {return Ok(None);}
    if unknown {return Err(DataFlowError::Quarantined("publication context has unknown physical completion".into()));}
    let failed_lanes=value.sealed.iter().filter_map(|(lane,failed)|failed.then_some(*lane)).collect::<Vec<_>>();
    if !cancelled && failed.is_empty() && failed_lanes.is_empty() {
        if value.expected_allocations.as_ref().is_some_and(|items|!items.is_empty()) {
        let mut scoped=value.retired_coverage.clone();
        for (_,id) in indexed_context_jobs(state,record,value) {
            let job=&state.jobs[&id];let attachment=job.publication_context.as_ref().unwrap();
            if !attachment.physical_only && publication_committed(job) {scoped.extend(allocation_evidence(attachment));}
        }
        for expectation in value.expected_allocations.iter().flatten() {
            for range in &expectation.ranges {
                require_coverage(range,scoped.iter().filter_map(|(allocation,got)|(*allocation==Some(expectation.allocation) && got.domain==range.domain).then_some((got.start,got.end))))?;
            }
        }
        }
        for range in expected {
            if range.start==range.end {continue;}
            let mut cursor=range.start;let mut intervals=coverage.get(&range.domain).cloned().unwrap_or_default();intervals.sort_unstable();
            for (start,end) in intervals {if start>cursor {break;}cursor=cursor.max(end);if cursor>=range.end {break;}}
            if cursor<range.end {
                let observed=coverage.iter().filter(|(domain,_)|domain.kind==range.domain.kind && domain.resource==range.domain.resource)
                    .take(8).map(|(domain,spans)|((*domain).clone(),spans.iter().take(8).copied().collect::<Vec<_>>())).collect::<Vec<_>>();
                return Err(DataFlowError::Stale(format!("publication coverage gap {:?} [{cursor},{}); observed resource coverage {observed:?}",range.domain,range.end)));
            }
        }
    }
    Ok(Some(PublicationCompletion {context:reference,ranges:expected.to_vec(),expected_allocations:value.expected_allocations.clone().unwrap_or_default(),published:!cancelled && failed.is_empty() && failed_lanes.is_empty(),drained:true,cancelled,failed_operations:failed,failed_lanes}))
}
/// Fold only at the original successful ACK transaction, after its complete
/// validation. Temporary merged ranges are not another progress authority.
pub(in crate::global_param::transfers) struct RetiredEvidence {
    reference:PublicationContextRef,ranges:Vec<(Option<PublicationAllocation>,PublicationRange)>,failure:Option<(u64,u64)>,cancelled:bool}
pub(in crate::global_param::transfers) fn prepare_retired_evidence(state:&State,jobs:&HashSet<u64>)->Result<Vec<RetiredEvidence>> {
    let mut updates=Vec::<RetiredEvidence>::new();
    for id in jobs {
        let job=&state.jobs[id];let Some(attachment)=&job.publication_context else {continue;};
        let reference=attachment.context.reference();let original=context(state,reference)?;
        if original.completion.is_some() {continue;}
        let index=if let Some(index)=updates.iter().position(|item|item.reference==reference) {index}else {
            updates.push(RetiredEvidence {reference,ranges:original.retired_coverage.clone(),failure:original.retired_failure,cancelled:original.retired_cancelled});updates.len()-1
        };
        let update=&mut updates[index];
        if !job.releasable() || job.progress()==Progress::Quarantined {return Err(DataFlowError::Quarantined("publication ACK lacks physical completion".into()));}
        if job.publication_failed() || job.progress()==Progress::Failed {
            let binding=job.binding.ok_or_else(||invalid("publication ACK request binding"))?;
            let operation=state.owners[&binding.owner].requests[&binding.request].operations.iter().find_map(|(operation,entry)|(entry.job==*id).then_some(*operation))
                .ok_or_else(||invalid("publication ACK operation identity"))?;
            update.failure.get_or_insert((binding.request,operation));
        }else if job.cancelled() || job.progress()==Progress::Cancelled {
            update.cancelled=true;
        }else if !attachment.physical_only {
            if !publication_committed(job) {return Err(invalid("publication ACK is not original content commit"));}
            if let Some(allocation)=attachment.allocation {update.ranges.extend(attachment.ranges.iter().cloned().map(|range|(Some(allocation),range)));}
            else {update.ranges.extend(allocation_evidence(attachment));}
        }
    }
    for update in &mut updates {
        update.ranges.sort_by(|a,b|(&a.0,&a.1.domain,a.1.start,a.1.end).cmp(&(&b.0,&b.1.domain,b.1.start,b.1.end)));
        let mut merged=Vec::<(Option<PublicationAllocation>,PublicationRange)>::new();
        for range in update.ranges.drain(..) {
            if let Some(last)=merged.last_mut().filter(|last|last.0==range.0 && last.1.domain==range.1.domain && range.1.start<=last.1.end) {last.1.end=last.1.end.max(range.1.end);}
            else {merged.push(range);}
        }
        if merged.len()>65536 {return Err(DataFlowError::Exhausted("publication retained coverage fragmentation".into()));}
        update.ranges=merged;
    }
    Ok(updates)
}
pub(in crate::global_param::transfers) fn commit_retired_evidence(state:&mut State,updates:Vec<RetiredEvidence>) {
    for update in updates {let value=context_mut(state,update.reference).expect("same-lock validated context");
        value.retired_coverage=update.ranges;value.retired_failure=update.failure;value.retired_cancelled=update.cancelled;
    }
}

impl WriterContext {pub(in crate::global_param::transfers) fn id(&self)->u64 {self.identity.id}}
/// Reclaim only completed contexts whose original jobs are already retired.
/// Called under admission lock before staging a new context. The high watermark
/// remains in the original Registry, so late plans cannot recreate an old one.
pub(in crate::global_param::transfers) fn reclaim_completed_contexts(state:&mut State,owner:OwnerToken,request:u64) {
    let Some(record)=state.owners.get(&owner.id).and_then(|owner|owner.requests.get(&request)) else {return;};
    let Some(registry)=&record.producers else {return;};
    let live=record.operations.values().filter_map(|entry|state.jobs[&entry.job].publication_context.as_ref())
        .map(|attachment|attachment.context.reference().context).collect::<HashSet<_>>();
    let reclaim=registry.contexts.iter().filter(|context|(context.completion.is_some() || context.terminal_error.is_some())
        && !live.contains(&context.identity.id))
        .map(|context|context.identity.id).collect::<HashSet<_>>();
    if let Some(registry)=state.owners.get_mut(&owner.id).and_then(|owner|owner.requests.get_mut(&request)).and_then(|record|record.producers.as_mut()) {
        registry.contexts.retain(|context|!reclaim.contains(&context.identity.id));
    }
}
fn publication_committed(job:&Job)->bool {
    job.produced().is_ok_and(|rows|rows.staging.is_none() && !rows.rows.is_empty())
        || job.producer_group().is_ok_and(|group|group.producers.iter().all(|(_,rows)|rows.staging.is_none())
            && group.producers.iter().any(|(_,rows)|!rows.rows.is_empty()))
}

pub(in crate::global_param::transfers) enum StagedContextAdmission {
    Create(StagedPublicationContext),
    Join {reference:PublicationContextRef,allocations:Vec<PublicationAllocation>}}
impl StagedContextAdmission {
    pub(in crate::global_param::transfers) fn commit(self,state:&mut State) {
        match self {
            Self::Create(value)=>value.commit(state),
            Self::Join {reference,allocations}=> {
                let value=context_mut(state,reference).expect("validated context admission");
                value.allocations.extend(allocations);value.allocations.sort();value.allocations.dedup();
            }
        }
    }
}
impl PhysicalTransfers {
    pub(in crate::global_param::transfers) fn stage_context_admission_locked(&self,state:&State,owner:OwnerToken,request:u64,
        admission:&PublicationContextAdmission,allocation_operations:&[u64])->Result<Option<StagedContextAdmission>> {
        match admission {
            PublicationContextAdmission::Create {context,declaration}=> {
                let scope=state.owners[&owner.id].requests.get(&request).and_then(|record|record.scope.clone())
                    .ok_or_else(||DataFlowError::Stale("publication preparation requires original scope".into()))?;
                self.stage_publication_context_locked(state,scope,*context,declaration.clone())
                    .map(|(_,stage)|stage.map(StagedContextAdmission::Create))
            }
            PublicationContextAdmission::Join {lane,allocations}=> {
                if lane.owner!=owner || lane.request!=request {return Err(invalid("publication join must use original allocation request"));}
                let reference=PublicationContextRef {owner,request,context:lane.context};
                let value=context(state,reference)?;value.identity.scope.check()?;
                if value.completion.is_some() || value.sealed.contains_key(&lane.lane)
                    || !value.identity.declaration.lanes.iter().any(|item|item.lane==lane.lane) {
                    return Err(DataFlowError::Stale("publication join lane closed or absent".into()));
                }
                // Only allocation operations in this same atomic preparation may
                // extend membership. Existing bindings can be replayed exactly.
                for allocation in allocations {
                    if value.allocations.contains(allocation) {continue;}
                    if allocation.request!=request {return Err(invalid("publication join allocation request mismatch"));}
                    if allocation_operations.contains(&allocation.operation) {continue;}
                    let id=operation_job(state,owner,request,allocation.operation)?;let job=&state.jobs[&id];
                    if job.cancelled() || job.allocation_released || !job.allocation_scope.as_ref().is_some_and(|scope|Arc::ptr_eq(scope,&value.identity.scope)) {
                        return Err(invalid("publication join allocation lacks original scope capability"));
                    }
                }
                let mut merged=value.allocations.clone();merged.extend(allocations);merged.sort();merged.dedup();
                if merged.len()>65536 {return Err(DataFlowError::Exhausted("publication context allocation bindings".into()));}
                Ok(Some(StagedContextAdmission::Join {reference,allocations:allocations.clone()}))
            }
        }
    }
}

/// Immutable producer admission identity. TP callers share the complete
/// original participant set; a controller-owned direct writer uses engine 0.
#[derive(Clone,Debug,Serialize)]
pub(in crate::global_param::transfers) struct PublicationProducerBinding {
    pub reference:PublicationContextRef,pub submission_lanes:Vec<u32>}
fn producer_submission_lanes(value:&WriterContext,caller:u32,ranks:&[crate::global_param::request_refs::RankSelection])->Result<Vec<u32>> {
    let engine=value.identity.declaration.lanes.iter().find(|lane|lane.lane==0)
        .ok_or_else(||invalid("publication engine lane absent"))?;
    if ranks.is_empty() || ranks.iter().any(|rank|!engine.domains.iter().any(|domain|
        domain.kind==PublicationKind::Kv && domain.rank==rank.participant.rank)) {
        return Err(invalid("publication producer includes an undeclared participant rank"));
    }
    if caller==0 {return Ok(vec![0]);}
    let mut lanes=BTreeSet::new();
    for rank in ranks {
        let matches=value.identity.declaration.lanes.iter().filter(|lane|lane.lane!=0 && lane.domains.iter().any(|domain|
            domain.kind==PublicationKind::Kv && domain.rank==rank.participant.rank)).map(|lane|lane.lane).collect::<Vec<_>>();
        let [lane]=matches.as_slice() else {return Err(invalid("publication rank requires one original worker lane"));};
        lanes.insert(*lane);
    }
    if !lanes.contains(&caller) {return Err(invalid("publication submitter is not an original producer participant"));}
    Ok(lanes.into_iter().collect())
}
fn submission_closed(value:&WriterContext,lanes:&[u32])->bool {
    value.cancel_requested || value.completion.is_some() || value.terminal_error.is_some()
        || lanes.iter().any(|lane|value.sealed.contains_key(lane))
}
pub(in crate::global_param::transfers) fn prepare_producer_attachment_locked(state:&State,
    binding:PublicationProducerBinding,allocation:PublicationAllocation,selections:Vec<crate::global_param::request_refs::RankSelection>)->Result<PublicationAttachment> {
    let reference=binding.reference;let value=context(state,reference)?;value.identity.scope.check()?;
    if binding.submission_lanes.is_empty() || binding.submission_lanes.iter().any(|lane|!value.identity.declaration.lanes.iter().any(|registered|registered.lane==*lane)) {return Err(invalid("publication producer lane identity"));}
    if !selections.is_empty() && producer_submission_lanes(value,binding.submission_lanes[0],&selections)?!=binding.submission_lanes {return Err(invalid("publication producer participant set changed"));}
    if submission_closed(value,&binding.submission_lanes) {return Err(DataFlowError::Stale("publication producer lanes closed".into()));}
    if !value.allocations.contains(&allocation) {return Err(invalid("producer allocation not admitted by original preparation"));}
    if value.canonical.is_none() {return Err(DataFlowError::Busy("publication source binding incomplete".into()));}
    let allocation_id=operation_job(state,reference.owner,allocation.request,allocation.operation)?;
    let selected_keys:HashSet<(crate::global_param::request_refs::RankComponent,u64,usize)>=selections.iter()
        .flat_map(|rank|rank.indices.iter().map(move |index|(rank.participant,rank.branch,*index))).collect();
    let matching_rows=state.jobs[&allocation_id].publication_slots.iter()
        .filter(|slot|selected_keys.contains(&(slot.participant,slot.branch,slot.index)));
    let slots=project_borrowed_slot_domains(matching_rows,value.canonical.as_ref().unwrap())?;
    Ok(PublicationAttachment {submission_lanes:binding.submission_lanes,members:vec![],slots,selections,context:PublicationContextHandle(value.identity.clone()),lane:0,allocation:Some(allocation),ranges:vec![],physical_only:true})
}
impl PhysicalTransfers {
pub(in crate::global_param::transfers) fn validate_publication_submitter(&self,lane:PublicationContextLane,
    ranks:&[crate::global_param::request_refs::RankSelection])->Result<PublicationProducerBinding> {
    let state=self.shared.state.lock();self.check_owner(&state,lane.owner)?;
    validate_publication_submitter_locked(&state,lane,ranks)
}

}
pub(in crate::global_param::transfers) fn validate_publication_submitter_locked(state:&State,lane:PublicationContextLane,
    ranks:&[crate::global_param::request_refs::RankSelection])->Result<PublicationProducerBinding> {
    let reference=PublicationContextRef {owner:lane.owner,request:lane.request,context:lane.context};
    let value=context(&state,reference)?;value.identity.scope.check()?;
    // Closed lanes still permit exact original admission replay; only the
    // new-job second-lock path evaluates the closure boundary.
    Ok(PublicationProducerBinding {reference,submission_lanes:producer_submission_lanes(value,lane.lane,ranks)?})
}

impl PublicationAttachment {
    pub(in crate::global_param::transfers) fn sequence_slots(&self)->Vec<(PublicationContextRef,PublicationSlotRange)> {
        self.slots.iter().cloned().map(|slot|(self.context.reference(),slot)).collect()
    }
    pub(in crate::global_param::transfers) fn belongs_to(&self,reference:PublicationContextRef)->bool {self.context.reference()==reference}
}
/// Validate independently supplied content extent against actual original slot
/// capabilities. Registering slots alone never calls this or grants coverage.
pub(in crate::global_param::transfers) fn content_ranges_locked(state:&State,reference:PublicationContextRef,
    allocation:PublicationAllocation,selections:&[crate::global_param::request_refs::RankSelection],slots:&[PublicationSlotRange],start:u64,end:u64)->Result<Vec<PublicationRange>> {
    if start>=end {return Err(invalid("publication content interval must be nonempty"));}
    let value=context(state,reference)?;
    if !value.allocations.contains(&allocation) {return Err(invalid("publication allocation not registered"));}
    let mut by_slot:HashMap<(crate::global_param::request_refs::RankComponent,u64,usize),Vec<&PublicationSlotRange>>=HashMap::with_capacity(slots.len());
    for slot in slots {
        if slot.allocation==allocation {
            by_slot.entry((slot.participant,slot.branch,slot.index)).or_default().push(slot);
        }
    }
    let mut ranges=Vec::with_capacity(slots.len());
    for selection in selections {
        for index in &selection.indices {
            let Some(matching)=by_slot.get(&(selection.participant,selection.branch,*index)) else {
                return Err(invalid("publication slot has no canonical logical geometry"));
            };
            for slot in matching {
                let first=start.max(slot.range.start);let last=end.min(slot.range.end);
                if first<last {ranges.push(PublicationRange {domain:slot.range.domain.clone(),start:first,end:last});}
            }
        }
    }
    if ranges.is_empty() {return Err(invalid("publication content does not intersect its original slots"));}
    ranges.sort_by(|a,b|(&a.domain,a.start,a.end).cmp(&(&b.domain,b.start,b.end)));ranges.dedup();
    Ok(ranges)
}
pub(in crate::global_param::transfers) fn attach_content_locked(state:&mut State,reference:PublicationContextRef,
    operation:u64,ranges:Vec<PublicationRange>)->Result<()> {
    let id=operation_job(state,reference.owner,reference.request,operation)?;
    let attachment=state.jobs.get_mut(&id).unwrap().publication_context.as_mut().ok_or_else(||invalid("content producer has no original context affiliation"))?;
    if !attachment.belongs_to(reference) {return Err(invalid("content producer belongs to another invocation"));}
    if !attachment.physical_only && attachment.ranges!=ranges {return Err(DataFlowError::Stale("publication content extent replay changed".into()));}
    attachment.ranges=ranges;attachment.physical_only=false;Ok(())
}
pub(in crate::global_param::transfers) fn validate_content_locked(state:&State,reference:PublicationContextRef,
    operation:u64,ranges:&[PublicationRange])->Result<()> {
    let id=operation_job(state,reference.owner,reference.request,operation)?;
    let job=&state.jobs[&id];
    let attachment=job.publication_context.as_ref().ok_or_else(||invalid("publication content affiliation absent"))?;
    if !attachment.belongs_to(reference) {return Err(invalid("publication content context mismatch"));}
    if job.cancelled() {return Err(DataFlowError::Cancelled);}
    if !attachment.physical_only && attachment.ranges!=ranges {return Err(DataFlowError::Stale("publication content extent changed".into()));}
    let value=context(state,reference)?;
    if attachment.physical_only && submission_closed(value,&[0]) {
        return Err(DataFlowError::Stale("new content after publication context closure".into()));
    }
    Ok(())
}
pub(in crate::global_param::transfers) fn prepare_group_attachment_locked(state:&State,members:&[u64],
    allocation:PublicationAllocation)->Result<Option<PublicationAttachment>> {
    let affiliations=members.iter().map(|id|state.jobs[id].publication_context.as_ref()).collect::<Vec<_>>();
    let Some(first)=affiliations.iter().flatten().next() else {return Ok(None);};
    let reference=first.context.reference();
    if affiliations.iter().any(|a|a.is_none_or(|a|!a.belongs_to(reference))) {return Err(invalid("publication group mixes invocation contexts"));}
    prepare_producer_attachment_locked(state,PublicationProducerBinding {reference,submission_lanes:vec![0]},allocation,vec![]).map(Some)
}
pub(in crate::global_param::transfers) fn inherit_retirement_attachment_locked(state:&State,owner:OwnerToken,
    request:u64,parent:u64)->Result<Option<PublicationAttachment>> {
    let id=operation_job(state,owner,request,parent)?;
    let Some(original)=&state.jobs[&id].publication_context else {return Ok(None);};
Ok(Some(PublicationAttachment {submission_lanes:original.submission_lanes.clone(),members:vec![],slots:vec![],selections:vec![],context:original.context.clone(),lane:original.lane,allocation:original.allocation,ranges:vec![],physical_only:true}))

}
pub(in crate::global_param::transfers) fn deferred_preparation_attachment_locked(state:&State,
    staged:Option<&StagedContextAdmission>,admission:&PublicationContextAdmission,allocation:PublicationAllocation)->Result<PublicationAttachment> {
    let (identity,allocations)=match staged {
        Some(StagedContextAdmission::Create(stage))=>(stage.value.identity.clone(),stage.value.allocations.clone()),
        _=> {
            let reference=match admission {
                PublicationContextAdmission::Create {..}=>return Err(invalid("new preparation context stage absent")),
                PublicationContextAdmission::Join {lane,..}=>PublicationContextRef {owner:lane.owner,request:lane.request,context:lane.context}};
            let value=context(state,reference)?;let mut allocations=value.allocations.clone();
            if let Some(StagedContextAdmission::Join {allocations:extra,..})=staged {allocations.extend(extra);}
            (value.identity.clone(),allocations)
        }
    };
    if !allocations.contains(&allocation) {return Err(invalid("deferred writer allocation absent from preparation context"));}
    // This registration-only placeholder cannot expose a write grant. Its
    // original receipt must bind source identity before realization/submission.
    Ok(PublicationAttachment {submission_lanes:vec![0],members:vec![],slots:vec![],selections:vec![],context:PublicationContextHandle(identity),lane:0,allocation:Some(allocation),ranges:vec![],physical_only:true})
}

/// Called only for a Create authority stored in the original preparation batch.
/// Closing does not claim canonical binding or coverage, and never cancels the
/// enclosing request (which may own unrelated held allocations).
pub(in crate::global_param::transfers) fn close_preparation_context_locked(state:&mut State,reference:PublicationContextRef)->Result<()> {
    let value=context_mut(state,reference)?;
    value.cancel_requested=true;
    for lane in &value.identity.declaration.lanes {value.sealed.entry(lane.lane).or_insert(false);}
    Ok(())
}
/// Validate before folding ACK evidence so a Busy rejection changes no state.
/// `retiring_jobs` is resolved from the original preparation batch, never wire IDs.
pub(in crate::global_param::transfers) fn validate_preparation_context_retirement_locked(state:&State,reference:PublicationContextRef,retiring_jobs:&HashSet<u64>)->Result<()> {
    let value=context(state,reference)?;
    if !value.cancel_requested || value.sealed.len()!=value.identity.declaration.lanes.len() {
        return Err(DataFlowError::Busy("preparation context admission remains open".into()));
    }
    for (_,id) in context_operation_jobs(state,reference)? {
        let job=&state.jobs[&id];
        if job.progress()==Progress::Quarantined {return Err(DataFlowError::Quarantined("preparation context has unknown physical completion".into()));}
        if !retiring_jobs.contains(&id) || !job.releasable() {
            return Err(DataFlowError::Busy("preparation context still has live external or undrained work".into()));
        }
    }
    Ok(())
}
/// Same-lock validation, evidence fold, removal, and batch-job retirement leave
/// the existing Registry high watermark intact, rejecting all delayed replays.
pub(in crate::global_param::transfers) fn retire_preparation_context_locked(state:&mut State,reference:PublicationContextRef,retiring_jobs:&HashSet<u64>)->Result<()> {
    validate_preparation_context_retirement_locked(state,reference,retiring_jobs)?;
    state.owners.get_mut(&reference.owner.id).unwrap().requests.get_mut(&reference.request).unwrap()
        .producers.as_mut().unwrap().contexts.retain(|value|value.identity.id!=reference.context);
    Ok(())
}

/// Local phase comparison after the identical original authority lookup used
/// by project_completion. Both branches return the same ordered Job set.
#[cfg(test)]
pub(in crate::global_param::transfers) fn benchmark_context_membership_same_authority(state:&State,reference:PublicationContextRef)->Result<Vec<(u128,u128)>> {
    let (record,value)=context_record(state,reference)?;
    let global=|| {
        let mut ids=state.jobs.iter().filter_map(|(id,job)|job.publication_context.as_ref()
            .filter(|attachment|Arc::ptr_eq(&attachment.context.0,&value.identity)).map(|_|*id)).collect::<Vec<_>>();
        ids.sort_unstable();ids
    };
    let indexed=|| {
        let mut ids=indexed_context_jobs(state,record,value).map(|(_,id)|id).collect::<Vec<_>>();
        ids.sort_unstable();ids
    };
    assert_eq!(global(),indexed());
    (0..6).map(|round| {
        let run=|use_index:bool| {let start=Instant::now();for _ in 0..10000 {
            std::hint::black_box(if use_index {indexed()}else{global()});
        }start.elapsed().as_nanos()};
        Ok(if round%2==0 {let a=run(false);(a,run(true))}else{let b=run(true);(run(false),b)})
    }).collect()
}

#[cfg(test)]
mod allocation_expectation_tests {
    use super::*;
    fn range(start:u64,end:u64)->PublicationRange {
        PublicationRange {domain:PublicationDomain {kind:PublicationKind::Kv,resource:"shared".into(),component:"kv".into(),rank:0,identity:None},start,end}
    }
    #[test]
    fn same_domain_other_allocation_cannot_cover_missing_branch_after_ack() {
        let a=PublicationAllocation {request:1,operation:10};let b=PublicationAllocation {request:1,operation:11};
        // This is the exact retained-evidence representation used by ACK.
        let evidence=vec![(Some(a),range(0,4))];let expected=range(0,4);
        assert!(require_coverage(&expected,evidence.iter().filter_map(|(allocation,row)|(*allocation==Some(a)).then_some((row.start,row.end)))).is_ok());
        assert!(matches!(require_coverage(&expected,evidence.iter().filter_map(|(allocation,row)|(*allocation==Some(b)).then_some((row.start,row.end)))),Err(DataFlowError::Stale(_))));
        // Empty scratch/readonly expectations add no content obligation.
        assert!(require_coverage(&range(0,0),std::iter::empty()).is_ok());
    }
    #[test]
    fn allocation_coverage_requires_union_without_holes() {
        assert!(require_coverage(&range(0,8),[(0,4),(4,8)].into_iter()).is_ok());
        assert!(require_coverage(&range(0,8),[(0,3),(4,8)].into_iter()).is_err());
    }
}

#[cfg(test)]
mod indexed_geometry_merge_tests {
    use super::*;
    fn row(allocation:u64,rank:u32,index:usize,start:u64)->PublicationSlotRange {
        PublicationSlotRange {allocation:PublicationAllocation {request:7,operation:allocation},
            participant:crate::global_param::request_refs::RankComponent {rank,component:2},branch:3,index,
            range:PublicationRange {domain:PublicationDomain {kind:PublicationKind::Kv,resource:"resource".into(),component:"component".into(),rank,
                identity:Some(PublicationIdentity::Request {owner_id:1,owner_epoch:2,request:7,context:9})},start,end:start+4}}
    }
    fn legacy(old:&[PublicationSlotRange],incoming:&[&PublicationSlotRange],normalize:bool)->Vec<PublicationSlotRange> {
        let mut rows=old.iter().filter(|old|!incoming.iter().any(|new|same_slot_domain(old,new))).cloned().map(|mut row| {
            if normalize {row.range.domain.identity=None;}row
        }).collect::<Vec<_>>();
        for row in incoming {let mut row=(*row).clone();row.range.domain.identity=None;if !rows.contains(&row) {rows.push(row);}}
        rows
    }
    #[test]
    fn indexed_geometry_matches_frozen_order_identity_and_duplicates() {
        let a=row(11,0,0,0);let mut identity=a.clone();identity.range.domain.identity=None;
        let mut other_domain=a.clone();other_domain.range.domain.resource="other".into();
        let mut other_component=a.clone();other_component.participant.component=8;
        let old=vec![a.clone(),a.clone(),row(12,0,0,0),row(11,1,0,0),other_domain.clone(),other_component];
        let mut changed=a.clone();changed.range.start=1;changed.range.end=3;
        let mut changed_identity=changed.clone();changed_identity.range.domain.identity=Some(PublicationIdentity::Session {epoch:1,instance:2,id:3,version:4});
        for input in [vec![],vec![changed.clone()],vec![changed.clone(),changed_identity.clone(),changed],vec![row(12,0,0,0),identity,other_domain],vec![row(11,1,2,8),row(11,0,1,4),row(11,1,2,8)]] {
            let refs=input.iter().collect::<Vec<_>>();for normalize in [false,true] {
                assert_eq!(merge_preparation_geometry(&old,&refs,normalize).unwrap(),legacy(&old,&refs,normalize));
            }
        }
        // Replacement key must be exactly the original same_slot_domain relation.
        let mut variants=old.clone();variants.push(changed_identity);
        for a in &variants {for b in &variants {assert_eq!(slot_domain_key(a)==slot_domain_key(b),same_slot_domain(a,b));}}
    }
    #[test]
    fn indexed_geometry_empty_and_single_input_match_legacy() {
        let a=row(11,0,0,0);
        for old in [vec![],vec![a.clone(),a.clone()],vec![row(12,0,0,0),row(12,0,0,0)]] {
            for input in [vec![],vec![a.clone()],vec![a.clone(),a.clone()]] {
                let refs=input.iter().collect::<Vec<_>>();for normalize in [false,true] {
                    assert_eq!(merge_preparation_geometry(&old,&refs,normalize).unwrap(),legacy(&old,&refs,normalize));
                }
            }
        }
    }
    #[test]
    #[ignore="exclusive CPU window: frozen quadratic vs indexed geometry, complete row equality"]
    fn indexed_geometry_merge_local_matrix() {
use std::{hint::black_box,sync::{Arc,Barrier},time::Instant};
        fn thread_cpu()->u128 {unsafe {let mut value=std::mem::zeroed::<libc::timespec>();assert_eq!(libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut value),0);value.tv_sec as u128*1_000_000_000+value.tv_nsec as u128}}
        for concurrency in [1usize,64] {for size in [4usize,68,1028] {for existing in [0usize,1028] {for round in 0..7 {
            for indexed in if round%2==0 {[false,true]}else{[true,false]} {
                let old=Arc::new((0..existing).map(|i|row(11,(i%2) as u32,i,(i*4) as u64)).collect::<Vec<_>>());
                let incoming=Arc::new((0..size).rev().map(|i|row(11,(i%2) as u32,i,(i*4+1) as u64)).collect::<Vec<_>>());
                let expected=Arc::new(legacy(&old,&incoming.iter().collect::<Vec<_>>(),true));
                let gate=Arc::new(Barrier::new(concurrency+1));
                std::thread::scope(|scope| {
                    let handles=(0..concurrency).map(|_| {let old=old.clone();let input=incoming.clone();let expected=expected.clone();let gate=gate.clone();scope.spawn(move || {
                        let refs=input.iter().collect::<Vec<_>>();gate.wait();let cpu=thread_cpu();let begin=Instant::now();
                        let result=if indexed {merge_preparation_geometry(black_box(&old),black_box(&refs),true).unwrap()}else{legacy(black_box(&old),black_box(&refs),true)};
                        let elapsed=begin.elapsed().as_nanos();let cpu=thread_cpu()-cpu;assert_eq!(&result,&*expected);(elapsed,cpu)
                    })}).collect::<Vec<_>>();
                    let begin=Instant::now();gate.wait();let samples=handles.into_iter().map(|h|h.join().unwrap()).collect::<Vec<_>>();let wall=begin.elapsed().as_nanos();
                    if round>0 {println!("geometry_merge c={concurrency} slots={size} existing={existing} round={round} indexed={indexed} batch_wall_ns={wall} per_thread_wall_cpu_ns={samples:?}");}
                });
            }
        }}}}
    }
}

#[cfg(test)]
#[path="preparation_geometry_tests.rs"]
mod preparation_geometry_tests;

#[cfg(test)]
mod indexed_domain_projection_tests {
    use super::*;
    fn fixture(width:usize,pages:usize)->(Vec<PublicationSlotRange>,PublicationContextDeclaration) {
        let domains=(0..width).map(|component|PublicationDomain {kind:PublicationKind::Kv,
            resource:"registered-kv".into(),component:format!("layer-{component}"),rank:(component%2) as u32,
            identity:Some(PublicationIdentity::Request {owner_id:1,owner_epoch:2,request:7,context:9})}).collect::<Vec<_>>();
        let rows=(0..pages).flat_map(|page|domains.iter().enumerate().map(move |(component,domain)| {
            let mut domain=domain.clone();domain.identity=None;
            PublicationSlotRange {allocation:PublicationAllocation {request:7,operation:11},
                participant:crate::global_param::request_refs::RankComponent {rank:domain.rank,component:component as u32},
                branch:component as u64,index:page,range:PublicationRange {domain,start:(page*128) as u64,end:((page+1)*128) as u64}}
        })).collect();
        let declaration=PublicationContextDeclaration {lanes:vec![PublicationLane {lane:0,domains:domains.clone()},
            PublicationLane {lane:1,domains}],allocations:vec![PublicationAllocation {request:7,operation:11}]};
        (rows,declaration)
    }
    fn linear(rows:&[PublicationSlotRange],canonical:&PublicationContextDeclaration)->Result<Vec<PublicationSlotRange>> {
        rows.iter().map(|row| {
            let domain=canonical.lanes.iter().flat_map(|lane|&lane.domains).find(|domain|
                domain.kind==row.range.domain.kind && domain.resource==row.range.domain.resource
                && domain.component==row.range.domain.component && domain.rank==row.range.domain.rank)
                .ok_or_else(||invalid("allocation geometry domain absent from current context"))?;
            let mut projected=row.clone();projected.range.domain=domain.clone();Ok(projected)
        }).collect()
    }
    #[test]
    fn projection_preserves_first_domain_identity_geometry_order_and_errors() {
        for width in [1,2,27,98] {for pages in [0,1,16,48] {
            let (mut rows,mut canonical)=fixture(width,pages);
            for domain in &mut canonical.lanes[1].domains {domain.identity=Some(PublicationIdentity::Session {epoch:2,instance:3,id:4,version:5});}
            assert_eq!(project_slot_domains(&rows,&canonical).unwrap(),linear(&rows,&canonical).unwrap());
            rows.reverse();if let Some(row)=rows.first().cloned() {rows.push(row);}
            assert_eq!(project_slot_domains(&rows,&canonical).unwrap(),linear(&rows,&canonical).unwrap());
            if !rows.is_empty() {
                for dimension in 0..4 {
                    let mut invalid_rows=rows.clone();let domain=&mut invalid_rows[0].range.domain;
                    match dimension {0=>domain.kind=PublicationKind::History,1=>domain.rank+=8,
                        2=>domain.resource="unregistered".into(),_=>domain.component="unregistered".into()}
                    assert_eq!(project_slot_domains(&invalid_rows,&canonical).unwrap_err().to_string(),
                        linear(&invalid_rows,&canonical).unwrap_err().to_string());
                }
            }
        }}
    }
    #[test]
    #[ignore="exclusive CPU window; production domain projection vs frozen linear implementation, no IO claims"]
    fn projection_local_matrix() {
        use std::{sync::{Arc,Barrier},time::Instant,hint::black_box};
        fn cpu()->u128 {unsafe {let mut value=std::mem::zeroed::<libc::timespec>();
            assert_eq!(libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut value),0);
            value.tv_sec as u128*1_000_000_000+value.tv_nsec as u128}}
        for concurrency in [1,32] {for (width,pages) in [(2,1),(98,16),(98,48)] {for round in 0..5 {
            let (rows,canonical)=fixture(width,pages);let rows=Arc::new(rows);let canonical=Arc::new(canonical);
            let expected=Arc::new(linear(&rows,&canonical).unwrap());
            for indexed in if round%2==0 {[false,true]}else{[true,false]} {
                let gate=Arc::new(Barrier::new(concurrency+1));
                std::thread::scope(|scope| {
                    let threads=(0..concurrency).map(|_| {let rows=rows.clone();let canonical=canonical.clone();
                        let expected=expected.clone();let gate=gate.clone();scope.spawn(move|| {
                            gate.wait();let cpu_start=cpu();let start=Instant::now();
                            let result=if indexed {project_slot_domains(black_box(&rows),black_box(&canonical)).unwrap()}
                                else {linear(black_box(&rows),black_box(&canonical)).unwrap()};
                            let elapsed=start.elapsed().as_nanos();let cpu=cpu()-cpu_start;
                            assert_eq!(result,*expected);(elapsed,cpu)
                        })}).collect::<Vec<_>>();
                    let start=Instant::now();gate.wait();let values=threads.into_iter().map(|t|t.join().unwrap()).collect::<Vec<_>>();
                    if round>0 {println!("domain_projection c={concurrency} width={width} pages={pages} round={round} indexed={indexed} wall_ns={} samples={values:?}",start.elapsed().as_nanos());}
                });
            }
        }}}
    }
}

#[cfg(test)]
mod canonical_rebind_local_tests {
    use super::*;
    #[test]
    #[ignore="exclusive CPU measurement of binding membership/projection fragment, not full MM or IO"]
    fn canonical_rebind_fragment_matrix() {
        use std::{hint::black_box,time::Instant};
        for (width,pages) in [(2usize,1usize),(27,17),(96,17),(96,49)] {
            let domains=(0..width).map(|i|PublicationDomain {kind:PublicationKind::Kv,resource:"registered".into(),component:format!("component-{i}"),rank:(i%2) as u32,
                identity:Some(PublicationIdentity::Request {owner_id:1,owner_epoch:1,request:7,context:9})}).collect::<Vec<_>>();
            let canonical=PublicationContextDeclaration {lanes:vec![PublicationLane {lane:0,domains:domains.clone()}],allocations:vec![]};
            let rows=(0..pages).flat_map(|page|domains.iter().enumerate().map(move |(i,domain)|PublicationSlotRange {
                allocation:PublicationAllocation {request:7,operation:1},participant:crate::global_param::request_refs::RankComponent {rank:domain.rank,component:i as u32},
                branch:i as u64,index:page,range:PublicationRange {domain:domain.clone(),start:page as u64*128,end:(page as u64+1)*128}})).collect::<Vec<_>>();
            for round in 0..5 {for optimized in if round%2==0 {[false,true]}else{[true,false]} {
                let begin=Instant::now();let n=100;
                for _ in 0..n {
                    let output=if optimized {
                        let domains=canonical.lanes.iter().flat_map(|lane|&lane.domains).collect::<std::collections::BTreeSet<_>>();
                        assert!(black_box(&rows).iter().all(|row|domains.contains(&row.range.domain)));
                        rows.to_vec()
                    } else {
                        assert!(black_box(&rows).iter().all(|row|canonical.lanes.iter().any(|lane|lane.domains.contains(&row.range.domain))));
                        let incoming=rows.clone();let canonical=canonical.clone();project_slot_domains(&incoming,&canonical).unwrap()
                    };
                    black_box(&output);assert_eq!(output,rows);
                }
                println!("canonical_rebind_fragment width={width} pages={pages} round={round} optimized={optimized} ns_per_call={}",begin.elapsed().as_nanos()/n);
            }}
        }
    }
}

#[cfg(test)]
#[path="publication_rebind_reference.rs"]
mod rebind_reference;
