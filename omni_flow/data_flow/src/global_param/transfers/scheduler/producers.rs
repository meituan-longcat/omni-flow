//! Bounded publication coverage inside the existing request. No result mirror,
//! hardware proof, second queue, timer or restart state. A seal closes admission;
//! actual success/failure is always read from the original scheduler jobs.
use super::*;
use crate::global_param::sessions::{SessionStore,SessionToken,SessionWriter};
use std::sync::atomic::AtomicU64;
static NEXT_REGISTRY:AtomicU64=AtomicU64::new(1);
#[path="frontiers.rs"]
pub(in crate::global_param::transfers) mod frontiers;
#[path="retirement.rs"]
mod retirement;
pub use retirement::PublicationRetirement;

#[derive(Clone,Copy,Debug,Eq,PartialEq,Ord,PartialOrd,Serialize)]
pub struct ProducerSpec {pub lane:u32,pub rank:Option<u32>,pub component:u32}

/// Native capability, not deserializable. Its registered request and session
/// incarnation cannot be replaced by a caller-provided session name.
#[derive(Clone,Copy,Debug,Eq,PartialEq,Serialize)]
pub struct ProducerToken {owner:OwnerToken,request:u64,session:SessionToken,incarnation:u64,index:u32}
impl ProducerToken {
    pub fn owner(self)->OwnerToken {self.owner}
    pub fn request(self)->u64 {self.request}
    pub fn session(self)->SessionToken {self.session}
    pub(in crate::global_param::transfers) fn index(self)->usize {self.index as usize}
}
#[derive(Clone,Copy)]
pub(crate) struct ProducerBatch {pub token:ProducerToken,pub first:u64}
pub(super) struct Lane {pub operations:Vec<u64>,retired:u64,sealed:bool}
impl Lane {fn accepted(&self)->u64 {self.retired+self.operations.len() as u64}}
pub(super) struct Registry {
    pub(super) contexts:Vec<super::publication_context::WriterContext>,
    pub(super) context_high:u64,
    session:Option<SessionToken>,incarnation:u64,specs:Vec<ProducerSpec>,pub lanes:Vec<Lane>,first_failed:Option<u64>,
    policy:Option<Vec<u8>>,pub finalization:Option<u64>,
    writer:Option<Arc<SessionWriter>>,
}
#[derive(Debug,Serialize)]
pub struct ProducerProgress {pub producer:ProducerToken,pub spec:ProducerSpec,pub accepted:u64,pub committed:u64,pub retired:u64,pub sealed:bool}
#[derive(Debug,PartialEq,Eq,Serialize)]
#[serde(tag="state",rename_all="snake_case")]
pub enum PublicationDrain {AwaitingSeal,Pending,Drained,Cancelled,Failed {operation:u64,quarantined:bool}}
#[derive(Debug,Serialize)]
pub struct PublicationReport {
    pub session:SessionToken,pub state:PublicationDrain,pub producers:Vec<ProducerProgress>,
    pub finalization:Option<OperationReport>,
}

impl PhysicalTransfers {
    /// Register the complete fixed participant set before its first publication.
    /// Existing allocation/copy operations may precede registration. Repeating
    /// identical coverage is idempotent; replacing/adding participants is not.
    pub fn register_publication_producers(&self,owner:OwnerToken,request:u64,
        session:SessionToken,specs:Vec<ProducerSpec>,sessions:&Arc<SessionStore>)->Result<Vec<ProducerToken>> {
        self.register_producers(owner,request,session,specs,sessions,None,false)
    }
    pub(in crate::global_param::transfers) fn register_producers(&self,owner:OwnerToken,request:u64,session:SessionToken,
        specs:Vec<ProducerSpec>,sessions:&Arc<SessionStore>,policy:Option<Vec<u8>>,automatic:bool)->Result<Vec<ProducerToken>> {
        if policy.as_ref().is_some_and(|bytes|bytes.is_empty() || bytes.len()>4096) {
            return Err(DataFlowError::Invalid("publication policy identity bound".into()));
        }
        if specs.is_empty() || specs.len()>crate::types::MAX_MODEL_COMPONENTS || specs.iter().copied().collect::<BTreeSet<_>>().len()!=specs.len() {
            return Err(DataFlowError::Invalid("publication producer coverage".into()));
        }
        if !sessions.uses_store(&self.shared.store) || !sessions.owns_token(session) {
            return Err(DataFlowError::Stale("producer session store".into()));
        }
        sessions.check_publication_session(session)?;
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        // Claim outside the scheduler lock. The session stores only Weak;
        // rejected admission simply drops this capability, with no lockful Drop.
        let writer=if automatic {Some(sessions.claim_writer(scope,session)?)} else {None};
        let mut state=self.shared.state.lock();self.check_submission(&state,owner,request,&[])?;
        let record=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap();
        if record.cancelled {return Err(DataFlowError::Cancelled);}
        if let Some(existing)=&record.producers.as_ref().filter(|registry|registry.session.is_some()) {
            if existing.session!=Some(session) || existing.specs!=specs || existing.policy!=policy || existing.writer.is_some()!=automatic {
                return Err(DataFlowError::Invalid("producer coverage, mode or writer changed".into()));}
        } else {
            let incarnation=NEXT_REGISTRY.try_update(Ordering::Relaxed,Ordering::Relaxed,|n|n.checked_add(1))
                .map_err(|_|DataFlowError::Exhausted("producer incarnation".into()))?;
            let (contexts,context_high)=record.producers.take().map(|registry|(registry.contexts,registry.context_high)).unwrap_or_default();
            record.producers=Some(Registry {session:Some(session),contexts,context_high,incarnation,lanes:specs.iter().map(|_|Lane {operations:Vec::new(),retired:0,sealed:false}).collect(),
                specs:specs.clone(),first_failed:None,policy,finalization:None,writer});
        }
        let incarnation=record.producers.as_ref().unwrap().incarnation;
        Ok((0..specs.len()).map(|index|ProducerToken {owner,request,session,incarnation,index:index as u32}).collect())
    }
    /// Count is the number of accepted submissions, not a page length or GPU
    /// event. Zero-work ranks must seal count=0 as well. No future work is implied.
    pub fn seal_publication_producer(&self,producer:ProducerToken,count:u64)->Result<()> {
        let mut state=self.shared.state.lock();
        self.check_submission(&state,producer.owner,producer.request,&[])?;
        let record=state.owners.get_mut(&producer.owner.id).unwrap().requests.get_mut(&producer.request)
            .ok_or_else(||DataFlowError::NotFound("publication request".into()))?;
        if record.cancelled {return Err(DataFlowError::Cancelled);}
        let registry=registry(record,producer)?;
        if registry.lanes[producer.index()].accepted()!=count {
            return Err(DataFlowError::Invalid("producer seal does not cover accepted frontier".into()));
        }
        record.producers.as_mut().unwrap().lanes[producer.index()].sealed=true;
        drop(state);self.shared.events.notify();Ok(())
    }
    /// Read-only local drain snapshot, NOT finalization, a GPU/rank fence or a
    /// distributed manifest receipt. Unsealed empty lanes prevent Drained.
    pub fn poll_publication(&self,owner:OwnerToken,request:u64)->Result<PublicationReport> {
        let state=self.shared.state.lock();self.check_submission(&state,owner,request,&[])?;
        let record=state.owners[&owner.id].requests.get(&request)
            .ok_or_else(||DataFlowError::NotFound("publication request".into()))?;
        let registry=record.producers.as_ref().ok_or_else(||DataFlowError::NotFound("publication producers".into()))?;
        let session=registry.session.ok_or_else(||DataFlowError::Invalid("native publication context requires finish_publications".into()))?;
        let producers:Vec<_>=registry.lanes.iter().zip(&registry.specs).enumerate().map(|(index,(lane,spec))| {
            let committed=lane.operations.iter().take_while(|operation|state.jobs[&record.operations[operation].job].progress()==Progress::Committed).count();
            ProducerProgress {producer:ProducerToken {owner,request,session,incarnation:registry.incarnation,index:index as u32},
                spec:*spec,accepted:lane.accepted(),committed:lane.retired+committed as u64,retired:lane.retired,sealed:lane.sealed}
        }).collect();
        let status=if let Some(operation)=registry.first_failed {
                PublicationDrain::Failed {operation,quarantined:state.jobs[&record.operations[&operation].job].progress()==Progress::Quarantined}
            } else if record.cancelled {PublicationDrain::Cancelled}
            else if producers.iter().any(|p|!p.sealed) {PublicationDrain::AwaitingSeal}
            else if producers.iter().any(|p|p.accepted!=p.committed)
                || registry.finalization.is_some_and(|op|state.jobs[&record.operations[&op].job].progress()!=Progress::Committed) {PublicationDrain::Pending}
            else {PublicationDrain::Drained};
        let finalization=registry.finalization.map(|operation|OperationReport {
            operation,status:state.jobs[&record.operations[&operation].job].status(),
        });
        Ok(PublicationReport {session,state:status,producers,finalization})
    }
}
fn registry(record:&Request,token:ProducerToken)->Result<&Registry> {
    let registry=record.producers.as_ref().ok_or_else(||DataFlowError::NotFound("publication producer".into()))?;
    if registry.session!=Some(token.session) || registry.incarnation!=token.incarnation || token.index()>=registry.lanes.len() {
        return Err(DataFlowError::Stale("publication producer incarnation".into()));
    }
    Ok(registry)
}
pub(super) fn check_submission(state:&State,owner:OwnerToken,request:u64,kind:&str,
    producer:Option<ProducerBatch>,specs:&[(u64,[u8;32])])->Result<()> {
    let record=state.owners[&owner.id].requests.get(&request);
    if kind=="history_finalize" {
        let registry=record.and_then(|r|r.producers.as_ref())
            .ok_or_else(||DataFlowError::NotFound("finalization producers".into()))?;
        if registry.policy.is_none() || specs.len()!=1 || producer.is_some()
            || registry.finalization.is_some_and(|operation|operation!=specs[0].0) {
            return Err(DataFlowError::Invalid("one finalization per registered history request".into()));
        }
    }
    let Some(batch)=producer else {
        if kind=="history_publication" && record.is_some_and(|r|r.producers.is_some()) {
            return Err(DataFlowError::Invalid("registered publication requires producer identity".into()));
        }
        return Ok(());
    };
    if batch.token.owner!=owner || batch.token.request!=request || kind!="history_publication" {
        return Err(DataFlowError::Stale("publication producer request".into()));
    }
    let record=record.ok_or_else(||DataFlowError::NotFound("publication request".into()))?;
    let registry=registry(record,batch.token)?;let lane=&registry.lanes[batch.token.index()];
    let mut next=lane.accepted();
    for (index,(operation,_)) in specs.iter().enumerate() {
        let sequence=batch.first.checked_add(index as u64).ok_or_else(||DataFlowError::Invalid("producer sequence overflow".into()))?;
        if sequence<lane.retired {return Err(DataFlowError::Stale("retired producer sequence".into()));}
        if sequence<lane.accepted() {
            if lane.operations[(sequence-lane.retired) as usize]!=*operation {return Err(DataFlowError::Invalid("producer sequence payload changed".into()));}
        } else {
            if record.cancelled {return Err(DataFlowError::Cancelled);}
            if lane.sealed {return Err(DataFlowError::Stale("sealed publication producer".into()));}
            if sequence!=next || record.operations.contains_key(operation) {
                return Err(DataFlowError::Invalid("producer sequence gap or reused operation".into()));
            }
            next=next.checked_add(1).ok_or_else(||DataFlowError::Invalid("producer count overflow".into()))?;
        }
    }
    Ok(())
}
pub(super) fn predecessor(state:&State,owner:OwnerToken,request:u64,batch:ProducerBatch,
    specs:&[(u64,[u8;32])],index:usize)->Option<u64> {
    if index>0 {Some(specs[index-1].0)} else if batch.first>0 {
        let lane=&state.owners[&owner.id].requests[&request].producers.as_ref().unwrap().lanes[batch.token.index()];
        (batch.first>lane.retired).then(||lane.operations[(batch.first-lane.retired-1) as usize])
    } else {None}
}
/// Preserve the first observed failure identity, not another copy of its result.
pub(in crate::global_param::transfers) fn note_publication_failure(state:&mut State,job:u64) {
    if !matches!(state.jobs[&job].progress(),Progress::Failed|Progress::Quarantined) {return;}
    let Some(binding)=state.jobs[&job].binding else {return;};
    let record=state.owners.get_mut(&binding.owner).unwrap().requests.get_mut(&binding.request).unwrap();
    let Some(registry)=&mut record.producers else {return;};
    if registry.first_failed.is_some() {return;}
    registry.first_failed=registry.lanes.iter().flat_map(|lane|&lane.operations)
        .chain(registry.finalization.iter()).find(|operation|record.operations[operation].job==job).copied();
}

pub(in crate::global_param::transfers) fn finalization_scope(state:&State,owner:OwnerToken,request:u64,
    session:SessionToken)->Result<(Vec<u8>,Vec<ProducerToken>)> {
    let registry=state.owners[&owner.id].requests.get(&request).and_then(|r|r.producers.as_ref())
        .ok_or_else(||DataFlowError::NotFound("finalization producers".into()))?;
    if registry.session!=Some(session) {return Err(DataFlowError::Stale("finalization session".into()));}
    let policy=registry.policy.clone().ok_or_else(||DataFlowError::Invalid("history generation mode was not registered".into()))?;
    let tokens=(0..registry.lanes.len()).map(|index|ProducerToken {owner,request,session,
        incarnation:registry.incarnation,index:index as u32}).collect();
    Ok((policy,tokens))
}
pub(in crate::global_param::transfers) fn sealed_counts(state:&State,tokens:&[ProducerToken])->Vec<u64> {
    tokens.iter().map(|token| {
        let record=&state.owners[&token.owner.id].requests[&token.request];
        let lane=&record.producers.as_ref().unwrap().lanes[token.index()];
        assert!(lane.sealed);lane.accepted()
    }).collect()
}
pub(in crate::global_param::transfers) fn publication_writer(state:&State,owner:OwnerToken,request:u64,
    automatic:bool)->Result<Option<Arc<SessionWriter>>> {
    let writer=state.owners[&owner.id].requests.get(&request).and_then(|r|r.producers.as_ref()).and_then(|r|r.writer.as_ref());
    if automatic!=writer.is_some() {return Err(DataFlowError::Invalid("publication must match registered writer mode".into()));}
    Ok(writer.cloned())
}
pub(in crate::global_param::transfers) fn writer_failure(state:&State,binding:Option<Binding>)->Option<u64> {
    let binding=binding?;let record=&state.owners[&binding.owner].requests[&binding.request];
    let operation=record.producers.as_ref()?.first_failed?;Some(record.operations[&operation].job)
}

impl Registry {
    pub(super) fn with_context(context:super::publication_context::WriterContext)->Self {
        Self {context_high:context.id(),contexts:vec![context],session:None,incarnation:0,specs:vec![],lanes:vec![],
            first_failed:None,policy:None,finalization:None,writer:None}
    }
}
