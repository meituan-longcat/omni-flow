//! One current local session state backed by shared per-session replica leases.
//! Not the Compute Flow prepare/publish provider or a distributed manifest.
use super::replicas::{ReplicaStore,ReplicaLease,ReplicaKey,PageIdentity,ReplicaAddress};
use crate::lifecycle::RequestScope;
use crate::types::{DataFlowError,Result};
use parking_lot::{Mutex,RwLock};
use serde::{Deserialize,Serialize};
use std::{collections::{HashMap,HashSet},sync::{Arc,atomic::{AtomicU64,AtomicUsize,Ordering}}};

#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct SessionLimits {pub max_sessions:usize,pub max_streams:usize,pub max_pages_per_session:usize,pub max_retained_pages:usize,pub max_publication_pages:usize,pub max_retained_bytes:usize}
impl SessionLimits {
    pub fn validate(&self)->Result<()> {
        if self.max_sessions==0 || self.max_sessions>crate::global_param::limits::DEFAULT_TABLE_LIMIT || self.max_streams==0 || self.max_streams>crate::types::MAX_MODEL_COMPONENTS+crate::global_param::limits::MAX_CHECKPOINT_FIELDS
            || self.max_pages_per_session==0 || self.max_pages_per_session>1_048_576
            || self.max_retained_pages<self.max_pages_per_session || self.max_retained_pages>16_777_216
            || self.max_publication_pages<self.max_pages_per_session || self.max_publication_pages>16_777_216
            || self.max_retained_bytes==0 {return Err(DataFlowError::Invalid("session limits".into()));}
        Ok(())
    }
}
#[derive(Clone,Copy,Debug,Deserialize,Serialize,PartialEq,Eq,Hash)]
#[serde(deny_unknown_fields)]
pub struct SessionToken {pub epoch:u64,pub instance:u64,pub id:u64}
#[derive(Clone,Serialize,PartialEq,Eq)]
pub struct PageRef {pub page:PageIdentity,pub replica:ReplicaKey}
#[derive(Clone,Serialize,PartialEq,Eq)]
pub struct StreamUpdate {pub stream:String,pub start:usize,pub pages:Vec<PageRef>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamQuery {pub stream:String,pub page_ids:Vec<u64>}
pub(crate) struct HeldPage {address:Arc<ReplicaAddress>,pub(crate) lease:Arc<ReplicaLease>,descriptor:std::sync::OnceLock<Arc<crate::global_param::metadata::redis::JointDescriptor>>,owner:std::sync::Weak<SessionPages>,_retained:capacity::Charge}
/// Derived lookup index into the same canonical page holders as the streams.
/// It neither owns an independent physical lease nor outlives its capacity
/// accounting: every view shares the original HeldPage and its release edge.
#[derive(Default)]
pub(crate) struct ReplicaInventory {
    entries:HashMap<Arc<ReplicaAddress>,Arc<HeldPage>,ahash::RandomState>,
}
impl ReplicaInventory {
    pub(crate) fn len(&self)->usize {self.entries.len()}
    pub(crate) fn get(&self,key:&ReplicaAddress)->Option<&Arc<ReplicaLease>> {self.entries.get(key).map(|page|&page.lease)}
    pub(crate) fn keys(&self)->impl Iterator<Item=&ReplicaAddress> {self.entries.keys().map(Arc::as_ref)}
    pub(crate) fn values(&self)->impl Iterator<Item=&Arc<ReplicaLease>> {self.entries.values().map(|page|&page.lease)}
    pub(crate) fn iter(&self)->impl Iterator<Item=(&ReplicaAddress,&Arc<ReplicaLease>)> {
        self.entries.iter().map(|(key,page)|(key.as_ref(),&page.lease))
    }
    pub(crate) fn extend_with(&self,added:&[Arc<HeldPage>])->Sources {
        let mut entries=HashMap::with_capacity_and_hasher(self.entries.len()+added.len(),ahash::RandomState::default());
        for (key,page) in &self.entries {
            entries.insert(key.clone(),page.clone());
        }
        for page in added {
            entries.entry(page.address.clone()).or_insert_with(||page.clone());
        }
        Arc::new(ReplicaInventory {entries})
    }
}
pub(crate) type Sources=Arc<ReplicaInventory>;
pub(crate) fn replica_inventory(streams:&Streams)->Sources {
    let total:usize=streams.values().map(|chain|chain.len()).sum();
    let mut entries=HashMap::with_capacity_and_hasher(total,ahash::RandomState::default());
    for chain in streams.values() {for page in chain.iter() {
        let key=&page.address;
        entries.entry(key.clone()).or_insert_with(||page.clone());
    }}
    Arc::new(ReplicaInventory {entries})
}
pub(crate) type Streams=HashMap<String,Arc<Vec<Arc<HeldPage>>>>;
#[derive(Clone)]
pub(crate) struct SessionState {pub(crate) number:u64,pub(crate) sources:Sources,pub(crate) streams:Streams,pub(crate) attachment:Option<Arc<Attachment>>}
#[path="sessions/index.rs"]
pub mod index;
#[path="sessions/capacity.rs"]
mod capacity;
#[path="sessions/pages.rs"]
mod pages;
use pages::SessionPages;
#[cfg(test)]
#[path="sessions/holders.rs"]
mod holders;
#[cfg(test)]
pub(crate) use holders::SessionHolders;
struct Session {closed:bool,state:SessionState,pages:Arc<SessionPages>,writer:std::sync::Weak<SessionWriter>,writer_epoch:u64}
#[path="sessions/writer.rs"]
mod writer;
pub(crate) use writer::{SessionWriter,CommitVersion};
#[path="sessions/resources.rs"]
mod resources;
#[path="sessions/attachment.rs"]
mod attachment;
#[path="sessions/publication.rs"]
mod publication;
pub(crate) use attachment::Attachment;
pub use resources::{SessionResources,SessionIdentity};
/// Resource adapters implement their own retention policy. The cleanup lane
/// knows neither schemas nor parameter names.
#[async_trait::async_trait]
pub trait SessionMaintenance:Send+Sync {
    async fn cleanup_idle(&self,metadata:&super::metadata::redis::RedisMetadata,endpoint:&str)->Result<usize>;
}
pub struct SessionStore {
    epoch:u64,instance:u64,next:Arc<AtomicU64>,limits:SessionLimits,replicas:Arc<ReplicaStore>,capacity:Arc<capacity::SessionCapacity>,
    sessions:RwLock<HashMap<u64,Arc<Mutex<Session>>>>,active_matches:Arc<AtomicUsize>,
    retention:Mutex<HashMap<String,std::sync::Weak<SessionPages>>>,
}
impl SessionStore {
    pub fn new(epoch:u64,limits:SessionLimits,replicas:Arc<ReplicaStore>)->Result<Self> {
        limits.validate()?;if epoch==0 {return Err(DataFlowError::Invalid("zero session epoch".into()));}
        static NEXT_INSTANCE:AtomicU64=AtomicU64::new(1);
        let instance=NEXT_INSTANCE.try_update(Ordering::Relaxed,Ordering::Relaxed,|n|n.checked_add(1))
            .map_err(|_|DataFlowError::Exhausted("session store identity".into()))?;
        let capacity=capacity::SessionCapacity::new(limits.clone(),replicas.capacity_events());
        Ok(Self {epoch,instance,next:Arc::new(AtomicU64::new(1)),limits,replicas,capacity,sessions:RwLock::new(HashMap::new()),active_matches:Arc::new(AtomicUsize::new(0)),retention:Mutex::new(HashMap::new())})
    }
    fn next(&self)->Result<u64> {self.next.try_update(Ordering::Relaxed,Ordering::Relaxed,|n|n.checked_add(1)).map_err(|_|DataFlowError::Exhausted("session sequence".into()))}
    fn session(&self,token:SessionToken)->Result<Arc<Mutex<Session>>> {
        if token.epoch!=self.epoch || token.instance!=self.instance {return Err(DataFlowError::Stale("session epoch or store".into()));}
        self.sessions.read().get(&token.id).cloned().ok_or_else(||DataFlowError::NotFound("session".into()))
    }
    pub(crate) fn require_local_publication(&self,token:SessionToken)->Result<()> {
        self.session(token)?.lock().pages.require_local_publication()
    }
    pub fn open(&self)->Result<SessionToken> {
        self.open_inner(None,None)
    }
    /// The caller supplies an opaque parameter/session identity. Rebuilding
    /// local metadata never creates another physical page holder for it.
    pub fn open_with_retention_key(&self,key:&str)->Result<SessionToken> {
        if key.is_empty() || key.len()>4096 {return Err(DataFlowError::Invalid("session retention identity".into()));}
        self.open_inner(Some(key),Some(key))
    }
    pub fn open_named(&self,parameter:&str,session_id:&str)->Result<SessionToken> {
        if parameter.is_empty() || session_id.is_empty() || parameter.len()>1024 || session_id.len()>1024 {
            return Err(DataFlowError::Invalid("session resource identity".into()));
        }
        let key=serde_json::to_string(&(parameter,session_id))?;
        self.open_inner(Some(&key),Some(session_id))
    }
    fn open_inner(&self,key:Option<&str>,session_id:Option<&str>)->Result<SessionToken> {
        let mut sessions=self.sessions.write();if sessions.len()>=self.limits.max_sessions {return Err(DataFlowError::Exhausted("session count".into()));}
        let id=self.next()?;
        let token=SessionToken {epoch:self.epoch,instance:self.instance,id};
        let create=||Arc::new(SessionPages::new(token,session_id.map(str::to_owned),self.replicas.clone(),self.capacity.clone()));
        let pages=if let Some(key)=key {
            let mut retention=self.retention.lock();
            if let Some(pages)=retention.get(key).and_then(std::sync::Weak::upgrade) {pages}
            else {
                if retention.len()>=self.limits.max_sessions {retention.retain(|_,pages|pages.strong_count()>0);}
                if retention.len()>=self.limits.max_sessions {return Err(DataFlowError::Exhausted("session retention identities".into()));}
                let pages=create();retention.insert(key.into(),Arc::downgrade(&pages));pages
            }
        } else {create()};
        sessions.insert(id,Arc::new(Mutex::new(Session {closed:false,pages,writer:std::sync::Weak::new(),writer_epoch:0,state:SessionState {number:0,sources:Arc::new(ReplicaInventory::default()),streams:HashMap::new(),attachment:None}})));
        Ok(token)
    }
    /// Atomic multi-stream splice. All physical pages must already be Ready.
    /// The same version comparison governs history and KV, including truncation.
    pub fn commit(&self,token:SessionToken,expected:u64,updates:Vec<StreamUpdate>)->Result<u64> {
        if updates.is_empty() {return Err(DataFlowError::Invalid("session stream batch".into()));}
        self.commit_projected(token,expected,updates,None,|old,_| {
            if old.attachment.is_some() {return Err(DataFlowError::Invalid("typed session requires its publication adapter".into()));}
            Ok(None)
        })
    }
    /// Resource-specific validation/derivation runs off-lock over real leases.
    /// A single CAS installs streams and their derived immutable data together.
    pub(crate) fn commit_projected(&self,token:SessionToken,expected:u64,updates:Vec<StreamUpdate>,
        scope:Option<&RequestScope>,project:impl FnOnce(&SessionState,&Streams)->Result<Option<Arc<Attachment>>>) -> Result<u64> {
        self.commit_projected_with_gate(token,expected,updates,scope,project,||Ok(()))
    }
    pub(crate) fn commit_projected_with_gate(&self,token:SessionToken,expected:u64,updates:Vec<StreamUpdate>,
        scope:Option<&RequestScope>,project:impl FnOnce(&SessionState,&Streams)->Result<Option<Arc<Attachment>>>,
        gate:impl FnOnce()->Result<()>) -> Result<u64> {
        self.commit_versioned(token,CommitVersion::Exact(expected),updates,scope,0,|old,streams,_|project(old,streams),gate)
    }
    pub(crate) fn commit_versioned(&self,token:SessionToken,selection:CommitVersion<'_>,updates:Vec<StreamUpdate>,
        scope:Option<&RequestScope>,projection_bytes:usize,project:impl FnOnce(&SessionState,&Streams,capacity::Charge)->Result<Option<Arc<Attachment>>>,
        gate:impl FnOnce()->Result<()>) -> Result<u64> {
        self.commit_versioned_sources(token,selection,updates,scope,projection_bytes,&HashMap::new(),project,gate)
    }
    pub(crate) fn commit_versioned_sources(&self,token:SessionToken,selection:CommitVersion<'_>,updates:Vec<StreamUpdate>,
        scope:Option<&RequestScope>,projection_bytes:usize,held:&crate::global_param::replicas::ReplicaSources,
        project:impl FnOnce(&SessionState,&Streams,capacity::Charge)->Result<Option<Arc<Attachment>>>,gate:impl FnOnce()->Result<()>) -> Result<u64> {
        if let Some(scope)=scope {self.check_scope(scope)?;}
        if updates.len()>self.limits.max_streams {return Err(DataFlowError::Invalid("session stream batch".into()));}
        let mut names=HashSet::new();
        for update in &updates {
            if update.stream.is_empty() || update.stream.len()>128 || !names.insert(&update.stream)
                || update.pages.len()>self.limits.max_pages_per_session {return Err(DataFlowError::Invalid("session stream update".into()));}
        }
        let session=self.session(token)?;
        let (old,writer_epoch,pages)={let state=session.lock();selection.check(&state,token,scope)?;(state.state.clone(),state.writer_epoch,state.pages.clone())};
        let expected=old.number;
        let number=expected.checked_add(1).ok_or_else(||DataFlowError::Exhausted("session version".into()))?;
        let streams=old.streams.clone();
        // Reject oversized splices before acquiring physical leases. Unchanged
        // streams share their immutable vectors; only touched chains are copied.
        let mut planned=streams.values().map(|chain|chain.len()).sum::<usize>();
        let mut stream_count=streams.len();
        for update in &updates {
            let previous=streams.get(&update.stream).map_or(0,|chain|chain.len());
            if update.start>previous {return Err(DataFlowError::Invalid("session splice gap".into()));}
            if !streams.contains_key(&update.stream) {stream_count+=1;}
            planned=planned.checked_sub(previous).and_then(|n|n.checked_add(update.start))
                .and_then(|n|n.checked_add(update.pages.len())).ok_or_else(||DataFlowError::Exhausted("session page count".into()))?;
        }
        if stream_count>self.limits.max_streams || planned>self.limits.max_pages_per_session {return Err(DataFlowError::Exhausted("session page/stream capacity".into()));}
        let updates=updates.into_iter().filter(|u|old.streams.get(&u.stream).is_none_or(|chain|
            chain.len()!=u.start+u.pages.len() || chain[u.start..].iter().zip(&u.pages).any(|(a,b)|a.page()!=&b.page || a.replica()!=&b.replica))).collect::<Vec<_>>();
        let references=updates.iter().flat_map(|u|u.pages.iter()).cloned().collect::<Vec<_>>();
        let addresses=references.iter().map(|p|self.replicas.resolve_replica(&p.page,&p.replica).map(Arc::new)).collect::<Result<Vec<_>>>()?;
        self.capacity.check_commit_footprint(addresses,projection_bytes,&old)?;
        let (prepared,attachment_charge)=pages.acquire_ordered(&references,held,projection_bytes)?;
        // Own candidate resources and their charge together on every error or
        // unwind path; drop leases/derived data before returning quota.
        let mut candidate=SessionState {number,sources:old.sources.clone(),streams,attachment:None};
        let mut prepared=prepared.into_iter();
        for update in updates {
            if let Some(scope)=scope {scope.check()?;}
            let chain=Arc::make_mut(candidate.streams.entry(update.stream).or_default());
            if update.start>chain.len() {return Err(DataFlowError::Invalid("session splice gap".into()));}
            chain.truncate(update.start);
            for reference in update.pages {
                if let Some(scope)=scope {scope.check()?;}
                // A stream is a homogeneous parameter/revision/schema/component.
                if let Some(first)=chain.first() {
                    let a=first.page();let b=&reference.page;
                    if (&a.parameter,&a.revision,&a.schema,&a.component)!=(&b.parameter,&b.revision,&b.schema,&b.component) {
                        return Err(DataFlowError::Invalid("mixed identities within session stream".into()));
                    }
                }
                chain.push(prepared.next().expect("prepared session order"));
            }
        }
        if candidate.streams.len()!=old.streams.len() || candidate.streams.iter().any(|(name,chain)|old.streams.get(name).is_none_or(|old|!Arc::ptr_eq(old,chain))) {
            candidate.sources=replica_inventory(&candidate.streams);
        }
        candidate.attachment=project(&old,&candidate.streams,attachment_charge).map_err(|error|match error {
            // Only the atomic reservation above owns this capacity ticket.
            // A transport/projector error cannot be retried on that signal.
            DataFlowError::Capacity(message)=>DataFlowError::Transfer(format!("projection capacity after reservation: {message}")),
            other=>other,
        })?;
        if let Some(scope)=scope {scope.check()?;}
        let current=candidate;
        // Real reads/projection have finished. The scheduler admission gate is
        // outside session/replica locks; the CAS below rechecks cancellation.
        gate()?;
        let retired={let mut state=session.lock();
            if let Some(scope)=scope {if let Err(error)=scope.check() {drop(state);drop(current);return Err(error);}}
            if state.closed || state.state.number!=expected || state.writer_epoch!=writer_epoch {
                drop(state);drop(current);return Err(DataFlowError::Stale("concurrent session mutation or writer handoff".into()));}
            if let Err(error)=selection.check(&state,token,scope) {drop(state);drop(current);return Err(error);}
            selection.committed();
            std::mem::replace(&mut state.state,current)};
        drop(retired);drop(old);Ok(number)
    }
    pub fn close(&self,token:SessionToken,expected:u64)->Result<()> {
        drop(self.close_retained(token,expected)?);Ok(())
    }
    // The caller may hold a cache registry lock. Transfer only the existing
    // closed object so physical reference destructors can run after that lock.
    fn close_retained(&self,token:SessionToken,expected:u64)->Result<Arc<Mutex<Session>>> {
        let session=self.session(token)?;
        {let mut state=session.lock();if state.closed || state.state.number!=expected {return Err(DataFlowError::Stale("session close version".into()));}
            if state.writer.upgrade().is_some() {return Err(DataFlowError::Busy("session writer still owned by request".into()));}state.closed=true;}
        let retired=self.sessions.write().remove(&token.id);drop(retired);Ok(session)
    }
    pub fn active(&self)->bool {!self.sessions.read().is_empty() || self.active_matches.load(Ordering::Acquire)!=0}
    /// Unique (session, page identity, replica) holds plus publication source
    /// references. Operation views share the current session retention ledger.
    pub fn retained_pages(&self)->usize {self.capacity.retained_pages()}
    pub fn retained_bytes(&self)->usize {self.capacity.retained_bytes()}
    pub fn retained_sessions(&self)->usize {self.capacity.retained_sessions()}
    pub fn operation_views(&self)->usize {self.active_matches.load(Ordering::Acquire)}
    pub fn publication_pages(&self)->usize {self.capacity.publication_pages()}
    pub fn waiting_publication_pages(&self)->usize {self.capacity.waiting_publication_pages()}
    pub(crate) fn capacity_ticket(&self)->crate::memory::CapacityTicket {self.capacity.ticket()}
    pub(crate) fn check_scope(&self,scope:&RequestScope)->Result<()> {
        scope.check()?;
        if scope.owner().epoch!=self.epoch {return Err(DataFlowError::Stale("session request epoch".into()));}
        Ok(())
    }
}

#[cfg(test)]
mod configured_capacity_tests {
    use super::*;
    #[test]
    fn large_multicomponent_session_keeps_finite_native_limits() {
        let mut limits=SessionLimits {max_sessions:1024,max_streams:320,
            max_pages_per_session:524288,max_retained_pages:8388608,
            max_publication_pages:8388608,max_retained_bytes:1024*1024*1024};
        assert!(limits.validate().is_ok());
        limits.max_pages_per_session=1048577;
        assert!(limits.validate().is_err());
        limits.max_pages_per_session=524288;
        limits.max_retained_pages=16777217;
        assert!(limits.validate().is_err());
        limits.max_retained_pages=262144;
        assert!(limits.validate().is_err());
    }
}

#[cfg(test)]
#[path="sessions/cache.rs"]
mod cache;
#[cfg(test)]
pub use cache::SessionCache;

#[path="sessions/relocation.rs"]
mod relocation;
