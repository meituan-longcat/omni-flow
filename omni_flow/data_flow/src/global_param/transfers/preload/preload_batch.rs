//! One-shot command collection for an allocator-supplied connection roster.
//! Entries are pending commands, never partial data-copy completion records.
use super::*;
use super::preload_control::Control;
use super::preload_protocol::{Desired,page_bytes,replica_bytes};
use crate::lifecycle::RequestScope;
use std::net::TcpStream;

/// Immutable logical member identity supplied by allocation, not a count of
/// observed sockets. Several members may belong to the same provider.
#[derive(Clone,Debug,Serialize,serde::Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct PreloadSourceMember {pub participant:String,pub provider:String,pub epoch:u64}
impl PreloadSourceMember {
    pub(crate) fn from_producer(owner:OwnerToken,request:u64,operation:u64,
        participant:crate::global_param::request_refs::RankComponent,replica:&ReplicaKey)->Result<Self> {
        let identity=serde_json::to_vec(&(&replica.location.endpoint,owner,request,operation,participant))?;
        let source=Self {participant:blake3::hash(&identity).to_hex().to_string(),
            provider:replica.location.endpoint.clone(),epoch:replica.location.epoch};
        source.validate()?;Ok(source)
    }
    pub fn validate(&self)->Result<()> {
        if self.participant.is_empty() || self.participant.len()>256 || self.provider.is_empty()
            || self.provider.len()>256 || self.epoch==0 {
            return Err(DataFlowError::Invalid("assigned preload source identity".into()));
        }
        Ok(())
    }
}

/// Immutable per-source page projection of the allocation. Page identities
/// include component and content version; several sources may cover one page.
#[derive(Clone,Debug,Serialize,serde::Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct PreloadSourceAssignment {pub source:PreloadSourceMember,pub pages:Vec<PageIdentity>}
/// Original live publication evidence; IDs are resolved against the source
/// MM's request ledger and never trusted as a serialized completion proof.
#[derive(Clone,Debug,Serialize,serde::Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub struct PreloadProducer {
    pub request:u64,pub operation:u64,pub allocation_operation:u64,
    /// Explicit original collection receipt; never inferred after ACK loss.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub group_operation:Option<u64>,
    pub participant:crate::global_param::request_refs::RankComponent}
impl PreloadSourceAssignment {
    pub fn validate(&self)->Result<()> {
        self.source.validate()?;
        let mut unique=std::collections::BTreeSet::new();
        for page in &self.pages {page.validate()?;if !unique.insert(page) {
            return Err(DataFlowError::Invalid("duplicate preload assigned page".into()));
        }}
        Ok(())
    }
}

pub(super) enum Commands {Stream(Arc<Control>),Batch(Batch,Vec<super::preload::PreloadBinding>,Option<PreloadTarget>)}
impl Commands {
    /// A connected publication is useful to matching before its first target
    /// reservation exists. Join only when its entire declared target working
    /// set fits now; a cold allocation can still revoke it under pressure.
    /// This is a conservative observation, never a capacity/IO authority.
    pub fn can_join(&self,store:&crate::global_param::replicas::ReplicaStore,available_bytes:usize)->bool {
        let Self::Batch(batch,bindings,_)=self else {return false};
        if batch.closed.load(Ordering::Acquire)
            || batch.staged_active.load(Ordering::Acquire)
            || batch.scope.check().is_err()
            || !batch.collection.lock().members.iter().any(Option::is_some) {return false;}
        let footprint=batch.join_footprint.get_or_init(|| {
            let mut unique=HashSet::new();let mut needed:HashMap<crate::memory::Location,usize>=HashMap::new();let mut bytes=0usize;
            for page in batch.assigned.iter().flat_map(|member|&member.pages) {
                for binding in bindings.iter().filter(|binding|binding.matches(page)) {
                    if !unique.insert((page,&binding.target)) {continue;}
                    *needed.entry(binding.target.location.clone()).or_insert(0usize)+=1;
                    // Allow the destination and a same-sized staging copy without
                    // reserving either. Real admission retains its original fence.
                    bytes=binding.bytes.checked_mul(2).and_then(|n|bytes.checked_add(n))?;
                }
            }
            (!needed.is_empty()).then(||(bytes,needed.into_iter().collect()))
        });
        let Some((bytes,needed))=footprint.as_ref() else {return false};
        *bytes<=available_bytes && needed.iter()
            .all(|(location,count)|store.pool_usage(location).is_ok_and(|usage|usage.available>=*count))
    }
    pub fn touches_targets<'a>(&self,targets:&[&'a ReplicaKey])->bool {
        let Self::Batch(_,bindings,_)=self else {return false};
        targets.iter().any(|target|bindings.iter().any(|binding|
            binding.target==**target || binding.fallback.as_ref()==Some(*target)))
    }
    pub fn conflicts_targets<'a>(&self,session:Option<&str>,mut targets:impl Iterator<Item=&'a ReplicaKey>)->bool {
        let Self::Batch(batch,bindings,_)=self else {return false};
        // Cold allocations have no page identity yet. A real demand for the
        // same session/pool still takes over the entire speculative batch,
        // including a generation waiting only for empty source commands.
        session.is_some() && batch.scope.session_id()==session
            && targets.any(|target|bindings.iter().any(|binding|
                binding.target==*target || binding.fallback.as_ref()==Some(target)))
    }
    pub fn conflicts<'a,P:std::borrow::Borrow<PageIdentity>>(&self,mut pages:impl Iterator<Item=(P,&'a ReplicaKey)>)->bool {
        let Self::Batch(batch,bindings,_)=self else {return false};
        pages.any(|(page,target)| {
            let page=page.borrow();
            batch.assigned.iter().any(|member|member.pages.binary_search(page).is_ok())
                && bindings.iter().any(|binding|binding.matches(page)
                    && (binding.target==*target || binding.fallback.as_ref()==Some(target)))
        })
    }
    pub fn reserved_connections(&self)->usize {match self {Self::Stream(_)=>1,Self::Batch(batch,_,_)=>batch.assigned.len()}}
    pub fn session_id(&self)->Option<&str> {
        match self {
            Self::Stream(control)=>control.session_id(),
            Self::Batch(batch,_,_)=>batch.scope.session_id()}
    }
    pub fn target(&self) -> Option<&PreloadTarget> {
        match self {
            Self::Stream(_) => None,
            Self::Batch(_, _, target) => target.as_ref(),
        }
    }
    pub fn poll(&self)->Result<bool> {match self {Self::Stream(control)=>control.poll(),Self::Batch(batch,_,_)=>batch.poll()}}
    pub fn take(&self)->Result<Option<Desired>> {match self {Self::Stream(control)=>Ok(control.take()),Self::Batch(batch,_,_)=>batch.take()}}
    pub fn ready(&self,version:u64)->Result<()> {match self {Self::Stream(control)=>control.ready(version),Self::Batch(batch,_,_)=>batch.ready(version)}}
    pub fn attach(&self,member:&PreloadSourceMember,channel:TcpStream,session:Option<&str>,target:Option<&PreloadTarget>,close:Box<dyn Fn()+Send+Sync>)->Result<()> {match self {
        Self::Batch(batch,_,expected)=>{
            if expected.as_ref()!=target {return Err(DataFlowError::Stale("preload target differs from installed allocation".into()));}
            if session.is_some_and(|session|batch.scope.session_id()!=Some(session)) {return Err(DataFlowError::Stale("preload allocation belongs to another session".into()));}
            batch.attach_owned(member,channel,close)
        },Self::Stream(_)=>Err(DataFlowError::Invalid("operation is not an assigned preload batch".into()))}}
    pub fn cancel(&self) {match self {Self::Stream(control)=>control.cancel(),Self::Batch(batch,_,_)=>batch.cancel()}}
    pub fn set_staged_active(&self, active: bool) {
        if let Self::Batch(batch, _, _) = self {
            batch.staged_active.store(active, Ordering::Release);
        }
    }
}
struct Collection {members:Vec<Option<Arc<Control>>>,pending:Vec<Option<Desired>>,deadline:Option<Instant>,dispatched:bool}
pub(super) struct Batch {
    assigned:Vec<PreloadSourceAssignment>,scope:Arc<RequestScope>,collection:Mutex<Collection>,
    max_pages:usize,max_bytes:usize,timeout:Duration,closed:AtomicBool,close:Box<dyn Fn()+Send+Sync>,
    join_footprint:std::sync::OnceLock<Option<(usize,Vec<(crate::memory::Location,usize)>)>>,
    staged_active:AtomicBool}
impl Batch {
    pub fn new(channels:Vec<TcpStream>,assigned:Vec<PreloadSourceAssignment>,scope:Arc<RequestScope>,max_pages:usize,max_bytes:usize,
        timeout:Duration,close:Box<dyn Fn()+Send+Sync>)->Result<Self> {
        if channels.is_empty() || channels.len()>64 {return Err(DataFlowError::Invalid("preload assigned connection bound".into()));}
        if channels.len()!=assigned.len() {return Err(DataFlowError::Invalid("preload assigned source coverage".into()));}
        let batch=Self::install(assigned,scope,max_pages,max_bytes,timeout,close)?;
        for (member,channel) in batch.assigned.iter().zip(channels) {batch.attach(&member.source,channel)?;}
        Ok(batch)
    }
    pub fn install(mut assigned:Vec<PreloadSourceAssignment>,scope:Arc<RequestScope>,max_pages:usize,max_bytes:usize,
        timeout:Duration,close:Box<dyn Fn()+Send+Sync>)->Result<Self> {
        if assigned.is_empty() || assigned.len()>64 {return Err(DataFlowError::Invalid("preload assigned source bound".into()));}
        let mut unique=std::collections::BTreeSet::new();
        for member in &assigned {member.validate()?;if !unique.insert(&member.source.participant) {return Err(DataFlowError::Invalid("duplicate assigned preload source".into()));}}
        // Page membership is immutable and unordered. Canonicalize in-place so
        // demand overlap checks do not multiply two complete page inventories.
        for member in &mut assigned {member.pages.sort_unstable();}
        let roster_bytes=assigned.iter().map(|member|std::mem::size_of::<PreloadSourceAssignment>()+member.source.participant.capacity()+member.source.provider.capacity()+member.pages.iter().map(|page|page_bytes(page)+128).sum::<usize>()).sum::<usize>();
        if roster_bytes>max_bytes/4 {return Err(DataFlowError::Capacity("preload assigned roster metadata bound".into()));}
        let pages=assigned.iter().flat_map(|member|&member.pages).collect::<std::collections::BTreeSet<_>>();
        if pages.len()>max_pages {return Err(DataFlowError::Capacity("preload assigned page union bound".into()));}
        let count=assigned.len();
        // Share the existing parser's validation, including timeout bounds,
        // before admitting an installed job with no attached channels yet.
        super::preload_protocol::Updates::with_timeout(max_pages,max_bytes/(count+1),timeout)?;
        Ok(Self {assigned,scope,collection:Mutex::new(Collection {members:(0..count).map(|_|None).collect(),
            pending:(0..count).map(|_|None).collect(),deadline:Some(Instant::now()+timeout),dispatched:false}),
            max_pages,max_bytes,timeout,closed:AtomicBool::new(false),close,join_footprint:std::sync::OnceLock::new(),
            staged_active:AtomicBool::new(false)})
    }
    fn attach(&self,member:&PreloadSourceMember,channel:TcpStream)->Result<()> {self.attach_owned(member,channel,Box::new(||{}))}
    fn attach_owned(&self,member:&PreloadSourceMember,channel:TcpStream,close:Box<dyn Fn()+Send+Sync>)->Result<()> {
        let mut collection=self.collection.lock();
        self.scope.check()?;
        if self.closed.load(Ordering::Acquire) || collection.dispatched {
            return Err(DataFlowError::Stale("assigned preload batch no longer accepts sources".into()));
        }
        if collection.deadline.is_some_and(|deadline|Instant::now()>=deadline) {
            return Err(DataFlowError::Stale("assigned preload collection expired".into()));
        }
        let index=self.assigned.iter().position(|expected|&expected.source==member)
            .ok_or_else(||DataFlowError::Invalid("source is not an installed preload member".into()))?;
        if collection.members[index].is_some() {return Err(DataFlowError::Stale("preload member already attached".into()));}
        let budget=self.max_bytes/(self.assigned.len()+1);
        let control=Control::new(channel,self.scope.clone(),self.max_pages,budget,self.timeout,close)?;
        control.bound_input(budget);collection.members[index]=Some(control);Ok(())
    }
    fn poll(&self)->Result<bool> {
        let result=self.poll_inner();if result.is_err() {self.cancel();}result
    }
    fn poll_inner(&self)->Result<bool> {
        if self.closed.load(Ordering::Acquire) {return Err(DataFlowError::Cancelled);}
        self.scope.check()?;
        let mut collection=self.collection.lock();
        if collection.deadline.is_some_and(|deadline|Instant::now()>=deadline) {
            return Err(DataFlowError::Transfer("assigned preload command collection timed out".into()));
        }
        let mut has_more=false;
        for index in 0..self.assigned.len() {
            let Some(member)=collection.members[index].clone() else {continue};
            has_more|=member.poll()?;
            if let Some(desired)=member.take() {
                // A batch is one allocation generation, not a subscription.
                if desired.version!=1 || collection.dispatched || collection.pending[index].is_some() {
                    return Err(DataFlowError::Stale("assigned preload member sent another command".into()));
                }
                let assignment=&self.assigned[index];
                let expected=assignment.pages.iter().collect::<std::collections::BTreeSet<_>>();
                if desired.pages.iter().collect::<std::collections::BTreeSet<_>>()!=expected {
                    return Err(DataFlowError::Invalid("preload command differs from allocated pages".into()));
                }
                let assigned=&assignment.source;
                if desired.sources.values().any(|rows|rows.is_empty() || rows.iter().any(|row|
                    row.provider!=assigned.provider || row.epoch.parse::<u64>().ok()!=Some(assigned.epoch))) {
                    return Err(DataFlowError::Invalid("preload descriptors do not belong to assigned source".into()));
                }
                collection.pending[index]=Some(desired);
            }
            if (collection.dispatched || collection.pending[index].is_some()) && member.pending_input() {
                return Err(DataFlowError::Stale("assigned preload member started another command".into()));
            }
        }
        if collection.pending.iter().all(Option::is_some) {
            if collection.deadline.is_some_and(|deadline|Instant::now()>=deadline) {
                return Err(DataFlowError::Transfer("assigned preload command collection timed out".into()));
            }
            // The timeout covers command collection, not scheduler admission
            // or the physical copy after the complete batch has arrived.
            collection.deadline=None;
        }
        Ok(has_more)
    }
    fn take(&self)->Result<Option<Desired>> {
        // Aggregation consumes pending commands. Any failure is terminal for
        // this generation; never leave a partially consumed collector alive.
        // Cancel after releasing the collection lock, retaining attachment
        // resources for the original worker's physical drain.
        let result=self.take_inner();if result.is_err() {self.cancel();}result
    }
    fn take_inner(&self)->Result<Option<Desired>> {
        let mut collection=self.collection.lock();
        if self.closed.load(Ordering::Acquire) {return Err(DataFlowError::Cancelled);}
        self.scope.check()?;
        if collection.dispatched || collection.pending.iter().any(Option::is_none) {return Ok(None);}
        if collection.deadline.is_some_and(|deadline|Instant::now()>=deadline) {
            return Err(DataFlowError::Transfer("assigned preload command collection timed out".into()));
        }
        let mut sources=std::collections::BTreeMap::<PageIdentity,Vec<crate::global_param::metadata::redis::PublishedReplica>>::new();
        let mut page_indices=std::collections::BTreeMap::<PageIdentity,u32>::new();
        let mut macro_blocks: Vec<super::preload_protocol::MacroBlockHint> = Vec::new();
        let mut bytes=0usize;
        for desired in collection.pending.iter_mut().filter_map(Option::take) {
            for (page, idx) in desired.page_indices {
                page_indices.entry(page).or_insert(idx);
            }
            for hint in desired.macro_blocks {
                if let Some(existing) = macro_blocks.iter_mut().find(|existing| {
                    existing.macro_page_id == hint.macro_page_id
                        && existing.parameter == hint.parameter
                        && existing.revision == hint.revision
                        && existing.schema == hint.schema
                }) {
                    if (hint.is_complete && !existing.is_complete)
                        || hint.fine_page_ids.len() > existing.fine_page_ids.len()
                        || (hint.fine_page_ids.len() == existing.fine_page_ids.len()
                            && hint.valid_tokens > existing.valid_tokens)
                    {
                        *existing = hint;
                    }
                } else {
                    if macro_blocks.len() >= crate::global_param::limits::PRELOAD_MAX_MACRO_BLOCKS_PER_UPDATE {
                        return Err(DataFlowError::Capacity("assigned preload macro_blocks bound".into()));
                    }
                    bytes = bytes.saturating_add(hint.retained_bytes());
                    macro_blocks.push(hint);
                }
            }
            for (page,rows) in desired.sources {
                if !sources.contains_key(&page) {
                    bytes=bytes.saturating_add(page_bytes(&page).saturating_mul(2)+128);
                    if sources.len()>=self.max_pages {return Err(DataFlowError::Capacity("assigned preload page bound".into()));}
                }
                let target=sources.entry(page).or_default();
                for row in rows {
                    if !target.contains(&row) {
                        if target.len()>=4096 {return Err(DataFlowError::Capacity("assigned preload source bound".into()));}
                        bytes=bytes.saturating_add(replica_bytes(&row));target.push(row);
                    }
                }
                if bytes>self.max_bytes {return Err(DataFlowError::Capacity("assigned preload metadata bound".into()));}
            }
        }
        collection.dispatched=true;collection.deadline=None;
        Ok(Some(Desired {version:1,pages:sources.keys().cloned().collect(),sources,page_indices,staged:None,macro_blocks}))
    }
    fn ready(&self,version:u64)->Result<()> {
        self.scope.check()?;
        if self.closed.load(Ordering::Acquire) || version!=1 || !self.collection.lock().dispatched {
            return Err(DataFlowError::Stale("assigned preload batch has no dispatched command".into()));
        }
        // These acknowledgements are generated only by the original worker
        // after its whole selected copy phase has completed.
        let collection=self.collection.lock();
        for member in &collection.members {member.as_ref().ok_or_else(||DataFlowError::Stale("preload source disconnected".into()))?.ready(version)?;}Ok(())
    }
    fn cancel(&self) {
        if self.closed.swap(true,Ordering::AcqRel) {return;}
        // Keep attachment resources owned by the original job until its real
        // physical drain; cancelling commands must not retire those resources.
        let members={let mut collection=self.collection.lock();collection.pending.clear();collection.deadline=None;collection.members.clone()};
        for member in members.into_iter().flatten() {member.cancel();}
        self.scope.cancel();(self.close)();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write,net::TcpListener};

    #[test]
    fn aggregate_source_overflow_revokes_whole_batch_and_retains_attachments() {
        use crate::global_param::metadata::redis::PublishedReplica;
        use std::sync::atomic::AtomicUsize;
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:7};
        let assigned=(0..2).map(|index|PreloadSourceAssignment {
            source:PreloadSourceMember {participant:index.to_string(),provider:format!("source{index}"),epoch:1},
            pages:vec![page.clone()]}).collect::<Vec<_>>();
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let closes=Arc::new(AtomicUsize::new(0));let counter=closes.clone();
        let batch=Batch::install(assigned,scope.clone(),8,16<<20,Duration::from_secs(300),
            Box::new(move||{counter.fetch_add(1,Ordering::AcqRel);})).unwrap();
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();let mut peers=Vec::new();
        let member_closes=Arc::new(AtomicUsize::new(0));
        for (index,assignment) in batch.assigned.iter().enumerate() {
            peers.push(TcpStream::connect(listener.local_addr().unwrap()).unwrap());
            let counter=member_closes.clone();
            batch.attach_owned(&assignment.source,listener.accept().unwrap().0,
                Box::new(move||{counter.fetch_add(1,Ordering::AcqRel);})).unwrap();
            // Each source is individually within its 4096-row bound. The
            // union exceeds that bound only when this generation is taken.
            let rows=(0..2050).map(|slot|PublishedReplica {
                id:format!("{index}-{slot}").into(),provider:assignment.source.provider.clone(),epoch:"1".into(),
                layout:"whole".into(),generation:"1".into(),slot:slot.to_string(),bytes:"8".into(),state:"ready".into()}).collect();
            batch.collection.lock().pending[index]=Some(Desired {version:1,pages:vec![page.clone()],
                sources:std::collections::BTreeMap::from([(page.clone(),rows)]),
                page_indices:std::collections::BTreeMap::new(),staged:None,macro_blocks:vec![]});
        }
        assert!(matches!(batch.take(),Err(DataFlowError::Capacity(message)) if message.contains("source bound")));
        assert!(scope.check().is_err());
        assert_eq!(member_closes.load(Ordering::Acquire),2);
        assert_eq!(closes.load(Ordering::Acquire),1);
        {
            let collection=batch.collection.lock();
            assert!(collection.pending.is_empty());
            assert!(!collection.dispatched);
            assert_eq!(collection.members.iter().filter(|member|member.is_some()).count(),2);
        }
        assert!(batch.take().is_err());assert!(batch.ready(1).is_err());batch.cancel();
        assert_eq!(closes.load(Ordering::Acquire),1);
        assert_eq!(member_closes.load(Ordering::Acquire),2);
    }

    #[test]
    fn demand_matches_primary_and_registered_fallback_but_not_other_content_or_pools() {
        let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:7};
        let key=|pool:&str|ReplicaKey {layout:"full".into(),location:crate::memory::Location {
            endpoint:"local".into(),epoch:1,pool:pool.into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}}};
        let primary=key("primary");let fallback=key("fallback");
        let member=PreloadSourceAssignment {source:PreloadSourceMember {participant:"source".into(),provider:"local".into(),epoch:1},pages:vec![page.clone()]};
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let batch=Batch::install(vec![member],scope,8,1<<20,Duration::from_secs(300),Box::new(||{})).unwrap();
        let binding=super::super::preload::PreloadBinding {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),bytes:8,target:primary.clone(),fallback:Some(fallback.clone()),page_stripe:None};
        let commands=Commands::Batch(batch,vec![binding],None);
        for target in [&primary,&fallback] {assert!(commands.conflicts(std::iter::once((&page,target))));}
        assert!(!commands.conflicts(std::iter::once((&page,&key("unrelated")))));
        let mut other=page.clone();other.page_id=8;
        assert!(!commands.conflicts(std::iter::once((&other,&fallback))));
        commands.cancel();
    }

    #[test]
    fn installed_collection_expires_without_any_source_and_cannot_revive() {
        let member=PreloadSourceMember {participant:"source".into(),provider:"local".into(),epoch:1};
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let closes=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let on_close=closes.clone();
        let batch=Batch::install(vec![PreloadSourceAssignment {source:member.clone(),pages:vec![]}],
            scope.clone(),8,1<<20,Duration::from_secs(300),Box::new(move||{on_close.fetch_add(1,Ordering::AcqRel);})).unwrap();
        // Advance only the collection deadline: no socket has arrived, so a
        // per-channel timer alone would never release this installed admission.
        batch.collection.lock().deadline=Some(Instant::now());
        assert!(matches!(batch.poll(),Err(DataFlowError::Transfer(message)) if message.contains("timed out")));
        assert!(scope.check().is_err());
        assert!(batch.take().is_err());
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let _peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        assert!(batch.attach(&member,listener.accept().unwrap().0).is_err());
        batch.cancel();
        assert_eq!(closes.load(Ordering::Acquire),1);
    }

    #[test]
    fn collected_batch_timeout_does_not_cover_dispatch_wait() {
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peers=Vec::new();let mut channels=Vec::new();let mut assigned=Vec::new();
        for index in 0..2 {
            peers.push(TcpStream::connect(listener.local_addr().unwrap()).unwrap());
            channels.push(listener.accept().unwrap().0);
            assigned.push(PreloadSourceAssignment {source:PreloadSourceMember {participant:index.to_string(),provider:"local".into(),epoch:1},pages:vec![]});
        }
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let batch=Batch::new(channels,assigned,scope.clone(),8,1<<20,Duration::from_millis(300),Box::new(||{})).unwrap();
        for peer in &mut peers {peer.write_all(b"{\"version\":1,\"offset\":0,\"pages\":[],\"sources\":[],\"complete\":true}\n").unwrap();}
        batch.poll().unwrap();
        assert!(batch.collection.lock().pending.iter().all(Option::is_some));
        assert!(batch.collection.lock().deadline.is_none());
        std::thread::sleep(Duration::from_millis(350));
        batch.poll().unwrap();assert_eq!(batch.take().unwrap().unwrap().version,1);
        assert!(scope.check().is_ok());batch.cancel();
    }
}
