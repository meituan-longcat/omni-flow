//! Selected session resources share bottom-level page references.
//! No per-match IDs, retained-version registry, or separate match quota.
use super::*;
use crate::global_param::{allocation_group::AllocationGroup};

#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub struct SessionIdentity {
    pub session:SessionToken, pub version:u64}

/// The selected page resources and metadata for one live operation.
/// Sharing this object does not add physical session references.
pub struct SessionResources {
    identity:SessionIdentity, scope:Arc<RequestScope>, store:Arc<ReplicaStore>,pages:Arc<SessionPages>,
    sources:Sources,
    streams:Streams,
    active_matches:Arc<AtomicUsize>,
    attachment:Option<Arc<Attachment>>}
impl Drop for SessionResources {
    fn drop(&mut self) {
        self.sources=Arc::new(ReplicaInventory::default());
        let streams=std::mem::take(&mut self.streams);
        let mut dying=Vec::new();
        for (_,chain) in streams {
            if let Ok(vec)=Arc::try_unwrap(chain) {
                for page in vec {
                    if let Ok(held)=Arc::try_unwrap(page) {
                        dying.push(held);
                    }
                }
            }
        }
        if !dying.is_empty() {
            self.pages.batch_drop_held(dying);
        }
        self.active_matches.fetch_sub(1,Ordering::AcqRel);
    }
}
impl SessionResources {
    pub(crate) fn resolve_replica(&self,page:&PageIdentity,key:&ReplicaKey)->Result<ReplicaAddress> {self.store.resolve_replica(page,key)}
    /// Operation-local projection over exact held data. It does not change
    /// the session CAS or insert the prospective input into the shared cache.
    pub(crate) fn with_projected_updates_sources(&self,updates:Vec<StreamUpdate>,bytes:usize,
        held:&crate::global_param::replicas::ReplicaSources,
        build:impl FnOnce(&SessionState,&Streams,capacity::Charge)->Result<Arc<Attachment>>)->Result<Arc<Self>> {
        self.scope.check()?;
        let old=SessionState {number:self.identity.version,sources:self.sources.clone(),streams:self.streams.clone(),
            attachment:self.attachment.clone()};
        let references=updates.iter().flat_map(|u|u.pages.iter()).cloned().collect::<Vec<_>>();
        let ticket=self.pages.capacity.ticket();
        let (prepared,projection)=self.pages.acquire_ordered(&references,held,bytes)
            .map_err(|error|match error {DataFlowError::Capacity(_)=>DataFlowError::DeviceCapacity(ticket),other=>other})?;
        let mut streams=old.streams.clone();let mut names=HashSet::new();
        let mut prepared=prepared.into_iter();
        for update in updates {
            if !names.insert(update.stream.clone()) {return Err(DataFlowError::Invalid("duplicate resources overlay stream".into()));}
            let previous=streams.get(&update.stream).ok_or_else(||DataFlowError::Invalid("undeclared resources overlay stream".into()))?;
            if update.start>previous.len() || update.start.checked_add(update.pages.len()).is_none_or(|n|n>self.pages.capacity.page_limit()) {
                return Err(DataFlowError::Invalid("resources overlay coverage".into()));
            }
            if previous.len()==update.start+update.pages.len() && previous[update.start..].iter().zip(&update.pages).all(|(a,b)|a.page()==&b.page && a.replica()==&b.replica) {
                for _ in &update.pages {drop(prepared.next().expect("prepared overlay order"));}
                continue;
            }
            let mut pages=previous[..update.start].to_vec();
            for _ in update.pages {
                self.scope.check()?;pages.push(prepared.next().expect("prepared overlay order"));
            }
            streams.insert(update.stream,Arc::new(pages));
        }
        let sources=if streams.iter().all(|(name,chain)|old.streams.get(name).is_some_and(|old|Arc::ptr_eq(old,chain))) {self.sources.clone()} else {replica_inventory(&streams)};
        if sources.len()>self.pages.capacity.page_limit() {return Err(DataFlowError::Exhausted("resources overlay page bound".into()));}
        let attachment=build(&old,&streams,projection)?;self.scope.check()?;
        self.active_matches.fetch_add(1,Ordering::AcqRel);
        Ok(Arc::new(Self {identity:self.identity.clone(),scope:self.scope.clone(),store:self.store.clone(),pages:self.pages.clone(),
            streams,sources,active_matches:self.active_matches.clone(),attachment:Some(attachment)}))
    }
    /// Install all matched KV streams in one request-local resources. Rebuilding
    /// the source inventory after every component makes a multi-layer KV match
    /// rescan the same already-pinned history pages repeatedly.
    pub(crate) fn with_ready_streams(self:&Arc<Self>,updates:Vec<(String,Vec<PageRef>)>)->Result<Arc<Self>> {
        self.with_ready_streams_impl(updates,None)
    }
    /// Exact selection proofs stay owned by the caller through this synchronous
    /// install. No source is inferred from stream position or descriptor order.
    pub(crate) fn with_ready_streams_selected(self:&Arc<Self>,updates:Vec<(String,Vec<PageRef>)>,
        selected:&crate::global_param::replicas::SelectedReplicaSources)->Result<Arc<Self>> {
        self.with_ready_streams_impl(updates,(!selected.is_empty()).then_some(selected))
    }
    fn with_ready_streams_impl(self:&Arc<Self>,updates:Vec<(String,Vec<PageRef>)>,
        selected:Option<&crate::global_param::replicas::SelectedReplicaSources>)->Result<Arc<Self>> {
        self.scope.check()?;
        if updates.is_empty() {return Err(DataFlowError::Invalid("resources extension requires streams".into()));}
        let mut names=HashSet::new();
        let mut unchanged=true;
        let mut purely_appending=true;
        let mut prefixes=HashMap::new();
        for (stream,pages) in &updates {
            if !names.insert(stream.clone()) || pages.len()>self.pages.capacity.page_limit() {
                return Err(DataFlowError::Invalid("resources extension duplicate stream or page bound".into()));
            }
            let old=self.streams.get(stream)
                .ok_or_else(||DataFlowError::Invalid("resources extension stream is not declared".into()))?;
            let prefix=old.iter().zip(pages).take_while(|(held,page)|held.page()==&page.page && held.replica()==&page.replica).count();
            unchanged &= old.len()==pages.len() && prefix==pages.len();
            purely_appending &= prefix==old.len();
            prefixes.insert(stream.as_str(),prefix);
        }
        // The existing resources already owns these exact immutable sources.
        // Empty KV matches must not duplicate the complete history inventory.
        if unchanged {self.scope.check()?;return Ok(self.clone());}
        // Acquisition is synchronous and consumes these borrows before any
        // stream is moved. Keep page identity/replica values in their owner.
        let total_new:usize=updates.iter().map(|(stream,pages)|pages.len()-prefixes[stream.as_str()]).sum();
        let references=updates.iter().flat_map(|(stream,pages)|pages.iter().skip(prefixes[stream.as_str()]));
        let ticket=self.pages.capacity.ticket();
        let acquired=match selected {
            Some(sources)=>self.pages.acquire_ordered_selected_with_hint(references,total_new,sources,0),
            None=>self.pages.acquire_ordered(references,&HashMap::new(),0)};
        let (prepared,_)=acquired.map_err(|error|match error {DataFlowError::Capacity(_)=>DataFlowError::DeviceCapacity(ticket),other=>other})?;
        let sources=if purely_appending {
            Some(self.sources.extend_with(&prepared))
        } else {None};
        let prefixes=updates.iter().map(|(stream,_)|prefixes[stream.as_str()]).collect::<Vec<_>>();
        let mut prepared=prepared.into_iter();
        let mut streams=self.streams.clone();
        for ((stream,pages),prefix) in updates.into_iter().zip(prefixes) {
            let old=streams.get_mut(&stream)
                .ok_or_else(||DataFlowError::Invalid("resources extension stream is not declared".into()))?;
            let mut held=Vec::with_capacity(pages.len());held.extend_from_slice(&old[..prefix]);
            for _ in prefix..pages.len() {self.scope.check()?;held.push(prepared.next().expect("ordered replica cardinality"));}
            *old=Arc::new(held);
        }
        debug_assert!(prepared.next().is_none());
        let sources=sources.unwrap_or_else(||replica_inventory(&streams));
        if sources.len()>self.pages.capacity.page_limit() {return Err(DataFlowError::Invalid("resources extension total bound".into()));}
        self.active_matches.fetch_add(1,Ordering::AcqRel);
        Ok(Arc::new(Self {identity:self.identity.clone(),scope:self.scope.clone(),store:self.store.clone(),pages:self.pages.clone(),
            streams,sources,active_matches:self.active_matches.clone(),attachment:self.attachment.clone()}))
    }
    /// Narrow an immutable reader to explicit ranges without borrowing a newer
    /// session version. Typed callers own the meaning of rebased stream offsets.
    /// The original attachment charge remains held, but unrelated page leases do not.
    pub(crate) fn select_ranges(&self, ranges:Vec<(String,std::ops::Range<usize>)>)->Result<Arc<Self>> {
        self.scope.check()?;
        if ranges.is_empty() || ranges.len()>self.streams.len() {
            return Err(DataFlowError::Invalid("resources selection count".into()));
        }
        let mut streams=HashMap::new();
        for (name,range) in ranges {
            let chain=self.chain(&name)?;
            let selected=chain.get(range).ok_or_else(||DataFlowError::Invalid("resources selection range".into()))?;
            if selected.is_empty() || streams.insert(name,Arc::new(selected.to_vec())).is_some() {
                return Err(DataFlowError::Invalid("resources selection empty or duplicate stream".into()));
            }
        }
        let sources=replica_inventory(&streams);
        self.scope.check()?;
        self.active_matches.fetch_add(1,Ordering::AcqRel);
        Ok(Arc::new(Self {identity:self.identity.clone(),scope:self.scope.clone(),store:self.store.clone(),
            pages:self.pages.clone(),streams,sources,active_matches:self.active_matches.clone(),
            attachment:self.attachment.clone()}))
    }
    pub(crate) fn attachment<T:std::any::Any>(&self)->Result<&T> {
        self.scope.check()?;
        self.attachment.as_ref().ok_or_else(||DataFlowError::NotFound("session projection".into()))?.get()
    }
    pub(crate) fn replay_identity(&self)->&SessionIdentity {&self.identity}
    pub(crate) fn business_session(&self)->Option<&Arc<String>> {self.pages.business_session()}
    pub fn identity(&self)->Result<&SessionIdentity> {self.scope.check()?;Ok(&self.identity)}
    pub fn scope(&self)->&Arc<RequestScope> {&self.scope}
    /// Pinned session pages are real capacity holders even when they were
    /// borrowed without installing duplicate request-inventory readers.
    pub(crate) fn source(&self,key:&(PageIdentity,ReplicaKey))->Option<&Arc<ReplicaLease>> {
        let address=self.store.resolve_replica(&key.0,&key.1).ok()?;
        self.sources.get(&address)
    }
    /// Reuse the original holder at an exact stream position. Reordered or
    /// aliased updates retain the existing inventory lookup and ownership check.
    pub(crate) fn source_for_update(&self,stream:&str,index:usize,page:&PageRef)->Option<&Arc<ReplicaLease>> {
        self.streams.get(stream).and_then(|chain|chain.get(index))
            .filter(|held|held.page()==&page.page && held.replica()==&page.replica).map(|held|&held.lease)
            .or_else(||self.source(&(page.page.clone(),page.replica.clone())))
    }
    pub(crate) fn holds_capacity(&self,locations:&[crate::memory::Location])->bool {
        self.sources.keys().any(|address|locations.contains(&address.replica().location))
    }
    pub(crate) fn capacity_locations(&self)->impl Iterator<Item=&crate::memory::Location> {
        self.sources.keys().map(|address|&address.replica().location)
    }
    fn chain(&self,stream:&str)->Result<&[Arc<HeldPage>]> {
        self.scope.check()?;
        self.streams.get(stream).map(|pages|pages.as_slice())
            .ok_or_else(||DataFlowError::NotFound("resources stream".into()))
    }
    pub fn page_ids(&self,stream:&str)->Result<Vec<u64>> {
        Ok(self.chain(stream)?.iter().map(|p|p.page().page_id).collect())
    }
    /// Borrow the original page/replica/lease tuple. Each item rechecks the
    /// request scope, just like indexed reference(), without cloning a key and
    /// rediscovering its already-owned lease in the source inventory.
    pub(crate) fn held_pages(&self,stream:&str)->Result<impl ExactSizeIterator<Item=Result<&HeldPage>> + '_> {
        Ok(self.chain(stream)?.iter().map(move |page| {
            self.scope.check()?;Ok(page.as_ref())
        }))
    }
    pub fn reference(&self,stream:&str,index:usize)->Result<PageRef> {
        let p=self.chain(stream)?.get(index).ok_or_else(||DataFlowError::Invalid("resources index outside match".into()))?;
        Ok(PageRef {page:p.page().clone(),replica:p.replica().clone()})
    }
    pub fn read(&self,stream:&str,index:usize)->Result<Vec<u8>> {
        let p=self.chain(stream)?.get(index).ok_or_else(||DataFlowError::Invalid("resources read outside match".into()))?;
        let result=p.lease.read()?;self.scope.check()?;Ok(result)
    }
    /// Exact full-version geometry over the original held resources. This
    /// comparison neither acquires replicas nor accepts bare IDs as ownership.
    pub(crate) fn matches_full_updates(&self,updates:&[StreamUpdate])->Result<bool> {
        self.scope.check()?;
        if updates.len()!=self.streams.len() {return Ok(false);}
        let mut names=HashSet::new();
        for update in updates {
            if update.start!=0 || !names.insert(&update.stream) {return Ok(false);}
            let Some(chain)=self.streams.get(&update.stream) else {return Ok(false)};
            if chain.len()!=update.pages.len() || !chain.iter().zip(&update.pages)
                .all(|(held,page)|held.page()==&page.page && held.replica()==&page.replica) {return Ok(false);}
        }
        Ok(true)
    }
    pub(crate) fn sources(&self)->&ReplicaInventory {&self.sources}
    pub(crate) fn check(&self,scope:&Arc<RequestScope>,store:&Arc<ReplicaStore>)->Result<()> {
        scope.check()?;
        if !Arc::ptr_eq(scope,&self.scope) || !Arc::ptr_eq(store,&self.store) {
            return Err(DataFlowError::Stale("resources request or physical store".into()));
        }
        Ok(())
    }
    pub(crate) fn recheck_footprint(&self,footprint:&crate::global_param::allocation_group::AllocationFootprint)->Result<()> {
        self.scope.check()?;
        let events=self.store.capacity_events().ok_or_else(||DataFlowError::Invalid("resources pools not registered".into()))?;
        footprint.check(&events)
    }
    pub(crate) fn validate_plan(&self,plan:&AllocationGroup)->Result<crate::global_param::allocation_group::AllocationFootprint> {
        self.scope.check()?;plan.counts()?;
        for branch in &plan.branches {
            let p=&branch.plan;
            let check=|page:&PageIdentity,key:&ReplicaKey|->Result<()> {
                let source=self.source(&(page.clone(),key.clone()))
                    .ok_or_else(||DataFlowError::Invalid("allocation source outside pinned resources".into()))?;
                if source.allocation().bytes!=p.page_bytes {
                    return Err(DataFlowError::Invalid("resources allocation page size".into()));
                }Ok(())
            };
            p.read_pages.visit(|page|check(page,&p.target))?;
            for (page,key) in &p.cow_sources {check(page,key)?;}
        }
        let footprint=plan.footprint_with(self.sources.iter().map(|(address,v)|(address.identity(),address.replica(),v.allocation().bytes)))?;
        self.recheck_footprint(&footprint)?;
        Ok(footprint)
    }
}

impl SessionStore {
    /// Install a validated immutable projection as the next local version.
    /// The caller owns publication confirmation and hides provisional versions.
    /// Existing page/attachment guards retain quota without new physical holders.
    pub(crate) fn install_projection(&self,token:SessionToken,expected:u64,
        projection:&Arc<SessionResources>)->Result<Arc<SessionResources>> {
        self.check_scope(&projection.scope)?;
        projection.check(&projection.scope,&self.replicas)?;
        if projection.identity.session!=token || projection.identity.version!=expected {
            return Err(DataFlowError::Stale("projection predecessor identity".into()));
        }
        let count=projection.streams.values().try_fold(0usize,|n,pages|n.checked_add(pages.len()))
            .ok_or_else(||DataFlowError::Exhausted("projection page count".into()))?;
        if projection.streams.len()>self.limits.max_streams || count>self.limits.max_pages_per_session {
            return Err(DataFlowError::Exhausted("projection page/stream capacity".into()));
        }
        let number=expected.checked_add(1).ok_or_else(||DataFlowError::Exhausted("session version".into()))?;
        let session=self.session(token)?;
        let retired={let mut state=session.lock();
            projection.scope.check()?;
            CommitVersion::Exact(expected).check(&state,token,Some(&projection.scope))?;
            if !Arc::ptr_eq(&state.pages,&projection.pages)
                || !Arc::ptr_eq(&self.active_matches,&projection.active_matches) {
                return Err(DataFlowError::Stale("projection resource owner".into()));
            }
            std::mem::replace(&mut state.state,SessionState {number,sources:projection.sources.clone(),
                streams:projection.streams.clone(),attachment:projection.attachment.clone()})};
        drop(retired);
        self.active_matches.fetch_add(1,Ordering::AcqRel);
        Ok(Arc::new(SessionResources {identity:SessionIdentity {session:token,version:number},
            scope:projection.scope.clone(),store:self.replicas.clone(),pages:projection.pages.clone(),
            streams:projection.streams.clone(),sources:projection.sources.clone(),
            active_matches:self.active_matches.clone(),attachment:projection.attachment.clone()}))
    }
    /// Remember a physical projection without advancing logical session state.
    pub(crate) fn remember_resources(&self,resources:&Arc<SessionResources>)->Result<bool> {
        resources.check(&resources.scope,&self.replicas)?;
        let session=self.session(resources.identity.session)?;let mut state=session.lock();
        if state.closed || state.state.number!=resources.identity.version {return Ok(false);}
        if state.state.streams.len()!=resources.streams.len()
            || state.state.streams.keys().any(|key|!resources.streams.contains_key(key))
            || match (&state.state.attachment,&resources.attachment) {
                (Some(a),Some(b))=>!Arc::ptr_eq(a,b),(None,None)=>false,_=>true} {return Err(DataFlowError::Invalid("remembered resources changed logical state".into()));}
        state.state.streams=resources.streams.clone();state.state.sources=resources.sources.clone();Ok(true)
    }
    /// Borrow the already held current table without rebuilding its inventory.
    pub(crate) fn borrow_current(&self,scope:Arc<RequestScope>,token:SessionToken)->Result<Arc<SessionResources>> {
        self.check_scope(&scope)?;
        let session=self.session(token)?;
        let state=session.lock();
        if state.closed {return Err(DataFlowError::Stale("closed session".into()));}
        scope.check()?;
        self.active_matches.fetch_add(1,Ordering::AcqRel);
        Ok(Arc::new(SessionResources {identity:SessionIdentity {session:token,version:state.state.number},
            scope,store:self.replicas.clone(),pages:state.pages.clone(),streams:state.state.streams.clone(),
            sources:state.state.sources.clone(),active_matches:self.active_matches.clone(),attachment:state.state.attachment.clone()}))
    }
    /// Match all streams from one version, then retain exactly their selected
    /// sources until the last real consumer drops. No per-match ID lookup or release registry.
    pub fn resolve(&self,scope:Arc<RequestScope>,token:SessionToken,queries:Vec<StreamQuery>)->Result<Arc<SessionResources>> {
        self.resolve_projected(scope,token,|version| {
            if version.attachment.is_some() {return Err(DataFlowError::Invalid("typed session requires its match adapter".into()));}
            Ok(queries)
        })
    }
    pub(crate) fn resolve_projected(&self,scope:Arc<RequestScope>,token:SessionToken,
        queries:impl FnOnce(&SessionState)->Result<Vec<StreamQuery>>) -> Result<Arc<SessionResources>> {
        self.check_scope(&scope)?;
        let session=self.session(token)?;
        let (version,pages)={let state=session.lock();if state.closed {return Err(DataFlowError::Stale("closed session".into()));}(state.state.clone(),state.pages.clone())};
        let queries=queries(&version)?;
        if queries.is_empty() || queries.len()>self.limits.max_streams {return Err(DataFlowError::Invalid("session query count".into()));}
        let mut names=HashSet::new();let mut streams=HashMap::new();
        let mut positions=0usize;
        for query in queries {
            if !names.insert(query.stream.clone()) || query.page_ids.len()>self.limits.max_pages_per_session {
                return Err(DataFlowError::Invalid("session query bounds".into()));
            }
            positions=positions.checked_add(query.page_ids.len()).ok_or_else(||DataFlowError::Invalid("resources query size".into()))?;
            if positions>self.limits.max_pages_per_session {return Err(DataFlowError::Invalid("resources query size".into()));}
            let chain=version.streams.get(&query.stream).ok_or_else(||DataFlowError::NotFound("session stream".into()))?;
            let count=chain.iter().zip(query.page_ids).take_while(|(actual,expected)|actual.page().page_id==*expected).count();
            let selected=if count==chain.len() {chain.clone()} else {Arc::new(chain[..count].to_vec())};
            streams.insert(query.stream,selected);
        }
        let sources=if streams.len()==version.streams.len() && streams.iter().all(|(name,chain)|version.streams.get(name).is_some_and(|old|Arc::ptr_eq(old,chain))) {version.sources.clone()} else {replica_inventory(&streams)};
        scope.check()?;
        self.active_matches.fetch_add(1,Ordering::AcqRel);
        Ok(Arc::new(SessionResources {identity:SessionIdentity {session:token,version:version.number},
            scope,store:self.replicas.clone(),pages,streams,sources,active_matches:self.active_matches.clone(),attachment:version.attachment.clone()}))
    }
}

#[cfg(test)]
mod ready_stream_tests {
    use super::*;
    use crate::global_param::{local_transport::LocalTransport,replicas::*,transfers::{PhysicalTransfers,TransferLimits}};

    #[test]
    #[ignore = "manual real-resource inventory CPU benchmark"]
    fn benchmark_shared_inventory_keys() { omni_native_runtime::task::block_on(async {
        use std::{hint::black_box,time::Instant};
        for n in [256usize,4096,8192] {
            let key=ReplicaKey {layout:"bf16:layer/head/token/dimension:64:128:4096".into(),location:Location {
                endpoint:"local".into(),epoch:1,pool:"host-pages".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            let page=|id|PageIdentity {parameter:"parameter-0123456789abcdef".into(),revision:"revision-0123456789abcdef".into(),
                schema:"schema-0123456789abcdef".into(),component:"component-data".into(),page_id:id};
            let transport=Arc::new(LocalTransport::default());
            transport.register_location(key.location.clone(),n,8).unwrap();
            let replicas=Arc::new(ReplicaStore::new(transport));for id in 0..n {drop(replicas.initialize(&page(id as u64),&key,&[id as u8;8]).await.unwrap());}
            let sessions=SessionStore::new(1,SessionLimits {max_sessions:1,max_streams:2,max_pages_per_session:n*2,
                max_retained_pages:n*2,max_publication_pages:n*4,max_retained_bytes:8*1024*1024},replicas).unwrap();
            let token=sessions.open().unwrap();
            sessions.commit(token,0,vec![StreamUpdate {stream:"data".into(),start:0,pages:(0..n)
                .map(|id|PageRef {page:page(id as u64),replica:key.clone()}).collect()}]).unwrap();
            let state=sessions.session(token).unwrap();
            let base=state.lock().state.streams.clone();
            for alias in [false,true] {
                let mut streams=base.clone();if alias {streams.insert("alias".into(),streams["data"].clone());}
                let old=|| {
                    let mut sources=HashMap::new();for chain in streams.values() {for p in chain.iter() {
                        sources.entry((p.page().clone(),p.replica().clone())).or_insert_with(||p.lease.clone());
                    }}sources
                };
                let expected=old();let actual=replica_inventory(&streams);
                assert_eq!(expected.len(),actual.len());for (k,v) in &expected {assert!(Arc::ptr_eq(v,actual.get(&sessions.replicas.resolve_replica(&k.0,&k.1).unwrap()).unwrap()));}
                drop(expected);drop(actual);
                for batch in 0..5 {
                    let measure_old=|| {let start=Instant::now();for _ in 0..50 {drop(black_box(old()));}start.elapsed().as_secs_f64()*1e6/50.};
                    let measure_new=|| {let start=Instant::now();for _ in 0..50 {drop(black_box(replica_inventory(&streams)));}start.elapsed().as_secs_f64()*1e6/50.};
                    let (old_us,new_us)=if batch%2==0 {(measure_old(),measure_new())}else{let new=measure_new();(measure_old(),new)};
                    eprintln!("[inventory.keys.bench] n={n} alias={alias} batch={batch} old_us={old_us:.3} new_us={new_us:.3}");
                    assert_eq!(sessions.retained_pages(),n);
                }
            }
            drop(base);drop(state);sessions.close(token,1).unwrap();assert_eq!(sessions.retained_pages(),0);
        }
    }) }

    #[test]
    fn multi_stream_update_is_atomic_and_keeps_original_snapshot() { omni_native_runtime::task::block_on(async {
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let page=|id|PageIdentity {parameter:"joint".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id};
        let transport=Arc::new(LocalTransport::default());
        transport.register_location(key.location.clone(),8,8).unwrap();
        let replicas=Arc::new(ReplicaStore::new(transport));for id in 1..=5 {drop(replicas.initialize(&page(id),&key,&[id as u8;8]).await.unwrap());}
        let sessions=SessionStore::new(1,SessionLimits {max_sessions:4,max_streams:3,max_pages_per_session:8,
            max_retained_pages:16,max_publication_pages:16,max_retained_bytes:1024*1024},replicas.clone()).unwrap();
        let token=sessions.open().unwrap();
        let update=|stream:&str,id|StreamUpdate {stream:stream.into(),start:0,pages:vec![PageRef {page:page(id),replica:key.clone()}]};
        sessions.commit(token,0,vec![update("history",1),update("kv_a",2),update("kv_b",3)]).unwrap();
        let transfers=PhysicalTransfers::new(1,replicas.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,
            max_records:16,max_active_bytes:128,aging_ms:100}).unwrap();
        let owner=transfers.open_owner().unwrap();
        let scope=transfers.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let query=|stream:&str,id|StreamQuery {stream:stream.into(),page_ids:vec![id]};
        let original=sessions.resolve(scope.clone(),token,vec![query("history",1),query("kv_a",2),query("kv_b",3)]).unwrap();
        let borrowed=sessions.borrow_current(scope,token).unwrap();
        assert!(Arc::ptr_eq(&original.sources,&borrowed.sources));
        for (name,chain) in &original.streams {assert!(Arc::ptr_eq(chain,&borrowed.streams[name]));}
        assert_eq!(sessions.retained_pages(),3);
        drop(borrowed);
        let refs=|id|vec![PageRef {page:page(id),replica:key.clone()}];
        let history_ref=refs(1).remove(0);
        let held=original.source_for_update("history",0,&history_ref).unwrap();
        assert!(Arc::ptr_eq(held,original.source(&(page(1),key.clone())).unwrap()));
        assert!(Arc::ptr_eq(held,original.source_for_update("history",usize::MAX,&history_ref).unwrap()),"reordered aliases retain the original inventory fallback");
        assert!(original.source_for_update("history",0,&refs(4)[0]).is_none());
        let mut foreign_ref=history_ref.clone();foreign_ref.replica.location.epoch+=1;
        assert!(original.source_for_update("history",0,&foreign_ref).is_none());
        let foreign=ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default()));
        assert!(foreign.address_from_source(&history_ref.page,&history_ref.replica,held).is_err());
        let same_view=sessions.resolve(original.scope().clone(),token,vec![query("history",1),query("kv_a",2),query("kv_b",3)]).unwrap();
        assert!(Arc::ptr_eq(&original.sources,&same_view.sources));
        for name in ["history","kv_a","kv_b"] {assert!(Arc::ptr_eq(&original.streams[name],&same_view.streams[name]));}
        drop(same_view);
        let before=sessions.capacity.ticket();
        let metadata_only=original.with_projected_updates_sources(
            ["history","kv_a","kv_b"].into_iter().map(|name|StreamUpdate {stream:name.into(),start:1,pages:vec![]}).collect(),
            0,&HashMap::new(),|_,_,charge|Ok(Attachment::new(42usize,charge))).unwrap();
        assert!(Arc::ptr_eq(&original.sources,&metadata_only.sources));
        for name in ["history","kv_a","kv_b"] {assert!(Arc::ptr_eq(&original.streams[name],&metadata_only.streams[name]));}
        drop(metadata_only);assert!(before.unchanged(),"unchanged indexes must not change the per-page budget revision");
        // A skipped unchanged update must still consume its prepared positions.
        // Repeated rows in the following changed update share one physical pin.
        let mut changed=update("kv_a",4);changed.pages.push(changed.pages[0].clone());
        let retained_before=sessions.retained_pages();
        let overlay=original.with_projected_updates_sources(
            vec![update("history",1),changed,update("kv_b",3)],0,&HashMap::new(),
            |_,_,charge|Ok(Attachment::new((),charge))).unwrap();
        assert_eq!(overlay.page_ids("history").unwrap(),vec![1]);
        assert_eq!(overlay.page_ids("kv_a").unwrap(),vec![4,4]);
        assert_eq!(overlay.page_ids("kv_b").unwrap(),vec![3]);
        assert_eq!(overlay.read("kv_a",0).unwrap(),vec![4;8]);
        assert_eq!(original.read("kv_a",0).unwrap(),vec![2;8]);
        assert!(Arc::ptr_eq(&overlay.streams["kv_a"][0],&overlay.streams["kv_a"][1]));
        assert_eq!(sessions.retained_pages(),retained_before+1);
        drop(overlay);assert_eq!(sessions.retained_pages(),retained_before);
        // Rebuilt operation indexes share identity storage and the exact
        // physical lease, even after the source view is retired.
        let rebuilt=replica_inventory(&original.streams);
        for (identity,lease) in rebuilt.iter() {
            assert!(Arc::ptr_eq(lease,original.sources.get(identity).unwrap()));
            let (a,_)=rebuilt.entries.get_key_value(identity).unwrap();
            let (b,_)=original.sources.entries.get_key_value(identity).unwrap();
            assert!(Arc::ptr_eq(a,b));
        }
        drop(rebuilt);
        let retained=sessions.retained_pages();
        for _ in 0..32 {
            let same=original.with_ready_streams(vec![("kv_a".into(),refs(2)),("kv_b".into(),refs(3))]).unwrap();
            assert!(Arc::ptr_eq(&original,&same));
            assert_eq!(sessions.retained_pages(),retained);
        }
        // Both already-held and cold aliases consume one canonical physical
        // holder, even when multiple streams request the same replica.
        for id in [2,4] {
            let before=sessions.retained_pages();
            let aliased=original.with_ready_streams(vec![("kv_a".into(),refs(id)),("kv_b".into(),refs(id))]).unwrap();
            assert!(Arc::ptr_eq(&aliased.streams["kv_a"][0],&aliased.streams["kv_b"][0]));
            assert_eq!(sessions.retained_pages(),before+usize::from(id==4));
            drop(aliased);
            assert_eq!(sessions.retained_pages(),before);
        }
        // Keep input order and aliases across a retained prefix, hot suffix,
        // and repeated cold replicas; one physical charge per replica.
        let before=sessions.retained_pages();
        let mixed=original.with_ready_streams(vec![("kv_a".into(),[2,4,2,4].into_iter()
            .map(|id|PageRef {page:page(id),replica:key.clone()}).collect())]).unwrap();
        assert_eq!(mixed.page_ids("kv_a").unwrap(),[2,4,2,4]);
        assert!(Arc::ptr_eq(&mixed.streams["kv_a"][0],&mixed.streams["kv_a"][2]));
        assert!(Arc::ptr_eq(&mixed.streams["kv_a"][1],&mixed.streams["kv_a"][3]));
        assert_eq!(sessions.retained_pages(),before+1);
        drop(mixed);assert_eq!(sessions.retained_pages(),before);
        assert!(original.with_ready_streams(vec![("kv_a".into(),refs(2)),("kv_a".into(),refs(2))]).is_err());
        assert!(original.with_ready_streams(vec![("missing".into(),vec![])]).is_err());
        let pressure=sessions.capacity.reserve(None,13,0).unwrap();
        assert!(Arc::ptr_eq(&original,&original.with_ready_streams(vec![("kv_a".into(),refs(2))]).unwrap()));
        let ticket=match original.with_ready_streams(vec![("kv_a".into(),refs(4))]) {
            Err(DataFlowError::DeviceCapacity(ticket))=>ticket,
            _=>panic!("changed resources must wait on the retained reference budget")};
        assert!(ticket.unchanged());drop(pressure);assert!(!ticket.unchanged());
        // Randomized acquisition order exercises failure both before and
        // after a successful cold acquisition. Neither may retain a charge.
        for _ in 0..32 {
            let before=sessions.retained_pages();
            assert!(original.with_ready_streams(vec![("kv_a".into(),refs(4)),("kv_b".into(),refs(999))]).is_err());
            assert_eq!(sessions.retained_pages(),before);
        }
        assert_eq!(original.page_ids("kv_a").unwrap(),[2]);
        assert_eq!(original.page_ids("kv_b").unwrap(),[3]);
        let next=original.with_ready_streams(vec![("kv_a".into(),refs(4)),("kv_b".into(),refs(5))]).unwrap();
        assert_eq!(next.page_ids("history").unwrap(),[1]);
        assert_eq!(next.page_ids("kv_a").unwrap(),[4]);
        assert_eq!(next.page_ids("kv_b").unwrap(),[5]);
        assert_eq!(original.page_ids("kv_a").unwrap(),[2]);
        assert!(sessions.remember_resources(&next).unwrap());
        let current=sessions.borrow_current(original.scope.clone(),token).unwrap();
        assert!(Arc::ptr_eq(&next.sources,&current.sources));
        assert_eq!(current.page_ids("kv_a").unwrap(),[4]);
        assert_eq!(original.page_ids("kv_a").unwrap(),[2],"old borrower keeps exact old pages");
        sessions.commit(token,1,vec![update("history",1)]).unwrap();
        assert!(!sessions.remember_resources(&next).unwrap(),"old revision cannot overwrite current resources");
        assert_eq!(next.page_ids("kv_a").unwrap(),[4]);
        original.scope.cancel();
        assert!(sessions.remember_resources(&next).is_err(),"cancelled request cannot install resources");
        assert!(sessions.borrow_current(original.scope.clone(),token).is_err());
    }) }

    #[test]
    #[ignore = "local computation benchmark; run explicitly for multi-component KV changes"]
    fn multi_stream_update_local_cost() {
        use std::time::Instant;
        const STREAMS:usize=96;
        const PAGES:usize=46;
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let page=|id|PageIdentity {parameter:"joint".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id};
        let transport=Arc::new(LocalTransport::default());
        transport.register_location(key.location.clone(),64,8).unwrap();
        let replicas=Arc::new(ReplicaStore::new(transport));for id in 1..=PAGES {drop(omni_native_runtime::task::block_on(replicas.initialize(&page(id as u64),&key,&[id as u8;8])).unwrap());}
        let sessions=SessionStore::new(1,SessionLimits {max_sessions:4,max_streams:STREAMS,
            max_pages_per_session:8192,max_retained_pages:8192,max_publication_pages:8192,
            max_retained_bytes:1024*1024},replicas.clone()).unwrap();
        let token=sessions.open().unwrap();
        let names=(0..STREAMS).map(|index|format!("kv_{index}")).collect::<Vec<_>>();
        sessions.commit(token,0,names.iter().map(|name|StreamUpdate {stream:name.clone(),start:0,pages:vec![]}).collect()).unwrap();
        let transfers=PhysicalTransfers::new(1,replicas,TransferLimits {workers:1,capacity:8,reserved_demand:1,
            max_records:16,max_active_bytes:128,aging_ms:100}).unwrap();
        let owner=transfers.open_owner().unwrap();
        let scope=transfers.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let original=sessions.resolve(scope,token,names.iter().map(|name|StreamQuery {stream:name.clone(),page_ids:vec![]}).collect()).unwrap();
        let refs=(1..=PAGES).map(|id|PageRef {page:page(id as u64),replica:key.clone()}).collect::<Vec<_>>();
        let mut sequential=Vec::new();let mut batched=Vec::new();
        for _ in 0..3 {
            let started=Instant::now();let mut current=original.clone();
            for name in &names {current=current.with_ready_streams(vec![(name.clone(),refs.clone())]).unwrap();}
            sequential.push(started.elapsed());
            let started=Instant::now();
            let once=original.with_ready_streams(names.iter().map(|name|(name.clone(),refs.clone())).collect()).unwrap();
            batched.push(started.elapsed());
            for name in &names {assert_eq!(current.page_ids(name).unwrap(),once.page_ids(name).unwrap());}
        }
        sequential.sort();batched.sort();
        eprintln!("multi_stream_update_local_cost streams={STREAMS} pages_per_stream={PAGES} sequential_ms={:.3} batched_ms={:.3}",
            sequential[1].as_secs_f64()*1000.0,batched[1].as_secs_f64()*1000.0);
    }
    #[test]
    #[ignore = "isolated current resource borrowing ABBA"]
    fn borrow_current_abba() {
        use std::time::Instant;
        const STREAMS:usize=96;
        const PAGES:usize=46;
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let page=|id|PageIdentity {parameter:"joint".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id};
        let transport=Arc::new(LocalTransport::default());
        transport.register_location(key.location.clone(),64,8).unwrap();
        let replicas=Arc::new(ReplicaStore::new(transport));for id in 1..=PAGES {drop(omni_native_runtime::task::block_on(replicas.initialize(&page(id as u64),&key,&[id as u8;8])).unwrap());}
        let sessions=SessionStore::new(1,SessionLimits {max_sessions:4,max_streams:STREAMS,
            max_pages_per_session:8192,max_retained_pages:8192,max_publication_pages:8192,
            max_retained_bytes:1024*1024},replicas.clone()).unwrap();
        let token=sessions.open().unwrap();
        let names=(0..STREAMS).map(|index|format!("kv_{index}")).collect::<Vec<_>>();
        sessions.commit(token,0,names.iter().map(|name|StreamUpdate {stream:name.clone(),start:0,pages:vec![]}).collect()).unwrap();
        let transfers=PhysicalTransfers::new(1,replicas,TransferLimits {workers:1,capacity:8,reserved_demand:1,
            max_records:16,max_active_bytes:128,aging_ms:100}).unwrap();
        let owner=transfers.open_owner().unwrap();
        let scope=transfers.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let original=sessions.resolve(scope,token,names.iter().map(|name|StreamQuery {stream:name.clone(),page_ids:vec![]}).collect()).unwrap();
        let refs=(1..=PAGES).map(|id|PageRef {page:page(id as u64),replica:key.clone()}).collect::<Vec<_>>();
        let filled=original.with_ready_streams(names.iter().map(|name|(name.clone(),refs.clone())).collect()).unwrap();
        assert!(sessions.remember_resources(&filled).unwrap());
        for round in 0..3 {
            let mut ms=[0.0;4];
            for (phase,query) in [true,false,false,true].into_iter().enumerate() {
                let started=Instant::now();
                for _ in 0..100 {
                    let view=if query {sessions.resolve(original.scope.clone(),token,names.iter().map(|name|StreamQuery {stream:name.clone(),page_ids:(1..=PAGES as u64).collect()}).collect()).unwrap()}
                        else {sessions.borrow_current(original.scope.clone(),token).unwrap()};
                    std::hint::black_box(view);
                }
                ms[phase]=started.elapsed().as_secs_f64()*1000.0/100.0;
            }
            eprintln!("borrow_current_abba round={round} query_ms={:.6} borrow_ms={:.6}",(ms[0]+ms[3])/2.0,(ms[1]+ms[2])/2.0);
        }
    }

}

#[cfg(test)]
mod borrowed_page_tests {
    use super::*;
    use crate::global_param::{local_transport::LocalTransport,replicas::*,transfers::{PhysicalTransfers,TransferLimits},metadata::redis::{JointDescriptor,PublishedReplica}};
    async fn fixture(count:usize,distinct:bool,exercise:impl FnOnce(&Arc<SessionResources>)) {
        let transport=Arc::new(LocalTransport::default());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(location.clone(),count.max(1),8).unwrap();
        let replicas=Arc::new(ReplicaStore::new(transport));let mut pages=Vec::new();
        for index in 0..count {
            let page=PageIdentity {parameter:"borrowed-pages".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:index as u64};
            let replica=ReplicaKey {location:location.clone(),layout:format!("{}{}","layout".repeat(32),if distinct {index}else{0})};
            drop(replicas.initialize(&page,&replica,&[index as u8;8]).await.unwrap());
            pages.push(PageRef {page,replica});
        }
        let sessions=SessionStore::new(1,SessionLimits {max_sessions:4,max_streams:4,max_pages_per_session:count.max(1),
            max_retained_pages:count.max(1)*2,max_publication_pages:count.max(1)*2,max_retained_bytes:64*1024*1024},replicas.clone()).unwrap();
        let token=sessions.open().unwrap();sessions.commit(token,0,vec![StreamUpdate {stream:"rows".into(),start:0,pages}]).unwrap();
        let transfers=PhysicalTransfers::new(1,replicas,TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:16,max_active_bytes:128,aging_ms:100}).unwrap();
        let owner=transfers.open_owner().unwrap();let scope=transfers.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let resources=sessions.borrow_current(scope,token).unwrap();exercise(&resources);drop(resources);
        sessions.close(token,1).unwrap();assert_eq!(sessions.retained_pages(),0);assert_eq!(sessions.operation_views(),0);
    }
    #[test]
    fn borrowed_pages_keep_original_lease_and_recheck_cancel_between_items() {omni_native_runtime::task::block_on(async {
        fixture(8,true,|resources| {
            assert!(matches!(resources.held_pages("missing"),Err(DataFlowError::NotFound(_))));
            let held=resources.held_pages("rows").unwrap();assert_eq!(held.len(),8);
            for (index,page) in held.enumerate() {
                let page=page.unwrap();let reference=resources.reference("rows",index).unwrap();
                assert_eq!(page.page(),&reference.page);assert_eq!(page.replica(),&reference.replica);
                let original=resources.source(&(reference.page,reference.replica)).unwrap();
                assert!(Arc::ptr_eq(&page.lease,original));assert_eq!(page.lease.read().unwrap(),vec![index as u8;8]);
            }
            let mut held=resources.held_pages("rows").unwrap();assert!(held.next().unwrap().is_ok());
            resources.scope.cancel();assert!(matches!(held.next().unwrap(),Err(DataFlowError::Cancelled)));
            assert!(matches!(resources.reference("rows",1),Err(DataFlowError::Cancelled)));
        }).await;
        fixture(0,false,|resources|assert_eq!(resources.held_pages("rows").unwrap().len(),0)).await;
    });}
    fn descriptors(resources:&SessionResources,borrowed:bool)->Vec<Arc<JointDescriptor>> {
        let mut result=Vec::new();
        if borrowed {
            let pages=resources.held_pages("rows").unwrap();result.reserve(pages.len());
            for page in pages {let page=page.unwrap();result.push(Arc::new(JointDescriptor {page:page.page().clone(),row:PublishedReplica::from_allocation(page.replica(),page.lease.allocation()).unwrap()}));}
        } else {
            let count=resources.page_ids("rows").unwrap().len();result.reserve(count);
            for index in 0..count {
                let reference=resources.reference("rows",index).unwrap();
                let lease=resources.source(&(reference.page.clone(),reference.replica.clone())).unwrap();
                result.push(Arc::new(JointDescriptor {page:reference.page,row:PublishedReplica::from_allocation(&reference.replica,lease.allocation()).unwrap()}));
            }
        }
        result
    }
    #[test]
    fn borrowed_pages_preserve_descriptor_bytes_for_distinct_layouts() {omni_native_runtime::task::block_on(async {
        for distinct in [false,true] {fixture(64,distinct,|resources|assert_eq!(serde_json::to_vec(&descriptors(resources,false)).unwrap(),serde_json::to_vec(&descriptors(resources,true)).unwrap())).await;}
    });}
    #[test]
    #[ignore="explicit serial borrowed page descriptor benchmark"]
    fn borrowed_pages_local_cost() {omni_native_runtime::task::block_on(async {
        for count in [64,1024,4096] {for distinct in [false,true] {fixture(count,distinct,|resources| {
            assert_eq!(descriptors(resources,false),descriptors(resources,true));
            let iterations=16384/count;
            for pair in 0..6 {
                let mut ns=[0u128;2];
                for variant in if pair%2==0 {[0,1]}else{[1,0]} {
                    let start=std::time::Instant::now();
                    for _ in 0..iterations {std::hint::black_box(descriptors(resources,variant==1));}
                    ns[variant]=start.elapsed().as_nanos();
                }
                println!("held_pages count={count} distinct={distinct} pair={pair} iterations={iterations} old_ns={} new_ns={}",ns[0],ns[1]);
            }
        }).await;}}
    });}
    fn owned_descriptors(resources:&SessionResources)->Vec<Arc<JointDescriptor>> {
        resources.held_pages("rows").unwrap().map(|p|p.unwrap().publication_descriptor().unwrap()).collect()
    }
    #[test]
    fn owned_descriptors_keep_wire_identity_without_new_resource_pins() {omni_native_runtime::task::block_on(async {
        for distinct in [false,true] {
            let mut surviving=Vec::new();
            fixture(64,distinct,|resources| {
                let first=owned_descriptors(resources);
                assert_eq!(serde_json::to_vec(&first).unwrap(),serde_json::to_vec(&descriptors(resources,true)).unwrap());
                let second=owned_descriptors(resources);
                assert!(first.iter().zip(&second).all(|(a,b)|Arc::ptr_eq(a,b)));
                assert!(first.windows(2).all(|w|!Arc::ptr_eq(&w[0],&w[1])));
                surviving=first;
            }).await; // fixture verifies zero retained pages/views before descriptors drop.
            assert_eq!(surviving.len(),64);
        }
    });}
    #[test]
    fn owned_descriptors_concurrent_first_use_has_one_owner_and_keeps_cancel_checks() {omni_native_runtime::task::block_on(async {
        fixture(8,true,|resources| {
            let groups=std::thread::scope(|scope| {
                let handles=(0..8).map(|_|scope.spawn(||owned_descriptors(resources))).collect::<Vec<_>>();
                handles.into_iter().map(|h|h.join().unwrap()).collect::<Vec<_>>()
            });
            for group in &groups[1..] {assert!(groups[0].iter().zip(group).all(|(a,b)|Arc::ptr_eq(a,b)));}
            let mut pages=resources.held_pages("rows").unwrap();pages.next().unwrap().unwrap().publication_descriptor().unwrap();
            resources.scope.cancel();assert!(matches!(pages.next().unwrap(),Err(DataFlowError::Cancelled)));
        }).await;
    });}
    #[test]
    #[ignore="explicit serial immutable descriptor AB benchmark"]
    fn owned_descriptors_local_cost() {omni_native_runtime::task::block_on(async {
        for count in [64,1024,4096] {for distinct in [false,true] {fixture(count,distinct,|resources| {
            let start=std::time::Instant::now();let old=descriptors(resources,true);let old_ns=start.elapsed().as_nanos();
            let start=std::time::Instant::now();let new=owned_descriptors(resources);let new_ns=start.elapsed().as_nanos();assert_eq!(old,new);
            println!("owned_descriptor_cold count={count} distinct={distinct} old_ns={old_ns} new_ns={new_ns}");
            let iterations=16384/count;
            for pair in 0..6 {
                let mut ns=[0u128;2];
                for variant in if pair%2==0 {[0,1]}else{[1,0]} {
                    let start=std::time::Instant::now();
                    for _ in 0..iterations {std::hint::black_box(if variant==0 {descriptors(resources,true)} else {owned_descriptors(resources)});}
                    ns[variant]=start.elapsed().as_nanos();
                }
                println!("owned_descriptor count={count} distinct={distinct} pair={pair} iterations={iterations} old_ns={} new_ns={}",ns[0],ns[1]);
            }
        }).await;}}
    });}

}
