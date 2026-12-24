//! Request-held ready replicas and unpublished private/COW reservations. This
//! inventory uses ReplicaStore, not another allocator, request registry or IO executor.
use super::replicas::{PageIdentity,ReplicaKey,ReplicaLease,ReplicaStore,ReplicaAddress};
use crate::{lifecycle::{OwnerToken,RequestScope},types::{DataFlowError,Result}};
use parking_lot::{Mutex,RwLock};
use std::{collections::{HashMap,HashSet},sync::{Arc,atomic::{AtomicBool,AtomicUsize,AtomicU64,Ordering}}};

#[path="allocation.rs"]
mod allocation;
pub use allocation::{AllocationBorrow,PreparedAllocation,PreparedAllocationGroup,RequestDeviceWrite};
pub use allocation::RequestLandingTargets;
pub use allocation::{RankComponent,RankSelection,RequestRankWrites,StagedRankPages,CompletedRequestRanges,CompletedRequestRange,CompletedRangeRead};
#[path="read.rs"]
mod read;
pub(crate) use read::RequestDeviceRead;


mod group_reads;
use group_reads::{GroupReads,HeldReadGroup,ReadLayout};
pub(crate) use group_reads::GroupPrefix;
pub(crate) use group_reads::SharedGroupProtection;

pub type PageRef = (PageIdentity,ReplicaKey);
/// Trusted in-process CPU reader. No raw address/IPC capability is exported.
/// Physical guards remain live through their last actual borrower. Aligned
/// request groups budget one record whose charge follows every borrowed view.
pub struct RequestReplicaLease { lease: Arc<ReplicaLease>, _charge: Option<ReferenceCharge>,
    _group:Option<Arc<group_reads::ChargedReadGroup>> }
impl RequestReplicaLease {
    pub(crate) fn validate_read(&self)->Result<()> {self.lease.validate_read()}
    pub fn bytes(&self) -> usize { self.lease.allocation().bytes }
    pub fn read(&self) -> Result<Vec<u8>> { self.lease.read() }
    pub(crate) fn try_read(&self) -> Result<Option<Vec<u8>>> { self.lease.try_read() }
}
/// A selected original reader. Group projections retain the same per-request
/// charge and physical group, without allocating an escaped public wrapper or
/// cloning its physical member Arc until a caller actually requests one.
#[derive(Clone)]
enum PreparedReadRef {
    Direct(Arc<RequestReplicaLease>),
    Group {group:Arc<group_reads::ChargedReadGroup>,index:usize},
}
impl PreparedReadRef {
    fn lease(&self)->&Arc<ReplicaLease> {match self {
        Self::Direct(reader)=>&reader.lease,
        Self::Group {group,index}=>&group.rows[*index].lease,
    }}
    fn validate_read(&self)->Result<()> {self.lease().validate_read()}
    fn reader(&self)->Arc<RequestReplicaLease> {match self {
        Self::Direct(reader)=>reader.clone(),
        Self::Group {group,index}=>Arc::new(RequestReplicaLease {lease:group.rows[*index].lease.clone(),_charge:None,_group:Some(group.clone())}),
    }}
    fn materialize<'a>(rows:&[Self],cache:&'a std::sync::OnceLock<Vec<Arc<RequestReplicaLease>>>)->&'a [Arc<RequestReplicaLease>] {
        cache.get_or_init(||rows.iter().map(Self::reader).collect())
    }
}
enum PreparedReadColumn {
    Rows(Vec<PreparedReadRef>),
    SharedGroup { groups: Arc<[Arc<group_reads::ChargedReadGroup>]>, index: usize },
}
impl PreparedReadColumn {
    fn len(&self) -> usize {
        match self {
            Self::Rows(rows) => rows.len(),
            Self::SharedGroup { groups, .. } => groups.len(),
        }
    }
    fn lease_at(&self, position: usize) -> Option<&Arc<ReplicaLease>> {
        match self {
            Self::Rows(rows) => rows.get(position).map(PreparedReadRef::lease),
            Self::SharedGroup { groups, index } => groups.get(position).map(|group| &group.rows[*index].lease),
        }
    }
    fn ref_at(&self, position: usize) -> Option<PreparedReadRef> {
        match self {
            Self::Rows(rows) => rows.get(position).cloned(),
            Self::SharedGroup { groups, index } => groups.get(position).map(|group| PreparedReadRef::Group { group: group.clone(), index: *index }),
        }
    }
    fn materialize<'a>(&self, cache: &'a std::sync::OnceLock<Vec<Arc<RequestReplicaLease>>>) -> &'a [Arc<RequestReplicaLease>] {
        cache.get_or_init(|| match self {
            Self::Rows(rows) => rows.iter().map(PreparedReadRef::reader).collect(),
            Self::SharedGroup { groups, index } => groups.iter().map(|group| {
                Arc::new(RequestReplicaLease { lease: group.rows[*index].lease.clone(), _charge: None, _group: Some(group.clone()) })
            }).collect(),
        })
    }
    fn slots(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.len()).map(|position| self.lease_at(position).unwrap().allocation().slot)
    }
}
// Field order drops the actual reader before returning the reference quota.
struct ReferenceCapacity {
    used:AtomicUsize, revision:Arc<AtomicU64>, waiting:AtomicBool,
    events:Option<Arc<crate::memory::CapacityEvents>>,
}
impl ReferenceCapacity {
    fn reserve(&self,count:usize,limit:usize)->Result<()> {
        let reserve=||self.used.try_update(Ordering::AcqRel,Ordering::Acquire,
            |n|n.checked_add(count).filter(|n|*n<=limit));
        if reserve().is_ok() {return Ok(());}
        // Observe before arming and rechecking: a physical last-reference drop
        // between the first failure and parking cannot lose its notification.
        let ticket=crate::memory::CapacityTicket::from_revision(self.revision.clone());
        self.waiting.store(true,Ordering::Release);
        reserve().map(|_|()).map_err(|_|DataFlowError::DeviceCapacity(ticket))
    }
}
struct ReferenceCharge(Arc<ReferenceCapacity>);
impl Drop for ReferenceCharge {
    fn drop(&mut self) {
        self.0.used.fetch_sub(1,Ordering::AcqRel);
        // One wake makes all prior tickets stale; coalesce subsequent drops
        // until a capacity check arms the existing scheduler again.
        if self.0.waiting.swap(false,Ordering::AcqRel) {
            self.0.revision.fetch_add(1,Ordering::Release);
            if let Some(events)=&self.0.events {events.notify();}
        }
    }
}
struct HeldRequest {
    scope: Arc<RequestScope>, pages: HashMap<ReplicaAddress,Arc<RequestReplicaLease>>,
    read_groups: Arc<HashMap<(u64,u64),HeldReadGroup,ahash::RandomState>>,read_layouts:Vec<Arc<ReadLayout>>,
    allocations: HashMap<u64,Arc<allocation::AllocationEntry>>,
}
impl HeldRequest {
    fn new(scope: &Arc<RequestScope>) -> Self {
        Self {scope:scope.clone(),pages:HashMap::new(),read_groups:Arc::new(HashMap::with_hasher(ahash::RandomState::default())),read_layouts:Vec::new(),allocations:HashMap::new()}
    }
}
/// A local view of the original request's readers. It adds no canonical reader
/// or quota: original direct/group leases remain alive through the view's use.
/// Metadata traversal does not hold the shared owner mutex or grant new IO.
pub(crate) struct RequestPageSnapshot {
    direct:Vec<Arc<RequestReplicaLease>>,
    groups:Option<group_reads::GroupSnapshot>,
}
impl RequestPageSnapshot {
    pub(crate) fn identities(&self)->impl Iterator<Item=&PageIdentity>+'_ {
        self.direct.iter().map(|reader|reader.lease.identity())
            .chain(self.groups.iter().flat_map(|group|group.identities()))
    }
    pub(crate) fn resolved_pages(&self)->impl Iterator<Item=(&PageIdentity,crate::global_param::replicas::ResolvedPageHandle)>+'_ {
        self.direct.iter().map(|reader|(reader.lease.identity(),reader.lease.resolved_page()))
            .chain(self.groups.iter().flat_map(|group|group.resolved_pages()))
    }
    pub(crate) fn direct_resolved_pages(&self)->impl Iterator<Item=(&PageIdentity,crate::global_param::replicas::ResolvedPageHandle)>+'_ {
        self.direct.iter().map(|reader|(reader.lease.identity(),reader.lease.resolved_page()))
    }
    pub(crate) fn grouped_identities(&self)->impl Iterator<Item=&PageIdentity>+'_ {
        self.groups.iter().flat_map(|group|group.identities())
    }
    pub(crate) fn len_hint(&self)->usize {
        self.direct.len()+self.groups.as_ref().map_or(0,|g|g.len_hint())
    }
    pub(crate) fn has_unique_grouped_pages(&self)->bool {
        self.direct.is_empty() && self.groups.as_ref().is_some_and(|g|g.has_unique_pages())
    }
    pub(crate) fn acquire_grouped_host_protections(&self,session:&str,store:&ReplicaStore)->Result<Option<(Vec<Arc<SharedGroupProtection>>,usize)>> {
        match &self.groups {
            Some(groups)=>groups.acquire_host_protections(session,store),
            None=>Ok(None),
        }
    }
}
struct Owner { closed: bool, parent_closed: Arc<AtomicBool>, requests: HashMap<u64,HeldRequest> }
// Temporary readers are never installed until the whole caller operation can
// commit. Reused Arcs also keep existing readers alive across concurrent cancel.
enum PreparedReader {
    Fresh(Arc<ReplicaLease>),
    Held(Arc<RequestReplicaLease>),
}
impl PreparedReader {
    fn lease(&self)->&Arc<ReplicaLease> {
        match self {Self::Fresh(lease)=>lease,Self::Held(reader)=>&reader.lease}
    }
}
// One checked index per caller occurrence. This is only projection order;
// original canonical addresses and real leases remain the ownership inputs.
fn checked_read_ordinal(index:usize)->Result<u32> {
    u32::try_from(index).map_err(|_|DataFlowError::Exhausted("prepared read index".into()))
}
struct PreparedReads<'a> {
    // The same table serves identity-based generic/COW lookups and unique
    // preparation. Its stable insertion indices avoid a second full-key hash.
    entries:indexmap::IndexMap<&'a PageRef,(ReplicaAddress,Option<PreparedReader>)>,
    order:Vec<u32>,
}
struct PendingRead {
    ordinal:Option<u32>,
    // Losing preparations remain owned here until after the owner guard drops.
    // Taking a winning row transfers its original lease into the same ledger.
    pending:Option<(ReplicaAddress,Arc<ReplicaLease>)>,
}
struct ReadInstall {
    order:Vec<u32>,readers:Vec<Option<Arc<RequestReplicaLease>>>,
    fresh:Vec<PendingRead>,_reused:Vec<Arc<RequestReplicaLease>>,
}
impl ReadInstall {
    // Common-prefix acquisition returns a length only. Install its selected
    // fresh rows without constructing an unused ordered reader projection.
    // The original prefix candidate table supplies unique canonical addresses;
    // this adapter is not another de-duplication or quota authority.
    fn inventory_only(fresh:Vec<(ReplicaAddress,Arc<ReplicaLease>)>,reused:Vec<Arc<RequestReplicaLease>>)->Self {
        Self {order:Vec::new(),readers:Vec::new(),fresh:fresh.into_iter().map(|row|
            PendingRead {ordinal:None,pending:Some(row)}).collect(),_reused:reused}
    }
}
impl<'a> PreparedReads<'a> {
    fn get(&self,item:&PageRef)->Option<&Arc<ReplicaLease>> {
        self.entries.get(item).and_then(|(_,reader)|reader.as_ref()).map(PreparedReader::lease)
    }
    // Sequential consumers already have the checked occurrence order. Borrow
    // the same prepared reader without hashing its full identity/target again.
    // Arbitrary COW lookups retain get(); neither path acquires another grant.
    fn reader_at(&self,occurrence:usize)->Option<&Arc<ReplicaLease>> {
        let index=usize::try_from(*self.order.get(occurrence)?).ok()?;
        self.entries.get_index(index).and_then(|(_,(_,reader))|reader.as_ref()).map(PreparedReader::lease)
    }
    fn into_install(self)->ReadInstall {
        let mut result=ReadInstall {order:self.order,readers:Vec::with_capacity(self.entries.len()),
            fresh:Vec::with_capacity(self.entries.len()),_reused:Vec::new()};
        for (index,(_,(address,reader))) in self.entries.into_iter().enumerate() {
            match reader.expect("successful preparation fills every reader") {
                PreparedReader::Fresh(lease)=> {
                    let ordinal=checked_read_ordinal(index).expect("preparation checked every table index");
                    result.readers.push(None);
                    result.fresh.push(PendingRead {ordinal:Some(ordinal),pending:Some((address,lease))});
                },
                PreparedReader::Held(reader)=>result.readers.push(Some(reader)),
            }
        }
        result
    }
}
pub struct GlobalRequestRefs {
    epoch: u64, limit: usize, read_limit:usize,group_reads:GroupReads,store: Arc<ReplicaStore>, used: Arc<ReferenceCapacity>,
    owners: RwLock<HashMap<u64,Arc<Mutex<Owner>>>>,
    private_used: Arc<AtomicUsize>, private_quarantined: Arc<AtomicUsize>,
}
impl GlobalRequestRefs {
    pub fn new(epoch: u64, limit: usize, store: Arc<ReplicaStore>) -> Result<Self> {
        Self::new_with_reference_limit(epoch,limit,limit,store)
    }
    pub fn new_with_reference_limit(epoch:u64,limit:usize,read_limit:usize,store:Arc<ReplicaStore>)->Result<Self> {
        if epoch==0 || limit==0 || limit>65536 || read_limit==0 || read_limit>1_048_576 {return Err(DataFlowError::Invalid("global reference limits".into()));}
        let used=Arc::new(ReferenceCapacity {used:AtomicUsize::new(0),revision:Arc::new(AtomicU64::new(0)),
            waiting:AtomicBool::new(false),events:store.capacity_events()});
        Ok(Self {epoch,limit,read_limit,group_reads:Default::default(),store,used,owners:RwLock::new(HashMap::new()),
            private_used:Arc::new(AtomicUsize::new(0)),private_quarantined:Arc::new(AtomicUsize::new(0))})
    }
    pub(crate) fn bind_owner(&self, owner: OwnerToken, closed: Arc<AtomicBool>) -> Result<()> {
        if owner.epoch!=self.epoch || owner.id==0 || closed.load(Ordering::Acquire) {
            return Err(DataFlowError::Stale("global reference owner".into()));
        }
        let mut owners=self.owners.write();
        if owners.contains_key(&owner.id) { return Err(DataFlowError::Busy("global reference owner already bound".into())); }
        if owners.len()>=self.limit { return Err(DataFlowError::Exhausted("global reference owners".into())); }
        owners.insert(owner.id,Arc::new(Mutex::new(Owner {closed:false,parent_closed:closed,requests:HashMap::new()})));Ok(())
    }
    fn owner(&self, owner: OwnerToken) -> Result<Arc<Mutex<Owner>>> {
        if owner.epoch!=self.epoch { return Err(DataFlowError::Stale("global reference epoch".into())); }
        self.owners.read().get(&owner.id).cloned().ok_or_else(||DataFlowError::Stale("global reference owner".into()))
    }
    fn active(owner: &Owner, scope: &Arc<RequestScope>) -> Result<()> {
        if owner.closed || owner.parent_closed.load(Ordering::Acquire) { return Err(DataFlowError::Stale("global reference owner closed".into())); }
        scope.check()?;
        if owner.requests.get(&scope.request()).is_some_and(|r|!Arc::ptr_eq(&r.scope,scope)) {
            return Err(DataFlowError::Stale("global reference request identity".into()));
        }
        Ok(())
    }
    fn selection(items: &[PageRef]) -> Result<()> {
        if items.is_empty() || items.len()>256 || items.iter().collect::<HashSet<_>>().len()!=items.len() {
            return Err(DataFlowError::Invalid("global reference batch".into()));
        }
        for (page,key) in items { page.validate()?;key.validate()?; }
        Ok(())
    }
    /// Set-union borrowing is idempotent for the same request and full page/key.
    /// Prepare pins outside owner locks; recheck cancellation/quota at commit.
    pub fn acquire_batch(&self, scope: &Arc<RequestScope>, items: &[PageRef]) -> Result<Vec<Arc<RequestReplicaLease>>> {
        Self::selection(items)?;let owner=self.owner(scope.owner())?;
        let mut prepared=self.prepare_reads(&owner,scope,items,None)?.into_install();
        let mut owner=owner.lock();Self::active(&owner,scope)?;
        let result=self.install_reads(&mut owner,scope,&mut prepared)?;
        drop(owner);drop(prepared);Ok(result)
    }
    /// Atomically install the longest locally Ready prefix shared by every
    /// component. Misses are ordinary cache misses; hits remain pinned in this
    /// original request inventory until allocation or request cleanup consumes
    /// them. Remote discovery/materialization must run in the caller's job.
    pub fn acquire_common_prefix(&self,scope:&Arc<RequestScope>,groups:&[Vec<PageRef>])->Result<usize> {
        self.acquire_common_prefix_from(scope,&groups.iter().map(Vec::as_slice).collect::<Vec<_>>(),None)
    }
    /// Discovery already pins local hits. Transfer those leases into the
    /// request inventory instead of opening a second physical reader.
    pub(crate) fn acquire_common_prefix_with_sources(&self,scope:&Arc<RequestScope>,groups:&[impl AsRef<[PageRef]>],sources:&HashMap<PageRef,Arc<ReplicaLease>>)->Result<usize> {
        self.acquire_common_prefix_from(scope,&groups.iter().map(AsRef::as_ref).collect::<Vec<_>>(),Some(sources))
    }
    /// Acquire the longest locally Ready prefix across ragged columns (used when
    /// components declare periodic `PageStripe` ownership, so column `k` only
    /// requires components that own `k`).
    pub(crate) fn acquire_striped_prefix_with_sources(&self,scope:&Arc<RequestScope>,columns:&[Vec<PageRef>],sources:&HashMap<PageRef,Arc<ReplicaLease>>)->Result<usize> {
        if columns.is_empty() {return Ok(0);}
        let total:usize=columns.iter().map(Vec::len).sum();
        if total>1_048_576 {return Err(DataFlowError::Invalid("common prefix geometry".into()));}
        let owner=self.owner(scope.owner())?;
        enum PrefixReader {
            Missing,
            Held(Arc<RequestReplicaLease>),
            Fresh(Arc<ReplicaLease>),
        }
        let mut candidates=indexmap::IndexMap::new();
        let mut col_positions:Vec<Vec<usize>>=Vec::with_capacity(columns.len());
        for column in columns {
            let mut pos=Vec::with_capacity(column.len());
            for item @ (page,key) in column {
                let entry=candidates.entry(item);
                pos.push(entry.index());
                if let indexmap::map::Entry::Vacant(entry)=entry {
                    page.validate()?;key.validate()?;
                    let (reader,address)=if let Some(source)=sources.get(item) {
                        (PrefixReader::Fresh(source.clone()),Some(self.store.address_from_source_or_in_place_host(page,key,source)?))
                    } else {
                        let address=match self.store.resolve_replica(page,key) {Ok(address)=>Some(address),Err(DataFlowError::NotFound(_))=>None,Err(error)=>return Err(error)};
                        (PrefixReader::Missing,address)
                    };
                    entry.insert((reader,false,address));
                }
            }
            col_positions.push(pos);
        }
        {
            let owner=owner.lock();Self::active(&owner,scope)?;
            if let Some(held)=owner.requests.get(&scope.request()) {
                for (_,(reader,_,address)) in &mut candidates {
                    if let Some(lease)=address.as_ref().and_then(|address|held.pages.get(address)) {*reader=PrefixReader::Held(lease.clone());}
                }
            }
        }
        let mut missing=Vec::new();
        for (index,(_,(reader,_,_))) in candidates.iter().enumerate() {
            if matches!(reader,PrefixReader::Missing) {missing.push(index);}
        }
        for wave in missing.chunks(256) {
            scope.check()?;
            for index in wave {
                let (_,(reader,_,address))=candidates.get_index_mut(*index).unwrap();
                let Some(address)=address else {continue;};
                match self.store.acquire_resolved(address) {
                    Ok(lease)=>*reader=PrefixReader::Fresh(Arc::new(lease)),
                    Err(DataFlowError::NotFound(_)|DataFlowError::Busy(_))=>(),
                    Err(error)=>return Err(error),
                }
            }
        }
        let matched=(0..columns.len()).take_while(|&col| col_positions[col].iter().all(|&idx|
            !matches!(candidates.get_index(idx).unwrap().1.0,PrefixReader::Missing))).count();
        for col in &col_positions[..matched] {
            for &idx in col {candidates.get_index_mut(idx).unwrap().1.1=true;}
        }
        let mut fresh=Vec::new();let mut reused=Vec::new();
        for (_,(reader,selected,address)) in candidates {
            match reader {
                PrefixReader::Fresh(lease) if selected=>{fresh.push((address.expect("selected canonical page"),lease));},
                PrefixReader::Held(lease)=>reused.push(lease),
                _=>{},
            }
        }
        if let Some(session)=scope.session_key() {
            for (address,lease) in &mut fresh {
                scope.check()?;
                *lease=self.store.acquire_session_with_source(address.identity(),address.replica(),session,Some(lease.clone()))?;
            }
        }
        let mut prepared=ReadInstall::inventory_only(fresh,reused);
        let mut owner=owner.lock();Self::active(&owner,scope)?;
        self.install_reads(&mut owner,scope,&mut prepared)?;
        drop(owner);drop(prepared);
        Ok(matched)
    }
    fn acquire_common_prefix_from(&self,scope:&Arc<RequestScope>,groups:&[&[PageRef]],sources:Option<&HashMap<PageRef,Arc<ReplicaLease>>>)->Result<usize> {
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let started=trace.then(std::time::Instant::now);
        if groups.is_empty() || groups.len()>crate::types::MAX_MODEL_COMPONENTS {return Err(DataFlowError::Invalid("common prefix component bound".into()));}
        let count=groups[0].len();
        if groups.iter().any(|group|group.len()!=count) || groups.len().checked_mul(count).is_none_or(|n|n>1_048_576) {return Err(DataFlowError::Invalid("common prefix geometry".into()));}
        let owner=self.owner(scope.owner())?;
        // One borrowed-key preparation table owns deduplication, availability
        // and complete-column selection. Physical leases remain provisional
        // until the existing request inventory commits its quota atomically.
        enum PrefixReader {
            Missing,
            Held(Arc<RequestReplicaLease>),
            Fresh(Arc<ReplicaLease>),
        }
        let mut candidates=indexmap::IndexMap::new();
        let mut positions=Vec::with_capacity(groups.len()*count);
        for item @ (page,key) in groups.iter().flat_map(|group|group.iter()) {
            let entry=candidates.entry(item);
            positions.push(entry.index());
            if let indexmap::map::Entry::Vacant(entry)=entry {
                page.validate()?;key.validate()?;
                let (reader,address)=if let Some(source)=sources.and_then(|sources|sources.get(item)) {
                    (PrefixReader::Fresh(source.clone()),Some(self.store.address_from_source_or_in_place_host(page,key,source)?))
                } else {
                    let address=match self.store.resolve_replica(page,key) {Ok(address)=>Some(address),Err(DataFlowError::NotFound(_))=>None,Err(error)=>return Err(error)};
                    (PrefixReader::Missing,address)
                };
                entry.insert((reader,false,address));
            }
        }
        let rows=candidates.len();
        {
            let owner=owner.lock();Self::active(&owner,scope)?;
            if let Some(held)=owner.requests.get(&scope.request()) {
                for (_,(reader,_,address)) in &mut candidates {
                    if let Some(lease)=address.as_ref().and_then(|address|held.pages.get(address)) {*reader=PrefixReader::Held(lease.clone());}
                }
            }
        }
        let selected_at=started.map(|at|at.elapsed());
        let mut missing=Vec::new();
        for (index,(_,(reader,_,_))) in candidates.iter().enumerate() {
            if matches!(reader,PrefixReader::Missing) {missing.push(index);}
        }
        // Positions remain stable: preparation never removes candidates.
        // Physical lookup borrows those descriptors for this bounded wave.
        for wave in missing.chunks(256) {
            scope.check()?;
            for index in wave {
                let (_, (reader,_,address))=candidates.get_index_mut(*index).unwrap();
                let Some(address)=address else {continue;};
                match self.store.acquire_resolved(address) {
                    Ok(lease)=>*reader=PrefixReader::Fresh(Arc::new(lease)),
                    Err(DataFlowError::NotFound(_)|DataFlowError::Busy(_))=>(),
                    Err(error)=>return Err(error),
                }
            }
        }
        // Input groups are component-major. Reuse the indices produced by
        // deduplication instead of hashing each full descriptor twice again.
        let matched=(0..count).take_while(|column|(0..groups.len()).all(|component|
            !matches!(candidates.get_index(positions[component*count+column]).unwrap().1.0,PrefixReader::Missing))).count();
        for component in 0..groups.len() {
            for index in &positions[component*count..component*count+matched] {
                candidates.get_index_mut(*index).unwrap().1.1=true;
            }
        }
        let mut fresh=Vec::new();
        let mut reused=Vec::new();
        for (_,(reader,selected,address)) in candidates {
            match reader {
                PrefixReader::Fresh(lease) if selected=>{fresh.push((address.expect("selected canonical page"),lease));},
                // Preserve existing readers across concurrent release/cancel,
                // including ones beyond the newly selected prefix.
                PrefixReader::Held(lease)=>reused.push(lease),
                _=>{},
            }
        }
        let sources_at=started.map(|at|at.elapsed());
        if let Some(session)=scope.session_key() {
            for (address,lease) in &mut fresh {
                scope.check()?;
                *lease=self.store.acquire_session_with_source(address.identity(),address.replica(),session,Some(lease.clone()))?;
            }
        }
        // Prefix acquisition returns only the matched length. The inventory
        // owns every selected reader after install; no caller consumes a second
        // projection of those readers. Avoid cloning all identities and building
        // an immediately discarded result vector under the owner lock.
        let mut prepared=ReadInstall::inventory_only(fresh,reused);
        let prepared_at=started.map(|at|at.elapsed());
        let mut owner=owner.lock();Self::active(&owner,scope)?;
        let locked_at=started.map(|at|at.elapsed());
        self.install_reads(&mut owner,scope,&mut prepared)?;
        drop(owner);drop(prepared);
        if let (Some(started),Some(selected),Some(sources),Some(prepared),Some(locked))=(started,selected_at,sources_at,prepared_at,locked_at) {
            eprintln!("[ttft.v2.prefix.reference_phases] request={} rows={} select_ms={:.3} sources_ms={:.3} session_ms={:.3} owner_wait_ms={:.3} install_ms={:.3}",
                scope.request(),rows,selected.as_secs_f64()*1000.0,(sources-selected).as_secs_f64()*1000.0,
                (prepared-sources).as_secs_f64()*1000.0,(locked-prepared).as_secs_f64()*1000.0,(started.elapsed()-locked).as_secs_f64()*1000.0);
        }
        Ok(matched)
    }
    fn prepare_reads<'a>(&self,owner:&Arc<Mutex<Owner>>,scope:&Arc<RequestScope>,items:&'a [PageRef],
        expected_bytes:Option<usize>)->Result<PreparedReads<'a>> {
        self.prepare_reads_from(owner,scope,items,expected_bytes,None)
    }
    fn prepare_reads_from<'a>(&self,owner:&Arc<Mutex<Owner>>,scope:&Arc<RequestScope>,items:&'a [PageRef],
        expected_bytes:Option<usize>,sources:Option<&crate::global_param::sessions::ReplicaInventory>)->Result<PreparedReads<'a>> {
        let grouped=if items.is_empty() {None} else {
            let owner=owner.lock();Self::active(&owner,scope)?;
            owner.requests.get(&scope.request()).and_then(HeldRequest::group_snapshot)
        };
        let mut entries=indexmap::IndexMap::new();let mut order=Vec::with_capacity(items.len());
        for item in items {
            let entry=entries.entry(item);let ordinal=checked_read_ordinal(entry.index())?;
            if let indexmap::map::Entry::Vacant(entry)=entry {
                let (address,reader)=if let Some(lease)=grouped.as_ref().and_then(|grouped|grouped.reader(item)) {
                    (self.store.address_from_source(&item.0,&item.1,&lease.lease)?,Some(PreparedReader::Held(lease)))
                } else {(self.store.resolve_replica(&item.0,&item.1)?,None)};
                entry.insert((address,reader));
            }
            order.push(ordinal);
        }
        let mut prepared=PreparedReads {entries,order};
        if prepared.entries.values().any(|(_,reader)|reader.is_none()) {
            let owner=owner.lock();Self::active(&owner,scope)?;
            let held=owner.requests.get(&scope.request());
            let mut missing=0;
            for (_,(address,reader)) in prepared.entries.iter_mut().filter(|(_,(_,reader))|reader.is_none()) {
                if let Some(lease)=held.and_then(|request|request.pages.get(address)) {
                    *reader=Some(PreparedReader::Held(lease.clone()));
                } else {missing+=1;}
            }
            if held.map_or(0,|request|request.pages.len())+missing>self.read_limit {
                return Err(DataFlowError::Exhausted("global request reference count".into()));
            }
        } else {scope.check()?;}
        for (item,(address,reader)) in &mut prepared.entries {
            if reader.is_some() {continue;}
            scope.check()?;
            let (page,key)=*item;
            let source=sources.and_then(|sources|sources.get(address)).cloned();
            if source.as_ref().is_some_and(|lease|!address.accepts(lease)) {return Err(DataFlowError::Stale("session source differs from canonical page".into()));}
            let lease=match scope.session_key() {
                Some(session)=>self.store.acquire_session_with_source(page,key,session,source)?,
                None=>match source {Some(lease)=>{lease.record_demand()?;lease},None=>Arc::new(self.store.acquire_resolved(address)?)},
            };
            *reader=Some(PreparedReader::Fresh(lease));
        }
        if expected_bytes.is_some_and(|bytes|prepared.entries.values().any(|(_,reader)|
            reader.as_ref().expect("prepared reader").lease().allocation().bytes!=bytes)) {
            return Err(DataFlowError::Invalid("prefix page size".into()));
        }
        Ok(prepared)
    }
    // Caller holds the owner lock, has checked admission, and drops all unused
    // prepared readers outside that lock. Every fallible check precedes install.
    fn install_reads(&self,owner:&mut Owner,scope:&Arc<RequestScope>,prepared:&mut ReadInstall)
        ->Result<Vec<Arc<RequestReplicaLease>>> {
        let held=owner.requests.get(&scope.request());
        let new_count=prepared.fresh.iter().filter_map(|row|row.pending.as_ref())
            .filter(|(item,_)|held.is_none_or(|r|!r.pages.contains_key(item))).count();
        if held.map_or(0,|r|r.pages.len())+new_count>self.read_limit {
            return Err(DataFlowError::Exhausted("global request reference count".into()));
        }
        match self.used.reserve(new_count,self.read_limit) {
            // A new reader can wait without holding this budget. Growth must
            // retain the previous fail-fast contract: competing holders could
            // otherwise consume the entire budget and wait on one another.
            Err(DataFlowError::DeviceCapacity(_)) if held.is_some_and(|r|!r.pages.is_empty() || !r.read_groups.is_empty())=>
                return Err(DataFlowError::Exhausted("global reference growth budget".into())),
            result=>result?,
        }
        let held=owner.requests.entry(scope.request()).or_insert_with(||HeldRequest::new(scope));
        // Resolve each unique row once. The original quota/entry commit stays
        // under this guard; losers keep their physical lease in prepared until
        // the caller unlocks. Ordered results use checked table indices, never
        // another owner-map lookup per occurrence.
        for row in &mut prepared.fresh {
            let Some((item,lease))=row.pending.take() else {continue;};
            match held.pages.entry(item) {
                std::collections::hash_map::Entry::Vacant(entry)=> {
                    let reader=Arc::new(RequestReplicaLease {lease,_charge:Some(ReferenceCharge(self.used.clone())),_group:None});
                    if let Some(ordinal)=row.ordinal {
                        prepared.readers[usize::try_from(ordinal).expect("read ordinal fits host index")]=Some(reader.clone());
                    }
                    entry.insert(reader);
                },
                std::collections::hash_map::Entry::Occupied(entry)=> {
                    if let Some(ordinal)=row.ordinal {
                        prepared.readers[usize::try_from(ordinal).expect("read ordinal fits host index")]=Some(entry.get().clone());
                    }
                    row.pending=Some((entry.key().clone(),lease));
                },
            }
        }
        Ok(prepared.order.iter().map(|ordinal|
            prepared.readers[usize::try_from(*ordinal).expect("read ordinal fits host index")]
                .as_ref().expect("successful install resolves every ordered reader").clone()).collect())
    }
    /// Lookup does not acquire additional physical readers. Returned Arcs keep
    /// existing readers safe if request cleanup wins while CPU read is running.
    pub fn borrow_batch(&self, scope: &Arc<RequestScope>, items: &[PageRef]) -> Result<Vec<Arc<RequestReplicaLease>>> {
        Self::selection(items)?;
        let items=items.iter().map(|(page,key)|self.store.resolve_replica(page,key)).collect::<Result<Vec<_>>>()?;
        let owner=self.owner(scope.owner())?;let owner=owner.lock();Self::active(&owner,scope)?;
        let held=owner.requests.get(&scope.request()).ok_or_else(||DataFlowError::NotFound("global request refs".into()))?;
        items.iter().map(|item|held.pages.get(item).cloned().or_else(||held.group_reader(&(item.identity().clone(),item.replica().clone())))
            .ok_or_else(||DataFlowError::NotFound("global request page ref".into()))).collect()
    }
    /// Relinquish selected inventory references after input policy is final.
    /// Borrowed readers and prepared allocations retain their own Arcs through
    /// actual IO; removing this lookup entry is never a physical completion.
    pub fn release_batch(&self,scope:&Arc<RequestScope>,items:&[PageRef])->Result<usize> {
        Self::selection(items)?;
        let items=items.iter().filter_map(|(page,key)|match self.store.resolve_replica(page,key) {
            Ok(address)=>Some(Ok(address)),Err(DataFlowError::NotFound(_))=>None,Err(error)=>Some(Err(error)),
        }).collect::<Result<Vec<_>>>()?;
        let owner=self.owner(scope.owner())?;
        let retired={let mut owner=owner.lock();Self::active(&owner,scope)?;
            match owner.requests.get_mut(&scope.request()) {
                Some(held)=>{
                    let flat=items.iter().filter_map(|item|held.pages.remove(item)).collect::<Vec<_>>();
                    let (group_count,groups)=held.release_group_members(&items);
                    (flat,group_count,groups)
                },
                None=>(Vec::new(),0,Vec::new()),
            }};
        let count=retired.0.len()+retired.1;self.retire(retired);Ok(count)
    }
    /// Runtime calls only after canonical cancellation. No Redis/eviction/IO;
    /// private reservations are batch-freed after their last actual user drops.
    pub(crate) fn release_request(&self, id: OwnerToken, request: u64) -> Result<()> {
        self.store.clear_staged_sources_for_request(id, request);
        let owner=match self.owner(id) { Ok(owner)=>owner,Err(DataFlowError::Stale(_))=>return Ok(()),Err(e)=>return Err(e) };
        let retired={
            let mut owner=owner.lock();
            if owner.requests.get(&request).is_some_and(|r|r.scope.check().is_ok()) {
                return Err(DataFlowError::Invalid("global request is not cancelled".into()));
            }
            owner.requests.remove(&request)
        };
        self.retire(retired);Ok(())
    }
    pub(crate) fn close_owner(&self, id: OwnerToken) -> Result<()> {
        self.store.clear_staged_sources_for_owner(id);
        let owner=self.owner(id)?;
        let retired={let mut owner=owner.lock();owner.closed=true;std::mem::take(&mut owner.requests)};
        self.owners.write().remove(&id.id);self.retire(retired);Ok(())
    }
    // The owner lock is already released. References, physical pins and
    // capacity tickets change immediately; combine only this bounded teardown's
    // wakeups using the same mechanism as scheduler retirement. Escaping
    // borrowers still wake independently when their actual last pin drops.
    fn retire<T>(&self,retired:T) {
        if let Some(events)=&self.used.events {events.batch_notifications(||drop(retired));}
        else {drop(retired);}
    }
    pub(crate) fn request_page_snapshot(&self,scope:&Arc<RequestScope>)->Result<RequestPageSnapshot> {
        let owner=self.owner(scope.owner())?;let owner=owner.lock();Self::active(&owner,scope)?;
        Ok(match owner.requests.get(&scope.request()) {
            Some(held)=>RequestPageSnapshot {
                direct:held.pages.values().cloned().collect(),groups:held.group_snapshot(),
            },
            None=>RequestPageSnapshot {direct:Vec::new(),groups:None},
        })
    }
    pub fn request_page_identities(&self,scope:&Arc<RequestScope>)->Result<Vec<PageIdentity>> {
        let snapshot=self.request_page_snapshot(scope)?;
        Ok(snapshot.identities().cloned().collect::<std::collections::BTreeSet<_>>().into_iter().collect())
    }
    #[cfg(test)]
    fn request_page_identities_locked(&self,scope:&Arc<RequestScope>)->Result<Vec<PageIdentity>> {
        let owner=self.owner(scope.owner())?;let owner=owner.lock();Self::active(&owner,scope)?;
        Ok(owner.requests.get(&scope.request()).map(|r|r.pages.keys().map(|address|address.identity().clone()).chain(r.group_identities()).collect::<std::collections::BTreeSet<_>>().into_iter().collect()).unwrap_or_default())
    }
    pub fn held_references(&self) -> usize { self.used.used.load(Ordering::Acquire) }
}

#[cfg(test)]
#[path="refs_tests.rs"]
mod tests;

#[cfg(test)]
#[path="indexed_install_tests.rs"]
mod indexed_install_tests;
