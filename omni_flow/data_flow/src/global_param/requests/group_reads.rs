//! Pages are matched and held as one ordinary singleton pool or one complete
//! declared aligned layout and offset group.
//! Weak reuse shares existing physical Ready guards, never cache residency or
//! publication authority. Request cleanup retains the original MM scope.
use super::*;
use std::sync::Weak;
use crate::diagnostics::Timer as HistoryTimer;
pub(super) struct GroupReads {
    layouts:Mutex<HashMap<Vec<PageRef>,Weak<ReadLayout>>>,
    next:AtomicU64,
    pages:[RwLock<HashMap<(u64,u64),Weak<PhysicalReadGroup>,ahash::RandomState>>;64],
    inflight:[Mutex<HashSet<(u64,u64),ahash::RandomState>>;64]}
impl Default for GroupReads {
    fn default()->Self {Self {layouts:Mutex::default(),next:AtomicU64::new(1),pages:std::array::from_fn(|_|RwLock::default()),inflight:std::array::from_fn(|_|Mutex::default())}}
}
struct InflightClaim<'a> {
    shard:&'a Mutex<HashSet<(u64,u64),ahash::RandomState>>,
    key:(u64,u64)}
impl Drop for InflightClaim<'_> {
    fn drop(&mut self) { self.shard.lock().remove(&self.key); }
}
pub(super) struct ReadLayout {id:u64,templates:Vec<PageRef>,components:HashMap<Arc<str>,Vec<usize>>,active:Arc<[bool]>}
pub(crate) struct SharedGroupProtection {
    guards:Vec<crate::global_param::replicas::SessionPageProtection>,
    page_count:usize}
impl SharedGroupProtection {
    #[inline]
    pub(crate) fn page_count(&self)->usize {self.page_count}
    #[inline]
    pub(crate) fn events(&self)->Option<&Arc<crate::memory::CapacityEvents>> {
        self.guards.first().and_then(|g|g.events())
    }
    #[inline]
    pub(crate) fn release_vec(grouped:Vec<Arc<Self>>) {
        if grouped.is_empty() {return;}
        if let Some(events)=grouped.iter().find_map(|g|g.events()).cloned() {
            events.batch_notifications(||drop(grouped));
        } else {
            drop(grouped);
        }
    }
    #[inline]
    fn has_removing(&self)->bool {
        self.guards.iter().any(|g|g.has_removing())
    }
}
impl Drop for SharedGroupProtection {
    fn drop(&mut self) {
        let guards=std::mem::take(&mut self.guards);
        crate::global_param::replicas::SessionPageProtection::release_vec(guards);
    }
}
pub(super) struct PhysicalReadGroup {
    layout:Arc<ReadLayout>,
    page_id:u64,
    pub(super) rows:Vec<Arc<RequestReplicaLease>>,
    host_protection:Mutex<Weak<SharedGroupProtection>>}
impl PhysicalReadGroup {
    pub(super) fn acquire_host_protection(&self,session:&str,store:&ReplicaStore)->Result<Arc<SharedGroupProtection>> {
        if let Some(existing)=self.host_protection.lock().upgrade() {
            if !existing.has_removing() {
                return Ok(existing);
            }
        }
        let mut guards=Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            match store.protect_resolved_handle(session,row.lease.resolved_page()) {
                Ok(guard)=>guards.push(guard),
                Err(error)=>{
                    crate::global_param::replicas::SessionPageProtection::release_vec(guards);
                    return Err(error);
                }
            }
        }
        let page_count=guards.len();
        let proposed=Arc::new(SharedGroupProtection {guards,page_count});
        let mut slot=self.host_protection.lock();
        if let Some(winner)=slot.upgrade() {
            if !winner.has_removing() {
                drop(slot);
                drop(proposed);
                return Ok(winner);
            }
        }
        *slot=Arc::downgrade(&proposed);
        Ok(proposed)
    }
}
impl Drop for PhysicalReadGroup {
    fn drop(&mut self) {
        let rows = std::mem::take(&mut self.rows);
        if let Some(events) = rows.first().and_then(|row| row.lease.capacity_events()) {
            events.batch_notifications(|| drop(rows));
        } else {
            drop(rows);
        }
    }
}
#[derive(Clone)]
pub(super) struct HeldReadGroup {
    pub group:Arc<ChargedReadGroup>,active:Arc<[bool]>}
// Per-request accounting follows escaped views without recreating a per-member
// inventory. Shared physical guards remain immutable and independently owned.
pub(super) struct ChargedReadGroup {physical:Arc<PhysicalReadGroup>,_charge:ReferenceCharge}
impl std::ops::Deref for ChargedReadGroup {
    type Target=PhysicalReadGroup;
    fn deref(&self)->&Self::Target {&self.physical}
}
enum InstallationColumns {All,Distinct(Vec<usize>)}
enum SelectedIds<'a> {Ordered(&'a [u64]),Unique(&'a crate::global_param::read_pages::UniquePageIds)}
impl SelectedIds<'_> {
    fn as_slice(&self)->&[u64] {match self {Self::Ordered(ids)=>ids,Self::Unique(ids)=>ids.as_slice()}}
}
pub(crate) struct GroupPrefix {layout:Arc<ReadLayout>,groups:Vec<Arc<PhysicalReadGroup>>,unique:InstallationColumns}
impl GroupPrefix {
    pub(crate) fn len(&self)->usize {self.groups.len()}
    pub(crate) fn resolved_page(&self,column:usize,component:usize)->Option<crate::global_param::replicas::ResolvedPageHandle> {
        self.groups.get(column)?.rows.get(component).map(|row|row.lease.resolved_page())
    }
    fn new(layout:Arc<ReadLayout>,groups:Vec<Arc<PhysicalReadGroup>>)->Self {
        // Selection order and length include repeated columns. Installation
        // budgets only their first occurrence, before taking the owner lock.
        let mut seen=HashSet::with_capacity(groups.len());
        let unique=groups.iter().enumerate().filter_map(|(index,group)|seen.insert(group.page_id).then_some(index)).collect();
        Self {layout,groups,unique:InstallationColumns::Distinct(unique)}
    }
    fn installation_groups(&self)->impl Iterator<Item=&Arc<PhysicalReadGroup>> {
        let count=match &self.unique {InstallationColumns::All=>self.groups.len(),InstallationColumns::Distinct(indices)=>indices.len()};
        (0..count).map(|column|match &self.unique {
            InstallationColumns::All=>&self.groups[column],
            InstallationColumns::Distinct(indices)=>&self.groups[indices[column]]})
    }
}
pub(super) struct GroupSnapshot {
    layouts:Vec<Arc<ReadLayout>>,
    groups:Arc<HashMap<(u64,u64),HeldReadGroup,ahash::RandomState>>}
// Ordered template matches only. This grants no read and retains no physical
// owner; the surrounding original inventory and each live canonical peek do.
struct SourceMembers(Vec<(u64,usize)>);
fn member_from<'a>(layouts:&[Arc<ReadLayout>],page:&PageIdentity,target:&ReplicaKey,
    lookup:impl Fn(u64,u64)->Option<(&'a Arc<ChargedReadGroup>,&'a [bool])>)->Option<(&'a Arc<ChargedReadGroup>,usize)> {
    layouts.iter().find_map(|layout| {
        let index=layout.components.get(&page.component)?.iter().copied().find(|index| {
            let (template,key)=&layout.templates[*index];
            template.parameter==page.parameter && template.revision==page.revision
                && template.schema==page.schema && key==target
        })?;
        let (group,active)=lookup(layout.id,page.page_id)?;
        active[index].then_some((group,index))
    })
}
fn reader_from<'a>(layouts:&[Arc<ReadLayout>],page:&PageIdentity,target:&ReplicaKey,
    lookup:impl Fn(u64,u64)->Option<(&'a Arc<ChargedReadGroup>,&'a [bool])>)->Option<Arc<RequestReplicaLease>> {
    let (group,index)=member_from(layouts,page,target,lookup)?;
    Some(Arc::new(RequestReplicaLease {lease:group.rows[index].lease.clone(),
        _charge:None,_group:Some(group.clone())}))
}
impl GroupSnapshot {
    pub(super) fn identities(&self)->impl Iterator<Item=&PageIdentity>+'_ {
        self.groups.values().flat_map(|held|held.group.rows.iter().zip(held.active.iter())
            .filter(|(_,active)|**active).map(|(row,_)|row.lease.identity()))
    }
    pub(super) fn resolved_pages(&self)->impl Iterator<Item=(&PageIdentity,crate::global_param::replicas::ResolvedPageHandle)>+'_ {
        self.groups.values().flat_map(|held|held.group.rows.iter().zip(held.active.iter())
            .filter(|(_,active)|**active)
            .map(|(row,_)|(row.lease.identity(),row.lease.resolved_page())))
    }
    pub(super) fn len_hint(&self)->usize {
        self.groups.values().map(|held|held.group.rows.len()).sum()
    }
    pub(super) fn has_unique_pages(&self)->bool {
        if self.layouts.len()!=1 {return false;}
        let layout=&self.layouts[0];
        layout.components.values().all(|indices|indices.len()==1)
    }
    pub(super) fn acquire_host_protections(&self,session:&str,store:&ReplicaStore)->Result<Option<(Vec<Arc<SharedGroupProtection>>,usize)>> {
        if !self.has_unique_pages() {return Ok(None);}
        let mut protections=Vec::with_capacity(self.groups.len());
        let mut total_pages=0usize;
        for held in self.groups.values() {
            if !held.active.iter().all(|a|*a) {
                return Ok(None);
            }
            let shared=held.group.acquire_host_protection(session,store)?;
            total_pages+=shared.page_count();
            protections.push(shared);
        }
        Ok(Some((protections,total_pages)))
    }
    fn source_members(&self,template:super::super::allocation_group::SourceTemplate<'_>)->SourceMembers {
        SourceMembers(self.layouts.iter().filter_map(|layout| {
            let index=layout.components.get(template.component)?.iter().copied().find(|index| {
                let (page,key)=&layout.templates[*index];
                &page.parameter==template.parameter && &page.revision==template.revision
                    && &page.schema==template.schema && key==template.target
            })?;
            Some((layout.id,index))
        }).collect())
    }
    fn member_from_members(&self,members:&SourceMembers,page_id:u64)->Option<(&Arc<ChargedReadGroup>,usize)> {
        members.0.iter().find_map(|(layout,index)| {
            let held=self.groups.get(&(*layout,page_id))?;
            held.active[*index].then_some((&held.group,*index))
        })
    }
    fn source_from_members(&self,members:&SourceMembers,page_id:u64)->Option<&ReplicaLease> {
        self.member_from_members(members,page_id).map(|(group,index)|group.rows[index].lease.as_ref())
    }
    fn read_ref_from_members(&self,members:&SourceMembers,page_id:u64)->Option<PreparedReadRef> {
        self.member_from_members(members,page_id).map(|(group,index)|PreparedReadRef::Group {group:group.clone(),index})
    }
    pub(super) fn reader(&self,item:&PageRef)->Option<Arc<RequestReplicaLease>> {
        self.reader_parts(&item.0,&item.1)
    }
    fn reader_parts(&self,page:&PageIdentity,target:&ReplicaKey)->Option<Arc<RequestReplicaLease>> {
        reader_from(&self.layouts,page,target,|layout,page|self.groups.get(&(layout,page)).map(|held|(&held.group,&*held.active)))
    }
    #[cfg(test)]
    fn source(&self,page:&PageIdentity,target:&ReplicaKey)->Option<&ReplicaLease> {
        let (group,index)=member_from(&self.layouts,page,target,|layout,page|
            self.groups.get(&(layout,page)).map(|held|(&held.group,&*held.active)))?;
        Some(group.rows[index].lease.as_ref())
    }
    fn read_ref(&self,page:&PageIdentity,target:&ReplicaKey)->Option<PreparedReadRef> {
        let (group,index)=member_from(&self.layouts,page,target,|layout,page|
            self.groups.get(&(layout,page)).map(|held|(&held.group,&*held.active)))?;
        Some(PreparedReadRef::Group {group:group.clone(),index})
    }
}
impl HeldRequest {
    #[cfg(test)]
    fn has_group_source(&self,page:&PageIdentity,target:&ReplicaKey)->bool {
        member_from(&self.read_layouts,page,target,|layout,page|
            self.read_groups.get(&(layout,page)).map(|held|(&held.group,&*held.active))).is_some()
    }
    pub(super) fn group_reader(&self,item:&PageRef)->Option<Arc<RequestReplicaLease>> {
        reader_from(&self.read_layouts,&item.0,&item.1,|layout,page|self.read_groups.get(&(layout,page)).map(|held|(&held.group,&*held.active)))
    }
    /// Borrow the original immutable group inventory in constant time. Only
    /// an install/release overlapping a snapshot copies the map; original
    /// physical guards and request charges still follow their last borrower.
    /// Per-member resolution remains outside the shared owner lock.
    pub(super) fn group_snapshot(&self)->Option<GroupSnapshot> {
        if self.read_groups.is_empty() {return None;}
        Some(GroupSnapshot {layouts:self.read_layouts.clone(),groups:self.read_groups.clone()})
    }
    pub(super) fn group_locations(&self)->impl Iterator<Item=&crate::memory::Location> {
        self.read_layouts.iter().filter(|layout|self.read_groups.keys().any(|(id,_)|*id==layout.id))
            .flat_map(|layout|layout.templates.iter().map(|(_,key)|&key.location))
    }
}
impl GlobalRequestRefs {
    /// Raw admission still peeks each current canonical public Ready entry.
    /// An existing request group supplies only the original directory locator,
    /// not cached readiness, bytes, ownership or permission to issue IO. Its
    /// strong PageCell reference prevents directory collection/ABA. Missing or
    /// released members retain ordinary directory resolution. Admission keeps
    /// its original later scope and resource checks.
    pub(crate) fn inspect_allocation_sources(&self,id:OwnerToken,request:u64,
        plan:&super::super::allocation_group::AllocationGroup)->Result<usize> {
        if plan.branches.iter().all(|branch|branch.plan.read_pages.is_empty() && branch.plan.cow_sources.is_empty()) {
            return plan.inspect_sources(&self.store);
        }
        let snapshot=self.owner(id).ok().and_then(|owner| {
            let wait=HistoryTimer::sync(request,0,"mm.refs.inspect.owner_wait");
            let owner=owner.lock();wait.finish(true);
            let held=owner.requests.get(&request)?;
            Self::active(&owner,&held.scope).ok()?;
            held.group_snapshot()
        });
        if let Some(snapshot) = &snapshot {
            if let Some(count) = self.try_inspect_aligned_sources(snapshot, plan)? {
                return Ok(count);
            }
        }
        plan.inspect_sources_prepared(|template|snapshot.as_ref().map(|snapshot|snapshot.source_members(template)),
            |page,key,members|match snapshot.as_ref().zip(members.as_ref()).and_then(|(snapshot,members)|snapshot.source_from_members(members,page.page_id)) {
                Some(source)=>self.store.ready_bytes_from_source(page,key,source),
                None=>self.store.ready_bytes(page,key)})
    }
    fn try_inspect_aligned_sources(&self, snapshot: &GroupSnapshot,
        plan: &super::super::allocation_group::AllocationGroup) -> Result<Option<usize>> {
        let first_branch = match plan.branches.first() {
            Some(branch) => branch,
            None => return Ok(None)};
        if plan.branches.len() < 2 {
            return Ok(None);
        }
        let Some((_first_template, first_ids)) = first_branch.plan.read_pages.uniform_parts() else {
            return Ok(None);
        };
        if first_ids.is_empty() {
            return Ok(None);
        }
        let mut layout_id: Option<u64> = None;
        let mut branch_specs: Vec<(usize, &PageIdentity, &ReplicaKey, usize)> = Vec::with_capacity(plan.branches.len());
        let mut seen_indices: HashSet<usize, ahash::RandomState> = HashSet::with_capacity_and_hasher(plan.branches.len(), Default::default());
        for branch in &plan.branches {
            let Some((template, ids)) = branch.plan.read_pages.uniform_parts() else {
                return Ok(None);
            };
            if ids != first_ids {
                return Ok(None);
            }
            let members = snapshot.source_members(super::super::allocation_group::SourceTemplate::new(template, &branch.plan.target));
            if members.0.len() != 1 {
                return Ok(None);
            }
            let (lid, index) = members.0[0];
            if let Some(expected_lid) = layout_id {
                if lid != expected_lid {
                    return Ok(None);
                }
            } else {
                layout_id = Some(lid);
            }
            if !seen_indices.insert(index) {
                return Ok(None);
            }
            branch_specs.push((index, template, &branch.plan.target, branch.plan.page_bytes));
        }
        let layout_id = layout_id.unwrap();
        let mut seen_pages: HashSet<u64, ahash::RandomState> = HashSet::with_capacity_and_hasher(first_ids.len(), Default::default());
        let mut verified_keys: Vec<Option<Arc<ReplicaKey>>> = vec![None; branch_specs.len()];
        let mut verified_ns: Vec<Option<(Arc<str>, Arc<str>, Arc<str>, Arc<str>)>> = vec![None; branch_specs.len()];
        let first_branch_spec = branch_specs[0];
        let all_same_bytes = branch_specs.iter().all(|s| s.3 == first_branch_spec.3);
        let mut verified_layout = false;
        for &page_id in first_ids.iter() {
            if !seen_pages.insert(page_id) {
                continue;
            }
            let Some(held) = snapshot.groups.get(&(layout_id, page_id)) else {
                return Ok(None);
            };
            // Fast path: once the first column verifies every branch's template/key
            // against this immutable ReadLayout, subsequent columns only need to
            // verify group membership, page_id, Ready phase, and expected bytes.
            if verified_layout && all_same_bytes && held.active.len() == branch_specs.len() && held.active.iter().all(|a| *a) {
                let mut fast_ok = true;
                for row in held.group.rows.iter() {
                    if !crate::global_param::replicas::ReplicaStore::check_aligned_lease_ready_bytes(
                        &row.lease,
                        page_id,
                        first_branch_spec.3,
                    ) {
                        fast_ok = false;
                        break;
                    }
                }
                if fast_ok {
                    continue;
                }
            }
            for ((&(index, template, target, expected_bytes), verified_key), verified_ns) in branch_specs.iter().zip(verified_keys.iter_mut()).zip(verified_ns.iter_mut()) {
                if !held.active[index] {
                    return Ok(None);
                }
                let source = &held.group.rows[index].lease;
                let actual = self.store.ready_bytes_from_aligned_source(template, page_id, target, source, verified_key, verified_ns)?;
                if actual != expected_bytes {
                    return Err(DataFlowError::Invalid("allocation source page size".into()));
                }
            }
            verified_layout = true;
        }
        let mut total = seen_pages.len() * branch_specs.len();
        for (branch, &(_, template, target, expected_bytes)) in plan.branches.iter().zip(branch_specs.iter()) {
            if branch.plan.cow_sources.is_empty() {
                continue;
            }
            let mut extra_seen: HashSet<u64, ahash::RandomState> = HashSet::default();
            for (cow_page, cow_key) in &branch.plan.cow_sources {
                let members = snapshot.source_members(super::super::allocation_group::SourceTemplate::new(cow_page, cow_key));
                let actual = match snapshot.source_from_members(&members, cow_page.page_id) {
                    Some(source) => self.store.ready_bytes_from_source(cow_page, cow_key, source)?,
                    None => self.store.ready_bytes(cow_page, cow_key)?};
                if actual != expected_bytes {
                    return Err(DataFlowError::Invalid("allocation source page size".into()));
                }
                let same_group = cow_key == target
                    && cow_page.parameter == template.parameter
                    && cow_page.revision == template.revision
                    && cow_page.schema == template.schema
                    && cow_page.component == template.component;
                if (!same_group || !seen_pages.contains(&cow_page.page_id)) && extra_seen.insert(cow_page.page_id) {
                    total += 1;
                }
            }
        }
        Ok(Some(total))
    }
    #[cfg(test)]
    fn inspect_allocation_sources_repeated_resolution(&self,id:OwnerToken,request:u64,
        plan:&super::super::allocation_group::AllocationGroup)->Result<usize> {
        if plan.branches.iter().all(|branch|branch.plan.read_pages.is_empty() && branch.plan.cow_sources.is_empty()) {
            return plan.inspect_sources(&self.store);
        }
        let snapshot=self.owner(id).ok().and_then(|owner| {
            let owner=owner.lock();let held=owner.requests.get(&request)?;
            Self::active(&owner,&held.scope).ok()?;held.group_snapshot()
        });
        plan.inspect_sources_with(|page,key|match snapshot.as_ref().and_then(|snapshot|snapshot.source(page,key)) {
            Some(source)=>self.store.ready_bytes_from_source(page,key,source),None=>self.store.ready_bytes(page,key)})
    }
    /// Existing request groups already own these exact Ready guards. Project
    /// them in caller order without rebuilding a per-component install map.
    /// Any missing member falls back to ordinary canonical acquisition.
    #[cfg(test)]
    pub(super) fn project_group_reads<'a>(&self,owner:&Arc<Mutex<Owner>>,scope:&Arc<RequestScope>,
        items:impl ExactSizeIterator<Item=(&'a PageIdentity,&'a ReplicaKey)>)
        ->Result<Option<Vec<Arc<RequestReplicaLease>>>> {
        if items.len()==0 {return Ok(None);}
        let snapshot={let owner=owner.lock();Self::active(&owner,scope)?;
            owner.requests.get(&scope.request()).and_then(HeldRequest::group_snapshot)};
        let Some(snapshot)=snapshot else {return Ok(None);};
        let mut rows=Vec::with_capacity(items.len());
        for (page,target) in items {
            let Some(reader)=snapshot.reader_parts(page,target) else {return Ok(None);};
            self.store.check_source_matches(page,target,&reader.lease)?;
            rows.push(reader);
        }
        scope.check()?;Ok(Some(rows))
    }
    /// Same original group selection and full source matching as escaped
    /// readers. Each result owns only its selected original charged group;
    /// the temporary inventory snapshot cannot escape into an IO grant.
    pub(super) fn project_group_read_refs<'a>(&self,owner:&Arc<Mutex<Owner>>,scope:&Arc<RequestScope>,
        items:impl ExactSizeIterator<Item=(&'a PageIdentity,&'a ReplicaKey)>)
        ->Result<Option<Vec<PreparedReadRef>>> {
        if items.len()==0 {return Ok(None);}
        let snapshot={let wait=HistoryTimer::sync(scope.request(),0,"mm.refs.project.owner_wait");
            let owner=owner.lock();wait.finish(true);Self::active(&owner,scope)?;
            owner.requests.get(&scope.request()).and_then(HeldRequest::group_snapshot)};
        let Some(snapshot)=snapshot else {return Ok(None);};
        let mut rows=Vec::with_capacity(items.len());
        for (page,target) in items {
            let Some(reader)=snapshot.read_ref(page,target) else {return Ok(None);};
            self.store.check_source_matches(page,target,reader.lease())?;
            rows.push(reader);
        }
        scope.check()?;Ok(Some(rows))
    }
    /// The same original read-group projection without first expanding compact
    /// plans into a matrix of borrowed PageIdentity references.
    pub(super) fn project_group_plan_read_refs(&self,owner:&Arc<Mutex<Owner>>,scope:&Arc<RequestScope>,
        plan:&super::super::allocation_group::AllocationGroup)->Result<Option<Vec<PreparedReadRef>>> {
        let Some(columns) = self.project_group_plan_columns(owner, scope, plan)? else { return Ok(None); };
        let mut rows = Vec::with_capacity(plan.read_count());
        for column in columns {
            match column {
                PreparedReadColumn::Rows(branch_rows) => rows.extend(branch_rows),
                PreparedReadColumn::SharedGroup { groups, index } => {
                    for group in groups.iter() {
                        rows.push(PreparedReadRef::Group { group: group.clone(), index });
                    }
                }
            }
        }
        Ok(Some(rows))
    }
    pub(super) fn project_group_plan_columns(&self,owner:&Arc<Mutex<Owner>>,scope:&Arc<RequestScope>,
        plan:&super::super::allocation_group::AllocationGroup)->Result<Option<Vec<PreparedReadColumn>>> {
        if plan.read_count()==0 {return Ok(None);}
        let snapshot={let wait=HistoryTimer::sync(scope.request(),0,"mm.refs.project.owner_wait");
            let owner=owner.lock();wait.finish(true);Self::active(&owner,scope)?;
            owner.requests.get(&scope.request()).and_then(HeldRequest::group_snapshot)};
        let Some(snapshot)=snapshot else {return Ok(None);};
        let mut columns=Vec::with_capacity(plan.branches.len());
        let mut single_layout_cache: Option<(u64, &[u64], Arc<[Arc<ChargedReadGroup>]>)> = None;
        for branch in &plan.branches {
            if let Some((template,ids))=branch.plan.read_pages.uniform_parts() {
                // Representation proves a fixed namespace/target for this
                // branch. Resolve its immutable layout once; every actual row
                // retains its original full store/source validation and order.
                let members=snapshot.source_members(super::super::allocation_group::SourceTemplate::new(template,&branch.plan.target));
                let single_member=if members.0.len()==1 {Some(members.0[0])} else {None};
                if let Some((layout,index))=single_member {
                    let id_slice: &[u64] = ids;
                    let cached = match single_layout_cache.as_ref() {
                        Some((cached_layout, cached_ids, groups)) if *cached_layout == layout && *cached_ids == id_slice => Some(groups.clone()),
                        _ => None};
                    if let Some(groups) = cached {
                        if let Some(first) = groups.first() {
                            let mut page = template.clone();
                            page.page_id = id_slice[0];
                            self.store.check_source_matches(&page, &branch.plan.target, &first.rows[index].lease)?;
                        }
                        columns.push(PreparedReadColumn::SharedGroup { groups, index });
                    } else {
                        let mut looked_up = Vec::with_capacity(id_slice.len());
                        let mut all_active = true;
                        let mut page = template.clone();
                        for id in id_slice.iter() {
                            page.page_id = *id;
                            let Some(held) = snapshot.groups.get(&(layout, *id)) else { return Ok(None); };
                            if !held.active[index] { return Ok(None); }
                            if all_active && !held.active.iter().all(|a| *a) {
                                all_active = false;
                            }
                            self.store.check_source_matches(&page, &branch.plan.target, &held.group.rows[index].lease)?;
                            looked_up.push(held.group.clone());
                        }
                        let shared: Arc<[Arc<ChargedReadGroup>]> = Arc::from(looked_up);
                        if all_active {
                            single_layout_cache = Some((layout, id_slice, shared.clone()));
                        }
                        columns.push(PreparedReadColumn::SharedGroup { groups: shared, index });
                    }
                } else {
                    let mut branch_rows = Vec::with_capacity(ids.len());
                    let mut page=template.clone();
                    for id in ids.iter() {
                        page.page_id=*id;
                        let Some(reader)=snapshot.read_ref_from_members(&members,*id) else {return Ok(None);};
                        self.store.check_source_matches(&page,&branch.plan.target,reader.lease())?;
                        branch_rows.push(reader);
                    }
                    columns.push(PreparedReadColumn::Rows(branch_rows));
                }
            } else {
                let mut branch_rows = Vec::with_capacity(branch.plan.read_pages.len());
                let complete=branch.plan.read_pages.visit_until(|page|->Result<bool> {
                    let Some(reader)=snapshot.read_ref(page,&branch.plan.target) else {return Ok(false);};
                    self.store.check_source_matches(page,&branch.plan.target,reader.lease())?;
                    branch_rows.push(reader);Ok(true)
                })?;
                if !complete {return Ok(None);}
                columns.push(PreparedReadColumn::Rows(branch_rows));
            }
        }
        scope.check()?;Ok(Some(columns))
    }
    #[cfg(test)]
    fn project_group_plan_read_refs_repeated_template(&self,owner:&Arc<Mutex<Owner>>,scope:&Arc<RequestScope>,
        plan:&super::super::allocation_group::AllocationGroup)->Result<Option<Vec<PreparedReadRef>>> {
        if plan.read_count()==0 {return Ok(None);}
        let snapshot={let owner=owner.lock();Self::active(&owner,scope)?;
            owner.requests.get(&scope.request()).and_then(HeldRequest::group_snapshot)};
        let Some(snapshot)=snapshot else {return Ok(None);};
        let mut rows=Vec::with_capacity(plan.read_count());
        let complete=plan.visit_reads_until(|page,target|->Result<bool> {
            let Some(reader)=snapshot.read_ref(page,target) else {return Ok(false);};
            self.store.check_source_matches(page,target,reader.lease())?;rows.push(reader);Ok(true)
        })?;
        if !complete {return Ok(None);}
        scope.check()?;Ok(Some(rows))
    }
    // Frozen original projection, including its discarded canonical address.
    // It differs only in the validation's temporary Arc construction/drop.
    #[cfg(test)]
    fn project_group_reads_with_temporary_addresses<'a>(&self,owner:&Arc<Mutex<Owner>>,scope:&Arc<RequestScope>,
        items:impl ExactSizeIterator<Item=(&'a PageIdentity,&'a ReplicaKey)>)
        ->Result<Option<Vec<Arc<RequestReplicaLease>>>> {
        if items.len()==0 {return Ok(None);}
        let snapshot={let owner=owner.lock();Self::active(&owner,scope)?;
            owner.requests.get(&scope.request()).and_then(HeldRequest::group_snapshot)};
        let Some(snapshot)=snapshot else {return Ok(None);};
        let mut rows=Vec::with_capacity(items.len());
        for (page,target) in items {
            let Some(reader)=snapshot.reader_parts(page,target) else {return Ok(None);};
            self.store.address_from_source(page,target,&reader.lease)?;
            rows.push(reader);
        }
        scope.check()?;Ok(Some(rows))
    }
    pub(crate) fn prepare_aligned_prefix(&self,scope:&Arc<RequestScope>,groups:&[Vec<PageRef>])->Result<Option<GroupPrefix>> {
        self.prepare_aligned_prefix_len(scope,groups,groups.first().map_or(0,Vec::len))
    }
    pub(crate) fn prepare_aligned_prefix_len(&self,scope:&Arc<RequestScope>,groups:&[Vec<PageRef>],limit:usize)->Result<Option<GroupPrefix>> {
        if groups.is_empty() || groups[0].is_empty() {return Ok(None);}
        if limit>groups[0].len() {return Err(DataFlowError::Invalid("aligned prefix length".into()));}
        // Layout identity covers every column, not only the first page. A
        // heterogeneous selection must retain canonical per-row acquisition.
        if groups.iter().any(|group|group.iter().any(|row| {
            let first=&group[0];
            row.0.parameter!=first.0.parameter || row.0.revision!=first.0.revision
                || row.0.schema!=first.0.schema || row.0.component!=first.0.component || row.1!=first.1
        })) {return Ok(None);}
        if groups.iter().any(|group|group.len()!=groups[0].len()
            || group.iter().zip(&groups[0]).any(|(row,first)|row.0.page_id!=first.0.page_id)) {return Ok(None);}
        let templates=groups.iter().map(|group|group[0].clone()).collect::<Vec<_>>();
        let ids=groups[0].iter().map(|row|row.0.page_id).collect::<Vec<_>>();
        self.prepare_aligned_prefix_compact(scope,&templates,&ids,limit)
    }
    /// Compact uniform component selections use exactly the same layout cache,
    /// Ready guards and request charges as expanded descriptor matrices.
    pub(crate) fn prepare_aligned_prefix_compact(&self,scope:&Arc<RequestScope>,templates:&[PageRef],ids:&[u64],limit:usize)->Result<Option<GroupPrefix>> {
        self.prepare_aligned_prefix_selection(scope,templates,SelectedIds::Ordered(ids),limit)
    }
    pub(crate) fn prepare_aligned_prefix_unique(&self,scope:&Arc<RequestScope>,templates:&[PageRef],ids:&crate::global_param::read_pages::UniquePageIds,limit:usize)->Result<Option<GroupPrefix>> {
        self.prepare_aligned_prefix_selection(scope,templates,SelectedIds::Unique(ids),limit)
    }
    fn prepare_aligned_prefix_selection(&self,scope:&Arc<RequestScope>,templates:&[PageRef],selection:SelectedIds<'_>,limit:usize)->Result<Option<GroupPrefix>> {
        let ids=selection.as_slice();
        if templates.is_empty() || ids.is_empty() {return Ok(None);}
        if limit>ids.len() {return Err(DataFlowError::Invalid("aligned prefix length".into()));}
        let trace=crate::util::ttft_diagnostics_enabled();
        let started=trace.then(std::time::Instant::now);let cpu=trace.then(crate::util::thread_cpu_ns);
        let targets=templates.iter().map(|(_,key)|key.location.clone()).collect::<std::collections::BTreeSet<_>>();
        let members=self.store.aligned_locations(&templates[0].1.location)?.into_iter().collect::<std::collections::BTreeSet<_>>();
        // One ordinary pool needs no cross-pool alignment. A registered layout
        // must still be selected completely, including for singleton selection.
        let ordinary_singleton=templates.len()==1 && members.is_empty();
        if !ordinary_singleton && (targets!=members || targets.len()!=templates.len()) {return Ok(None);}
        let templates=templates.iter().map(|row|{let mut row=row.clone();row.0.page_id=0;row}).collect::<Vec<_>>();
        let layout_started=trace.then(std::time::Instant::now);
        let layout={let mut layouts=self.group_reads.layouts.lock();
            if let Some(layout)=layouts.get(&templates).and_then(Weak::upgrade) {layout} else {
                let mut components:HashMap<Arc<str>,Vec<usize>>=HashMap::new();
                for (index,(page,_)) in templates.iter().enumerate() {components.entry(page.component.clone()).or_default().push(index);}
                let id=self.group_reads.next.try_update(Ordering::Relaxed,Ordering::Relaxed,|id|id.checked_add(1))
                    .map_err(|_|DataFlowError::Exhausted("aligned read layout identities".into()))?;
                let layout=Arc::new(ReadLayout {id,components,active:vec![true;templates.len()].into(),templates:templates.clone()});
                if layouts.len()%32==0 {layouts.retain(|_,layout|layout.strong_count()!=0);}
                layouts.insert(templates,Arc::downgrade(&layout));layout
            }};
        let layout_ms=layout_started.map_or(0.,|at|at.elapsed().as_secs_f64()*1000.);
        let (mut cache_ms,mut source_ms,mut ready_ms)=(0.,0.,0.);let (mut constructed,mut hits)=(0usize,0usize);
        let (mut candidate_won,mut candidate_discarded)=(0usize,0usize);
        let mut selected=Vec::new();
        let mut prefetched:Vec<Arc<PhysicalReadGroup>>=Vec::new();
        let mut deferred_demand_hits = 0u64;
        let demand_now=std::time::Instant::now();
        let demand_ns=crate::global_param::replicas::ReplicaLease::demand_now_ns(demand_now);
        let mut fine_start_col = 0usize;
        let mut macro_hit_missed = false;
        let mut macro_matched_boundaries: Vec<u64> = Vec::new();
        let sample_page = &layout.templates[0].0;
        let anchor_location = self.store.anchor_location_for(&layout.templates[0].1.location);
        let macro_pages = self.store.effective_macro_pages_for(sample_page);
        let complete_local_stripes = self
            .store
            .macro_directory()
            .has_complete_local_stripes_for(&layout.templates[0].1);
        // Phase 6A: Macro-first L1 fast-accept for complete macro blocks (`O(L/K)`).
        // Stops immediately at the first non-L1-complete block (including partial/
        // incomplete tail blocks or cross-medium transitions) and drops down cleanly
        // at `fine_start_col = m * K` to internal fine-page matching below.
        if macro_pages > 1 && complete_local_stripes && limit >= macro_pages {
            let l1_scope = crate::global_param::replicas::macro_page::MacroScope {
                parameter: sample_page.parameter.clone(),
                revision: sample_page.revision.clone(),
                schema: sample_page.schema.clone(),
                anchor_location: anchor_location.clone(),
            };
            let complete_macros = limit / macro_pages;
            for m in 0..complete_macros {
                scope.check()?;
                let start_col = m * macro_pages;
                let end_col = start_col + macro_pages;
                let boundary_pid = ids[end_col - 1];
                if !self.store.macro_directory().has_complete_matching_block(
                    &l1_scope,
                    boundary_pid,
                    &ids[start_col..end_col],
                ) {
                    break;
                }
                let mut block_ok = true;
                for &page_id in &ids[start_col..end_col] {
                    scope.check()?;
                    let key = (layout.id, page_id);
                    let cache = &self.group_reads.pages[page_id as usize % self.group_reads.pages.len()];
                    let cache_started = trace.then(std::time::Instant::now);
                    let existing = cache.read().get(&key).and_then(Weak::upgrade);
                    cache_ms += cache_started.map_or(0., |at| at.elapsed().as_secs_f64() * 1000.);
                    let (held, needs_demand) = if let Some(existing) = existing {
                        hits += 1;
                        (existing, true)
                    } else {
                        let source_started = trace.then(std::time::Instant::now);
                        constructed += layout.templates.len();
                        let rows = match self.store.acquire_column_validated_no_hit(&layout.templates, page_id, demand_now)? {
                            Some(leases) => leases
                                .into_iter()
                                .map(|lease| Arc::new(RequestReplicaLease { lease: Arc::new(lease), _charge: None, _group: None }))
                                .collect::<Vec<_>>(),
                            None => Vec::new(),
                        };
                        source_ms += source_started.map_or(0., |at| at.elapsed().as_secs_f64() * 1000.);
                        if rows.len() != layout.templates.len() {
                            block_ok = false;
                            break;
                        }
                        let first = rows[0].lease.allocation();
                        if rows.iter().any(|row| {
                            row.lease.allocation().slot != first.slot
                                || row.lease.allocation().generation != first.generation
                        }) {
                            block_ok = false;
                            break;
                        }
                        let proposed = Arc::new(PhysicalReadGroup {
                            layout: layout.clone(),
                            page_id,
                            rows,
                            host_protection: Mutex::new(Weak::new()),
                        });
                        let (winner, from_cache) = {
                            let mut cache = cache.write();
                            let winner = cache.get(&key).and_then(Weak::upgrade);
                            if let Some(winner) = winner {
                                if trace { candidate_discarded += 1; }
                                (winner, true)
                            } else {
                                if cache.len() % 256 == 0 {
                                    cache.retain(|_, row| row.strong_count() != 0);
                                }
                                cache.insert(key, Arc::downgrade(&proposed));
                                if trace { candidate_won += 1; }
                                (proposed.clone(), false)
                            }
                        };
                        drop(proposed);
                        (winner, from_cache)
                    };
                    if needs_demand {
                        let ready_started = trace.then(std::time::Instant::now);
                        let ready = if held.rows.len() > 1 {
                            held.rows[0].lease.record_demand_at_ns_deferred_clock(demand_ns).and_then(|()| {
                                for row in &held.rows[1..] {
                                    if row.lease.allocation().content().phase() != crate::global_param::replicas::ReplicaPhase::Ready {
                                        return Err(DataFlowError::Stale("demand reader incarnation changed".into()));
                                    }
                                }
                                Ok(())
                            })
                        } else {
                            held.rows.iter().try_for_each(|row| row.lease.record_demand_at_ns_deferred_clock(demand_ns))
                        };
                        ready_ms += ready_started.map_or(0., |at| at.elapsed().as_secs_f64() * 1000.);
                        match ready {
                            Ok(()) => { deferred_demand_hits += 1; }
                            Err(DataFlowError::Busy(_) | DataFlowError::Stale(_) | DataFlowError::NotFound(_)) => {
                                block_ok = false;
                                break;
                            }
                            Err(error) => return Err(error),
                        }
                    }
                    selected.push(held);
                }
                if !block_ok {
                    macro_hit_missed = true;
                    break;
                }
                macro_matched_boundaries.push(boundary_pid);
                fine_start_col = end_col;
            }
        }
        let mut prefetched_until = fine_start_col;
        for column in fine_start_col..limit {
            if macro_hit_missed {
                break;
            }
            scope.check()?;let page_id=ids[column];let key=(layout.id,page_id);
            let cache=&self.group_reads.pages[page_id as usize%self.group_reads.pages.len()];
            let cache_started=trace.then(std::time::Instant::now);
            let mut existing=cache.read().get(&key).and_then(Weak::upgrade);
            cache_ms+=cache_started.map_or(0.,|at|at.elapsed().as_secs_f64()*1000.);
            if existing.is_none() && column>=prefetched_until && limit-column>1 {
                // Probe the boundary column first: if the prefix already ended
                // here (e.g. uncached suffix pages), do not speculatively scan
                // the following window for non-existent pages.
                let mut probe_page=layout.templates[0].0.clone();
                probe_page.page_id=page_id;
                if self.store.ready_bytes(&probe_page,&layout.templates[0].1).is_err() {break;}
                use crate::global_param::limits::DEFAULT_PAGE_WAVE as COOPERATIVE_WINDOW;
                let window_end=(column+COOPERATIVE_WINDOW).min(limit);
                prefetched_until=window_end;
                let mut missing=Vec::new();
                for idx in column..window_end {
                    let pid=ids[idx];
                    let shard=pid as usize%self.group_reads.pages.len();
                    if self.group_reads.pages[shard].read().get(&(layout.id,pid)).and_then(Weak::upgrade).is_none() {
                        missing.push(pid);
                    }
                }
                if missing.len()>1 {
                    let offset=(scope.request() as usize).wrapping_mul(17)%missing.len();
                    for step in 0..missing.len() {
                        scope.check()?;
                        let pid=missing[(offset+step)%missing.len()];
                        let pkey=(layout.id,pid);
                        let shard=pid as usize%self.group_reads.pages.len();
                        if self.group_reads.pages[shard].read().get(&pkey).and_then(Weak::upgrade).is_some() {
                            continue;
                        }
                        let inflight_shard=&self.group_reads.inflight[shard];
                        if !inflight_shard.lock().insert(pkey) {
                            continue;
                        }
                        let _claim=InflightClaim {shard:inflight_shard,key:pkey};
                        let source_started=trace.then(std::time::Instant::now);
                        constructed+=layout.templates.len();
                        let rows=match self.store.acquire_column_validated_no_hit(&layout.templates,pid,demand_now)? {
                            Some(leases)=>leases.into_iter().map(|lease|Arc::new(RequestReplicaLease {lease:Arc::new(lease),_charge:None,_group:None})).collect::<Vec<_>>(),
                            None=>Vec::new()};
                        source_ms+=source_started.map_or(0.,|at|at.elapsed().as_secs_f64()*1000.);
                        if rows.len()!=layout.templates.len() {continue;}
                        let first=rows[0].lease.allocation();
                        if rows.iter().any(|row|row.lease.allocation().slot!=first.slot
                            || row.lease.allocation().generation!=first.generation) {continue;}
                        let proposed=Arc::new(PhysicalReadGroup {layout:layout.clone(),page_id:pid,rows,host_protection:Mutex::new(Weak::new())});
                        let winner={let mut pcache=self.group_reads.pages[shard].write();
                            if let Some(winner)=pcache.get(&pkey).and_then(Weak::upgrade) {
                                if trace {candidate_discarded+=1;}
                                winner
                            } else {
                                if pcache.len()%256==0 {pcache.retain(|_,row|row.strong_count()!=0);}
                                pcache.insert(pkey,Arc::downgrade(&proposed));
                                if trace {candidate_won+=1;}
                                proposed.clone()
                            }};
                        drop(proposed);
                        prefetched.push(winner);
                    }
                    let cache_started=trace.then(std::time::Instant::now);
                    existing=cache.read().get(&key).and_then(Weak::upgrade);
                    cache_ms+=cache_started.map_or(0.,|at|at.elapsed().as_secs_f64()*1000.);
                }
            }
            let (held,needs_demand)=if let Some(existing)=existing {
                hits+=1;(existing,true)
            } else {
                let source_started=trace.then(std::time::Instant::now);
                constructed+=layout.templates.len();
                let rows=match self.store.acquire_column_validated_no_hit(&layout.templates,page_id,demand_now)? {
                    Some(leases)=>leases.into_iter().map(|lease|Arc::new(RequestReplicaLease {lease:Arc::new(lease),_charge:None,_group:None})).collect::<Vec<_>>(),
                    None=>Vec::new()};
                source_ms+=source_started.map_or(0.,|at|at.elapsed().as_secs_f64()*1000.);
                if rows.len()!=layout.templates.len() {break;}
                let first=rows[0].lease.allocation();
                if rows.iter().any(|row|row.lease.allocation().slot!=first.slot
                    || row.lease.allocation().generation!=first.generation) {break;}
                let proposed=Arc::new(PhysicalReadGroup {layout:layout.clone(),page_id,rows,host_protection:Mutex::new(Weak::new())});
                let (winner,from_cache)={let mut cache=cache.write();
                    let winner=cache.get(&key).and_then(Weak::upgrade);
                    if let Some(winner)=winner {if trace {candidate_discarded+=1;}(winner,true)} else {
                        if cache.len()%256==0 {cache.retain(|_,row|row.strong_count()!=0);}
                        cache.insert(key,Arc::downgrade(&proposed));if trace {candidate_won+=1;}(proposed.clone(),false)
                    }};
                // Provisional loser guards drop after cache lock release.
                drop(proposed);
                (winner,from_cache)
            };
            // Revalidate and record demand for cached/concurrent winners; a
            // freshly acquired column already ran `lease_and_access` under its
            // canonical PageCell lock moments ago and holds live physical pins.
            if needs_demand {
                let ready_started=trace.then(std::time::Instant::now);
                let ready = if held.rows.len() > 1 {
                    held.rows[0].lease.record_demand_at_ns_deferred_clock(demand_ns)
                        .and_then(|()| {
                            for row in &held.rows[1..] {
                                if row.lease.allocation().content().phase() != crate::global_param::replicas::ReplicaPhase::Ready {
                                    return Err(DataFlowError::Stale("demand reader incarnation changed".into()));
                                }
                            }
                            Ok(())
                        })
                } else {
                    held.rows.iter().try_for_each(|row|row.lease.record_demand_at_ns_deferred_clock(demand_ns))
                };
                ready_ms+=ready_started.map_or(0.,|at|at.elapsed().as_secs_f64()*1000.);
                match ready {
                    Ok(())=>{ deferred_demand_hits += 1; },
                    Err(DataFlowError::Busy(_)|DataFlowError::Stale(_)|DataFlowError::NotFound(_))=>break,
                    Err(error)=>return Err(error)}
            }
            selected.push(held);
        }
        if deferred_demand_hits != 0 {
            if let Some(first) = selected.first() {
                let ready_started=trace.then(std::time::Instant::now);
                if let Some(row) = first.rows.first() {
                    row.lease.advance_demand_clock(deferred_demand_hits);
                }
                ready_ms+=ready_started.map_or(0.,|at|at.elapsed().as_secs_f64()*1000.);
            }
        }
        // Batch-record prefix topology & macro heat once per aligned match
        // instead of per column inside `acquire_column`.
        if !selected.is_empty() {
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                sample_page.parameter.clone(),
                sample_page.revision.clone(),
                sample_page.schema.clone(),
            );
            if macro_matched_boundaries.is_empty() {
                self.store.record_prefix_hit(&ns, &anchor_location, &ids[..selected.len()]);
            } else {
                let mut heat_ids = macro_matched_boundaries;
                if selected.len() > fine_start_col {
                    heat_ids.extend_from_slice(&ids[fine_start_col..selected.len()]);
                }
                self.store.record_prefix_hit(&ns, &anchor_location, &heat_ids);
            }
        }
        if let Some(started)=started {eprintln!("[ttft.v2.prefix.group] request={} components={} requested={} matched={} cached={} constructed_rows={} candidate_won={} candidate_discarded={} layout_ms={:.3} cache_ms={:.3} source_ms={:.3} ready_ms={:.3} cpu_ms={:.3} total_ms={:.3}",
            scope.request(),layout.templates.len(),limit,selected.len(),hits,constructed,candidate_won,candidate_discarded,layout_ms,cache_ms,source_ms,ready_ms,
            (crate::util::thread_cpu_ns()-cpu.unwrap()) as f64/1e6,started.elapsed().as_secs_f64()*1000.);}
        Ok(Some(match selection {
            SelectedIds::Ordered(_)=>GroupPrefix::new(layout,selected),
            SelectedIds::Unique(_)=>GroupPrefix {layout,groups:selected,unique:InstallationColumns::All}}))
    }
    pub(crate) fn install_aligned_prefix(&self,scope:&Arc<RequestScope>,prefix:&GroupPrefix)->Result<usize> {
        let count=prefix.groups.len();let owner=self.owner(scope.owner())?;
        let wait=HistoryTimer::sync(scope.request(),0,"mm.refs.install.owner_wait");
        let mut owner=owner.lock();wait.finish(true);
        let _work=HistoryTimer::sync(scope.request(),0,"mm.refs.install.owner_work");
        Self::active(&owner,scope)?;
        let request=owner.requests.entry(scope.request()).or_insert_with(||HeldRequest::new(scope));
        if count==0 {return Ok(0);}
        let fresh=prefix.installation_groups().filter(|group|!request.read_groups.contains_key(&(prefix.layout.id,group.page_id))).count();
        match self.used.reserve(fresh,self.read_limit) {
            Err(DataFlowError::DeviceCapacity(_)) if !request.pages.is_empty() || !request.read_groups.is_empty()=>
                return Err(DataFlowError::Exhausted("global read-group growth budget".into())),
            result=>result?}
        if !request.read_layouts.iter().any(|layout|layout.id==prefix.layout.id) {request.read_layouts.push(prefix.layout.clone());}
        let groups=Arc::make_mut(&mut request.read_groups);
        groups.reserve(fresh);
        for group in prefix.installation_groups() {
            match groups.entry((prefix.layout.id,group.page_id)) {
                std::collections::hash_map::Entry::Occupied(mut entry)=>entry.get_mut().active=prefix.layout.active.clone(),
                std::collections::hash_map::Entry::Vacant(entry)=>{entry.insert(HeldReadGroup {
                    active:prefix.layout.active.clone(),group:Arc::new(ChargedReadGroup {physical:group.clone(),_charge:ReferenceCharge(self.used.clone())})});}}
        }
        Ok(count)
    }
    #[cfg(test)]
    fn install_aligned_prefix_previous(&self,scope:&Arc<RequestScope>,prefix:&GroupPrefix)->Result<usize> {
        let count=prefix.groups.len();let owner=self.owner(scope.owner())?;
        let mut owner=owner.lock();Self::active(&owner,scope)?;
        let request=owner.requests.entry(scope.request()).or_insert_with(||HeldRequest::new(scope));
        if count==0 {return Ok(0);}
        let fresh=prefix.groups.iter().map(|group|(prefix.layout.id,group.page_id))
            .filter(|key|!request.read_groups.contains_key(key)).collect::<HashSet<_>>().len();
        match self.used.reserve(fresh,self.read_limit) {
            Err(DataFlowError::DeviceCapacity(_)) if !request.pages.is_empty() || !request.read_groups.is_empty()=>
                return Err(DataFlowError::Exhausted("global read-group growth budget".into())),
            result=>result?}
        if !request.read_layouts.iter().any(|layout|layout.id==prefix.layout.id) {request.read_layouts.push(prefix.layout.clone());}
        let groups=Arc::make_mut(&mut request.read_groups);
        for group in &prefix.groups {
            match groups.entry((prefix.layout.id,group.page_id)) {
                std::collections::hash_map::Entry::Occupied(mut entry)=>entry.get_mut().active=prefix.layout.active.clone(),
                std::collections::hash_map::Entry::Vacant(entry)=>{entry.insert(HeldReadGroup {
                    active:prefix.layout.active.clone(),group:Arc::new(ChargedReadGroup {physical:group.clone(),_charge:ReferenceCharge(self.used.clone())})});}}
        }
        Ok(count)
    }
}

impl HeldRequest {
    pub(super) fn release_group_members(&mut self,items:&[ReplicaAddress])->(usize,Vec<HeldReadGroup>) {
        let mut count=0;let mut empty=Vec::new();
        let groups=Arc::make_mut(&mut self.read_groups);
        for item in items {
            for layout in &self.read_layouts {
                let Some(indices)=layout.components.get(&item.identity().component) else {continue;};
                let Some(held)=groups.get_mut(&(layout.id,item.identity().page_id)) else {continue;};
                for index in indices {
                    let (template,key)=&layout.templates[*index];
                    if template.parameter==item.identity().parameter && template.revision==item.identity().revision
                        && template.schema==item.identity().schema && key==item.replica() && held.active[*index] {
                        Arc::make_mut(&mut held.active)[*index]=false;count+=1;
                    }
                }
                if !held.active.iter().any(|active|*active) {empty.push((layout.id,item.identity().page_id));}
            }
        }
        empty.sort_unstable();empty.dedup();
        (count,empty.into_iter().filter_map(|key|groups.remove(&key)).collect())
    }
    #[cfg(test)]
    pub(super) fn group_identities(&self)->impl Iterator<Item=PageIdentity>+'_ {
        self.read_groups.values().flat_map(|held|held.group.layout.templates.iter().enumerate()
            .filter(|(index,_)|held.active[*index]).map(|(_,row)| {
                let mut page=row.0.clone();page.page_id=held.group.page_id;page
            }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,transport::Transport,memory::{Location,StorageMedium,Completion}};
    #[test]
    fn prepared_template_projection_matches_full_resolution_with_release_and_cancel() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for width in [2,27] {
                let f=Fixture::new(file,width,16).await;let scope=f.scope(1);let owner=f.refs.owner(scope.owner()).unwrap();
                let plan=compact_source_plan(&f,vec![2,1,2].into());
                let compare=|plan:&crate::global_param::allocation_group::AllocationGroup| {
                    let describe=|result:Result<Option<Vec<PreparedReadRef>>>|result.map(|rows|rows.map(|rows|rows.into_iter().map(|row|(row.lease().identity().clone(),row.lease().allocation().clone())).collect::<Vec<_>>())).map_err(|e|e.to_string());
                    let old=describe(f.refs.project_group_plan_read_refs_repeated_template(&owner,&scope,plan));
                    let new=describe(f.refs.project_group_plan_read_refs(&owner,&scope,plan));assert_eq!(old,new);new
                };
                assert!(compare(&plan).unwrap().is_none());
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
                assert_eq!(compare(&plan).unwrap().unwrap().len(),width*3);
                let mut expanded=plan.clone();for branch in &mut expanded.branches {branch.plan.read_pages=branch.plan.read_pages.expand().into();}
                compare(&expanded).unwrap();
                let mut wrong=plan.clone();wrong.branches[0].plan.target.layout.push_str("-other");assert!(compare(&wrong).unwrap().is_none());
                let mut wrong=expanded.clone();wrong.branches[0].plan.read_pages.expanded_mut()[1].revision="different".into();assert!(compare(&wrong).unwrap().is_none());
                f.refs.release_batch(&scope,&f.groups[0][..1]).unwrap();assert!(compare(&plan).unwrap().is_none());
                scope.cancel();assert!(compare(&plan).is_err());f.release(&scope);drop(prefix);assert_eq!(f.refs.held_references(),0);
            }}
        });
    }
    #[test]
    #[ignore="original charged-group projection with full per-row source validation; isolated CPU/locks"]
    fn prepared_template_projection_local_cost() {
        use std::{hint::black_box,sync::Barrier,time::Instant};
        let concurrency=std::env::var("OMNI_ALLOCATION_PROJECTION_CONCURRENCY").map(|value|value.parse::<usize>().unwrap()).unwrap_or(1);
        assert!([1,128].contains(&concurrency));let pages=960;
        for width in [2,27] {
            let f=omni_native_runtime::task::block_on(Fixture::with_pages(false,width,(pages+8)*concurrency,pages));
            let token=OwnerToken {epoch:1,id:1};let closed=Arc::new(AtomicBool::new(false));f.refs.bind_owner(token,closed.clone()).unwrap();
            let scopes=(1..=concurrency).map(|id|Arc::new(RequestScope::new(token,id as u64,closed.clone()))).collect::<Vec<_>>();let owner=f.refs.owner(token).unwrap();
            let prefix=f.refs.prepare_aligned_prefix(&scopes[0],&f.groups).unwrap().unwrap();for scope in &scopes {f.refs.install_aligned_prefix(scope,&prefix).unwrap();}
            let plans=(0..concurrency).map(|_| {
                let mut plan=compact_source_plan(&f,(1..=pages as u64).collect::<Vec<_>>().into());
                for branch in &mut plan.branches {
                    let (template,ids)=branch.plan.read_pages.uniform_parts().unwrap();let mut template=template.clone();
                    template.parameter=template.parameter.to_string().into();template.revision=template.revision.to_string().into();
                    template.schema=template.schema.to_string().into();template.component=template.component.to_string().into();
                    branch.plan.read_pages=crate::global_param::read_pages::ReadPages::uniform(template,ids.clone());
                }plan
            }).collect::<Vec<_>>();
            for round in 0..6 {for prepared in if round%2==0 {[false,true]}else{[true,false]} {
                let barrier=Barrier::new(concurrency);
                let values=std::thread::scope(|threads| {
                    let tasks=plans.iter().zip(&scopes).map(|(plan,scope)| {
                        let (barrier,f,owner)=(&barrier,&f,&owner);
                        threads.spawn(move|| {
                            barrier.wait();let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            let rows=if prepared {f.refs.project_group_plan_read_refs(owner,scope,plan).unwrap()}else{f.refs.project_group_plan_read_refs_repeated_template(owner,scope,plan).unwrap()}.unwrap();
                            let value=(began.elapsed().as_secs_f64()*1000.,(crate::util::thread_cpu_ns()-cpu) as f64/1e6);
                            assert_eq!(rows.len(),width*pages);black_box(&rows);value
                        })
                    }).collect::<Vec<_>>();tasks.into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>()
                });
                eprintln!("PREPARED_TEMPLATE width={width} pages={pages} concurrency={concurrency} round={round} prepared={prepared} task_wall_ms={:.6} cpu_ms={:.6}",values.iter().map(|x|x.0).sum::<f64>()/concurrency as f64,values.iter().map(|x|x.1).sum::<f64>()/concurrency as f64);
            }}
            for scope in &scopes {f.release(scope);}drop(prefix);assert_eq!(f.refs.held_references(),0);
        }
    }
    struct Fixture {refs:Arc<GlobalRequestRefs>,store:Arc<ReplicaStore>,backend:Arc<LocalTransport>,groups:Vec<Vec<PageRef>>,_directory:tempfile::TempDir}
    impl Fixture {
        async fn new(file:bool,width:usize,quota:usize)->Self {
            Self::with_pages(file,width,quota,2).await
        }
        async fn with_pages(file:bool,width:usize,quota:usize,pages:usize)->Self {
            Self::with_registered_pages(file,width,quota,pages,true).await
        }
        async fn with_registered_pages(file:bool,width:usize,quota:usize,pages:usize,aligned:bool)->Self {
            let directory=tempfile::tempdir().unwrap();let backend=Arc::new(LocalTransport::default());
            let mut groups=Vec::new();
            for component in 0..width {
                let key=ReplicaKey {layout:format!("field-layout-{component}"),location:Location {endpoint:"local".into(),epoch:1,
                    pool:format!("field-{component}"),storage:if file {StorageMedium::File {volume:"test".into()}}
                    else {StorageMedium::Host {numa:None,pinned:false}}}};
                if file {backend.register_temporary_file_location(key.location.clone(),directory.path(),pages+2,8+component*8,
                    crate::global_param::FileDurability::SyncData).unwrap();}
                else {backend.register_location(key.location.clone(),pages+2,8+component*8).unwrap();}
                groups.push((1..=pages as u64+1).map(|page_id|(PageIdentity {parameter:"general-resource".into(),revision:"revision".into(),
                    schema:"registered-fields".into(),component:format!("field-{component}").into(),page_id},key.clone())).collect::<Vec<_>>());
            }
            if aligned {backend.bind_aligned_group(&groups.iter().map(|group|group[0].1.location.clone()).collect::<Vec<_>>()).unwrap();}
            let store=Arc::new(ReplicaStore::new(backend.clone()));let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,32,quota,store.clone()).unwrap());
            let fixture=Self {refs,store,backend,groups,_directory:directory};fixture.seed(10).await;fixture
        }
        async fn seed(&self,value:u8) {
            let requests=self.groups.iter().enumerate().map(|(index,group)|(group[0].1.location.clone(),8+index*8,group.len()-1)).collect::<Vec<_>>();
            let allocations=if self.backend.aligned_group_locations(&requests[0].0).unwrap().is_empty() {
                self.backend.allocate_group(&requests).unwrap()
            } else {self.backend.allocate_aligned_group(&requests).unwrap()};let mut rows=Vec::new();
            for (component,allocations) in allocations.into_iter().enumerate() {
                for (index,allocation) in allocations.into_iter().enumerate() {
                    assert!(matches!(self.backend.write_replica(&allocation,&vec![value+component as u8;8+component*8]),Completion::Complete));
                    let (page,key)=&self.groups[component][index];rows.push((page.clone(),key.clone(),allocation));
                }
            }
            drop(self.store.adopt_completed(&rows,||{}).await.unwrap());
        }
        fn scope(&self,id:u64)->Arc<RequestScope> {
            let owner=OwnerToken {epoch:1,id};let closed=Arc::new(AtomicBool::new(false));
            self.refs.bind_owner(owner,closed.clone()).unwrap();
            Arc::new(RequestScope::new(owner,1,closed))
        }
        fn release(&self,scope:&Arc<RequestScope>) {scope.cancel();self.refs.release_request(scope.owner(),scope.request()).unwrap();}
    }
    #[test]
    fn singleton_prefix_shares_original_pins_and_keeps_escaped_read_quota() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for aligned in [false,true] {
                let f=Fixture::with_registered_pages(file,1,4,2,aligned).await;
                let a=f.scope(1);let b=f.scope(2);let c=f.scope(3);
                let templates=vec![f.groups[0][0].clone()];
                let first=f.refs.prepare_aligned_prefix_compact(&a,&templates,&[1,2,3],3).unwrap().unwrap();
                assert_eq!(first.len(),2,"missing source stops the prefix");
                let generation=first.groups[0].rows[0].lease.allocation().generation;
                assert_eq!(f.refs.install_aligned_prefix(&a,&first).unwrap(),2);
                let second=f.refs.prepare_aligned_prefix(&b,&f.groups).unwrap().unwrap();
                assert!(Arc::ptr_eq(&first.groups[0],&second.groups[0]));
                assert_eq!(f.refs.install_aligned_prefix(&b,&second).unwrap(),2);
                assert_eq!(f.refs.held_references(),4);
                assert_eq!(f.store.snapshot(&templates[0].0).unwrap()[0].readers,1);
                let third=f.refs.prepare_aligned_prefix_compact(&c,&templates,&[1,2],2).unwrap().unwrap();
                assert!(matches!(f.refs.install_aligned_prefix(&c,&third),Err(DataFlowError::DeviceCapacity(_))));
                let item=&f.groups[0][0];let escaped=f.refs.borrow_batch(&a,std::slice::from_ref(item)).unwrap();
                assert_eq!(f.refs.release_batch(&a,std::slice::from_ref(item)).unwrap(),1);
                assert!(f.refs.borrow_batch(&a,std::slice::from_ref(item)).is_err());
                f.release(&a);assert_eq!(f.refs.held_references(),3);
                assert_eq!(escaped[0].read().unwrap(),vec![10;8]);
                assert!(f.store.evict(&item.0,&item.1).await.is_err());
                // A different request-scope object cannot reuse the existing inventory.
                let impostor=Arc::new(RequestScope::new(b.owner(),b.request(),Arc::new(AtomicBool::new(false))));
                assert!(matches!(f.refs.install_aligned_prefix(&impostor,&third),Err(DataFlowError::Stale(_))));
                let invalid_owner=Arc::new(RequestScope::new(OwnerToken {epoch:2,id:1},1,Arc::new(AtomicBool::new(false))));
                assert!(matches!(f.refs.install_aligned_prefix(&invalid_owner,&third),Err(DataFlowError::Stale(_))));
                drop(escaped);assert_eq!(f.refs.held_references(),2);
                f.refs.install_aligned_prefix(&c,&third).unwrap();assert_eq!(f.refs.held_references(),4);
                f.release(&b);f.release(&c);drop((first,second,third));assert_eq!(f.refs.held_references(),0);
                for row in f.groups[0].iter().take(2) {f.store.evict(&row.0,&row.1).await.unwrap();}
                f.seed(20).await;let d=f.scope(4);
                let next=f.refs.prepare_aligned_prefix(&d,&f.groups).unwrap().unwrap();
                assert!(next.groups[0].rows[0].lease.allocation().generation>generation);
                f.refs.install_aligned_prefix(&d,&next).unwrap();
                assert_eq!(f.refs.borrow_batch(&d,std::slice::from_ref(item)).unwrap()[0].read().unwrap(),vec![20;8]);
                d.cancel();assert!(matches!(f.refs.prepare_aligned_prefix(&d,&f.groups),Err(DataFlowError::Cancelled)));
                f.release(&d);drop(next);assert_eq!(f.refs.held_references(),0);
            }}
        });
    }
    #[test]
    fn singleton_prefix_revalidates_quarantined_cached_and_uncached_sources() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for aligned in [false,true] {
                let f=Fixture::with_registered_pages(file,1,8,2,aligned).await;let scope=f.scope(1);
                let templates=vec![f.groups[0][0].clone()];
                let first=f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[1],1).unwrap().unwrap();
                let allocation=first.groups[0].rows[0].lease.allocation().clone();
                // Inject only a content-phase transition; there is no unfenced IO.
                allocation.content().set_phase(crate::core::memory::ReplicaPhase::Quarantined);
                let cached=f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[1,2],2).unwrap().unwrap();
                assert_eq!(cached.len(),0,"cached Ready guards must be revalidated");
                drop((cached,first));
                let uncached=f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[1,2],2).unwrap().unwrap();
                assert_eq!(uncached.len(),0,"fresh acquisition rejects quarantine");
                allocation.content().set_phase(crate::core::memory::ReplicaPhase::Ready);
                let available=f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[1,2,3],3).unwrap().unwrap();
                assert_eq!(available.len(),2);
                assert_eq!(f.refs.held_references(),0,"preparing does not charge a request inventory");
                f.release(&scope);drop((uncached,available));
            }}
        });
    }
    #[test]
    fn nonaligned_multiple_components_and_registered_subsets_still_fall_back() {
        omni_native_runtime::task::block_on(async {
            for aligned in [false,true] {
                let f=Fixture::with_registered_pages(false,2,8,2,aligned).await;let scope=f.scope(1);
                let templates=f.groups.iter().map(|rows|rows[0].clone()).collect::<Vec<_>>();
                if aligned {
                    assert!(f.refs.prepare_aligned_prefix_compact(&scope,&templates[..1],&[1],1).unwrap().is_none());
                    assert!(f.refs.prepare_aligned_prefix(&scope,&f.groups[..1]).unwrap().is_none());
                } else {
                    assert!(f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[1,2],2).unwrap().is_none());
                    assert!(f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().is_none());
                }
                assert_eq!(f.refs.held_references(),0);f.release(&scope);
            }
        });
    }
    #[test]
    fn compact_prefix_uses_original_group_pins_and_partial_release_quota() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for width in [2,3] {
                let f=Fixture::new(file,width,8).await;let scope=f.scope(1);
                let templates=f.groups.iter().map(|group|group[0].clone()).collect::<Vec<_>>();
                let prefix=f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[2,1,3],3).unwrap().unwrap();
                assert_eq!(prefix.len(),2);f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
                assert_eq!(f.refs.held_references(),2);
                let old=f.refs.prepare_aligned_prefix_len(&scope,&f.groups,2).unwrap().unwrap();
                assert!(Arc::ptr_eq(&prefix.groups[0],&old.groups[1]));
                let owner=f.refs.owner(scope.owner()).unwrap();let item=&f.groups[0][1];
                let readers=f.refs.project_group_reads(&owner,&scope,std::iter::once((&item.0,&item.1))).unwrap().unwrap();
                f.refs.release_batch(&scope,std::slice::from_ref(item)).unwrap();
                assert!(f.refs.project_group_reads(&owner,&scope,std::iter::once((&item.0,&item.1))).unwrap().is_none());
                assert_eq!(readers[0].read().unwrap(),vec![10;8]);
                f.release(&scope);assert_eq!(f.refs.held_references(),1,"escaped last borrower owns the original charge");
                drop(readers);assert_eq!(f.refs.held_references(),0);
                assert!(matches!(f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[1],1),Err(DataFlowError::Cancelled)));
                assert!(f.refs.prepare_aligned_prefix_compact(&scope,&templates[..1],&[1],1).unwrap().is_none());
                drop((prefix,old));f.store.evict(&item.0,&item.1).await.unwrap();
            }}
        })
    }
    #[test]
    fn group_only_holders_fail_growth_without_waiting_and_released_layouts_hold_no_locations() {
        omni_native_runtime::task::block_on(async {
            let f=Fixture::new(false,2,2).await;let scope=f.scope(1);
            let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
            f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
            let removed=[f.groups[0][0].clone()];
            f.refs.release_batch(&scope,&removed).unwrap();
            assert!(matches!(f.refs.acquire_batch(&scope,&removed),Err(DataFlowError::Exhausted(_))));
            let all=f.groups.iter().flat_map(|group|group.iter().take(2).cloned()).collect::<Vec<_>>();
            f.refs.release_batch(&scope,&all).unwrap();
            let owner=f.refs.owner(scope.owner()).unwrap();
            assert_eq!(owner.lock().requests[&scope.request()].group_locations().count(),0);
            let empty=GroupPrefix::new(prefix.layout.clone(),Vec::new());
            assert_eq!(f.refs.install_aligned_prefix(&scope,&empty).unwrap(),0);
            assert_eq!(owner.lock().requests[&scope.request()].group_locations().count(),0);
            f.release(&scope);assert_eq!(f.refs.held_references(),0);
        })
    }
    #[test]
    fn group_projection_preserves_order_repeated_views_and_rejects_missing_or_cancelled_members() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for width in [2,3] {
                let f=Fixture::new(file,width,8).await;let scope=f.scope(1);
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
                f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
                let owner=f.refs.owner(scope.owner()).unwrap();
                let items=vec![f.groups[1][1].clone(),f.groups[0][0].clone(),f.groups[1][1].clone()];
                let projected=f.refs.project_group_reads(&owner,&scope,items.iter().map(|(page,key)|(page,key))).unwrap().unwrap();
                let original=f.refs.project_group_reads_with_temporary_addresses(&owner,&scope,items.iter().map(|(page,key)|(page,key))).unwrap().unwrap();
                for (old,new) in original.iter().zip(&projected) {assert!(Arc::ptr_eq(&old.lease,&new.lease));}
                drop(original);
                assert_eq!(projected.iter().map(|row|row.read().unwrap()).collect::<Vec<_>>(),
                    vec![vec![11;16],vec![10;8],vec![11;16]]);
                assert!(Arc::ptr_eq(&projected[0].lease,&projected[2].lease));
                assert_eq!(f.refs.held_references(),2);
                // A borrowed key carries the same full layout/content contract.
                // No borrowed view may substitute a different target or schema.
                let mut wrong=items[0].clone();wrong.1.layout.push_str("-different");
                assert!(f.refs.project_group_reads(&owner,&scope,std::iter::once((&wrong.0,&wrong.1))).unwrap().is_none());
                wrong=items[0].clone();wrong.0.schema="different-schema".into();
                assert!(f.refs.project_group_reads(&owner,&scope,std::iter::once((&wrong.0,&wrong.1))).unwrap().is_none());
                f.refs.release_batch(&scope,&items[1..2]).unwrap();
                assert!(f.refs.project_group_reads(&owner,&scope,items.iter().map(|(page,key)|(page,key))).unwrap().is_none());
                assert_eq!(projected[1].read().unwrap(),vec![10;8]);
                f.release(&scope);
                assert!(f.refs.project_group_reads(&owner,&scope,items.iter().map(|(page,key)|(page,key))).is_err());
                assert!(f.store.evict(&items[0].0,&items[0].1).await.is_err());
                drop((prefix,projected));
                f.store.evict(&items[0].0,&items[0].1).await.unwrap();
            }}
        })
    }
    #[test]
    #[ignore="explicit owned-versus-borrowed allocation input projection cost benchmark"]
    fn borrowed_allocation_projection_local_cost() {
        omni_native_runtime::task::block_on(async {
            for (width,pages) in [(2,128),(8,256),(27,960)] {
                let f=Fixture::with_pages(false,width,pages+1,pages).await;let scope=f.scope(1);
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
                f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
                let owner=f.refs.owner(scope.owner()).unwrap();
                for round in 0..6 {
                    for borrowed in if round%2==0 {[false,true]}else{[true,false]} {
                        let start=std::time::Instant::now();
                        for _ in 0..16 {
                            if borrowed {
                                let items=f.groups.iter().flat_map(|group|group.iter().take(pages)
                                    .map(|(page,key)|(page,key))).collect::<Vec<_>>();
                                assert_eq!(std::hint::black_box(f.refs.project_group_reads(&owner,&scope,
                                    items.iter().copied()).unwrap().unwrap()).len(),width*pages);
                            } else {
                                let items=f.groups.iter().flat_map(|group|group.iter().take(pages).cloned()).collect::<Vec<_>>();
                                assert_eq!(std::hint::black_box(f.refs.project_group_reads(&owner,&scope,
                                    items.iter().map(|(page,key)|(page,key))).unwrap().unwrap()).len(),width*pages);
                            }
                        }
                        eprintln!("allocation_projection width={width} pages={pages} round={round} borrowed={borrowed} elapsed_ms={:.6}",
                            start.elapsed().as_secs_f64()*1000./16.);
                    }
                }
                f.release(&scope);drop(prefix);assert_eq!(f.refs.held_references(),0);
            }
        })
    }
    #[test]
    #[ignore="explicit real projection CPU work versus native readiness latency benchmark"]
    fn allocation_projection_readiness_local_cost() {
        omni_native_runtime::task::block_on(async {
            let f=Fixture::with_pages(false,27,2048,960).await;let scope=f.scope(1);
            let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
            f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
            let groups=Arc::new(f.groups.clone());
            for round in 0..12 {
                for native in if round%2==0 {[false,true]}else{[true,false]} {
                    let (entered,started)=std::sync::mpsc::channel();let mut pending=Vec::new();
                    for _ in 0..2 {
                        let refs=f.refs.clone();let scope=scope.clone();let groups=groups.clone();let entered=entered.clone();
                        let work=async move {
                            let owner=refs.owner(scope.owner()).unwrap();
                            let items=groups.iter().flat_map(|group|group.iter().take(960)
                                .map(|(page,key)|(page,key))).collect::<Vec<_>>();
                            entered.send(()).unwrap();
                            assert_eq!(std::hint::black_box(refs.project_group_reads(&owner,&scope,
                                items.iter().copied()).unwrap().unwrap()).len(),27*960);
                        };
                        pending.push(if native {omni_native_runtime::task::submit_owned(work).unwrap()}
                            else {omni_native_runtime::io::submit(work).unwrap()});
                    }
                    // This explicit local harness runs on the test's caller
                    // thread, never an IO or continuation worker.
                    for _ in 0..2 {started.recv_timeout(std::time::Duration::from_secs(5)).unwrap();}
                    let start=std::time::Instant::now();
                    let delay=omni_native_runtime::io::submit(async move {start.elapsed()}).unwrap().await.unwrap();
                    for pending in pending {pending.await.unwrap();}
                    eprintln!("allocation_readiness round={round} native={native} delay_ms={:.6}",delay.as_secs_f64()*1000.);
                }
            }
            f.release(&scope);drop(prefix);assert_eq!(f.refs.held_references(),0);
        })
    }
    #[test]
    #[ignore="explicit existing-group projection cost benchmark"]
    fn group_projection_local_cost() {
        omni_native_runtime::task::block_on(async {
            let f=Fixture::with_pages(false,27,2048,960).await;let scope=f.scope(1);
            let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
            f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
            let items=f.groups.iter().flat_map(|group|group.iter().take(960).cloned()).collect::<Vec<_>>();
            let owner=f.refs.owner(scope.owner()).unwrap();
            for round in 0..6 {
                for projected in if round%2==0 {[false,true]}else{[true,false]} {
                    let start=std::time::Instant::now();
                    for _ in 0..8 {
                        if projected {assert_eq!(std::hint::black_box(f.refs.project_group_reads(&owner,&scope,items.iter().map(|(page,key)|(page,key))).unwrap().unwrap()).len(),items.len());}
                        else {let prepared=f.refs.prepare_reads_from(&owner,&scope,&items,None,None).unwrap();
                            assert_eq!(prepared.entries.len(),items.len());std::hint::black_box(prepared.into_install());}
                    }
                    eprintln!("group_projection round={round} projected={projected} rows={} elapsed_ms={:.3}",items.len(),start.elapsed().as_secs_f64()*1000./8.);
                }
            }
            f.release(&scope);drop(prefix);assert_eq!(f.refs.held_references(),0);
        })
    }
    #[test]
    fn aligned_prefix_reuses_physical_guards_budgets_groups_and_preserves_partial_release() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for width in [2,3] {
                let f=Fixture::new(file,width,4).await;let a=f.scope(1);let b=f.scope(2);let c=f.scope(3);
                let first=f.refs.prepare_aligned_prefix(&a,&f.groups).unwrap().unwrap();assert_eq!(first.len(),2);
                let generation=first.groups[0].rows[0].lease.allocation().generation;
                assert_eq!(f.refs.install_aligned_prefix(&a,&first).unwrap(),2);
                let second=f.refs.prepare_aligned_prefix(&b,&f.groups).unwrap().unwrap();
                assert!(Arc::ptr_eq(&first.groups[0],&second.groups[0]));
                f.refs.install_aligned_prefix(&b,&second).unwrap();assert_eq!(f.refs.held_references(),4);
                for group in &f.groups {assert_eq!(f.store.snapshot(&group[0].0).unwrap()[0].readers,1);}
                let third=f.refs.prepare_aligned_prefix(&c,&f.groups).unwrap().unwrap();
                assert!(matches!(f.refs.install_aligned_prefix(&c,&third),Err(DataFlowError::DeviceCapacity(_))));
                assert_eq!(f.refs.held_references(),4);
                let removed=vec![f.groups[0][0].clone()];assert_eq!(f.refs.release_batch(&a,&removed).unwrap(),1);
                assert!(f.refs.borrow_batch(&a,&removed).is_err());
                let retained=f.refs.borrow_batch(&a,&[f.groups[1][0].clone()]).unwrap();assert_eq!(retained[0].read().unwrap(),vec![11;16]);
                // Cancellation does not release another request's offsets.
                f.release(&a);assert_eq!(f.refs.held_references(),3);
                assert_eq!(f.refs.borrow_batch(&b,&removed).unwrap()[0].read().unwrap(),vec![10;8]);
                drop(retained);
                f.refs.install_aligned_prefix(&c,&third).unwrap();assert_eq!(f.refs.held_references(),4);
                f.release(&b);f.release(&c);drop((first,second,third));assert_eq!(f.refs.held_references(),0);
                for column in 0..2 {f.store.evict(&f.groups[0][column].0,&f.groups[0][column].1).await.unwrap();}
                f.seed(20).await;let d=f.scope(4);let next=f.refs.prepare_aligned_prefix(&d,&f.groups).unwrap().unwrap();
                assert!(next.groups[0].rows[0].lease.allocation().generation>generation);
                f.refs.install_aligned_prefix(&d,&next).unwrap();
                assert_eq!(f.refs.borrow_batch(&d,&removed).unwrap()[0].read().unwrap(),vec![20;8]);
                f.release(&d);drop(next);
            }}
        })
    }
    #[test]
    fn borrowed_group_keeps_quota_until_last_io_view_drops() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for width in [2,3] {
                let f=Fixture::new(file,width,2).await;let a=f.scope(1);let b=f.scope(2);
                let prefix=f.refs.prepare_aligned_prefix(&a,&f.groups).unwrap().unwrap();
                f.refs.install_aligned_prefix(&a,&prefix).unwrap();drop(prefix);
                let borrowed=f.refs.borrow_batch(&a,&[f.groups[0][0].clone()]).unwrap();
                let last=borrowed[0].clone();f.release(&a);drop(borrowed);
                assert_eq!(f.refs.held_references(),1,"cancel cannot return escaped IO quota");
                assert!(f.store.evict(&f.groups[0][0].0,&f.groups[0][0].1).await.is_err());
                let next=f.refs.prepare_aligned_prefix(&b,&f.groups).unwrap().unwrap();
                assert!(matches!(f.refs.install_aligned_prefix(&b,&next),Err(DataFlowError::DeviceCapacity(_))));
                assert_eq!(last.read().unwrap(),vec![10;8]);drop(last);
                assert_eq!(f.refs.held_references(),0);
                f.refs.install_aligned_prefix(&b,&next).unwrap();
                assert_eq!(f.refs.held_references(),2);f.release(&b);drop(next);
                assert_eq!(f.refs.held_references(),0);
            }}
        })
    }
    #[test]
    fn repeated_pages_share_one_charge_and_heterogeneous_columns_fall_back() {
        omni_native_runtime::task::block_on(async {
            let mut f=Fixture::new(false,2,2).await;let scope=f.scope(1);
            assert!(f.refs.prepare_aligned_prefix_len(&scope,&f.groups,99).is_err());
            let original=f.groups.clone();
            f.groups[1][1].0.component="different-field".into();
            assert!(f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().is_none());
            f.groups=original;
            for group in &mut f.groups {group[1]=group[0].clone();group.truncate(2);}
            let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
            assert_eq!(f.refs.install_aligned_prefix(&scope,&prefix).unwrap(),2);
            assert_eq!(f.refs.held_references(),1,"repeated columns are one inventory record");
            f.release(&scope);drop(prefix);assert_eq!(f.refs.held_references(),0);
        })
    }
    #[test]
    fn prefix_reinstall_reactivates_members_and_failed_overlap_is_atomic() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for previous in [false,true] {
                let f=Fixture::with_pages(file,2,2,3).await;let scope=f.scope(1);
                let templates=f.groups.iter().map(|rows|rows[0].clone()).collect::<Vec<_>>();
                let prefix=f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[1,2,1],3).unwrap().unwrap();
                let install=|prefix:&GroupPrefix|if previous {f.refs.install_aligned_prefix_previous(&scope,prefix)}else{f.refs.install_aligned_prefix(&scope,prefix)};
                assert_eq!(install(&prefix).unwrap(),3);assert_eq!(f.refs.held_references(),2);
                assert_eq!(install(&prefix).unwrap(),3);assert_eq!(f.refs.held_references(),2);
                let removed=vec![f.groups[0][1].clone()];
                assert_eq!(f.refs.release_batch(&scope,&removed).unwrap(),1);
                assert!(f.refs.borrow_batch(&scope,&removed).is_err());
                let overlap=f.refs.prepare_aligned_prefix_compact(&scope,&templates,&[2,3,2],3).unwrap().unwrap();
                assert!(matches!(install(&overlap),Err(DataFlowError::Exhausted(_))));
                assert_eq!(f.refs.held_references(),2);
                assert!(f.refs.borrow_batch(&scope,&removed).is_err(),"failed growth must not reactivate an existing member");
                assert!(f.refs.borrow_batch(&scope,&[f.groups[0][2].clone()]).is_err(),"failed growth must not install a new group");
                assert_eq!(install(&prefix).unwrap(),3);assert_eq!(f.refs.held_references(),2);
                assert_eq!(f.refs.borrow_batch(&scope,&removed).unwrap()[0].read().unwrap(),vec![10;8]);
                f.release(&scope);drop((prefix,overlap));assert_eq!(f.refs.held_references(),0);
            }}
        });
    }
    #[test]
    fn unique_selection_preserves_prefix_quota_reinstall_and_snapshot_fences() {
        use crate::global_param::read_pages::UniquePageIds;
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for width in [1,2] {
                let f=Fixture::with_registered_pages(file,width,2,3,width!=1).await;let scope=f.scope(1);
                let templates=f.groups.iter().map(|rows|rows[0].clone()).collect::<Vec<_>>();
                let ids=UniquePageIds::checked(vec![2,1]).unwrap();
                let prefix=f.refs.prepare_aligned_prefix_unique(&scope,&templates,&ids,2).unwrap().unwrap();
                assert!(matches!(prefix.unique,InstallationColumns::All));
                assert_eq!(prefix.groups.iter().map(|group|group.page_id).collect::<Vec<_>>(),vec![2,1]);
                let early_ids=UniquePageIds::checked(vec![1,4,2]).unwrap();
                let early=f.refs.prepare_aligned_prefix_unique(&scope,&templates,&early_ids,3).unwrap().unwrap();assert_eq!(early.len(),1);
                assert!(f.refs.prepare_aligned_prefix_unique(&scope,&templates,&ids,3).is_err());
                assert_eq!(f.refs.install_aligned_prefix(&scope,&prefix).unwrap(),2);
                f.refs.install_aligned_prefix(&scope,&prefix).unwrap();assert_eq!(f.refs.held_references(),2);
                let removed=vec![f.groups[0][1].clone()];f.refs.release_batch(&scope,&removed).unwrap();
                let overlap_ids=UniquePageIds::checked(vec![2,3]).unwrap();
                let overlap=f.refs.prepare_aligned_prefix_unique(&scope,&templates,&overlap_ids,2).unwrap().unwrap();
                // Singleton release removes a whole charged group; aligned
                // release leaves the other member and its charge alive.
                if width==2 {
                    assert!(matches!(f.refs.install_aligned_prefix(&scope,&overlap),Err(DataFlowError::Exhausted(_))));
                    assert!(f.refs.borrow_batch(&scope,&removed).is_err());
                }
                f.refs.install_aligned_prefix(&scope,&prefix).unwrap();assert_eq!(f.refs.held_references(),2);
                assert_eq!(f.refs.borrow_batch(&scope,&removed).unwrap()[0].read().unwrap(),vec![10;8]);
                let owner=f.refs.owner(scope.owner()).unwrap();
                let snapshot=owner.lock().requests[&scope.request()].group_snapshot().unwrap();
                let all=f.groups.iter().flat_map(|rows|rows.iter().take(2).cloned()).collect::<Vec<_>>();
                f.refs.release_batch(&scope,&all).unwrap();assert_eq!(f.refs.held_references(),2);
                assert!(matches!(f.refs.install_aligned_prefix(&scope,&prefix),Err(DataFlowError::DeviceCapacity(_))));
                drop(snapshot);assert_eq!(f.refs.held_references(),0);
                f.refs.install_aligned_prefix(&scope,&prefix).unwrap();assert_eq!(f.refs.held_references(),2);
                scope.cancel();assert!(f.refs.prepare_aligned_prefix_unique(&scope,&templates,&ids,2).is_err());
                f.refs.release_request(scope.owner(),scope.request()).unwrap();drop((prefix,early,overlap));assert_eq!(f.refs.held_references(),0);
            }}
        });
    }
    #[test]
    #[ignore="explicit checked unique selection production prepare/install ABBA benchmark"]
    fn unique_selection_prepare_install_local_cost() {
        use crate::global_param::read_pages::UniquePageIds;
        use std::{sync::Barrier,time::Instant,hint::black_box};
        let pages=1024;
        for concurrency in [1,64] {for width in [1,2] {
            let f=omni_native_runtime::task::block_on(Fixture::with_registered_pages(false,width,pages*concurrency,pages,width!=1));
            let first=f.scope(1);let owner=f.refs.owner(first.owner()).unwrap();let parent=owner.lock().parent_closed.clone();
            let templates=f.groups.iter().map(|rows|rows[0].clone()).collect::<Vec<_>>();let ids=(1..=pages as u64).collect::<Vec<_>>();
            let retained=f.refs.prepare_aligned_prefix_compact(&first,&templates,&ids,pages).unwrap().unwrap();
            for early_miss in [false,true] {
                let mut selected_ids=ids.clone();if early_miss {selected_ids[1]=pages as u64+1;}
                let expected=if early_miss {1}else{pages};
                for round in 0..8 {for reuse in if round%2==0 {[false,true]}else{[true,false]} {
                    let start=2+(round*2+usize::from(reuse))*concurrency;
                    let scopes=(0..concurrency).map(|index|Arc::new(RequestScope::new(first.owner(),(start+index) as u64,parent.clone()))).collect::<Vec<_>>();
                    let barrier=Barrier::new(concurrency);
                    let values=std::thread::scope(|threads| {
                        scopes.iter().map(|scope| {let (barrier,f,templates)=(&barrier,&f,&templates);let ids=selected_ids.clone();threads.spawn(move|| {
                            barrier.wait();let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            // Both arms pay the original ingress uniqueness
                            // validation. Only the candidate reuses its proof.
                            let ids=UniquePageIds::checked(ids).unwrap();
                            let validated=at.elapsed();let validation_cpu=crate::util::thread_cpu_ns()-cpu;
                            let prefix=if reuse {f.refs.prepare_aligned_prefix_unique(scope,templates,&ids,pages)}
                                else {f.refs.prepare_aligned_prefix_compact(scope,templates,ids.as_slice(),pages)}.unwrap().unwrap();
                            let prepared=at.elapsed();let prepare_cpu=crate::util::thread_cpu_ns()-cpu;
                            let count=f.refs.install_aligned_prefix(scope,&prefix).unwrap();
                            let elapsed=at.elapsed();let total_cpu=crate::util::thread_cpu_ns()-cpu;
                            let value=(elapsed.as_secs_f64()*1000.,total_cpu as f64/1e6,
                                validated.as_secs_f64()*1000.,validation_cpu as f64/1e6,
                                (prepared-validated).as_secs_f64()*1000.,(prepare_cpu-validation_cpu) as f64/1e6,
                                (elapsed-prepared).as_secs_f64()*1000.,(total_cpu-prepare_cpu) as f64/1e6);
                            assert_eq!(black_box(count),expected);(value,prefix)
                        })}).collect::<Vec<_>>().into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>()
                    });
                    assert_eq!(f.refs.held_references(),expected*concurrency);
                    eprintln!("unique_selection storage=Host pages={pages} width={width} concurrency={concurrency} early_miss={early_miss} round={round} reuse={reuse} validation_prepare_install_wall_ms={:.6} cpu_ms={:.6} max_wall_ms={:.6} validation_wall_ms={:.6} validation_cpu_ms={:.6} prepare_wall_ms={:.6} prepare_cpu_ms={:.6} install_wall_ms={:.6} install_cpu_ms={:.6}",
                        values.iter().map(|v|v.0.0).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.0.1).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.0.0).fold(0.,f64::max),
                        values.iter().map(|v|v.0.2).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.0.3).sum::<f64>()/concurrency as f64,
                        values.iter().map(|v|v.0.4).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.0.5).sum::<f64>()/concurrency as f64,
                        values.iter().map(|v|v.0.6).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.0.7).sum::<f64>()/concurrency as f64);
                    for scope in &scopes {f.release(scope);}drop(values);assert_eq!(f.refs.held_references(),0);
                }}
            }
            drop(retained);
            f.release(&first);
        }}
    }
    #[test]
    #[ignore="explicit production prefix installation local ABBA benchmark"]
    fn aligned_prefix_install_local_cost() {
        use std::{sync::Barrier,time::Instant,hint::black_box};
        let pages=1024;
        for concurrency in [1,64] {for width in [1,2,27] {
            let f=omni_native_runtime::task::block_on(Fixture::with_registered_pages(false,width,pages*concurrency,pages,width!=1));
            let first=f.scope(1);let owner=f.refs.owner(first.owner()).unwrap();let parent=owner.lock().parent_closed.clone();
            let prefix=f.refs.prepare_aligned_prefix(&first,&f.groups).unwrap().unwrap();assert_eq!(prefix.len(),pages);
            // Physical acquisition is shared and outside timing. Include the
            // candidate's added unique-index construction before installation;
            // the previous representation did not construct that index.
            for round in 0..8 {for previous in if round%2==0 {[true,false]}else{[false,true]} {
                let start=2+(round*2+usize::from(previous))*concurrency;
                let scopes=(0..concurrency).map(|index|Arc::new(RequestScope::new(first.owner(),(start+index) as u64,parent.clone()))).collect::<Vec<_>>();
                let barrier=Barrier::new(concurrency);
                let values=std::thread::scope(|threads| {
                    scopes.iter().map(|scope| {let (barrier,f)=(&barrier,&f);let layout=prefix.layout.clone();let groups=prefix.groups.clone();threads.spawn(move|| {
                        barrier.wait();let at=Instant::now();let cpu=crate::util::thread_cpu_ns();
                        let prefix=if previous {GroupPrefix {layout,groups,unique:InstallationColumns::All}}else{GroupPrefix::new(layout,groups)};
                        let built=at.elapsed();
                        let count=if previous {f.refs.install_aligned_prefix_previous(scope,&prefix)}else{f.refs.install_aligned_prefix(scope,&prefix)}.unwrap();
                        let elapsed=at.elapsed();
                        let value=(elapsed.as_secs_f64()*1000.,(crate::util::thread_cpu_ns()-cpu) as f64/1e6,built.as_secs_f64()*1000.,(elapsed-built).as_secs_f64()*1000.);
                        assert_eq!(black_box(count),pages);value
                    })}).collect::<Vec<_>>().into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>()
                });
                assert_eq!(f.refs.held_references(),pages*concurrency);
                eprintln!("prefix_install storage=Host pages={pages} width={width} concurrency={concurrency} round={round} previous={previous} build_and_install_wall_ms={:.6} cpu_ms={:.6} max_wall_ms={:.6} build_wall_ms={:.6} install_wall_ms={:.6}",
                    values.iter().map(|v|v.0).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.1).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.0).fold(0.,f64::max),
                    values.iter().map(|v|v.2).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.3).sum::<f64>()/concurrency as f64);
                for scope in &scopes {f.release(scope);}assert_eq!(f.refs.held_references(),0);
            }}
            f.release(&first);drop(prefix);assert_eq!(f.refs.held_references(),0);
        }}
    }
    #[test]
    fn mismatched_token_columns_do_not_claim_the_aligned_group_contract() {
        omni_native_runtime::task::block_on(async {
            let mut f=Fixture::new(false,2,16).await;let scope=f.scope(1);
            f.groups[1].swap(0,1);
            assert!(f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().is_none());
            assert_eq!(f.refs.held_references(),0);f.release(&scope);
        })
    }
    fn source_plan(f:&Fixture,pages:usize)->crate::global_param::allocation_group::AllocationGroup {
        use crate::global_param::{allocation_group::{AllocationBranch,AllocationGroup},allocation_plan::AllocationPlan};
        AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:f.groups.iter().enumerate().map(|(index,rows)|
            AllocationBranch {branch:index as u64,plan:AllocationPlan {target:rows[0].1.clone(),page_bytes:8+index*8,
                read_pages:rows.iter().take(pages).map(|row|row.0.clone()).collect(),cow_sources:vec![rows[0].clone()],scratch_pages:0, cow_copy_bytes: Vec::new()}}).collect()}
    }
    fn compact_source_plan(f:&Fixture,ids:Arc<[u64]>)->crate::global_param::allocation_group::AllocationGroup {
        let mut plan=source_plan(f,0);plan.aligned=true;
        for (branch,rows) in plan.branches.iter_mut().zip(&f.groups) {
            branch.plan.read_pages=crate::global_param::allocation_plan::ReadPages::uniform(rows[0].0.clone(),ids.clone());
            branch.plan.cow_sources.clear();branch.plan.scratch_pages=0;
        }
        plan
    }
    #[test]
    fn uniform_plan_stays_compact_through_real_projection_frozen_and_landing() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for warm in [false,true] {
                let f=Fixture::new(file,2,16).await;let scope=f.scope(1);let owner=f.refs.owner(scope.owner()).unwrap();
                let prefix=if warm {let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
                    f.refs.install_aligned_prefix(&scope,&prefix).unwrap();Some(prefix)}else{None};
                let ids:Arc<[u64]>=vec![2,1,2].into();let compact=compact_source_plan(&f,ids.clone());
                let projection=f.refs.project_group_plan_read_refs(&owner,&scope,&compact).unwrap();
                assert_eq!(projection.is_some(),warm);
                if let Some(rows)=&projection {assert_eq!(rows.len(),6);
                    for (index,row) in rows.iter().enumerate() {assert_eq!(row.lease().identity(),&f.groups[index/3][(ids[index%3]-1) as usize].0);}}
                drop(projection);
                let selection:crate::global_param::session_allocation::AllocationSubmission=compact.into();let (metadata,_)=selection.parts();
                let prepared=f.refs.prepare_allocation_group_from_resources(&scope,91,selection).await.unwrap();
                assert!(metadata.branches.iter().all(|branch|!branch.plan.read_pages.is_materialized()));
                assert_eq!(prepared.branches().unwrap()[0].1.assignment().unwrap().read_slots.len(),3);
                let frozen=prepared.retain_read_ranges(&[super::super::allocation::RankSelection {
                    participant:super::super::allocation::RankComponent {rank:0,component:0},branch:0,indices:vec![2,0,1]}]).unwrap();
                for (row,index) in frozen.rows().zip([2,0,1]) {assert_eq!(row.immutable_identity,Some(&f.groups[0][(ids[index]-1) as usize].0));
                    assert_eq!(row.canonical_position,Some(index));}
                let mut landing=prepared.prepare_mixed_landing_targets(&scope,[(0,2,true),(0,1,true)].into_iter()).unwrap();
                assert_eq!(landing.reused_identity(0),Some(&f.groups[0][1].0));assert_eq!(landing.reused_identity(1),Some(&f.groups[0][0].0));
                let mut io=frozen.retain(&[0]).unwrap();io.arm().unwrap();landing.arm().unwrap();
                assert!(metadata.branches.iter().all(|branch|!branch.plan.read_pages.is_materialized()),"projection, frozen and landing must use original physical lease identities");
                f.release(&scope);assert!(prepared.branches().is_err());assert!(frozen.retain(&[0]).is_err());
                assert!(f.store.evict(&f.groups[0][1].0,&f.groups[0][1].1).await.is_err());
                io.fenced();landing.fenced();drop((io,landing,frozen,prepared,prefix));
                assert_eq!(f.refs.held_references(),0);assert!(metadata.branches.iter().all(|branch|!branch.plan.read_pages.is_materialized()));
            }}
        });
    }
    #[test]
    #[ignore="explicit old expanded input matrix versus compact actual canonical read-group projection; no IO/TTFT claim"]
    fn uniform_plan_projection_local_cost() {
        use std::{hint::black_box,sync::Barrier,time::Instant};
        let concurrency=std::env::var("OMNI_ALLOCATION_PROJECTION_CONCURRENCY").map(|value|value.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=8).contains(&concurrency));
        for (width,pages,warm) in [(1,0,false),(1,960,false),(27,960,false),(2,128,true),(27,960,true)] {
            let f=omni_native_runtime::task::block_on(Fixture::with_pages(false,width,(pages.max(1)+8)*concurrency,pages.max(1)));
            // Real distinct requests under the same owner, with shared original
            // physical groups and independent immutable per-request selections.
            let token=OwnerToken {epoch:1,id:1};let closed=Arc::new(AtomicBool::new(false));f.refs.bind_owner(token,closed.clone()).unwrap();
            let scopes=(1..=concurrency).map(|id|Arc::new(RequestScope::new(token,id as u64,closed.clone()))).collect::<Vec<_>>();
            let owner=f.refs.owner(token).unwrap();let mut prefixes=Vec::new();
            if warm {for scope in &scopes {let prefix=f.refs.prepare_aligned_prefix(scope,&f.groups).unwrap().unwrap();
                f.refs.install_aligned_prefix(scope,&prefix).unwrap();prefixes.push(prefix);}}
            let compact=scopes.iter().map(|_|compact_source_plan(&f,(1..=pages as u64).collect::<Vec<_>>().into())).collect::<Vec<_>>();
            let original=compact.iter().map(|plan| {let mut plan=plan.clone();
                for branch in &mut plan.branches {branch.plan.read_pages=branch.plan.read_pages.expand().into();}plan}).collect::<Vec<_>>();
            for round in 0..7 {for use_compact in if round%2==0 {[false,true]}else{[true,false]} {
                let ready=Barrier::new(concurrency);let values=std::thread::scope(|threads| (0..concurrency).map(|index| {
                    let (ready,f,owner,scope,original,compact)=(&ready,&f,&owner,&scopes[index],&original[index],&compact[index]);
                    threads.spawn(move|| {ready.wait();let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
                        let rows=if use_compact {f.refs.project_group_plan_read_refs(owner,scope,compact).unwrap()}
                        else {let items=original.branches.iter().flat_map(|branch|branch.plan.read_pages.as_slice().iter().map(|page|(page,&branch.plan.target))).collect::<Vec<_>>();
                            f.refs.project_group_read_refs(owner,scope,items.iter().copied()).unwrap()};
                        assert_eq!(rows.as_ref().map(Vec::len),warm.then_some(width*pages));black_box(&rows);
                        let cpu_ns=crate::util::thread_cpu_ns()-cpu;let wall_ns=began.elapsed().as_nanos();
                        let drop_cpu=crate::util::thread_cpu_ns();let drop_begin=Instant::now();drop(rows);
                        serde_json::json!({"cpu_ns":cpu_ns,"wall_ns":wall_ns,"drop_cpu_ns":crate::util::thread_cpu_ns()-drop_cpu,"drop_wall_ns":drop_begin.elapsed().as_nanos()})
                    })
                }).collect::<Vec<_>>().into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>());
                assert!(compact.iter().flat_map(|plan|&plan.branches).all(|branch|!branch.plan.read_pages.is_materialized()));
                eprintln!("uniform_plan_projection {}",serde_json::json!({"width":width,"pages":pages,"warm":warm,"round":round,"compact":use_compact,"concurrency":concurrency,"calls":values,
                    "timing_scope":"actual group snapshot + exact source matching + matrix construction on old path; same owner distinct requests; setup excluded; drop separate; owner lock time not independently measured"}));
            }}
            for scope in &scopes {f.release(scope);}drop(prefixes);assert_eq!(f.refs.held_references(),0);
        }
    }
    #[test]
    fn source_locator_inspection_preserves_canonical_results_and_released_member_fallback() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for width in [2,3] {
                let f=Fixture::new(file,width,8).await;let scope=f.scope(1);let mut plan=source_plan(&f,2);
                let inspect=|plan:&crate::global_param::allocation_group::AllocationGroup| {
                    let old=plan.inspect_sources(&f.store);let repeated=f.refs.inspect_allocation_sources_repeated_resolution(scope.owner(),scope.request(),plan);
                    let new=f.refs.inspect_allocation_sources(scope.owner(),scope.request(),plan);
                    assert_eq!(old.as_ref().map(|n|*n).map_err(ToString::to_string),repeated.as_ref().map(|n|*n).map_err(ToString::to_string));
                    assert_eq!(old.as_ref().map(|n|*n).map_err(ToString::to_string),new.as_ref().map(|n|*n).map_err(ToString::to_string));new
                };
                assert_eq!(inspect(&plan).unwrap(),width*2,"no group uses original directory path");
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
                f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
                assert_eq!(inspect(&plan).unwrap(),width*2);
                let owner=f.refs.owner(scope.owner()).unwrap();
                let snapshot=owner.lock().requests[&scope.request()].group_snapshot().unwrap();
                assert!(snapshot.source(&f.groups[0][0].0,&f.groups[0][0].1).is_some());
                f.refs.release_batch(&scope,&f.groups[0][..1]).unwrap();
                let released=owner.lock().requests[&scope.request()].group_snapshot().unwrap();
                assert!(released.source(&f.groups[0][0].0,&f.groups[0][0].1).is_none());
                assert!(!owner.lock().requests[&scope.request()].has_group_source(&f.groups[0][0].0,&f.groups[0][0].1));
                assert_eq!(inspect(&plan).unwrap(),width*2,"released member still gets a fresh canonical peek");
                let mut private_only=plan.clone();
                for branch in &mut private_only.branches {branch.plan.read_pages.expanded_mut().clear();branch.plan.cow_sources.clear();branch.plan.scratch_pages=1;}
                assert_eq!(inspect(&private_only).unwrap(),0,"scratch has no source locator work");
                let mut unrelated=plan.clone();
                for branch in &mut unrelated.branches {branch.plan.read_pages.expanded_mut().clear();branch.plan.cow_sources[0].0.component="unrelated-field".into();}
                assert!(unrelated.branches.iter().all(|branch|branch.plan.cow_sources.iter().all(|(page,key)|
                    !owner.lock().requests[&scope.request()].has_group_source(page,key))));
                assert!(inspect(&unrelated).is_err(),"unrelated fields retain canonical lookup errors");
                plan.branches[0].plan.page_bytes+=1;assert!(inspect(&plan).is_err());plan.branches[0].plan.page_bytes-=1;
                plan.branches[0].plan.read_pages.expanded_mut()[0].schema="wrong-schema".into();assert!(inspect(&plan).is_err());
                plan.branches[0].plan.read_pages.expanded_mut()[0]=f.groups[0][0].0.clone();
                plan.branches[0].plan.target.layout.push_str("-wrong");assert!(inspect(&plan).is_err());
                plan.branches[0].plan.target=f.groups[0][0].1.clone();
                f.release(&scope);assert_eq!(inspect(&plan).unwrap(),width*2,"peek never grants canceled request admission");
                drop((prefix,snapshot,released));assert_eq!(f.refs.held_references(),0);
            }}
        });
    }
    #[test]
    fn prepared_source_members_preserve_layout_order_missing_groups_and_inactive_first_match() {
        use crate::global_param::allocation_group::SourceTemplate;
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {
                let f=Fixture::new(file,3,16).await;let scope=f.scope(1);let owner=f.refs.owner(scope.owner()).unwrap();
                let first=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();f.refs.install_aligned_prefix(&scope,&first).unwrap();
                let mut reversed=f.groups.clone();reversed.reverse();
                let second=f.refs.prepare_aligned_prefix(&scope,&reversed).unwrap().unwrap();f.refs.install_aligned_prefix(&scope,&second).unwrap();
                assert_ne!(first.layout.id,second.layout.id);
                let compare=|snapshot:&GroupSnapshot| {
                    for rows in &f.groups {for (page,key) in rows {
                        let members=snapshot.source_members(SourceTemplate::new(page,key));
                        let old=snapshot.source(page,key);let new=snapshot.source_from_members(&members,page.page_id);
                        assert_eq!(old.is_some(),new.is_some());if let (Some(old),Some(new))=(old,new) {assert!(std::ptr::eq(old,new));}
                    }}
                };
                let initial=owner.lock().requests[&scope.request()].group_snapshot().unwrap();compare(&initial);
                let page=&f.groups[0][0].0;let key=&f.groups[0][0].1;
                {
                    let mut owner=owner.lock();let held=owner.requests.get_mut(&scope.request()).unwrap();
                    let groups=Arc::make_mut(&mut held.read_groups);
                    Arc::make_mut(&mut groups.get_mut(&(first.layout.id,page.page_id)).unwrap().active)[0]=false;
                }
                let inactive=owner.lock().requests[&scope.request()].group_snapshot().unwrap();compare(&inactive);
                let members=inactive.source_members(SourceTemplate::new(page,key));
                assert!(std::ptr::eq(inactive.source_from_members(&members,page.page_id).unwrap(),second.groups[0].rows[2].lease.as_ref()));
                // Metadata oracle for repeated matching indices: the original
                // selector considers only the first match in each layout. An
                // inactive first index must never expose a later same-layout
                // index. No IO is issued through this synthetic template list.
                let mut duplicate_templates=first.layout.templates.clone();duplicate_templates[1]=duplicate_templates[0].clone();
                let mut duplicate_components=HashMap::new();duplicate_components.insert(page.component.clone(),vec![0,1]);
                let duplicate=Arc::new(ReadLayout {id:first.layout.id,templates:duplicate_templates,components:duplicate_components,active:first.layout.active.clone()});
                let duplicate=GroupSnapshot {layouts:vec![duplicate,second.layout.clone()],groups:inactive.groups.clone()};
                let duplicate_members=duplicate.source_members(SourceTemplate::new(page,key));
                assert_eq!(duplicate_members.0,vec![(first.layout.id,0),(second.layout.id,2)]);
                assert!(std::ptr::eq(duplicate.source(page,key).unwrap(),duplicate.source_from_members(&duplicate_members,page.page_id).unwrap()));
                assert!(std::ptr::eq(duplicate.source_from_members(&duplicate_members,page.page_id).unwrap(),second.groups[0].rows[2].lease.as_ref()));
                {
                    let mut owner=owner.lock();let held=owner.requests.get_mut(&scope.request()).unwrap();
                    Arc::make_mut(&mut held.read_groups).remove(&(first.layout.id,f.groups[0][1].0.page_id));
                }
                let missing=owner.lock().requests[&scope.request()].group_snapshot().unwrap();compare(&missing);
                let plan=source_plan(&f,2);assert_eq!(f.refs.inspect_allocation_sources(scope.owner(),scope.request(),&plan).unwrap(),6);
                let mut wrong=page.clone();wrong.schema="other-schema".into();assert!(missing.source_members(SourceTemplate::new(&wrong,key)).0.is_empty());
                f.release(&scope);drop((initial,inactive,missing,duplicate,first,second));assert_eq!(f.refs.held_references(),0);
            }
        });
    }
    #[test]
    #[ignore="explicit original canonical source inspection versus retained directory locator CPU AB"]
    fn source_locator_inspection_local_cost() {
        source_resolution_local_cost(false);
    }
    #[test]
    #[ignore="same original physical source locator: repeated versus once-per-template metadata resolution CPU AB"]
    fn source_template_resolution_local_cost() {
        source_resolution_local_cost(true);
    }
    fn source_resolution_local_cost(template_only:bool) {
        use std::{sync::Barrier,time::Instant,hint::black_box};
        let concurrency=std::env::var("SOURCE_LOCATOR_CONCURRENCY").map(|v|v.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=8).contains(&concurrency));
        for (width,pages) in [(2,128),(8,256),(27,960)] {
            let f=omni_native_runtime::task::block_on(Fixture::with_pages(false,width,(pages+8)*concurrency,pages));
            let first=f.scope(1);let parent=f.refs.owner(first.owner()).unwrap().lock().parent_closed.clone();
            let scopes=(0..concurrency).map(|index|if index==0 {first.clone()} else {
                Arc::new(RequestScope::new(first.owner(),index as u64+1,parent.clone()))
            }).collect::<Vec<_>>();
            let prefix=f.refs.prepare_aligned_prefix(&first,&f.groups).unwrap().unwrap();
            for scope in &scopes {f.refs.install_aligned_prefix(scope,&prefix).unwrap();}
            // Real requests deserialize independent namespace templates. Keep
            // their Arc counters independent while retaining the same actual
            // shared physical source pages. Construction is outside timing.
            let plans=(0..concurrency).map(|_| {
                let mut plan=source_plan(&f,pages);
                for branch in &mut plan.branches {
                    let first=&branch.plan.read_pages.as_slice()[0];
                    let parameter:Arc<str>=first.parameter.to_string().into();let revision:Arc<str>=first.revision.to_string().into();
                    let schema:Arc<str>=first.schema.to_string().into();let component:Arc<str>=first.component.to_string().into();
                    for page in branch.plan.read_pages.expanded_mut().iter_mut().chain(branch.plan.cow_sources.iter_mut().map(|row|&mut row.0)) {
                        page.parameter=parameter.clone();page.revision=revision.clone();page.schema=schema.clone();page.component=component.clone();
                    }
                }
                plan
            }).collect::<Vec<_>>();
            for round in 0..7 {for retained in if round%2==0 {[false,true]} else {[true,false]} {
                let barrier=Barrier::new(concurrency);
                let values=std::thread::scope(|threads| {
                    let tasks=plans.iter().zip(&scopes).map(|(plan,scope)| {
                        let barrier=&barrier;let f=&f;
                        threads.spawn(move || {
                            barrier.wait();let cpu=crate::util::thread_cpu_ns();let at=Instant::now();
                            let count=if retained {black_box(f.refs.inspect_allocation_sources(scope.owner(),scope.request(),plan)).unwrap()}
                                else if template_only {black_box(f.refs.inspect_allocation_sources_repeated_resolution(scope.owner(),scope.request(),plan)).unwrap()}
                                else {black_box(plan.inspect_sources(&f.store)).unwrap()};
                            assert_eq!(count,width*pages);
                            ((crate::util::thread_cpu_ns()-cpu) as f64/1e6,at.elapsed().as_secs_f64()*1000.)
                        })
                    }).collect::<Vec<_>>();tasks.into_iter().map(|t|t.join().unwrap()).collect::<Vec<_>>()
                });
                let label=if template_only {"source_template_resolution"}else{"source_locator"};
                eprintln!("{label} independent_requests=true width={width} pages={pages} concurrency={concurrency} round={round} retained={retained} cpu_ms={:.6} task_wall_ms={:.6}",
                    values.iter().map(|v|v.0).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.1).sum::<f64>()/concurrency as f64);
            }}
            for rows in &f.groups {assert!(!f.store.acquire(&rows[0].0,&rows[0].1).unwrap().read().unwrap().is_empty());}
            for scope in &scopes {f.release(scope);}drop(prefix);assert_eq!(f.refs.held_references(),0);
        }
    }

    #[test]
    fn immutable_group_snapshot_preserves_old_views_through_partial_release_and_cancel() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {
                let f=Fixture::new(file,3,8).await;let scope=f.scope(1);
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
                let owner=f.refs.owner(scope.owner()).unwrap();
                let snapshot=owner.lock().requests[&scope.request()].group_snapshot().unwrap();
                let removed=f.groups.iter().map(|rows|rows[0].clone()).collect::<Vec<_>>();
                f.refs.release_batch(&scope,&removed).unwrap();
                let current=owner.lock().requests[&scope.request()].group_snapshot().unwrap();
                assert!(current.source(&removed[0].0,&removed[0].1).is_none());
                assert_eq!(snapshot.reader(&removed[0]).unwrap().read().unwrap(),vec![10;8]);
                assert_eq!(f.refs.held_references(),2,"past view retains the original charged group, not another charge");
                f.release(&scope);assert_eq!(f.refs.held_references(),2);
                assert!(f.refs.project_group_reads(&owner,&scope,std::iter::once((&removed[0].0,&removed[0].1))).is_err());
                assert!(f.store.evict(&removed[0].0,&removed[0].1).await.is_err());
                assert_eq!(snapshot.reader(&removed[2]).unwrap().read().unwrap(),vec![12;24]);
                drop((current,snapshot,prefix));assert_eq!(f.refs.held_references(),0);
                f.store.evict(&removed[0].0,&removed[0].1).await.unwrap();
            }
        });
    }

    #[test]
    fn compact_read_refs_preserve_public_identity_and_only_selected_group_charges() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {
                let f=Fixture::with_pages(file,3,32,3).await;let scope=f.scope(1);
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
                f.refs.install_aligned_prefix(&scope,&prefix).unwrap();drop(prefix);
                let mut plan=source_plan(&f,3);plan.aligned=true;
                for (index,branch) in plan.branches.iter_mut().enumerate() {
                    branch.plan.read_pages=vec![f.groups[index][index].0.clone()].into();branch.plan.cow_sources.clear();branch.plan.scratch_pages=1;
                }
                let prepared=f.refs.prepare_allocation_group(&scope,51,plan).unwrap();
                let branch=prepared.branches().unwrap()[0].1.clone();
                let barrier=std::sync::Barrier::new(8);
                let pointers=std::thread::scope(|threads|(0..8).map(|_| {let branch=&branch;let barrier=&barrier;threads.spawn(move|| {
                    barrier.wait();let readers=branch.read_leases().unwrap();assert_eq!(readers.len(),1);
                    (readers.as_ptr() as usize,Arc::as_ptr(&readers[0]) as usize)
                })}).collect::<Vec<_>>().into_iter().map(|thread|thread.join().unwrap()).collect::<Vec<_>>());
                assert!(pointers.iter().all(|pointer|*pointer==pointers[0]),"concurrent public views must share one stable wrapper");
                let escaped=branch.read_leases().unwrap()[0].clone();assert_eq!(escaped.read().unwrap(),vec![10;8]);
                f.release(&scope);drop(prepared);
                assert_eq!(f.refs.held_references(),1,"one surviving branch must not retain other page groups");
                assert!(branch.read_leases().is_err());drop(branch);
                assert_eq!(f.refs.held_references(),1,"escaped public wrapper retains the original charge");
                for index in [1,2] {assert_eq!(f.store.snapshot(&f.groups[index][index].0).unwrap()[0].readers,0);f.store.evict(&f.groups[index][index].0,&f.groups[index][index].1).await.unwrap();}
                assert!(f.store.evict(&f.groups[0][0].0,&f.groups[0][0].1).await.is_err());
                drop(escaped);assert_eq!(f.refs.held_references(),0);f.store.evict(&f.groups[0][0].0,&f.groups[0][0].1).await.unwrap();
            }
        });
    }

    #[test]
    fn compact_read_refs_keep_original_group_charge_through_unknown_selected_io() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {for unknown in [false,true] {
                let f=Fixture::new(file,2,16).await;let scope=f.scope(1);
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();f.refs.install_aligned_prefix(&scope,&prefix).unwrap();drop(prefix);
                let mut plan=compact_source_plan(&f,vec![1].into());
                for branch in &mut plan.branches {branch.plan.cow_sources.clear();branch.plan.scratch_pages=1;}
                let prepared=f.refs.prepare_allocation_group(&scope,52,plan).unwrap();
                let frozen=prepared.retain_read_ranges(&[super::super::allocation::RankSelection {
                    participant:super::super::allocation::RankComponent {rank:0,component:0},branch:0,indices:vec![0]}]).unwrap();
                let mut io=frozen.retain(&[0]).unwrap();io.arm().unwrap();
                f.release(&scope);drop(prepared);drop(frozen);
                assert_eq!(f.refs.held_references(),1);assert!(f.store.evict(&f.groups[0][0].0,&f.groups[0][0].1).await.is_err());
                if !unknown {io.fenced();}drop(io);
                assert_eq!(f.refs.held_references(),usize::from(unknown),"unknown physical IO must retain the same group charge");
                if !unknown {f.store.evict(&f.groups[0][0].0,&f.groups[0][0].1).await.unwrap();}
            }}
        });
    }

    #[test]
    fn compact_read_projection_preserves_missing_member_fallback_and_repeated_order() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {
                let f=Fixture::new(file,2,16).await;let scope=f.scope(1);let owner=f.refs.owner(scope.owner()).unwrap();
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();f.refs.install_aligned_prefix(&scope,&prefix).unwrap();drop(prefix);
                let items=[f.groups[1][1].clone(),f.groups[0][0].clone(),f.groups[1][1].clone()];
                let compact=f.refs.project_group_read_refs(&owner,&scope,items.iter().map(|(p,k)|(p,k))).unwrap().unwrap();
                let original=f.refs.project_group_reads(&owner,&scope,items.iter().map(|(p,k)|(p,k))).unwrap().unwrap();
                for (new,old) in compact.iter().zip(&original) {assert!(Arc::ptr_eq(new.lease(),&old.lease));assert_eq!(new.lease().read().unwrap(),old.read().unwrap());}
                drop((compact,original));
                f.refs.release_batch(&scope,&f.groups[1][..1]).unwrap();
                assert!(f.refs.project_group_read_refs(&owner,&scope,std::iter::once((&f.groups[1][0].0,&f.groups[1][0].1))).unwrap().is_none());
                let plan=compact_source_plan(&f,vec![1,2].into());
                let prepared=f.refs.prepare_allocation_group(&scope,53,plan).unwrap();
                for (index,(_,branch)) in prepared.branches().unwrap().iter().enumerate() {
                    let readers=branch.read_leases().unwrap();assert_eq!(readers.len(),2);
                    for reader in readers {assert_eq!(reader.read().unwrap(),vec![10+index as u8;8+index*8]);}
                }
                f.release(&scope);drop(prepared);assert_eq!(f.refs.held_references(),0);
            }
        });
    }

    #[test]
    #[ignore="actual original physical readers: direct public materialization cold and hot getter cost"]
    fn compact_direct_public_materialization_local_cost() {
        use std::{sync::Barrier,time::Instant,hint::black_box};
        let concurrency=std::env::var("PROJECTION_SOURCE_CONCURRENCY").map(|value|value.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=8).contains(&concurrency));
        for (width,pages) in [(2,128),(8,256),(27,960)] {
            let f=omni_native_runtime::task::block_on(Fixture::with_pages(false,width,(pages+8)*concurrency,pages));
            let scope=f.scope(1);let owner=f.refs.owner(scope.owner()).unwrap();
            let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
            let plan=source_plan(&f,pages);
            let items=plan.branches.iter().flat_map(|branch|branch.plan.read_pages.as_slice().iter().map(|page|(page,&branch.plan.target))).collect::<Vec<_>>();
            let originals=(0..concurrency).map(|_|f.refs.project_group_reads(&owner,&scope,items.iter().copied()).unwrap().unwrap()).collect::<Vec<_>>();
            for round in 0..7 {for mode in if round%2==0 {[0,1,2]}else{[2,1,0]} {
                let barrier=Barrier::new(concurrency);
                let values=std::thread::scope(|threads|originals.iter().map(|original| {let barrier=&barrier;threads.spawn(move|| {
                    // Direct holds the exact same escaped original Arc as the
                    // canonical fallback. No simulated physical pin or charge.
                    let direct=original.iter().cloned().map(PreparedReadRef::Direct).collect::<Vec<_>>();
                    let hot=std::sync::OnceLock::new();if mode==2 {PreparedReadRef::materialize(&direct,&hot);}
                    let iterations=if mode==1 {16}else{128};
                    barrier.wait();let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
                    for _ in 0..iterations {
                        if mode==0 {black_box(original.as_slice());}
                        else if mode==1 {let cold=std::sync::OnceLock::new();let rows=PreparedReadRef::materialize(&direct,&cold);assert_eq!(rows.len(),width*pages);black_box(rows);}
                        else {black_box(PreparedReadRef::materialize(&direct,&hot));}
                    }
                    ((crate::util::thread_cpu_ns()-cpu) as f64/1000./iterations as f64,began.elapsed().as_secs_f64()*1e6/iterations as f64)
                })}).collect::<Vec<_>>().into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>());
                eprintln!("direct_public_materialization original_physical_arcs=true width={width} pages={pages} concurrency={concurrency} round={round} mode={mode} cpu_us={:.6} task_wall_us={:.6}",values.iter().map(|v|v.0).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.1).sum::<f64>()/concurrency as f64);
            }}
            f.release(&scope);drop((originals,prefix));assert_eq!(f.refs.held_references(),0);
        }
    }

    #[test]
    #[ignore="real grouped projection CPU: original, match-only, borrowed masks, compact owners and cold public materialization"]
    fn projection_source_validation_local_cost() {
        use std::{sync::Barrier,time::Instant,hint::black_box};
        let concurrency=std::env::var("PROJECTION_SOURCE_CONCURRENCY").map(|value|value.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=8).contains(&concurrency));
        for (width,pages) in [(2,128),(8,256),(27,960)] {
            let f=omni_native_runtime::task::block_on(Fixture::with_pages(false,width,(pages+8)*concurrency,pages));
            let first=f.scope(1);let owner=f.refs.owner(first.owner()).unwrap();let parent=owner.lock().parent_closed.clone();
            let scopes=(0..concurrency).map(|index|if index==0 {first.clone()}else {
                Arc::new(RequestScope::new(first.owner(),index as u64+1,parent.clone()))
            }).collect::<Vec<_>>();
            let prefix=f.refs.prepare_aligned_prefix(&first,&f.groups).unwrap().unwrap();
            for scope in &scopes {f.refs.install_aligned_prefix(scope,&prefix).unwrap();}
            let plans=(0..concurrency).map(|_| {
                let mut plan=source_plan(&f,pages);
                for branch in &mut plan.branches {
                    let first=&branch.plan.read_pages.as_slice()[0];
                    let parameter:Arc<str>=first.parameter.to_string().into();let revision:Arc<str>=first.revision.to_string().into();
                    let schema:Arc<str>=first.schema.to_string().into();let component:Arc<str>=first.component.to_string().into();
                    for page in branch.plan.read_pages.expanded_mut() {page.parameter=parameter.clone();page.revision=revision.clone();page.schema=schema.clone();page.component=component.clone();}
                }
                plan
            }).collect::<Vec<_>>();
            let sum=|lease:&ReplicaLease| {let allocation=lease.allocation();allocation.slot as u128+allocation.bytes as u128+allocation.generation as u128};
            let expected=prefix.groups.iter().flat_map(|group|&group.rows).map(|row|sum(&row.lease)).sum::<u128>();
            for round in 0..7 {for mode in if round%2==0 {[0,1,2,3,4,5]}else{[5,4,3,2,1,0]} {
                let barrier=Barrier::new(concurrency);
                let values=std::thread::scope(|threads|plans.iter().zip(&scopes).map(|(plan,scope)| {
                    let f=&f;let owner=&owner;let barrier=&barrier;let sum=&sum;
                    threads.spawn(move|| {
                        let items=plan.branches.iter().flat_map(|branch|branch.plan.read_pages.as_slice().iter().map(|page|(page,&branch.plan.target))).collect::<Vec<_>>();
                        barrier.wait();let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
                        let (count,checksum)=if mode<2 {
                            let rows=if mode==0 {f.refs.project_group_reads_with_temporary_addresses(owner,scope,items.iter().copied())}
                                else {f.refs.project_group_reads(owner,scope,items.iter().copied())}.unwrap().unwrap();
                            (rows.len(),rows.iter().map(|row|sum(&row.lease)).sum::<u128>())
                        } else if mode>=4 {
                            let rows=f.refs.project_group_read_refs(owner,scope,items.iter().copied()).unwrap().unwrap();
                            if mode==5 {
                                // The exact public API materializer's first
                                // call, including retained compact references.
                                let cache=std::sync::OnceLock::new();let public=PreparedReadRef::materialize(&rows,&cache);
                                (public.len(),public.iter().map(|row|sum(&row.lease)).sum::<u128>())
                            } else {(rows.len(),rows.iter().map(|row|sum(row.lease())).sum::<u128>())}
                        } else {
                            // Diagnostic only: immutable original snapshot still
                            // pins real sources, but no per-member view escapes.
                            // This cannot replace the production ownership API.
                            let snapshot={let owner=owner.lock();GlobalRequestRefs::active(&owner,scope).unwrap();owner.requests[&scope.request()].group_snapshot().unwrap()};
                            let checksum=items.iter().map(|(page,key)| {
                                let source=snapshot.source(page,key).unwrap();
                                if mode==2 {black_box(f.store.address_from_source(page,key,source).unwrap());}
                                else {f.store.check_source_matches(page,key,source).unwrap();}
                                sum(source)
                            }).sum::<u128>();scope.check().unwrap();(items.len(),checksum)
                        };
                        let cpu=(crate::util::thread_cpu_ns()-cpu) as f64/1e6;let wall=began.elapsed().as_secs_f64()*1000.;
                        assert_eq!(black_box((count,checksum)),(width*pages,expected));(cpu,wall)
                    })
                }).collect::<Vec<_>>().into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>());
                eprintln!("projection_source independent_requests=true width={width} pages={pages} concurrency={concurrency} round={round} mode={mode} cpu_ms={:.6} task_wall_ms={:.6}",values.iter().map(|v|v.0).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.1).sum::<f64>()/concurrency as f64);
            }}
            for scope in &scopes {f.release(scope);}drop(prefix);assert_eq!(f.refs.held_references(),0);
        }
    }
    #[test]
    #[ignore="explicit original per-query map clone versus shared immutable group snapshot CPU AB"]
    fn immutable_group_snapshot_local_cost() {
        use std::{sync::Barrier,time::Instant,hint::black_box};
        let concurrency=std::env::var("GROUP_SNAPSHOT_CONCURRENCY").map(|v|v.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=8).contains(&concurrency));let iterations=128;
        for (width,pages) in [(2,128),(8,256),(27,960)] {
            let f=omni_native_runtime::task::block_on(Fixture::with_pages(false,width,(pages+8)*concurrency,pages));
            let first=f.scope(1);let owner=f.refs.owner(first.owner()).unwrap();let parent=owner.lock().parent_closed.clone();
            let scopes=(0..concurrency).map(|index|if index==0 {first.clone()} else {
                Arc::new(RequestScope::new(first.owner(),index as u64+1,parent.clone()))
            }).collect::<Vec<_>>();
            let prefix=f.refs.prepare_aligned_prefix(&first,&f.groups).unwrap().unwrap();
            for scope in &scopes {f.refs.install_aligned_prefix(scope,&prefix).unwrap();}
            for round in 0..7 {for shared in if round%2==0 {[false,true]} else {[true,false]} {
                let barrier=Barrier::new(concurrency);
                let values=std::thread::scope(|threads| {
                    scopes.iter().map(|scope| {let owner=&owner;let barrier=&barrier;threads.spawn(move|| {
                        barrier.wait();let cpu=crate::util::thread_cpu_ns();let at=Instant::now();
                        for _ in 0..iterations {
                            if shared {
                                let snapshot={let owner=owner.lock();owner.requests[&scope.request()].group_snapshot().unwrap()};
                                black_box(&snapshot);drop(snapshot);
                            } else {
                                // Exact prior snapshot representation. Drop all
                                // cloned original guards after owner unlock.
                                let snapshot={let owner=owner.lock();let held=&owner.requests[&scope.request()];
                                    (held.read_layouts.clone(),held.read_groups.iter().map(|(key,held)|
                                        (*key,(held.group.clone(),held.active.clone()))).collect::<HashMap<_,_>>())};
                                black_box(&snapshot);drop(snapshot);
                            }
                        }
                        ((crate::util::thread_cpu_ns()-cpu) as f64/1e6/iterations as f64,
                            at.elapsed().as_secs_f64()*1000./iterations as f64)
                    })}).collect::<Vec<_>>().into_iter().map(|t|t.join().unwrap()).collect::<Vec<_>>()
                });
                eprintln!("group_snapshot independent_requests=true width={width} pages={pages} concurrency={concurrency} round={round} shared={shared} cpu_ms={:.6} task_wall_ms={:.6}",
                    values.iter().map(|v|v.0).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.1).sum::<f64>()/concurrency as f64);
            }}
            for scope in &scopes {f.release(scope);}drop(prefix);assert_eq!(f.refs.held_references(),0);
        }
    }

    #[test]
    fn request_page_snapshot_tracks_active_components_and_survives_cancel() {
        omni_native_runtime::task::block_on(async {
            for file in [false,true] {
                let f=Fixture::new(file,3,8).await;let scope=f.scope(1);
                let prefix=f.refs.prepare_aligned_prefix(&scope,&f.groups).unwrap().unwrap();
                f.refs.install_aligned_prefix(&scope,&prefix).unwrap();
                let old=f.refs.request_page_snapshot(&scope).unwrap();
                let expected=f.refs.request_page_identities_locked(&scope).unwrap();
                assert_eq!(f.refs.request_page_identities(&scope).unwrap(),expected);
                assert_eq!(old.identities().cloned().collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>(),expected);
                let removed=f.groups[1][0].clone();f.refs.release_batch(&scope,std::slice::from_ref(&removed)).unwrap();
                let current=f.refs.request_page_snapshot(&scope).unwrap();
                assert!(!current.identities().any(|id|id==&removed.0));
                assert!(old.identities().any(|id|id==&removed.0));
                f.release(&scope);assert!(f.refs.request_page_snapshot(&scope).is_err());
                assert!(f.store.evict(&removed.0,&removed.1).await.is_err());
                drop((prefix,current,old));assert_eq!(f.refs.held_references(),0);
                f.store.evict(&removed.0,&removed.1).await.unwrap();
            }
        });
    }
    #[test]
    #[ignore="real grouped request inventory and shared owner lock CPU AB"]
    fn request_page_snapshot_local_cost() {
        use std::{sync::Barrier,time::Instant,hint::black_box};
        let workers=8;let iterations=16;
        for (width,pages) in [(2,128),(27,960)] {
            let f=omni_native_runtime::task::block_on(Fixture::with_pages(false,width,(pages+8)*workers,pages));
            let first=f.scope(1);let owner=f.refs.owner(first.owner()).unwrap();let closed=owner.lock().parent_closed.clone();
            let scopes=(0..workers).map(|index|if index==0 {first.clone()}else {
                Arc::new(RequestScope::new(first.owner(),index as u64+1,closed.clone()))
            }).collect::<Vec<_>>();
            let prefix=f.refs.prepare_aligned_prefix(&first,&f.groups).unwrap().unwrap();
            for scope in &scopes {f.refs.install_aligned_prefix(scope,&prefix).unwrap();}
            for round in 0..5 {for mode in [round%2,1-round%2] {
                let barrier=Barrier::new(workers);let began=Instant::now();
                let values=std::thread::scope(|threads| {
                    scopes.iter().map(|scope| {let f=&f;let barrier=&barrier;threads.spawn(move|| {
                        barrier.wait();let cpu=crate::util::thread_cpu_ns();let at=Instant::now();
                        for _ in 0..iterations {
                            if mode==0 {let ids=f.refs.request_page_identities_locked(scope).unwrap();assert_eq!(ids.len(),width*pages);black_box(&ids);}
                            else {let snapshot=f.refs.request_page_snapshot(scope).unwrap();let ids=snapshot.identities().collect::<Vec<_>>();assert_eq!(ids.len(),width*pages);black_box(&ids);}
                        }
                        ((crate::util::thread_cpu_ns()-cpu) as f64/1e6/iterations as f64,at.elapsed().as_secs_f64()*1000./iterations as f64)
                    })}).collect::<Vec<_>>().into_iter().map(|t|t.join().unwrap()).collect::<Vec<_>>()
                });
                println!("request_page_snapshot width={width} pages={pages} workers={workers} queries={} round={round} mode={mode} batch_wall_ms={:.3} mean_cpu_ms={:.6} mean_query_wall_ms={:.6}",workers*iterations,began.elapsed().as_secs_f64()*1000.,values.iter().map(|v|v.0).sum::<f64>()/workers as f64,values.iter().map(|v|v.1).sum::<f64>()/workers as f64);
            }}
            for scope in &scopes {f.release(scope);}drop(prefix);assert_eq!(f.refs.held_references(),0);
        }
    }

}
