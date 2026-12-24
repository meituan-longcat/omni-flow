//! One related branch/component group is one operation, not a batch of requests.
use super::{allocation_plan::AllocationPlan, replicas::{PageIdentity, ReplicaKey}};
use crate::{memory::{CapacityEvents, Location}, types::{DataFlowError, Result}};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[cfg(test)]
#[path="logical_protection_tests.rs"]
mod logical_protection_tests;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AllocationBranch { pub branch: u64, pub plan: AllocationPlan }

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AllocationGroup { pub branches: Vec<AllocationBranch>, #[serde(default)] pub aligned:bool,
    #[serde(default)] pub persistent_workspace:bool,
    #[serde(skip_serializing_if="Option::is_none")] pub reuse:Option<AllocationReuse> }

/// Indices refer to a drained predecessor's private allocation, never raw
/// physical slots. Scratch counts in the new plan include these reused pages.
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AllocationReuse {pub operation:u64,pub branches:Vec<ReuseBranch>}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReuseBranch {pub branch:u64,pub indices:Vec<usize>}

#[derive(Clone, Debug, Serialize)]
pub struct AllocationSummary {
    pub branch: u64, pub read_pages: usize, pub pages: usize, pub page_bytes: usize,
    pub assignment:Option<super::allocation_plan::PageSlotAssignment>}

/// Derived immutable demand only; physical capacity remains authoritative.
#[derive(Clone)]
pub(crate) struct AllocationFootprint(Vec<(Location,usize,usize)>);

/// Immutable source namespace and exact replica target. Page IDs and all
/// mutable Ready/publication/capacity state are deliberately absent.
#[derive(Clone,Copy,PartialEq,Eq,Hash)]
pub(crate) struct SourceTemplate<'a> {
    pub parameter:&'a std::sync::Arc<str>,pub revision:&'a std::sync::Arc<str>,pub schema:&'a std::sync::Arc<str>,
    pub component:&'a std::sync::Arc<str>,pub target:&'a ReplicaKey}
impl<'a> SourceTemplate<'a> {
    pub(crate) fn new(page:&'a PageIdentity,target:&'a ReplicaKey)->Self {
        Self {parameter:&page.parameter,revision:&page.revision,schema:&page.schema,component:&page.component,target}
    }
}
impl AllocationFootprint {
    pub(crate) fn check(&self,events:&CapacityEvents)->Result<()> {
        for (location,bytes,pages) in &self.0 {events.check_footprint(location,*bytes,*pages)?;}
        Ok(())
    }
}

impl From<AllocationPlan> for AllocationGroup {
    fn from(plan: AllocationPlan) -> Self { Self { persistent_workspace:false,reuse:None,branches: vec![AllocationBranch { branch: 0, plan }],aligned:false } }
}
impl AllocationGroup {
    /// Borrow ordered identities from immutable compact/expanded selections.
    /// The visitor never grants a reader or changes source validation order.
    pub(crate) fn visit_reads<E>(&self,mut visit:impl FnMut(&PageIdentity,&ReplicaKey)->std::result::Result<(),E>)->std::result::Result<(),E> {
        for branch in &self.branches {branch.plan.read_pages.visit(|page|visit(page,&branch.plan.target))?;}Ok(())
    }
    pub(crate) fn read_count(&self)->usize {self.branches.iter().map(|branch|branch.plan.read_pages.len()).sum()}
    pub(crate) fn visit_reads_until<E>(&self,mut visit:impl FnMut(&PageIdentity,&ReplicaKey)->std::result::Result<bool,E>)->std::result::Result<bool,E> {
        for branch in &self.branches {if !branch.plan.read_pages.visit_until(|page|visit(page,&branch.plan.target))? {return Ok(false);}}Ok(true)
    }
    pub(crate) fn read_position(&self,page:&PageIdentity,target:&ReplicaKey)->Option<usize> {
        let mut offset=0;
        for branch in &self.branches {
            if &branch.plan.target==target {
                if let Some(index)=branch.plan.read_pages.position(page) {return Some(offset+index);}
            }
            offset+=branch.plan.read_pages.len();
        }
        None
    }

    pub(crate) fn extend_logical_protection(&self,protected:&mut HashSet<super::replicas::LogicalPageKey>) {
        self.visit_logical_protection_until::<std::convert::Infallible>(|page| {
            protected.insert(page.logical_key());Ok(true)
        }).unwrap();
    }
    /// Bound only additional logical protection. Shared components/prefixes
    /// do not consume another budget; a rejected plan changes no protection.
    /// This is disposable eviction exclusion, never a read/ownership grant.
    pub(crate) fn logical_protection_delta(&self,protected:&HashSet<super::replicas::LogicalPageKey>,budget:usize)
        ->Option<HashSet<super::replicas::LogicalPageKey>> {
        let mut delta=HashSet::new();
        let complete=self.visit_logical_protection_until::<std::convert::Infallible>(|page| {
            let key=page.logical_key();
            if !protected.contains(&key) {delta.insert(key);}
            Ok(delta.len()<=budget)
        }).unwrap();
        complete.then_some(delta)
    }
    fn visit_logical_protection_until<E>(&self,mut visit:impl FnMut(&PageIdentity)->std::result::Result<bool,E>)
        ->std::result::Result<bool,E> {
        let mut uniform_seen:Vec<(&PageIdentity,&std::sync::Arc<[u64]>)>=Vec::new();
        for branch in &self.branches {
            if let Some((template,ids))=branch.plan.read_pages.uniform_parts() {
                let already=uniform_seen.iter().any(|(page,seen)|page.parameter==template.parameter
                    && page.revision==template.revision && page.schema==template.schema
                    && (std::sync::Arc::ptr_eq(seen,ids) || seen.as_ref()==ids.as_ref()));
                if !already {uniform_seen.push((template,ids));let mut page=template.clone();for id in ids.iter() {
                    page.page_id=*id;if !visit(&page)? {return Ok(false);}
                }}
            } else if !branch.plan.read_pages.visit_until(&mut visit)? {return Ok(false);}
            for (page,_) in &branch.plan.cow_sources {if !visit(page)? {return Ok(false);}}
        }
        Ok(true)
    }
    /// Continuation inserts reused rows between new COW and scratch rows.
    /// Identical old indices alone do not preserve alignment if those insertion
    /// positions differ. Membership comes from the registered physical owner.
    pub(crate) fn check_reuse_members(&self,members:&[u64])->Result<()> {
        let Some(reuse)=&self.reuse else {return Ok(());};
        let selected=members.iter().filter_map(|id|reuse.branches.iter().find(|branch|branch.branch==*id)).collect::<Vec<_>>();
        if selected.is_empty() {return Ok(());}
        let plans=members.iter().map(|id|self.branches.iter().find(|branch|branch.branch==*id)
            .ok_or_else(||DataFlowError::Invalid("aligned reuse omits persistent pool member".into())))
            .collect::<Result<Vec<_>>>()?;
        if selected.len()!=members.len() || selected.iter().any(|branch|branch.indices!=selected[0].indices)
            || plans.iter().any(|branch|branch.plan.cow_sources.len()!=plans[0].plan.cow_sources.len()
                || branch.plan.count().ok()!=plans[0].plan.count().ok()) {
            return Err(DataFlowError::Invalid("aligned reuse requires identical member indices and write positions".into()));
        }
        Ok(())
    }
    pub(crate) fn counts(&self) -> Result<(usize, usize)> {
        if self.persistent_workspace && (self.reuse.is_some() || self.branches.iter().any(|branch|
            !branch.plan.read_pages.is_empty() || !branch.plan.cow_sources.is_empty())) {
            return Err(DataFlowError::Invalid("persistent workspace requires private scratch without reuse".into()));
        }
        if let Some(reuse)=&self.reuse {
            if reuse.operation==0 || reuse.branches.is_empty() || reuse.branches.len()>self.branches.len() {
                return Err(DataFlowError::Invalid("allocation reuse coverage".into()));
            }
            let mut seen=HashSet::new();
            for selected in &reuse.branches {
                let branch=self.branches.iter().find(|branch|branch.branch==selected.branch)
                    .ok_or_else(||DataFlowError::Invalid("allocation reuse branch".into()))?;
                if !seen.insert(selected.branch) || selected.indices.is_empty() || selected.indices.len()>branch.plan.scratch_pages
                    || selected.indices.iter().collect::<HashSet<_>>().len()!=selected.indices.len() {
                    return Err(DataFlowError::Invalid("allocation reuse indices".into()));
                }
            }
        }
        if self.branches.is_empty() || self.branches.len() > crate::types::MAX_MODEL_COMPONENTS {
            return Err(DataFlowError::Invalid("allocation group component bound".into()));
        }
        let mut ids = HashSet::new();
        if self.aligned {
            let mut pools=HashSet::new();
            // Fully cached groups retain read ownership without reserving new slots.
            // AllocationPlan::count still rejects empty (no reads or writes) branches.
            if self.branches.iter().any(|b|!pools.insert(&b.plan.target.location)) {
                return Err(DataFlowError::Invalid("aligned group requires distinct component pools".into()));
            }
        }
        let (mut pages, mut bytes, mut reads) = (0usize, 0usize, 0usize);
        for branch in &self.branches {
            if !ids.insert(branch.branch) { return Err(DataFlowError::Invalid("duplicate allocation branch".into())); }
            let plan = &branch.plan;
            let count = plan.count()?;
            pages += count; reads += plan.read_pages.len();
            bytes = count.checked_mul(plan.page_bytes).and_then(|n| bytes.checked_add(n))
                .ok_or_else(|| DataFlowError::Invalid("allocation group bytes overflow".into()))?;
        }
        // Physical admission is atomic; COW execution uses bounded IO waves.
        if pages > 1_048_576 || reads > 1_048_576 {
            return Err(DataFlowError::Invalid("allocation group page bounds".into()));
        }
        Ok((pages, bytes))
    }
    pub(crate) fn summaries(&self) -> Vec<AllocationSummary> {
        self.branches.iter().map(|b| AllocationSummary { branch:b.branch,
            read_pages:b.plan.read_pages.len(), pages:b.plan.cow_sources.len()+b.plan.scratch_pages,
            page_bytes:b.plan.page_bytes,assignment:None }).collect()
    }
    pub(crate) fn write_locations(&self) -> Vec<&Location> {
        let mut seen = HashSet::new();
        self.branches.iter().filter(|b| !b.plan.cow_sources.is_empty() || b.plan.scratch_pages != 0)
            .map(|b| &b.plan.target.location).filter(|l| seen.insert(*l)).collect()
    }
    pub(crate) fn check_footprint(&self, events:&CapacityEvents) -> Result<()> {
        self.check_footprint_with(events,std::iter::empty())
    }
    pub(crate) fn check_footprint_with<'a>(&'a self,events:&CapacityEvents,
        pinned:impl IntoIterator<Item=(&'a PageIdentity,&'a ReplicaKey,usize)>)->Result<()> {
        self.footprint_with(pinned)?.check(events)
    }
    pub(crate) fn footprint_with<'a>(&'a self,
        pinned:impl IntoIterator<Item=(&'a PageIdentity,&'a ReplicaKey,usize)>)->Result<AllocationFootprint> {
        self.counts()?;
        // Every source must coexist with all writes. Factor immutable full
        // namespace/layout templates, then deduplicate logical page IDs inside
        // each template. Location remains the outer pool key. This is the same
        // (PageIdentity, ReplicaKey) union, without hashing repeated strings for
        // every row of a uniform branch. No readiness or capacity is cached.
        type Template<'a>=(&'a std::sync::Arc<str>,&'a std::sync::Arc<str>,&'a std::sync::Arc<str>,&'a std::sync::Arc<str>,&'a str);
        enum ReaderIds<'a> {
            Borrowed { ids: &'a [u64], unique: usize },
            Owned(HashSet<u64, ahash::RandomState>)}
        impl<'a> ReaderIds<'a> {
            fn len(&self) -> usize {
                match self { Self::Borrowed { unique, .. } => *unique, Self::Owned(set) => set.len() }
            }
            fn into_owned(&mut self) -> &mut HashSet<u64, ahash::RandomState> {
                if let Self::Borrowed { ids, .. } = *self {
                    let mut set = HashSet::with_capacity_and_hasher(ids.len(), ahash::RandomState::default());
                    set.extend(ids.iter().copied());
                    *self = Self::Owned(set);
                }
                match self { Self::Owned(set) => set, Self::Borrowed { .. } => unreachable!() }
            }
            fn insert(&mut self, id: u64) { self.into_owned().insert(id); }
            fn extend_slice(&mut self, ids: &'a [u64]) { self.into_owned().extend(ids.iter().copied()); }
        }
        type Readers<'a>=HashMap<Template<'a>,ReaderIds<'a>,ahash::RandomState>;
        type Footprint<'a>=(usize,usize,Readers<'a>);
        fn template<'a>(page:&'a PageIdentity,key:&'a ReplicaKey)->Template<'a> {
            (&page.parameter,&page.revision,&page.schema,&page.component,&key.layout)
        }
        let mut pools:HashMap<&Location,Footprint<'_>,ahash::RandomState>=HashMap::default();
        let mut unique_slices:HashMap<(*const u64,usize),usize,ahash::RandomState>=HashMap::default();
        for (page,key,bytes) in pinned {
            let entry=pools.entry(&key.location).or_insert_with(||(bytes,0,HashMap::default()));
            if entry.0!=bytes {return Err(DataFlowError::Invalid("snapshot pool page size".into()));}
            entry.2.entry(template(page,key))
                .or_insert_with(||ReaderIds::Owned(HashSet::with_hasher(ahash::RandomState::default())))
                .insert(page.page_id);
        }
        for branch in &self.branches {
            let plan=&branch.plan;
            let entry=pools.entry(&plan.target.location).or_insert_with(||(plan.page_bytes,0,HashMap::default()));
            if entry.0!=plan.page_bytes {return Err(DataFlowError::Invalid("group pool page size".into()));}
            entry.1+=plan.count()?;
            if let Some((first,ids))=plan.read_pages.uniform_parts() {
                let slice: &[u64] = ids;
                match entry.2.entry(template(first,&plan.target)) {
                    std::collections::hash_map::Entry::Vacant(vacant) => {
                        let unique = *unique_slices.entry((slice.as_ptr(), slice.len())).or_insert_with(|| {
                            let mut set = HashSet::with_capacity_and_hasher(slice.len(), ahash::RandomState::default());
                            set.extend(slice.iter().copied());
                            set.len()
                        });
                        vacant.insert(ReaderIds::Borrowed { ids: slice, unique });
                    }
                    std::collections::hash_map::Entry::Occupied(mut occupied) => {
                        occupied.get_mut().extend_slice(slice);
                    }
                }
            } else if let Some(first)=plan.read_pages.expanded_rows().unwrap_or(&[]).first().filter(|first|plan.read_pages.expanded_rows().unwrap_or(&[]).iter().all(|page|
                (&page.parameter,&page.revision,&page.schema,&page.component)==(&first.parameter,&first.revision,&first.schema,&first.component))) {
                let rows = plan.read_pages.expanded_rows().unwrap_or(&[]);
                let set = entry.2.entry(template(first,&plan.target))
                    .or_insert_with(||ReaderIds::Owned(HashSet::with_capacity_and_hasher(rows.len(), ahash::RandomState::default())))
                    .into_owned();
                set.extend(rows.iter().map(|page|page.page_id));
            } else {
                for page in plan.read_pages.expanded_rows().unwrap_or(&[]) {
                    entry.2.entry(template(page,&plan.target))
                        .or_insert_with(||ReaderIds::Owned(HashSet::with_hasher(ahash::RandomState::default())))
                        .insert(page.page_id);
                }
            }
            for (page,key) in &plan.cow_sources {
                let entry=pools.entry(&key.location).or_insert_with(||(plan.page_bytes,0,HashMap::default()));
                if entry.0!=plan.page_bytes {return Err(DataFlowError::Invalid("group source page size".into()));}
                entry.2.entry(template(page,key))
                    .or_insert_with(||ReaderIds::Owned(HashSet::with_hasher(ahash::RandomState::default())))
                    .insert(page.page_id);
            }
        }
        Ok(AllocationFootprint(pools.into_iter().map(|(location,(bytes,writes,readers))|
            (location.clone(),bytes,writes+readers.values().map(ReaderIds::len).sum::<usize>())).collect()))
    }
}

// Factor repeated immutable source templates without changing canonical source
// inspection: every unique (PageIdentity, ReplicaKey) is checked at its original
// first visit, and every occurrence still validates its expected byte size.
impl AllocationGroup {
    pub(crate) fn inspect_sources(&self,store:&super::replicas::ReplicaStore)->Result<usize> {
        self.inspect_sources_with(|page,key|store.ready_bytes(page,key))
    }
    pub(crate) fn inspect_sources_with(&self,mut ready:impl FnMut(&PageIdentity,&ReplicaKey)->Result<usize>)->Result<usize> {
        self.inspect_sources_prepared(|_|(),|page,key,_|ready(page,key))
    }
    /// Prepare namespace-only lookup metadata once at the existing template
    /// boundary. Every unique source still invokes `ready` in original order,
    /// and duplicate occurrences still check their expected byte size.
    pub(crate) fn inspect_sources_prepared<C>(&self,mut prepare:impl FnMut(SourceTemplate<'_>)->C,
        mut ready:impl FnMut(&PageIdentity,&ReplicaKey,&C)->Result<usize>)->Result<usize> {
        fn inspect<C>(page:&PageIdentity,key:&ReplicaKey,expected:usize,context:&C,sizes:&mut HashMap<u64,usize,ahash::RandomState>,
            ready:&mut impl FnMut(&PageIdentity,&ReplicaKey,&C)->Result<usize>)->Result<()> {
            let actual=match sizes.entry(page.page_id) {
                std::collections::hash_map::Entry::Occupied(entry)=>*entry.get(),
                std::collections::hash_map::Entry::Vacant(entry)=>*entry.insert(ready(page,key,context)?)};
            if actual!=expected {return Err(DataFlowError::Invalid("allocation source page size".into()));}Ok(())
        }
        let mut groups:HashMap<SourceTemplate<'_>,(C,HashMap<u64,usize,ahash::RandomState>),ahash::RandomState>=HashMap::default();
        for branch in &self.branches {
            let plan=&branch.plan;
            if let Some((first,ids))=plan.read_pages.uniform_parts() {
                let template=SourceTemplate::new(first,&plan.target);
                let (context,sizes)=groups.entry(template).or_insert_with(||(prepare(template),HashMap::with_capacity_and_hasher(ids.len(),Default::default())));
                plan.read_pages.visit(|page|inspect(page,&plan.target,plan.page_bytes,context,sizes,&mut ready))?;
            } else if let Some(first)=plan.read_pages.expanded_rows().unwrap_or(&[]).first().filter(|first|
                plan.read_pages.expanded_rows().unwrap_or(&[]).iter().all(|page|(&page.parameter,&page.revision,&page.schema,&page.component)==(&first.parameter,&first.revision,&first.schema,&first.component))) {
                let template=SourceTemplate::new(first,&plan.target);
                let (context,sizes)=groups.entry(template).or_insert_with(||(prepare(template),HashMap::default()));
                for page in plan.read_pages.expanded_rows().unwrap_or(&[]) {inspect(page,&plan.target,plan.page_bytes,context,sizes,&mut ready)?;}
            } else {
                for page in plan.read_pages.expanded_rows().unwrap_or(&[]) {
                    let template=SourceTemplate::new(page,&plan.target);
                    let (context,sizes)=groups.entry(template).or_insert_with(||(prepare(template),HashMap::default()));
                    inspect(page,&plan.target,plan.page_bytes,context,sizes,&mut ready)?;
                }
            }
            for (page,key) in &plan.cow_sources {
                let template=SourceTemplate::new(page,key);
                let (context,sizes)=groups.entry(template).or_insert_with(||(prepare(template),HashMap::default()));
                inspect(page,key,plan.page_bytes,context,sizes,&mut ready)?;
            }
        }
        Ok(groups.values().map(|(_,sizes)|sizes.len()).sum())
    }
}

#[cfg(test)]
mod source_inspection_tests {
    use super::*;
    use super::super::{allocation_plan::AllocationPlan,local_transport::LocalTransport};
    use crate::memory::{StorageMedium,FileDurability};
    use std::{sync::Arc,time::Instant};
    fn page(component:&str,id:u64)->PageIdentity {PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:component.into(),page_id:id}}
    fn key(pool:&str)->ReplicaKey {ReplicaKey {layout:"layout".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
    fn plan(reads:Vec<PageIdentity>,key:ReplicaKey,cows:Vec<(PageIdentity,ReplicaKey)>)->AllocationGroup {
        AllocationGroup::from(AllocationPlan {target:key,page_bytes:8,read_pages:reads.into(),cow_sources:cows,scratch_pages:1, cow_copy_bytes: Vec::new()})
    }
    fn original(group:&AllocationGroup,mut ready:impl FnMut(&PageIdentity,&ReplicaKey)->Result<usize>)->Result<usize> {
        let mut inspected=HashMap::new();
        for branch in &group.branches {
            let plan=&branch.plan;
            for (page,key) in plan.read_pages.as_slice().iter().map(|page|(page,&plan.target)).chain(plan.cow_sources.iter().map(|(page,key)|(page,key))) {
                let bytes=match inspected.entry((page,key)) {
                    std::collections::hash_map::Entry::Occupied(entry)=>*entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry)=>*entry.insert(ready(page,key)?)};
                if bytes!=plan.page_bytes {return Err(DataFlowError::Invalid("allocation source page size".into()));}
            }
        }
        Ok(inspected.len())
    }
    #[test]
    fn factored_sources_preserve_first_inspection_order_duplicates_and_every_expected_size() {
        let mut group=plan(vec![page("a",2),page("a",1),page("a",2)],key("x"),vec![(page("a",1),key("x")),(page("b",2),key("y"))]);
        let mut mixed=group.branches[0].clone();mixed.branch=1;
        mixed.plan.read_pages=vec![page("b",3),page("a",2),page("a",2)].into();group.branches.push(mixed);
        for field in 0..3 {
            let mut distinct=group.branches[0].clone();distinct.branch=field+2;distinct.plan.cow_sources.clear();
            let mut source=page("a",2);
            match field {0=>source.parameter="other-parameter".into(),1=>source.revision="other-revision".into(),_=>source.schema="other-schema".into()};
            distinct.plan.read_pages=vec![source].into();group.branches.push(distinct);
        }
        for failure in [None,Some(1),Some(3)] {
            let mut previous=Vec::new();let mut factored=Vec::new();
            let ready=|seen:&mut Vec<_>,p:&PageIdentity,k:&ReplicaKey| {
                seen.push((p.clone(),k.clone()));
                if failure==Some(p.page_id) {Err(DataFlowError::Busy("source not Ready".into()))} else {Ok(8)}
            };
            let old=original(&group,|p,k|ready(&mut previous,p,k));
            let new=group.inspect_sources_with(|p,k|ready(&mut factored,p,k));
            assert_eq!(old.map_err(|e|e.to_string()),new.map_err(|e|e.to_string()));assert_eq!(previous,factored);
        }
        // A later duplicate with a different expected schema size must still fail.
        group.branches[1].plan.read_pages=vec![page("a",2)].into();group.branches[1].plan.cow_sources.clear();
        group.branches[1].plan.page_bytes=16;
        assert_eq!(original(&group,|_,_|Ok(8)).unwrap_err().to_string(),group.inspect_sources_with(|_,_|Ok(8)).unwrap_err().to_string());
        let only_cow=plan(vec![],key("x"),vec![(page("a",9),key("y")),(page("a",9),key("y"))]);
        assert_eq!(only_cow.inspect_sources_with(|_,_|Ok(8)).unwrap(),1);
    }
    #[test]
    fn prepared_source_templates_preserve_namespace_first_visit_and_error_order() {
        let mut group=plan(vec![page("a",2),page("a",1),page("a",2)],key("x"),vec![(page("a",1),key("x")),(page("b",3),key("y"))]);
        for field in 0..5 {
            let mut branch=group.branches[0].clone();branch.branch=field+1;branch.plan.cow_sources.clear();
            let mut distinct=page("a",2);
            match field {0=>distinct.parameter="parameter2".into(),1=>distinct.revision="revision2".into(),2=>distinct.schema="schema2".into(),3=>distinct.component="component2".into(),_=>branch.plan.target.layout="layout2".into()};
            branch.plan.read_pages=vec![distinct,page("a",1)].into();group.branches.push(branch);
        }
        let identity=|p:&PageIdentity,k:&ReplicaKey|(p.parameter.to_string(),p.revision.to_string(),p.schema.to_string(),p.component.to_string(),k.clone());
        for failure in [None,Some(1),Some(3)] {
            let mut old_order=Vec::new();let mut new_order=Vec::new();let mut prepared=Vec::new();
            let old=original(&group,|page,key| {old_order.push((page.clone(),key.clone()));if failure==Some(page.page_id) {Err(DataFlowError::Busy("not ready".into()))}else{Ok(8)}});
            let new=group.inspect_sources_prepared(|template| {
                let metadata=(template.parameter.to_string(),template.revision.to_string(),template.schema.to_string(),template.component.to_string(),template.target.clone());
                assert!(!prepared.contains(&metadata),"template preparation must happen once");prepared.push(metadata.clone());metadata
            },|page,key,metadata| {
                assert_eq!(&identity(page,key),metadata);new_order.push((page.clone(),key.clone()));
                if failure==Some(page.page_id) {Err(DataFlowError::Busy("not ready".into()))}else{Ok(8)}
            });
            assert_eq!(old.map_err(|e|e.to_string()),new.map_err(|e|e.to_string()));assert_eq!(old_order,new_order);
        }
        let mut duplicate=group.branches[0].clone();duplicate.branch=99;duplicate.plan.page_bytes=16;group.branches.push(duplicate);
        assert_eq!(original(&group,|_,_|Ok(8)).unwrap_err().to_string(),group.inspect_sources_prepared(|_|(),|_,_,_|Ok(8)).unwrap_err().to_string());
    }
    #[test]
    fn factored_inspection_checks_real_host_file_ready_and_evicted_sources() {
        for file in [false,true] {
            let dir=tempfile::tempdir().unwrap();let transport=Arc::new(LocalTransport::default());let mut target=key("source");
            if file {target.location.storage=StorageMedium::File {volume:"source".into()};
                transport.register_file_location(target.location.clone(),&dir.path().join("pages"),8,8,FileDurability::SyncData).unwrap();
            } else {transport.register_location(target.location.clone(),8,8).unwrap();}
            let store=Arc::new(super::super::replicas::ReplicaStore::new(transport));for id in [1,2] {drop(omni_native_runtime::task::block_on(store.initialize(&page("a",id),&target,&[4;8])).unwrap());}
            let group=plan(vec![page("a",2),page("a",1),page("a",2)],target.clone(),vec![(page("a",1),target.clone())]);
            assert_eq!(group.inspect_sources(&store).unwrap(),2);assert_eq!(original(&group,|p,k|store.ready_bytes(p,k)).unwrap(),2);
            omni_native_runtime::task::block_on(store.evict(&page("a",1),&target)).unwrap();
            assert_eq!(original(&group,|p,k|store.ready_bytes(p,k)).unwrap_err().to_string(),group.inspect_sources(&store).unwrap_err().to_string());
        }
    }
    #[test]
    #[ignore = "actual MM source inspection local ABBA cost"]
    fn source_inspection_template_local_cost() {
        let transport=Arc::new(LocalTransport::default());let store=Arc::new(super::super::replicas::ReplicaStore::new(transport.clone()));let mut branches=Vec::new();
        for component in 0..27 {
            let component=format!("component-{component}");let target=key(&component);transport.register_location(target.location.clone(),960,8).unwrap();
            let pages=(0..960).map(|id|page(&component,id)).collect::<Vec<_>>();
            for p in &pages {drop(omni_native_runtime::task::block_on(store.initialize(p,&target,&[7;8])).unwrap());}
            branches.push(AllocationBranch {branch:branches.len() as u64,plan:AllocationPlan {target,page_bytes:8,read_pages:pages.into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}});
        }
        let group=AllocationGroup {branches,aligned:false,persistent_workspace:false,reuse:None};
        let concurrency=std::env::var("INSPECT_BENCH_CONCURRENCY").map(|v|v.parse::<usize>().unwrap()).unwrap_or(1);assert!((1..=128).contains(&concurrency));
        let iterations=if concurrency==1 {16} else {1};
        let policy_revisit=std::env::var("INSPECT_BENCH_POLICY_REVISIT").as_deref()==Ok("1");
        for round in 0..7 {
            let measure=|factored:bool| {
                let start=Instant::now();let barrier=std::sync::Barrier::new(concurrency);
                let (cpu,task_wall)=std::thread::scope(|threads| {
                    let barrier=&barrier;let store=&store;let group=&group;let mut tasks=Vec::new();
                    for _ in 0..concurrency {tasks.push(threads.spawn(move || {
                        barrier.wait();let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
                        for _ in 0..iterations {
                            let count=if policy_revisit {
                                // Same production template dedup on both sides;
                                // only the old/new source lookup is different.
                                group.inspect_sources_with(|p,k|if factored {store.ready_bytes(p,k)} else {store.ready_bytes_with_repeated_policy(p,k)})
                            } else if factored {group.inspect_sources(store)} else {original(group,|p,k|store.ready_bytes(p,k))}.unwrap();assert_eq!(count,27*960);
                        }
                        ((crate::util::thread_cpu_ns()-cpu) as f64/1e6,began.elapsed().as_secs_f64()*1000.)
                    }));}
                    tasks.into_iter().map(|task|task.join().unwrap()).fold((0.,0.),|(cpu,wall),(c,w)|(cpu+c,wall+w))
                });
                let operations=(concurrency*iterations) as f64;
                (start.elapsed().as_secs_f64()*1000./operations,cpu/operations,task_wall/operations)
            };
            let (old,new)=if round%2==0 {(measure(false),measure(true))} else {let new=measure(true);(measure(false),new)};
            let experiment=if policy_revisit {"source_inspection_policy"} else {"source_inspection_template"};
            eprintln!("{experiment} round={round} concurrency={concurrency} sources={} original_amortized_wall_ms={:.6} factored_amortized_wall_ms={:.6} original_cpu_ms={:.6} factored_cpu_ms={:.6} original_task_wall_ms={:.6} factored_task_wall_ms={:.6}",27*960,old.0,new.0,old.1,new.1,old.2,new.2);
        }
    }
}

#[cfg(test)]
impl AllocationGroup {
    fn footprint_original<'a>(&'a self,pinned:impl IntoIterator<Item=(&'a PageIdentity,&'a ReplicaKey,usize)>)->Result<AllocationFootprint> {
        self.counts()?;
        // All live sources must coexist with ALL branches' writes, including
        // a source in another branch's target pool. Dedup by physical identity.
        type Footprint<'a> = (usize, usize, HashSet<(&'a PageIdentity, &'a ReplicaKey)>);
        let mut pools:HashMap<&Location, Footprint<'_>> = HashMap::new();
        for (page,key,bytes) in pinned {
            let entry=pools.entry(&key.location).or_insert((bytes,0,HashSet::new()));
            if entry.0!=bytes {return Err(DataFlowError::Invalid("snapshot pool page size".into()));}
            entry.2.insert((page,key));
        }
        for branch in &self.branches {
            let plan = &branch.plan;
            let entry = pools.entry(&plan.target.location).or_insert((plan.page_bytes,0,HashSet::new()));
            if entry.0 != plan.page_bytes { return Err(DataFlowError::Invalid("group pool page size".into())); }
            entry.1 += plan.count()?;
            entry.2.extend(plan.read_pages.as_slice().iter().map(|p| (p,&plan.target)));
            for (page,key) in &plan.cow_sources {
                let entry = pools.entry(&key.location).or_insert((plan.page_bytes,0,HashSet::new()));
                if entry.0 != plan.page_bytes { return Err(DataFlowError::Invalid("group source page size".into())); }
                entry.2.insert((page,key));
            }
        }
        Ok(AllocationFootprint(pools.into_iter().map(|(location,(bytes,writes,readers))|
            (location.clone(),bytes,writes+readers.len())).collect()))
    }
}

#[cfg(test)]
mod footprint_template_tests {
    use super::*;
    use crate::memory::StorageMedium;
    use std::{sync::{Arc,Barrier},time::Instant,hint::black_box};
    fn key(pool:usize,layout:usize)->ReplicaKey {ReplicaKey {layout:format!("layout-{layout}"),location:Location {
        endpoint:"local".into(),epoch:1,pool:format!("pool-{pool}"),storage:if pool%2==0 {StorageMedium::Host {numa:None,pinned:false}}
            else {StorageMedium::File {volume:"test".into()}}}}}
    fn page(namespace:usize,component:usize,id:u64)->PageIdentity {PageIdentity {parameter:format!("parameter-{}",namespace%2).into(),
        revision:format!("revision-{}",namespace%3).into(),schema:format!("schema-{}",namespace%5).into(),
        component:format!("component-{component}").into(),page_id:id}}
    fn normalized(value:Result<AllocationFootprint>)->std::result::Result<std::collections::BTreeMap<String,(usize,usize)>,String> {
        value.map(|value|value.0.into_iter().map(|(location,bytes,count)|(serde_json::to_string(&location).unwrap(),(bytes,count))).collect())
            .map_err(|error|error.to_string())
    }
    #[test]
    fn footprint_templates_preserve_full_union_across_pins_layouts_and_heterogeneous_namespaces() {
        for case in 0..96 {
            let group=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,
                branches:(0..1+case%6).map(|branch| {
                    let target=key(branch%3,(branch+case)%2);
                    let reads=(0..9+case%7).map(|index|page(if case%2==0 {case} else {case+index},branch%3,(index%8) as u64)).collect::<Vec<_>>();
                    AllocationBranch {branch:branch as u64,plan:AllocationPlan {target:target.clone(),page_bytes:8,
                        cow_sources:vec![(reads[0].clone(),target),(page(case+1,branch%3,0),key((branch+1)%4,(branch+case)%2))],
                        read_pages:reads.into(),scratch_pages:1+case%3, cow_copy_bytes: Vec::new()}}
                }).collect()};
            group.counts().unwrap();
            let mut pinned=group.branches.iter().flat_map(|branch|branch.plan.read_pages.as_slice().iter().take(3)
                .map(|page|(page.clone(),branch.plan.target.clone(),8))).collect::<Vec<_>>();
            pinned.push((page(case,99,0),key(7,1),8));pinned.push(pinned[0].clone());
            let check=|group:&AllocationGroup,pinned:&[(PageIdentity,ReplicaKey,usize)]| {
                assert_eq!(normalized(group.footprint_original(pinned.iter().map(|(p,k,b)|(p,k,*b)))),
                    normalized(group.footprint_with(pinned.iter().map(|(p,k,b)|(p,k,*b)))),"case={case}");
            };
            check(&group,&pinned);
            normalized(group.footprint_with(pinned.iter().map(|(p,k,b)|(p,k,*b)))).unwrap();
            let mut invalid=group.clone();invalid.branches[0].plan.cow_sources[0].1.layout="incompatible".into();check(&invalid,&pinned);
            let mut invalid=group.clone();invalid.branches[0].plan.page_bytes=9;check(&invalid,&pinned);
            let mut invalid=group.clone();invalid.branches.push(invalid.branches[0].clone());check(&invalid,&pinned);
            pinned.last_mut().unwrap().2=9;check(&group,&pinned);
        }
        let mut first=page(0,0,1);let target=key(0,0);
        let mut identities=vec![first.clone()];
        first.parameter="other".into();identities.push(first.clone());
        first.revision="other".into();identities.push(first.clone());
        first.schema="other".into();identities.push(first.clone());
        first.component="other".into();identities.push(first.clone());
        first.page_id=2;identities.push(first);
        let mut alternate=target.clone();alternate.layout="other".into();
        let group=AllocationGroup::from(AllocationPlan {target:target.clone(),page_bytes:8,read_pages:identities.clone().into(),
            cow_sources:vec![(identities[0].clone(),target)],scratch_pages:1, cow_copy_bytes: Vec::new()});
        group.counts().unwrap();
        let pinned=[(identities[0].clone(),alternate,8)];
        let footprint=group.footprint_with(pinned.iter().map(|(p,k,b)|(p,k,*b))).unwrap();
        assert_eq!(normalized(group.footprint_original(pinned.iter().map(|(p,k,b)|(p,k,*b)))),
            normalized(group.footprint_with(pinned.iter().map(|(p,k,b)|(p,k,*b)))));
        assert_eq!(footprint.0.len(),1);assert_eq!(footprint.0[0].2,9,"six namespaces, alternate layout, one COW and one scratch write");
    }
    fn geometry(width:usize,pages:usize)->AllocationGroup {
        AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:(0..width).map(|component| {
            let target=key(component,0);AllocationBranch {branch:component as u64,plan:AllocationPlan {target:target.clone(),page_bytes:8,
                read_pages:(0..pages).map(|id|page(0,component,id as u64)).collect(),cow_sources:vec![(page(0,component,0),target)],scratch_pages:1,cow_copy_bytes:Vec::new()}}
        }).collect()}
    }
    #[test]
    #[ignore="explicit production first footprint construction versus exact full-descriptor union CPU AB"]
    fn footprint_template_local_cost() {
        let concurrency=std::env::var("FOOTPRINT_TEMPLATE_CONCURRENCY").map(|v|v.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=8).contains(&concurrency));
        for (width,pages) in [(2,128),(8,256),(27,960)] {
            let plans=(0..concurrency).map(|_|geometry(width,pages)).collect::<Vec<_>>();
            for round in 0..7 {for factored in if round%2==0 {[false,true]} else {[true,false]} {
                let barrier=Barrier::new(concurrency);
                let values=std::thread::scope(|threads| {
                    plans.iter().map(|plan| {let barrier=&barrier;threads.spawn(move|| {
                        barrier.wait();let cpu=crate::util::thread_cpu_ns();let at=Instant::now();
                        let result=if factored {plan.footprint_with(std::iter::empty())} else {plan.footprint_original(std::iter::empty())};
                        let result=black_box(result).unwrap();
                        let cpu=(crate::util::thread_cpu_ns()-cpu) as f64/1e6;let wall=at.elapsed().as_secs_f64()*1000.;
                        assert_eq!(result.0.iter().map(|entry|entry.2).sum::<usize>(),width*(pages+2));(cpu,wall)
                    })}).collect::<Vec<_>>().into_iter().map(|thread|thread.join().unwrap()).collect::<Vec<_>>()
                });
                eprintln!("footprint_template independent_requests=true width={width} pages={pages} concurrency={concurrency} round={round} factored={factored} cpu_ms={:.6} task_wall_ms={:.6}",
                    values.iter().map(|v|v.0).sum::<f64>()/concurrency as f64,values.iter().map(|v|v.1).sum::<f64>()/concurrency as f64);
            }}
        }
    }
}

#[cfg(test)]
mod compact_selection_tests {
    use super::*;
    use super::super::allocation_plan::ReadPages;
    use std::sync::Arc;
    fn page(component:usize,id:u64)->PageIdentity {PageIdentity {parameter:"resource".into(),revision:"rev".into(),
        schema:"schema".into(),component:format!("field-{component}").into(),page_id:id}}
    fn key(component:usize)->ReplicaKey {ReplicaKey {layout:format!("layout-{component}"),location:Location {
        endpoint:"local".into(),epoch:1,pool:format!("pool-{component}"),storage:if component%2==0 {
            crate::memory::StorageMedium::Host {numa:None,pinned:false}}else{crate::memory::StorageMedium::File {volume:"test".into()}}}}}
    fn normalized(value:AllocationFootprint)->Vec<(String,usize,usize)> {
        let mut rows=value.0.into_iter().map(|(location,bytes,pages)|(serde_json::to_string(&location).unwrap(),bytes,pages)).collect::<Vec<_>>();
        rows.sort();rows
    }
    #[test]
    fn compact_consumers_preserve_protection_footprint_first_position_and_source_order() {
        for width in [1,3,27] {for ids in [vec![],vec![7,2,7,0,u64::MAX],(0..960).rev().collect()] {
            let ids:Arc<[u64]>=ids.into();
            let compact=AllocationGroup {aligned:width>1,persistent_workspace:false,reuse:None,
                branches:(0..width).map(|index| {
                    let mut template=page(index,0);
                    // Equal numeric IDs in other namespaces remain independent.
                    if index%3==2 {template.revision="other-revision".into();}
                    AllocationBranch {branch:index as u64,plan:AllocationPlan {target:key(index),page_bytes:8,
                        read_pages:ReadPages::uniform(template.clone(),ids.clone()),
                        cow_sources:vec![(PageIdentity {page_id:23,..template},key(index))],scratch_pages:1,cow_copy_bytes:Vec::new()}}
                }).collect()};
            let mut original=compact.clone();
            for branch in &mut original.branches {branch.plan.read_pages=branch.plan.read_pages.expand().into();}
            let mut expected=HashSet::new();
            for branch in &original.branches {for page in branch.plan.read_pages.as_slice().iter().chain(branch.plan.cow_sources.iter().map(|(page,_)|page)) {
                expected.insert(page.logical_key());
            }}
            let mut actual=HashSet::new();compact.extend_logical_protection(&mut actual);assert_eq!(actual,expected);
            assert_eq!(normalized(compact.footprint_with(std::iter::empty()).unwrap()),normalized(original.footprint_with(std::iter::empty()).unwrap()));
            let inspect=|plan:&AllocationGroup| {
                let mut order=Vec::new();let count=plan.inspect_sources_with(|page,key| {order.push((page.clone(),key.clone()));Ok(8)}).unwrap();(count,order)
            };
            assert_eq!(inspect(&compact),inspect(&original));
            for branch in &original.branches {for page in branch.plan.read_pages.as_slice() {
                assert_eq!(compact.read_position(page,&branch.plan.target),original.read_position(page,&branch.plan.target));
            }}
            assert_eq!(serde_json::to_vec(&compact).unwrap(),serde_json::to_vec(&original).unwrap());
            assert!(compact.branches.iter().all(|branch|!branch.plan.read_pages.is_materialized()),"production consumers must not expand uniform reads");
            // A mixed namespace/component fallback remains semantically exact.
            let mut mixed=compact.clone();let branch=&mut mixed.branches[0];
            branch.plan.read_pages=vec![page(0,7),page(1,7),PageIdentity {revision:"other".into(),..page(0,7)}].into();
            let mut protected=HashSet::new();mixed.extend_logical_protection(&mut protected);
            for page in mixed.branches[0].plan.read_pages.as_slice() {assert!(protected.contains(&page.logical_key()));}
        }}
    }
}
