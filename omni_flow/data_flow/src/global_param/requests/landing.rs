//! Physical destinations borrowed from an existing request allocation. This
//! capability neither allocates slots nor publishes a new cache replica.
use super::*;
use crate::memory::Allocation;

pub struct RequestLandingTargets {
    // Release IO protection before the original allocation group.
    io:RequestIoRetention,
    group: crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup>,
    // Validated original branch position, slot index and read-only selection.
    // Layout, allocation and cached identity remain in the original group.
    selected: Vec<(usize,usize,bool)>,
    identities: Vec<PageIdentity>,
}

impl crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup> {
    /// Only the original writer admission may call this after checking its
    /// participant/branch/index coverage. Physical slot numbers are not input.
    pub(crate) fn prepare_landing_targets(
        &self, scope: &Arc<RequestScope>,
        selected: &[(PageIdentity, u64, usize)],
    ) -> Result<RequestLandingTargets> {
        for (page,_,_) in selected {page.validate()?;}
        let mut targets=self.prepare_mixed_landing_targets(scope,selected.iter().map(|(_,branch,index)|(*branch,*index,false)))?;
        targets.identities=selected.iter().map(|(page,_,_)|page.clone()).collect();
        Ok(targets)
    }
    /// Physical grant authorization is independent of canonical cache identity.
    pub(crate) fn prepare_private_landing_targets(&self,scope:&Arc<RequestScope>,selected:&[(u64,usize)])->Result<RequestLandingTargets> {
        self.prepare_mixed_landing_targets(scope,selected.iter().map(|(branch,index)|(*branch,*index,false)))
    }
    pub(crate) fn prepare_mixed_landing_targets(&self,scope:&Arc<RequestScope>,selected:impl ExactSizeIterator<Item=(u64,usize,bool)>)->Result<RequestLandingTargets> {
        scope.check()?;
        if !Arc::ptr_eq(&self.scope,scope) || selected.len()==0 || selected.len()>65536 {
            return Err(DataFlowError::Invalid("request landing scope/coverage".into()));
        }
        let mut seen = HashSet::new();
        let mut indices = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        let mut positions = Vec::with_capacity(selected.len());
        let mut retained_reads=Vec::new();let mut coordinates=HashSet::new();
        for (branch, index, readonly) in selected {
            if !seen.insert((branch, index, readonly)) {
                return Err(DataFlowError::Invalid("overlapping request landing targets".into()));
            }
            let branch_position=self.branches.iter().position(|(id,_)|*id==branch)
                .ok_or_else(||DataFlowError::Invalid("request landing branch".into()))?;
            let allocation=&self.branches[branch_position].1;
            positions.push((branch_position,index,readonly));
            let position=if readonly {allocation.canonical_read_position(index)?} else {allocation.canonical_write_position(index)?};
            if let Some(position)=position {if !coordinates.insert((branch,position)) {return Err(DataFlowError::Invalid("overlapping landing logical positions".into()));}}
            if readonly {
                let lease=allocation.reads.ref_at(index).ok_or_else(||DataFlowError::Invalid("landing readonly index".into()))?;
                allocation.read_identity(index).ok_or_else(||DataFlowError::Stale("landing read identity absent".into()))?;
                retained_reads.push(lease);continue;
            }
            allocation.allocations()?.get(index)
                .ok_or_else(|| DataFlowError::Invalid("request landing private index".into()))?;
            indices.entry(branch_position).or_default().push(index);
        }
        let mut retention = Vec::with_capacity(indices.len());
        for (branch, indices) in indices {
            let allocation=&self.branches[branch].1;
            retention.push(allocation.writes.retain_request_range(allocation.range.clone(), &indices)?);
        }
        Ok(RequestLandingTargets {io:RequestIoRetention::new(retention,retained_reads),group:self.clone(),selected:positions,identities:vec![]})
    }
}

impl RequestLandingTargets {
    pub(crate) fn validate(&self, scope:&Arc<RequestScope>, rows:&[(PageIdentity,ReplicaKey,usize)]) -> Result<()> {
        scope.check()?;
        if !Arc::ptr_eq(&self.group.scope,scope) || rows.len()!=self.selected.len() || self.identities.len()!=rows.len() {
            return Err(DataFlowError::Invalid("request landing materialization coverage".into()));
        }
        // One transient borrowed index replaces the per-input full scan. Remove
        // each match to prove exact coverage, including duplicate rejection.
        // This is not a second allocation or reference inventory.
        let mut expected=HashMap::with_capacity(rows.len());
        for (page,(key,allocation)) in self.identities.iter().zip(self.physical_targets()) {
            if expected.insert((page,key),allocation.bytes).is_some() {
                return Err(DataFlowError::Invalid("request landing has duplicate granted identities".into()));
            }
        }
        for (page,key,bytes) in rows {
            if expected.remove(&(page,key))!=Some(*bytes) {
                return Err(DataFlowError::Invalid("request landing requires exact granted page extents".into()));
            }
        }
        Ok(())
    }
    pub(crate) fn targets(&self)->Result<impl ExactSizeIterator<Item=(&PageIdentity,&ReplicaKey,&Allocation)>> {
        if self.identities.len()!=self.selected.len() {return Err(DataFlowError::Invalid("private landing has no canonical identity".into()));}
        Ok(self.identities.iter().zip(self.physical_targets()).map(|(page,(key,allocation))|(page,key,allocation)))
    }
    pub(crate) fn reused_identity(&self,index:usize)->Option<&PageIdentity> {
        let &(branch,slot,readonly)=self.selected.get(index)?;
        if readonly {self.group.branches[branch].1.read_identity(slot)} else {None}
    }
    pub(crate) fn physical_targets(&self)->impl ExactSizeIterator<Item=(&ReplicaKey,&Allocation)>+DoubleEndedIterator {
        self.selected.iter().map(|&(branch,index,readonly)| {
            let allocation=&self.group.branches[branch].1;
            if readonly {
                let lease=allocation.reads.lease_at(index).expect("validated landing read lease");
                (lease.replica_key(),lease.allocation())
            } else {
                (&allocation.target,&allocation.writes.descriptors()[allocation.range.start+index])
            }
        })
    }
    pub(crate) fn check_scope(&self,scope:&Arc<RequestScope>)->Result<()> {
        scope.check()?;
        if !Arc::ptr_eq(&self.group.scope,scope) {return Err(DataFlowError::Stale("private landing scope differs".into()));}
        Ok(())
    }
    pub(crate) fn retain_sources(&mut self,sources:impl IntoIterator<Item=Arc<ReplicaLease>>) {self.io.copy_sources.extend(sources);}
    pub(crate) fn retain_source_leases(&mut self,sources:impl IntoIterator<Item=crate::global_param::replicas::SourceLease>) {self.io.source_leases.extend(sources);}
    pub(crate) fn arm(&mut self)->Result<()> {
        self.group.scope.check()?;
        self.io.arm()
    }
    pub(crate) fn fenced(&mut self) {self.io.fenced();}
    pub(crate) fn finish(&self)->Result<()> {
        self.group.scope.check()?;
        if !self.io.safe {return Err(DataFlowError::Quarantined("request landing IO not fenced".into()));}
        self.io.validate_read()?;
        // Source admission was checked when pinned. Revalidate once at handoff,
        // not once per bounded copy wave over the entire source collection.
        for source in &self.io.copy_sources {source.validate_read()?;}
        Ok(())
    }
}

#[cfg(test)]
mod selection_validation_tests {
    use super::*;
    use crate::{Transport,global_param::{local_transport::LocalTransport,replicas::AllocationPlan},
        lifecycle::OwnerToken,memory::{Location,StorageMedium}};
    struct Fixture {
        backend:Arc<LocalTransport>,refs:Arc<GlobalRequestRefs>,scope:Arc<RequestScope>,
        group:crate::global_param::request_refs::AllocationBorrow<PreparedAllocationGroup>,targets:RequestLandingTargets,key:ReplicaKey,
        rows:Vec<(PageIdentity,ReplicaKey,usize)>,_directory:tempfile::TempDir,
    }
    impl Fixture {
        fn new(count:usize,file:bool)->Self {
            let directory=tempfile::tempdir().unwrap();let backend=Arc::new(LocalTransport::default());
            let key=ReplicaKey {layout:"complete".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"landing-validation".into(),
                storage:if file {StorageMedium::File {volume:"test".into()}} else {StorageMedium::Host {numa:None,pinned:false}}}};
            if file {backend.register_temporary_file_location(key.location.clone(),directory.path(),count,8,crate::global_param::FileDurability::SyncData).unwrap();}
            else {backend.register_location(key.location.clone(),count,8).unwrap();}
            let store=Arc::new(ReplicaStore::new(backend.clone()));
            let refs=Arc::new(GlobalRequestRefs::new(1,count.max(16),store).unwrap());
            let owner=OwnerToken {epoch:1,id:1};let closed=Arc::new(AtomicBool::new(false));
            refs.bind_owner(owner,closed.clone()).unwrap();let scope=Arc::new(RequestScope::new(owner,1,closed));
            let group=refs.prepare_allocation_group(&scope,1,AllocationPlan {target:key.clone(),page_bytes:8,
                read_pages:vec![].into(),cow_sources:vec![],scratch_pages:count, cow_copy_bytes: Vec::new()}.into()).unwrap();
            let selected=(0..count).map(|index|(PageIdentity {parameter:"parameter".into(),revision:"r".into(),schema:"s".into(),
                component:"component".into(),page_id:index as u64},0,index)).collect::<Vec<_>>();
            let targets=group.prepare_landing_targets(&scope,&selected).unwrap();
            let rows=selected.into_iter().map(|(page,_,_)|(page,key.clone(),8)).collect();
            Self {backend,refs,scope,group,targets,key,rows,_directory:directory}
        }
        fn finish(self) {
            let Self {backend,refs,scope,group,targets,key,rows,_directory}=self;
            scope.cancel();refs.release_request(scope.owner(),scope.request()).unwrap();drop(targets);drop(group);
            assert_eq!(backend.pool_usage(&key.location).unwrap().available,rows.len());
        }
    }
    #[test]
    fn landing_validation_accepts_permutations_and_rejects_every_mismatch_without_consuming_grant() {
        for file in [false,true] {
            let f=Fixture::new(8,file);let mut rows=f.rows.clone();rows.reverse();
            f.targets.validate(&f.scope,&rows).unwrap();
            for field in 0..8 {
                let mut wrong=rows.clone();
                match field {
                    0=>wrong.pop().map(|_|()).unwrap(),
                    1=>wrong[0]=wrong[1].clone(),
                    2=>wrong[0].2+=1,
                    3=>wrong[0].0.page_id=999,
                    4=>wrong[0].0.parameter="other".into(),
                    5=>wrong[0].0.component="other".into(),
                    6=>wrong[0].1.layout="other".into(),
                    _=>wrong[0].1.location.pool="other".into(),
                }
                assert!(f.targets.validate(&f.scope,&wrong).is_err(),"field {field}");
                f.targets.validate(&f.scope,&rows).unwrap();
            }
            let duplicate=f.group.prepare_landing_targets(&f.scope,&[(rows[0].0.clone(),0,0),(rows[0].0.clone(),0,1)]).unwrap();
            assert!(duplicate.validate(&f.scope,&[rows[0].clone(),rows[0].clone()]).is_err());drop(duplicate);
            let foreign=Arc::new(RequestScope::new(f.scope.owner(),f.scope.request(),Arc::new(AtomicBool::new(false))));
            assert!(f.targets.validate(&foreign,&rows).is_err());
            f.scope.cancel();assert!(f.targets.validate(&f.scope,&rows).is_err());f.finish();
        }
    }
    #[test]
    #[ignore="manual production-path validation microbenchmark; no IO/allocator/TTFT claim"]
    fn landing_validation_benchmark() {
        use std::{sync::Barrier,time::Instant};
        for count in [256,2048] {for concurrency in [1,128] {
            let f=Fixture::new(count,false);
            for round in 0..3 {
                let inputs=(0..concurrency).map(|worker| {let mut rows=f.rows.clone();rows.rotate_left((worker+round)%count);rows}).collect::<Vec<_>>();
                let barrier=Barrier::new(concurrency+1);
                let (wall,mut elapsed)=std::thread::scope(|threads| {
                    let workers=inputs.iter().map(|rows| {let f=&f;let barrier=&barrier;threads.spawn(move|| {
                        barrier.wait();let start=Instant::now();
                        f.targets.validate(&f.scope,std::hint::black_box(rows)).unwrap();start.elapsed().as_secs_f64()*1000.
                    })}).collect::<Vec<_>>();
                    let start=Instant::now();barrier.wait();let samples=workers.into_iter().map(|w|w.join().unwrap()).collect::<Vec<_>>();
                    (start.elapsed().as_secs_f64()*1000.,samples)
                });
                elapsed.sort_by(f64::total_cmp);
                println!("{}",serde_json::json!({"rows":count,"concurrency":concurrency,"round":round,
                    "mean_ms":elapsed.iter().sum::<f64>()/concurrency as f64,"p95_ms":elapsed[(concurrency*95).div_ceil(100)-1],"wall_ms":wall}));
            }
            f.finish();
        }}
    }
}
