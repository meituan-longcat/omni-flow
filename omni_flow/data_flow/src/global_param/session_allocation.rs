//! Native continuation from leased match through model policy and admission.
//! Callbacks run on the caller's lane, never under storage/scheduler locks or
//! on a physical worker. This is not yet a Python/GPU Compute provider.
use super::{allocation_group::AllocationGroup,sessions::SessionResources};
use crate::types::{DataFlowError,Result};
use serde::{Serialize,Serializer};
use std::sync::{Arc,OnceLock};

#[derive(Clone)]
pub(crate) struct AllocationSubmission {
    plan:Arc<AllocationGroup>, resources:Option<Arc<SessionResources>>,
    footprint:Arc<OnceLock<super::allocation_group::AllocationFootprint>>,
}
// Only SessionAllocation::select can attach resources, after validating the
// entire immutable plan. Neither scheduler nor worker can mutate that pair.
// This proof covers structural source/layout checks, not request liveness,
// store identity, capacity admission, physical reads or producer completion.
impl AllocationSubmission {
    pub(crate) fn resources(&self)->Option<&Arc<SessionResources>> {self.resources.as_ref()}
    pub(crate) fn check_resources(&self,scope:&Arc<crate::lifecycle::RequestScope>,store:&Arc<super::replicas::ReplicaStore>)->Result<()> {
        if let Some(resources)=&self.resources {
            resources.check(scope,store)?;
            resources.recheck_footprint(self.footprint.get().expect("selected plan footprint"))?;
        }
        Ok(())
    }
    /// The selected footprint includes both this exact immutable plan and every
    /// pinned source. Recheck live pool capacity, without rebuilding page sets.
    /// Raw submissions derive their own plan footprint once. Only immutable
    /// demand is cached: pool geometry/capacity and physical sources stay live.
    pub(crate) fn check_footprint(&self,events:&crate::memory::CapacityEvents)->Result<()> {
        if self.footprint.get().is_none() {
            let footprint=self.plan.footprint_with(std::iter::empty())?;
            // Concurrent first checks may compute the same immutable demand;
            // neither winning nor losing this race grants physical capacity.
            let _=self.footprint.set(footprint);
        }
        self.footprint.get().unwrap().check(events)
    }
    pub(crate) fn parts(&self)->(Arc<AllocationGroup>,Option<Arc<SessionResources>>) {(self.plan.clone(),self.resources().cloned())}
}
impl std::ops::Deref for AllocationSubmission {
    type Target=AllocationGroup;
    fn deref(&self)->&AllocationGroup {&self.plan}
}
impl From<AllocationGroup> for AllocationSubmission {
    fn from(plan:AllocationGroup)->Self {Self {plan:Arc::new(plan),resources:None,footprint:Arc::new(OnceLock::new())}}
}
impl Serialize for AllocationSubmission {
    fn serialize<S:Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
        (&self.plan,self.resources().map(|s|s.replay_identity())).serialize(serializer)
    }
}

/// Immutable selection. Re-submitting a clone replays the same operation;
/// callbacks are never rerun by allocation retries or poll. Drop unused native
/// continuations; the scheduler owns a submitted continuation until completion.
#[derive(Clone)]
pub struct SessionAllocation {pub(crate) operation:u64,pub(crate) submission:AllocationSubmission}
impl SessionAllocation {
    /// `select` applies local model policy and constructs the related branch
    /// plans. `before_allocate` completes aggregate model capacity admission.
    /// Both see precisely the same pinned version, and neither reserves slots.
    pub fn select(resources:Arc<SessionResources>,operation:u64,
        select:impl FnOnce(&SessionResources)->Result<AllocationGroup>,
        before_allocate:impl FnOnce(&SessionResources,&AllocationGroup)->Result<()>) -> Result<Self> {
        if operation==0 {return Err(DataFlowError::Invalid("zero session allocation operation".into()));}
        resources.scope().check()?;
        let plan=select(&resources)?;
        let footprint=resources.validate_plan(&plan)?;
        before_allocate(&resources,&plan)?;
        resources.scope().check()?;
        Ok(Self {operation,submission:AllocationSubmission {plan:Arc::new(plan),resources:Some(resources),footprint:Arc::new(OnceLock::from(footprint))}})
    }
    pub fn resources(&self)->Result<&Arc<SessionResources>> {
        let resources=self.submission.resources().unwrap();resources.scope().check()?;Ok(resources)
    }
    pub fn plan(&self)->Result<&AllocationGroup> {self.resources()?;Ok(&self.submission.plan)}
}

#[cfg(test)]
mod footprint_reuse_tests {
    use super::*;
    use crate::{Transport,global_param::{allocation_group::AllocationBranch,allocation_plan::AllocationPlan,
        local_transport::LocalTransport,replicas::{PageIdentity,ReplicaKey}},memory::{Location,StorageMedium,FileDurability}};
    fn fixture(width:usize,pages:usize,capacity:usize,file:bool)
        ->(Arc<LocalTransport>,AllocationGroup,tempfile::TempDir) {
        let directory=tempfile::tempdir().unwrap();let backend=Arc::new(LocalTransport::default());
        let ids:Arc<[u64]>=(0..pages as u64).collect::<Vec<_>>().into();
        let branches=(0..width).map(|index| {
            let target=ReplicaKey {layout:format!("layout-{index}"),location:Location {
                endpoint:"local".into(),epoch:1,pool:format!("field-{index}"),storage:if file {
                    StorageMedium::File {volume:"test".into()}
                }else{StorageMedium::Host {numa:None,pinned:false}}}};
            let bytes=8+index*8;
            if file {backend.register_temporary_file_location(target.location.clone(),directory.path(),capacity,bytes,FileDurability::SyncData).unwrap();}
            else {backend.register_location(target.location.clone(),capacity,bytes).unwrap();}
            let template=PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:format!("field-{index}").into(),page_id:0};
            AllocationBranch {branch:index as u64,plan:AllocationPlan {target,page_bytes:bytes,
                read_pages:crate::global_param::read_pages::ReadPages::uniform(template,ids.clone()),cow_sources:vec![],scratch_pages:capacity-pages, cow_copy_bytes: Vec::new()}}
        }).collect();
        (backend,AllocationGroup {branches,aligned:false,persistent_workspace:false,reuse:None},directory)
    }
    #[test]
    fn cached_footprint_rechecks_real_prefix_ceiling_and_shares_only_immutable_geometry() {
        for file in [false,true] {
            let (backend,plan,_directory)=fixture(2,2,4,file);let events=backend.capacity_events().unwrap();
            let submission:AllocationSubmission=plan.clone().into();submission.check_footprint(&events).unwrap();
            let replay=submission.clone();assert!(Arc::ptr_eq(&submission.footprint,&replay.footprint));
            assert!(Arc::ptr_eq(&submission.plan,&replay.plan));
            backend.reserve_pool_prefix(&plan.branches[1].plan.target.location,1).unwrap();
            assert!(matches!(submission.check_footprint(&events),Err(DataFlowError::Exhausted(_))));
            assert!(matches!(replay.check_footprint(&events),Err(DataFlowError::Exhausted(_))));
            assert!(matches!(plan.check_footprint(&events),Err(DataFlowError::Exhausted(_))));
        }
    }
    #[test]
    fn cached_geometry_never_caches_free_capacity_or_reserves_a_slot() {
        for file in [false,true] {
            let (backend,plan,_directory)=fixture(1,2,4,file);let events=backend.capacity_events().unwrap();
            let submission:AllocationSubmission=plan.clone().into();submission.check_footprint(&events).unwrap();
            let target=&plan.branches[0].plan.target;
            assert_eq!(backend.pool_usage(&target.location).unwrap().available,4);
            let allocations=backend.allocate_replicas(&target.location,8,4).unwrap();
            submission.check_footprint(&events).unwrap();
            assert!(matches!(backend.allocate_replica(&target.location,8),Err(DataFlowError::Capacity(_))));
            backend.free_replicas(&allocations).unwrap();
            assert_eq!(backend.pool_usage(&target.location).unwrap().available,4);
        }
    }
    #[test]
    #[ignore="manual actual pool-capacity/raw-vs-cached immutable footprint A/B"]
    fn reclaim_footprint_reuse_local_cost() {
        use std::{hint::black_box,time::Instant};
        for file in [false,true] {for width in [1,27] {
            let (backend,plan,_directory)=fixture(width,960,1028,file);let events=backend.capacity_events().unwrap();
            let submission:AllocationSubmission=plan.clone().into();submission.check_footprint(&events).unwrap();
            for trial in 0..3 {
                let mut samples=[0.,0.];
                for cached in if trial%2==0 {[false,true]}else{[true,false]} {
                    let started=Instant::now();
                    for _ in 0..32 {
                        let result=if cached {submission.check_footprint(&events)}else{plan.check_footprint(&events)};
                        black_box(result).unwrap();
                    }
                    samples[usize::from(cached)]=started.elapsed().as_secs_f64()*1000.;
                }
                for branch in &plan.branches {assert_eq!(backend.pool_usage(&branch.plan.target.location).unwrap().available,1028);}
                eprintln!("RECLAIM_FOOTPRINT_REUSE file={file} width={width} trial={trial} checks=32 raw_ms={:.6} cached_ms={:.6}",samples[0],samples[1]);
            }
        }}
    }
}
