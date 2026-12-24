use super::*;
use crate::{Transport,global_param::{local_transport::LocalTransport,replicas::*,transfers::{PhysicalTransfers,TransferLimits}}};
use crossbeam_channel::{bounded,Receiver,Sender};
use std::{sync::atomic::AtomicBool,time::Duration};

#[path="private_scheduler_tests.rs"]
mod scheduled;
#[path="allocation_tests.rs"]
mod combined;
#[path="group_tests.rs"]
mod groups;
#[path="session_tests.rs"]
mod sessions;

fn page(id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id}}
fn key(pool:&str,file:bool)->ReplicaKey {ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),
    storage:if file {StorageMedium::File {volume:pool.into()}} else {StorageMedium::Host {numa:None,pinned:false}}}}}
struct Backend {
    local:Arc<LocalTransport>, alloc:AtomicUsize, copy:AtomicUsize, free:AtomicUsize,
    block:AtomicBool, entered:Sender<()>, resume:Receiver<()>, outcome:AtomicUsize, fail_free:AtomicBool,
    free_after_failure:Mutex<Option<Vec<Allocation>>>,
    outcome_wave:AtomicUsize}
impl Transport for Backend {
    fn pool_usage(&self,location:&Location)->Result<crate::memory::PoolUsage> {self.local.pool_usage(location)}
    fn retain_allocations(&self,allocations:&[Allocation],indices:&[usize])->Result<crate::memory::AllocationRetention> {self.local.retain_allocations(allocations,indices)}
    fn prepare_host_write(&self,allocations:&[Allocation])->Result<crate::memory::HostWrite> {self.local.prepare_host_write(allocations)}
    fn capacity_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.local.capacity_events()}
    fn allocate_replica(&self,l:&Location,b:usize)->Result<Allocation> {self.local.allocate_replica(l,b)}
    fn allocate_replicas(&self,l:&Location,b:usize,n:usize)->Result<Vec<Allocation>> {
        self.alloc.fetch_add(1,Ordering::AcqRel);self.local.allocate_replicas(l,b,n)
    }
    fn allocate_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {
        self.alloc.fetch_add(1,Ordering::AcqRel);let result=self.local.allocate_group(requests);
        if matches!(result,Err(DataFlowError::Capacity(_))) {
            if let Some(held)=self.free_after_failure.lock().take() {self.local.free_group(&held).unwrap();}
        }
        result
    }
    fn free_group(&self,allocations:&[Allocation])->Result<()> {
        self.free.fetch_add(1,Ordering::AcqRel);
        if self.fail_free.load(Ordering::Acquire) {return Err(DataFlowError::Busy("injected free failure before any mutation".into()));}
        self.local.free_group(allocations)
    }
    fn free_replica(&self,a:&Allocation)->Result<()> {self.local.free_replica(a)}
    fn free_replicas(&self,a:&[Allocation])->Result<()> {
        self.free.fetch_add(1,Ordering::AcqRel);
        if self.fail_free.load(Ordering::Acquire) {return Err(DataFlowError::Busy("injected free failure before any mutation".into()));}
        self.local.free_replicas(a)
    }
    fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.local.write_replica(a,b)}
    fn read_replica(&self,a:&Allocation)->Result<Vec<u8>> {self.local.read_replica(a)}
    fn copy_replicas_async(self:Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            let wave=self.copy.fetch_add(1,Ordering::AcqRel)+1;
            if self.block.swap(false,Ordering::AcqRel) {
                let entered=self.entered.clone();let resume=self.resume.clone();
                omni_native_runtime::io::submit_blocking(move || {entered.send(()).unwrap();resume.recv_timeout(Duration::from_secs(5)).unwrap();}).unwrap().await.unwrap();
            }
            let selected=self.outcome_wave.load(Ordering::Acquire);
            match if selected==0 || selected==wave {self.outcome.load(Ordering::Acquire)} else {0} {
                1=>Completion::FailedSafe("injected copy failure".into()),
                2=>Completion::Unknown("injected unknown IO".into()),
                3=>panic!("injected copy unwind"),
                _=>self.local.clone().copy_replicas_async(copies).await}
        })
    }
}
struct Fixture {
    refs:Arc<GlobalRequestRefs>,store:Arc<ReplicaStore>,scheduler:PhysicalTransfers,backend:Arc<Backend>,
    owner:OwnerToken,scope:Arc<RequestScope>,target:ReplicaKey,source:ReplicaKey,
    entered:Receiver<()>,resume:Sender<()>,_dir:tempfile::TempDir}
struct OwnerGuard {refs:Arc<GlobalRequestRefs>,owner:OwnerToken}
impl crate::global_param::transfers::OwnerResources for OwnerGuard {
    fn release_request(&self,request:u64)->Result<()> {self.refs.release_request(self.owner,request)}
}
impl Drop for OwnerGuard {fn drop(&mut self) {let _=self.refs.close_owner(self.owner);}}
impl Fixture {
    fn new(source_file:bool,target_file:bool,limit:usize)->Self {
        Self::with_capacity(source_file,target_file,limit,4)
    }
    fn with_capacity(source_file:bool,target_file:bool,limit:usize,slots:usize)->Self {
        Self::with_limits(source_file,target_file,limit,limit,slots,64)
    }
    fn with_limits(source_file:bool,target_file:bool,limit:usize,reference_limit:usize,slots:usize,active_bytes:usize)->Self {
        let dir=tempfile::tempdir().unwrap();let local=LocalTransport::default();
        let source=key("source",source_file);let target=key("target",target_file);
        for key in [&source,&target] {
            if matches!(key.location.storage,StorageMedium::File {..}) {
                local.register_temporary_file_location(key.location.clone(),dir.path(),slots,8,crate::global_param::FileDurability::SyncData).unwrap();
            } else {local.register_location(key.location.clone(),slots,8).unwrap();}
        }
        let (tx,entered)=bounded(1);let (resume,rx)=bounded(1);
        let backend=Arc::new(Backend {local:Arc::new(local),alloc:AtomicUsize::new(0),copy:AtomicUsize::new(0),free:AtomicUsize::new(0),
            block:AtomicBool::new(false),entered:tx,resume:rx,outcome:AtomicUsize::new(0),fail_free:AtomicBool::new(false),
            free_after_failure:Mutex::new(None),outcome_wave:AtomicUsize::new(0)});
        let store=Arc::new(ReplicaStore::new(backend.clone()));for id in [1,2] {drop(omni_native_runtime::task::block_on(store.initialize(&page(id),&source,&[id as u8;8])).unwrap());}
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:4,reserved_demand:1,
            max_records:8,max_active_bytes:active_bytes,aging_ms:100}).unwrap();
        let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,limit,reference_limit,store.clone()).unwrap());let owner=scheduler.open_owner().unwrap();
        scheduler.bind_owner_resources(owner,|closed| {
            refs.bind_owner(owner,closed)?;Ok(Arc::new(OwnerGuard {refs:refs.clone(),owner}))
        }).unwrap();
        let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        Self {refs,store,scheduler,backend,owner,scope,target,source,entered,resume,_dir:dir}
    }
    fn plan(&self)->AllocationPlan {AllocationPlan {target:self.target.clone(),page_bytes:8,
        read_pages:vec![].into(),
        cow_sources:vec![(page(1),self.source.clone()),(page(2),self.source.clone())],scratch_pages:2,cow_copy_bytes:Vec::new()}}
    fn cancel(&self) {self.scheduler.cancel_request(self.owner,1).unwrap();self.refs.release_request(self.owner,1).unwrap();}
    fn release(&self) {self.scheduler.release_request(self.owner,1).unwrap();self.refs.release_request(self.owner,1).unwrap();}
    fn assert_free(&self) {
        assert_eq!(self.refs.private_reserved_pages(),0);assert_eq!(self.refs.private_quarantined_pages(),0);
        for id in [1,2] {assert_eq!(self.store.snapshot(&page(id)).unwrap()[0].readers,0);}
        let all=self.backend.local.allocate_replicas(&self.target.location,8,4).unwrap();self.backend.local.free_replicas(&all).unwrap();
    }
}

#[test]
fn private_cow_batch_uses_real_pools_replays_and_never_publishes_or_overwrites_source() {
    for source_file in [false,true] {for target_file in [false,true] {
        let f=Fixture::new(source_file,target_file,8);let plan=f.plan();
        let batch=f.refs.prepare_allocation(&f.scope,1,plan.clone()).unwrap();
        let replay=f.refs.prepare_allocation(&f.scope,1,plan.clone()).unwrap();assert!(batch.ptr_eq(&replay));
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);assert_eq!(f.backend.copy.load(Ordering::Acquire),1);
        assert_eq!(f.refs.private_reserved_pages(),4);
        for (index,allocation) in batch.allocations().unwrap()[..2].iter().enumerate() {
            assert_eq!(f.backend.read_replica(allocation).unwrap(),vec![index as u8+1;8]);
            assert!(matches!(f.backend.write_replica(allocation,&[9;8]),Completion::Complete));
            assert_eq!(f.store.acquire(&page(index as u64+1),&f.source).unwrap().read().unwrap(),vec![index as u8+1;8]);
            assert!(f.store.acquire(&page(index as u64+1),&f.target).is_err());
        }
        let mut changed=plan;changed.scratch_pages=1;
        assert!(matches!(f.refs.prepare_allocation(&f.scope,1,changed),Err(DataFlowError::Invalid(_))));
        let old=batch.allocations().unwrap()[0].clone();
        f.cancel();assert!(batch.allocations().is_err());assert_eq!(f.refs.private_reserved_pages(),4);
        drop(replay);drop(batch);f.assert_free();assert_eq!(f.backend.free.load(Ordering::Acquire),1);
        assert!(f.backend.read_replica(&old).is_err());
        f.release();f.assert_free();
    }}
}

#[test]
fn private_preflight_capacity_and_safe_copy_failure_roll_back_whole_batch() {
    let f=Fixture::new(false,true,8);
    let mut missing=f.plan();missing.cow_sources[1].0=page(99);
    assert!(f.refs.prepare_allocation(&f.scope,1,missing).is_err());f.assert_free();
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);
    let mut malformed=f.plan();malformed.target.layout="other".into();
    assert!(f.refs.prepare_allocation(&f.scope,1,malformed).is_err());f.assert_free();
    let mut too_big=f.plan();too_big.scratch_pages=127;
    assert!(f.refs.prepare_allocation(&f.scope,1,too_big).is_err());f.assert_free();
    let occupied=f.backend.local.allocate_replicas(&f.target.location,8,1).unwrap();
    assert!(matches!(f.refs.prepare_allocation(&f.scope,1,f.plan()),Err(DataFlowError::Capacity(_))));
    assert_eq!(f.refs.private_reserved_pages(),0);
    let remainder=f.backend.local.allocate_replicas(&f.target.location,8,3).unwrap();
    f.backend.local.free_replicas(&remainder).unwrap();f.backend.local.free_replicas(&occupied).unwrap();
    f.backend.outcome.store(1,Ordering::Release);
    assert!(matches!(f.refs.prepare_allocation(&f.scope,1,f.plan()),Err(DataFlowError::Transfer(_))));f.assert_free();
    f.backend.outcome.store(0,Ordering::Release);
    f.refs.prepare_allocation(&f.scope,1,f.plan()).unwrap();f.release();f.assert_free();
}

#[test]
fn private_record_quota_and_scratch_only_skip_cow_without_charging_ready_refs() {
    let f=Fixture::new(false,false,2);
    assert!(matches!(f.refs.prepare_allocation(&f.scope,1,f.plan()),Err(DataFlowError::Exhausted(_))));f.assert_free();
    let plan=AllocationPlan {target:f.target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:2, cow_copy_bytes: Vec::new()};
    f.refs.prepare_allocation(&f.scope,1,plan).unwrap();assert_eq!(f.backend.copy.load(Ordering::Acquire),0);
    assert_eq!(f.refs.private_reserved_pages(),2);assert_eq!(f.refs.held_references(),0);
    f.refs.acquire_batch(&f.scope,&[(page(1),f.source.clone())]).unwrap();assert_eq!(f.refs.held_references(),1);
    f.release();assert_eq!(f.refs.held_references(),0);f.assert_free();
}

#[test]
fn compute_intent_binds_distinct_read_cow_and_private_slots_in_one_real_pool() {
    use crate::global_param::allocation_plan::{PageAllocationIntent,SequenceBoundary};
    let f=Fixture::new(false,false,8);
    // Four tokens per page: seven cached tokens means one immutable full page
    // plus a COW seam, followed by one private page for this output budget.
    let boundary=SequenceBoundary {total_len:9,kv_hit_len:8,prefix_len:7,kv:true};
    let intent:PageAllocationIntent=boundary.contiguous_plan(4,3,&[1,2]).unwrap();
    let read=f.store.acquire(&page(intent.read_page_ids[0]),&f.source).unwrap();
    let cow_source=f.store.acquire(&page(intent.cow_source_page_id.unwrap()),&f.source).unwrap();
    let plan=AllocationPlan::from_intent(&page(0),f.source.clone(),f.source.clone(),8,&intent).unwrap();
    let batch=f.refs.prepare_allocation(&f.scope,1,plan).unwrap();
    let slots=batch.allocations().unwrap();
    let assignment=batch.assignment().unwrap();assert_eq!(assignment.read_slots,vec![read.allocation().slot]);
    assert_ne!(assignment.cow_slot.unwrap(),cow_source.allocation().slot);
    assert_eq!(f.backend.read_replica(&slots[0]).unwrap(),vec![2;8]);
    assert_eq!(assignment.position_slots().len(),3);
    f.release();drop(batch);drop(cow_source);drop(read);
    assert_eq!(f.refs.private_reserved_pages(),0);
    // Cached full pages were never freed/withdrawn to manufacture writable space.
    for id in [1,2] {assert_eq!(f.store.acquire(&page(id),&f.source).unwrap().read().unwrap(),vec![id as u8;8]);}
}

#[test]
fn repeated_cow_sources_get_independent_targets_and_old_request_cannot_reopen() {
    let f=Fixture::new(false,false,8);let mut plan=f.plan();plan.cow_sources[1]=plan.cow_sources[0].clone();
    let batch=f.refs.prepare_allocation(&f.scope,1,plan.clone()).unwrap();
    let slots=batch.allocations().unwrap();assert_ne!(slots[0].slot,slots[1].slot);
    assert!(matches!(f.backend.write_replica(&slots[0],&[9;8]),Completion::Complete));
    assert_eq!(f.backend.read_replica(&slots[1]).unwrap(),vec![1;8]);
    f.release();drop(batch);f.assert_free();
    assert!(f.refs.prepare_allocation(&f.scope,1,plan.clone()).is_err());
    let next=f.scheduler.request_scopes(&[(f.owner,2)]).unwrap().remove(0);
    f.refs.prepare_allocation(&next,1,plan).unwrap();
    f.scheduler.release_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();f.assert_free();
}

#[test]
fn cancel_release_or_owner_close_during_cow_blocks_replay_but_not_other_requests() { omni_native_runtime::task::block_on(async {
    for mode in ["cancel","release","owner"] {
        let f=Fixture::new(false,true,8);f.backend.block.store(true,Ordering::Release);
        std::thread::scope(|threads| {
            let prepare=threads.spawn(||f.refs.prepare_allocation(&f.scope,1,f.plan()));
            f.entered.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(matches!(f.refs.prepare_allocation(&f.scope,1,f.plan()),Err(DataFlowError::Busy(_))));
            assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);
            for id in [1,2] {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,1);}
            let other=f.scheduler.request_scopes(&[(f.owner,2)]).unwrap().remove(0);
            f.refs.acquire_batch(&other,&[(page(1),f.source.clone())]).unwrap();
            match mode {"cancel"=>f.cancel(),"release"=>f.release(),_=>f.scheduler.close_owner(f.owner).unwrap()}
            assert_eq!(f.refs.private_reserved_pages(),4);assert!(omni_native_runtime::task::block_on(f.store.evict(&page(2),&f.source)).is_err());
            f.resume.send(()).unwrap();assert!(prepare.join().unwrap().is_err());
            if mode!="owner" {
                assert_eq!(f.refs.borrow_batch(&other,&[(page(1),f.source.clone())]).unwrap()[0].read().unwrap(),vec![1;8]);
                f.scheduler.release_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();
            }
        });
        let deadline=std::time::Instant::now()+Duration::from_secs(2);
        while f.refs.held_references()!=0 {assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}
        f.assert_free();
    }
}) }

#[test]
fn unknown_cow_and_failed_free_remain_charged_and_observable_after_cancel() {
    for unknown in [false,true] {
        let f=Fixture::new(false,false,8);
        if unknown {f.backend.outcome.store(2,Ordering::Release);}
        else {f.backend.fail_free.store(true,Ordering::Release);}
        let result=f.refs.prepare_allocation(&f.scope,1,f.plan());
        if unknown {assert!(matches!(result,Err(DataFlowError::Quarantined(_))));}
        else {drop(result.unwrap());}
        f.cancel();f.release();
        assert_eq!(f.refs.private_reserved_pages(),4);assert_eq!(f.refs.private_quarantined_pages(),4);
        let drained=omni_native_runtime::task::block_on(f.store.drain_publications());
        if unknown {assert!(matches!(drained,Err(DataFlowError::Quarantined(_))));}
        else {assert!(matches!(drained,Err(DataFlowError::Busy(_))));}

        assert!(f.backend.local.allocate_replicas(&f.target.location,8,1).is_err());
        for id in [1,2] {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,u32::from(unknown));}
    }
}

#[test]
fn failed_safe_cow_busy_cleanup_eventually_releases_original_sources_and_charge() {
    let f=Fixture::new(false,false,8);
    f.backend.outcome.store(1,Ordering::Release);f.backend.fail_free.store(true,Ordering::Release);
    assert!(matches!(f.refs.prepare_allocation(&f.scope,1,f.plan()),Err(DataFlowError::Transfer(_))));
    f.cancel();f.release();
    assert_eq!(f.refs.private_reserved_pages(),4);assert_eq!(f.refs.private_quarantined_pages(),4);
    for id in [1,2] {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,1);}
    f.backend.fail_free.store(false,Ordering::Release);
    omni_native_runtime::task::block_on(f.store.reap_publications()).unwrap();
    let deadline=std::time::Instant::now()+Duration::from_secs(2);
    while f.refs.private_reserved_pages()!=0 {assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}
    assert_eq!(f.refs.private_quarantined_pages(),0);
    for id in [1,2] {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,0);}
    f.assert_free();
}

#[test]
fn copy_unwind_removes_preparation_placeholder_without_reclaiming_uncertain_slots() {
    let f=Fixture::new(false,false,8);f.backend.outcome.store(3,Ordering::Release);
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        f.refs.prepare_allocation(&f.scope,1,f.plan())
    }));
    assert!(matches!(result.unwrap(),Err(DataFlowError::Quarantined(_))));assert_eq!(f.refs.private_reserved_pages(),4);
    assert_eq!(f.refs.private_quarantined_pages(),4);
    // The old placeholder is gone: retry reaches allocation and reports real
    // capacity, rather than remaining Busy forever. Quarantined space stays put.
    f.backend.outcome.store(0,Ordering::Release);
    assert!(matches!(f.refs.prepare_allocation(&f.scope,1,f.plan()),Err(DataFlowError::Capacity(_))));
    assert_eq!(f.refs.private_reserved_pages(),4);f.cancel();f.release();
    assert_eq!(f.refs.private_quarantined_pages(),4);
}

#[cfg(feature="native-transfer-tests")]
#[test]
fn native_registered_host_and_file_private_cow_use_the_same_request_inventory() {
    use crate::transfer_engine::{NativeEngine,Protocol,transport::MooncakeTransport};
    let library=std::path::PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_|"127.0.0.1".into());
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref() {
        Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit native protocol required")};
    let native=NativeEngine::new(&library,&host,0,protocol).unwrap();
    let transport=Arc::new(MooncakeTransport::new(native,"local".into(),1,Duration::from_secs(10)).unwrap());
    let source=key("native",false);let file=key("file",true);let dir=tempfile::tempdir().unwrap();
    transport.register_location(source.location.clone(),4,4096).unwrap();
    transport.register_temporary_file_location(file.location.clone(),dir.path(),4,4096,crate::global_param::FileDurability::SyncData).unwrap();
    let store=Arc::new(ReplicaStore::new(transport.clone()));drop(omni_native_runtime::task::block_on(store.initialize(&page(1),&source,&vec![7;4096])).unwrap());
    let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:4,reserved_demand:1,
        max_records:8,max_active_bytes:16384,aging_ms:100}).unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,8,store.clone()).unwrap());let owner=scheduler.open_owner().unwrap();
    scheduler.bind_owner_resources(owner,|closed| {
        refs.bind_owner(owner,closed)?;Ok(Arc::new(OwnerGuard {refs:refs.clone(),owner}))
    }).unwrap();
    for (index,target) in [source.clone(),file].into_iter().enumerate() {
        let request=index as u64+1;let scope=scheduler.request_scopes(&[(owner,request)]).unwrap().remove(0);
        let prefix=page(3+index as u64);drop(omni_native_runtime::task::block_on(store.initialize(&prefix,&target,&vec![9;4096])).unwrap());
        let plan=AllocationPlan {target:target.clone(),page_bytes:4096,read_pages:vec![prefix.clone()].into(),cow_sources:vec![(page(1),source.clone())],scratch_pages:1, cow_copy_bytes: Vec::new()};
        scheduler.submit_allocation_request(owner,request,vec![(1,plan)],refs.clone()).unwrap();
        let deadline=std::time::Instant::now()+Duration::from_secs(5);
        loop {
            let status=scheduler.poll_request(owner,request).unwrap().remove(0).status;
            if matches!(status,crate::global_param::transfers::TransferStatus::Prepared {..}) {break;}
            assert!(!matches!(status,crate::global_param::transfers::TransferStatus::Failed {..}),"{status:?}");
            assert!(std::time::Instant::now()<deadline,"{status:?}");std::thread::yield_now();
        }
        let batch=refs.borrow_allocation(&scope,1).unwrap();
        assert_eq!(transport.read_replica(&batch.allocations().unwrap()[0]).unwrap(),vec![7;4096]);
        assert_eq!(batch.read_leases().unwrap()[0].read().unwrap(),vec![9;4096]);
        assert_eq!(batch.assignment().unwrap().position_slots().len(),3);assert_eq!(refs.held_references(),1);
        scheduler.release_request(owner,request).unwrap();refs.release_request(owner,request).unwrap();
        assert_eq!(refs.private_reserved_pages(),2);drop(batch);assert_eq!(refs.private_reserved_pages(),0);
        assert_eq!(refs.private_quarantined_pages(),0);assert_eq!(refs.held_references(),0);omni_native_runtime::task::block_on(store.evict(&prefix,&target)).unwrap();
        let free=transport.allocate_replicas(&target.location,4096,if index==0 {3} else {4}).unwrap();
        transport.free_replicas(&free).unwrap();
    }
    assert_eq!(store.acquire(&page(1),&source).unwrap().read().unwrap(),vec![7;4096]);
    // This is local registered-memory shortcut + File correctness, NOT a
    // remote COW/GPU/IPC test, even when the engine transport is RDMA.
}


#[test]
fn cancelled_native_preparation_observer_keeps_original_cow_owner_until_fence() {
    use std::future::Future;
    let f=Fixture::new(false,true,8);f.backend.block.store(true,Ordering::Release);
    let plan:crate::global_param::allocation_group::AllocationGroup=f.plan().into();
    let mut preparation=Box::pin(f.refs.prepare_allocation_group_from_resources(&f.scope,1,plan.clone().into()));
    assert!(preparation.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
    f.entered.recv_timeout(Duration::from_secs(2)).unwrap();drop(preparation);
    assert_eq!(f.refs.private_reserved_pages(),4);
    assert!(matches!(omni_native_runtime::task::block_on(f.refs.prepare_allocation_group_from_resources(&f.scope,1,plan.into())),Err(DataFlowError::Busy(_))));
    f.cancel();f.release();assert_eq!(f.refs.private_reserved_pages(),4);
    f.resume.send(()).unwrap();
    let deadline=std::time::Instant::now()+Duration::from_secs(2);
    while f.refs.private_reserved_pages()!=0 {assert!(std::time::Instant::now()<deadline);std::thread::yield_now();}
    f.assert_free();
}
