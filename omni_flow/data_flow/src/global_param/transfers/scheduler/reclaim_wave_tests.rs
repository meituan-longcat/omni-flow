//! Real physical Host/File retirement; queue projections use original Jobs.
use super::*;
use crate::{Transport,global_param::{allocation_group::AllocationGroup,allocation_plan::AllocationPlan,
    local_transport::LocalTransport,metadata::{Publication,ReplicaMetadata},
    request_refs::GlobalRequestRefs},memory::{Allocation,Completion,Location,StorageMedium}};
use std::sync::atomic::{AtomicUsize,AtomicBool};

fn key(pool:&str,file:bool)->ReplicaKey {
    ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),
        storage:if file {StorageMedium::File {volume:"disk".into()}} else {StorageMedium::Host {numa:None,pinned:false}}}}
}
fn page(id:u64)->PageIdentity {PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id}}
fn plan(key:&ReplicaKey,count:usize)->AllocationGroup {AllocationPlan {target:key.clone(),page_bytes:8,
    read_pages:vec![].into(),cow_sources:vec![],scratch_pages:count, cow_copy_bytes: Vec::new()}.into()}
fn fixture(store:Arc<ReplicaStore>)->PhysicalTransfers {
    let events=store.capacity_events().unwrap();let bytes=ByteBudget::new(events.clone());
    let runnable_hint=Arc::new(AtomicUsize::new(0));
    let native_obligations_hint=Arc::new(AtomicUsize::new(0));
    let shared=Arc::new(Shared {tier_routes:Mutex::new(None),preload_receiver_capacity:std::sync::OnceLock::new(),peer_sessions:std::sync::OnceLock::new(),peer_page_lookup:std::sync::OnceLock::new(),
        owner_drain_stats:requests::OwnerDrainStats::default(),native_ready:native_ready::NativeReady::new(events.clone(),1024),
        // Bulk tests use eight real execution slots, matching the size of
        // their declared cohorts. Narrow horizons are tested explicitly below.
        events,store,limits:TransferLimits {workers:8,capacity:512,reserved_demand:1,max_records:2048,max_active_bytes:4096,aging_ms:100},
        state:Mutex::new(State {next_owner:1,owners:HashMap::new(),requests:0,closing:VecDeque::new(),next:1,jobs:HashMap::new(),
            queue:PendingQueue::with_hint(runnable_hint.clone()),active:0,progress:None,executing_ids:BTreeSet::new(),bytes,background:0,pages:HashSet::new(),targets:HashMap::new(),stopping:false,
            preload_sessions:HashMap::new(),preload_receivers:BTreeSet::new(),
            native_obligations:BTreeSet::new(),native_obligations_hint:Some(native_obligations_hint.clone()),idle_scan:None,idle_scan_fast:None,continuation_deferred:[false;256],multistage_prepares:HashMap::with_hasher(ahash::RandomState::new())}),idle_rev_all:AtomicU64::new(u64::MAX),idle_deadline_all_ns:AtomicU64::new(0),idle_rev_fast:AtomicU64::new(u64::MAX),idle_deadline_fast_ns:AtomicU64::new(0),cached_capacity_hint:Mutex::new(None),runnable_hint,native_obligations_hint,stopping_hint:AtomicBool::new(false),progress:Arc::new(TransferProgressMirror::default()),scanning_all:AtomicBool::new(false),scanning_fast:AtomicBool::new(false),scan_bounced_all:AtomicBool::new(false),scan_bounced_fast:AtomicBool::new(false),owner_ready:omni_native_runtime::io::Notify::new()});
    PhysicalTransfers {epoch:1,shared,tasks:omni_native_runtime::io::AsyncMutex::new(shutdown::TaskDrains::default())}
}
fn enqueue(scheduler:&PhysicalTransfers,id:u64,group:AllocationGroup) {
    let refs=Arc::new(GlobalRequestRefs::new(1,2048,scheduler.shared.store.clone()).unwrap());
    let scope=Arc::new(crate::lifecycle::RequestScope::new(OwnerToken {epoch:1,id:1},id,Arc::new(AtomicBool::new(false))));
    let job=Job::new(Pending {plan:WorkPlan::Allocation(AllocationWork {plan:group.into(),refs,scope,operation:1,
        preload_retry:Mutex::new(None),wait_override:None}),bytes:8,waiting_for:None,after:vec![],frontier:vec![]},Instant::now(),None,false);
    let mut state=scheduler.shared.state.lock();state.jobs.insert(id,job);state.queue.insert(id);
}
fn blocked(s:&PhysicalTransfers,k:&ReplicaKey)->Vec<(Location,CapacityTicket)> {
    vec![(k.location.clone(),s.shared.events.ticket(&k.location).unwrap())]
}
fn submitted_plan(s:&PhysicalTransfers,id:u64)->crate::global_param::session_allocation::AllocationSubmission {
    let state=s.shared.state.lock();
    let WorkPlan::Allocation(work)=&state.jobs[&id].pending.as_ref().unwrap().plan else {panic!("allocation fixture")};
    work.plan.clone()
}
#[derive(Default)]
struct Metadata {batches:Mutex<Vec<usize>>,gate:AtomicBool,entered:AtomicBool,resume:omni_native_runtime::io::Notify}
#[async_trait::async_trait]
impl ReplicaMetadata for Metadata {
    async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
    async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
    async fn publish_requests(&self,r:&[Publication])->Result<Vec<Result<()>>> {Ok(r.iter().map(|_|Ok(())).collect())}
    async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {self.record(1).await}
    async fn withdraw_batch(&self,r:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {self.record(r.len()).await}
}
impl Metadata {async fn record(&self,n:usize)->Result<()> {
    self.batches.lock().push(n);
    if self.gate.load(Ordering::Acquire) {self.entered.store(true,Ordering::Release);self.resume.notified().await;}
    Ok(())
}}

#[test]
fn reclaim_wave_zero_single_cancel_geometry_and_fifo_projection_budget() {
    let backend=Arc::new(LocalTransport::default());let target=key("host",false);
    backend.register_location(target.location.clone(),8,8).unwrap();
    let scheduler=fixture(Arc::new(ReplicaStore::new(backend)));
    let needs=HashMap::from([(target.location.clone(),1)]);let tickets=blocked(&scheduler,&target);
    assert_eq!(allocation_reclaim_wave(&scheduler.shared,1,&needs,&tickets).needs,needs);
    enqueue(&scheduler,1,plan(&target,1));
    assert!(allocation_reclaim_wave(&scheduler.shared,1,&needs,&tickets).plans.is_empty());
    enqueue(&scheduler,2,plan(&target,2));enqueue(&scheduler,3,plan(&target,2));
    scheduler.shared.state.lock().jobs.get_mut(&3).unwrap().cancel();
    let mut bad=plan(&target,2);bad.branches[0].plan.page_bytes=16;enqueue(&scheduler,4,bad);
    let mut large=plan(&target,1);large.branches[0].plan.read_pages=(0..257).map(page).collect();enqueue(&scheduler,5,large);
    enqueue(&scheduler,6,plan(&target,1));
    let wave=allocation_reclaim_wave(&scheduler.shared,1,&needs,&tickets);
    assert_eq!(wave.plans.len(),1);assert_eq!(wave.needs[&target.location],3,"cancelled/wrong geometry excluded; younger6 cannot pass source-budget head5");
    scheduler.shared.state.lock().jobs.get_mut(&1).unwrap().cancel();
    assert!(allocation_reclaim_wave(&scheduler.shared,1,&needs,&tickets).plans.is_empty());
}

#[test]
fn reclaim_wave_obeys_original_job_and_physical_capacity_bounds() {
    let backend=Arc::new(LocalTransport::default());let target=key("host",false);
    backend.register_location(target.location.clone(),9,8).unwrap();
    let mut scheduler=fixture(Arc::new(ReplicaStore::new(backend)));
    // Exercise the hard wave bound independently of the smaller worker bound.
    Arc::get_mut(&mut scheduler.shared).unwrap().limits.workers=MAX_WAVE*2;
    for id in 1..=256 {enqueue(&scheduler,id,plan(&target,1));}
    let wave=allocation_reclaim_wave(&scheduler.shared,1,&HashMap::from([(target.location.clone(),1)]),&blocked(&scheduler,&target));
    assert_eq!(wave.plans.len(),MAX_WAVE-1);assert_eq!(wave.needs[&target.location],9);
    assert_eq!(scheduler.shared.state.lock().queue.len(),256,"sampling never changes FIFO membership or claims a slot");
}

#[test]
fn reclaim_lookahead_obeys_execution_width_and_preserves_fifo_membership() {
    for workers in [1,2,4,8,128,256] {
        let backend=Arc::new(LocalTransport::default());let target=key("horizon",false);
        backend.register_location(target.location.clone(),512,8).unwrap();
        let mut scheduler=fixture(Arc::new(ReplicaStore::new(backend)));
        Arc::get_mut(&mut scheduler.shared).unwrap().limits.workers=workers;
        for id in 1..=256 {enqueue(&scheduler,id,plan(&target,1));}
        let needs=HashMap::from([(target.location.clone(),1)]);
        let wave=allocation_reclaim_wave(&scheduler.shared,1,&needs,&blocked(&scheduler,&target));
        let expected=workers.min(MAX_WAVE);
        assert_eq!(wave.plans.len(),expected-1);assert_eq!(wave.needs[&target.location],expected);
        assert_eq!(scheduler.shared.state.lock().queue.len(),256);
    }
}

#[test]
fn reclaim_wave_shared_long_prefix_accepts_zero_delta_and_stops_at_new_namespace_head() {
    let backend=Arc::new(LocalTransport::default());let target=key("long-prefix",false);
    backend.register_location(target.location.clone(),2048,8).unwrap();
    let scheduler=fixture(Arc::new(ReplicaStore::new(backend)));
    let mut current=plan(&target,1);current.branches[0].plan.read_pages=(0..960).map(page).collect();
    for id in 1..=4 {enqueue(&scheduler,id,current.clone());}
    let mut other=current.clone();other.branches[0].plan.read_pages=(0..960).map(|id|PageIdentity {schema:"different".into(),..page(id)}).collect();
    enqueue(&scheduler,5,other);enqueue(&scheduler,6,current);
    let wave=allocation_reclaim_wave(&scheduler.shared,1,&HashMap::from([(target.location.clone(),1)]),&blocked(&scheduler,&target));
    assert_eq!(wave.plans.len(),3);assert_eq!(wave.needs[&target.location],4,
        "shared prefix adds no logical protection; younger6 cannot bypass over-budget namespace5");
}

#[test]
fn allocation_target_subset_reuses_complete_registered_owner_without_unrelated_reclaim() {omni_native_runtime::task::block_on(async {
    let backend=Arc::new(LocalTransport::default());let keys=(0..3).map(|i|key(&format!("target-{i}"),false)).collect::<Vec<_>>();
    for key in &keys {backend.register_location(key.location.clone(),8,8).unwrap();}
    backend.bind_aligned_group(&keys[..2].iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();
    let store=Arc::new(ReplicaStore::new(backend.clone()));let allocations=backend.allocate_aligned_group(&keys[..2].iter().map(|key|(key.location.clone(),8,8)).collect::<Vec<_>>()).unwrap();
    let mut rows=Vec::new();
    for (component,key) in keys[..2].iter().enumerate() {for id in 0..8 {
        let allocation=allocations[component][id].clone();
        assert!(matches!(backend.write_replica(&allocation,&[id as u8;8]),Completion::Complete));
        rows.push((PageIdentity {component:format!("field-{component}").into(),..page(id as u64)},key.clone(),allocation));
    }}
    drop(store.adopt_completed(&rows,||{}).await.unwrap());
    for id in 0..8 {drop(store.initialize(&page(id),&keys[2],&[id as u8;8]).await.unwrap());}
    let group=AllocationGroup {persistent_workspace:false,reuse:None,aligned:true,branches:keys.iter().enumerate()
        .map(|(index,key)|crate::global_param::allocation_group::AllocationBranch {branch:index as u64,plan:plan(key,1).branches.remove(0).plan}).collect()};
    let needs=HashMap::from([(keys[0].location.clone(),1),(keys[1].location.clone(),4),(keys[2].location.clone(),1)]);
    let tickets=vec![(keys[1].location.clone(),store.capacity_events().unwrap().ticket(&keys[1].location).unwrap())];
    let targets=allocation_reclaim_targets(&store,&group,&needs,&needs,&tickets);
    assert_eq!(targets.len(),2);assert!(targets.iter().all(|(key,_,_)|key!=&keys[2]));
    let groups=store.reclaim_target_groups(targets.iter().map(|(key,_,_)|key));assert_eq!(groups.len(),1);assert_eq!(groups[0].0,&keys[0]);
    let scheduler=fixture(store);
    reclaim_capacity(&scheduler.shared,&targets,&HashSet::new(),false).await.unwrap();
    for key in &keys[..2] {assert_eq!(backend.pool_usage(&key.location).unwrap().available,4,
        "owner demand takes the larger member demand, even though its stable anchor requested only1");}
    assert_eq!(backend.pool_usage(&keys[2].location).unwrap().available,0,"unrelated owner remains cached");
})}

#[test]
fn long_prefix_wave_reduces_real_host_file_withdrawals_and_keeps_source_pages() {omni_native_runtime::task::block_on(async {
    for file in [false,true] {
        let mut measurements=Vec::new();
        for coalesced in [false,true] {
            let backend=Arc::new(LocalTransport::default());let target=key("long-prefix",file);let dir=tempfile::tempdir().unwrap();
            if file {backend.register_temporary_file_location(target.location.clone(),dir.path(),968,8,crate::memory::FileDurability::SyncData).unwrap();}
            else {backend.register_location(target.location.clone(),968,8).unwrap();}
            let metadata=Arc::new(Metadata::default());let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));for id in 0..968 {drop(store.initialize(&page(id),&target,&[id as u8;8]).await.unwrap());}
            let reader=store.acquire(&page(0),&target).unwrap();let scheduler=fixture(store.clone());
            let mut current=plan(&target,1);current.branches[0].plan.read_pages=(0..960).map(page).collect();
            for id in 1..=8 {enqueue(&scheduler,id,current.clone());}
            let needs=HashMap::from([(target.location.clone(),1)]);let tickets=blocked(&scheduler,&target);
            if coalesced {
                reclaim_allocation_capacity_wave(&scheduler.shared,1,&current,&needs,&tickets).await.unwrap();
            } else {
                // Frozen old 256-row protection budget rule rejects the first queued 960-row
                // source. Each original allocation therefore reclaims alone.
                assert!(current.read_count()>256);
                let mut protected=HashSet::new();current.extend_logical_protection(&mut protected);
                for needed in 1..=8 {reclaim_capacity(&scheduler.shared,&[(target.clone(),needed,needed)],&protected,false).await.unwrap();}
            }
            let batches=metadata.batches.lock().clone();assert_eq!(batches.iter().sum::<usize>(),8);
            assert_eq!(backend.pool_usage(&target.location).unwrap().available,8);
            assert_eq!(reader.read().unwrap(),[0;8]);
            assert_eq!(store.acquire(&page(959),&target).unwrap().read().unwrap(),[959u16 as u8;8]);
            measurements.push(batches.len());
        }
        assert!(measurements[0] > measurements[1] && measurements[1] == 1, "expected coalesced wave (1) to reduce withdrawals vs per-request ({:?})", measurements);
        eprintln!("LONG_PREFIX_RECLAIM_BATCH file={file} old_withdrawals={} coalesced_withdrawals={} freed=8 source_pages=960",measurements[0],measurements[1]);
    }
})}

#[test]
fn reclaim_wave_host_and_file_batch_preserve_queued_sources_and_real_readers() {omni_native_runtime::task::block_on(async {
    for file in [false,true] {
        let backend=Arc::new(LocalTransport::default());let target=key("target",file);let dir=tempfile::tempdir().unwrap();
        if file {backend.register_temporary_file_location(target.location.clone(),dir.path(),12,8,crate::memory::FileDurability::SyncData).unwrap();}
        else {backend.register_location(target.location.clone(),12,8).unwrap();}
        let metadata=Arc::new(Metadata::default());let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));for id in 1..=12 {drop(store.initialize(&page(id),&target,&[id as u8;8]).await.unwrap());}
        let reader=store.acquire(&page(2),&target).unwrap();let scheduler=fixture(store.clone());
        let current=plan(&target,1);enqueue(&scheduler,1,current.clone());
        for id in 2..=8 {let mut group=plan(&target,1);group.branches[0].plan.read_pages.expanded_mut().push(page(1));enqueue(&scheduler,id,group);}
        reclaim_allocation_capacity_wave(&scheduler.shared,1,&current,&HashMap::from([(target.location.clone(),1)]),&blocked(&scheduler,&target)).await.unwrap();
        assert_eq!(*metadata.batches.lock(),vec![8],"one canonical metadata batch replaces eight single-page withdrawals");
        assert_eq!(backend.pool_usage(&target.location).unwrap().available,8);
        assert_eq!(store.acquire(&page(1),&target).unwrap().read().unwrap(),[1;8]);assert_eq!(reader.read().unwrap(),[2;8]);
        let allocated=backend.allocate_replicas(&target.location,8,8).unwrap();
        for allocation in &allocated {assert!(matches!(backend.write_replica(allocation,&[91;8]),Completion::Complete));assert_eq!(backend.read_replica(allocation).unwrap(),[91;8]);}
        backend.free_replicas(&allocated).unwrap();assert_eq!(backend.pool_usage(&target.location).unwrap().available,8);
    }
})}

#[test]
fn reclaim_wave_cancellation_during_withdrawal_joins_original_physical_batch() {omni_native_runtime::task::block_on(async {
    use std::{future::Future,task::{Context,Poll,Waker}};
    let backend=Arc::new(LocalTransport::default());let target=key("host",false);backend.register_location(target.location.clone(),8,8).unwrap();
    let metadata=Arc::new(Metadata::default());let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));for id in 1..=8 {drop(store.initialize(&page(id),&target,&[7;8]).await.unwrap());}
    let scheduler=fixture(store.clone());let current=plan(&target,1);
    for id in 1..=8 {enqueue(&scheduler,id,current.clone());}
    metadata.gate.store(true,Ordering::Release);
    let needs=HashMap::from([(target.location.clone(),1)]);let tickets=blocked(&scheduler,&target);
    let mut future=Box::pin(reclaim_allocation_capacity_wave(&scheduler.shared,1,&current,&needs,&tickets));
    let deadline=Instant::now()+Duration::from_secs(5);
    while !metadata.entered.load(Ordering::Acquire) {
        assert!(matches!(future.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        assert!(Instant::now()<deadline);omni_native_runtime::task::yield_once().await;
    }
    for job in scheduler.shared.state.lock().jobs.values_mut() {job.cancel();}
    assert_eq!(backend.pool_usage(&target.location).unwrap().available,0);
    assert!(matches!(future.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
    metadata.resume.notify_one();future.await.unwrap();
    assert_eq!(*metadata.batches.lock(),vec![8]);assert_eq!(backend.pool_usage(&target.location).unwrap().available,8);
    assert!(allocation_reclaim_wave(&scheduler.shared,1,&needs,&tickets).plans.is_empty());
})}

struct UnknownFree {local:Arc<LocalTransport>,fail:AtomicBool,calls:AtomicUsize}
impl Transport for UnknownFree {
    fn capacity_events(&self)->Option<Arc<CapacityEvents>> {self.local.capacity_events()}
    fn pool_usage(&self,l:&Location)->Result<crate::memory::PoolUsage> {self.local.pool_usage(l)}
    fn allocate_replica(&self,l:&Location,n:usize)->Result<Allocation> {self.local.allocate_replica(l,n)}
    fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.local.write_replica(a,b)}
    fn free_group(&self,a:&[Allocation])->Result<()> {self.calls.fetch_add(1,Ordering::Relaxed);
        if self.fail.load(Ordering::Acquire) {Err(DataFlowError::Quarantined("unknown physical free".into()))} else {self.local.free_group(a)}}
}
#[test]
fn reclaim_wave_unknown_free_quarantines_whole_claim_without_capacity_credit() {omni_native_runtime::task::block_on(async {
    let backend=Arc::new(UnknownFree {local:Arc::new(LocalTransport::default()),fail:AtomicBool::new(false),calls:AtomicUsize::new(0)});
    let target=key("host",false);backend.local.register_location(target.location.clone(),8,8).unwrap();
    let store=Arc::new(ReplicaStore::new(backend.clone()));for id in 1..=8 {drop(store.initialize(&page(id),&target,&[7;8]).await.unwrap());}
    let scheduler=fixture(store.clone());let current=plan(&target,1);for id in 1..=8 {enqueue(&scheduler,id,current.clone());}
    backend.fail.store(true,Ordering::Release);
    reclaim_allocation_capacity_wave(&scheduler.shared,1,&current,&HashMap::from([(target.location.clone(),1)]),&blocked(&scheduler,&target)).await.unwrap();
    assert_eq!(backend.calls.load(Ordering::Relaxed),1);assert_eq!(backend.local.pool_usage(&target.location).unwrap().available,0);
    for id in 1..=8 {
        let rows=store.snapshot(&page(id)).unwrap();assert_eq!(rows.len(),1);
        assert_eq!(rows[0].phase,crate::global_param::replicas::ReplicaPhase::Quarantined);
        assert!(store.acquire(&page(id),&target).is_err(),"non-Ready phase cannot authorize a read");
    }
    assert!(backend.local.allocate_replica(&target.location,8).is_err(),"unknown IO is never free capacity");
})}

#[test]
#[ignore="manual same-binary physical Host/File batch-vs-single CPU and metadata-count experiment"]
fn reclaim_wave_local_cost() {omni_native_runtime::task::block_on(async {
    for file in [false,true] {for count in [1usize,8,128] {for round in 0..7 {for candidate in if round%2==0 {[false,true]} else {[true,false]} {
        let backend=Arc::new(LocalTransport::default());let target=key("target",file);let dir=tempfile::tempdir().unwrap();
        if file {backend.register_temporary_file_location(target.location.clone(),dir.path(),count,8,crate::memory::FileDurability::SyncData).unwrap();}
        else {backend.register_location(target.location.clone(),count,8).unwrap();}
        let metadata=Arc::new(Metadata::default());let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));for id in 1..=count {drop(store.initialize(&page(id as u64),&target,&[7;8]).await.unwrap());}
        let scheduler=fixture(store.clone());let current=plan(&target,1);for id in 1..=count {enqueue(&scheduler,id as u64,current.clone());}
        let needs=HashMap::from([(target.location.clone(),1)]);let tickets=blocked(&scheduler,&target);let mut reserved=Vec::new();
        let submission=submitted_plan(&scheduler,1);submission.check_footprint(&scheduler.shared.events).unwrap();
        let process_cpu=process_cpu_ns();let began=Instant::now();
        for _ in 0..count {
            if candidate {
                if backend.pool_usage(&target.location).unwrap().available==0 {
                    reclaim_allocation_capacity_wave_observed(&scheduler.shared,1,&submission,&needs,&tickets,(0,0)).await.unwrap();
                }
            } else {reclaim_allocation_capacity(&scheduler.shared,&current,&needs,&tickets).await.unwrap();}
            reserved.push(backend.allocate_replica(&target.location,8).unwrap());
        }
        let wall=began.elapsed().as_nanos();let process_cpu=process_cpu_ns()-process_cpu;
        for allocation in &reserved {assert!(matches!(backend.write_replica(allocation,&[91;8]),Completion::Complete));assert_eq!(backend.read_replica(allocation).unwrap(),[91;8]);}
        backend.free_replicas(&reserved).unwrap();assert_eq!(backend.pool_usage(&target.location).unwrap().available,count);
        let batches=metadata.batches.lock();assert_eq!(batches.iter().sum::<usize>(),count);
        assert_eq!(batches.len(),if candidate {count.div_ceil(scheduler.shared.limits.workers.min(MAX_WAVE))} else {count});
        // Wall includes the existing native retirement queue. No thread CPU
        // clock spans an await; process CPU is sampled by the outer runner.
        eprintln!("reclaim_wave_local {}",serde_json::json!({"file":file,"count":count,"round":round,"candidate":candidate,
            "wall_ns":wall,"process_cpu_ns":process_cpu,"metadata_batches":&*batches,"payload_bytes":count*8}));
    }}}}
})}

fn process_cpu_ns()->u64 {
    let mut usage:libc::rusage=unsafe {std::mem::zeroed()};
    assert_eq!(unsafe {libc::getrusage(libc::RUSAGE_SELF,&mut usage)},0);
    ((usage.ru_utime.tv_sec+usage.ru_stime.tv_sec) as u64)*1_000_000_000
        +((usage.ru_utime.tv_usec+usage.ru_stime.tv_usec) as u64)*1_000
}

#[test]
#[ignore="manual physical Host/File first-allocation window and total-work A/B"]
fn reclaim_execution_horizon_local_cost() {omni_native_runtime::task::block_on(async {
    for file in [false,true] {for trial in 0..3 {
        for width in if trial%2==0 {[128,8]}else{[8,128]} {
            let backend=Arc::new(LocalTransport::default());let target=key("horizon",file);let directory=tempfile::tempdir().unwrap();
            if file {backend.register_temporary_file_location(target.location.clone(),directory.path(),1088,8,crate::memory::FileDurability::SyncData).unwrap();}
            else {backend.register_location(target.location.clone(),1088,8).unwrap();}
            let metadata=Arc::new(Metadata::default());
            let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));for id in 0..1088 {drop(store.initialize(&page(id),&target,&[id as u8;8]).await.unwrap());}
            // Production prefix matching already retains every source pin.
            // Keep all960 here too: protected-but-idle rows can legitimately
            // split a cursor scan into partial batches before its row limit.
            let readers=(0..960).map(|id|store.acquire(&page(id),&target).unwrap()).collect::<Vec<_>>();
            store.track_reclaim_targets(std::iter::once(&target));store.maintain_reclaim_indexes().await;
            let mut scheduler=fixture(store.clone());Arc::get_mut(&mut scheduler.shared).unwrap().limits.workers=width;
            let mut current=plan(&target,1);current.branches[0].plan.read_pages=(0..960).map(page).collect();
            for id in 1..=128 {enqueue(&scheduler,id,current.clone());}
            let needs=HashMap::from([(target.location.clone(),1)]);let tickets=blocked(&scheduler,&target);
            let submission=submitted_plan(&scheduler,1);submission.check_footprint(&scheduler.shared.events).unwrap();
            let started=Instant::now();let cpu=process_cpu_ns();
            reclaim_allocation_capacity_wave_observed(&scheduler.shared,1,&submission,&needs,&tickets,(0,0)).await.unwrap();
            let first_ms=started.elapsed().as_secs_f64()*1000.;
            assert_eq!(backend.pool_usage(&target.location).unwrap().available,width);
            let mut reserved=Vec::new();
            for _ in 0..128 {
                if backend.pool_usage(&target.location).unwrap().available==0 {
                    reclaim_allocation_capacity_wave_observed(&scheduler.shared,1,&submission,&needs,&tickets,(0,0)).await.unwrap();
                }
                reserved.push(backend.allocate_replica(&target.location,8).unwrap());
            }
            let total_ms=started.elapsed().as_secs_f64()*1000.;let cpu_ms=(process_cpu_ns()-cpu) as f64/1e6;
            assert_eq!(metadata.batches.lock().len(),128usize.div_ceil(width));
            assert_eq!(metadata.batches.lock().iter().sum::<usize>(),128);
            for allocation in &reserved {
                assert!(matches!(backend.write_replica(allocation,&[93;8]),Completion::Complete));
                assert_eq!(backend.read_replica(allocation).unwrap(),[93;8]);
            }
            assert_eq!(readers[0].read().unwrap(),[0;8]);
            assert_eq!(readers[959].read().unwrap(),[959u16 as u8;8]);
            backend.free_replicas(&reserved).unwrap();assert_eq!(backend.pool_usage(&target.location).unwrap().available,128);
            eprintln!("RECLAIM_EXECUTION_HORIZON file={file} trial={trial} width={width} first_ms={first_ms:.6} total_ms={total_ms:.6} process_cpu_ms={cpu_ms:.6} allocations=128");
        }
    }}
})}

#[test]
fn execution_inventory_copy_retry_cancel_and_unknown_preserve_original_evidence() {
    omni_native_runtime::task::block_on(async {
        let backend=Arc::new(LocalTransport::default());let source=key("source",false);let target=key("target",false);
        for key in [&source,&target] {backend.register_location(key.location.clone(),4,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));for id in 1..=3 {drop(store.initialize(&page(id),&source,&[id as u8;8]).await.unwrap());}
        let scheduler=fixture(store);
        let copy=|id|TransferPlan {page:page(id),source:source.clone(),target:target.clone(),kind:TransferKind::Demand,retire_source:false,queue_timeout:None};
        let first=scheduler.submit_batch(vec![copy(1)]).unwrap()[0];
        assert_execution_inventory_for_test(&scheduler.shared);
        assert_eq!(complete_copy_wave_for_test(&scheduler.shared).await,1);
        assert_execution_inventory_for_test(&scheduler.shared);
        assert!(matches!(scheduler.status(first).unwrap(),TransferStatus::Complete {..}));
        assert_eq!(backend.read_replica(&scheduler.shared.store.acquire(&page(1),&target).unwrap().allocation()).unwrap(),[1;8]);
        assert!(scheduler.shared.state.lock().jobs.contains_key(&first.id),"retained receipt stays canonical, outside execution inventory");
        let second=scheduler.submit_batch(vec![copy(2)]).unwrap()[0];
        let mut wave=take(&scheduler.shared).unwrap().unwrap();assert_eq!(wave.len(),1);
        assert_execution_inventory_for_test(&scheduler.shared);
        // Reducer-only capacity outcome: no copy has been issued, so this
        // cannot synthesize a fence for any real in-flight IO.
        let (id,pending)=wave.pop().unwrap();complete(&scheduler.shared,vec![(id,pending,Event::CapacityUnavailable,None)],None);
        assert_execution_inventory_for_test(&scheduler.shared);
        let mut wave=take(&scheduler.shared).unwrap().unwrap();let (id,pending)=wave.pop().unwrap();
        assert!(!scheduler.cancel(second).unwrap(),"running cancellation is intent until original completion");
        assert_execution_inventory_for_test(&scheduler.shared);
        assert!(scheduler.shared.state.lock().executing_ids.contains(&id));
        complete(&scheduler.shared,vec![(id,pending,Event::AbortConfirmed,Some(Outcome::Cancelled))],None);
        assert_execution_inventory_for_test(&scheduler.shared);
        assert!(matches!(scheduler.status(second).unwrap(),TransferStatus::Cancelled));
        let third=scheduler.submit_batch(vec![copy(3)]).unwrap()[0];
        let mut wave=take(&scheduler.shared).unwrap().unwrap();let (id,pending)=wave.pop().unwrap();
        complete(&scheduler.shared,vec![(id,pending,Event::CompletionUnknown,Some(Outcome::Failed("unknown reducer fixture".into())))],None);
        assert_execution_inventory_for_test(&scheduler.shared);
        let state=scheduler.shared.state.lock();
        assert_eq!(state.jobs[&third.id].progress(),Progress::Quarantined);
        assert!(state.jobs[&third.id].quarantined.is_some(),"unknown original pending evidence is retained");
        assert!(state.bytes.quarantined()>0);assert!(state.pages.contains(&page(3)));
        assert!(!state.executing_ids.contains(&third.id));
        // This is an explicit unknown-state test, not a physical-drain success.
    });
}

#[test]
fn execution_inventory_real_host_reader_stays_pending_until_original_mapping_d() {
    omni_native_runtime::task::block_on(async {
        use crate::{global_param::{replicas::ReplicaLease,request_refs::RankComponent},memory::ImportedHostRead};
        use std::os::unix::net::UnixStream;
        let backend=Arc::new(LocalTransport::default());let target=key("reader",false);
        backend.register_location(target.location.clone(),4,8).unwrap();let store=Arc::new(ReplicaStore::new(backend));drop(store.initialize(&page(1),&target,&[17;8]).await.unwrap());
        let scheduler=fixture(store);let owner=scheduler.open_owner().unwrap();
        let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let leases=vec![Arc::new(scheduler.shared.store.acquire(&page(1),&target).unwrap())];
        let read=ReplicaLease::prepare_host_read(&leases).unwrap();let fence=native_fence::NativeFence::host_reader(scope,leases,read);
        scheduler.submit_request_work(owner,1,"reader",vec![(1,())],|_|Ok(vec![Pending {plan:WorkPlan::Reader(reader::ReaderWork {events:fence.clone(),pool:false,pool_location:None}),bytes:0,waiting_for:None,after:vec![],frontier:vec![]}])).unwrap();
        let id={let state=scheduler.shared.state.lock();requests::operation_job(&state,owner,1,1).unwrap()};
        let (server,client)=UnixStream::pair().unwrap();let descriptor=fence.export_host(RankComponent {rank:0,component:0},server).unwrap();
        let mut imported=unsafe {ImportedHostRead::open(descriptor,client).unwrap()};
        native_ready::poll_ready(&scheduler.shared,[id].into_iter().collect(),false,&mut Default::default());
        assert_execution_inventory_for_test(&scheduler.shared);
        assert!(scheduler.shared.state.lock().queue.native.contains(&id));
        assert!(!scheduler.release_request(owner,1).unwrap());
        fence.poll(true);assert!(!fence.ready(),"cancel cannot replace mapping D or release the real reader pin");
        assert_execution_inventory_for_test(&scheduler.shared);
        assert!(!scheduler.shared.state.lock().executing_ids.contains(&id));
        unsafe {imported.close_async().await.unwrap();}
        let until=Instant::now()+Duration::from_secs(3);
        while !fence.ready() {fence.poll(true);assert!(Instant::now()<until);omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();}
        native_ready::poll_ready(&scheduler.shared,[id].into_iter().collect(),false,&mut Default::default());
        let wave=take(&scheduler.shared).unwrap().unwrap();assert_eq!(wave.len(),1);
        assert_execution_inventory_for_test(&scheduler.shared);
        complete(&scheduler.shared,reader::run(&scheduler.shared,wave),None);
        assert_execution_inventory_for_test(&scheduler.shared);
        assert!(scheduler.release_request(owner,1).unwrap());scheduler.close_owner(owner).unwrap();
        assert_execution_inventory_for_test(&scheduler.shared);
    });
}

#[test]
#[should_panic(expected="pending/executing original job missing")]
fn execution_inventory_missing_canonical_job_fails_instead_of_dropping_demand() {
    let backend=Arc::new(LocalTransport::default());let scheduler=fixture(Arc::new(ReplicaStore::new(backend)));
    let mut state=scheduler.shared.state.lock();state.executing_ids.insert(999);
    let _=AllocationDemandSnapshot::capture(&state);
}

#[test]
#[ignore="explicit bounded diagnostics ON real-slot unknown-allocation fault gate"]
fn execution_inventory_unknown_allocation_records_original_event_and_keeps_slot() {
    use crate::diagnostics as history_diagnostics;
    assert!(history_diagnostics::enabled(),"run this gate in its own process with OMNI_FLOW_HISTORY_STAGE_DIAGNOSTICS=1");
    // Actual destination allocation and LocalTransport COW execute normally;
    // then the copy completion reply is faulted. The original allocation must
    // quarantine its real slot. This is not a physical-drain success.
    struct UnknownAllocation {local:Arc<LocalTransport>,copies:AtomicUsize}
    impl Transport for UnknownAllocation {
        fn capacity_events(&self)->Option<Arc<CapacityEvents>> {self.local.capacity_events()}
        fn pool_usage(&self,l:&Location)->Result<crate::memory::PoolUsage> {self.local.pool_usage(l)}
        fn allocate_replica(&self,l:&Location,n:usize)->Result<Allocation> {self.local.allocate_replica(l,n)}
        fn allocate_replicas(&self,l:&Location,n:usize,c:usize)->Result<Vec<Allocation>> {self.local.allocate_replicas(l,n,c)}
        fn allocate_requests(&self,l:&Location,n:usize,c:&[usize])->Result<Vec<Result<Vec<Allocation>>>> {self.local.allocate_requests(l,n,c)}
        fn allocate_group(&self,r:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.local.allocate_group(r)}
        fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.local.write_replica(a,b)}
        fn read_replica(&self,a:&Allocation)->Result<Vec<u8>> {self.local.read_replica(a)}
        fn free_group(&self,a:&[Allocation])->Result<()> {self.local.free_group(a)}
        fn free_replicas(&self,a:&[Allocation])->Result<()> {self.local.free_replicas(a)}
        fn free_replica(&self,a:&Allocation)->Result<()> {self.local.free_replica(a)}
        fn copy_replicas_async(self:Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
            Box::pin(async move {
                let copied=self.local.clone().copy_replicas_async(copies).await;
                assert!(matches!(copied,Completion::Complete),"real COW must finish before reply fault");
                self.copies.fetch_add(1,Ordering::Relaxed);
                Completion::Unknown("COW completion reply lost after real IO".into())
            })
        }
    }
    omni_native_runtime::task::block_on(async {
        let backend=Arc::new(UnknownAllocation {local:Arc::new(LocalTransport::default()),copies:AtomicUsize::new(0)});
        let target=key("unknown-allocation",false);let source=key("unknown-source",false);
        for key in [&target,&source] {backend.local.register_location(key.location.clone(),1,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        drop(store.initialize(&page(1),&source,&[37;8]).await.unwrap());
        let scheduler=fixture(store.clone());let refs=Arc::new(GlobalRequestRefs::new(1,8,store).unwrap());
        let owner=scheduler.open_owner().unwrap();scheduler.bind_global_references(owner,refs.clone()).unwrap();
        let group=AllocationPlan {target:target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![(page(1),source.clone())],scratch_pages:0, cow_copy_bytes: Vec::new()}.into();
        scheduler.submit_allocation_groups(owner,1,vec![(1,group)],refs.clone()).unwrap();
        let id={let state=scheduler.shared.state.lock();requests::operation_job(&state,owner,1,1).unwrap()};
        let before=history_diagnostics::snapshot()["stages"]["mm.allocation.outcome.unknown"]["count"].as_u64().unwrap_or(0);
        let wave=take(&scheduler.shared).unwrap().unwrap();assert_execution_inventory_for_test(&scheduler.shared);
        let finished=run_allocation(&scheduler.shared,wave).await;
        let failure=match &finished[0].3 {Some(Outcome::Failed(error))=>error.as_str(),_=>"no failure text"};
        assert_eq!(finished[0].2,Event::CompletionUnknown,"{failure}");
        complete(&scheduler.shared,finished,None);assert_execution_inventory_for_test(&scheduler.shared);
        let snapshot=history_diagnostics::snapshot();
        assert_eq!(snapshot["stages"]["mm.allocation.outcome.unknown"]["count"].as_u64(),Some(before+1));
        assert_eq!(snapshot["stages"]["mm.allocation.attempt"]["failed"],1);
        assert_eq!(snapshot["stages"]["mm.allocation.attempt"]["success"],0);
        assert_eq!(scheduler.shared.state.lock().jobs[&id].progress(),Progress::Quarantined);
        assert_eq!(backend.copies.load(Ordering::Relaxed),1);assert_eq!(refs.private_quarantined_pages(),1);assert_eq!(backend.local.pool_usage(&target.location).unwrap().available,0);
        assert!(backend.local.allocate_replica(&target.location,8).is_err(),"unknown original slot must not be reused");
    });
}

#[test]
fn macro_reclaim_exhausts_unmounted_fine_pages_before_evicting_macro_block() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let pool = key("macro-reclaim", false);
        // 33 macro blocks * 4 fine pages = 132 (> RECLAIM_CURSOR_MIN_BATCH = 128) + 2 unmounted tail pages.
        // Case A: older unmounted fine pages [1000, 1001] followed by 33 newer
        // mounted macro blocks (132 > RECLAIM_CURSOR_MIN_BATCH = 128) + 2 younger
        // unmounted fine pages [2000, 2001]. Unified LRU fairness must:
        //  1) reclaim older unmounted [1000, 1001] immediately (ReclaimIndex skips
        //     all 132 mounted macro pages without stalling behind the 128-entry window),
        //  2) evict the oldest mounted macro block BEFORE wiping fresher unmounted
        //     short-session pages [2000, 2001].
        let num_blocks = 33u64;
        backend.register_location(pool.location.clone(), (num_blocks * 4 + 4) as usize, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        store.set_macro_page_policy(
            crate::global_param::replicas::macro_page::MacroPagePolicy::with_macro_pages(4).unwrap(),
        );
        drop(store.initialize(&page(1000), &pool, &[10u8; 8]).await.unwrap());
        drop(store.initialize(&page(1001), &pool, &[11u8; 8]).await.unwrap());
        std::thread::sleep(Duration::from_millis(2));
        for blk in 0..num_blocks {
            let base = blk * 4 + 1;
            let ids = [base, base + 1, base + 2, base + 3];
            let allocs = backend.allocate_replicas(&pool.location, 8, 4).unwrap();
            let rows: Vec<_> = ids
                .into_iter()
                .zip(allocs.into_iter())
                .map(|(pid, alloc)| {
                    assert!(matches!(backend.write_replica(&alloc, &[(pid & 0xff) as u8; 8]), Completion::Complete));
                    (page(pid), pool.clone(), alloc)
                })
                .collect();
            drop(
                store
                    .adopt_completed_macro_gated_with_diagnostics(&rows, &ids, None, Some(64), true, || Ok(()), |_| {}, None)
                    .await
                    .unwrap(),
            );
        }
        std::thread::sleep(Duration::from_millis(2));
        drop(store.initialize(&page(2000), &pool, &[20u8; 8]).await.unwrap());
        drop(store.initialize(&page(2001), &pool, &[21u8; 8]).await.unwrap());
        assert_eq!(backend.pool_usage(&pool.location).unwrap().available, 0);

        let protected = HashSet::new();
        reclaim_capacity_group(&store, &pool, &[], 2, 2, &protected, false, false, 1).await;
        assert!(!store.has_ready_replica(&page(1000), &pool), "older unmounted page 1000 must be reclaimed first");
        assert!(!store.has_ready_replica(&page(1001), &pool), "older unmounted page 1001 must be reclaimed first");
        let scope = crate::global_param::replicas::macro_page::MacroScope {
            parameter: "resource".into(),
            revision: "r".into(),
            schema: "s".into(),
            anchor_location: pool.location.clone(),
        };
        // Unified LRU fairness: older macro block 0 must evict to satisfy remaining headroom,
        // while fresher unmounted pages [2000, 2001] and the newest macro block remain intact.
        assert!(
            store.macro_directory().get_block(&scope, 4).is_none(),
            "oldest macro block must evict before fresher unmounted short-session pages"
        );
        assert!(
            store.has_ready_replica(&page(2000), &pool) && store.has_ready_replica(&page(2001), &pool),
            "fresher unmounted pages [2000, 2001] must not be wiped before older macro blocks"
        );
        assert!(
            store.macro_directory().get_block(&scope, num_blocks * 4).is_some(),
            "newest macro block must remain mounted"
        );
    });
}

#[test]
fn fine_sequence_reclaim_evicts_tail_to_head_preserving_contiguous_prefix() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let gpu = key("seq-gpu", false);
        let host = key("seq-host", false);
        backend.register_location(gpu.location.clone(), 4, 8).unwrap();
        backend.register_location(host.location.clone(), 4, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            "resource".into(),
            "r".into(),
            "s".into(),
        );
        store.prefix_topology().register_sequence(&ns, &[1, 2, 3, 4]);
        // Initialize in forward order so head page 1 has the OLDEST timestamp and tail page 4 is NEWEST.
        for pid in 1u64..=4 {
            drop(store.initialize(&page(pid), &gpu, &[pid as u8; 8]).await.unwrap());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let protected = HashSet::new();
        // Reclaim 2 slots from gpu (capacity 4 < 8 so headroom = 0): MUST evict tail [4, 3], NOT head [1, 2]!
        reclaim_capacity_group(&store, &gpu, &[], 2, 2, &protected, false, false, 1).await;
        assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 2);
        assert!(store.has_ready_replica(&page(1), &gpu), "prefix root page 1 must survive tail reclaim");
        assert!(store.has_ready_replica(&page(2), &gpu), "prefix page 2 must survive tail reclaim");
        assert!(!store.has_ready_replica(&page(3), &gpu), "tail page 3 must be reclaimed before head");
        assert!(!store.has_ready_replica(&page(4), &gpu), "tail page 4 must be reclaimed first");

        // Restore [3, 4] on host only while [1, 2] live on both gpu and host; Host unbacked reclaim
        // MUST evict [4, 3] first rather than deleting head [1, 2] while tail [3, 4] exists!
        drop(store.copy(&page(1), &gpu, &host).await.unwrap());
        drop(store.copy(&page(2), &gpu, &host).await.unwrap());
        drop(store.initialize(&page(3), &host, &[3u8; 8]).await.unwrap());
        drop(store.initialize(&page(4), &host, &[4u8; 8]).await.unwrap());
        reclaim_capacity_group(&store, &host, &[], 2, 2, &protected, false, false, 1).await;
        assert!(store.has_ready_replica(&page(1), &host));
        assert!(store.has_ready_replica(&page(2), &host));
        assert!(!store.has_ready_replica(&page(3), &host));
        assert!(!store.has_ready_replica(&page(4), &host));
    });
}

#[test]
fn hisparse_sparse_backed_demotion_allows_interior_gpu_eviction_while_preserving_union_closure() {
    omni_native_runtime::task::block_on(async {
        use crate::global_param::policy::MatchPolicy;
        use crate::global_param::tier_cost::TierEvictionPolicy;
        let backend = Arc::new(LocalTransport::default());
        let gpu = key("hisparse-gpu", false);
        let host = key("hisparse-host", false);
        backend.register_location(gpu.location.clone(), 4, 8).unwrap();
        backend.register_location(host.location.clone(), 4, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        store.set_parameter_match_policy(
            "resource",
            MatchPolicy {
                eviction_policy: TierEvictionPolicy::SparseBackedDemotion,
                ..Default::default()
            },
        );
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            "resource".into(),
            "r".into(),
            "s".into(),
        );
        store.prefix_topology().register_sequence(&ns, &[1, 2, 3, 4]);
        for pid in 1u64..=4 {
            drop(store.initialize(&page(pid), &gpu, &[pid as u8; 8]).await.unwrap());
            drop(store.copy(&page(pid), &gpu, &host).await.unwrap());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Protect pages 1, 3, 4 on GPU so ONLY backed interior page 2 is eligible for sparse demotion!
        let mut protected = HashSet::new();
        protected.insert(page(1).logical_key());
        protected.insert(page(3).logical_key());
        protected.insert(page(4).logical_key());
        reclaim_capacity_group(&store, &gpu, &[], 1, 1, &protected, true, false, 1).await;
        assert!(!store.has_ready_replica(&page(2), &gpu), "Hi-Sparse backed interior page 2 must demote from GPU");
        assert!(store.has_ready_replica(&page(2), &host), "page 2 remains resident on Host");
        assert!(store.has_ready_replica(&page(1), &gpu));
        assert!(store.has_ready_replica(&page(3), &gpu));
        assert!(store.has_ready_replica(&page(4), &gpu));

        // On Host, unbacked deletion of page 2 MUST STILL BE BLOCKED by union_children (3, 4 still live)!
        let mut host_protected = HashSet::new();
        host_protected.insert(page(1).logical_key());
        host_protected.insert(page(3).logical_key());
        host_protected.insert(page(4).logical_key());
        reclaim_capacity_group(&store, &host, &[], 1, 1, &host_protected, false, false, 1).await;
        assert!(
            store.has_ready_replica(&page(2), &host),
            "last local copy of interior page 2 on Host must NOT be deleted while tail [3, 4] lives"
        );
    });
}

#[test]
fn multinode_dp_master_dcp2_reclaim_retires_remote_sibling_tail_in_lockstep_and_respects_leases() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::for_endpoint("node-a:4000", 1).unwrap());
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let node_a_dcp0 = ReplicaKey {
            layout: "kv_full".into(),
            location: Location {
                endpoint: "node-a:4000".into(),
                epoch: 1,
                pool: "gpu_dcp0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let node_b_dcp1 = ReplicaKey {
            layout: "kv_full".into(),
            location: Location {
                endpoint: "node-b:4000".into(),
                epoch: 2,
                pool: "gpu_dcp1".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        backend.register_location(node_a_dcp0.location.clone(), 4, 8).unwrap();
        backend
            .register_remote_slots(
                node_b_dcp1.location.clone(),
                4,
                8,
                crate::memory::CopyBackingBinding {
                    deployment_id: "dep".into(),
                    group_id: "grp".into(),
                    layout_id: "kv_full".into(),
                    master_endpoint: "node-a:4000".into(),
                    master_epoch: 1,
                },
            )
            .unwrap();
        store.register_target_page_stripe(
            &node_a_dcp0,
            crate::service::models::PageStripe { stride: 2, first: 0 },
        );
        store.register_target_page_stripe(
            &node_b_dcp1,
            crate::service::models::PageStripe { stride: 2, first: 1 },
        );
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            "resource".into(),
            "r".into(),
            "s".into(),
        );
        store.prefix_topology().register_sequence(&ns, &[10, 11, 12, 13, 14, 15, 16, 17]);
        for pid in 10u64..=17 {
            let target = if pid % 2 == 0 { &node_a_dcp0 } else { &node_b_dcp1 };
            let alloc = backend.allocate_replicas(&target.location, 8, 1).unwrap().remove(0);
            drop(store.adopt_completed_local(&[(page(pid), target.clone(), alloc)], |_| {}).await.unwrap());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Node A (dcp0) is full (4/4) and needs 1 slot (unbacked).
        // P16 on Node A has child P17 on Node B -> DP Master must retire P17 on Node B
        // AND P16 on Node A in lockstep instead of deadlocking!
        let protected = HashSet::new();
        reclaim_capacity_group(&store, &node_a_dcp0, &[], 1, 1, &protected, false, false, 1).await;
        assert!(!store.has_ready_replica(&page(17), &node_b_dcp1), "Node B sibling tail P17 must retire in lockstep");
        assert!(!store.has_ready_replica(&page(16), &node_a_dcp0), "Node A tail P16 must retire once P17 is retired");
        assert!(store.has_ready_replica(&page(14), &node_a_dcp0));
        assert!(store.has_ready_replica(&page(15), &node_b_dcp1));

        // If an active reader leases P15 on Node B, Node A MUST NOT evict P15 or its ancestor P14!
        let active_lease = store.acquire(&page(15), &node_b_dcp1).unwrap();
        reclaim_capacity_group(&store, &node_a_dcp0, &[], 2, 2, &protected, false, false, 1).await;
        assert!(store.has_ready_replica(&page(15), &node_b_dcp1), "leased P15 on Node B must stay intact");
        assert!(store.has_ready_replica(&page(14), &node_a_dcp0), "ancestor P14 on Node A must stay intact while P15 is leased");
        drop(active_lease);
    });
}

#[test]
fn hisparse_heterogeneous_cpu_gpu_l1_unified_slots_protected_from_preload_and_tier_role() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::for_endpoint("master:4000", 1).unwrap());
        let binding = crate::memory::CopyBackingBinding {
            deployment_id: "dep".into(),
            group_id: "grp".into(),
            layout_id: "kv_full".into(),
            master_endpoint: "master:4000".into(),
            master_epoch: 1,
        };
        // Heterogeneous L1: layer 0 on CPU (lexicographically smaller name!), layer 1 on GPU,
        // sharing ONE unified aligned_group with identical slot count (4 slots).
        let l1_cpu = ReplicaKey {
            layout: "kv_full".into(),
            location: Location {
                endpoint: "node-a:4000".into(),
                epoch: 2,
                pool: "a_l1_cpu_layer0".into(),
                storage: StorageMedium::Host { numa: None, pinned: true },
            },
        };
        let l1_gpu = ReplicaKey {
            layout: "kv_full".into(),
            location: Location {
                endpoint: "node-a:4000".into(),
                epoch: 2,
                pool: "z_l1_gpu_layer1".into(),
                storage: StorageMedium::Device { device: 0 },
            },
        };
        let cold_l2 = ReplicaKey {
            layout: "kv_full".into(),
            location: Location {
                endpoint: "node-a:4000".into(),
                epoch: 2,
                pool: "cold_l2_host".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let cold_l3 = ReplicaKey {
            layout: "kv_full".into(),
            location: Location {
                endpoint: "node-a:4000".into(),
                epoch: 2,
                pool: "cold_l3_ssd".into(),
                storage: StorageMedium::File { volume: "nvme0".into() },
            },
        };
        backend.register_remote_slots(l1_cpu.location.clone(), 4, 8, binding.clone()).unwrap();
        backend.register_remote_slots(l1_gpu.location.clone(), 4, 8, binding.clone()).unwrap();
        backend.register_remote_slots(cold_l2.location.clone(), 4, 8, binding.clone()).unwrap();
        backend.register_remote_slots(cold_l3.location.clone(), 4, 8, binding).unwrap();
        backend.bind_aligned_group(&[l1_cpu.location.clone(), l1_gpu.location.clone()]).unwrap();

        let store = Arc::new(ReplicaStore::new(backend.clone()));
        // Unified aligned allocation yields IDENTICAL slot indices for CPU layer 0 and GPU layer 1!
        let aligned = backend
            .allocate_aligned_group(&[(l1_cpu.location.clone(), 8, 2), (l1_gpu.location.clone(), 8, 2)])
            .unwrap();
        assert_eq!(aligned[0][0].slot, aligned[1][0].slot);
        assert_eq!(aligned[0][1].slot, aligned[1][1].slot);
        backend.free_group(&aligned.into_iter().flatten().collect::<Vec<_>>()).unwrap();

        // Logical tier role: CPU layer bound with GPU layer is automatically PrimaryL1!
        assert_eq!(
            store.pool_tier_role(&l1_cpu.location),
            crate::global_param::tier_cost::PoolTierRole::PrimaryL1
        );
        assert_eq!(
            store.pool_tier_role(&l1_gpu.location),
            crate::global_param::tier_cost::PoolTierRole::PrimaryL1
        );
        assert_eq!(
            store.pool_tier_role(&cold_l2.location),
            crate::global_param::tier_cost::PoolTierRole::ColdTier
        );
        // Even though the lexicographic anchor is `a_l1_cpu_layer0`, aligned_group_has_device is true!
        assert!(store.aligned_group_has_device(&l1_cpu.location));
        assert!(!store.aligned_group_has_device(&cold_l2.location));

        // Fill L1 CPU+GPU (all 4 slots) and verify speculative cold preload NEVER evicts L1 CPU!
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 8,
                reserved_demand: 2,
                max_records: 32,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        for pid in 1u64..=4 {
            let batch = backend
                .allocate_aligned_group(&[(l1_cpu.location.clone(), 8, 1), (l1_gpu.location.clone(), 8, 1)])
                .unwrap();
            drop(
                store
                    .adopt_completed_local(
                        &[
                            (page(pid), l1_cpu.clone(), batch[0][0].clone()),
                            (page(pid), l1_gpu.clone(), batch[1][0].clone()),
                        ],
                        |_| {},
                    )
                    .await
                    .unwrap(),
            );
        }
        let evicted_l1 = reclaim_preload_capacity(&scheduler.shared, &[l1_cpu.clone()], &HashSet::new())
            .await
            .unwrap();
        assert!(!evicted_l1, "speculative preload must never evict Hi-Sparse CPU-L1 layer");
        assert!(store.has_ready_replica(&page(1), &l1_cpu));
        assert!(store.has_ready_replica(&page(1), &l1_gpu));

        // Tier routes for CPU-L1 resolve cold L2 (Host) and L3 (File) without looping back to L1!
        let tiers = crate::global_param::transfers::TierMaintenance::new(vec![
            crate::global_param::transfers::TierPolicy {
                watermark_enabled: true,
                source: l1_cpu.clone(),
                target: cold_l2.clone(),
                high_percent: 80,
                low_percent: 50,
                batch_pages: 4,
            },
            crate::global_param::transfers::TierPolicy {
                watermark_enabled: true,
                source: cold_l2.clone(),
                target: cold_l3.clone(),
                high_percent: 80,
                low_percent: 50,
                batch_pages: 4,
            },
        ])
        .unwrap();
        assert_eq!(tiers.preload_fallback_with_store(&l1_cpu, "k", &store), Some(cold_l2.clone()));
        assert_eq!(tiers.preload_feedback_with_store(&l1_cpu, "k", false, &store), Some(cold_l2.clone()));
        assert_eq!(tiers.preload_feedback_with_store(&l1_cpu, "k", true, &store), Some(cold_l3));
    });
}

#[test]
fn multinode_dp_master_multilayer_dcp2_retires_all_aligned_layers_in_lockstep() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::for_endpoint("node-a:4000", 1).unwrap());
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let binding = crate::memory::CopyBackingBinding {
            deployment_id: "dep".into(),
            group_id: "grp".into(),
            layout_id: "kv_full".into(),
            master_endpoint: "node-a:4000".into(),
            master_epoch: 1,
        };
        let mk_key = |ep: &str, epoch: u64, pool: &str| ReplicaKey {
            layout: "kv_full".into(),
            location: Location {
                endpoint: ep.into(),
                epoch,
                pool: pool.into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let layers = ["l0", "l1", "l2"];
        let dcp0: Vec<ReplicaKey> = layers
            .iter()
            .map(|l| mk_key("node-a:4000", 1, &format!("dcp0_{l}")))
            .collect();
        let dcp1: Vec<ReplicaKey> = layers
            .iter()
            .map(|l| mk_key("node-b:4000", 2, &format!("dcp1_{l}")))
            .collect();
        for k in &dcp0 {
            backend.register_location(k.location.clone(), 4, 8).unwrap();
            store.register_target_page_stripe(k, crate::service::models::PageStripe { stride: 2, first: 0 });
        }
        for k in &dcp1 {
            backend.register_remote_slots(k.location.clone(), 4, 8, binding.clone()).unwrap();
            store.register_target_page_stripe(k, crate::service::models::PageStripe { stride: 2, first: 1 });
        }
        let dcp0_locs: Vec<Location> = dcp0.iter().map(|k| k.location.clone()).collect();
        let dcp1_locs: Vec<Location> = dcp1.iter().map(|k| k.location.clone()).collect();
        backend.bind_aligned_group(&dcp0_locs).unwrap();
        backend.bind_aligned_group(&dcp1_locs).unwrap();

        let mk_page = |comp: &str, pid: u64| PageIdentity {
            parameter: "resource".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: comp.into(),
            page_id: pid,
        };
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            "resource".into(),
            "r".into(),
            "s".into(),
        );
        store.prefix_topology().register_sequence(&ns, &[10, 11, 12, 13, 14, 15, 16, 17]);
        for pid in 10u64..=17 {
            let (keys, locs) = if pid % 2 == 0 { (&dcp0, &dcp0_locs) } else { (&dcp1, &dcp1_locs) };
            let req: Vec<_> = locs.iter().map(|l| (l.clone(), 8usize, 1usize)).collect();
            let allocs = backend.allocate_aligned_group(&req).unwrap();
            let rows: Vec<_> = layers
                .iter()
                .zip(keys.iter())
                .zip(allocs.into_iter())
                .map(|((comp, k), mut a)| (mk_page(comp, pid), k.clone(), a.remove(0)))
                .collect();
            drop(store.adopt_completed_local(&rows, |_| {}).await.unwrap());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Node A (dcp0) needs 2 slots across all 3 aligned layers:
        // must retire [P17, P15] on ALL 3 layers of Node B AND [P16, P14] on ALL 3 layers of Node A!
        reclaim_capacity_group(&store, &dcp0[0], &dcp0_locs, 2, 2, &HashSet::new(), false, false, 1).await;
        for (idx, comp) in layers.iter().enumerate() {
            assert!(!store.has_ready_replica(&mk_page(comp, 17), &dcp1[idx]));
            assert!(!store.has_ready_replica(&mk_page(comp, 16), &dcp0[idx]));
            assert!(!store.has_ready_replica(&mk_page(comp, 15), &dcp1[idx]));
            assert!(!store.has_ready_replica(&mk_page(comp, 14), &dcp0[idx]));
            assert!(store.has_ready_replica(&mk_page(comp, 12), &dcp0[idx]));
            assert!(store.has_ready_replica(&mk_page(comp, 13), &dcp1[idx]));
        }
    });
}

#[test]
fn unbacked_macro_reclaim_cascades_inverted_cold_tail_without_deadlock() {
    use crate::transport::Transport;
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let gpu = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "gpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        let cpu = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "cpu0".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        backend.register_location(gpu.location.clone(), 4, 8).unwrap();
        backend.register_location(cpu.location.clone(), 4, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        store.set_macro_page_policy(
            crate::global_param::replicas::macro_page::MacroPagePolicy::with_macro_pages(4).unwrap(),
        );
        let mk = |pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "k".into(),
            page_id: pid,
        };
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            "kv".into(),
            "r".into(),
            "s".into(),
        );
        // Register sequence [1..=6]: macro block [1..=4] resides ONLY on GPU, while
        // tail pages [5, 6] reside ONLY on CPU (after tail offload+retire from GPU -> CPU).
        store.prefix_topology().register_sequence(&ns, &[1, 2, 3, 4, 5, 6]);
        let gpu_allocs = backend.allocate_replicas(&gpu.location, 8, 4).unwrap();
        let gpu_rows: Vec<_> = (1u64..=4)
            .zip(gpu_allocs.into_iter())
            .map(|(pid, alloc)| (mk(pid), gpu.clone(), alloc))
            .collect();
        drop(
            store
                .adopt_completed_macro_gated_with_diagnostics(
                    &gpu_rows,
                    &[1, 2, 3, 4],
                    None,
                    Some(64),
                    true,
                    || Ok(()),
                    |_| {},
                    None,
                )
                .await
                .unwrap(),
        );
        for pid in [5u64, 6u64] {
            drop(store.initialize(&mk(pid), &cpu, &[pid as u8; 8]).await.unwrap());
        }
        assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 0);
        // Unbacked reclaim on GPU must cascade-evict [6, 5] off CPU first and then
        // atomically evict macro block [1..=4] off GPU with zero orphan fragments.
        reclaim_capacity_group(
            &store,
            &gpu,
            std::slice::from_ref(&gpu.location),
            4,
            4,
            &HashSet::new(),
            false,
            false,
            1,
        )
        .await;
        assert_eq!(backend.pool_usage(&gpu.location).unwrap().available, 4);
        for pid in 1u64..=4 {
            assert!(!store.has_ready_replica(&mk(pid), &gpu), "gpu page {pid} leaked");
        }
        for pid in [5u64, 6u64] {
            assert!(!store.has_ready_replica(&mk(pid), &cpu), "orphan cpu tail {pid} leaked");
        }
    });
}

#[test]
fn cold_tier_reclaim_preserves_handoff_protected_pages_even_without_downstream_route() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let ssd_dir = tempfile::tempdir().unwrap();
        let ssd_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "ssd0".into(),
            storage: StorageMedium::File { volume: "ssd".into() },
        };
        backend
            .register_temporary_file_location(
                ssd_loc.clone(),
                ssd_dir.path(),
                2,
                8,
                crate::memory::FileDurability::SyncData,
            )
            .unwrap();
        let ssd = ReplicaKey { layout: "full".into(), location: ssd_loc.clone() };
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let mk = |pid| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "l0".into(),
            page_id: pid,
        };
        for pid in [1u64, 2u64] {
            drop(store.initialize(&mk(pid), &ssd, &[pid as u8; 8]).await.unwrap());
        }
        let owner = crate::lifecycle::OwnerToken { epoch: 5, id: 1 };
        store
            .protect_handoff_pages(Some((owner, 1)), &[mk(1), mk(2)], 1)
            .unwrap();
        assert!(!store.is_primary_l1_location(&ssd_loc));
        reclaim_capacity_group(
            &store,
            &ssd,
            std::slice::from_ref(&ssd_loc),
            2,
            2,
            &HashSet::new(),
            false,
            false,
            1,
        )
        .await;
        assert!(
            store.has_ready_replica(&mk(1), &ssd) && store.has_ready_replica(&mk(2), &ssd),
            "cold File/SSD tier must never strip active PD handoff protection early"
        );
        assert!(store.has_active_handoff_protections());
    });
}

#[test]
fn backed_only_reclaim_evicts_immediately_after_releasing_aged_handoff_protection() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let l1_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "l1-backed-handoff".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let l2_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "l2-backed-handoff".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(l1_loc.clone(), 2, 8).unwrap();
        backend.register_location(l2_loc.clone(), 2, 8).unwrap();
        let l1 = ReplicaKey { layout: "full".into(), location: l1_loc.clone() };
        let l2 = ReplicaKey { layout: "full".into(), location: l2_loc.clone() };
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        store.register_primary_l1_location(&l1_loc);
        let mk = |pid| PageIdentity {
            parameter: "kv".into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "l0".into(),
            page_id: pid,
        };
        for pid in [1u64, 2u64] {
            drop(store.initialize(&mk(pid), &l1, &[pid as u8; 8]).await.unwrap());
            drop(store.copy(&mk(pid), &l1, &l2).await.unwrap());
        }
        let owner = crate::lifecycle::OwnerToken { epoch: 5, id: 9 };
        store.protect_handoff_pages(Some((owner, 1)), &[mk(1), mk(2)], 1).unwrap();
        store.age_handoff_protections_for_test(std::time::Duration::from_secs(12));
        reclaim_wave::reclaim_capacity_group_with_route(
            &store,
            &l1,
            std::slice::from_ref(&l1_loc),
            1,
            1,
            &HashSet::new(),
            true,
            true,
            1,
            true,
            false,
        )
        .await;
        assert!(
            backend.pool_usage(&l1_loc).unwrap().available >= 1,
            "preserve_colder backed-only reclaim must rewind and evict backed pages immediately after releasing aged idle handoff protection"
        );
        assert!(store.has_ready_replica(&mk(1), &l2) && store.has_ready_replica(&mk(2), &l2));
    });
}

#[test]
fn standalone_primary_host_pool_releases_aged_handoff_while_cold_host_target_preserves_it() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let primary_host_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "checkpoint-host-primary".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let cold_host_loc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "kv-host-l2".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        backend.register_location(primary_host_loc.clone(), 2, 8).unwrap();
        backend.register_location(cold_host_loc.clone(), 2, 8).unwrap();
        let primary_host = ReplicaKey { layout: "full".into(), location: primary_host_loc.clone() };
        let cold_host = ReplicaKey { layout: "full".into(), location: cold_host_loc.clone() };
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let page_for = |param: &str, pid: u64| PageIdentity {
            parameter: param.into(),
            revision: "r1".into(),
            schema: "s1".into(),
            component: "c0".into(),
            page_id: pid,
        };
        for pid in [1u64, 2u64] {
            drop(store.initialize(&page_for("ckpt", pid), &primary_host, &[pid as u8; 8]).await.unwrap());
            drop(store.initialize(&page_for("kv", pid), &cold_host, &[pid as u8; 8]).await.unwrap());
        }
        let owner = crate::lifecycle::OwnerToken { epoch: 5, id: 10 };
        store.protect_handoff_pages(Some((owner, 1)), &[page_for("ckpt", 1), page_for("ckpt", 2)], 1).unwrap();
        store.protect_handoff_pages(Some((owner, 2)), &[page_for("kv", 1), page_for("kv", 2)], 1).unwrap();
        store.age_handoff_protections_for_test(std::time::Duration::from_secs(10));

        assert!(!store.is_primary_l1_location(&primary_host_loc));
        reclaim_wave::reclaim_capacity_group_with_route(
            &store,
            &primary_host,
            std::slice::from_ref(&primary_host_loc),
            1,
            1,
            &HashSet::new(),
            false,
            false,
            1,
            false,
            false,
        )
        .await;
        assert!(
            backend.pool_usage(&primary_host_loc).unwrap().available >= 1,
            "standalone primary Host pool (e.g. sequence_checkpoint) must release aged idle handoff protection under exhaustion"
        );

        reclaim_wave::reclaim_capacity_group_with_route(
            &store,
            &cold_host,
            std::slice::from_ref(&cold_host_loc),
            1,
            1,
            &HashSet::new(),
            false,
            false,
            1,
            false,
            true,
        )
        .await;
        assert_eq!(
            backend.pool_usage(&cold_host_loc).unwrap().available,
            0,
            "cold Host tier target must preserve handoff-protected replicas until full TTL expiry"
        );
    });
}

#[test]
fn backed_only_preserve_colder_falls_back_to_pass2_when_unbacked_tier0_suffix_blocks_backed_tier1_prefix() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let hot = key("hbm-pass2", false);
        let cold = key("host-pass2", false);
        backend.register_location(hot.location.clone(), 6, 8).unwrap();
        backend.register_location(cold.location.clone(), 6, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));

        // Pages 0, 1, 2 exist on both `hot` and `cold` (backed, tier == 1, skipped in Pass 1 when preserve_colder=true).
        for id in 0..3u64 {
            drop(store.initialize(&page(id), &hot, &[(id + 1) as u8; 8]).await.unwrap());
            drop(store.copy(&page(id), &hot, &cold).await.unwrap());
        }
        // Pages 3, 4, 5 exist ONLY on `hot` (unbacked, tier == 0, ineligible under backed_only=true).
        for id in 3..6u64 {
            drop(store.initialize(&page(id), &hot, &[(id + 1) as u8; 8]).await.unwrap());
        }
        assert_eq!(backend.pool_usage(&hot.location).unwrap().available, 0);

        // Request 2 pages with backed_only=true and preserve_colder=true:
        // Pass 1 skips tier-1 pages (preserve_colder) and tier-0 pages (backed_only),
        // so Pass 2 (preserve_colder=false, backed_only=true) must immediately reclaim 2 backed pages.
        reclaim_wave::reclaim_capacity_group_with_route(
            &store,
            &hot,
            std::slice::from_ref(&hot.location),
            2,
            2,
            &HashSet::new(),
            true,
            true,
            1,
            false,
            false,
        )
        .await;

        assert!(
            backend.pool_usage(&hot.location).unwrap().available >= 2,
            "backed_only + preserve_colder must fall back to Pass 2 to reclaim backed tier-1 pages"
        );
        // Unbacked pages 3, 4, 5 must remain untouched on `hot`.
        for id in 3..6u64 {
            assert!(
                store.has_ready_replica(&page(id), &hot),
                "backed_only Pass 2 must never evict unbacked page {id}"
            );
        }
        // All previously backed pages remain intact on `cold`.
        for id in 0..3u64 {
            assert_eq!(store.acquire(&page(id), &cold).unwrap().read().unwrap(), vec![(id + 1) as u8; 8]);
        }
    });
}

#[test]
fn evict_if_backed_batch_partial_evicts_idle_subset_in_one_batch() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let hot = key("hot-partial", false);
        let cold = key("cold-partial", false);
        backend.register_location(hot.location.clone(), 4, 8).unwrap();
        backend.register_location(cold.location.clone(), 4, 8).unwrap();
        backend.bind_aligned_group(std::slice::from_ref(&hot.location)).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        assert!(!store.aligned_locations(&hot.location).unwrap().is_empty());

        for id in 0..4u64 {
            let alloc = backend
                .allocate_aligned_group(&[(hot.location.clone(), 8, 1)])
                .unwrap()
                .remove(0)
                .remove(0);
            assert!(matches!(backend.write_replica(&alloc, &[(id + 10) as u8; 8]), Completion::Complete));
            drop(store.adopt_completed(&[(page(id), hot.clone(), alloc)], || {}).await.unwrap());
            drop(store.copy(&page(id), &hot, &cold).await.unwrap());
        }
        // Hold an active reader lease on page 1 so it is transiently busy while 0, 2, 3 are idle.
        let busy_reader = store.acquire(&page(1), &hot).unwrap();
        let targets: Vec<_> = (0..4u64).map(page).collect();
        let outcomes = store.evict_if_backed_batch_partial(&targets, &hot).await;
        assert_eq!(outcomes.len(), 4);
        assert!(
            outcomes[0].is_none() && outcomes[2].is_none() && outcomes[3].is_none(),
            "idle backed subset must retire in one atomic batch: {outcomes:?}"
        );
        assert!(outcomes[1].is_some(), "leased page must report transient skip without aborting idle siblings");
        assert_eq!(backend.pool_usage(&hot.location).unwrap().available, 3);
        assert!(store.has_ready_replica(&page(1), &hot), "leased page must remain resident");
        for id in [0u64, 2, 3] {
            assert!(!store.has_ready_replica(&page(id), &hot), "idle page {id} must be evicted from hot");
            assert_eq!(store.acquire(&page(id), &cold).unwrap().read().unwrap(), vec![(id + 10) as u8; 8]);
        }
        // Calling partial eviction when every requested page is busy reports per-page error cleanly.
        let none = store.evict_if_backed_batch_partial(std::slice::from_ref(&page(1)), &hot).await;
        assert_eq!(none.len(), 1);
        assert!(none[0].is_some());
        drop(busy_reader);
    });
}

#[test]
fn backed_only_reclaim_demotes_backed_prefix_under_unbacked_suffix_tail_in_one_batch() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let hot = key("hbm-unbacked-tail", false);
        let cold = key("host-unbacked-tail", false);
        backend.register_location(hot.location.clone(), 8, 8).unwrap();
        backend.register_location(cold.location.clone(), 8, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));

        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            "resource".into(),
            "r".into(),
            "s".into(),
        );
        // Sequence [0, 1, 2, 3, 4, 5, 6] backed on hot+cold, plus unbacked suffix tail [7] on hot only.
        store.prefix_topology().register_sequence(&ns, &[0, 1, 2, 3, 4, 5, 6, 7]);
        for id in 0..7u64 {
            drop(store.initialize(&page(id), &hot, &[(id + 1) as u8; 8]).await.unwrap());
            drop(store.copy(&page(id), &hot, &cold).await.unwrap());
        }
        drop(store.initialize(&page(7), &hot, &[8u8; 8]).await.unwrap());
        assert_eq!(backend.pool_usage(&hot.location).unwrap().available, 0);

        // Request 3 pages with backed_only=true, preserve_colder=true:
        // Strict PrefixTailOnly skips [0..=6] because unbacked tail [7] is on hot,
        // and backed_only skips unbacked [7]. Pass 3 must demote backed [6, 5, 4]
        // tail-to-head while keeping [0..=3] contiguous on hot and [7] untouched!
        reclaim_wave::reclaim_capacity_group_with_route(
            &store,
            &hot,
            std::slice::from_ref(&hot.location),
            3,
            3,
            &HashSet::new(),
            true,
            true,
            1,
            false,
            false,
        )
        .await;

        assert!(
            backend.pool_usage(&hot.location).unwrap().available >= 3,
            "backed_only reclaim must demote backed prefix beneath unbacked suffix tail without stalling"
        );
        assert!(store.has_ready_replica(&page(7), &hot), "unbacked suffix tail must never be evicted under backed_only");
        for id in 0..4u64 {
            assert!(store.has_ready_replica(&page(id), &hot), "contiguous prefix page {id} must survive 3-page tail demotion");
        }
        for id in 4..7u64 {
            assert!(!store.has_ready_replica(&page(id), &hot), "backed tail page {id} must be demoted first");
            assert_eq!(store.acquire(&page(id), &cold).unwrap().read().unwrap(), vec![(id + 1) as u8; 8]);
        }

        // Now demote remaining 4 backed pages [3, 2, 1, 0]: all 4 must evict cleanly while [7] stays intact on hot.
        reclaim_wave::reclaim_capacity_group_with_route(
            &store,
            &hot,
            std::slice::from_ref(&hot.location),
            7,
            7,
            &HashSet::new(),
            true,
            true,
            1,
            false,
            false,
        )
        .await;
        assert_eq!(backend.pool_usage(&hot.location).unwrap().available, 7);
        assert!(store.has_ready_replica(&page(7), &hot));
    });
}
