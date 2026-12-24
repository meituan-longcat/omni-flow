//! Original FIFO eligibility and real physical COW/drain under partial capacity.
use super::*;
use crate::{Transport,global_param::{allocation_plan::AllocationPlan,
    allocation_group::{AllocationGroup,AllocationBranch},request_refs::GlobalRequestRefs,
    local_transport::LocalTransport},memory::{StorageMedium,FileDurability}};

fn key(pool:&str)->ReplicaKey {ReplicaKey {layout:"full".into(),location:crate::memory::Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
fn plan(id:u64)->TransferPlan {TransferPlan {page:PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id},source:key("a"),target:key("b"),kind:TransferKind::Demand,retire_source:false,queue_timeout:None}}
fn fixture_with_store(store:Arc<ReplicaStore>)->PhysicalTransfers {for id in [1,2] {drop(omni_native_runtime::task::block_on(store.initialize(&plan(id).page,&key("a"),&[0;8])).unwrap());}
    fixture_with_store_for_physical(store)
}
fn fixture()->PhysicalTransfers {let backend=Arc::new(LocalTransport::default());for pool in ["a","b"] {backend.register_location(key(pool).location,4,8).unwrap();}fixture_with_store(Arc::new(ReplicaStore::new(backend)))}

fn submit(s:&PhysicalTransfers,owner:OwnerToken,refs:&Arc<GlobalRequestRefs>,request:u64,needs:&[(&str,usize)]) {
    let group=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,
        branches:needs.iter().enumerate().map(|(i,(pool,count))|AllocationBranch {branch:i as u64,
            plan:AllocationPlan {target:key(pool),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:*count, cow_copy_bytes: Vec::new()}}).collect()};
    s.submit_allocation_groups(owner,request,vec![(1,group)],refs.clone()).unwrap();
}
fn scopes(s:&PhysicalTransfers)->(OwnerToken,Arc<GlobalRequestRefs>) {
    let owner=s.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,1024,s.shared.store.clone()).unwrap());
    s.bind_global_references(owner,refs.clone()).unwrap();(owner,refs)
}
fn capture(s:&PhysicalTransfers)->AllocationDemandSnapshot {
    AllocationDemandSnapshot::capture(&s.shared.state.lock()).unwrap()
}
fn running(state:&mut State,ids:&[u64])->Vec<(u64,Pending)> {
    ids.iter().map(|id| {let pending=state.jobs.get_mut(id).unwrap().pending.take().unwrap();
        state.queue.remove(id);state.begin_execution(*id);(*id,pending)}).collect()
}
fn restore(state:&mut State,work:Vec<(u64,Pending)>) {
    for (id,pending) in work {state.jobs.get_mut(&id).unwrap().pending=Some(pending);state.end_execution(id);state.queue.insert(id);}
    state.assert_execution_partition();
}
#[test]
fn capacity_prefix_fits_subset_and_keeps_fresh_queued_head() {
    let s=fixture();let (owner,refs)=scopes(&s);
    for r in 1..=6 {submit(&s,owner,&refs,r,&[("b",1)]);}
    let mut state=s.shared.state.lock();let ids=state.queue.iter().copied().collect::<Vec<_>>();let work=running(&mut state,&ids[..2]);drop(state);
    let old=AllocationDemandSnapshot::capture_whole_for_test(&s.shared.state.lock()).unwrap().sample_whole_for_test(&s.shared.store);let new=capture(&s).sample(&s.shared.store);
    assert!(old.whole.as_ref().unwrap().is_empty(),"six original demands exceed four actual slots");
    assert_eq!(new.permitted,HashSet::from([ids[2],ids[3]]),"full executing demand is deducted before the two-job prefix");
    let mut state=s.shared.state.lock();assert!(candidates_with_capacity(&state,&old).is_empty());
    assert_eq!(candidates_with_capacity(&state,&new),vec![ids[2]],"a fitting later group still cannot pass the live queued head");
    // Launching an already-permitted head and advancing the hint in place keeps
    // the remaining permitted successor valid without re-sampling pools.
    let launched=running(&mut state,&[ids[2]]);
    let mut reused=new;
    assert!(reused.note_launched(ids[2]));
    assert!(reused.valid(&state));
    assert_eq!(candidates_with_capacity(&state,&reused),vec![ids[3]]);
    restore(&mut state,launched);
    restore(&mut state,work);
}
#[test]
fn capacity_prefix_stale_sample_rechecks_without_caching_or_waiting_for_capacity() {
    let s=fixture();let (owner,refs)=scopes(&s);
    for request in 1..=3 {submit(&s,owner,&refs,request,&[("b",1)]);}
    let observed=s.shared.events.observe();let hint=capture(&s).sample(&s.shared.store);
    let work={let mut state=s.shared.state.lock();let id=*state.queue.iter().next().unwrap();running(&mut state,&[id])};
    assert_eq!(s.shared.events.observe(),observed,"launch changes no physical capacity revision");
    assert!(matches!(take_sampled(&s.shared,observed,Some(hint),CapacityPolicy::Prefix),Err(TakeWait::Recheck)));
    let mut state=s.shared.state.lock();assert!(state.idle_scan.is_none(),"stale sample must never cache a physical capacity wait");
    restore(&mut state,work);assert_eq!(s.shared.events.observe(),observed,"recheck does not fabricate a capacity event");
}
#[test]
fn capacity_prefix_empty_sample_can_expose_a_fitting_successor_after_launch() {
    let s=fixture();
    for id in [3,4] {drop(omni_native_runtime::task::block_on(s.shared.store.initialize(&plan(id).page,&key("b"),&[9;8])).unwrap());}
    let (owner,refs)=scopes(&s);submit(&s,owner,&refs,1,&[("a",1),("b",3)]);
    for request in [2,3] {submit(&s,owner,&refs,request,&[("a",1)]);}
    let observed=s.shared.events.observe();let hint=sample_allocation_capacity(&s.shared,observed).expect("empty prefix still needs validation");
    assert!(hint.permitted.is_empty(),"the unsatisfied AB head blocks both original FIFO pools");
    let work={let mut state=s.shared.state.lock();let id=*state.queue.iter().next().unwrap();running(&mut state,&[id])};
    let fresh=capture(&s).sample(&s.shared.store);assert!(!fresh.permitted.is_empty(),"executing AB still debits full demand, but no longer owns a queued A FIFO claim");
    assert!(matches!(take_sampled(&s.shared,observed,Some(hint),CapacityPolicy::Prefix),Err(TakeWait::Recheck)));
    let mut state=s.shared.state.lock();assert!(state.idle_scan.is_none());restore(&mut state,work);
    assert_eq!(s.shared.events.observe(),observed,"no fake capacity event makes this stale observation safe");
}
#[test]
fn capacity_prefix_fresh_empty_sample_and_peer_share_only_validated_negative_scan() {
    let s=fixture();let (owner,refs)=scopes(&s);
    for request in 1..=3 {submit(&s,owner,&refs,request,&[("a",3)]);}
    let work={let mut state=s.shared.state.lock();let ids=state.queue.iter().copied().take(2).collect::<Vec<_>>();running(&mut state,&ids)};
    let observed=s.shared.events.observe();let hint=capture(&s).sample(&s.shared.store);assert!(hint.permitted.is_empty());
    assert!(matches!(take_sampled(&s.shared,observed,Some(hint),CapacityPolicy::Prefix),Err(TakeWait::Capacity {..})));
    assert!(s.shared.state.lock().idle_scan.is_some(),"fresh original selection proved no eligible job");
    let hint=capture(&s).sample(&s.shared.store);
    assert!(matches!(take_sampled(&s.shared,observed,Some(hint),CapacityPolicy::Prefix),Err(TakeWait::Capacity {..})),"a peer can share that same-revision negative scan");
    assert_eq!(s.shared.events.observe(),observed);
    let mut state=s.shared.state.lock();state.idle_scan=None;s.shared.idle_rev_all.store(u64::MAX,Ordering::Release);restore(&mut state,work);
}
#[test]
fn capacity_prefix_invalidates_execution_growth_plan_and_ticket_projection() {
    let s=fixture();let (owner,refs)=scopes(&s);
    for r in 1..=4 {submit(&s,owner,&refs,r,&[("b",1)]);}
    let snapshot=capture(&s);let mut state=s.shared.state.lock();let id=*state.queue.iter().next().unwrap();
    assert!(snapshot.valid(&state));let work=running(&mut state,&[id]);assert!(!snapshot.valid(&state));restore(&mut state,work);assert!(snapshot.valid(&state));
    state.jobs.get_mut(&id).unwrap().allocation_growth=true;assert!(!snapshot.valid(&state));state.jobs.get_mut(&id).unwrap().allocation_growth=false;
    let ticket=s.shared.events.ticket(&key("b").location).unwrap();state.jobs.get_mut(&id).unwrap().allocation_blocked=vec![(key("b").location,ticket)];
    let old_plan=if let WorkPlan::Allocation(work)=&mut state.jobs.get_mut(&id).unwrap().pending.as_mut().unwrap().plan {
        let old=work.plan.clone();work.plan=(*old).clone().into();old
    } else {unreachable!()};assert!(!snapshot.valid(&state));
    if let WorkPlan::Allocation(work)=&mut state.jobs.get_mut(&id).unwrap().pending.as_mut().unwrap().plan {work.plan=old_plan;}
    assert!(snapshot.valid(&state),"same single FIFO pool remains the exact original projection");
    state.jobs.get_mut(&id).unwrap().allocation_write_needs=None;assert!(AllocationDemandSnapshot::capture(&state).is_none(),"unknown demand invalidates the entire hint, never silently skips a pool");
}
#[test]
fn capacity_prefix_borrows_original_immutable_geometry_and_invalidates_replacement() {
    let s=fixture();let (owner,refs)=scopes(&s);
    for request in 1..=3 {submit(&s,owner,&refs,request,&[("b",1)]);}
    let snapshot=capture(&s);let mut state=s.shared.state.lock();let id=snapshot.jobs[0];
    let original=snapshot.partition.as_ref().unwrap().iter().find(|job|job.id==id).unwrap();
    let job=state.jobs.get_mut(&id).unwrap();
    assert!(Arc::ptr_eq(&original.needs,job.allocation_write_needs.as_ref().unwrap()));
    assert!(Arc::ptr_eq(&original.pools,&job.allocation_pools));
    let needs=job.allocation_write_needs.clone();let pools=job.allocation_pools.clone();
    job.allocation_write_needs=Some(needs.as_ref().unwrap().to_vec().into());assert!(!snapshot.valid(&state),"even equal replacement must invalidate the immutable geometry identity");
    let job=state.jobs.get_mut(&id).unwrap();job.allocation_write_needs=needs.clone();job.allocation_pools=pools.to_vec().into();
    assert!(!snapshot.valid(&state),"new pool projection cannot inherit an old observation");
    let job=state.jobs.get_mut(&id).unwrap();job.allocation_pools=pools;let mut changed=needs.unwrap().to_vec();changed[0].1+=1;
    job.allocation_write_needs=Some(changed.into());assert!(!snapshot.valid(&state),"changed geometry cannot validate");
}
#[test]
fn capacity_prefix_cross_pool_deduction_is_atomic_and_disjoint_progress_survives() {
    let backend=Arc::new(LocalTransport::default());for pool in ["a","b","c"] {backend.register_location(key(pool).location,4,8).unwrap();}
    let s=fixture_with_store(Arc::new(ReplicaStore::new(backend)));let (owner,refs)=scopes(&s);
    submit(&s,owner,&refs,1,&[("a",3),("b",1)]);submit(&s,owner,&refs,2,&[("b",4)]);submit(&s,owner,&refs,3,&[("c",1)]);
    // A has only two free slots, so the older group fails without spending B.

    let hint=capture(&s).sample(&s.shared.store);let state=s.shared.state.lock();let ids=state.queue.iter().copied().collect::<Vec<_>>();
    assert!(!hint.permitted.contains(&ids[0]));assert!(!hint.permitted.contains(&ids[1]),"older unsatisfied AB keeps its original B FIFO claim");assert!(hint.permitted.contains(&ids[2]),"unrelated C capacity is independent");
}
#[test]
fn capacity_prefix_parked_single_pool_does_not_claim_its_other_free_pool() {
    let backend=Arc::new(LocalTransport::default());for pool in ["a","b"] {backend.register_location(key(pool).location,4,8).unwrap();}
    let s=fixture_with_store(Arc::new(ReplicaStore::new(backend.clone())));let (owner,refs)=scopes(&s);submit(&s,owner,&refs,1,&[("a",3),("b",1)]);submit(&s,owner,&refs,2,&[("b",1)]);
    {let mut state=s.shared.state.lock();let id=*state.queue.iter().next().unwrap();
        let ticket=s.shared.events.ticket(&key("a").location).unwrap();let job=state.jobs.get_mut(&id).unwrap();
        job.allocation_blocked=vec![(key("a").location,ticket.clone())];
        job.pending.as_mut().unwrap().waiting_for=Some(vec![ticket]);}
    let snapshot=capture(&s);let hint=capture(&s).sample(&s.shared.store);let state=s.shared.state.lock();let ids=state.queue.iter().copied().collect::<Vec<_>>();
    assert!(!hint.permitted.contains(&ids[0]));assert!(hint.permitted.contains(&ids[1]));assert_eq!(candidates_with_capacity(&state,&hint),vec![ids[1]]);
    drop(state);let allocation=backend.allocate_replica(&key("a").location,8).unwrap();backend.free_group(&[allocation]).unwrap();
    let state=s.shared.state.lock();assert!(!snapshot.valid(&state),"a real capacity change restores the old full FIFO pool set");
}

async fn physical_cow(concurrency:usize,file:bool,policy:CapacityPolicy)->(f64,f64) {
    let backend=Arc::new(LocalTransport::default());let dir=tempfile::tempdir().unwrap();let slots=(concurrency/2).max(4);
    let sizes=[262144usize,2048,256,256];let mut targets=Vec::new();let store=Arc::new(ReplicaStore::new(backend.clone()));let mut branches=Vec::new();
    for (i,bytes) in sizes.into_iter().enumerate() {
        let mut source=key(&format!("source{i}"));source.layout="bytes".into();let mut target=key(&format!("target{i}"));target.layout="bytes".into();
        backend.register_location(source.location.clone(),1,bytes).unwrap();
        if file {target.location.storage=StorageMedium::File {volume:format!("disk{i}")};backend.register_temporary_file_location(target.location.clone(),dir.path(),slots,bytes,FileDurability::SyncData).unwrap();}
        else {backend.register_location(target.location.clone(),slots,bytes).unwrap();}
        let page=PageIdentity {component:format!("field{i}").into(),..plan(1).page};drop(store.initialize(&page,&source,&vec![i as u8+11;bytes]).await.unwrap());
        branches.push(AllocationBranch {branch:i as u64,plan:AllocationPlan {target:target.clone(),page_bytes:bytes,read_pages:vec![].into(),cow_sources:vec![(page,source)],scratch_pages:0, cow_copy_bytes: Vec::new()}});targets.push(target);
    }
    // This helper has no pre-initialized a/b pools; build the original scheduler
    // with real limits and start its original workers only after admission.
    let mut s=fixture_with_store_for_physical(store.clone());let (owner,refs)=scopes(&s);let group=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches};
    for request in 1..=concurrency as u64 {s.submit_allocation_groups(owner,request,vec![(1,group.clone())],refs.clone()).unwrap();}
    let cpu=||{let mut time=libc::timespec {tv_sec:0,tv_nsec:0};assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID,&mut time)},0);time.tv_sec as f64*1000.+time.tv_nsec as f64/1e6};
    // Explicit diagnostic snapshots are outside the workload clocks. OFF
    // neither serializes nor acquires the observation sink mutex.
    let observation_before=crate::diagnostics::enabled().then(diagnostic_totals);
    let before_cpu=cpu();let start=Instant::now();let shared=s.shared.clone();s.tasks.get_mut().start(async move {requests::drain(shared).await}).unwrap();let shared=s.shared.clone();s.tasks.get_mut().start(async move {native_ready::watch(shared).await;Ok(())}).unwrap();
    for _ in 0..8 {let shared=s.shared.clone();s.tasks.get_mut().start(async move {run_with_capacity(shared,policy,WorkerClass::All).await;Ok(())}).unwrap();}
    let s=Arc::new(s);let client=s.clone();let work_refs=refs.clone();let local=backend.clone();
    omni_native_runtime::task::map_bounded((1..=concurrency as u64).collect::<Vec<_>>(),concurrency,move |request| {let s=client.clone();let refs=work_refs.clone();let local=local.clone();async move {
        let reports=s.wait_request_selected(owner,request,&[1]).await.unwrap();assert!(matches!(reports[0].status,TransferStatus::PreparedGroup {..}),"{:?}",reports[0].status);
        let scope=s.request_scopes(&[(owner,request)]).unwrap().remove(0);let allocation=refs.borrow_allocation_group(&scope,1).unwrap();
        for (branch,part) in allocation.branches().unwrap() {for a in part.allocations().unwrap() {assert!(local.read_replica(a).unwrap().iter().all(|v|*v==*branch as u8+11));}}
        drop(allocation);s.release_prepared_allocation(owner,request,1,&refs).unwrap();s.release_request(owner,request).unwrap();
    }}).await.unwrap();s.close_owner(owner).unwrap();s.shutdown().await.unwrap();assert_eq!(refs.private_reserved_pages(),0);
    for target in targets {assert_eq!(backend.pool_usage(&target.location).unwrap().available,slots);}assert_eq!(s.shared.state.lock().active,0);
    let wall=start.elapsed().as_secs_f64()*1000.;let used_cpu=cpu()-before_cpu;
    if let Some(before)=observation_before {
        let policy=match policy {CapacityPolicy::Prefix=>"prefix",CapacityPolicy::Whole=>"whole",CapacityPolicy::None=>"none"};
        eprintln!("capacity_prefix_diagnostics {}",serde_json::json!({"policy":policy,"concurrency":concurrency,"file":file,
            "before":before,"after":diagnostic_totals(),"workload_wall_ms":wall,"workload_cpu_ms":used_cpu,
            "observation":"ON only; snapshots/export outside workload clocks; aggregate differences only, no sample quantiles; recording overhead remains inside clocks"}));
    }
    (wall,used_cpu)
}
fn diagnostic_totals()->serde_json::Value {
    let mut value=crate::diagnostics::snapshot();
    if let Some(stages)=value.get_mut("stages").and_then(serde_json::Value::as_object_mut) {
        for stage in stages.values_mut() {if let Some(stage)=stage.as_object_mut() {stage.remove("samples");}}
    }
    value
}
fn fixture_with_store_for_physical(store:Arc<ReplicaStore>)->PhysicalTransfers {
    // Reuse the same original constructor fixture, without its a/b seed policy.
    let events=store.capacity_events().unwrap();let bytes=ByteBudget::new(events.clone());
    let runnable_hint=Arc::new(AtomicUsize::new(0));
    let native_obligations_hint=Arc::new(AtomicUsize::new(0));
    let shared=Arc::new(Shared {tier_routes:Mutex::new(None),preload_receiver_capacity:std::sync::OnceLock::new(),peer_sessions:std::sync::OnceLock::new(),peer_page_lookup:std::sync::OnceLock::new(),owner_drain_stats:requests::OwnerDrainStats::default(),native_ready:native_ready::NativeReady::new(events.clone(),4096),events,store,
        limits:TransferLimits {workers:8,capacity:1024,reserved_demand:1,max_records:8192,max_active_bytes:1<<30,aging_ms:1000},
        state:Mutex::new(State {next_owner:1,owners:HashMap::new(),requests:0,closing:VecDeque::new(),preload_sessions:HashMap::new(),preload_receivers:BTreeSet::new(),native_obligations:BTreeSet::new(),native_obligations_hint:Some(native_obligations_hint.clone()),idle_scan:None,idle_scan_fast:None,continuation_deferred:[false;256],multistage_prepares:HashMap::with_hasher(ahash::RandomState::new()),next:1,jobs:HashMap::new(),queue:PendingQueue::with_hint(runnable_hint.clone()),active:0,progress:None,executing_ids:BTreeSet::new(),bytes,background:0,pages:HashSet::new(),targets:HashMap::new(),stopping:false}),idle_rev_all:AtomicU64::new(u64::MAX),idle_deadline_all_ns:AtomicU64::new(0),idle_rev_fast:AtomicU64::new(u64::MAX),idle_deadline_fast_ns:AtomicU64::new(0),cached_capacity_hint:Mutex::new(None),runnable_hint,native_obligations_hint,stopping_hint:AtomicBool::new(false),progress:Arc::new(TransferProgressMirror::default()),scanning_all:AtomicBool::new(false),scanning_fast:AtomicBool::new(false),scan_bounced_all:AtomicBool::new(false),scan_bounced_fast:AtomicBool::new(false),owner_ready:omni_native_runtime::io::Notify::new()});
    PhysicalTransfers {epoch:1,shared,tasks:omni_native_runtime::io::AsyncMutex::new(shutdown::TaskDrains::default())}
}
#[test]
fn capacity_prefix_real_host_and_file_cow_readback_and_physical_drain() {omni_native_runtime::task::block_on(async {
    for file in [false,true] {physical_cow(16,file,CapacityPolicy::Prefix).await;}
})}
#[test]
#[ignore="isolated real four-field COW old-whole versus production-prefix AB/BA, includes C1 negative costs"]
fn capacity_prefix_real_cow_local_cost() {omni_native_runtime::task::block_on(async {
    let c=std::env::var("OMNI_FLOW_PREFIX_CONCURRENCY").unwrap_or_else(|_|"8".into()).parse::<usize>().unwrap();assert!([1,8,128].contains(&c));
    for round in 0..7 {let (old,new)=if round%2==0 {(physical_cow(c,false,CapacityPolicy::Whole).await,physical_cow(c,false,CapacityPolicy::Prefix).await)} else {let new=physical_cow(c,false,CapacityPolicy::Prefix).await;(physical_cow(c,false,CapacityPolicy::Whole).await,new)};
        eprintln!("capacity_prefix round={round} concurrency={c} sourcebytes_per_request=264704 original_wall_ms={:.6} candidate_wall_ms={:.6} original_cpu_ms={:.6} candidate_cpu_ms={:.6}",old.0,new.0,old.1,new.1);}
})}

// Use original queued allocation plans and capacity tickets, without workers
// racing the selector. The production physical COW cases above run real IO.
fn parked_inventory(width:usize,count:usize)->(PhysicalTransfers,Arc<LocalTransport>) {
    let backend=Arc::new(LocalTransport::default());
    let pools=(0..width).map(|i|format!("model-resource-pool-{i:064}" )).collect::<Vec<_>>();
    for pool in &pools {backend.register_location(key(pool).location,256,8).unwrap();}
    let s=fixture_with_store_for_physical(Arc::new(ReplicaStore::new(backend.clone())));let (owner,refs)=scopes(&s);
    let needs=pools.iter().map(|p|(p.as_str(),1)).collect::<Vec<_>>();
    for request in 1..=count {submit(&s,owner,&refs,request as u64,&needs);}
    let mut state=s.shared.state.lock();
    for job in state.jobs.values_mut() {
        let tickets=job.allocation_pools.iter().map(|pool|s.shared.events.ticket(pool).unwrap()).collect::<Vec<_>>();
        job.allocation_blocked=job.allocation_pools.iter().cloned().zip(tickets.iter().cloned()).collect();
        job.allocation_growth=true;
        job.pending.as_mut().unwrap().waiting_for=Some(tickets);
    }
    drop(state);(s,backend)
}
#[test]
fn readiness_order_keeps_fifo_capacity_wakes_and_cancel_eligibility() {
    for width in [2,27] {
        let (s,backend)=parked_inventory(width,16);let observed=s.shared.events.observe();
        assert!(sample_allocation_capacity(&s.shared,observed).is_none(),"unchanged tickets authorize no allocation attempt");
        let compare=|state:&State| {
            let now=Instant::now();let maintenance=state.maintenance_queue();
            assert_eq!(candidates_with_readiness::<true>(state,now,1000,&maintenance,None),
                candidates_with_readiness::<false>(state,now,1000,&maintenance,None));
            let new=AllocationDemandSnapshot::capture(state).unwrap();
            let old=AllocationDemandSnapshot::capture_owned_keys_reference(state).unwrap();
            assert_eq!(new.jobs,old.jobs);assert_eq!(new.needs,old.needs);
            assert!(new.valid(state));assert!(old.valid(state));
        };
        {let state=s.shared.state.lock();compare(&state);assert!(candidates(&state,Instant::now(),1000).is_empty());}
        let pool=s.shared.state.lock().jobs.values().next().unwrap().allocation_pools[0].clone();
        s.shared.events.reclaimable(std::slice::from_ref(&pool));
        assert!(sample_allocation_capacity(&s.shared,s.shared.events.observe()).is_none(),"evictable content is not yet a free physical slot");
        let allocation=backend.allocate_replicas(&pool,8,1).unwrap().remove(0);
        backend.free_replica(&allocation).unwrap();
        assert!(sample_allocation_capacity(&s.shared,s.shared.events.observe()).is_some(),"real pool change restores sampling");
        let mut state=s.shared.state.lock();compare(&state);assert!(!candidates(&state,Instant::now(),1000).is_empty());
        let ids=state.queue.iter().copied().collect::<Vec<_>>();
        state.jobs.get_mut(&ids[1]).unwrap().pending.as_mut().unwrap().after=vec![ids[0]];compare(&state);
        for id in ids.iter().step_by(3) {state.jobs.get_mut(id).unwrap().cancel();}compare(&state);
    }
}
#[test]
#[ignore="real original pending inventory CPU AB; no reservation or TTFT success claim"]
fn parked_inventory_local_cost() {
    use std::hint::black_box;
    for width in [2,27] {
        let (s,_backend)=parked_inventory(width,96);let state=s.shared.state.lock();let now=Instant::now();let maintenance=state.maintenance_queue();
        for round in 0..8 {for mode in [round%2,1-round%2] {
            let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
            for _ in 0..100 {
                let snapshot=if mode==0 {AllocationDemandSnapshot::capture_owned_keys_reference(&state)}else{AllocationDemandSnapshot::capture(&state)}.unwrap();
                black_box(snapshot);
            }
            println!("parked_inventory kind=capture width={width} jobs=96 round={round} mode={mode} mean_wall_ms={:.6} mean_cpu_ms={:.6}",began.elapsed().as_secs_f64()*10.,(crate::util::thread_cpu_ns()-cpu) as f64/1e8);
            let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
            for _ in 0..100 {
                let selected=if mode==0 {candidates_with_readiness::<false>(&state,now,1000,&maintenance,None)}else{candidates_with_readiness::<true>(&state,now,1000,&maintenance,None)};
                assert!(selected.is_empty());black_box(selected);
            }
            println!("parked_inventory kind=select width={width} jobs=96 round={round} mode={mode} mean_wall_ms={:.6} mean_cpu_ms={:.6}",began.elapsed().as_secs_f64()*10.,(crate::util::thread_cpu_ns()-cpu) as f64/1e8);
        }}
    }
}

#[test]
fn factored_fifo_pool_sets_match_full_identity_projection() {
    for width in [1,2,27] {
        let (s,_backend)=parked_inventory(width,6);let mut state=s.shared.state.lock();
        let id=*state.queue.iter().next().unwrap();let full=state.jobs[&id].allocation_blocked.clone();
        for length in 0..=width {
            state.jobs.get_mut(&id).unwrap().allocation_blocked=full[..length].to_vec();
            let job=&state.jobs[&id];
            assert_eq!(allocation_fifo_indices_factored::<true>(job).collect::<Vec<_>>(),allocation_fifo_indices_factored::<false>(job).collect::<Vec<_>>());
            let old=allocation_heads_with::<std::collections::hash_map::RandomState>(&state);
            let new=allocation_heads_with::<ahash::RandomState>(&state);
            assert_eq!(old.len(),new.len());for (pool,head) in old {assert_eq!(new.get(pool),Some(&head));}
            let old=AllocationDemandSnapshot::capture_owned_keys_reference(&state).unwrap();let new=AllocationDemandSnapshot::capture(&state).unwrap();
            assert_eq!(old.needs,new.needs);assert_eq!(old.jobs,new.jobs);assert!(old.valid(&state)&&new.valid(&state));
        }
        let location=full[0].0.clone();s.shared.events.freed(&location);
        let job=&state.jobs[&id];assert_eq!(allocation_fifo_indices_factored::<true>(job).collect::<Vec<_>>(),allocation_fifo_indices_factored::<false>(job).collect::<Vec<_>>());
    }
}
#[test]
#[ignore="real exact FIFO-head projection old randomized SipHash versus randomized AHash"]
fn fifo_heads_local_cost() {
    use std::hint::black_box;
    for width in [2,27] {let (s,_backend)=parked_inventory(width,96);let state=s.shared.state.lock();
        for round in 0..8 {for mode in [round%2,1-round%2] {
            let start=Instant::now();let cpu=crate::util::thread_cpu_ns();
            for _ in 0..100 {
                if mode==0 {black_box(allocation_heads_with::<std::collections::hash_map::RandomState>(&state));}
                else {black_box(allocation_heads_with::<ahash::RandomState>(&state));}
            }
            println!("fifo_heads width={width} jobs=96 round={round} mode={mode} mean_wall_ms={:.6} mean_cpu_ms={:.6}",start.elapsed().as_secs_f64()*10.,(crate::util::thread_cpu_ns()-cpu) as f64/1e8);
        }}
    }
}

#[test]
fn fast_foreground_worker_skips_io_without_poisoning_idle_scan() {
    let (s, _backend) = parked_inventory(1, 0);
    let page = PageIdentity { parameter: "p".into(), revision: "r".into(), schema: "s".into(), component: "c".into(), page_id: 1 };
    let source = ReplicaKey {
        layout: "lay".into(),
        location: crate::memory::Location { endpoint: "local".into(), epoch: 1, pool: "src".into(), storage: StorageMedium::Host { numa: None, pinned: false } }};
    let target = ReplicaKey {
        layout: "lay".into(),
        location: crate::memory::Location { endpoint: "local".into(), epoch: 1, pool: "dst".into(), storage: StorageMedium::Host { numa: None, pinned: false } }};
    let plan = TransferPlan {
        page,
        source,
        target,
        kind: TransferKind::Demand,
        retire_source: false,
        queue_timeout: None};
    let work = WorkPlan::Copy(plan);
    assert!(!work.is_fast_foreground());
    let pending = Pending { plan: work, after: Vec::new(), frontier: Vec::new(), bytes: 64, waiting_for: None };
    {
        let mut state = s.shared.state.lock();
        let id = state.next;
        state.next += 1;
        let job = Job::new(pending, Instant::now(), None, false);
        state.jobs.insert(id, job);
        state.queue.insert(id);
    }
    let fast = take_with_capacity(&s.shared, CapacityPolicy::Prefix, WorkerClass::FastForeground);
    assert!(matches!(fast, Err(TakeWait::Capacity { .. })));
    assert!(s.shared.state.lock().idle_scan.is_none(), "fast-foreground worker must not install shared idle_scan when IO jobs remain queued");
    let general = take_with_capacity(&s.shared, CapacityPolicy::Prefix, WorkerClass::All)
        .expect("general worker must still select queued Copy job")
        .expect("scheduler still running");
    assert_eq!(general.len(), 1);
    assert!(matches!(general[0].1.plan, WorkPlan::Copy(_)));
}

#[test]
fn reclaim_inflight_aggregates_follower_demand_once_and_wakes_on_progress() {
    omni_native_runtime::task::block_on(async {
        let backend = Arc::new(LocalTransport::default());
        let location = crate::memory::Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "inflight-pool".into(),
            storage: StorageMedium::Host { numa: None, pinned: false }};
        backend.register_location(location.clone(), 4, 8).unwrap();
        let a0 = backend.allocate_replica(&location, 8).unwrap();
        let a1 = backend.allocate_replica(&location, 8).unwrap();
        let a2 = backend.allocate_replica(&location, 8).unwrap();
        let a3 = backend.allocate_replica(&location, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));

        let leader = store.acquire_reclaim_group(&location, 1, 1).await.expect("leader must acquire guard");
        assert_eq!(leader.target(4), 1);

        let store_f1 = store.clone();
        let loc_f1 = location.clone();
        let follower = omni_native_runtime::task::submit_owned(async move {
            store_f1.acquire_reclaim_group(&loc_f1, 2, 3).await.is_none()
        }).unwrap();
        while leader.target(4) < 3 {
            omni_native_runtime::task::yield_once().await;
        }
        assert_eq!(leader.target(4), 3, "follower wave target should raise leader high-water target");

        // Progress with only 1 free slot wakes follower to recheck, without double-adding demand.
        backend.free_replica(&a0).unwrap();
        leader.notify_progress();
        for _ in 0..8 {
            omni_native_runtime::task::yield_once().await;
        }
        assert_eq!(leader.target(4), 3, "recheck after partial progress must not over-amplify wave target");

        // Freeing a second slot + progress satisfies follower (needed=2) BEFORE leader drops.
        backend.free_replica(&a1).unwrap();
        leader.notify_progress();
        assert!(follower.await.unwrap(), "follower must wake and return None once its own needed slots are free");

        drop(leader);
        backend.free_replica(&a2).unwrap();
        backend.free_replica(&a3).unwrap();
    });
}
