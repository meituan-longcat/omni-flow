//! Compare the original full ledger scan with the canonical pending projection.
//! This isolates scheduler CPU; it does not stand in for transfer IO or model CI.
use super::*;
use crate::{global_param::local_transport::LocalTransport,memory::{Location,StorageMedium}};

fn test_capacity_needs<'a>(jobs:impl Iterator<Item=&'a Job>)->HashMap<Location,Option<usize>> {
    capacity_needs(jobs).into_iter().collect()
}
fn test_state_capacity_needs(state:&State)->HashMap<Location,Option<usize>> {
    state_capacity_needs(state).into_iter().collect()
}
fn bench_demand_arm(state:&State,arm:usize) {
    use std::hint::black_box;
    match arm {
        0=>{black_box(frozen_capacity_needs(black_box(state).jobs.values()));},
        1=>{black_box(frozen_indexed_capacity_needs(black_box(state)));},
        _=>{black_box(state_capacity_needs(black_box(state)));},
    }
}
fn key(pool:&str)->ReplicaKey {
    ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),
        storage:StorageMedium::Host {numa:None,pinned:false}}}
}
fn job(id:u64)->Job {
    let target=key(&format!("target-{}",id%4));
    let mut job=Job::new(Pending {plan:WorkPlan::Copy(TransferPlan {
        page:PageIdentity {parameter:"parameter".into(),revision:"revision".into(),schema:"schema".into(),component:"field".into(),page_id:id},
        source:key("source"),target:target.clone(),kind:TransferKind::Demand,retire_source:false,queue_timeout:None}),
        bytes:8,waiting_for:Some(vec![]),after:vec![],frontier:vec![]},Instant::now(),None,false);
    job.capacity_pressure.push(target.location);job
}
fn fixture()->PhysicalTransfers {
    PhysicalTransfers::new(1,Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default()))),
        TransferLimits {workers:1,capacity:128,reserved_demand:1,max_records:32768,max_active_bytes:1024,aging_ms:100}).unwrap()
}
fn populate(state:&mut State,retained:usize,pending:usize) {
    for id in 1..=retained as u64 {
        let mut job=job(id);job.expire();job.pending.take();state.jobs.insert(id,job);
    }
    for id in retained as u64+1..=(retained+pending) as u64 {
        state.jobs.insert(id,job(id));state.queue.insert(id);
        if id%2==0 {state.queue.park(id);}
    }
}
#[test]
fn tier_demand_pending_projection_preserves_capacity_and_cancellation() {
    let scheduler=fixture();let mut state=scheduler.shared.state.lock();populate(&mut state,128,16);
    let cancelled=129;state.jobs.get_mut(&cancelled).unwrap().cancel();
    let owner_closed=Arc::new(AtomicBool::new(true));state.jobs.get_mut(&130).unwrap().owner_closed=Some(owner_closed);
    // In-flight jobs are represented in executing_ids but have no pending plan.
    let mut running=job(1000);running.launch();running.pending.take();state.jobs.insert(1000,running);state.begin_execution(1000);
    // Cancellation projection stays in the pending queue until physical drain.
    assert!(state.queue.contains(&cancelled));
    state.assert_execution_partition();
    let full=test_capacity_needs(state.jobs.values());
    let indexed=test_capacity_needs(state.pending_jobs().map(|(_,job)|job));
    assert_eq!(full,indexed);assert_eq!(indexed.len(),4);assert!(indexed.values().all(|v|*v==Some(1)));
    state.end_execution(1000);state.jobs.clear();state.queue.clear();
}
#[test]
#[ignore="explicit tier demand CPU A/B; no physical IO or model speedup claim"]
fn benchmark_tier_demand_pending_projection() {
    use std::hint::black_box;
    for retained in [0,64,4096,16384] {for pending in [0,64] {
        let scheduler=fixture();let mut state=scheduler.shared.state.lock();populate(&mut state,retained,pending);
        let full=frozen_capacity_needs(state.jobs.values());
        assert_eq!(full,frozen_capacity_needs(state.pending_jobs().map(|(_,job)|job)));
        assert_eq!(full,test_state_capacity_needs(&state));
        // Each arm occupies every position twice, on exactly the same ledger.
        for round in 0..6 {for arm in match round%3 {0=>[0,1,2],1=>[1,2,0],_=>[2,0,1]} {
            let started=Instant::now();
            for _ in 0..1000 {
                let state=black_box(&*state);
                match arm {
                    0=>{black_box(frozen_capacity_needs(state.jobs.values()));},
                    1=>{black_box(frozen_capacity_needs(state.pending_jobs().map(|(_,job)|job)));},
                    _=>{black_box(state_capacity_needs(state));},
                }
            }
            println!("tier_demand retained={retained} pending={pending} round={round} arm={} ns={}",
                ["full","union","candidate"][arm],started.elapsed().as_nanos()/1000);
        }}
        state.jobs.clear();state.queue.clear();
    }}
}

#[test]
fn tier_demand_unordered_partition_matches_full_and_union() {
    for retained in [0,3,64] {for pending in [0,1,16] {
        let scheduler=fixture();let mut state=scheduler.shared.state.lock();populate(&mut state,retained,pending);
        for phase in 0..3 {
            for id in retained as u64+1..=(retained+pending) as u64 {
                match phase {0=>state.queue.park(id),1=>state.queue.unpark(id),_=>{
                    if id%2==0 {state.jobs.get_mut(&id).unwrap().cancel();}
                }}
            }
            state.assert_execution_partition();
            let full=test_capacity_needs(state.jobs.values());
            assert_eq!(full,test_capacity_needs(state.pending_jobs().map(|(_,job)|job)));
            assert_eq!(full,test_state_capacity_needs(&state));
        }
        state.jobs.clear();state.queue.clear();
    }}
}

fn page(id:u64)->PageIdentity {
    PageIdentity {parameter:"parameter".into(),revision:"revision".into(),schema:"schema".into(),component:"field".into(),page_id:id}
}
fn snapshot_selection(state:&State,limits:&TransferLimits,candidates:Vec<PageIdentity>,count:usize,target:&ReplicaKey)->Vec<PageIdentity> {
    let targets=state.targets.clone();
    let available=limits.capacity.saturating_sub(limits.reserved_demand).saturating_sub(state.background)
        .min(limits.capacity.saturating_sub(state.admission_load()))
        .min(limits.max_records.saturating_sub(state.jobs.len()));
    candidates.into_iter().filter(|page|!targets.contains_key(&(page.clone(),target.clone()))).take(count.min(available)).collect()
}
#[test]
fn tier_target_projection_matches_snapshot_with_partial_claims_and_capacity() {
    let scheduler=fixture();let mut state=scheduler.shared.state.lock();let target=key("target");
    for id in [0,2,4] {state.targets.insert((page(id),target.clone()),1);}
    for background in [0,125,127,128] {state.background=background;
        for count in [0,1,8] {
            let candidates=(0..8).map(page).collect::<Vec<_>>();
            let old=snapshot_selection(&state,&scheduler.shared.limits,candidates.clone(),count,&target);
            let new=select_unclaimed(&state,&scheduler.shared.limits,candidates,count,|page|(page.clone(),target.clone()));
            assert_eq!(old,new);
        }
    }
    state.targets.clear();state.background=0;
}
#[test]
#[ignore="explicit tier target CPU A/B; no physical IO or model speedup claim"]
fn benchmark_tier_target_projection() {
    use std::hint::black_box;
    for targets in [64,4096,16384] {for scan in [16,256] {
        let scheduler=fixture();let mut state=scheduler.shared.state.lock();let target=key("target");
        for id in 0..targets {state.targets.insert((page(id*2),target.clone()),1);}
        let candidates=(0..scan).map(page).collect::<Vec<_>>();
        assert_eq!(snapshot_selection(&state,&scheduler.shared.limits,candidates.clone(),128,&target),
            select_unclaimed(&state,&scheduler.shared.limits,candidates.clone(),128,|page|(page.clone(),target.clone())));
        for round in 0..6 {for indexed in if round%2==0 {[false,true]} else {[true,false]} {
            let started=Instant::now();
            for _ in 0..100 {
                black_box(if indexed {select_unclaimed(black_box(&state),&scheduler.shared.limits,candidates.clone(),128,|page|(page.clone(),target.clone()))}
                    else {snapshot_selection(black_box(&state),&scheduler.shared.limits,candidates.clone(),128,&target)});
            }
            println!("tier_targets targets={targets} scan={scan} round={round} indexed={indexed} ns={}",started.elapsed().as_nanos()/100);
        }}
        state.targets.clear();
    }}
}

#[test]
fn tier_target_projection_counts_running_runnable_and_retained_records() {
    let scheduler=fixture();let mut state=scheduler.shared.state.lock();populate(&mut state,3,4);
    let target=key("target");let mut limits=scheduler.shared.limits.clone();limits.capacity=4;limits.reserved_demand=1;
    let mut running=job(1000);running.launch();running.pending.take();state.jobs.insert(1000,running);state.begin_execution(1000);
    // IDs 4,6 are native parked; 5,7 are runnable; one original job runs.
    assert_eq!(state.admission_load(),3);
    for records in [state.jobs.len(),state.jobs.len()+1,100] {limits.max_records=records;
        let old=snapshot_selection(&state,&limits,(0..8).map(page).collect(),8,&target);
        let new=select_unclaimed(&state,&limits,(0..8).map(page).collect(),8,|p|(p.clone(),target.clone()));
        assert_eq!(old,new);assert_eq!(new.len(),usize::from(records>state.jobs.len()));
    }
    state.end_execution(1000);state.jobs.clear();state.queue.clear();
}
#[test]
fn tier_merge_target_lookup_preserves_source_identity_and_exact_layout() {
    let scheduler=fixture();let mut state=scheduler.shared.state.lock();let target=key("target");
    let translated=|p:&PageIdentity| {let mut output=p.clone();output.component="merged".into();output};
    state.targets.insert((translated(&page(1)),target.clone()),2);
    let mut other_layout=target.clone();other_layout.layout="other".into();
    state.targets.insert((translated(&page(2)),other_layout),1);
    state.targets.insert((page(3),target.clone()),1);
    let input=vec![page(3),page(1),page(2),page(0)];
    let selected=select_unclaimed(&state,&scheduler.shared.limits,input,4,|p|(translated(p),target.clone()));
    assert_eq!(selected,vec![page(3),page(2),page(0)]);
    state.targets.clear();
}
#[test]
fn tier_capacity_demand_ignores_cancelled_only_pools_and_unblocked_jobs() {
    let scheduler=fixture();let mut state=scheduler.shared.state.lock();populate(&mut state,0,4);
    state.jobs.get_mut(&1).unwrap().capacity_pressure=vec![key("cancelled-only").location];
    state.jobs.get_mut(&1).unwrap().cancel();
    state.jobs.get_mut(&2).unwrap().capacity_pressure=vec![key("owner-closed-only").location];
    state.jobs.get_mut(&2).unwrap().owner_closed=Some(Arc::new(AtomicBool::new(true)));
    state.jobs.get_mut(&3).unwrap().pending.as_mut().unwrap().waiting_for=None;
    let result=test_capacity_needs(state.pending_jobs().map(|(_,job)|job));
    assert_eq!(result,test_capacity_needs(state.jobs.values()));
    assert_eq!(result,test_state_capacity_needs(&state));
    assert_eq!(result,HashMap::from([(key("target-0").location,Some(1))]));
    state.jobs.clear();state.queue.clear();
}

// Frozen pre-candidate implementation: do not silently retarget benchmark arms.
fn frozen_capacity_needs<'a>(jobs:impl Iterator<Item=&'a Job>)->HashMap<crate::memory::Location,Option<usize>> {
    let mut needs=HashMap::<_,Option<usize>>::new();
    for job in jobs.filter(|job|!job.cancelled() && !job.progress().terminal()) {
        let Some(pending)=job.pending.as_ref().filter(|p|p.waiting_for.is_some()) else {continue;};
        let mut allocation_needs=HashMap::<_,usize>::new();
        if let WorkPlan::Allocation(work)=&pending.plan {
            for branch in &work.plan.branches {
                let reused=work.plan.reuse.as_ref().and_then(|r|r.branches.iter().find(|b|b.branch==branch.branch)).map_or(0,|b|b.indices.len());
                *allocation_needs.entry(branch.plan.target.location.clone()).or_default()+=branch.plan.cow_sources.len()+branch.plan.scratch_pages-reused;
            }
        }
        for location in &job.capacity_pressure {
            let count=if matches!(pending.plan,WorkPlan::Copy(_)) {Some(1)} else {allocation_needs.get(location).copied()};
            // Materialization can reserve several pages at once. Without
            // an exact footprint, a still-current failed capacity ticket
            // is the evidence; one free slot does not imply it can fit.
            if count.is_none() && !pending.waiting_for.as_ref().unwrap().iter().any(|ticket|
                ticket.location()==Some(location) && ticket.unchanged()) {continue;}
            needs.entry(location.clone()).and_modify(|needed|*needed=match (*needed,count) {
                (Some(a),Some(b))=>Some(a.max(b)),_=>None,
            }).or_insert(count);
        }
    }
    needs
}

fn frozen_indexed_capacity_needs(state:&State)->HashMap<Location,Option<usize>> {
    if state.queue.len()==state.jobs.len() {frozen_capacity_needs(state.jobs.values())}
    else {frozen_capacity_needs(state.queue.runnable.iter().chain(state.queue.native.iter())
        .map(|id|state.jobs.get(id).expect("pending original job missing")))}
}
#[test]
fn tier_capacity_merge_preserves_exact_max_and_unknown_dominance() {
    for values in [vec![Some(0),Some(3),Some(2)],vec![None,Some(5)],vec![Some(5),None],vec![None,None]] {
        let location=key("same-pool").location;let mut expected=HashMap::<Location,Option<usize>>::new();let mut actual=HashMap::new();
        for value in values {
            expected.entry(location.clone()).and_modify(|prior|*prior=match (*prior,value) {
                (Some(a),Some(b))=>Some(a.max(b)),_=>None}).or_insert(value);
            record_capacity_need(&mut actual,&location,value);
            assert_eq!(actual.iter().map(|(key,value)|((*key).clone(),*value)).collect::<HashMap<_,_>>(),expected);
        }
        let mut different=location.clone();different.epoch+=1;
        record_capacity_need(&mut actual,&different,Some(7));
        assert_eq!(actual.len(),2);assert_eq!(actual[&different],Some(7));
    }
}
#[test]
fn tier_borrowed_keys_matches_frozen_pending_cancel_and_execution() {
    for retained in [0,3,64] {for pending in [0,1,64] {
        let scheduler=fixture();let mut state=scheduler.shared.state.lock();populate(&mut state,retained,pending);
        for phase in 0..4 {
            for id in retained as u64+1..=(retained+pending) as u64 {
                match phase {
                    0=>state.queue.park(id),1=>state.queue.unpark(id),
                    2=>{if id%3==0 {state.jobs.get_mut(&id).unwrap().cancel();}
                        if id%3==1 {state.jobs.get_mut(&id).unwrap().owner_closed=Some(Arc::new(AtomicBool::new(true)));}},
                    _=>{if id%3==2 {state.jobs.get_mut(&id).unwrap().pending.as_mut().unwrap().waiting_for=None;}},
                }
            }
            let mut running=job(100000);running.launch();running.pending.take();state.jobs.insert(100000,running);state.begin_execution(100000);
            state.assert_execution_partition();
            let expected=frozen_capacity_needs(state.jobs.values());
            assert_eq!(expected,frozen_indexed_capacity_needs(&state));
            assert_eq!(expected,test_state_capacity_needs(&state));
            state.end_execution(100000);state.jobs.remove(&100000);
        }
        state.jobs.clear();state.queue.clear();
    }}
}
#[test]
#[ignore="D03 frozen full / frozen indexed / candidate owned aggregation; serial CPU and wall only"]
fn benchmark_tier_demand_candidate_aggregation() {
    use std::hint::black_box;
    fn cpu_ns()->u128 {
        let mut stamp=libc::timespec {tv_sec:0,tv_nsec:0};
        assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut stamp)},0);
        stamp.tv_sec as u128*1_000_000_000+stamp.tv_nsec as u128
    }
    for retained in [0,64,4096,16384] {for pending in [0,1,64,256] {for pools in [1,4,64] {for spare in [false,true] {
        let scheduler=fixture();let mut state=scheduler.shared.state.lock();populate(&mut state,retained,pending);
        for (position,id) in (retained as u64+1..=(retained+pending) as u64).enumerate() {
            let target=key(&format!("pool-{}",position%pools));
            let job=state.jobs.get_mut(&id).unwrap();
            let WorkPlan::Copy(plan)=&mut job.pending.as_mut().unwrap().plan else {unreachable!()};
            plan.target=target.clone();job.capacity_pressure=vec![target.location];
        }
        if spare {state.jobs.reserve((retained+pending).saturating_mul(4));}
        let expected=frozen_capacity_needs(state.jobs.values());
        assert_eq!(expected,frozen_indexed_capacity_needs(&state));assert_eq!(expected,test_state_capacity_needs(&state));
        for (round,order) in [[0,1,2],[1,2,0],[2,0,1],[2,1,0],[1,0,2],[0,2,1]].into_iter().enumerate() {
            for arm in order {
                // Warm each same-path arm outside timing; every output is consumed.
                for _ in 0..10 {bench_demand_arm(&state,arm);}
                let cpu=cpu_ns();let started=Instant::now();
                for _ in 0..200 {
                    let state=black_box(&*state);
                    bench_demand_arm(state,arm);
                }
                let wall=started.elapsed().as_nanos();let cpu=cpu_ns()-cpu;
                println!("tier_candidate_aggregation retained={retained} pending={pending} pools={pools} capacity={} spare={spare} round={round} arm={} calls=200 wall_total_ns={wall} cpu_total_ns={cpu}",
                    state.jobs.capacity(),["full","indexed","candidate_owned"][arm]);
            }
        }
        state.jobs.clear();state.queue.clear();
    }}}}
}

#[test]
fn tier_owned_aggregate_survives_original_jobs_removal() {
    let scheduler=fixture();
    let output={
        let mut state=scheduler.shared.state.lock();populate(&mut state,64,64);
        for (position,id) in (65..=128).enumerate() {
            let location=key(&format!("unique-{position}")).location;
            let original=state.jobs.get_mut(&id).unwrap();
            original.capacity_pressure=vec![location.clone()];
            let WorkPlan::Copy(plan)=&mut original.pending.as_mut().unwrap().plan else {unreachable!()};
            plan.target.location=location;
        }
        let expected=frozen_capacity_needs(state.jobs.values());
        let output=state_capacity_needs(&state);
        assert_eq!(output,expected);
        state.jobs.clear();state.queue.clear();output
    };
    assert_eq!(output.len(),64);
    assert!(output.iter().all(|(location,count)|location.pool.starts_with("unique-") && *count==Some(1)));
}

#[test]
fn demand_tier_peels_prefix_tail_chain_and_scans_all_canonical_groups_past_64_policies() {
    omni_native_runtime::task::block_on(async {
        use crate::global_param::local_transport::LocalTransport;
        use crate::memory::{Location, StorageMedium};
        use crate::Transport;
        let transport = Arc::new(LocalTransport::default());
        let make_key = |pool: String| ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool,
                storage: StorageMedium::Host { numa: None, pinned: false },
            },
        };
        // 2 independent aligned groups x 40 components = 80 raw TierPolicy entries (> 64).
        let components = 40usize;
        let tail_pages = 16usize;
        let g0_src: Vec<_> = (0..components).map(|c| make_key(format!("g0-src-{c:02}"))).collect();
        let g0_dst: Vec<_> = (0..components).map(|c| make_key(format!("g0-dst-{c:02}"))).collect();
        let g1_src: Vec<_> = (0..components).map(|c| make_key(format!("g1-src-{c:02}"))).collect();
        let g1_dst: Vec<_> = (0..components).map(|c| make_key(format!("g1-dst-{c:02}"))).collect();
        for k in g0_src.iter().chain(&g0_dst).chain(&g1_src).chain(&g1_dst) {
            transport.register_location(k.location.clone(), tail_pages, 8).unwrap();
        }
        for grp in [&g0_src, &g0_dst, &g1_src, &g1_dst] {
            transport.bind_aligned_group(&grp.iter().map(|k| k.location.clone()).collect::<Vec<_>>()).unwrap();
        }
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let page_id_of = |c: usize, pid: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: format!("c{c:02}").into(),
            page_id: pid,
        };
        // Populate a 16-page linear prefix chain (100 -> 101 -> ... -> 115) on group 1 (past index 64!).
        let seq: Vec<u64> = (100..100 + tail_pages as u64).collect();
        for &pid in &seq {
            let allocs = transport.allocate_aligned_group(
                &g1_src.iter().map(|k| (k.location.clone(), 8, 1)).collect::<Vec<_>>()
            ).unwrap();
            let mut rows = Vec::with_capacity(components);
            for c in 0..components {
                let a = allocs[c][0].clone();
                assert!(matches!(transport.write_replica(&a, &[pid as u8; 8]), crate::memory::Completion::Complete));
                rows.push((page_id_of(c, pid), g1_src[c].clone(), a));
            }
            drop(store.adopt_completed(&rows, || {}).await.unwrap());
        }
        let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
            Arc::from("kv"), Arc::from("r"), Arc::from("s"),
        );
        store.prefix_topology().register_sequence(&ns, &seq);
        store.prefix_topology().mark_resident_batch(&ns, &seq, &g1_src[0].location);
        // Direct verification: idle_pages_missing_filtered peels all 16 tail pages in leaf-to-root order in ONE scan.
        let mut cursor = Default::default();
        let peeled = store.idle_pages_missing_filtered(&g1_src[0], None, false, None, 16, 64, &mut cursor);
        let peeled_ids: Vec<u64> = peeled.iter().map(|p| p.page_id).collect();
        let expected_rev: Vec<u64> = seq.iter().copied().rev().collect();
        assert_eq!(peeled_ids, expected_rev, "retiring scan must peel the entire contiguous tail chain leaf-to-root");
        // With leaf 115 in-flight, its parent 114 must NOT be peeled ahead of it.
        let mut in_flight: HashSet<u64, ahash::RandomState> = HashSet::default();
        in_flight.insert(115);
        let mut cursor2 = Default::default();
        let blocked_peel = store.idle_pages_missing_filtered(&g1_src[0], None, false, Some(&in_flight), 16, 64, &mut cursor2);
        assert!(blocked_peel.is_empty(), "ancestors must not be peeled while their leaf child is in flight");
        // End-to-end TierMaintenance tick across 80 raw policies queues all 16 pages in ONE tick for group 1.
        let mut policies = Vec::with_capacity(components * 2);
        for c in 0..components {
            policies.push(TierPolicy {
                watermark_enabled: true, source: g0_src[c].clone(), target: g0_dst[c].clone(),
                high_percent: 80, low_percent: 40, batch_pages: 32,
            });
            policies.push(TierPolicy {
                watermark_enabled: true, source: g1_src[c].clone(), target: g1_dst[c].clone(),
                high_percent: 80, low_percent: 40, batch_pages: 32,
            });
        }
        let tiers = TierMaintenance::new(policies).unwrap();
        let scheduler = PhysicalTransfers::new(
            1, store.clone(),
            TransferLimits { workers: 2, capacity: 64, reserved_demand: 4, max_records: 256, max_active_bytes: 1 << 20, aging_ms: 100 },
        ).unwrap();
        // Simulate a foreground capacity waiter blocked on g1_src[0] needing 16 slots.
        {
            let owner = scheduler.open_owner().unwrap();
            let scope = scheduler.request_scopes(&[(owner, 1)]).unwrap().remove(0);
            let plan = crate::global_param::allocation_group::AllocationGroup::from(
                crate::global_param::allocation_plan::AllocationPlan {
                    target: g1_src[0].clone(),
                    page_bytes: 8,
                    read_pages: vec![].into(),
                    cow_sources: vec![],
                    scratch_pages: 16,
                    cow_copy_bytes: Vec::new(),
                },
            )
            .into();
            let work = WorkPlan::Allocation(work::AllocationWork {
                plan,
                refs: Arc::new(crate::global_param::request_refs::GlobalRequestRefs::new(1, 1024, store.clone()).unwrap()),
                scope,
                operation: 1,
                preload_retry: Mutex::new(None),
                wait_override: None,
            });
            let mut state = scheduler.shared.state.lock();
            let ticket = scheduler.shared.events.ticket(&g1_src[0].location).unwrap();
            let id = 1u64;
            let mut job = Job::new(
                Pending {
                    plan: work,
                    bytes: 8,
                    waiting_for: Some(vec![ticket]),
                    after: vec![],
                    frontier: vec![],
                },
                Instant::now(),
                None,
                false,
            );
            job.capacity_pressure = vec![g1_src[0].location.clone()];
            state.jobs.insert(id, job);
            state.queue.insert(id);
        }
        let tick = tiers.tick_with_foreground(&scheduler, true).unwrap();
        assert_eq!(tick.queued, 16, "one tick must queue the entire 16-page tail chain across >64 raw policies");
        // Wait for worker wave to finish offloading + retiring all 16 pages atomically.
        let deadline = Instant::now() + Duration::from_secs(5);
        while transport.pool_usage(&g1_src[0].location).unwrap().available < 16 {
            assert!(Instant::now() < deadline, "tail-chain demand offload did not retire all 16 pages");
            omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
        }
        assert_eq!(transport.pool_usage(&g1_src[0].location).unwrap().available, 16);
        assert_eq!(transport.pool_usage(&g1_dst[0].location).unwrap().available, 0);
        scheduler.shared.state.lock().jobs.clear();
        scheduler.shared.state.lock().queue.clear();
    });
}

#[test]
fn layout_merge_skips_orphaned_single_rank_shards_and_retires_orphans_under_demand() {
    omni_native_runtime::task::block_on(async {
        use crate::Transport;
        let transport = Arc::new(LocalTransport::default());
        let host_loc = |pool: &str| Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: pool.into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let r0 = ReplicaKey { layout: "tp2_r0".into(), location: host_loc("r0") };
        let r1 = ReplicaKey { layout: "tp2_r1".into(), location: host_loc("r1") };
        let canon = ReplicaKey { layout: "canon".into(), location: host_loc("canon") };
        transport.register_location(r0.location.clone(), 4, 8).unwrap();
        transport.register_location(r1.location.clone(), 4, 8).unwrap();
        transport.register_location(canon.location.clone(), 8, 16).unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
        let mk_spec = |heads: Vec<String>| LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["kv".into()]],
            slice_axes: vec![heads],
            tensor: TensorSchema {
                page_size: 4,
                mid_shape: vec![],
                post_shape: vec![2],
                dtype: DType::U8,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        store.register_component_layout("tp2_r0".into(), "kv".into(), mk_spec(vec!["h0".into()])).unwrap();
        store.register_component_layout("tp2_r1".into(), "kv".into(), mk_spec(vec!["h1".into()])).unwrap();
        store
            .register_component_layout("canon".into(), "kv".into(), mk_spec(vec!["h0".into(), "h1".into()]))
            .unwrap();
        let mk_page = |id: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "kv".into(),
            page_id: id,
        };
        // Seed 2 older orphaned single-rank shards [1, 2] ONLY on r0 (absent on r1),
        // plus 2 newer complete TP=2 pages [3, 4] on BOTH r0 and r1 -> r0 is 4/4 full.
        for id in [1u64, 2] {
            let alloc = transport.allocate_replicas(&r0.location, 8, 1).unwrap().pop().unwrap();
            assert!(matches!(transport.write_replica(&alloc, &[id as u8; 8]), crate::memory::Completion::Complete));
            drop(store.adopt_completed(&[(mk_page(id), r0.clone(), alloc)], || {}).await.unwrap());
        }
        for id in [3u64, 4] {
            let a0 = transport.allocate_replicas(&r0.location, 8, 1).unwrap().pop().unwrap();
            let a1 = transport.allocate_replicas(&r1.location, 8, 1).unwrap().pop().unwrap();
            assert!(matches!(transport.write_replica(&a0, &[id as u8; 8]), crate::memory::Completion::Complete));
            assert!(matches!(transport.write_replica(&a1, &[(id + 10) as u8; 8]), crate::memory::Completion::Complete));
            drop(store.adopt_completed(&[(mk_page(id), r0.clone(), a0), (mk_page(id), r1.clone(), a1)], || {}).await.unwrap());
        }
        assert_eq!(transport.pool_usage(&r0.location).unwrap().available, 0);

        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 2,
                capacity: 32,
                reserved_demand: 2,
                max_records: 64,
                max_active_bytes: 1 << 20,
                aging_ms: 50,
            },
        )
        .unwrap();
        let merge = LayoutMergePolicy {
            watermark_enabled: true,
            template: mk_page(0),
            sources: vec![vec![("kv".into(), r0.clone())], vec![("kv".into(), r1.clone())]],
            targets: vec![("kv".into(), canon.clone())],
            high_percent: 80,
            low_percent: 40,
            batch_pages: 2,
        };
        let tiers = Arc::new(TierMaintenance::new(vec![]).unwrap());
        tiers.add_merge_policies(vec![merge]).unwrap();
        scheduler.bind_tier_maintenance(&tiers);

        // Park a foreground demand waiter needing 2 slots on r0.
        let park_waiter = |sched: &PhysicalTransfers, job_id: u64, need: usize| {
            let owner = sched.open_owner().unwrap();
            let scope = sched.request_scopes(&[(owner, job_id)]).unwrap().remove(0);
            let plan = crate::global_param::allocation_group::AllocationGroup::from(
                crate::global_param::allocation_plan::AllocationPlan {
                    target: r0.clone(),
                    page_bytes: 8,
                    read_pages: vec![].into(),
                    cow_sources: vec![],
                    scratch_pages: need,
                    cow_copy_bytes: Vec::new(),
                },
            )
            .into();
            let work = WorkPlan::Allocation(work::AllocationWork {
                scope,
                operation: job_id,
                plan,
                refs: Arc::new(crate::global_param::request_refs::GlobalRequestRefs::new(1, 16, store.clone()).unwrap()),
                preload_retry: Mutex::new(None),
                wait_override: None,
            });
            let mut state = sched.shared.state.lock();
            let ticket = sched.shared.events.ticket(&r0.location).unwrap();
            let mut job = Job::new(
                Pending { plan: work, bytes: 8, waiting_for: Some(vec![ticket]), after: vec![], frontier: vec![] },
                Instant::now(),
                None,
                false,
            );
            job.capacity_pressure = vec![r0.location.clone()];
            state.jobs.insert(job_id, job);
            state.queue.insert(job_id);
        };
        park_waiter(&scheduler, 9001, 2);

        // Part 1: Merge scan must skip older orphans [1, 2] before heap truncation and merge+retire [3, 4].
        let tick1 = tiers.tick_with_foreground(&scheduler, true).unwrap();
        assert_eq!(tick1.queued, 2, "must skip older single-rank orphans and queue complete pages [3, 4]");
        let deadline = Instant::now() + Duration::from_secs(5);
        while transport.pool_usage(&r0.location).unwrap().available < 2 {
            assert!(Instant::now() < deadline, "valid mergeable pages [3, 4] were not merged and retired");
            omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
        }
        assert!(store.has_ready_replica(&mk_page(3), &canon));
        assert!(store.has_ready_replica(&mk_page(4), &canon));
        assert!(!store.has_ready_replica(&mk_page(3), &r0));
        assert!(!store.has_ready_replica(&mk_page(4), &r0));

        // Part 2: Only unmergeable orphans [1, 2] remain on r0; under demand of 4 slots,
        // TierMaintenance must retire the orphans directly instead of deadlocking forever.
        {
            let mut state = scheduler.shared.state.lock();
            state.jobs.remove(&9001);
            state.queue.remove(&9001);
        }
        park_waiter(&scheduler, 9002, 4);
        let tick2 = tiers.tick_with_foreground(&scheduler, true).unwrap();
        assert_eq!(tick2.queued, 2, "demand with only unmergeable orphans must queue orphan retirement");
        let deadline2 = Instant::now() + Duration::from_secs(5);
        while transport.pool_usage(&r0.location).unwrap().available < 4 {
            assert!(Instant::now() < deadline2, "orphaned single-rank shards were not retired under demand");
            omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
        }
        assert!(!store.has_ready_replica(&mk_page(1), &r0));
        assert!(!store.has_ready_replica(&mk_page(2), &r0));
        assert!(!store.has_ready_replica(&mk_page(1), &canon));
        {
            let mut state = scheduler.shared.state.lock();
            state.jobs.remove(&9002);
            state.queue.remove(&9002);
        }
    });
}

#[test]
fn three_tier_demand_evicts_l1_when_warm_tier_is_pinned_and_demand_stalled() {
    omni_native_runtime::task::block_on(async {
        use crate::Transport;
        use crate::global_param::replicas::AllocationPlan;
        use crate::global_param::request_refs::GlobalRequestRefs;
        let transport = Arc::new(LocalTransport::default());
        let loc = |pool: &str| Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: pool.into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let hot = ReplicaKey { layout: "full".into(), location: loc("hot") };
        let warm = ReplicaKey { layout: "full".into(), location: loc("warm") };
        let cold = ReplicaKey { layout: "full".into(), location: loc("cold") };
        transport.register_location(hot.location.clone(), 2, 8).unwrap();
        transport.register_location(warm.location.clone(), 2, 8).unwrap();
        transport.register_location(cold.location.clone(), 4, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let mk_page = |id: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "kv".into(),
            page_id: id,
        };
        // Fill hot (2/2) with idle unbacked pages [1, 2].
        for id in [1u64, 2] {
            let alloc = transport.allocate_replicas(&hot.location, 8, 1).unwrap().pop().unwrap();
            assert!(matches!(transport.write_replica(&alloc, &[id as u8; 8]), crate::memory::Completion::Complete));
            drop(store.adopt_completed(&[(mk_page(id), hot.clone(), alloc)], || {}).await.unwrap());
        }
        // Fill warm (2/2) with actively leased (pinned) pages [10, 11], while cold has 4 free slots.
        let mut pinned_warm = Vec::new();
        for id in [10u64, 11] {
            let alloc = transport.allocate_replicas(&warm.location, 8, 1).unwrap().pop().unwrap();
            assert!(matches!(transport.write_replica(&alloc, &[id as u8; 8]), crate::memory::Completion::Complete));
            let lease = store.adopt_completed(&[(mk_page(id), warm.clone(), alloc)], || {}).await.unwrap().pop().unwrap();
            pinned_warm.push(lease);
        }
        let tiers = Arc::new(TierMaintenance::new(vec![
            TierPolicy { watermark_enabled: true, source: hot.clone(), target: warm.clone(), high_percent: 80, low_percent: 40, batch_pages: 2 },
            TierPolicy { watermark_enabled: true, source: warm.clone(), target: cold.clone(), high_percent: 80, low_percent: 40, batch_pages: 2 },
        ]).unwrap());
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits { workers: 2, capacity: 32, reserved_demand: 4, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
        ).unwrap();
        scheduler.bind_tier_maintenance(&tiers);
        let refs = Arc::new(GlobalRequestRefs::new(1, 16, store.clone()).unwrap());
        let owner = scheduler.open_owner().unwrap();
        scheduler.bind_global_references(owner, refs.clone()).unwrap();
        // Request 1 scratch page on full `hot` while `warm` is 100% pinned and `cold` has free space.
        let _ = scheduler.submit_allocation_groups(
            owner,
            1,
            vec![(
                1,
                AllocationPlan { target: hot.clone(), page_bytes: 8, read_pages: vec![].into(), cow_sources: vec![], scratch_pages: 1, cow_copy_bytes: vec![] }.into(),
            )],
            refs.clone(),
        ).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let status = scheduler.poll_request_operation(owner, 1, Some(1)).unwrap().pop().unwrap().status;
            if matches!(status, TransferStatus::Prepared { .. }) {
                break;
            }
            assert!(Instant::now() < deadline, "L1 allocation deadlocked when warm tier was pinned and demand-stalled: {status:?}");
            let _ = tiers.tick_with_foreground(&scheduler, true).unwrap();
            omni_native_runtime::io::sleep(Duration::from_millis(10)).await.unwrap();
        }
        drop(pinned_warm);
        let _ = scheduler.close_owner(owner);
    });
}

#[test]
fn demand_copy_and_reshard_reclaim_full_unrouted_target_pool_without_deadlock() {
    omni_native_runtime::task::block_on(async {
        use crate::Transport;
        use crate::core::layout::{Codec, DType, LayoutSpec, TensorSchema};
        use crate::global_param::replicas::ReshardRequest;
        let transport = Arc::new(LocalTransport::default());
        let loc = |pool: &str| Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: pool.into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let src = ReplicaKey { layout: "full".into(), location: loc("src") };
        let dst = ReplicaKey { layout: "full".into(), location: loc("dst") };
        transport.register_location(src.location.clone(), 4, 8).unwrap();
        transport.register_location(dst.location.clone(), 1, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let spec = LayoutSpec {
            version: 2,
            sub_axes: vec![vec!["kv".into()]],
            slice_axes: vec![vec!["h0".into()]],
            tensor: TensorSchema {
                page_size: 4,
                mid_shape: vec![],
                post_shape: vec![2],
                dtype: DType::U8,
                dummy_prefix_rows: 0,
                sliding_window: None,
            },
            codec: Codec::L1Block {},
        };
        store.register_component_layout("full".into(), "kv".into(), spec).unwrap();
        let mk_page = |id: u64| PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "kv".into(),
            page_id: id,
        };
        // Seed src pages [1, 2] and occupy 100% of dst (cap=1) with idle page [99].
        for (key, id) in [(&src, 1u64), (&src, 2u64), (&dst, 99u64)] {
            let alloc = transport.allocate_replicas(&key.location, 8, 1).unwrap().pop().unwrap();
            assert!(matches!(transport.write_replica(&alloc, &[id as u8; 8]), crate::memory::Completion::Complete));
            drop(store.adopt_completed(&[(mk_page(id), key.clone(), alloc)], || {}).await.unwrap());
        }
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits { workers: 2, capacity: 32, reserved_demand: 4, max_records: 64, max_active_bytes: 1024, aging_ms: 100 },
        ).unwrap();
        let empty_tiers = Arc::new(TierMaintenance::new(vec![]).unwrap());
        scheduler.bind_tier_maintenance(&empty_tiers);
        // 1) Demand Copy (retire_source=false) into full unrouted dst must reclaim [99] and complete.
        let copy_token = scheduler.submit(TransferPlan {
            page: mk_page(1),
            source: src.clone(),
            target: dst.clone(),
            kind: TransferKind::Demand,
            retire_source: false,
            queue_timeout: None,
        }).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let status = scheduler.status(copy_token).unwrap();
            if matches!(status, TransferStatus::Complete { .. }) {
                break;
            }
            assert!(Instant::now() < deadline, "Demand Copy deadlocked on full unrouted pool: {status:?}");
            omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
        }
        assert!(store.has_ready_replica(&mk_page(1), &dst));
        // 2) Reshard into full unrouted dst (now occupied by [1]) must reclaim [1] and complete.
        let owner = scheduler.open_owner().unwrap();
        let _ = scheduler.submit_reshard(
            owner,
            1,
            1,
            ReshardRequest {
                sources: vec![(mk_page(2), src.clone())],
                targets: vec![(mk_page(2), dst.clone())],
            },
        ).unwrap();
        let deadline2 = Instant::now() + Duration::from_secs(3);
        loop {
            let status = scheduler.poll_request_operation(owner, 1, Some(1)).unwrap().pop().unwrap().status;
            if matches!(status, TransferStatus::Resharded { .. }) {
                break;
            }
            assert!(Instant::now() < deadline2, "Reshard deadlocked on full unrouted pool: {status:?}");
            omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
        }
        assert!(store.has_ready_replica(&mk_page(2), &dst));
        let _ = scheduler.close_owner(owner);
    });
}

#[test]
fn tier_wave_demand_sums_concurrent_capacity_waiters_into_single_batch() {
    omni_native_runtime::task::block_on(async {
        let transport = Arc::new(LocalTransport::default());
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        let hot = key("wave-hot");
        let warm = key("wave-warm");
        transport.register_location(hot.location.clone(), 16, 8).unwrap();
        transport.register_location(warm.location.clone(), 16, 8).unwrap();
        for page_id in 0..16u64 {
            let p = PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "c".into(),
                page_id,
            };
            drop(store.initialize(&p, &hot, &[page_id as u8; 8]).await.unwrap());
        }
        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 1,
                capacity: 64,
                reserved_demand: 4,
                max_records: 256,
                max_active_bytes: 1 << 20,
                aging_ms: 100,
            },
        )
        .unwrap();
        let tiers = TierMaintenance::new(vec![TierPolicy {
            watermark_enabled: true,
            source: hot.clone(),
            target: warm.clone(),
            high_percent: 80,
            low_percent: 40,
            batch_pages: 8,
        }])
        .unwrap();
        let owner = scheduler.open_owner().unwrap();
        let refs = Arc::new(crate::global_param::request_refs::GlobalRequestRefs::new(1, 32, store.clone()).unwrap());
        let ticket = scheduler.shared.events.ticket(&hot.location).unwrap();
        let scopes: Vec<_> = (1u64..=8)
            .map(|req| scheduler.request_scopes(&[(owner, req)]).unwrap().remove(0))
            .collect();
        {
            let mut state = scheduler.shared.state.lock();
            for (idx, scope) in scopes.into_iter().enumerate() {
                let req = idx as u64 + 1;
                let plan = crate::global_param::allocation_plan::AllocationPlan {
                    target: hot.clone(),
                    page_bytes: 8,
                    read_pages: vec![].into(),
                    cow_sources: vec![],
                    scratch_pages: 1,
                    cow_copy_bytes: vec![],
                };
                let mut parked = Job::new(
                    Pending {
                        plan: WorkPlan::Allocation(work::AllocationWork {
                            plan: crate::global_param::allocation_group::AllocationGroup::from(plan).into(),
                            refs: refs.clone(),
                            scope,
                            operation: req,
                            preload_retry: Mutex::new(None),
                            wait_override: None,
                        }),
                        bytes: 8,
                        waiting_for: Some(vec![ticket.clone()]),
                        after: vec![],
                        frontier: vec![],
                    },
                    Instant::now(),
                    None,
                    false,
                );
                parked.capacity_pressure = vec![hot.location.clone()];
                let job_id = 8000 + req;
                state.jobs.insert(job_id, parked);
                state.queue.insert(job_id);
            }
            let wave = state_capacity_wave_needs(&state);
            assert_eq!(
                wave.get(&hot.location),
                Some(&CapacityWaveNeed { single: Some(1), total: 8 })
            );
        }
        let tick = tiers.tick_with_foreground(&scheduler, true).unwrap();
        assert_eq!(
            tick.queued, 8,
            "8 concurrent 1-page waiters must queue a single 8-page wave rather than serializing 1 page at a time"
        );
        let mut state = scheduler.shared.state.lock();
        for req in 1u64..=8 {
            let job_id = 8000 + req;
            state.queue.remove(&job_id);
            state.jobs.remove(&job_id);
        }
        drop(state);
        let _ = scheduler.close_owner(owner);
    });
}

#[test]
fn fine_mode_full_intermediate_tier_keeps_coalesced_demand_wave_without_single_page_throttle() {
    omni_native_runtime::task::block_on(async {
        use crate::Transport;
        let transport = Arc::new(LocalTransport::default());
        let dir = tempfile::tempdir().unwrap();
        let hot = key("hbm-fine");
        let warm = key("cpu-fine");
        let cold = ReplicaKey {
            layout: "full".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "ssd-fine".into(),
                storage: StorageMedium::File { volume: "ssd-fine".into() },
            },
        };
        transport.register_location(hot.location.clone(), 32, 8).unwrap();
        transport.register_location(warm.location.clone(), 4, 8).unwrap();
        transport
            .register_temporary_file_location(
                cold.location.clone(),
                dir.path(),
                32,
                8,
                crate::memory::FileDurability::SyncData,
            )
            .unwrap();
        let store = Arc::new(ReplicaStore::new(transport.clone()));
        assert!(!store.macro_page_policy().enabled(), "default store must be in fine mode");
        let page = |id| PageIdentity {
            parameter: "kv".into(),
            revision: "r".into(),
            schema: "s".into(),
            component: "kv".into(),
            page_id: id,
        };
        for id in 0..32u64 {
            drop(store.initialize(&page(id), &hot, &[(id + 1) as u8; 8]).await.unwrap());
        }
        // Fill intermediate `warm` tier completely (`available == 0`).
        for id in 100..104u64 {
            drop(store.initialize(&page(id), &warm, &[(id % 250) as u8; 8]).await.unwrap());
        }
        assert_eq!(transport.pool_usage(&warm.location).unwrap().available, 0);

        let scheduler = PhysicalTransfers::new(
            1,
            store.clone(),
            TransferLimits {
                workers: 2,
                capacity: 128,
                reserved_demand: 4,
                max_records: 256,
                max_active_bytes: 4096,
                aging_ms: 100,
            },
        )
        .unwrap();
        let tiers = TierMaintenance::new(vec![
            TierPolicy {
                watermark_enabled: true,
                source: hot.clone(),
                target: warm.clone(),
                high_percent: 85,
                low_percent: 50,
                batch_pages: 8,
            },
            TierPolicy {
                watermark_enabled: true,
                source: warm.clone(),
                target: cold.clone(),
                high_percent: 85,
                low_percent: 50,
                batch_pages: 8,
            },
        ])
        .unwrap();
        // Inject a tracked `warm -> cold` job so the `tracked.iter().any(|(_, src, _)| src == &policy.target.location)`
        // full-intermediate-tier condition is actively true while `warm` has 0 available slots.
        let dummy_warm_tok = scheduler
            .submit_batch(vec![TransferPlan {
                page: page(100),
                source: warm.clone(),
                target: cold.clone(),
                kind: TransferKind::Offload,
                retire_source: false,
                queue_timeout: None,
            }])
            .unwrap()
            .remove(0);
        tiers
            .monitor
            .lock()
            .pending
            .push((dummy_warm_tok, warm.location.clone(), false));

        // Park 8 concurrent 1-page demand waiters on `hot`.
        let owner = scheduler.open_owner().unwrap();
        let refs = Arc::new(crate::global_param::request_refs::GlobalRequestRefs::new(1, 64, store.clone()).unwrap());
        let ticket = scheduler.shared.events.ticket(&hot.location).unwrap();
        {
            let mut state = scheduler.shared.state.lock();
            for req in 1u64..=8 {
                let scope = Arc::new(crate::lifecycle::RequestScope::new(
                    owner,
                    req,
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                ));
                let plan = crate::global_param::allocation_plan::AllocationPlan {
                    target: hot.clone(),
                    page_bytes: 8,
                    read_pages: vec![].into(),
                    cow_sources: vec![],
                    scratch_pages: 1,
                    cow_copy_bytes: vec![],
                };
                let mut parked = Job::new(
                    Pending {
                        plan: WorkPlan::Allocation(work::AllocationWork {
                            plan: crate::global_param::allocation_group::AllocationGroup::from(plan).into(),
                            refs: refs.clone(),
                            scope,
                            operation: req,
                            preload_retry: Mutex::new(None),
                            wait_override: None,
                        }),
                        bytes: 8,
                        waiting_for: Some(vec![ticket.clone()]),
                        after: vec![],
                        frontier: vec![],
                    },
                    Instant::now(),
                    None,
                    false,
                );
                parked.capacity_pressure = vec![hot.location.clone()];
                let job_id = 8500 + req;
                state.jobs.insert(job_id, parked);
                state.queue.insert(job_id);
            }
        }
        let _ = tiers.tick_with_foreground(&scheduler, true).unwrap();
        let hot_demand_queued = tiers
            .monitor
            .lock()
            .pending
            .iter()
            .filter(|(_, src, retire)| src == &hot.location && *retire)
            .count();
        assert_eq!(
            hot_demand_queued, 8,
            "fine-mode upstream demand offload must NOT throttle to 1 page when intermediate tier is full and draining"
        );
        {
            let mut state = scheduler.shared.state.lock();
            for req in 1u64..=8 {
                let job_id = 8500 + req;
                state.queue.remove(&job_id);
                state.jobs.remove(&job_id);
            }
        }
        let _ = scheduler.close_owner(owner);
    });
}
