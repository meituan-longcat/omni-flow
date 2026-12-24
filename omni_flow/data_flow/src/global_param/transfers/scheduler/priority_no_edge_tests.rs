//! Differential production selector/graph tests. The reference below is copied
//! verbatim from the frozen input, without a deliberately slower algorithm.
use super::*;
use crate::global_param::{allocation_plan::AllocationPlan,request_refs::GlobalRequestRefs,
    metadata::redis::RedisMetadata,sessions::{SessionStore,SessionLimits}};
type PriorityTable=HashMap<u64,(u8,bool),ahash::RandomState>;
fn donations_reference(state:&State,now:Instant,aging_ms:u64,maintenance:&[u64])->Option<PriorityTable> {
    if maintenance.iter().all(|id| {
        let job=&state.jobs[id];job.cancelled() || job.pending.as_ref().is_some_and(|pending|
            pending.after.is_empty() && pending.frontier.is_empty() && pending.waiting_for.is_none())
    }) {
        return None;
    }
    Some(priority_graph_reference(state,now,aging_ms,maintenance))
}fn priority_graph_reference(state:&State,now:Instant,aging_ms:u64,maintenance:&[u64])->PriorityTable {
    // Borrow canonical jobs once, without repeating their hash lookups.
    // Recheck cancellation in each pass: native close flags remain atomic
    // and can change while the scheduler state lock is held.
    let jobs=maintenance.iter().filter_map(|id| {
        let job=&state.jobs[id];(!job.cancelled()).then_some((*id,job))
    }).collect::<Vec<_>>();
    let mut priorities=PriorityTable::with_capacity_and_hasher(jobs.len(),Default::default());
    let mut edges:HashMap<u64,Vec<u64>,ahash::RandomState>=HashMap::with_capacity_and_hasher(jobs.len(),Default::default());
    let mut reclaim:HashMap<&crate::memory::Location,Vec<u64>>=HashMap::new();
    // Dependency-only wakes need no pool-to-preload projection. Building it
    // eagerly expands every binding under the scheduler lock even when no
    // demand is waiting on a pool. Preserve the same donors when it is used.
    let preloads=std::cell::LazyCell::new(|| {
        let mut preloads:HashMap<crate::memory::Location,Vec<u64>>=HashMap::new();
        for (id,job) in &jobs {
            if job.cancelled() {continue;}
            if let WorkPlan::Preload(work)=&job.pending.as_ref().unwrap().plan {
                for location in work.target_locations() {preloads.entry(location).or_default().push(*id);}
            }
        }
        preloads
    });
    for (id,job) in &jobs {
        if job.cancelled() {continue;}
        let pending=job.pending.as_ref().unwrap();let aged=now.duration_since(job.created)>=Duration::from_millis(aging_ms);
        priorities.insert(*id,(pending.plan.rank(),aged));
        let mut dependencies=pending.after.clone();
        dependencies.extend(requests::frontiers::dependency_jobs(state,&pending.frontier));
        edges.insert(*id,dependencies);
        match &pending.plan {
            WorkPlan::Copy(plan) if plan.retire_source=>{reclaim.entry(&plan.source.location).or_default().push(*id);},
            WorkPlan::TierGroup(work) if work.anchor.retire_source=>for (source,_) in &work.routes {reclaim.entry(&source.location).or_default().push(*id);},
            _=>(),
        }
    }
    for (id,job) in &jobs {
        if job.cancelled() {continue;}
        let pending=job.pending.as_ref().unwrap();
        // A demand waiter can be waiting on this preload's canonical claim or
        // on capacity it is currently using. Derive donation from bounded pool
        // geometry, not a second canonical job/reader ownership registry.
        if pending.waiting_for.is_some() {
            let locations=match &pending.plan {WorkPlan::Prefix(work)=>work.target_locations(),_=>Vec::new()};
            for location in locations {if let Some(jobs)=preloads.get(&location) {edges.get_mut(id).unwrap().extend(jobs);}}
        }
        if let WorkPlan::Allocation(work)=&pending.plan {
            if pending.waiting_for.is_some() {
                for location in work.plan.write_locations() {
                    if let Some(jobs)=reclaim.get(location) {edges.get_mut(id).unwrap().extend(jobs);}
                }
            }
        }
    }
    let mut changed:VecDeque<_>=priorities.keys().copied().collect();
    while let Some(id)=changed.pop_front() {
        let donor=priorities[&id];
        for prior in edges.get(&id).into_iter().flatten() {
            if let Some(priority)=priorities.get_mut(prior) {
                if *priority<donor {*priority=donor;changed.push_back(*prior);}
            }
        }
    }
    priorities
}

fn enqueue_work(scheduler:&PhysicalTransfers,work:WorkPlan)->u64 {
    let mut pending=vec![Pending {plan:work,bytes:8,waiting_for:None,after:vec![],frontier:vec![]}];
    scheduler.enqueue(&mut scheduler.shared.state.lock(),&mut pending,false).unwrap()[0].id
}
fn allocation(scheduler:&PhysicalTransfers,request:u64)->WorkPlan {
    let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,request)]).unwrap().remove(0);
    WorkPlan::Allocation(work::AllocationWork {plan:crate::global_param::allocation_group::AllocationGroup::from(AllocationPlan {
        target:key("a"),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}).into(),
        refs:Arc::new(GlobalRequestRefs::new(1,1024,scheduler.shared.store.clone()).unwrap()),scope,operation:1,preload_retry:Mutex::new(None),wait_override:None})
}
fn check(state:&State,now:Instant) {
    let maintenance=state.maintenance_queue();let old=donations_reference(state,now,1000,&maintenance);
    let new=worker::donation_snapshot_for_test(state,now,1000,&maintenance);
    for id in &maintenance {
        let job=&state.jobs[id];let pending=job.pending.as_ref().unwrap();
        let base=(pending.plan.rank(),now.duration_since(job.created)>=Duration::from_millis(1000));
        if !job.cancelled() {assert_eq!(old.as_ref().and_then(|p|p.get(id)).copied().unwrap_or(base),new.as_ref().and_then(|p|p.get(id)).copied().unwrap_or(base),"effective priority of {id}");}
    }
    let candidates=|reference|worker::candidates_with_resolver_for_test(state,now,1000,reference).into_iter().map(|(id,p,_,continuation)|(id,p,continuation)).collect::<Vec<_>>();
    assert_eq!(candidates(donations_reference as fn(&State,Instant,u64,&[u64])->Option<PriorityTable>),candidates(worker::donation_snapshot_for_test));
}
fn actual_take(scheduler:&PhysicalTransfers,old:bool)->std::result::Result<Vec<u64>,&'static str> {
    if old {worker::take_with_resolver_for_test(&scheduler.shared,donations_reference)}
    else {worker::take_with_resolver_for_test(&scheduler.shared,worker::donation_snapshot_for_test)}
}

#[test]
fn allocation_waiters_without_retirement_have_identical_effective_priorities_and_waves() {
    // Include no ticket, unchanged capacity, and changed reclaim observations;
    // cancellation and parked maintenance entries remain original scheduler jobs.
    for wait in 0..3 {for recipient in 0..5 {for direct in [false,true] {for cancel in 0..3 {for aged in 0..3 {for parked in [false,true] {
        let mut results=Vec::new();
        for old in [false,true] {
            let scheduler=fixture();let mut transfer=plan(1);transfer.kind=TransferKind::Offload;transfer.retire_source=recipient==1 || recipient==3;
            let work=if recipient>=2 && recipient<=3 {WorkPlan::TierGroup(work::TierGroup {routes:vec![(key("a"),key("b"))],source_anchors:vec![key("a")],anchor:transfer,merge:None,capacity_retry:Mutex::new(None)})}else{WorkPlan::Copy(transfer)};
            let first=enqueue_work(&scheduler,work);let donor=enqueue_work(&scheduler,allocation(&scheduler,1));let ready=enqueue_work(&scheduler,WorkPlan::Copy(plan(2)));
            let now=Instant::now();
            {let mut state=scheduler.shared.state.lock();
                if recipient==4 {if let WorkPlan::Copy(plan)=&mut state.jobs.get_mut(&first).unwrap().pending.as_mut().unwrap().plan {plan.source=key("unrelated");plan.retire_source=true;}}
                if direct {state.jobs.get_mut(&ready).unwrap().pending.as_mut().unwrap().after=vec![donor];}
                if wait!=0 {let ticket=if wait==1 {scheduler.shared.events.ticket(&key("a").location).unwrap()}else{scheduler.shared.events.reclaim_ticket(&key("a").location).unwrap()};
                    state.jobs.get_mut(&donor).unwrap().pending.as_mut().unwrap().waiting_for=Some(vec![ticket]);}
                if aged>0 {state.jobs.get_mut(&[first,donor][aged-1]).unwrap().created=now-Duration::from_secs(2);}
                if cancel>0 {state.jobs.get_mut(&[first,donor][cancel-1]).unwrap().cancel();}
                if parked {state.park_native(donor);}
                check(&state,now);
            }
            if wait==2 {let reader=scheduler.shared.store.acquire(&plan(1).page,&key("a")).unwrap();drop(reader);let state=scheduler.shared.state.lock();check(&state,Instant::now());}
            results.push(actual_take(&scheduler,old));
        }
        assert_eq!(results[0],results[1],"wait={wait} recipient={recipient} direct={direct} cancel={cancel} aged={aged} parked={parked}");
    }}}}}}
}

struct Never;
impl SequenceMaterializer for Never {
    fn begin(&self,_:Arc<crate::lifecycle::RequestScope>,_:Vec<SequencePageTarget>)->sequence_materializer::MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {panic!("selector-only fixture cannot execute IO")}
}
fn session_limits()->SessionLimits {SessionLimits {max_sessions:16,max_streams:8,max_pages_per_session:64,max_retained_pages:256,max_publication_pages:256,max_retained_bytes:1<<20}}
fn preload(scheduler:&PhysicalTransfers,owner:OwnerToken,request:u64,metadata:Arc<RedisMetadata>)->std::net::TcpStream {
    let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let client=std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();let (channel,_)=listener.accept().unwrap();
    scheduler.submit_preload_receiver(owner,request,1,vec![PreloadBinding {fallback:None,bytes:8,parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),target:key("b"),page_stripe:None}],metadata,Arc::new(Never),channel,256,65536,Box::new(||{})).unwrap();client
}
#[test]
fn nonallocation_waiters_and_preload_donation_keep_the_frozen_graph() {
    for kind in ["copy","prefix"] {for with_preload in [false,true] {for cancelled in [false,true] {
        let mut results=Vec::new();
        for old in [false,true] {
            let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let metadata=Arc::new(RedisMetadata::with_domain("redis://127.0.0.1:1/","priority-oracle","revision",1,Duration::from_millis(5)).unwrap());
            let client=with_preload.then(||preload(&scheduler,owner,10,metadata.clone()));
            let refs=Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap());
            if kind=="prefix" {scheduler.bind_global_references(owner,refs.clone()).unwrap();scheduler.submit_prefix_match(owner,12,1,vec![vec![(plan(1).page,key("b"))]],refs,metadata,Some(Arc::new(Never))).unwrap();}
            else {scheduler.submit_request(owner,12,vec![(1,plan(1))]).unwrap();}
            scheduler.submit(plan(2)).unwrap();
            {let mut state=scheduler.shared.state.lock();let donor=state.owners[&owner.id].requests[&12].operations[&1].job;
                state.jobs.get_mut(&donor).unwrap().pending.as_mut().unwrap().waiting_for=Some(vec![scheduler.shared.events.ticket(&key("b").location).unwrap()]);
                if cancelled {state.jobs.get_mut(&donor).unwrap().cancel();}
                check(&state,Instant::now());
            }
            results.push(actual_take(&scheduler,old));drop(client);
        }
        assert_eq!(results[0],results[1],"kind={kind} preload={with_preload} cancelled={cancelled}");
    }}}
}

#[test]
fn producer_frontier_and_transitive_after_edges_keep_the_frozen_graph() {
    for cancelled in [false,true] {
        let mut results=Vec::new();for old in [false,true] {
        let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let sessions=Arc::new(SessionStore::new(1,session_limits(),scheduler.shared.store.clone()).unwrap());
        let session=sessions.open().unwrap();let token=scheduler.register_publication_producers(owner,1,session,vec![requests::ProducerSpec {lane:0,rank:None,component:0}],&sessions).unwrap()[0];
        scheduler.submit_producer_work(owner,1,"history_publication",Some(requests::ProducerBatch {token,first:0}),vec![(1,plan(1))],|operations|Ok(operations.into_iter().map(|(_,mut plan)|{plan.kind=TransferKind::Preload;Pending {plan:WorkPlan::Copy(plan),bytes:8,waiting_for:None,after:vec![],frontier:vec![]}}).collect())).unwrap();
        scheduler.submit_request_work(owner,1,"priority-consumer",vec![(2,plan(2))],|operations|Ok(operations.into_iter().map(|(_,plan)|Pending {plan:WorkPlan::Copy(plan),bytes:8,waiting_for:None,after:vec![],frontier:vec![token]}).collect())).unwrap();
        let mut state=scheduler.shared.state.lock();let recipient=state.owners[&owner.id].requests[&1].operations[&1].job;let donor=state.owners[&owner.id].requests[&1].operations[&2].job;
        state.jobs.get_mut(&donor).unwrap().created=Instant::now()-Duration::from_secs(2);
        if cancelled {state.jobs.get_mut(&recipient).unwrap().cancel();}
        check(&state,Instant::now());
        // Combine a frontier with a second ordinary dependent, so a direct
        // edge cannot suppress the producer's transitive fixed-point donation.
        state.jobs.get_mut(&donor).unwrap().pending.as_mut().unwrap().after=vec![recipient];check(&state,Instant::now());
        drop(state);results.push(actual_take(&scheduler,old));
        }assert_eq!(results[0],results[1],"frontier cancelled={cancelled}");
    }
}

#[test]
#[ignore="explicit frozen resolver versus conservative no-edge CPU A/B, no IO or E2E claim"]
fn allocation_capacity_donation_local_cost() {
    for count in [16usize,128,512] {for edges in [false,true] {
        let mut scheduler=fixture();{let shared=Arc::get_mut(&mut scheduler.shared).unwrap();shared.limits.capacity=8192;shared.limits.max_records=8192;}
        let mut ids=Vec::new();for i in 0..count {ids.push(enqueue_work(&scheduler,allocation(&scheduler,i as u64+1)));}
        let mut state=scheduler.shared.state.lock();let ticket=scheduler.shared.events.ticket(&key("a").location).unwrap();
        for id in &ids {state.jobs.get_mut(id).unwrap().pending.as_mut().unwrap().waiting_for=Some(vec![ticket.clone()]);}
        if edges {for pair in ids.windows(2) {state.jobs.get_mut(&pair[1]).unwrap().pending.as_mut().unwrap().after=vec![pair[0]];}}
        let now=Instant::now();let maintenance=state.maintenance_queue();check(&state,now);
        for round in 0..8 {for old in [round%2==0,round%2!=0] {
            let cpu=crate::util::thread_cpu_ns();let start=Instant::now();
            for _ in 0..100 {std::hint::black_box(if old {donations_reference(&state,now,1000,&maintenance)}else{worker::donation_snapshot_for_test(&state,now,1000,&maintenance)});}
            println!("priority_no_edge jobs={count} actual_edges={edges} round={round} old={old} calls=100 cpu_ns={} wall_ns={}",crate::util::thread_cpu_ns()-cpu,start.elapsed().as_nanos());
        }}
    }}
}

#[test]
fn prefix_capacity_waiter_donates_priority_to_retiring_merge_tier_group() {
    let scheduler = fixture();
    let owner = scheduler.open_owner().unwrap();
    let refs = Arc::new(GlobalRequestRefs::new(1, 32, scheduler.shared.store.clone()).unwrap());
    let metadata = Arc::new(
        RedisMetadata::with_domain("redis://127.0.0.1:1/", "priority-merge", "revision", 1, Duration::from_millis(5))
            .unwrap(),
    );
    scheduler.bind_global_references(owner, refs.clone()).unwrap();
    scheduler
        .submit_prefix_match(owner, 12, 1, vec![vec![(plan(1).page, key("a"))]], refs, metadata, Some(Arc::new(Never)))
        .unwrap();
    let mut transfer = plan(9);
    transfer.kind = TransferKind::Offload;
    transfer.retire_source = true;
    let merge_tier_group = WorkPlan::TierGroup(work::TierGroup {
        routes: vec![],
        source_anchors: vec![key("a")],
        anchor: transfer,
        merge: Some(crate::global_param::replicas::ReshardRequest {
            sources: vec![(plan(9).page, key("a"))],
            targets: vec![(plan(9).page, key("b"))],
        }),
        capacity_retry: Mutex::new(None),
    });
    let tier_id = enqueue_work(&scheduler, merge_tier_group);
    let mut state = scheduler.shared.state.lock();
    let prefix_id = state.owners[&owner.id].requests[&12].operations[&1].job;
    let ticket = scheduler.shared.events.ticket(&key("a").location).unwrap();
    state.jobs.get_mut(&prefix_id).unwrap().pending.as_mut().unwrap().waiting_for = Some(vec![ticket]);
    let now = Instant::now();
    let maintenance = state.maintenance_queue();
    let priorities = worker::priority_graph(&state, now, 1000, &maintenance);
    assert_eq!(
        priorities[&tier_id], priorities[&prefix_id],
        "parked Prefix waiter must donate foreground priority to retiring merge TierGroup on the same source pool"
    );
    drop(state);
    let _ = scheduler.close_owner(owner);
}
