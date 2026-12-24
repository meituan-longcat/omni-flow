//! Deterministic private work tests through the common physical scheduler.
use super::*;
use crate::global_param::transfers::TransferStatus;
use std::time::Instant;

pub(super) fn wait(mut condition:impl FnMut()->bool) {
    let deadline=Instant::now()+Duration::from_secs(3);
    while !condition() {assert!(Instant::now()<deadline,"scheduler did not settle");std::thread::yield_now();}
}
pub(super) fn status(f:&Fixture,request:u64)->TransferStatus {
    f.scheduler.poll_request(f.owner,request).unwrap().remove(0).status
}
pub(super) fn submit(f:&Fixture,request:u64,plan:AllocationPlan) {
    f.scheduler.submit_allocation_request(f.owner,request,vec![(1,plan)],f.refs.clone()).unwrap();
}

#[test]
fn demand_reclaims_idle_recomputable_cache_without_evicting_its_read_prefix() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new(false,false,32);
    for id in [10,11,12] {drop(f.store.initialize(&page(id),&f.target,&[id as u8;8]).await.unwrap());}
    let other_reader=f.store.acquire(&page(11),&f.target).unwrap();
    let plan=AllocationPlan {target:f.target.clone(),page_bytes:8,read_pages:vec![page(10)].into(),
        cow_sources:vec![],scratch_pages:2, cow_copy_bytes: Vec::new()};
    submit(&f,1,plan);
    wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));
    assert!(f.store.acquire(&page(10),&f.target).is_ok());
    assert!(f.store.acquire(&page(11),&f.target).is_ok());
    assert!(f.store.acquire(&page(12),&f.target).is_err());
    drop(other_reader);
    f.release();
}) }

#[test]
fn same_pool_fifo_prevents_small_bypass_but_unrelated_pool_keeps_progressing() {
    for cancel_head in [false,true] {
        let f=Fixture::new(false,false,32);let held=f.backend.local.allocate_replicas(&f.target.location,8,3).unwrap();
        let scratch=|target,count|AllocationPlan {target,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:count, cow_copy_bytes: Vec::new()};
        submit(&f,1,scratch(f.target.clone(),2));wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
        submit(&f,2,scratch(f.target.clone(),1));submit(&f,3,scratch(f.source.clone(),1));
        wait(||matches!(status(&f,3),TransferStatus::Prepared {..}));
        assert!(matches!(status(&f,2),TransferStatus::Queued),"younger one-page request cannot bypass older two-page request");
        if cancel_head {f.cancel();} else {
            f.backend.local.free_replicas(&held[..1]).unwrap();wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));
            assert!(matches!(status(&f,2),TransferStatus::WaitingCapacity|TransferStatus::Queued|TransferStatus::Running));f.release();
        }
        wait(||matches!(status(&f,2),TransferStatus::Prepared {..}));
        for request in [2,3] {f.scheduler.release_request(f.owner,request).unwrap();f.refs.release_request(f.owner,request).unwrap();}
        f.backend.local.free_replicas(if cancel_head {&held}else{&held[1..]}).unwrap();assert_eq!(f.refs.private_reserved_pages(),0);
    }
}

#[test]
fn holder_growth_bypasses_newcomer_and_competing_growth_remains_cancellable() {
    let f=Fixture::new(false,false,32);
    let scratch=|count|AllocationPlan {target:f.target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:count, cow_copy_bytes: Vec::new()};
    for request in [1,2] {submit(&f,request,scratch(1));wait(||matches!(status(&f,request),TransferStatus::Prepared {..}));}
    submit(&f,3,scratch(4));wait(||matches!(status(&f,3),TransferStatus::WaitingCapacity));
    f.scheduler.submit_allocation_request(f.owner,1,vec![(2,scratch(3))],f.refs.clone()).unwrap();
    wait(||f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::WaitingCapacity)));
    f.scheduler.submit_allocation_request(f.owner,2,vec![(2,scratch(1))],f.refs.clone()).unwrap();
    wait(||f.scheduler.poll_request(f.owner,2).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::Prepared {..})));
    assert_eq!(f.refs.private_reserved_pages(),3,"a satisfiable second holder delta must succeed");
    f.scheduler.submit_allocation_request(f.owner,2,vec![(3,scratch(2))],f.refs.clone()).unwrap();
    wait(||f.scheduler.poll_request(f.owner,2).unwrap().iter().any(|r|r.operation==3 && matches!(r.status,TransferStatus::WaitingCapacity)));
    assert_eq!(f.refs.private_reserved_pages(),3,"blocked competing growth waits without charging a delta");
    f.scheduler.cancel_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();
    wait(||f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::Prepared {..})));
    // The newcomer may transiently charge its tentative four-page request
    // before the full physical pool rejects it. Observe rollback at its real
    // capacity-wait boundary, not an arbitrary cross-worker counter instant.
    wait(||matches!(status(&f,3),TransferStatus::WaitingCapacity) && f.refs.private_reserved_pages()==4);
    assert!(matches!(status(&f,3),TransferStatus::WaitingCapacity|TransferStatus::Queued|TransferStatus::Running));
    f.release();wait(||matches!(status(&f,3),TransferStatus::Prepared {..}));
    f.scheduler.release_request(f.owner,3).unwrap();f.refs.release_request(f.owner,3).unwrap();assert_eq!(f.refs.private_reserved_pages(),0);
}

#[test]
fn competing_holders_resume_when_an_independent_owner_releases_capacity() {
    let f=Fixture::new(false,false,32);
    let scratch=||AllocationPlan {target:f.target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()};
    for request in [1,2] {submit(&f,request,scratch());wait(||matches!(status(&f,request),TransferStatus::Prepared {..}));}
    let external=f.backend.local.allocate_replicas(&f.target.location,8,2).unwrap();
    for request in [1,2] {
        f.scheduler.submit_allocation_request(f.owner,request,vec![(2,scratch())],f.refs.clone()).unwrap();
        wait(||f.scheduler.poll_request(f.owner,request).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::WaitingCapacity)));
    }
    assert_eq!(f.refs.private_reserved_pages(),2,"waiting must not retain partial reservations");
    f.backend.local.free_replicas(&external[..1]).unwrap();
    wait(||f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::Prepared {..})));
    f.release();
    wait(||f.scheduler.poll_request(f.owner,2).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::Prepared {..})));
    f.scheduler.release_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();
    f.backend.local.free_replicas(&external[1..]).unwrap();
    assert_eq!(f.refs.private_reserved_pages(),0);
}

#[test]
fn read_holder_on_free_pool_does_not_turn_other_pool_shortage_into_growth_cycle() {
    use crate::global_param::allocation_group::{AllocationBranch,AllocationGroup};
    let f=Fixture::new(false,false,32);
    let blocked=f.backend.local.allocate_replicas(&f.target.location,8,4).unwrap();
    for request in [1,2] {
        let scope=f.scheduler.request_scopes(&[(f.owner,request)]).unwrap().remove(0);
        f.refs.acquire_batch(&scope,&[(page(request),f.source.clone())]).unwrap();
        let group=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:[f.source.clone(),f.target.clone()].into_iter().enumerate()
            .map(|(branch,target)|AllocationBranch {branch:branch as u64,plan:AllocationPlan {target,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}}).collect()};
        f.scheduler.submit_allocation_groups(f.owner,request,vec![(1,group)],f.refs.clone()).unwrap();
        if request==1 {wait(|| {let current=status(&f,1);assert!(!matches!(current,TransferStatus::Failed {..}),"{current:?}");matches!(current,TransferStatus::WaitingCapacity)});}
    }
    assert!(matches!(status(&f,2),TransferStatus::Queued),"pins in a free pool are not a cycle on a different blocked pool");
    f.backend.local.free_replicas(&blocked[..2]).unwrap();
    let deadline=Instant::now()+Duration::from_secs(3);
    while ![1,2].into_iter().all(|request|matches!(status(&f,request),TransferStatus::PreparedGroup {..})) {
        assert!(Instant::now()<deadline,"requests={:?}/{:?}, source={:?}, target={:?}",status(&f,1),status(&f,2),f.backend.local.pool_usage(&f.source.location),f.backend.local.pool_usage(&f.target.location));
        std::thread::yield_now();
    }
    assert_eq!(f.refs.private_reserved_pages(),4);
    for request in [1,2] {f.scheduler.release_request(f.owner,request).unwrap();f.refs.release_request(f.owner,request).unwrap();}
    f.backend.local.free_replicas(&blocked[2..]).unwrap();assert_eq!(f.refs.private_reserved_pages(),0);
}

#[test]
fn disjoint_matched_readers_wait_without_partial_reservations_and_cancel_recovers() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new(false,false,32);
    for id in [3,4] {drop(f.store.initialize(&page(id),&f.source,&[id as u8;8]).await.unwrap());}
    for (request,ids) in [(1,vec![1,2]),(2,vec![3,4])] {
        let scope=f.scheduler.request_scopes(&[(f.owner,request)]).unwrap().remove(0);
        f.refs.acquire_batch(&scope,&ids.iter().map(|id|(page(*id),f.source.clone())).collect::<Vec<_>>()).unwrap();
    }
    let plan=|ids:Vec<u64>|AllocationPlan {target:f.source.clone(),page_bytes:8,read_pages:ids.into_iter().map(page).collect(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()};
    submit(&f,1,plan(vec![1,2]));wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
    submit(&f,2,plan(vec![3,4]));wait(||matches!(status(&f,2),TransferStatus::WaitingCapacity));
    assert_eq!(f.refs.private_reserved_pages(),0,"neither failed atomic attempt may hold a partial write reservation");
    f.scheduler.cancel_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();f.store.evict(&page(3),&f.source).await.unwrap();
    wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));f.release();assert_eq!(f.refs.private_reserved_pages(),0);
}) }

#[test]
fn canonical_shared_prefix_counts_one_physical_copy_while_private_deltas_remain_per_request() {
    let f=Fixture::new(false,false,32);
    let demand=AllocationPlan {target:f.source.clone(),page_bytes:8,read_pages:vec![page(1),page(2)].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()};
    for request in [1,2] {submit(&f,request,demand.clone());wait(||matches!(status(&f,request),TransferStatus::Prepared {..}));}
    assert_eq!(f.backend.local.pool_usage(&f.source.location).unwrap().available,0,"two immutable + two private pages exactly fill four slots");
    assert_eq!(f.refs.private_reserved_pages(),2);
    submit(&f,3,demand);wait(||matches!(status(&f,3),TransferStatus::WaitingCapacity));
    f.release();wait(||matches!(status(&f,3),TransferStatus::Prepared {..}));assert_eq!(f.refs.private_reserved_pages(),2);
    for request in [2,3] {let scope=f.scheduler.request_scopes(&[(f.owner,request)]).unwrap().remove(0);
        let allocation=f.refs.borrow_allocation(&scope,1).unwrap();assert_eq!(allocation.read_leases().unwrap()[0].read().unwrap(),vec![1;8]);
        drop(allocation);f.scheduler.release_request(f.owner,request).unwrap();f.refs.release_request(f.owner,request).unwrap();}
    assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.backend.local.pool_usage(&f.source.location).unwrap().available,2);
}

#[test]
fn shared_prefix_128_requests_release_concurrently_without_recycling_live_readers() { omni_native_runtime::task::block_on(async {
    let transport=Arc::new(LocalTransport::default());let replica=key("shared-128",false);
    transport.register_location(replica.location.clone(),2,8).unwrap();
    let store=Arc::new(ReplicaStore::new(transport.clone()));for id in [1,2] {drop(store.initialize(&page(id),&replica,&[id as u8;8]).await.unwrap());}
    let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {
        workers:2,capacity:16,reserved_demand:1,max_records:512,max_active_bytes:1024,aging_ms:100}).unwrap();
    let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,256,256,store.clone()).unwrap());
    let owner=scheduler.open_owner().unwrap();
    scheduler.bind_owner_resources(owner,|closed| {
        refs.bind_owner(owner,closed)?;Ok(Arc::new(OwnerGuard {refs:refs.clone(),owner}))
    }).unwrap();
    let scopes=scheduler.request_scopes(&(1..=128).map(|request|(owner,request)).collect::<Vec<_>>()).unwrap();
    let barrier=std::sync::Barrier::new(128);
    let readers=std::thread::scope(|threads| {
        let jobs:Vec<_>=scopes.iter().map(|scope| {let refs=&refs;let replica=&replica;let barrier=&barrier;
            threads.spawn(move || {barrier.wait();refs.acquire_batch(scope,&[(page(1),replica.clone()),(page(2),replica.clone())]).unwrap()})
        }).collect();
        jobs.into_iter().map(|job|job.join().unwrap()).collect::<Vec<_>>()
    });
    assert_eq!(refs.held_references(),256);
    assert_eq!(transport.pool_usage(&replica.location).unwrap().available,0);
    for id in [1,2] {assert_eq!(store.snapshot(&page(id)).unwrap()[0].readers,128);}
    std::thread::scope(|threads| {for scope in &scopes {
        let scheduler=&scheduler;let refs=&refs;let barrier=&barrier;
        threads.spawn(move || {
            barrier.wait();
            if scope.request()%2==0 {scheduler.cancel_request(owner,scope.request()).unwrap();}
            scheduler.release_request(owner,scope.request()).unwrap();refs.release_request(owner,scope.request()).unwrap();
            // Canonical cleanup is idempotent, including out-of-order releases.
            refs.release_request(owner,scope.request()).unwrap();
        });
    }});
    assert_eq!(refs.held_references(),256,"external readers still own real pins after scope release");
    for id in [1,2] {assert!(store.evict(&page(id),&replica).await.is_err());}
    drop(readers);
    assert_eq!(refs.held_references(),0);
    for id in [1,2] {assert_eq!(store.snapshot(&page(id)).unwrap()[0].readers,0);store.evict(&page(id),&replica).await.unwrap();}
    assert_eq!(refs.private_reserved_pages(),0);assert_eq!(refs.private_quarantined_pages(),0);
    let all=transport.allocate_replicas(&replica.location,8,2).unwrap();transport.free_replicas(&all).unwrap();
    scheduler.close_owner(owner).unwrap();
}) }

#[test]
fn scheduled_private_replay_borrow_and_cancel_retain_live_native_consumer() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new(false,true,8);
    std::thread::scope(|threads| {
        let calls:Vec<_>=(0..8).map(|_|threads.spawn(||submit(&f,1,f.plan()))).collect();
        for call in calls {call.join().unwrap();}
    });
    wait(||matches!(status(&f,1),TransferStatus::Prepared {pages:4,page_bytes:8,..}));
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);assert_eq!(f.backend.copy.load(Ordering::Acquire),1);
    let consumer=f.refs.borrow_allocation(&f.scope,1).unwrap();
    assert_eq!(f.backend.read_replica(&consumer.allocations().unwrap()[0]).unwrap(),vec![1;8]);
    // Receipt replay does not reacquire vanished immutable COW sources.
    f.store.evict(&page(1),&f.source).await.unwrap();submit(&f,1,f.plan());
    f.cancel();assert!(f.refs.borrow_allocation(&f.scope,1).is_err());assert!(consumer.allocations().is_err());
    assert_eq!(f.refs.private_reserved_pages(),4);
    assert!(f.backend.local.allocate_replicas(&f.target.location,8,1).is_err());
    drop(consumer);assert_eq!(f.refs.private_reserved_pages(),0);f.release();
}) }

#[test]
fn scheduled_private_cancel_release_and_owner_loss_fence_inflight_copy() { omni_native_runtime::task::block_on(async {
    for mode in ["cancel","release","owner"] {
        let f=Fixture::new(false,true,8);f.backend.block.store(true,Ordering::Release);
        submit(&f,1,f.plan());f.entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(f.refs.private_reserved_pages(),4);
        match mode {"cancel"=>f.cancel(),"release"=>f.release(),_=>f.scheduler.close_owner(f.owner).unwrap()}
        assert!(f.refs.borrow_allocation(&f.scope,1).is_err());
        assert_eq!(f.refs.private_reserved_pages(),4);assert!(f.store.evict(&page(1),&f.source).await.is_err());
        f.resume.send(()).unwrap();wait(||!f.scheduler.active());wait(||f.refs.private_reserved_pages()==0);
        if mode=="cancel" {assert!(matches!(status(&f,1),TransferStatus::Cancelled));f.release();}
        f.assert_free();
    }
}) }

#[test]
fn scheduled_private_capacity_wait_releases_pins_and_has_no_retry_on_poll() {
    let f=Fixture::new(false,true,8);
    let occupied=f.backend.local.allocate_replicas(&f.target.location,8,1).unwrap();
    submit(&f,1,f.plan());wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
    assert_eq!(f.refs.private_reserved_pages(),0);
    for id in [1,2] {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,0);}
    for _ in 0..100 {assert!(matches!(status(&f,1),TransferStatus::WaitingCapacity));}
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);
    f.backend.local.free_replicas(&occupied).unwrap();
    wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),2);assert_eq!(f.backend.copy.load(Ordering::Acquire),1);
    f.release();f.assert_free();
}

#[test]
fn scheduled_private_permanent_pool_oversize_fails_without_waiting_or_charge() {
    let f=Fixture::new(false,true,8);let mut plan=f.plan();plan.cow_sources.clear();plan.scratch_pages=5;
    // 40 bytes fits the active budget, but the pool has only four slots.
    assert!(matches!(f.scheduler.submit_allocation_request(f.owner,1,vec![(1,plan)],f.refs.clone()),Err(DataFlowError::Exhausted(_))));
    assert!(!f.scheduler.active());assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);
    f.release();f.assert_free();
}

#[test]
fn scheduled_private_unknown_or_unwind_retains_evidence_but_worker_keeps_running() {
    for outcome in [2,3] {
        let f=Fixture::new(false,true,8);f.backend.outcome.store(outcome,Ordering::Release);
        submit(&f,1,f.plan());
        wait(||matches!(status(&f,1),TransferStatus::Failed {quarantined:true,..}));
        assert_eq!(f.scheduler.quarantined_bytes(),32);assert_eq!(f.refs.private_quarantined_pages(),4);
        f.cancel();assert!(!f.scheduler.release_request(f.owner,1).unwrap());
        for id in [1,2] {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,1);}
        // Same single worker can serve another pool with the remaining budget.
        submit(&f,2,AllocationPlan {target:f.source.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()});
        wait(||matches!(status(&f,2),TransferStatus::Prepared {..}));
        assert!(f.scheduler.release_request(f.owner,2).unwrap());f.refs.release_request(f.owner,2).unwrap();
        assert_eq!(f.refs.private_reserved_pages(),4);assert_eq!(f.scheduler.quarantined_bytes(),32);
    }
}
