//! Real scheduler/Host storage; gates make ordering independent of test timing.
use super::*;
use super::requests::{completed, released};

#[test]
fn demand_dependency_promotes_its_background_copy_ahead_of_unrelated_preload() {
    let (backend,store,original)=fixture(1,64);drop(original);
    let scheduler=PhysicalTransfers::new(3,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:16,max_active_bytes:64,aging_ms:1000}).unwrap();
    *backend.blocked.lock()=true;
    let running=scheduler.submit(plan(1,TransferKind::Demand)).unwrap();backend.wait_entered(1);
    let older=scheduler.submit(plan(2,TransferKind::Preload)).unwrap();
    let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(3,TransferKind::Offload))]).unwrap();
    scheduler.submit_request_after(owner,1,vec![(2,plan(4,TransferKind::Demand),vec![1])]).unwrap();
    let dependency_slot=store.acquire(&page(3),&key("a")).unwrap().allocation().slot;
    backend.release();done(&scheduler,running);done(&scheduler,older);
    assert!(completed(&scheduler,owner,1).iter().all(|r|matches!(r.status,TransferStatus::Complete {..})));
    assert_eq!(backend.order.lock()[1],dependency_slot,"demand must donate priority to its actual prerequisite");
    scheduler.release_request(owner,1).unwrap();
}

fn wait_for(s:&PhysicalTransfers,owner:OwnerToken,request:u64,operation:u64,
    predicate:impl Fn(&TransferStatus)->bool) {
    let deadline=Instant::now()+Duration::from_secs(3);
    loop {
        let reports=s.poll_request(owner,request).unwrap();
        if reports.iter().any(|r|r.operation==operation && predicate(&r.status)) {return;}
        assert!(Instant::now()<deadline,"operation {operation} did not reach expected state");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn waiting_predecessor_consumes_no_worker_and_other_requests_progress() {
    let (backend,store,s)=fixture(1,24);
    let held=backend.cpu.allocate_replicas(&key("b").location,8,16).unwrap();
    let owner=s.open_owner().unwrap();
    s.submit_request(owner,1,vec![(10,plan(1,TransferKind::Demand))]).unwrap();
    wait_for(&s,owner,1,10,|v|matches!(v,TransferStatus::WaitingCapacity));
    let mut child=plan(2,TransferKind::Demand);child.target=key("c");
    s.submit_request_after(owner,1,vec![(20,child,vec![10])]).unwrap();
    let mut independent=plan(3,TransferKind::Demand);independent.target=key("c");
    s.submit_request(owner,2,vec![(10,independent)]).unwrap();
    assert!(matches!(completed(&s,owner,2)[0].status,TransferStatus::Complete {..}));
    assert!(matches!(s.poll_request(owner,1).unwrap()[1].status,TransferStatus::WaitingDependencies));
    assert!(store.acquire(&page(2),&key("c")).is_err());
    assert_eq!(backend.entered.load(Ordering::SeqCst),1);
    backend.cpu.free_replicas(&held).unwrap();
    assert!(completed(&s,owner,1).iter().all(|r|matches!(r.status,TransferStatus::Complete {..})));
    assert_eq!(store.acquire(&page(2),&key("c")).unwrap().read().unwrap(),vec![2;8]);
    assert!(s.release_request(owner,1).unwrap());assert!(s.release_request(owner,2).unwrap());
}

#[test]
fn failed_or_unknown_predecessor_rejects_descendants_without_copying_them() {
    for mode in [1,2] {
        let (backend,store,s)=fixture(2,24);*backend.blocked.lock()=true;
        backend.mode.store(mode,Ordering::SeqCst);
        let owner=s.open_owner().unwrap();
        s.submit_request(owner,1,vec![(1,plan(1,TransferKind::Demand))]).unwrap();
        backend.wait_entered(1);
        s.submit_request_after(owner,1,vec![(2,plan(2,TransferKind::Demand),vec![1])]).unwrap();
        s.submit_request_after(owner,1,vec![(3,plan(3,TransferKind::Demand),vec![2])]).unwrap();
        backend.release();
        let reports=completed(&s,owner,1);
        assert!(matches!(reports[0].status,TransferStatus::Failed {quarantined,..} if quarantined==(mode==2)));
        assert!(reports[1..].iter().all(|r|matches!(r.status,TransferStatus::Failed {quarantined:false,..})));
        assert_eq!(backend.entered.load(Ordering::SeqCst),1);
        for id in [2,3] {omni_native_runtime::task::block_on(store.evict(&page(id),&key("a"))).unwrap();}
        assert_eq!(s.quarantined_bytes(),if mode==2 {8} else {0});
        assert_eq!(s.release_request(owner,1).unwrap(),mode==1);
    }
}

#[test]
fn dependency_identity_is_request_scoped_and_replay_cannot_change_it() {
    let (_,store,s)=fixture(1,24);let owner=s.open_owner().unwrap();
    s.submit_request(owner,1,vec![(1,plan(1,TransferKind::Demand))]).unwrap();completed(&s,owner,1);
    for deps in [vec![99],vec![2],vec![1,1]] {
        assert!(s.submit_request_after(owner,1,vec![(2,plan(2,TransferKind::Demand),deps)]).is_err());
        assert_eq!(s.poll_request(owner,1).unwrap().len(),1);
    }
    assert!(s.submit_request_after(owner,2,vec![(2,plan(2,TransferKind::Demand),vec![1])]).is_err());
    let other=s.open_owner().unwrap();
    assert!(s.submit_request_after(other,1,vec![(2,plan(2,TransferKind::Demand),vec![1])]).is_err());
    s.submit_request_after(owner,1,vec![(2,plan(2,TransferKind::Demand),vec![1])]).unwrap();completed(&s,owner,1);
    omni_native_runtime::task::block_on(store.evict(&page(2),&key("a"))).unwrap();
    assert!(matches!(s.submit_request_after(owner,1,vec![(2,plan(2,TransferKind::Demand),vec![1])]).unwrap()[0].status,TransferStatus::Complete {..}));
    assert!(s.submit_request_after(owner,1,vec![(2,plan(2,TransferKind::Demand),vec![])]).is_err());
    assert!(s.release_request(owner,1).unwrap());
}

#[test]
fn invalid_dependency_batch_admits_no_valid_subset() {
    let (_,_,s)=fixture(1,24);let owner=s.open_owner().unwrap();
    s.submit_request(owner,1,vec![(1,plan(1,TransferKind::Demand))]).unwrap();completed(&s,owner,1);
    assert!(s.submit_request_after(owner,1,vec![
        (2,plan(2,TransferKind::Demand),vec![1]),(3,plan(3,TransferKind::Demand),vec![99]),
    ]).is_err());
    assert_eq!(s.poll_request(owner,1).unwrap().len(),1);
    assert!(s.release_request(owner,1).unwrap());
}

#[test]
fn fan_in_waits_for_every_predecessor_not_only_the_first_receipt() {
    let (backend,_,s)=fixture(1,24);let owner=s.open_owner().unwrap();
    s.submit_request(owner,1,vec![(1,plan(1,TransferKind::Demand))]).unwrap();completed(&s,owner,1);
    *backend.blocked.lock()=true;
    s.submit_request(owner,1,vec![(2,plan(2,TransferKind::Demand))]).unwrap();backend.wait_entered(2);
    s.submit_request_after(owner,1,vec![(3,plan(3,TransferKind::Demand),vec![1,2])]).unwrap();
    assert!(matches!(s.poll_request(owner,1).unwrap()[2].status,TransferStatus::WaitingDependencies));
    backend.release();
    assert!(completed(&s,owner,1).iter().all(|r|matches!(r.status,TransferStatus::Complete {..})));
    assert_eq!(*backend.batches.lock(),vec![1,1,1]);
    assert!(s.release_request(owner,1).unwrap());
}

#[test]
fn concurrent_dependency_replays_share_one_execution() {
    let (backend,_,s)=fixture(2,24);let s=Arc::new(s);let owner=s.open_owner().unwrap();
    *backend.blocked.lock()=true;
    s.submit_request(owner,1,vec![(1,plan(1,TransferKind::Demand))]).unwrap();backend.wait_entered(1);
    let barrier=std::sync::Barrier::new(8);
    std::thread::scope(|threads| {
        for _ in 0..8 {
            let s=&s;let barrier=&barrier;
            threads.spawn(move || {
                barrier.wait();
                s.submit_request_after(owner,1,vec![(2,plan(2,TransferKind::Demand),vec![1])]).unwrap();
            });
        }
    });
    assert_eq!(s.poll_request(owner,1).unwrap().len(),2);
    backend.release();
    assert!(completed(&s,owner,1).iter().all(|r|matches!(r.status,TransferStatus::Complete {..})));
    assert_eq!(backend.entered.load(Ordering::SeqCst),2);
    assert!(s.release_request(owner,1).unwrap());
}

#[test]
fn cancel_and_owner_loss_drop_waiting_edges_but_drain_actual_io() {
    for disconnect in [false,true] {
        let (backend,store,s)=fixture(2,24);*backend.blocked.lock()=true;
        let owner=s.open_owner().unwrap();
        s.submit_request(owner,1,vec![(1,plan(1,TransferKind::Demand))]).unwrap();backend.wait_entered(1);
        s.submit_request_after(owner,1,vec![(2,plan(2,TransferKind::Demand),vec![1])]).unwrap();
        if disconnect {s.close_owner(owner).unwrap();} else {
            s.cancel_request(owner,1).unwrap();assert!(!s.release_request(owner,1).unwrap());
        }
        omni_native_runtime::task::block_on(store.evict(&page(2),&key("a"))).unwrap();
        assert!(omni_native_runtime::task::block_on(store.evict(&page(1),&key("a"))).is_err());
        backend.release();released(&s,owner,1);
        assert_eq!(backend.entered.load(Ordering::SeqCst),1);
        omni_native_runtime::task::block_on(store.evict(&page(1),&key("a"))).unwrap();
        assert!(store.acquire(&page(2),&key("b")).is_err());
    }
}
