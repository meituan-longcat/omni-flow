use super::*;

fn operations(ids: &[u64]) -> Vec<(u64, TransferPlan)> {
    ids.iter().map(|id| (*id, plan(*id, TransferKind::Demand))).collect()
}
pub(super) fn completed(scheduler: &PhysicalTransfers, owner: OwnerToken, request: u64) -> Vec<OperationReport> {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let reports = scheduler.poll_request(owner, request).unwrap();
        if reports.iter().all(|r| matches!(r.status, TransferStatus::Complete {..} | TransferStatus::Cancelled
            | TransferStatus::Failed {..} | TransferStatus::Expired)) { return reports; }
        assert!(Instant::now() < deadline); thread::sleep(Duration::from_millis(1));
    }
}
pub(super) fn released(scheduler: &PhysicalTransfers, owner: OwnerToken, request: u64) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while scheduler.poll_request(owner, request).is_ok() {
        assert!(Instant::now() < deadline); thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn concurrent_replays_share_jobs_and_changed_batches_admit_nothing() {
    let (backend, store, scheduler) = fixture(1, 24); let scheduler = Arc::new(scheduler);
    *backend.blocked.lock() = true;
    let owner = scheduler.open_owner().unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let workers: Vec<_> = (0..8).map(|_| {
        let scheduler = scheduler.clone(); let barrier = barrier.clone();
        thread::spawn(move || { barrier.wait(); scheduler.submit_request(owner, 1, operations(&[1,2])).unwrap() })
    }).collect();
    for worker in workers { assert_eq!(worker.join().unwrap().len(), 2); }
    backend.wait_entered(2);
    let mut changed = plan(1, TransferKind::Demand); changed.target = key("c");
    assert!(scheduler.submit_request(owner, 1, vec![(3, plan(3, TransferKind::Demand)), (1, changed)]).is_err());
    assert_eq!(scheduler.poll_request(owner, 1).unwrap().len(), 2);
    let guessed = TransferToken { epoch: 3, id: 1 };
    assert!(scheduler.status(guessed).is_err()); assert!(scheduler.cancel(guessed).is_err());
    assert!(scheduler.forget(guessed).is_err());
    backend.release(); assert!(completed(&scheduler, owner, 1).iter().all(|r| matches!(r.status, TransferStatus::Complete {..})));
    for id in [1,2] { omni_native_runtime::task::block_on(store.evict(&page(id), &key("a"))).unwrap(); }
    // Replay must work without the old source, not re-run source inspection.
    assert!(scheduler.submit_request(owner, 1, operations(&[1,2])).unwrap().iter().all(|r| matches!(r.status, TransferStatus::Complete {..})));
    assert_eq!(*backend.batches.lock(), vec![2]);
    assert!(scheduler.release_request(owner, 1).unwrap());
    assert!(scheduler.submit_request(owner, 1, operations(&[1])).is_err());
}

#[test]
fn overlapping_concurrent_appends_only_admit_each_operation_once() {
    let (backend, _, scheduler) = fixture(1, 24); let scheduler = Arc::new(scheduler);
    *backend.blocked.lock() = true; let owner = scheduler.open_owner().unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let workers: Vec<_> = [[1,2],[2,3]].into_iter().map(|ids| {
        let scheduler = scheduler.clone(); let barrier = barrier.clone();
        thread::spawn(move || { barrier.wait(); scheduler.submit_request(owner, 1, operations(&ids)).unwrap() })
    }).collect();
    for worker in workers { assert_eq!(worker.join().unwrap().len(), 2); }
    assert_eq!(scheduler.poll_request(owner, 1).unwrap().len(), 3);
    backend.release(); assert_eq!(completed(&scheduler, owner, 1).len(), 3);
    assert_eq!(backend.batches.lock().iter().sum::<usize>(), 3);
    assert!(scheduler.release_request(owner, 1).unwrap());
}

#[test]
fn cancel_before_submit_and_cancelled_append_are_fenced_per_owner() {
    let (backend, _, scheduler) = fixture(1, 24);
    let first = scheduler.open_owner().unwrap(); let other = scheduler.open_owner().unwrap();
    scheduler.cancel_request(first, 1).unwrap();
    assert!(scheduler.submit_request(first, 1, operations(&[1])).is_err());
    assert!(scheduler.poll_request(first, 1).unwrap().is_empty());
    scheduler.submit_request(other, 1, operations(&[1])).unwrap(); completed(&scheduler, other, 1);
    scheduler.cancel_request(other, 1).unwrap();
    assert!(scheduler.submit_request(other, 1, operations(&[1])).is_ok());
    assert!(scheduler.submit_request(other, 1, operations(&[2])).is_err());
    assert_eq!(scheduler.poll_request(other, 1).unwrap().len(), 1);
    assert!(scheduler.release_request(first, 1).unwrap());
    assert!(scheduler.release_request(first, 1).unwrap());
    assert!(scheduler.poll_request(OwnerToken {epoch:4, ..other}, 1).is_err());
    assert_eq!(*backend.batches.lock(), vec![1]);
}

#[test]
fn release_drains_without_another_client_call_and_preserves_other_requests() {
    let (backend, store, scheduler) = fixture(1, 8);
    *backend.blocked.lock() = true;
    let owner = scheduler.open_owner().unwrap();
    scheduler.submit_request(owner, 1, operations(&[1,2])).unwrap(); backend.wait_entered(1);
    scheduler.submit_request(owner, 2, operations(&[3])).unwrap();
    assert!(!scheduler.release_request(owner, 1).unwrap());
    assert!(omni_native_runtime::task::block_on(store.evict(&page(1), &key("a"))).is_err());
    omni_native_runtime::task::block_on(store.evict(&page(2), &key("a"))).unwrap(); // queued work owns no IO
    assert!(scheduler.submit_request(owner, 1, operations(&[4])).is_err());
    backend.release(); released(&scheduler, owner, 1);
    assert!(completed(&scheduler, owner, 2).iter().all(|r| matches!(r.status, TransferStatus::Complete {..})));
    omni_native_runtime::task::block_on(store.evict(&page(1), &key("a"))).unwrap();
    assert!(store.acquire(&page(1), &key("b")).is_err());
    assert_eq!(*backend.batches.lock(), vec![1,1]);
}

#[test]
fn owner_close_drains_only_its_jobs_and_cannot_reopen_the_identity() {
    let (backend, _, scheduler) = fixture(1, 8); *backend.blocked.lock() = true;
    let owner = scheduler.open_owner().unwrap(); let other = scheduler.open_owner().unwrap();
    scheduler.submit_request(owner, 1, operations(&[1])).unwrap(); backend.wait_entered(1);
    scheduler.submit_request(owner, 2, operations(&[2])).unwrap();
    scheduler.submit_request(other, 1, operations(&[3])).unwrap();
    scheduler.close_owner(owner).unwrap(); scheduler.close_owner(owner).unwrap();
    assert!(scheduler.submit_request(owner, 3, operations(&[4])).is_err());
    backend.release(); released(&scheduler, owner, 1);
    assert!(completed(&scheduler, other, 1).iter().all(|r| matches!(r.status, TransferStatus::Complete {..})));
    scheduler.close_owner(owner).unwrap();
    assert_ne!(scheduler.open_owner().unwrap(), owner);
    assert_eq!(*backend.batches.lock(), vec![1,1]);
}

#[test]
fn owner_close_reclaims_queued_admission_while_all_io_workers_are_blocked() {
    let (backend, store, scheduler) = fixture(1, 8); *backend.blocked.lock() = true;
    let owner = scheduler.open_owner().unwrap(); let other = scheduler.open_owner().unwrap();
    scheduler.submit_request(owner, 1, operations(&[1])).unwrap(); backend.wait_entered(1);
    scheduler.submit_request(owner, 2, operations(&[2])).unwrap();
    scheduler.submit_request(other, 1, operations(&[3])).unwrap();
    scheduler.close_owner(owner).unwrap();
    released(&scheduler, owner, 2); // must not wait for the blocked IO worker
    assert!(matches!(scheduler.poll_request(owner, 1).unwrap()[0].status, TransferStatus::CancelRequested));
    assert!(omni_native_runtime::task::block_on(store.evict(&page(1), &key("a"))).is_err());
    // Both queue capacity and the old queued target's ownership were released.
    scheduler.submit_request(other, 2, operations(&[2])).unwrap();
    assert_eq!(backend.entered.load(Ordering::SeqCst), 1);
    backend.release(); released(&scheduler, owner, 1);
    for request in [1, 2] { assert!(completed(&scheduler, other, request).iter().all(|r| matches!(r.status, TransferStatus::Complete {..}))); }
    assert!(store.acquire(&page(1), &key("b")).is_err());
}

#[test]
fn unknown_work_is_not_reaped_by_release_or_close() {
    let (backend, store, scheduler) = fixture(1, 16);
    let owner = scheduler.open_owner().unwrap(); backend.mode.store(2, Ordering::SeqCst);
    scheduler.submit_request(owner, 1, operations(&[1])).unwrap();
    assert!(matches!(completed(&scheduler, owner, 1)[0].status, TransferStatus::Failed {quarantined:true,..}));
    assert!(!scheduler.release_request(owner, 1).unwrap()); scheduler.close_owner(owner).unwrap();
    for _ in 0..10 {
        assert!(matches!(scheduler.poll_request(owner, 1).unwrap()[0].status, TransferStatus::Failed {quarantined:true,..}));
    }
    assert!(omni_native_runtime::task::block_on(store.evict(&page(1), &key("a"))).is_err()); assert_eq!(scheduler.quarantined_bytes(), 8);
    backend.mode.store(0, Ordering::SeqCst); let other = scheduler.open_owner().unwrap();
    scheduler.submit_request(other, 1, operations(&[2])).unwrap();
    assert!(matches!(completed(&scheduler, other, 1)[0].status, TransferStatus::Complete {..}));
    assert_eq!(*backend.batches.lock(), vec![1,1]);
}

#[test]
fn release_compacts_contiguous_ids_but_does_not_skip_unseen_requests() {
    let (_, _, scheduler) = fixture(1, 8); let owner = scheduler.open_owner().unwrap();
    assert!(scheduler.release_request(owner, 2).unwrap());
    assert!(scheduler.submit_request(owner, 2, operations(&[1])).is_err());
    scheduler.submit_request(owner, 1, operations(&[1])).unwrap(); completed(&scheduler, owner, 1);
    assert!(scheduler.release_request(owner, 1).unwrap());
    // More than max_records requests on one long-lived owner need no Retire RPC.
    for request in 3..=24 {
        scheduler.submit_request(owner, request, operations(&[1])).unwrap(); completed(&scheduler, owner, request);
        assert!(scheduler.release_request(owner, request).unwrap());
    }
    assert!(scheduler.submit_request(owner, 1, operations(&[1])).is_err());
    scheduler.close_owner(owner).unwrap();
    for _ in 0..24 { let owner = scheduler.open_owner().unwrap(); scheduler.close_owner(owner).unwrap(); }
}

#[test]
fn full_request_index_keeps_cancellation_and_release_available() {
    let (_, _, scheduler) = fixture(1, 8); let owner = scheduler.open_owner().unwrap();
    for request in 1..=8 { scheduler.cancel_request(owner, request).unwrap(); }
    assert!(scheduler.cancel_request(owner, 9).is_err());
    assert!(scheduler.submit_request(owner, 9, operations(&[1])).is_err());
    scheduler.cancel_request(owner, 8).unwrap();
    scheduler.release_request(owner, 1).unwrap(); scheduler.cancel_request(owner, 9).unwrap();
    scheduler.close_owner(owner).unwrap();
    released(&scheduler, owner, 9); // close accepts intent; bounded drain is asynchronous
    let next = scheduler.open_owner().unwrap(); scheduler.submit_request(next, 1, operations(&[1])).unwrap();
    assert!(matches!(completed(&scheduler, next, 1)[0].status, TransferStatus::Complete {..}));
}
