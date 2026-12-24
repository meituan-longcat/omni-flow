use omni_flow_data_flow_v2::tmp_param::{TmpLimits, TmpOutput, TmpParams, OwnerId};
use std::sync::{Arc, Barrier};
fn pool(capacity: usize) -> TmpParams {
    TmpParams::new(7, TmpLimits {capacity_bytes: capacity, max_owners: 32, max_outputs_per_owner: 8, max_output_bytes: capacity, max_cache_entries: 0}).unwrap()
}
fn output(name: &str, bytes: &[u8]) -> TmpOutput { TmpOutput {name: name.into(), bytes: bytes.into()} }
#[test]
fn batch_duplicate_conflict_and_budget_fail_without_partial_publication() {
    let p = pool(4); let a = p.open().unwrap();
    assert!(p.publish_batch(a, vec![output("x", &[1]), output("x", &[2])]).is_err());
    assert_eq!(p.used_bytes(), 0);
    assert!(p.publish_batch(a, vec![output("x", &[1,2,3]), output("y", &[4,5])]).is_err());
    assert_eq!(p.used_bytes(), 0); assert!(p.acquire(a, "x").is_err());
    p.publish_batch(a, vec![output("x", &[1])]).unwrap();
    assert!(p.publish_batch(a, vec![output("y", &[2]), output("x", &[3])]).is_err());
    assert!(p.acquire(a, "y").is_err()); assert_eq!(p.used_bytes(), 1);
}
#[test]
fn handoff_moves_same_allocation_and_checks_entire_selection() {
    let p = pool(8); let a = p.open().unwrap(); let b = p.open().unwrap();
    let lease = p.publish_batch(a, vec![output("x", &[1,2])]).unwrap().pop().unwrap();
    assert!(p.handoff(a, b, &["x".into(), "missing".into()]).is_err());
    assert!(p.acquire(a, "x").is_ok()); assert!(p.acquire(b, "x").is_err());
    p.handoff(a, b, &["x".into()]).unwrap();
    assert!(p.acquire(a, "x").is_err());
    assert!(Arc::ptr_eq(&lease, &p.acquire(b, "x").unwrap()));
    assert!(p.handoff(a, b, &["x".into()]).is_err());
    p.close(a).unwrap(); p.close(b).unwrap(); assert_eq!(p.used_bytes(), 2);
    drop(lease); assert_eq!(p.used_bytes(), 0);
}
#[test]
fn close_never_allows_late_publish_or_reused_owner() {
    let p = pool(8); let a = p.open().unwrap(); p.close(a).unwrap();
    let b = p.open().unwrap(); assert_ne!(a, b);
    assert!(p.publish_batch(a, vec![output("late", &[1])]).is_err());
    assert!(p.close(a).is_err());
    assert!(p.publish_batch(OwnerId {epoch: 8, id: b.id}, vec![output("bad", &[1])]).is_err());
    assert_eq!(p.used_bytes(), 0);
}
#[test]
fn opposite_handoffs_use_one_lock_order() {
    let p = Arc::new(pool(8)); let a = p.open().unwrap(); let b = p.open().unwrap();
    p.publish_batch(a, vec![output("a", &[1])]).unwrap();
    p.publish_batch(b, vec![output("b", &[2])]).unwrap();
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|s| {
        for (source, target, name) in [(a,b,"a"), (b,a,"b")] {
            let p = p.clone(); let barrier = barrier.clone();
            s.spawn(move || {barrier.wait(); p.handoff(source, target, &[name.into()]).unwrap();});
        }
    });
    assert_eq!(p.acquire(a,"b").unwrap().bytes(), &[2]);
    assert_eq!(p.acquire(b,"a").unwrap().bytes(), &[1]);
}
#[test]
fn concurrent_budget_admission_never_oversubscribes() {
    let p = Arc::new(pool(8)); let barrier = Arc::new(Barrier::new(16));
    std::thread::scope(|s| {
        let jobs: Vec<_> = (0..16).map(|_| {
            let p = p.clone(); let barrier = barrier.clone();
            s.spawn(move || {let owner = p.open().unwrap(); barrier.wait();
                p.publish_batch(owner, vec![output("x", &[1])]).is_ok()})
        }).collect();
        assert_eq!(jobs.into_iter().map(|j| usize::from(j.join().unwrap())).sum::<usize>(), 8);
    });
    assert_eq!(p.used_bytes(), 8);
}
#[test]
fn cancellation_racing_handoff_does_not_leak_or_resurrect() {
    for _ in 0..100 {
        let p = pool(8); let a = p.open().unwrap(); let b = p.open().unwrap();
        p.publish_batch(a, vec![output("x", &[1])]).unwrap();
        let barrier = Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {barrier.wait(); p.close(a).unwrap();});
            s.spawn(|| {barrier.wait(); let _ = p.handoff(a,b,&["x".into()]);});
        });
        assert!(p.acquire(a,"x").is_err()); p.close(b).unwrap();
        assert_eq!(p.used_bytes(), 0); assert_eq!(p.active_owners(), 0);
    }
}

#[test]
fn limits_include_empty_outputs_and_handoff_conflicts_are_atomic() {
    let p = TmpParams::new(1, TmpLimits {capacity_bytes: 8, max_owners: 2, max_outputs_per_owner: 2, max_output_bytes: 8, max_cache_entries: 0}).unwrap();
    let a = p.open().unwrap(); let b = p.open().unwrap(); assert!(p.open().is_err());
    p.publish_batch(a, vec![output("x", &[]), output("y", &[1])]).unwrap();
    assert!(p.publish_batch(a, vec![output("z", &[])]).is_err());
    p.publish_batch(b, vec![output("y", &[2])]).unwrap();
    assert!(p.handoff(a,b,&["y".into()]).is_err());
    assert!(p.handoff(a,b,&["x".into(),"y".into()]).is_err());
    assert_eq!(p.acquire(a,"y").unwrap().bytes(), &[1]);
    assert_eq!(p.acquire(b,"y").unwrap().bytes(), &[2]);
    assert!(p.acquire(a,"x").is_ok());
    p.close(a).unwrap(); assert!(p.open().is_ok());
}
#[test]
fn close_racing_publication_reclaims_the_complete_batch() {
    for _ in 0..100 {
        let p = pool(8); let owner = p.open().unwrap(); let barrier = Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {barrier.wait(); p.close(owner).unwrap();});
            s.spawn(|| {barrier.wait(); let _ = p.publish_batch(owner, vec![output("x", &[1]),output("y", &[2])]);});
        });
        assert_eq!(p.used_bytes(), 0); assert_eq!(p.active_owners(), 0);
        assert!(p.acquire(owner,"x").is_err()); assert!(p.acquire(owner,"y").is_err());
    }
}
