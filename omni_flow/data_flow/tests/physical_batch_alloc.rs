use omni_flow_data_flow_v2::{Transport, global_param::{local_transport::LocalTransport, FileDurability, replicas::*}};
use std::sync::{Arc, Barrier};

fn location(pool: &str, file: bool) -> Location {
    Location { endpoint: "local".into(), epoch: 1, pool: pool.into(), storage: if file {
        StorageMedium::File { volume: "test".into() }
    } else { StorageMedium::Host { numa: None, pinned: false } } }
}
fn fixture(file: bool, slots: usize) -> (tempfile::TempDir, Arc<LocalTransport>, Location) {
    let dir = tempfile::tempdir().unwrap(); let transport = Arc::new(LocalTransport::default());
    let location = location("pages", file);
    if file { transport.register_file_location(location.clone(), &dir.path().join("pages"), slots, 64, FileDurability::SyncData).unwrap(); }
    else { transport.register_location(location.clone(), slots, 64).unwrap(); }
    (dir, transport, location)
}

#[test]
fn host_and_file_batch_capacity_failure_is_atomic() {
    for file in [false, true] {
        let (_dir, t, loc) = fixture(file, 4);
        let first = t.allocate_replicas(&loc, 64, 3).unwrap();
        assert!(t.allocate_replicas(&loc, 64, 2).is_err());
        let last = t.allocate_replica(&loc, 64).unwrap();
        assert!(matches!(t.write_replica(&last, &[19; 64]), Completion::Complete));
        assert_eq!(t.read_replica(&last).unwrap(), vec![19; 64]);
        t.free_replicas(&first).unwrap(); t.free_replica(&last).unwrap();
        assert_eq!(t.allocate_replicas(&loc, 64, 4).unwrap().len(), 4);
    }
}

#[test]
fn host_and_file_independent_requests_use_remaining_capacity() {
    for file in [false, true] {
        let (_dir, t, loc) = fixture(file, 2);
        let results = t.allocate_requests(&loc, 64, &[1, 1, 1]).unwrap();
        assert!(results[0].is_ok()); assert!(results[1].is_ok()); assert!(results[2].is_err());
        let pages: Vec<_> = results.into_iter().filter_map(Result::ok).flatten().collect();
        for page in &pages { assert!(matches!(t.write_replica(page, &[5; 64]), Completion::Complete)); }
        t.free_replicas(&pages).unwrap();
    }
}

#[test]
fn changing_public_projection_cannot_forge_a_live_allocation() {
    for file in [false, true] {
        let (_dir, t, loc) = fixture(file, 2);
        let batch = t.allocate_replicas(&loc, 64, 2).unwrap();
        let mut forged = batch[0].clone(); forged.slot = batch[1].slot;
        assert!(t.read_replica(&forged).is_err()); assert!(t.free_replica(&forged).is_err());
        t.free_replica(&batch[0]).unwrap();
        let current = t.allocate_replica(&loc, 64).unwrap();
        let mut forged = batch[0].clone(); forged.generation = current.generation;
        assert!(t.read_replica(&forged).is_err()); assert!(t.free_replica(&forged).is_err());
        let mut forged = current.clone(); forged.bytes = 1;
        assert!(!matches!(t.write_replica(&forged, &[1]), Completion::Complete));
        t.free_replicas(&[current, batch[1].clone()]).unwrap();
    }
}

#[test]
fn equal_location_in_another_transport_is_not_the_same_arena() {
    let (_dir1, a, loc) = fixture(false, 1); let (_dir2, b, _) = fixture(false, 1);
    let source = a.allocate_replica(&loc, 64).unwrap(); let target = b.allocate_replica(&loc, 64).unwrap();
    assert!(b.read_replica(&source).is_err()); assert!(b.free_replica(&source).is_err());
    assert!(a.read_replica(&target).is_err());
    assert!(matches!(b.write_replica(&target, &[42; 64]), Completion::Complete));
}

#[test]
fn stale_or_duplicate_free_batch_never_releases_its_valid_prefix() {
    for file in [false, true] {
        let (_dir, t, loc) = fixture(file, 3); let batch = t.allocate_replicas(&loc, 64, 3).unwrap();
        t.free_replica(&batch[2]).unwrap();
        assert!(t.free_replicas(&[batch[0].clone(), batch[2].clone()]).is_err());
        assert!(t.free_replicas(&[batch[0].clone(), batch[0].clone()]).is_err());
        assert!(matches!(t.write_replica(&batch[0], &[9; 64]), Completion::Complete));
        t.free_replicas(&batch[..2]).unwrap(); assert!(t.allocate_replicas(&loc, 64, 3).is_ok());
    }
}

#[test]
fn physical_host_and_file_concurrent_batches_have_exactly_one_capacity_decision() {
    for file in [false, true] {
        let (_dir, t, loc) = fixture(file, 16); let barrier = Arc::new(Barrier::new(9));
        let workers: Vec<_> = (0..8).map(|_| {
            let t = t.clone(); let loc = loc.clone(); let b = barrier.clone();
            std::thread::spawn(move || { b.wait(); t.allocate_replicas(&loc, 64, 4) })
        }).collect();
        barrier.wait(); let mut winners = 0; let mut ids = std::collections::BTreeSet::new(); let mut batches = Vec::new();
        for worker in workers {
            if let Ok(batch) = worker.join().unwrap() {
                winners += 1; for a in &batch { assert!(ids.insert(a.slot)); } batches.push(batch);
            }
        }
        assert_eq!(winners, 4); assert_eq!(ids.len(), 16);
        for batch in batches { t.free_replicas(&batch).unwrap(); }
        assert!(t.allocate_replicas(&loc, 64, 16).is_ok());
    }
}
