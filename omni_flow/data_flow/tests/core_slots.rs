use omni_flow_data_flow_v2::core::memory::*;
use std::sync::{Arc, Barrier};

#[test]
fn independent_requests_share_execution_but_not_capacity_failure() {
    let arena = SlotArena::new(2, 8, 16).unwrap();
    let mut results = arena.reserve_requests(&[1, 1, 1], 8).unwrap();
    assert_eq!(results.pop().unwrap(), Err(ArenaError::Capacity));
    let keys: Vec<_> = results.into_iter().flat_map(Result::unwrap).collect();
    assert_eq!(keys.len(), 2); assert_ne!(keys[0], keys[1]);
    arena.free_batch(&keys).unwrap();
    let results = arena.reserve_requests(&[3, 0, 2], 8).unwrap();
    assert_eq!(results[0], Err(ArenaError::Invalid)); assert_eq!(results[1], Err(ArenaError::Invalid));
    assert_eq!(results[2].as_ref().unwrap().len(), 2);
}

#[test]
fn oversized_pending_request_does_not_block_a_later_request_that_fits() {
    let arena = SlotArena::new(4, 8, 16).unwrap();
    let held = arena.reserve_batch(2, 8).unwrap();
    let mut results = arena.reserve_requests(&[3, 1, 1], 8).unwrap();
    assert_eq!(results.remove(0), Err(ArenaError::Capacity));
    let keys: Vec<_> = results.into_iter().flat_map(Result::unwrap).collect();
    assert_eq!(keys.len(), 2); arena.free_batch(&keys).unwrap(); arena.free_batch(&held).unwrap();
    assert!(arena.reserve_requests(&[usize::MAX, 1], 8).is_err());
    assert_eq!(arena.available(), 4);
}

#[test]
fn concurrent_independent_requests_never_allocate_the_same_live_slot() {
    let arena = SlotArena::new(48, 8, 64).unwrap(); let barrier = Arc::new(Barrier::new(16));
    let threads: Vec<_> = (0..16).map(|_| {
        let arena = arena.clone(); let barrier = barrier.clone();
        std::thread::spawn(move || { barrier.wait(); arena.reserve_requests(&[1, 2], 8).unwrap() })
    }).collect();
    let keys: Vec<_> = threads.into_iter().flat_map(|t| t.join().unwrap()).flat_map(Result::unwrap).collect();
    assert_eq!(keys.len(), 48); assert_eq!(keys.iter().collect::<std::collections::HashSet<_>>().len(), 48);
    arena.free_batch(&keys).unwrap(); assert_eq!(arena.available(), 48);
}

#[test]
fn capacity_wait_is_nonblocking_and_batch_reservation_is_atomic() {
    let arena = SlotArena::new(4, 8, 4).unwrap();
    let first = arena.reserve_batch(3, 8).unwrap();
    assert!(matches!(arena.try_reserve_batch(2, 8).unwrap(), TryReserve::Pending { available: 1 }));
    assert_eq!(arena.available(), 1);
    assert!(arena.try_reserve_batch(5, 8).is_err());
    assert!(arena.try_reserve_batch(1, 16).is_err());
    arena.free_batch(&first).unwrap();
    assert_eq!(arena.reserve_batch(4, 8).unwrap().len(), 4);
}

#[test]
fn stale_and_cross_arena_capabilities_cannot_access_or_release_new_slots() {
    let a = SlotArena::new(2, 8, 2).unwrap(); let b = SlotArena::new(2, 8, 2).unwrap();
    let old = a.reserve_batch(1, 8).unwrap()[0];
    let foreign = b.reserve_batch(1, 8).unwrap()[0];
    assert_eq!(a.validate(foreign), Err(ArenaError::Stale));
    a.free_batch(&[old]).unwrap();
    let current = a.reserve_batch(1, 8).unwrap()[0];
    assert_eq!(old.slot(), current.slot()); assert_ne!(old.generation(), current.generation());
    assert_eq!(a.free_batch(&[old]), Err(ArenaError::Stale));
    assert!(a.pin_batch(&[(old, Access::Read)]).is_err());
    a.validate(current).unwrap();
}

#[test]
fn batch_free_preflights_every_key_and_rejects_duplicates() {
    let a = SlotArena::new(3, 8, 3).unwrap(); let keys = a.reserve_batch(3, 8).unwrap();
    a.free_batch(&[keys[2]]).unwrap();
    assert!(a.free_batch(&[keys[0], keys[2]]).is_err()); a.validate(keys[0]).unwrap();
    assert!(a.free_batch(&[keys[0], keys[0]]).is_err()); assert_eq!(a.available(), 1);
    a.free_batch(&keys[..2]).unwrap(); assert_eq!(a.available(), 3);
}

#[test]
fn read_pins_share_and_write_pins_exclude_without_waiting() {
    let a = SlotArena::new(1, 8, 4).unwrap(); let key = a.reserve_batch(1, 8).unwrap()[0];
    let read1 = a.pin_batch(&[(key, Access::Read)]).unwrap();
    let read2 = a.pin_batch(&[(key, Access::Read)]).unwrap();
    assert_eq!(a.free_batch(&[key]), Err(ArenaError::Busy));
    assert!(a.pin_batch(&[(key, Access::Write)]).is_err());
    drop(read1); drop(read2);
    let write = a.pin_batch(&[(key, Access::Write)]).unwrap();
    assert!(a.pin_batch(&[(key, Access::Read)]).is_err());
    assert!(a.pin_batch(&[(key, Access::Write)]).is_err());
    drop(write); a.free_batch(&[key]).unwrap();
}

#[test]
fn late_pin_failure_does_not_leave_earlier_slots_pinned() {
    let a = SlotArena::new(2, 8, 2).unwrap(); let keys = a.reserve_batch(2, 8).unwrap();
    let busy = a.pin_batch(&[(keys[1], Access::Write)]).unwrap();
    assert!(a.pin_batch(&[(keys[0], Access::Read), (keys[1], Access::Read)]).is_err());
    a.free_batch(&keys[..1]).unwrap(); drop(busy); a.free_batch(&keys[1..]).unwrap();
}

#[test]
fn unknown_completion_remains_quarantined_after_all_pins_drop() {
    let a = SlotArena::new(2, 8, 2).unwrap(); let keys = a.reserve_batch(2, 8).unwrap();
    let read = a.pin_batch(&[(keys[0], Access::Read)]).unwrap();
    a.pin_batch(&[(keys[0], Access::Read), (keys[1], Access::Write)]).unwrap().quarantine();
    drop(read);
    for key in keys {
        assert_eq!(a.validate(key), Err(ArenaError::Quarantined));
        assert_eq!(a.free_batch(&[key]), Err(ArenaError::Quarantined));
    }
    assert_eq!(a.available(), 0);
}

#[test]
fn concurrent_batch_alloc_has_no_partial_winners_or_duplicate_slots() {
    let arena = SlotArena::new(32, 8, 4).unwrap(); let barrier = Arc::new(Barrier::new(17));
    let workers: Vec<_> = (0..16).map(|_| {
        let a = arena.clone(); let b = barrier.clone();
        std::thread::spawn(move || { b.wait(); a.reserve_batch(4, 8) })
    }).collect();
    barrier.wait();
    let mut keys = Vec::new(); let mut winners = 0;
    for worker in workers {
        match worker.join().unwrap() {
            Ok(batch) => { assert_eq!(batch.len(), 4); winners += 1; keys.extend(batch); }
            Err(error) => assert_eq!(error, ArenaError::Capacity),
        }
    }
    assert_eq!(winners, 8); assert_eq!(arena.available(), 0);
    assert_eq!(keys.iter().map(|k| k.slot()).collect::<std::collections::BTreeSet<_>>().len(), 32);
    for batch in keys.chunks(4) { arena.free_batch(batch).unwrap(); }
    assert_eq!(arena.available(), 32);
}

#[test]
fn held_io_does_not_hold_allocator_lock_or_block_other_slots() {
    let a = SlotArena::new(3, 8, 3).unwrap(); let held = a.reserve_batch(1, 8).unwrap()[0];
    let _io = a.pin_batch(&[(held, Access::Write)]).unwrap();
    let worker = a.clone();
    let keys = std::thread::spawn(move || worker.reserve_batch(2, 8).unwrap()).join().unwrap();
    assert_eq!(a.free_batch(&[held]), Err(ArenaError::Busy));
    a.free_batch(&keys).unwrap();
}

#[test]
fn batched_handoff_preserves_mixed_owner_order_and_retired_generations() {
    let a=SlotArena::new(2,8,4).unwrap();let b=SlotArena::new(2,8,4).unwrap();
    let ak=a.reserve_batch(2,8).unwrap();let bk=b.reserve_batch(2,8).unwrap();
    let ar=a.content_records(&ak).unwrap();let br=b.content_records(&bk).unwrap();
    SlotContent::handoff_batch([&ar[0],&br[0],&ar[1],&br[1]]);
    for record in ar.iter().chain(&br) {assert!(!record.writable());}
    a.free_batch(&ak).unwrap();b.free_batch(&bk).unwrap();
    let next=a.reserve_batch(2,8).unwrap();let records=a.content_records(&next).unwrap();
    for record in records {assert!(record.writable());}
    for record in ar {assert!(!record.writable());}
    SlotContent::handoff_batch(std::iter::empty());a.free_batch(&next).unwrap();
}

#[test]
fn batched_handoff_keeps_aligned_member_ownership_separate() {
    let a=SlotArena::new(2,8,4).unwrap();let b=SlotArena::new(2,8,4).unwrap();
    SlotArena::bind_aligned_group(&[&a,&b]).unwrap();
    let keys=SlotArena::reserve_aligned_group(&[(&a,2,8),(&b,2,8)]).unwrap();
    let left=a.content_records(&keys[0]).unwrap();let right=b.content_records(&keys[1]).unwrap();
    SlotContent::handoff_batch(&left);assert!(right.iter().all(|r|r.writable()));
    SlotContent::handoff_batch(&right);
    SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]).unwrap();
}
