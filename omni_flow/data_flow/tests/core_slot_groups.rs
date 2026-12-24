use omni_flow_data_flow_v2::core::memory::*;
use std::{sync::{Arc,Barrier,mpsc},time::Duration};

#[test]
fn full_pool_rejects_entire_group_in_either_caller_order_without_advancing_generations() {
    for reverse in [false,true] {
        let a=SlotArena::new(4,8,8).unwrap();let b=SlotArena::new(3,16,8).unwrap();
        let held=b.reserve_batch(2,16).unwrap();
        let mut requests=vec![(&a,2,8),(&b,2,16)];if reverse {requests.reverse();}
        assert_eq!(SlotArena::reserve_group(&requests).unwrap_err(),ArenaError::Capacity);
        assert_eq!(a.available(),4);assert_eq!(b.available(),1);
        let untouched=a.reserve_batch(4,8).unwrap();assert!(untouched.iter().all(|k|k.generation()==1));
        a.free_batch(&untouched).unwrap();b.free_batch(&held).unwrap();
        let group=SlotArena::reserve_group(&requests).unwrap();
        for ((arena,_,bytes),keys) in requests.iter().zip(&group) {
            for key in keys {arena.validate(*key).unwrap();assert_eq!(key.bytes(),*bytes);}
        }
        SlotArena::free_group(&requests.iter().zip(&group).map(|((a,_,_),k)|(*a,k.as_slice())).collect::<Vec<_>>()).unwrap();
        assert_eq!(a.available(),4);assert_eq!(b.available(),3);
    }
}

#[test]
fn invalid_group_shape_is_rejected_before_any_reservation() {
    let a=SlotArena::new(4,8,8).unwrap();let b=SlotArena::new(4,16,8).unwrap();
    for specs in [vec![],vec![(&a,1,8),(&a,1,8)],vec![(&a,1,8),(&b,0,16)],
        vec![(&a,1,8),(&b,1,8)],vec![(&a,1,8),(&b,5,16)],vec![(&a,usize::MAX,8),(&b,1,16)]] {
        assert_eq!(SlotArena::reserve_group(&specs).unwrap_err(),ArenaError::Invalid);
        assert_eq!(a.available(),4);assert_eq!(b.available(),4);
    }
    let arenas:Vec<_>=(0..257).map(|_|SlotArena::new(1,8,8).unwrap()).collect();
    assert_eq!(SlotArena::reserve_group(&arenas.iter().map(|a|(a,1,8)).collect::<Vec<_>>()).unwrap_err(),ArenaError::Invalid);
    assert!(arenas.iter().all(|a|a.available()==1));
}

#[test]
fn group_pool_limit_accepts_256_pools_and_preserves_caller_order() {
    let arenas:Vec<_>=(0..256).map(|i|SlotArena::new(1,i+1,1).unwrap()).collect();
    let requests:Vec<_>=arenas.iter().enumerate().rev().map(|(i,arena)|(arena,1,i+1)).collect();
    let keys=SlotArena::reserve_group(&requests).unwrap();
    assert!(arenas.iter().all(|a|a.available()==0));
    for ((arena,_,bytes),keys) in requests.iter().zip(&keys) {
        assert_eq!(keys.len(),1);assert_eq!(keys[0].bytes(),*bytes);arena.validate(keys[0]).unwrap();
    }
    SlotArena::free_group(&requests.iter().zip(&keys).map(|((arena,_,_),keys)|(*arena,keys.as_slice())).collect::<Vec<_>>()).unwrap();
    assert!(arenas.iter().all(|a|a.available()==1));
}

#[test]
fn invalid_stale_foreign_or_duplicate_group_free_does_not_free_valid_neighbors() {
    let a=SlotArena::new(1,8,8).unwrap();let b=SlotArena::new(1,8,8).unwrap();
    let keys=SlotArena::reserve_group(&[(&a,1,8),(&b,1,8)]).unwrap();
    assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&a,&keys[0])]),Err(ArenaError::Invalid));
    assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&b,&[keys[1][0],keys[1][0]])]),Err(ArenaError::Invalid));
    assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[0])]),Err(ArenaError::Stale));
    b.free_batch(&keys[1]).unwrap();let new=b.reserve_batch(1,8).unwrap();
    assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]),Err(ArenaError::Stale));
    assert_eq!(a.available(),0);assert_eq!(b.available(),0);
    a.validate(keys[0][0]).unwrap();b.validate(new[0]).unwrap();
    SlotArena::free_group(&[(&a,&keys[0]),(&b,&new)]).unwrap();
}

#[test]
fn group_free_checks_all_read_write_and_unknown_io_pins_before_mutating_any_pool() {
    for access in [Access::Read,Access::Write] {
        let a=SlotArena::new(2,8,8).unwrap();let b=SlotArena::new(2,8,8).unwrap();
        let keys=SlotArena::reserve_group(&[(&a,1,8),(&b,1,8)]).unwrap();
        let pin=b.pin_batch(&[(keys[1][0],access)]).unwrap();
        assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]),Err(ArenaError::Busy));
        assert_eq!(a.available(),1);assert_eq!(b.available(),1);
        // Live IO pins do not hold metadata mutexes or block unrelated slots.
        let other=SlotArena::reserve_group(&[(&b,1,8),(&a,1,8)]).unwrap();
        SlotArena::free_group(&[(&b,&other[0]),(&a,&other[1])]).unwrap();
        pin.quarantine();drop(pin);
        assert_eq!(SlotArena::free_group(&[(&a,&keys[0]),(&b,&keys[1])]),Err(ArenaError::Quarantined));
        a.validate(keys[0][0]).unwrap();a.free_batch(&keys[0]).unwrap();
        assert_eq!(a.available(),2);assert_eq!(b.available(),1);
    }
}

#[test]
fn opposite_order_groups_and_single_pool_allocations_share_one_capacity_authority() {
    let a=SlotArena::new(8,8,16).unwrap();let b=SlotArena::new(8,16,16).unwrap();
    let single=a.reserve_batch(1,8).unwrap();let barrier=Arc::new(Barrier::new(17));let (tx,rx)=mpsc::channel();
    let workers:Vec<_>=(0..16).map(|id| {
        let (a,b,barrier,tx)=(a.clone(),b.clone(),barrier.clone(),tx.clone());
        std::thread::spawn(move || {
            barrier.wait();let reverse=id%2!=0;
            let specs=if reverse {vec![(&b,1,16),(&a,1,8)]} else {vec![(&a,1,8),(&b,1,16)]};
            let result=SlotArena::reserve_group(&specs).map(|mut keys| {if reverse {keys.reverse();}keys});
            tx.send(result).unwrap();
        })
    }).collect();
    barrier.wait();let mut winners=Vec::new();let mut seen=std::collections::HashSet::new();
    for _ in 0..16 {
        match rx.recv_timeout(Duration::from_secs(5)).expect("cross-pool lock order deadlock") {
            Ok(keys)=>{for key in keys.iter().flatten() {assert!(seen.insert(*key));}winners.push(keys);},
            Err(error)=>assert_eq!(error,ArenaError::Capacity),
        }
    }
    for worker in workers {worker.join().unwrap();}
    assert_eq!(winners.len(),7);assert_eq!(seen.len(),14);assert_eq!(a.available(),0);assert_eq!(b.available(),1);
    for keys in winners {SlotArena::free_group(&[(&b,&keys[1]),(&a,&keys[0])]).unwrap();}
    a.free_batch(&single).unwrap();assert_eq!(a.available(),8);assert_eq!(b.available(),8);
}
