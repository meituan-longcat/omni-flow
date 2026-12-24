use super::*;
use crate::weight_share::Dtype;
use std::sync::{Barrier, mpsc};

fn reserved() -> usize { MappedWeight::reservation_bytes(4).unwrap() }
fn pool(pages: usize) -> WeightShare {
    WeightShare::new(1, WeightLimits {capacity_bytes:reserved()*pages,max_weights:16,max_weight_bytes:4}).unwrap()
}
fn key(name: &str) -> WeightKey { WeightKey {model:"m".into(),revision:"r".into(),tensor:name.into()} }
fn spec() -> WeightSpec { WeightSpec {dtype:Dtype::U8,shape:vec![4]} }
fn bind(store: &WeightShare, id: u64) -> (OwnerToken, Arc<AtomicBool>) {
    let owner = OwnerToken {epoch:1,id}; let closed = Arc::new(AtomicBool::new(false));
    store.bind_owner(owner,closed.clone()).unwrap(); (owner,closed)
}
fn fixture() -> (WeightShare, WeightKey, LoadTicket) {
    let store = pool(1); let token = store.try_load_lock().unwrap(); let key = key("t");
    let ticket = store.begin(token,key.clone(),spec()).unwrap(); (store,key,ticket)
}

#[test]
fn backing_failure_leaves_retryable_loading_and_releases_on_abort() {
    let (store,key,ticket) = fixture();
    let failure = store.commit_with(&key,ticket,&[1,2,3,4], |_| Err(DataFlowError::Transfer("injected sealing failure".into())));
    assert!(failure.is_err()); assert_eq!(store.used_bytes(),reserved());
    store.abort(&key,ticket).unwrap(); assert_eq!(store.used_bytes(),0);
}

#[test]
fn active_backing_write_cannot_be_aborted_reused_or_double_committed() {
    let (store,key,ticket) = fixture();
    let lease = store.commit_with(&key,ticket,&[1,2,3,4], |bytes| {
        assert!(store.abort(&key,ticket).is_err());
        assert!(store.release_load_lock(ticket.loader).is_err());
        assert!(store.commit(&key,ticket,bytes).is_err());
        MappedWeight::from_bytes(bytes)
    }).unwrap();
    assert_eq!(lease.bytes(),&[1,2,3,4]); assert_eq!(store.used_bytes(),reserved());
}

#[test]
fn only_bound_live_owners_can_acquire_and_duplicate_bind_cannot_replace_the_flag() {
    let store = pool(1); let (owner,closed) = bind(&store,1);
    assert!(store.bind_owner(owner,Arc::new(AtomicBool::new(false))).is_err());
    assert!(store.bind_owner(OwnerToken {epoch:2,id:1},closed.clone()).is_err());
    assert!(store.bind_owner(OwnerToken {epoch:1,id:0},closed.clone()).is_err());
    assert!(store.try_load_lock_for(OwnerToken {epoch:1,id:2}).is_err());
    closed.store(true,Ordering::Release);
    assert!(store.try_load_lock_for(owner).is_err());
    store.close_owner(owner); store.close_owner(owner);
    assert!(store.bind_owner(owner,closed).is_err());
    assert!(store.state.lock().owners.is_empty());
}

#[test]
fn parent_flag_fences_all_loader_mutations_before_cleanup() {
    let store = pool(2); let (owner,closed) = bind(&store,1);
    let token = store.try_load_lock_for(owner).unwrap();
    let loading = key("loading"); let ready = key("ready");
    let ticket = store.begin(token,loading.clone(),spec()).unwrap();
    let done = store.begin(token,ready.clone(),spec()).unwrap();
    let reader = store.commit(&ready,done,&[1,2,3,4]).unwrap();
    closed.store(true,Ordering::Release);
    assert!(store.begin(token,key("late"),spec()).is_err());
    assert!(store.commit(&loading,ticket,&[1,2,3,4]).is_err());
    assert!(store.abort(&loading,ticket).is_err());
    assert!(store.release_load_lock(token).is_err());
    assert!(store.retire_revision(token,"m","r").is_err());
    assert_eq!(store.used_bytes(),2*reserved());
    store.close_owner(owner);
    assert!(store.status(&loading,&spec()).is_err());
    assert!(Arc::ptr_eq(&reader,&store.acquire(&ready,&spec()).unwrap()));
    assert_eq!(store.used_bytes(),reserved());
    let (next,_) = bind(&store,2); let new = store.try_load_lock_for(next).unwrap();
    assert_ne!(new,token); assert!(store.release_load_lock(token).is_err());
    store.retire_revision(new,"m","r").unwrap();
    assert_eq!(reader.bytes(),&[1,2,3,4]); assert_eq!(store.used_bytes(),reserved());
    drop(reader); assert_eq!(store.used_bytes(),0);
    store.close_owner(next);
}

#[test]
fn closing_follower_or_old_loader_does_not_revoke_current_loader() {
    let store = pool(1); let (old,_) = bind(&store,1); let (current,_) = bind(&store,2);
    let (follower,_) = bind(&store,3);
    let first = store.try_load_lock_for(old).unwrap(); store.release_load_lock(first).unwrap();
    let token = store.try_load_lock_for(current).unwrap();
    assert_eq!(store.try_load_lock_for(current).unwrap(),token);
    assert!(matches!(store.try_load_lock_for(follower),Err(DataFlowError::Busy(_))));
    let ticket = store.begin(token,key("x"),spec()).unwrap();
    store.close_owner(old); store.close_owner(follower);
    store.commit(&key("x"),ticket,&[1,2,3,4]).unwrap();
    store.release_load_lock(token).unwrap(); store.close_owner(current);
    assert_eq!(store.acquire(&key("x"),&spec()).unwrap().bytes(),&[1,2,3,4]);
    assert!(store.state.lock().owners.is_empty());
}

#[test]
fn closing_loader_discards_all_pending_attempts_but_not_ready_weights() {
    let store = pool(16); let (owner,_) = bind(&store,1);
    let token = store.try_load_lock_for(owner).unwrap();
    for n in 0..16 {
        let k = key(&n.to_string()); let ticket = store.begin(token,k.clone(),spec()).unwrap();
        if n%2 == 0 { store.commit(&k,ticket,&[1,2,3,4]).unwrap(); }
    }
    assert_eq!(store.state.lock().loader.as_ref().unwrap().loading.len(),8);
    store.close_owner(owner); assert_eq!(store.used_bytes(),8*reserved());
    for n in 0..16 { assert_eq!(store.acquire(&key(&n.to_string()),&spec()).is_ok(),n%2 == 0); }
    assert!(store.state.lock().loader.is_none());
}

#[test]
fn close_during_real_backing_write_keeps_charge_and_rejects_late_publication() {
    let store = pool(1); let (owner,closed) = bind(&store,1); let (next,_) = bind(&store,2);
    let token = store.try_load_lock_for(owner).unwrap(); let k = key("x");
    let ticket = store.begin(token,k.clone(),spec()).unwrap();
    let (started_tx,started_rx) = mpsc::sync_channel(0); let (finish_tx,finish_rx) = mpsc::sync_channel(0);
    let new = std::thread::scope(|threads| {
        let worker = threads.spawn({ let store = &store; let k = &k; move || store.commit_with(k,ticket,&[1,2,3,4], |bytes| {
            let storage = MappedWeight::from_bytes(bytes)?;
            started_tx.send(()).unwrap(); finish_rx.recv().unwrap(); Ok(storage)
        }) });
        started_rx.recv().unwrap(); closed.store(true,Ordering::Release); store.close_owner(owner);
        assert!(store.status(&k,&spec()).is_err());
        let new = store.try_load_lock_for(next).unwrap();
        // The orphan writer still owns a real mapped allocation. Reusing its
        // budget before it exits would overcommit even though lookup is gone.
        assert_eq!(store.used_bytes(),reserved());
        assert!(matches!(store.begin(new,k.clone(),spec()),Err(DataFlowError::Exhausted(_))));
        finish_tx.send(()).unwrap(); assert!(worker.join().unwrap().is_err()); new
    });
    assert_eq!(store.used_bytes(),0);
    let fresh = store.begin(new,k.clone(),spec()).unwrap();
    assert!(store.abort(&k,ticket).is_err());
    store.commit(&k,fresh,&[4,3,2,1]).unwrap();
    assert_eq!(store.acquire(&k,&spec()).unwrap().bytes(),&[4,3,2,1]); store.close_owner(next);
}

#[test]
fn parent_close_during_sealing_blocks_publication_before_scope_cleanup() {
    let store = pool(1); let (owner,closed) = bind(&store,1);
    let token = store.try_load_lock_for(owner).unwrap(); let k = key("x");
    let ticket = store.begin(token,k.clone(),spec()).unwrap();
    let result = store.commit_with(&k,ticket,&[1,2,3,4], |bytes| {
        assert!(store.state.try_lock().is_some(),"backing work must run outside the registry lock");
        let storage = MappedWeight::from_bytes(bytes)?;
        closed.store(true,Ordering::Release); Ok(storage)
    });
    assert!(result.is_err()); assert!(store.acquire(&k,&spec()).is_err());
    assert_eq!(store.used_bytes(),reserved()); // admission is held until drain
    store.close_owner(owner); assert_eq!(store.used_bytes(),0);
}

#[test]
fn late_failed_writer_cannot_clear_new_attempt_writing_flag() {
    let store = pool(2); let (owner,_) = bind(&store,1); let (next,_) = bind(&store,2);
    let token = store.try_load_lock_for(owner).unwrap(); let k = key("x");
    let ticket = store.begin(token,k.clone(),spec()).unwrap();
    let (started_tx,started_rx) = mpsc::sync_channel(0); let (finish_tx,finish_rx) = mpsc::sync_channel(0);
    std::thread::scope(|threads| {
        let worker = threads.spawn({ let store = &store; let k = &k; move || store.commit_with(k,ticket,&[1,2,3,4], |_| {
            started_tx.send(()).unwrap(); finish_rx.recv().unwrap();
            Err(DataFlowError::Transfer("injected old writer failure".into()))
        }) });
        started_rx.recv().unwrap(); store.close_owner(owner);
        let new = store.try_load_lock_for(next).unwrap(); let fresh = store.begin(new,k.clone(),spec()).unwrap();
        store.commit_with(&k,fresh,&[4,3,2,1], |bytes| {
            finish_tx.send(()).unwrap(); assert!(worker.join().unwrap().is_err());
            assert!(store.abort(&k,fresh).is_err());
            assert!(store.commit(&k,fresh,bytes).is_err());
            MappedWeight::from_bytes(bytes)
        }).unwrap();
    });
    assert_eq!(store.used_bytes(),reserved());
    assert_eq!(store.acquire(&k,&spec()).unwrap().bytes(),&[4,3,2,1]); store.close_owner(next);
}

#[test]
fn parent_close_racing_reservation_leaves_no_orphan_charge() {
    for _ in 0..100 {
        let store = pool(1); let (owner,closed) = bind(&store,1);
        let token = store.try_load_lock_for(owner).unwrap(); let barrier = Barrier::new(2);
        std::thread::scope(|threads| {
            threads.spawn(|| {barrier.wait(); closed.store(true,Ordering::Release); store.close_owner(owner);});
            threads.spawn(|| {barrier.wait(); let _ = store.begin(token,key("x"),spec());});
        });
        assert_eq!(store.used_bytes(),0); assert!(store.state.lock().entries.is_empty());
        assert!(store.state.lock().loader.is_none());
    }
}

#[test]
fn parent_close_racing_commit_preserves_only_confirmed_ready_weights() {
    for _ in 0..100 {
        let store = pool(1); let (owner,closed) = bind(&store,1);
        let token = store.try_load_lock_for(owner).unwrap(); let k = key("x");
        let ticket = store.begin(token,k.clone(),spec()).unwrap(); let barrier = Barrier::new(2);
        let committed = std::thread::scope(|threads| {
            threads.spawn(|| {barrier.wait(); closed.store(true,Ordering::Release); store.close_owner(owner);});
            let worker = threads.spawn(|| {barrier.wait(); store.commit(&k,ticket,&[1,2,3,4]).is_ok()});
            worker.join().unwrap()
        });
        assert_eq!(store.acquire(&k,&spec()).is_ok(),committed);
        assert_eq!(store.used_bytes(),if committed {reserved()} else {0});
        assert!(store.state.lock().loader.is_none());
    }
}
