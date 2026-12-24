use super::*;
use crate::{global_param::local_transport::LocalTransport,memory::{Location,StorageMedium}};
use std::sync::Barrier;

fn item(id: u64) -> PageRef {
    (PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id},
        ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"cpu".into(),
            storage:StorageMedium::Host {numa:None,pinned:false}}})
}
fn fixture(limit: usize, recomputable: bool) -> (GlobalRequestRefs,Arc<ReplicaStore>) {
    let backend=Arc::new(LocalTransport::default());backend.register_location(item(1).1.location,4,8).unwrap();
    let store=Arc::new(ReplicaStore::new(backend));for id in 1..=3 {let (p,k)=item(id);drop(omni_native_runtime::task::block_on(store.initialize(&p,&k,&[id as u8;8])).unwrap());}
    (GlobalRequestRefs::new(1,limit,store.clone()).unwrap(),store)
}
fn owner(refs: &GlobalRequestRefs, id: u64) -> (OwnerToken,Arc<AtomicBool>) {
    let owner=OwnerToken {epoch:1,id};let closed=Arc::new(AtomicBool::new(false));
    refs.bind_owner(owner,closed.clone()).unwrap();(owner,closed)
}
fn scope(owner: &(OwnerToken,Arc<AtomicBool>), request: u64) -> Arc<RequestScope> {
    Arc::new(RequestScope::new(owner.0,request,owner.1.clone()))
}
fn readers(store: &ReplicaStore,id: u64) -> u32 {store.snapshot(&item(id).0).unwrap()[0].readers}

#[test]
fn optional_common_prefix_pins_only_complete_components_and_extends_without_duplicate_readers() { omni_native_runtime::task::block_on(async {
    let backend=Arc::new(LocalTransport::default());let mut groups=Vec::new();
    for component in ["a","b"] {let mut group=Vec::new();for id in 1..=3 {let mut value=item(id);value.0.component=component.into();value.1.location.pool=component.into();group.push(value);}
        backend.register_location(group[0].1.location.clone(),4,8).unwrap();groups.push(group);}
    let store=Arc::new(ReplicaStore::new(backend));for (component,group) in groups.iter().enumerate() {for (index,(page,key)) in group.iter().enumerate() {if component==1 && index==1 {continue;}drop(store.initialize(page,key,&[index as u8;8]).await.unwrap());}}
    let refs=GlobalRequestRefs::new(1,8,store.clone()).unwrap();let owner=owner(&refs,1);let request=scope(&owner,1);
    assert_eq!(refs.acquire_common_prefix(&request,&groups).unwrap(),1);assert_eq!(refs.held_references(),2);
    for group in &groups {assert!(store.evict(&group[0].0,&group[0].1).await.is_err());assert_eq!(store.snapshot(&group[2].0).unwrap()[0].readers,0);}
    let (page,key)=&groups[1][1];drop(store.initialize(page,key,&[1;8]).await.unwrap());
    assert_eq!(refs.acquire_common_prefix(&request,&groups).unwrap(),3);assert_eq!(refs.held_references(),6);
    assert_eq!(refs.acquire_common_prefix(&request,&groups).unwrap(),3);assert_eq!(refs.held_references(),6);
    for group in &groups {for (page,_) in group {assert_eq!(store.snapshot(page).unwrap()[0].readers,1);}}
    request.cancel();refs.release_request(owner.0,1).unwrap();assert_eq!(refs.held_references(),0);
    assert!(refs.acquire_common_prefix(&request,&groups).is_err());
}) }

#[test]
fn common_prefix_transfers_discovery_readers_and_acquires_materialized_pages() { omni_native_runtime::task::block_on(async {
    let (refs,store)=fixture(8,true);let a=owner(&refs,1);let request=scope(&a,1);
    let discovery=Arc::new(store.acquire(&item(1).0,&item(1).1).unwrap());
    let sources=HashMap::from([(item(1),discovery.clone())]);
    assert_eq!(readers(&store,1),1);
    assert_eq!(refs.acquire_common_prefix_with_sources(&request,&[vec![item(1),item(2),item(99)]],&sources).unwrap(),2);
    assert_eq!(readers(&store,1),1);assert_eq!(readers(&store,2),1);
    assert_eq!(refs.held_references(),2);
    drop(sources);drop(discovery);
    assert_eq!(readers(&store,1),1);
    assert!(store.evict(&item(1).0,&item(1).1).await.is_err());
    request.cancel();refs.release_request(a.0,1).unwrap();
    assert_eq!(readers(&store,1),0);assert_eq!(readers(&store,2),0);
}) }

#[test]
fn common_prefix_reference_budget_is_independent_of_job_records_and_spans_descriptor_waves() { omni_native_runtime::task::block_on(async {
    let count=65_537usize;let backend=Arc::new(LocalTransport::default());
    backend.register_location(item(1).1.location,count,8).unwrap();
    let store=Arc::new(ReplicaStore::new(backend));
    let group:Vec<_>=(0..count as u64).map(item).collect();
    for (page,key) in &group {drop(store.initialize(page,key,&[3;8]).await.unwrap());}
    let refs=GlobalRequestRefs::new_with_reference_limit(1,4,count,store.clone()).unwrap();
    let a=owner(&refs,1);let first=scope(&a,1);let second=scope(&a,2);
    assert_eq!(refs.acquire_common_prefix(&first,&[group.clone()]).unwrap(),count);
    assert_eq!(refs.held_references(),count);
    assert!(refs.acquire_common_prefix(&second,&[vec![item(0)]]).is_err());
    assert_eq!(readers(&store,0),1);
    assert_eq!(refs.acquire_common_prefix(&first,&[group]).unwrap(),count);
    first.cancel();refs.release_request(a.0,1).unwrap();assert_eq!(refs.held_references(),0);
    assert_eq!(refs.acquire_common_prefix(&second,&[vec![item(0)]]).unwrap(),1);
}) }

#[test]
fn optional_prefix_quota_cancel_and_concurrency_leave_other_request_independent() {
    let (refs,store)=fixture(2,true);let a=owner(&refs,1);let first=scope(&a,1);let other=scope(&a,2);
    assert_eq!(refs.acquire_common_prefix(&first,&[vec![item(1),item(99),item(2)]]).unwrap(),1);
    assert!(refs.acquire_common_prefix(&first,&[vec![item(1),item(2),item(3)]]).is_err());
    assert_eq!(refs.held_references(),1);assert_eq!(readers(&store,2),0);assert_eq!(readers(&store,3),0);
    assert_eq!(refs.acquire_common_prefix(&other,&[vec![item(2),item(99)]]).unwrap(),1);
    first.cancel();refs.release_request(a.0,1).unwrap();assert_eq!(refs.held_references(),1);
    assert_eq!(refs.borrow_batch(&other,&[item(2)]).unwrap()[0].read().unwrap(),vec![2;8]);
    assert!(refs.acquire_common_prefix(&other,&[vec![item(2)],vec![]]).is_err());
    other.cancel();refs.release_request(a.0,2).unwrap();assert_eq!(refs.held_references(),0);
    let third=scope(&a,3);let barrier=Barrier::new(2);
    std::thread::scope(|threads| {for _ in 0..2 {threads.spawn(||{barrier.wait();assert_eq!(refs.acquire_common_prefix(&third,&[vec![item(1),item(2)]]).unwrap(),2);});}});
    assert_eq!(refs.held_references(),2);assert_eq!(readers(&store,1),1);assert_eq!(readers(&store,2),1);
}

#[test]
fn batch_replay_shares_reader_and_cancel_preserves_other_request_and_cache_residency() { omni_native_runtime::task::block_on(async {
    let (refs,store)=fixture(8,true);let a=owner(&refs,1);let first=scope(&a,1);let second=scope(&a,2);
    refs.acquire_batch(&first,&[item(1),item(2)]).unwrap();
    refs.acquire_batch(&first,&[item(2),item(1)]).unwrap();assert_eq!(readers(&store,1),1);
    refs.acquire_batch(&second,&[item(1)]).unwrap();assert_eq!(readers(&store,1),2);
    assert_eq!(refs.held_references(),3);assert!(refs.release_request(a.0,1).is_err());
    first.cancel();refs.release_request(a.0,1).unwrap();refs.release_request(a.0,1).unwrap();
    assert_eq!(refs.held_references(),1);assert_eq!(readers(&store,1),1);assert_eq!(readers(&store,2),0);
    assert_eq!(store.acquire(&item(2).0,&item(2).1).unwrap().read().unwrap(),vec![2;8]);
    assert!(store.evict(&item(1).0,&item(1).1).await.is_err());
    second.cancel();refs.release_request(a.0,2).unwrap();store.evict(&item(1).0,&item(1).1).await.unwrap();
}) }

#[test]
fn reader_survives_cancel_and_returns_quota_only_after_physical_release() { omni_native_runtime::task::block_on(async {
    let (refs,store)=fixture(1,true);let a=owner(&refs,1);let request=scope(&a,1);
    let reader=refs.acquire_batch(&request,&[item(1)]).unwrap().remove(0);
    request.cancel();refs.release_request(a.0,1).unwrap();
    assert!(refs.borrow_batch(&request,&[item(1)]).is_err());assert_eq!(reader.read().unwrap(),vec![1;8]);
    assert_eq!(refs.held_references(),1);assert!(store.evict(&item(1).0,&item(1).1).await.is_err());
    let next=scope(&a,2);assert!(refs.acquire_batch(&next,&[item(2)]).is_err());
    drop(reader);assert_eq!(refs.held_references(),0);assert_eq!(readers(&store,1),0);
    refs.acquire_batch(&next,&[item(2)]).unwrap();
}) }

#[test]
fn missing_duplicate_and_quota_failures_leave_no_partial_new_refs() {
    let (refs,store)=fixture(2,true);let a=owner(&refs,1);let request=scope(&a,1);
    refs.acquire_batch(&request,&[item(1)]).unwrap();
    for items in [vec![item(2),item(99)],vec![item(2),item(2)],vec![item(2),item(3)],vec![]] {
        assert!(refs.acquire_batch(&request,&items).is_err());
        assert_eq!(refs.held_references(),1);assert_eq!(readers(&store,2),0);assert_eq!(readers(&store,3),0);
    }
    assert_eq!(refs.borrow_batch(&request,&[item(1)]).unwrap()[0].read().unwrap(),vec![1;8]);
    assert!(refs.borrow_batch(&request,&[item(1),item(2)]).is_err());
}

#[test]
fn rejected_native_reader_preserves_existing_refs_without_installing_new_ones() {
    let (refs,store)=fixture(4,true);let a=owner(&refs,1);let request=scope(&a,1);
    refs.acquire_batch(&request,&[item(1)]).unwrap();
    for items in [vec![item(1),item(2)],vec![item(2)],vec![item(2),item(99)],vec![]] {
        assert!(refs.prepare_device_read(&request,&items).is_err());
        assert_eq!(refs.held_references(),1);assert_eq!(readers(&store,1),1);assert_eq!(readers(&store,2),0);
    }
    request.cancel();refs.release_request(a.0,1).unwrap();
    assert_eq!(refs.held_references(),0);assert_eq!(readers(&store,1),0);
}

#[test]
fn owner_close_fences_late_admission_without_revoking_external_readers_or_other_owner() {
    let (refs,store)=fixture(4,true);let a=owner(&refs,1);let b=owner(&refs,2);
    let first=scope(&a,1);let other=scope(&b,1);
    let reader=refs.acquire_batch(&first,&[item(1)]).unwrap().remove(0);
    refs.acquire_batch(&other,&[item(1)]).unwrap();a.1.store(true,Ordering::Release);
    assert!(refs.borrow_batch(&first,&[item(1)]).is_err());refs.close_owner(a.0).unwrap();
    assert!(refs.acquire_batch(&first,&[item(2)]).is_err());assert_eq!(reader.read().unwrap(),vec![1;8]);
    drop(reader);assert_eq!(readers(&store,1),1);assert_eq!(refs.held_references(),1);
    assert_eq!(refs.borrow_batch(&other,&[item(1)]).unwrap()[0].read().unwrap(),vec![1;8]);
}

#[test]
fn binding_rollback_does_not_set_the_canonical_owner_close_flag() {
    let (refs,_)=fixture(2,true);let a=owner(&refs,1);
    refs.close_owner(a.0).unwrap();assert!(!a.1.load(Ordering::Acquire));
    assert!(refs.acquire_batch(&scope(&a,1),&[item(1)]).is_err());
}

#[test]
fn request_identity_and_old_epoch_cannot_replace_existing_inventory() {
    let (refs,_)=fixture(4,true);let a=owner(&refs,1);let first=scope(&a,1);
    refs.acquire_batch(&first,&[item(1)]).unwrap();
    assert!(refs.acquire_batch(&scope(&a,1),&[item(2)]).is_err());
    let stale=Arc::new(RequestScope::new(OwnerToken {epoch:9,id:1},1,a.1.clone()));
    assert!(refs.acquire_batch(&stale,&[item(1)]).is_err());assert_eq!(refs.held_references(),1);
}

#[test]
fn required_pages_are_evictable_after_request_readers_drain() { omni_native_runtime::task::block_on(async {
    let (refs,store)=fixture(4,false);let a=owner(&refs,1);let request=scope(&a,1);
    refs.acquire_batch(&request,&[item(1)]).unwrap();
    assert!(store.evict(&item(1).0,&item(1).1).await.is_err());
    request.cancel();refs.release_request(a.0,1).unwrap();
    assert_eq!(readers(&store,1),0);assert_eq!(refs.held_references(),0);
    store.evict(&item(1).0,&item(1).1).await.unwrap();
    assert!(store.acquire(&item(1).0,&item(1).1).is_err());
}) }

#[test]
fn concurrent_identical_acquisition_consumes_one_record_even_at_limit() {
    for _ in 0..100 {
        let (refs,store)=fixture(1,true);let a=owner(&refs,1);let request=scope(&a,1);let barrier=Barrier::new(2);
        std::thread::scope(|s| {for _ in 0..2 {s.spawn(||{barrier.wait();refs.acquire_batch(&request,&[item(1)]).unwrap();});}});
        assert_eq!(refs.held_references(),1);assert_eq!(readers(&store,1),1);
        request.cancel();refs.release_request(a.0,1).unwrap();assert_eq!(refs.held_references(),0);
    }
}

#[test]
fn cancellation_racing_batch_admission_never_leaves_unowned_readers() {
    for _ in 0..100 {
        let (refs,store)=fixture(4,true);let a=owner(&refs,1);let request=scope(&a,1);let barrier=Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(||{barrier.wait();let _=refs.acquire_batch(&request,&[item(1),item(2)]);});
            s.spawn(||{barrier.wait();request.cancel();refs.release_request(a.0,1).unwrap();});
        });
        assert_eq!(refs.held_references(),0);assert_eq!(readers(&store,1),0);assert_eq!(readers(&store,2),0);
    }
}

#[test]
fn batch_bound_does_not_truncate_a_long_request_acquired_in_multiple_waves() { omni_native_runtime::task::block_on(async {
    let backend=Arc::new(LocalTransport::default());backend.register_location(item(1).1.location,300,8).unwrap();
    let store=Arc::new(ReplicaStore::new(backend));for id in 1..=300 {let (p,k)=item(id);drop(store.initialize(&p,&k,&[1;8]).await.unwrap());}
    let refs=GlobalRequestRefs::new(1,512,store.clone()).unwrap();let a=owner(&refs,1);let request=scope(&a,1);
    refs.acquire_batch(&request,&(1..=200).map(item).collect::<Vec<_>>()).unwrap();
    refs.acquire_batch(&request,&(201..=300).map(item).collect::<Vec<_>>()).unwrap();
    assert_eq!(refs.held_references(),300);
    assert!(refs.acquire_batch(&request,&(1..=257).map(item).collect::<Vec<_>>()).is_err());
    assert_eq!(refs.held_references(),300);request.cancel();refs.release_request(a.0,1).unwrap();
    assert_eq!(refs.held_references(),0);for id in 1..=300 {assert_eq!(readers(&store,id),0);}
}) }

#[test]
fn independent_consumers_keep_their_reader_after_request_cleanup() { omni_native_runtime::task::block_on(async {
    let (refs,store)=fixture(4,true);let a=owner(&refs,1);let request=scope(&a,1);
    let independent=store.acquire(&item(1).0,&item(1).1).unwrap();
    refs.acquire_batch(&request,&[item(1)]).unwrap();assert_eq!(readers(&store,1),2);
    request.cancel();refs.release_request(a.0,1).unwrap();assert_eq!(readers(&store,1),1);
    assert!(store.evict(&item(1).0,&item(1).1).await.is_err());drop(independent);
    store.evict(&item(1).0,&item(1).1).await.unwrap();
}) }

#[test]
fn session_page_usage_is_shared_across_local_owners_and_released_by_last_user() { omni_native_runtime::task::block_on(async {
    let (refs,store)=fixture(16,true);
    let upstream=owner(&refs,1);let downstream=owner(&refs,2);
    let a=scope(&upstream,1);let b=scope(&downstream,1);
    a.bind_session("business-session").unwrap();b.bind_session("business-session").unwrap();
    let first=refs.acquire_batch(&a,&[item(1)]).unwrap();
    let second=refs.acquire_batch(&b,&[item(1)]).unwrap();
    assert!(Arc::ptr_eq(&first[0].lease,&second[0].lease));
    for _ in 0..100 {drop(refs.acquire_batch(&b,&[item(1)]).unwrap());}
    assert_eq!(readers(&store,1),1,"one physical session reference, regardless of roles/interfaces");
    refs.close_owner(upstream.0).unwrap();drop(first);
    assert_eq!(readers(&store,1),1);assert_eq!(second[0].read().unwrap(),vec![1;8]);
    assert!(store.evict(&item(1).0,&item(1).1).await.is_err());
    b.cancel();refs.release_request(downstream.0,1).unwrap();
    assert_eq!(readers(&store,1),1,"an actual reader still owns the page");
    drop(second);assert_eq!(readers(&store,1),0);
    store.evict(&item(1).0,&item(1).1).await.unwrap();
}) }

#[test]
fn different_sessions_share_no_usage_counter_and_cleanup_all_reverse_keys() {
    let (refs,store)=fixture(16,true);let actor=owner(&refs,1);
    let a=scope(&actor,1);let b=scope(&actor,2);
    a.bind_session("a").unwrap();b.bind_session("b").unwrap();
    drop(refs.acquire_batch(&a,&[item(1)]).unwrap());
    drop(refs.acquire_batch(&b,&[item(1)]).unwrap());
    assert_eq!(readers(&store,1),2);
    a.cancel();refs.release_request(actor.0,1).unwrap();assert_eq!(readers(&store,1),1);
    b.cancel();refs.release_request(actor.0,2).unwrap();assert_eq!(readers(&store,1),0);
    let next=store.acquire_session_with_source(&item(1).0,&item(1).1,&Arc::new("a".to_owned()),None).unwrap();
    assert_eq!(readers(&store,1),1);drop(next);assert_eq!(readers(&store,1),0);
}

#[test]
fn common_prefix_and_batch_share_session_usage_across_owners_until_last_actual_reader() { omni_native_runtime::task::block_on(async {
    for discovery in [false,true] {
        let (refs,store)=fixture(16,true);
        let upstream=owner(&refs,1);let downstream=owner(&refs,2);let third=owner(&refs,3);
        let a=scope(&upstream,1);let b=scope(&downstream,1);let c=scope(&third,1);
        for request in [&a,&b,&c] {request.bind_session("shared-session").unwrap();}
        for request in [&a,&b] {
            if discovery {
                let sources=HashMap::from([(item(1),Arc::new(store.acquire(&item(1).0,&item(1).1).unwrap()))]);
                assert_eq!(refs.acquire_common_prefix_with_sources(request,&[vec![item(1),item(99),item(2)]],&sources).unwrap(),1);
                drop(sources);
            } else {
                assert_eq!(refs.acquire_common_prefix(request,&[vec![item(1),item(99),item(2)]]).unwrap(),1);
            }
            assert_eq!(readers(&store,1),1,"one physical reference per business session");
            assert_eq!(readers(&store,2),0,"a miss must not keep the later page");
        }
        let reader=refs.acquire_batch(&c,&[item(1)]).unwrap().remove(0);
        assert_eq!(readers(&store,1),1);
        for _ in 0..64 {assert_eq!(refs.acquire_common_prefix(&b,&[vec![item(1)]]).unwrap(),1);}
        assert_eq!(readers(&store,1),1);
        a.cancel();refs.release_request(upstream.0,1).unwrap();
        assert_eq!(reader.read().unwrap(),vec![1;8]);assert_eq!(readers(&store,1),1);
        b.cancel();refs.release_request(downstream.0,1).unwrap();
        c.cancel();refs.release_request(third.0,1).unwrap();
        assert_eq!(readers(&store,1),1,"actual reader survives removal of all request indexes");
        assert!(store.evict(&item(1).0,&item(1).1).await.is_err());
        drop(reader);assert_eq!(readers(&store,1),0);assert_eq!(refs.held_references(),0);
        store.evict(&item(1).0,&item(1).1).await.unwrap();
    }
}) }

#[test]
fn reference_capacity_wakes_only_after_last_borrow_and_rechecks_original_scope() {
    let (refs,store)=fixture(1,true);let a=owner(&refs,1);
    let first=scope(&a,1);let second=scope(&a,2);
    let borrowed=refs.acquire_batch(&first,&[item(1)]).unwrap();
    let ticket=match refs.acquire_batch(&second,&[item(2)]) {
        Err(DataFlowError::DeviceCapacity(ticket))=>ticket,_=>panic!("temporary reference pressure must wait")};
    assert!(ticket.unchanged());assert_eq!(readers(&store,2),0);
    first.cancel();refs.release_request(a.0,1).unwrap();
    assert!(ticket.unchanged(),"borrowed physical reader still owns its quota");
    drop(borrowed);assert!(!ticket.unchanged());
    assert_eq!(refs.acquire_batch(&second,&[item(2)]).unwrap().len(),1);
    second.cancel();refs.release_request(a.0,2).unwrap();
    assert_eq!(refs.held_references(),0);
    assert!(matches!(refs.acquire_batch(&second,&[item(2)]),Err(DataFlowError::Cancelled)));
}

#[test]
fn impossible_request_reference_footprint_remains_an_error() {
    let (refs,_)=fixture(1,true);let a=owner(&refs,1);let request=scope(&a,1);
    assert!(matches!(refs.acquire_common_prefix(&request,&[vec![item(1),item(2)]]),Err(DataFlowError::Exhausted(_))));
    assert_eq!(refs.held_references(),0);
}

#[test]
fn reference_growth_does_not_park_while_holding_the_exhausted_budget() {
    let (refs,_store)=fixture(2,true);let a=owner(&refs,1);
    let first=scope(&a,1);let second=scope(&a,2);
    drop(refs.acquire_batch(&first,&[item(1)]).unwrap());
    drop(refs.acquire_batch(&second,&[item(2)]).unwrap());
    assert!(matches!(refs.acquire_batch(&first,&[item(2)]),Err(DataFlowError::Exhausted(_))));
    assert!(matches!(refs.acquire_batch(&second,&[item(1)]),Err(DataFlowError::Exhausted(_))));
    assert_eq!(refs.held_references(),2);
    second.cancel();refs.release_request(a.0,2).unwrap();
    drop(refs.acquire_batch(&first,&[item(2)]).unwrap());
    first.cancel();refs.release_request(a.0,1).unwrap();
    assert_eq!(refs.held_references(),0);
}

#[test]
#[ignore = "local request-prefix benchmark; run without model CI"]
fn common_prefix_install_benchmark() {
    let backend=Arc::new(LocalTransport::default());let mut groups=Vec::new();
    for component in 0..16 {
        let group=(0..376).map(|id| {let mut v=item(id);v.0.component=format!("component-{component}").into();v.1.location.pool=v.0.component.to_string();v}).collect::<Vec<_>>();
        backend.register_location(group[0].1.location.clone(),376,8).unwrap();groups.push(group);
    }
    let store=Arc::new(ReplicaStore::new(backend));for (page,key) in groups.iter().flatten() {drop(omni_native_runtime::task::block_on(store.initialize(page,key,&[7;8])).unwrap());}
    let refs=GlobalRequestRefs::new_with_reference_limit(1,16,65536,store.clone()).unwrap();let owner=owner(&refs,1);
    for concurrency in [1,8] {for trial in 0..3 {
        let barrier=Barrier::new(concurrency);
        let elapsed=std::thread::scope(|threads| {
            let mut jobs=Vec::new();
            for index in 0..concurrency {
                let refs=&refs;let groups=&groups;let store=&store;let owner=&owner;let barrier=&barrier;
                jobs.push(threads.spawn(move || {
                    let request=scope(owner,(index+1) as u64);request.bind_session(&format!("trial-{trial}-request-{index}")).unwrap();
                    let sources=groups.iter().flatten().map(|(p,k)|((p.clone(),k.clone()),Arc::new(store.acquire(p,k).unwrap()))).collect();
                    barrier.wait();let started=std::time::Instant::now();
                    assert_eq!(refs.acquire_common_prefix_with_sources(&request,groups,&sources).unwrap(),376);
                    let elapsed=started.elapsed().as_secs_f64()*1000.0;
                    let items=groups.iter().flatten().cloned().collect::<Vec<_>>();
                    let handle=refs.owner(owner.0).unwrap();
                    let began=std::time::Instant::now();
                    let prepared=refs.prepare_reads_from(&handle,&request,&items,None,None).unwrap();
                    eprintln!("prefix_reuse concurrency={concurrency} trial={trial} elapsed_ms={:.3}",began.elapsed().as_secs_f64()*1000.0);
                    assert_eq!(prepared.entries.len(),items.len());
                    assert!(prepared.entries.values().all(|(_,reader)|matches!(reader,Some(PreparedReader::Held(_)))));
                    drop(prepared);
                    request.cancel();refs.release_request(owner.0,request.request()).unwrap();elapsed
                }));
            }
            jobs.into_iter().map(|job|job.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(refs.held_references(),0);
        eprintln!("prefix_install concurrency={concurrency} trial={trial} mean_ms={:.3}",elapsed.iter().sum::<f64>()/elapsed.len() as f64);
    }}
    for (p,_) in groups.iter().flatten() {assert_eq!(store.snapshot(p).unwrap()[0].readers,0);}
}

#[test]
fn racing_prepared_readers_keep_physical_pins_until_after_owner_unlock() {
    let (refs,store)=fixture(16,true);let token=owner(&refs,1);let request=scope(&token,1);
    let owner=refs.owner(token.0).unwrap();
    let items=[item(1)];
    let mut first=refs.prepare_reads(&owner,&request,&items,None).unwrap().into_install();
    let mut second=refs.prepare_reads(&owner,&request,&items,None).unwrap().into_install();
    assert_eq!(readers(&store,1),2);
    let mut held=owner.lock();
    let a=refs.install_reads(&mut held,&request,&mut first).unwrap();
    let b=refs.install_reads(&mut held,&request,&mut second).unwrap();
    assert!(Arc::ptr_eq(&a[0],&b[0]));assert_eq!(refs.held_references(),1);
    assert_eq!(readers(&store,1),2,"losing preparation must not drop its pin inside the owner lock");
    drop(held);drop(first);drop(second);
    assert_eq!(readers(&store,1),1);
    request.cancel();refs.release_request(token.0,1).unwrap();
    assert_eq!(a[0].read().unwrap(),vec![1;8]);
    drop(a);drop(b);assert_eq!(refs.held_references(),0);assert_eq!(readers(&store,1),0);
}

#[test]
fn borrowed_prefix_slices_install_only_the_selected_range() { omni_native_runtime::task::block_on(async {
    let (refs,store)=fixture(8,true);let token=owner(&refs,1);let request=scope(&token,1);
    let group=vec![item(1),item(2)];
    let sources=group.iter().map(|(p,k)|((p.clone(),k.clone()),Arc::new(store.acquire(p,k).unwrap()))).collect();
    assert_eq!(refs.acquire_common_prefix_with_sources(&request,&[&group[..1]],&sources).unwrap(),1);
    assert_eq!(refs.held_references(),1);
    assert_eq!(refs.borrow_batch(&request,&[item(1)]).unwrap()[0].read().unwrap(),vec![1;8]);
    assert!(refs.borrow_batch(&request,&[item(2)]).is_err());
    drop(sources);assert_eq!(readers(&store,1),1);assert_eq!(readers(&store,2),0);
    request.cancel();refs.release_request(token.0,1).unwrap();
    assert_eq!(refs.held_references(),0);assert_eq!(readers(&store,1),0);
}) }

#[test]
#[ignore = "local descriptor projection ABBA; run without model CI"]
fn prefix_descriptor_projection_abba() {
    let groups=(0..16).map(|component|(0..376).map(|id| {
        let mut row=item(id);row.0.component=format!("component-{component}").into();
        row.1.location.pool=row.0.component.to_string();row
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    for round in 0..3 {
        let mut times=[0.0;4];
        for (phase,borrowed) in [false,true,true,false].into_iter().enumerate() {
            let started=std::time::Instant::now();
            for _ in 0..100 {
                if borrowed {
                    std::hint::black_box(groups.iter().map(|g|g.as_slice()).collect::<Vec<_>>());
                } else {
                    std::hint::black_box(groups.iter().map(|g|g[..].to_vec()).collect::<Vec<_>>());
                }
            }
            times[phase]=started.elapsed().as_secs_f64()*1000.0/100.0;
        }
        eprintln!("prefix_projection round={round} owned_ms={:.6} borrowed_ms={:.6}",(times[0]+times[3])/2.0,(times[1]+times[2])/2.0);
    }
}

#[test]
fn native_host_reader_cancel_keeps_replica_until_physical_close() { omni_native_runtime::task::block_on(async {
    use crate::memory::{ImportedHostRead, ProducerOutcome};
    use std::{os::unix::net::UnixStream,task::Poll};
    let (refs,store)=fixture(4,true);let a=owner(&refs,1);let request=scope(&a,1);
    let mut read=refs.prepare_native_read(&request,&[item(1)]).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let mut imported=unsafe {ImportedHostRead::open(read.export_host(server).unwrap(),client).unwrap()};
    request.cancel();refs.release_request(a.0,1).unwrap();
    assert_eq!(read.poll(),Poll::Pending);
    assert!(store.evict(&item(1).0,&item(1).1).await.is_err());
    unsafe {
        assert_eq!(*(imported.views().unwrap()[0].address as *const u8),1);
        imported.close().unwrap();
    }
    assert_eq!(crate::memory::await_poll(||read.poll()),ProducerOutcome::Cancelled);
    drop(read);
    store.evict(&item(1).0,&item(1).1).await.unwrap();
}) }

#[test]
fn relinquished_match_pages_preserve_selected_prefix_other_owners_and_borrowed_readers() {
    omni_native_runtime::task::block_on(async {
        let (refs,store)=fixture(8,true);let a=owner(&refs,1);let b=owner(&refs,2);
        let request=scope(&a,1);let other=scope(&b,1);
        refs.acquire_batch(&request,&[item(1),item(2),item(3)]).unwrap();
        refs.acquire_batch(&other,&[item(3)]).unwrap();
        let borrowed=refs.borrow_batch(&request,&[item(2)]).unwrap();
        assert_eq!(refs.release_batch(&request,&[item(2),item(3)]).unwrap(),2);
        assert_eq!(refs.release_batch(&request,&[item(2),item(3)]).unwrap(),0);
        assert_eq!(refs.borrow_batch(&request,&[item(1)]).unwrap()[0].read().unwrap(),vec![1;8]);
        assert!(refs.borrow_batch(&request,&[item(2)]).is_err());
        assert_eq!(borrowed[0].read().unwrap(),vec![2;8]);
        assert!(store.evict(&item(2).0,&item(2).1).await.is_err(),"borrowed IO remains pinned");
        assert!(store.evict(&item(3).0,&item(3).1).await.is_err(),"other request remains pinned");
        drop(borrowed);store.evict(&item(2).0,&item(2).1).await.unwrap();
        assert_eq!(refs.held_references(),2);
        request.cancel();assert!(refs.release_batch(&request,&[item(1)]).is_err());
        refs.release_request(a.0,1).unwrap();other.cancel();refs.release_request(b.0,1).unwrap();
        assert_eq!(refs.held_references(),0);
    })
}

#[test]
fn prefix_duplicate_columns_share_one_reference_and_drop_unselected_sources() {
    let (refs,store)=fixture(8,true);let token=owner(&refs,1);let request=scope(&token,1);
    request.bind_session("duplicate-prefix").unwrap();
    let sources=HashMap::from([(item(2),Arc::new(store.acquire(&item(2).0,&item(2).1).unwrap()))]);
    let groups=[vec![item(1),item(1),item(99),item(2)],vec![item(1),item(1),item(2),item(3)]];
    assert_eq!(refs.acquire_common_prefix_with_sources(&request,&groups,&sources).unwrap(),2);
    assert_eq!(refs.held_references(),1);
    assert_eq!(readers(&store,1),1);assert_eq!(readers(&store,2),1);assert_eq!(readers(&store,3),0);
    drop(sources);assert_eq!(readers(&store,2),0);
    assert_eq!(refs.acquire_common_prefix(&request,&groups).unwrap(),2);
    assert_eq!(refs.held_references(),1);assert_eq!(readers(&store,1),1);
    let mut invalid=item(3);invalid.0.component="".into();
    assert!(refs.acquire_common_prefix(&request,&[vec![item(99),invalid]]).is_err());
    assert_eq!(refs.held_references(),1);
    request.cancel();refs.release_request(token.0,1).unwrap();
    assert_eq!(refs.held_references(),0);assert_eq!(readers(&store,1),0);
}

#[test]
#[ignore = "resident reference commit benchmark; excludes discovery, RPC and IO"]
fn resident_prefix_commit_benchmark() {
    for pages in [256usize,2048] {
        let backend=Arc::new(LocalTransport::default());
        backend.register_location(item(1).1.location,pages,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend));
        let group=(0..pages as u64).map(item).collect::<Vec<_>>();
        for (page,key) in &group {drop(omni_native_runtime::task::block_on(store.initialize(page,key,&[7;8])).unwrap());}
        for concurrency in [1usize,128] {for trial in 0..4 {
            let refs=GlobalRequestRefs::new_with_reference_limit(1,4,pages*concurrency,store.clone()).unwrap();
            let token=owner(&refs,1);
            let work=(0..concurrency).map(|index| {
                let request=scope(&token,index as u64+1);
                request.bind_session(&format!("resident-{trial}-{index}")).unwrap();
                let sources=group.iter().map(|(p,k)|((p.clone(),k.clone()),Arc::new(store.acquire(p,k).unwrap()))).collect::<HashMap<_,_>>();
                (request,sources)
            }).collect::<Vec<_>>();
            let workers=concurrency.min(4);let barrier=Barrier::new(workers+1);
            let (wall,completed)=std::thread::scope(|threads| {
                let mut jobs=Vec::new();
                for worker in 0..workers {
                    let work=&work;let refs=&refs;let group=&group;let barrier=&barrier;
                    jobs.push(threads.spawn(move || {
                        barrier.wait();let began=std::time::Instant::now();let mut completed=Vec::new();
                        for index in (worker..work.len()).step_by(workers) {
                            let (request,sources)=&work[index];
                            assert_eq!(refs.acquire_common_prefix_with_sources(request,&[group.as_slice()],sources).unwrap(),pages);
                            completed.push(began.elapsed().as_secs_f64()*1000.0);
                        }
                        completed
                    }));
                }
                let began=std::time::Instant::now();barrier.wait();
                let completed=jobs.into_iter().flat_map(|job|job.join().unwrap()).collect::<Vec<_>>();
                (began.elapsed().as_secs_f64()*1000.0,completed)
            });
            assert_eq!(refs.held_references(),pages*concurrency);
            let began=std::time::Instant::now();
            for (request,_) in &work {request.cancel();refs.release_request(token.0,request.request()).unwrap();}
            let release=began.elapsed().as_secs_f64()*1000.0;
            assert_eq!(refs.held_references(),0);drop(work);
            for (page,_) in &group {assert_eq!(store.snapshot(page).unwrap()[0].readers,0);}
            eprintln!("resident_commit pages={pages} concurrency={concurrency} trial={trial} wall_ms={wall:.3} mean_completion_ms={:.3} release_ms={release:.3}",completed.iter().sum::<f64>()/completed.len() as f64);
        }}
    }
}

#[test]
fn batched_reference_retirement_flushes_once_and_late_borrow_wakes_independently() {
    use std::{io::Read,os::unix::net::UnixStream};
    for mode in 0..3 {
        let (refs,store)=fixture(8,true);let owner=owner(&refs,1);let request=scope(&owner,1);
        let mut borrowed=refs.acquire_batch(&request,&[item(1),item(2),item(3)]).unwrap();
        let late=borrowed.pop().unwrap();drop(borrowed);
        let events=store.capacity_events().unwrap();
        let (mut read,write)=UnixStream::pair().unwrap();
        read.set_nonblocking(true).unwrap();write.set_nonblocking(true).unwrap();
        let write=Arc::new(write);events.attach_reactor(&write);
        let before=events.reclaim_ticket(&item(1).1.location).unwrap();
        match mode {
            0=>{assert_eq!(refs.release_batch(&request,&[item(1),item(2),item(3)]).unwrap(),3);},
            1=>{request.cancel();refs.release_request(owner.0,1).unwrap();},
            _=>refs.close_owner(owner.0).unwrap()}
        assert!(!before.unchanged());
        assert_eq!(read.read(&mut [0;32]).unwrap(),1,"one batch wake, mode {mode}");
        assert_eq!(refs.held_references(),1);
        assert_eq!((readers(&store,1),readers(&store,2),readers(&store,3)),(0,0,1));
        assert_eq!(late.read().unwrap(),vec![3;8]);
        let before=events.reclaim_ticket(&item(1).1.location).unwrap();
        drop(late);
        assert!(!before.unchanged());
        assert_eq!(refs.held_references(),0);
        assert_eq!(readers(&store,3),0);
        assert_eq!(read.read(&mut [0;32]).unwrap(),1,"late physical drop still wakes");
        assert_eq!(read.read(&mut [0;32]).unwrap_err().kind(),std::io::ErrorKind::WouldBlock);
    }
}

#[test]
fn prepared_read_table_deduplicates_mixed_sources_and_holds_them_across_cancel() {
    let (refs,store)=fixture(8,true);let a=owner(&refs,1);let request=scope(&a,1);
    refs.acquire_batch(&request,&[item(1)]).unwrap();
    let items=vec![item(2),item(1),item(2),item(1)];
    let owner=refs.owner(a.0).unwrap();
    let prepared=refs.prepare_reads(&owner,&request,&items,Some(8)).unwrap();
    assert_eq!(prepared.entries.len(),2);
    assert_eq!(prepared.get(&item(1)).unwrap().read().unwrap(),vec![1;8]);
    assert_eq!(prepared.get(&item(2)).unwrap().read().unwrap(),vec![2;8]);
    assert_eq!(readers(&store,1),1);assert_eq!(readers(&store,2),1);
    let prepared=prepared.into_install();
    request.cancel();refs.release_request(a.0,1).unwrap();
    assert_eq!(refs.held_references(),1,"prepared reused reader retains the original charge");
    assert_eq!(readers(&store,1),1);assert_eq!(readers(&store,2),1);
    drop(prepared);
    assert_eq!(refs.held_references(),0);
    assert_eq!(readers(&store,1),0);assert_eq!(readers(&store,2),0);
}

#[test]
fn canonical_request_keys_reuse_redecoded_identity_and_ignore_unheld_release() {
    let (refs,store)=fixture(8,true);let a=owner(&refs,1);let request=scope(&a,1);
    let original=item(1);
    let redecoded:PageRef=serde_json::from_slice(&serde_json::to_vec(&original).unwrap()).unwrap();
    assert!(!Arc::ptr_eq(&original.0.parameter,&redecoded.0.parameter));
    let first=refs.acquire_batch(&request,&[original]).unwrap().remove(0);
    let second=refs.acquire_batch(&request,&[redecoded]).unwrap().remove(0);
    assert!(Arc::ptr_eq(&first,&second));assert_eq!(refs.held_references(),1);
    assert_eq!(refs.release_batch(&request,&[item(99)]).unwrap(),0);
    store.collect_empty();assert_eq!(first.read().unwrap(),vec![1;8]);
    assert_eq!(refs.release_batch(&request,&[item(1)]).unwrap(),1);
    assert_eq!(refs.held_references(),1,"escaping borrowers own the charge");
    drop(first);drop(second);assert_eq!(refs.held_references(),0);
}

#[test]
fn canonical_replica_address_is_local_and_never_a_physical_read_grant() {
    let (_,store)=fixture(8,true);let (_,foreign)=fixture(8,true);
    let address=store.resolve_replica(&item(1).0,&item(1).1).unwrap();
    assert!(foreign.acquire_resolved(&address).is_err());
    let reader=store.acquire_resolved(&address).unwrap();
    assert!(address.accepts(&reader));drop(reader);
    omni_native_runtime::task::block_on(store.evict(&item(1).0,&item(1).1)).unwrap();
    assert!(store.acquire_resolved(&address).is_err(),"a locator must not resurrect retired bytes");
    drop(omni_native_runtime::task::block_on(store.initialize(&item(1).0,&item(1).1,&[9;8])).unwrap());
    assert_eq!(store.acquire_resolved(&address).unwrap().read().unwrap(),vec![9;8]);
}

#[test]
fn request_page_snapshot_keeps_direct_readers_and_preserves_unique_sorted_identity() {
    omni_native_runtime::task::block_on(async {
        let backend=Arc::new(LocalTransport::default());
        let mut alias=item(1);alias.1.location.pool="alternate".into();
        backend.register_location(item(1).1.location,4,8).unwrap();
        backend.register_location(alias.1.location.clone(),1,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend));for id in 1..=2 {drop(store.initialize(&item(id).0,&item(id).1,&[id as u8;8]).await.unwrap());}
        drop(store.copy(&alias.0,&item(1).1,&alias.1).await.unwrap());
        let refs=GlobalRequestRefs::new(1,16,store.clone()).unwrap();
        let owner=owner(&refs,1);let request=scope(&owner,1);
        drop(refs.acquire_batch(&request,&[item(2),item(1),alias.clone()]).unwrap());
        let snapshot=refs.request_page_snapshot(&request).unwrap();
        assert_eq!(snapshot.identities().count(),3);
        let expected=refs.request_page_identities_locked(&request).unwrap();
        assert_eq!(expected,vec![item(1).0,item(2).0]);
        assert_eq!(refs.request_page_identities(&request).unwrap(),expected);
        let wrong=scope(&owner,1);assert!(refs.request_page_snapshot(&wrong).is_err());
        request.cancel();refs.release_request(owner.0,1).unwrap();
        assert_eq!(refs.held_references(),3);
        assert!(refs.request_page_snapshot(&request).is_err());
        assert!(store.evict(&alias.0,&alias.1).await.is_err());
        drop(snapshot);assert_eq!(refs.held_references(),0);
        store.evict(&alias.0,&alias.1).await.unwrap();
    });
}
