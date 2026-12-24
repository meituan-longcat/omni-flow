//! Whole-slot retirement and physical ownership regression coverage.
use super::*;
#[cfg(test)]
#[path="../../../tests/support/redis.rs"]
mod eviction_redis_fixture;

#[cfg(test)] mod tests {
    use super::*;
    use crate::{global_param::{local_transport::LocalTransport,metadata::Publication},memory::StorageMedium};
    use std::sync::atomic::{AtomicUsize,Ordering};
    struct RetirementFaults {local:LocalTransport,fault:AtomicUsize,entered:std::sync::atomic::AtomicBool,resume:tokio::sync::Notify}
    impl Transport for RetirementFaults {
        fn allocate_replica(&self,l:&Location,n:usize)->Result<Allocation> {self.local.allocate_replica(l,n)}
        fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.local.write_replica(a,b)}
        fn free_group(&self,a:&[Allocation])->Result<()> {
            match self.fault.load(Ordering::Acquire) {
                2=>panic!("physical free unwound"),
                3=>Err(DataFlowError::Busy("physical pins remain".into())),
                _=>self.local.free_group(a)}
        }
    }
    #[async_trait::async_trait]
    impl ReplicaMetadata for RetirementFaults {
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {
            if self.fault.load(Ordering::Acquire)==1 {panic!("withdrawal unwound");}
            if self.fault.load(Ordering::Acquire)==4 {self.entered.store(true,Ordering::Release);self.resume.notified().await;}
            Ok(())
        }
        async fn withdraw_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
            self.withdraw(&rows[0].0,&rows[0].1,&rows[0].2).await
        }
        async fn publish_requests(&self,r:&[Publication])->Result<Vec<Result<()>>> {
            if self.fault.load(Ordering::Acquire)==3 {panic!("restoration unwound");}
            Ok(r.iter().map(|_|Ok(())).collect())
        }
    }
    #[test]
    fn retirement_unwind_settles_all_claimed_slots_and_unsubmitted_claim_rolls_back() {
        omni_native_runtime::task::block_on(async {
            for count in [1,2] {for fault in 1..=3 {
                let backend=Arc::new(RetirementFaults {local:LocalTransport::default(),fault:AtomicUsize::new(0),entered:std::sync::atomic::AtomicBool::new(false),resume:tokio::sync::Notify::new()});
                let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"retire".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
                backend.local.register_location(key.location.clone(),count,8).unwrap();
                let store=ReplicaStore::with_metadata(backend.clone(),Some(backend.clone()));let pages=(0..count).map(|id|PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:id as u64}).collect::<Vec<_>>();
                for page in &pages {drop(store.initialize(page,&key,&[7;8]).await.unwrap());}
                let members=std::slice::from_ref(&key.location);
                let claim=store.claim_retirement_slots(&pages,&key,members,None).unwrap();
                for page in &pages {assert_eq!(store.page(page,false).unwrap().lock().replicas[&key].phase(),ReplicaPhase::Removing);}
                drop(claim);
                for page in &pages {assert!(store.acquire(page,&key).is_ok(),"unsubmitted claim restores Ready");}
                backend.fault.store(fault,Ordering::Release);
                let error=store.retire_slots_checked(&pages,&key,members,None).await.unwrap_err();
                assert!(matches!(error,DataFlowError::Quarantined(_)),"fault={fault}: {error}");
                for page in &pages {
                    assert_eq!(store.page(page,false).unwrap().lock().replicas[&key].phase(),ReplicaPhase::Quarantined);
                    assert!(store.acquire(page,&key).is_err());
                }
                assert_eq!(backend.local.pool_usage(&key.location).unwrap().available,0);
            }}
        });
    }

    #[test]
    fn retirement_observer_drop_does_not_cancel_or_restore_submitted_claim() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        omni_native_runtime::task::block_on(async {
            let backend=Arc::new(RetirementFaults {local:LocalTransport::default(),fault:AtomicUsize::new(0),
                entered:std::sync::atomic::AtomicBool::new(false),resume:tokio::sync::Notify::new()});
            let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"retire".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            backend.local.register_location(key.location.clone(),1,8).unwrap();
            let store=ReplicaStore::with_metadata(backend.clone(),Some(backend.clone()));let page=PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:1};
            drop(store.initialize(&page,&key,&[7;8]).await.unwrap());
            backend.fault.store(4,Ordering::Release);
            let mut observer=Box::pin(store.evict(&page,&key));
            assert!(matches!(observer.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
            let deadline=std::time::Instant::now()+std::time::Duration::from_secs(5);
            while !backend.entered.load(Ordering::Acquire) {assert!(std::time::Instant::now()<deadline);omni_native_runtime::task::yield_once().await;}
            drop(observer);
            assert_eq!(store.page(&page,false).unwrap().lock().replicas[&key].phase(),ReplicaPhase::Removing);
            assert_eq!(backend.local.pool_usage(&key.location).unwrap().available,0);
            backend.resume.notify_one();
            while !store.snapshot(&page).unwrap().is_empty() {assert!(std::time::Instant::now()<deadline);omni_native_runtime::task::yield_once().await;}
            assert_eq!(backend.local.pool_usage(&key.location).unwrap().available,1);
        });
    }

    struct CountWithdrawals(Arc<AtomicUsize>);
    #[async_trait::async_trait]
impl ReplicaMetadata for CountWithdrawals {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn withdraw_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
            assert_eq!(rows.len(),6);self.0.fetch_add(1,Ordering::Relaxed);Ok(())
        }
        async fn publish_requests(&self,requests:&[Publication])->Result<Vec<Result<()>>> {Ok(requests.iter().map(|_|Ok(())).collect())}
    }
    #[test]
    fn aligned_batch_withdraws_multiple_complete_slots_once_and_preserves_leased_slots() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let location=|pool:&str|Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let locations=[location("left"),location("right")];
        for member in &locations {transport.register_location(member.clone(),8,8).unwrap();}
        transport.bind_aligned_group(&locations).unwrap();
        let allocations=transport.allocate_aligned_group(&locations.iter().map(|location|(location.clone(),8,3)).collect::<Vec<_>>()).unwrap();
        let calls=Arc::new(AtomicUsize::new(0));
        let store=ReplicaStore::with_metadata(transport.clone(),
            Some(Arc::new(CountWithdrawals(calls.clone()))));let page=|id,component:usize|PageIdentity {parameter:"model".into(),revision:"r".into(),schema:"s".into(),
            component:format!("layer{component}").into(),page_id:id};
        let keys=[ReplicaKey {layout:"full".into(),location:locations[0].clone()},
            ReplicaKey {layout:"full".into(),location:locations[1].clone()}];
        let mut rows=Vec::new();
        for component in 0..2 {for id in 0..3 {
            let allocation=allocations[component][id].clone();
            assert!(matches!(transport.write_replica(&allocation,&[id as u8+1;8]),crate::memory::Completion::Complete));
            rows.push((page(id as u64,component),keys[component].clone(),allocation));
        }}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
        let identities=(0..3).map(|id|page(id,0)).collect::<Vec<_>>();
        let lease=store.acquire(&page(1,1),&keys[1]).unwrap();
        assert!(store.retire_slots_checked(&identities,&keys[0],&locations,None).await.is_err());
        assert_eq!(calls.load(Ordering::Relaxed),0);
        assert_eq!(transport.pool_usage(&locations[0]).unwrap().available,5);
        drop(lease);
        // A live request writer retains physical slots without cache readers.
        let retained=transport.retain_allocations(&[allocations[1][1].clone()],&[0]).unwrap();
        assert!(matches!(store.retire_slots_checked(&identities,&keys[0],&locations,None).await,Err(DataFlowError::Busy(_))));
        assert_eq!(calls.load(Ordering::Relaxed),1);
        for (page,key,allocation) in &rows {
            let lease=store.acquire(page,key).expect("safe physical Busy must restore the entire aligned group");
            assert_eq!(lease.allocation(),allocation);
        }
        drop(retained);
        store.retire_slots_checked(&identities,&keys[0],&locations,None).await.unwrap();
        assert_eq!(calls.load(Ordering::Relaxed),2);
        for member in &locations {assert_eq!(transport.pool_usage(member).unwrap().available,8);}
    }) }
    struct AtomicWithdrawal {
        reject: std::sync::atomic::AtomicBool,
        sizes: Mutex<Vec<usize>>}
    #[async_trait::async_trait]
    impl ReplicaMetadata for AtomicWithdrawal {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn publish_requests(&self,r:&[Publication])->Result<Vec<Result<()>>> {Ok(r.iter().map(|_|Ok(())).collect())}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {panic!("expected atomic batch")}
        async fn withdraw_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
            self.sizes.lock().push(rows.len());
            if self.reject.load(Ordering::Relaxed) {Err(DataFlowError::Busy("remote reader".into()))} else {Ok(())}
        }
    }
    #[test]
    fn independent_batch_preserves_readers_and_restores_failed_withdrawal() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"independent".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        transport.register_location(key.location.clone(),129,8).unwrap();
        let metadata=Arc::new(AtomicWithdrawal {reject:std::sync::atomic::AtomicBool::new(true),sizes:Mutex::new(Vec::new())});
        let store=ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone()));let pages=(0..129).map(|page_id|PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id}).collect::<Vec<_>>();
        for page in &pages {drop(store.initialize(page,&key,&[page.page_id as u8;8]).await.unwrap());}
        let reader=store.acquire(&pages[0],&key).unwrap();
        assert!(store.retire_slots_checked(&pages[..128],&key,&[key.location.clone()],None).await.is_err());
        assert!(metadata.sizes.lock().is_empty());
        let protected=std::collections::HashSet::from([pages[0].logical_key()]);
        let mut cursor=store.reclaim_cursor(&key,&[],&protected,false).await.unwrap();
        let candidates=cursor.next_batch(128).await;
        assert_eq!(candidates.len(),128);
        assert!(store.evict_reclaim_batch(&candidates,&key,&[],false).await.is_err());
        assert_eq!(*metadata.sizes.lock(),vec![128]);
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,0);
        for page in &pages {assert_eq!(store.acquire(page,&key).unwrap().read().unwrap(),vec![page.page_id as u8;8]);}
        metadata.reject.store(false,Ordering::Relaxed);
        let allocation=store.acquire(&pages[1],&key).unwrap().allocation().clone();
        let retained=transport.retain_allocations(&[allocation],&[0]).unwrap();
        assert!(matches!(store.evict_reclaim_batch(&candidates,&key,&[],false).await,Err(DataFlowError::Busy(_))));
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,0);
        for page in &pages {assert_eq!(store.acquire(page,&key).unwrap().read().unwrap(),vec![page.page_id as u8;8]);}
        drop(retained);
        store.evict_reclaim_batch(&candidates,&key,&[],false).await.unwrap();
        assert_eq!(*metadata.sizes.lock(),vec![128,128,128]);
        assert_eq!(transport.pool_usage(&key.location).unwrap().available,128);
        assert_eq!(reader.read().unwrap(),vec![0;8]);
        for page in &pages[1..] {assert!(store.acquire(page,&key).is_err());}
        let reused=transport.allocate_replicas(&key.location,8,128).unwrap();
        assert_eq!(reused.len(),128);
        transport.free_replicas(&reused).unwrap();
    })}
    struct FailedRestore(Arc<AtomicUsize>);
    #[async_trait::async_trait]
    impl ReplicaMetadata for FailedRestore {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {unreachable!()}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {unreachable!()}
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {unreachable!()}
        async fn publish_requests(&self,requests:&[Publication])->Result<Vec<Result<()>>> {
            assert_eq!(requests.len(),1);self.0.fetch_add(1,Ordering::Relaxed);
            Ok(vec![Err(DataFlowError::Metadata("restoration ACK lost".into()))])
        }
    }
    #[test]
    fn failed_eviction_restoration_and_unknown_free_remain_quarantined() { omni_native_runtime::task::block_on(async {
        let calls=Arc::new(AtomicUsize::new(0));
        let store=ReplicaStore::with_metadata(Arc::new(LocalTransport::default()),
            Some(Arc::new(FailedRestore(calls.clone()))));
        let (result,phase)=ReplicaStore::recover_busy_eviction(store.metadata.as_ref(),Err(DataFlowError::Busy("live writer".into())),&[]).await;
        assert!(matches!(result,Err(DataFlowError::Quarantined(_))));assert_eq!(phase,ReplicaPhase::Quarantined);
        assert_eq!(calls.load(Ordering::Relaxed),1);
        let (result,phase)=ReplicaStore::recover_busy_eviction(store.metadata.as_ref(),Err(DataFlowError::Quarantined("unknown free".into())),&[]).await;
        assert!(matches!(result,Err(DataFlowError::Quarantined(_))));assert_eq!(phase,ReplicaPhase::Quarantined);
        assert_eq!(calls.load(Ordering::Relaxed),1,"unknown physical completion must never republish");
    }) }
    struct DenyAligned;
    #[async_trait::async_trait]
impl ReplicaMetadata for DenyAligned {
        async fn publish(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {Ok(())}
        async fn withdraw(&self,_:&PageIdentity,_:&ReplicaKey,_:&Allocation)->Result<()> {panic!("aligned withdrawal must be atomic")}
        async fn withdraw_batch(&self,rows:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {
            assert_eq!(rows.len(),2);Err(DataFlowError::Busy("protected aligned slot".into()))
        }
        async fn publish_batch(&self,_:&[(PageIdentity,ReplicaKey,Allocation)])->Result<()> {Ok(())}
        async fn publish_requests(&self,requests:&[Publication])->Result<Vec<Result<()>>> {Ok(requests.iter().map(|_|Ok(())).collect())}
    }
    #[test]
    fn rejected_atomic_withdrawal_restores_all_aligned_components() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let location=|pool:&str|Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let left=location("left");let right=location("right");
        for member in [&left,&right] {transport.register_location(member.clone(),2,8).unwrap();}
        transport.bind_aligned_group(&[left.clone(),right.clone()]).unwrap();
        let allocations=transport.allocate_aligned_group(&[(left.clone(),8,1),(right.clone(),8,1)]).unwrap();
        let store=ReplicaStore::with_metadata(transport.clone(),Some(Arc::new(DenyAligned)));let page=|component:&str|PageIdentity {parameter:"model".into(),revision:"r".into(),schema:"s".into(),component:component.into(),page_id:0};
        let key=|location:Location|ReplicaKey {layout:"full".into(),location};
        let rows=vec![(page("left"),key(left.clone()),allocations[0][0].clone()),(page("right"),key(right.clone()),allocations[1][0].clone())];
        let flat:Vec<_>=allocations.into_iter().flatten().collect();let mut writer=transport.prepare_host_write(&flat).unwrap();writer.retain_completed_pins();
        unsafe {for view in writer.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,1,view.bytes);}writer.finish().unwrap();}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());writer.release_completed_pins();
        assert!(matches!(store.evict(&page("left"),&key(left.clone())).await,Err(DataFlowError::Busy(_))));
        for (identity,key,_) in &rows {
            assert_eq!(store.snapshot(identity).unwrap().iter().find(|entry|entry.key==*key).unwrap().phase,ReplicaPhase::Ready);
        }
        assert_eq!(transport.pool_usage(&left).unwrap().available,1);
        assert_eq!(transport.pool_usage(&right).unwrap().available,1);
    }) }
    #[test] fn last_component_copy_retires_whole_slot_and_partial_adoption_is_rejected() { omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());
        let location=|name:&str|Location {endpoint:"local".into(),epoch:1,pool:name.into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let a=location("layer-a");let b=location("layer-b");let c=location("cpu");
        for l in [&a,&b,&c] {transport.register_location(l.clone(),4,8).unwrap();}
        for l in [&a,&b] {transport.reserve_pool_prefix(l,1).unwrap();}
        transport.bind_aligned_group(&[a.clone(),b.clone()]).unwrap();
        let allocations=transport.allocate_aligned_group(&[(a.clone(),8,1),(b.clone(),8,1)]).unwrap();
        assert_eq!(allocations[0][0].slot,1);assert_eq!(allocations[1][0].slot,1);
        let store=ReplicaStore::new(transport.clone());let page=|component:&str|PageIdentity {parameter:"model".into(),revision:"r".into(),schema:"s".into(),component:component.into(),page_id:1};
        let key=|l:Location|ReplicaKey {layout:"full".into(),location:l};
        let rows=vec![(page("a"),key(a.clone()),allocations[0][0].clone()),(page("b"),key(b.clone()),allocations[1][0].clone())];
        assert!(store.adopt_completed(&rows[..1],||panic!("partial ownership must not transfer")).await.is_err());
        let flat:Vec<_>=allocations.into_iter().flatten().collect();let mut writer=transport.prepare_host_write(&flat).unwrap();writer.retain_completed_pins();
        unsafe {for view in writer.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,19,view.bytes);}writer.finish().unwrap();}
        let leases=store.adopt_completed(&rows,||{}).await.unwrap();writer.release_completed_pins();drop(leases);
        drop(store.copy(&page("a"),&key(a.clone()),&key(c.clone())).await.unwrap());
        let reader=store.acquire(&page("b"),&key(b.clone())).unwrap();
        assert!(matches!(store.evict(&page("a"),&key(a.clone())).await,Err(DataFlowError::Busy(_))));
        assert_eq!(transport.pool_usage(&a).unwrap().available,2);
        assert_eq!(store.snapshot(&page("a")).unwrap().iter().find(|s|s.key.location==a).unwrap().phase,ReplicaPhase::Ready);
        drop(reader);
        // A missing alternative no longer pins the last aligned slot.
        store.evict(&page("b"),&key(b.clone())).await.unwrap();
        assert_eq!(transport.pool_usage(&a).unwrap().available,3);assert_eq!(transport.pool_usage(&b).unwrap().available,3);
        let again=transport.allocate_aligned_group(&[(a,8,3),(b,8,3)]).unwrap();
        assert!(again.iter().flatten().all(|a|a.slot!=0));transport.free_group(&again.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    }) }
}

#[cfg(test)]
#[test]
#[ignore = "requires isolated redis-server; run explicitly with REDIS_SERVER_BIN"]
fn busy_aligned_eviction_restores_all_replicas_of_one_logical_page() {
    omni_native_runtime::task::block_on(async {
        use crate::global_param::{local_transport::LocalTransport,metadata::redis::{RedisMetadata,PublishedReplica}};
        let server=eviction_redis_fixture::Server::new();
        let meta=Arc::new(RedisMetadata::new(&server.url,"busy-aligned-replicas",4,std::time::Duration::from_secs(2)).unwrap());
        let page=PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s1".into(),component:"kv".into(),page_id:1};
        meta.configure(&page,vec!["a".into()],vec![vec!["a".into()]]).await.unwrap();
        meta.heartbeat(&page,"local",1,60_000).await.unwrap();
        let transport=Arc::new(LocalTransport::for_endpoint("local",1).unwrap());
        let keys=["left","right"].map(|pool|ReplicaKey {layout:"a".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}}});
        let locations=keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>();
        for location in &locations {transport.register_location(location.clone(),2,8).unwrap();}
        transport.bind_aligned_group(&locations).unwrap();
        let allocations=transport.allocate_aligned_group(&locations.iter().map(|location|(location.clone(),8,1)).collect::<Vec<_>>()).unwrap();
        let rows=keys.iter().zip(&allocations).map(|(key,allocations)|(page.clone(),key.clone(),allocations[0].clone())).collect::<Vec<_>>();
        let store=ReplicaStore::with_metadata(transport.clone(),Some(meta.clone()));drop(store.adopt_completed(&rows,||{}).await.unwrap());
        let retained=transport.retain_allocations(&[allocations[1][0].clone()],&[0]).unwrap();
        assert!(matches!(store.evict(&page,&keys[0]).await,Err(DataFlowError::Busy(_))),
            "known physical Busy must restore all original descriptors, including shared logical page keys");
        for (identity,key,allocation) in &rows {
            assert_eq!(store.acquire(identity,key).unwrap().allocation(),allocation);
            let descriptor=PublishedReplica::from_allocation(key,allocation).unwrap();
            let lease=meta.acquire(identity,&descriptor).await.unwrap();meta.release(&lease).await.unwrap();
        }
        drop(retained);
        store.evict(&page,&keys[0]).await.unwrap();
        for location in &locations {assert_eq!(transport.pool_usage(location).unwrap().available,2);}
    });
}
