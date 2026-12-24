use super::*;
use crate::{global_param::local_transport::LocalTransport,memory::{Completion,FileDurability,StorageMedium}};

fn identity(page_id:u64,component:usize)->PageIdentity {
    PageIdentity {parameter:"anchor-resource".into(),revision:"r".into(),schema:"s".into(),
        component:format!("field-{component}").into(),page_id}
}
async fn fixture(components:usize,capacity:usize,file:bool)
    ->(ReplicaStore,Arc<LocalTransport>,Vec<ReplicaKey>,tempfile::TempDir) {
    let directory=tempfile::tempdir().unwrap();let transport=Arc::new(LocalTransport::default());
    let keys=(0..components).map(|index|ReplicaKey {layout:"full".into(),location:Location {
        endpoint:"local".into(),epoch:1,pool:format!("pool-{index:03}"),
        storage:if file {StorageMedium::File {volume:"test".into()}}else{StorageMedium::Host {numa:None,pinned:false}}}}).collect::<Vec<_>>();
    for key in &keys {
        if file {transport.register_temporary_file_location(key.location.clone(),directory.path(),capacity,8,FileDurability::SyncData).unwrap();}
        else {transport.register_location(key.location.clone(),capacity,8).unwrap();}
    }
    let locations=keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>();
    transport.bind_aligned_group(&locations).unwrap();
    let store=ReplicaStore::new(transport.clone());let allocations=transport.allocate_aligned_group(&locations.iter().map(|location|(location.clone(),8,capacity)).collect::<Vec<_>>()).unwrap();
    for first in (0..capacity).step_by(64) {
        let mut rows=Vec::new();
        for page in first..capacity.min(first+64) {for (index,key) in keys.iter().enumerate() {
            let allocation=allocations[index][page].clone();
            assert!(matches!(transport.write_replica(&allocation,&[page as u8;8]),Completion::Complete));
            rows.push((identity(page as u64,index),key.clone(),allocation));
        }}
        drop(store.adopt_completed(&rows,||{}).await.unwrap());
    }
    (store,transport,keys,directory)
}

#[test]
fn aligned_target_permutations_share_index_and_preserve_real_guards_and_retirement() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {for components in [2,27] {
            let (store,transport,keys,_directory)=fixture(components,16,file).await;
            let reader=store.acquire(&identity(0,components-1),&keys[components-1]).unwrap();
            let host=store.protect_session_page("guard",&identity(1,components-1)).unwrap();
            let protected=HashSet::from([identity(2,0).logical_key()]);
            for offset in 0..components {
                let order=keys.iter().cycle().skip(offset).take(components).collect::<Vec<_>>();
                store.track_reclaim_targets(order.iter().copied());
                let groups=store.reclaim_target_groups(order.iter().copied());
                assert_eq!(groups.len(),1);assert_eq!(groups[0].0,&keys[0]);
                let actual=store.reclaim_candidates(groups[0].0,&groups[0].1,&protected).await;
                let expected=store.frequency_scan_candidates(groups[0].0,&groups[0].1,&protected,false).await;
                assert_eq!(actual,expected);assert_eq!(actual.len(),13);
            }
            assert_eq!(store.reclaim_indexes.lock().len(),1,"one full target set has one derived index/subscriber");
            let groups=store.reclaim_target_groups(keys.iter());
            let mut cursor=store.reclaim_cursor(groups[0].0,&groups[0].1,&protected,false).await.unwrap();
            let batch=cursor.claim_next_batch(1,&groups[0].1).await;assert!(!batch.is_empty());
            let (_,result)=batch.retire().await;result.unwrap();
            for key in &keys {assert_eq!(transport.pool_usage(&key.location).unwrap().available,1);}
            assert_eq!(reader.read().unwrap(),[0;8]);
            assert!(store.evict(&identity(1,components-1),&keys[components-1]).await.is_err());
            drop(reader);drop(host);
        }}
    });
}

#[test]
fn representative_keeps_supplied_layout_subset_and_independent_order() {
    omni_native_runtime::task::block_on(async {
        let (store,transport,keys,_directory)=fixture(3,4,false).await;
        let subset=store.reclaim_target_groups([&keys[2],&keys[1]].into_iter());
        assert_eq!(subset[0].0,&keys[1]);assert_eq!(subset[0].1.len(),3);
        let different=ReplicaKey {layout:"another-layout".into(),..keys[2].clone()};
        let single=store.reclaim_target_groups([&different].into_iter());
        assert_eq!(single[0].0,&different,"never fabricate a key for an absent member/layout");
        let independent=ReplicaKey {location:Location {pool:"independent".into(),..keys[0].location.clone()},layout:"independent-layout".into()};
        transport.register_location(independent.location.clone(),4,8).unwrap();
        for order in [[&independent,&keys[2],&keys[0]],[&keys[2],&independent,&keys[0]]] {
            let groups=store.reclaim_target_groups(order.into_iter());assert_eq!(groups.len(),2);
            assert_eq!(groups[0].0,if order[0]==&independent {&independent}else{&keys[0]});
            assert!(groups.iter().any(|(key,members)|*key==&independent && members.is_empty()));
        }
    });
}

async fn exercise<const STABLE:bool>(components:usize,capacity:usize)->(f64,usize,usize) {
    let (store,_transport,keys,_directory)=fixture(components,capacity,false).await;
    let locations=keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>();
    let protected=HashSet::new();
    let started=Instant::now();
    for round in 0..components*2 {
        // Real canonical reader acquisition/release invalidates every member.
        // Full views stay policy-equivalent; only redundant anchor selection
        // differs from the original caller's first supplied target.
        for page in 0..capacity.min(64) {for (index,key) in keys.iter().enumerate() {
            drop(store.acquire(&identity(page as u64,index),key).unwrap());
        }}
        let order=keys.iter().cycle().skip(round%components).take(components).collect::<Vec<_>>();
        let anchor=if STABLE {store.reclaim_target_groups(order.iter().copied())[0].0}else{order[0]};
        let cursor=store.reclaim_cursor(anchor,&locations,&protected,false).await.unwrap();
        assert_eq!(cursor.state.lock().await.order.len(),capacity);
    }
    let ms=started.elapsed().as_secs_f64()*1000.;
    let indexes=store.reclaim_indexes.lock();let count=indexes.len();let mut refreshed=0;
    for index in indexes.values() {refreshed+=index.try_lock().unwrap().refreshed_pages;}
    (ms,count,refreshed)
}

#[test]
#[ignore="manual real physical-inventory snapshot A/B; no model latency claim"]
fn single_slot_locator_benchmark() {
    omni_native_runtime::task::block_on(async {
        use std::hint::black_box;
        let (store,_transport,keys,_directory)=fixture(2,1024,false).await;
        let inventory=store.replica_index.lock().get(&keys[0].location).unwrap().inventory.clone();
        for trial in 0..3 {
            let mut samples=[0.,0.];
            for direct in if trial%2==0 {[false,true]}else{[true,false]} {
                let start=Instant::now();
                for _ in 0..100 {for slot in 0..1024 {
                    let row=if direct {inventory.lock().single_locator(slot)} else {
                        let mut rows=inventory.lock().rows.get(&slot).map(|rows|
                            rows.iter().map(|(key,row)|(key.clone(),row.clone())).collect::<Vec<_>>()).unwrap_or_default();
                        if rows.len()==1 {let ((_,key),locator)=rows.pop().unwrap();Some((key,locator))}else{None}
                    };
                    let (key,locator)=row.unwrap();assert_eq!(key.as_ref(),&keys[0]);
                    assert!(locator.page.strong_count()>0);black_box((key,locator));
                }}
                samples[usize::from(direct)]=start.elapsed().as_secs_f64()*1000.;
            }
            eprintln!("SINGLE_SLOT_LOCATOR_BENCH trial={trial} records=102400 vector_ms={:.6} direct_ms={:.6}",samples[0],samples[1]);
        }
    });
}

#[test]
#[ignore="manual production canonical mutation/cursor A/B; no model latency claim"]
fn stable_aligned_anchor_benchmark() {
    omni_native_runtime::task::block_on(async {
        for components in [2,27] {for trial in 0..3 {
            let (old,new)=if trial%2==0 {(exercise::<false>(components,1024).await,exercise::<true>(components,1024).await)}
                else {let new=exercise::<true>(components,1024).await;let old=exercise::<false>(components,1024).await;(old,new)};
            assert_eq!(old.1,components);assert_eq!(new.1,1);
            eprintln!("RECLAIM_ANCHOR_BENCH components={components} trial={trial} rotating_ms={:.6} stable_ms={:.6} rotating_indexes={} stable_indexes={} rotating_refreshed={} stable_refreshed={}",old.0,new.0,old.1,new.1,old.2,new.2);
        }}
    });
}
