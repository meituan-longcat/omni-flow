//! Isolate canonical Ready checks, demand heat and subscribed invalidation.
//! The deferred variant is a test-only hypothesis, not a production API.
use super::*;
use crate::{global_param::local_transport::LocalTransport, memory::{Completion,Location,StorageMedium}};
use std::{hint::black_box,sync::Barrier,time::Instant};

// Exact pre-optimization body, used only for a same-binary local comparison.
fn record_original(lease:&ReplicaLease)->Result<()> {
    let mut page=lease.page.lock();
    let entry=page.replicas.get_mut(&lease.key).filter(|entry|
        entry.phase()==ReplicaPhase::Ready && entry.owns(lease.references())
            && entry.allocation.as_ref()==Some(&lease.allocation))
        .ok_or_else(||DataFlowError::Stale("demand reader incarnation changed".into()))?;
    entry.record_access();Ok(())
}

// Preserve each original canonical check and access update. Only derived
// invalidations are collected by the existing ChangeBatch. The fixture keeps
// every original physical lease alive until this collector has flushed.
fn record_deferred(lease:&ReplicaLease,changes:&mut reclaim::ChangeBatch)->Result<()> {
    let mut page=lease.page.lock();
    let result=match page.replicas.get_mut(&lease.key).filter(|entry|
        entry.phase()==ReplicaPhase::Ready && entry.owns(lease.references())
            && entry.allocation.as_ref()==Some(&lease.allocation)) {
        Some(entry)=>{entry.record_access();Ok(())},
        None=>Err(DataFlowError::Stale("demand reader incarnation changed".into()))};
    if page.changed {
        for entry in page.state.replicas.values() {
            let membership=&entry._scan_membership;
            if let Some(previous)=membership.update_allocation(entry.allocation.as_deref()) {changes.record(&membership.changes,previous);}
            if let Some(slot)=membership.slot.get() {changes.record(&membership.changes,slot);}
        }
        page.changed=false;
    }
    drop(page);result
}

struct Fixture {store:Arc<ReplicaStore>,leases:Vec<ReplicaLease>,backend:Arc<LocalTransport>,_directory:Option<tempfile::TempDir>}
impl Fixture {
    async fn new(subscribed:bool)->Self {
        Self::geometry(subscribed,27,960,false).await
    }
    async fn geometry(subscribed:bool,width:usize,pages:usize,file:bool)->Self {
        let backend=Arc::new(LocalTransport::default());
        let directory=file.then(||tempfile::tempdir().unwrap());
        let keys=(0..width).map(|component|ReplicaKey {layout:"full".into(),location:Location {
            endpoint:"local".into(),epoch:1,pool:format!("field-{component}"),
            storage:if file {StorageMedium::File {volume:"test".into()}}
                else {StorageMedium::Host {numa:None,pinned:false}}}}).collect::<Vec<_>>();
        for key in &keys {
            if let Some(directory)=&directory {
                backend.register_temporary_file_location(key.location.clone(),directory.path(),pages+4,8,
                    crate::memory::FileDurability::SyncData).unwrap();
            } else {backend.register_location(key.location.clone(),pages+4,8).unwrap();}
        }
        backend.bind_aligned_group(&keys.iter().map(|key|key.location.clone()).collect::<Vec<_>>()).unwrap();
        let store=Arc::new(ReplicaStore::new(backend.clone()));let requests=keys.iter().map(|key|(key.location.clone(),8,pages)).collect::<Vec<_>>();
        let allocations=backend.allocate_aligned_group(&requests).unwrap();let mut rows=Vec::new();
        for (component,(key,allocations)) in keys.iter().zip(allocations).enumerate() {
            for (page_id,allocation) in allocations.into_iter().enumerate() {
                assert!(matches!(backend.write_replica(&allocation,&[7;8]),Completion::Complete));
                rows.push((PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),
                    component:format!("field-{component}").into(),page_id:page_id as u64},key.clone(),allocation));
            }
        }
        let leases=store.adopt_completed(&rows,||{}).await.unwrap();
        if subscribed {
            // The real allocation-success hook registers all component pool
            // changes with the same aligned reclaim index/pending slot set.
            store.track_reclaim_targets(keys.iter());
            assert_eq!(store.reclaim_indexes.lock().len(),1);
            store.maintain_reclaim_indexes().await;
        } else {assert!(store.reclaim_indexes.lock().is_empty());}
        Self {store,leases,backend,_directory:directory}
    }
}

#[test]
#[ignore="explicit canonical Ready/demand/subscribed-invalidation phase micro"]
fn ready_demand_notification_local_cost() {
    let concurrency=std::env::var("READY_BENCH_CONCURRENCY").map(|value|value.parse::<usize>().unwrap()).unwrap_or(1);
    assert!((1..=128).contains(&concurrency));
    for subscribed in [false,true] {
        let fixture=omni_native_runtime::task::block_on(Fixture::new(subscribed));
        for round in 0..7 {
            let phases=if round%2==0 {[0,1,2,3]} else {[3,2,1,0]};
            for phase in phases {
                omni_native_runtime::task::block_on(fixture.store.maintain_reclaim_indexes());
                let barrier=Barrier::new(concurrency);
                let (cpu,wall)=std::thread::scope(|threads| {
                    let tasks=(0..concurrency).map(|_| {
                        let barrier=&barrier;let leases=&fixture.leases;
                        threads.spawn(move || {
                            barrier.wait();let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
                            let mut changes=reclaim::ChangeBatch::default();
                            for lease in leases {
                                match phase {0=>black_box(lease.validate_read()).unwrap(),
                                    1=>black_box(record_original(lease)).unwrap(),
                                    2=>black_box(record_deferred(lease,&mut changes)).unwrap(),
                                    _=>black_box(lease.record_demand()).unwrap()}
                            }
                            drop(changes); // Include all derived notification work.
                            ((crate::util::thread_cpu_ns()-cpu) as f64/1e6,began.elapsed().as_secs_f64()*1000.)
                        })
                    }).collect::<Vec<_>>();
                    tasks.into_iter().map(|task|task.join().unwrap()).fold((0.,0.),|(c,w),(cpu,wall)|(c+cpu,w+wall))
                });
                eprintln!("ready_demand subscribed={subscribed} concurrency={concurrency} round={round} phase={phase} rows={} cpu_ms={:.6} task_wall_ms={:.6}",fixture.leases.len(),cpu/concurrency as f64,wall/concurrency as f64);
            }
        }
        for lease in [&fixture.leases[0],fixture.leases.last().unwrap()] {
            lease.validate_read().unwrap();assert_eq!(lease.read().unwrap(),[7;8]);
        }
    }
}

// Compare the actual incremental ordering with the independently rebuilt
// canonical scan, including while a component prevents the aligned slot from
// being reclaimable and after its last physical pin has been released.
async fn compare_index(store:&ReplicaStore,key:&ReplicaKey)->Vec<PageIdentity> {
    let protected=std::collections::HashSet::new();
    let members=store.aligned_locations(&key.location).unwrap();
    let indexed=store.reclaim_candidates(key,&members,&protected).await;
    let scanned=store.frequency_scan_candidates(key,&members,&protected,false).await;
    assert_eq!(indexed,scanned);indexed
}

#[test]
fn pinned_demand_heat_crosses_epochs_without_changing_reclaim_eligibility() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {
            let Fixture {store,mut leases,_directory,..}=Fixture::geometry(true,3,3,file).await;
            let pinned=leases.remove(0);let identity=pinned.page.identity.clone();let key=(*pinned.key).clone();
            let other=leases.iter().find(|lease|lease.page.identity.page_id!=identity.page_id).unwrap().page.identity.clone();
            drop(leases);
            assert!(!compare_index(&store,&key).await.contains(&identity));
            let before=pinned.page.lock().replicas[&key].effective_touched();
            let clock=store.replica_index.lock()[&key.location].changes.clone();let epoch=clock.epoch();
            for _ in 0..10000 {pinned.record_demand().unwrap();}
            assert!(clock.epoch()>=epoch+10,"every demand still advances canonical frequency aging");
            assert!(pinned.page.lock().replicas[&key].effective_touched()>before);
            assert!(!compare_index(&store,&key).await.contains(&identity));
            assert!(compare_index(&store,&key).await.contains(&other));
            assert_eq!(pinned.read().unwrap(),[7;8]);
            drop(pinned);
            let idle=compare_index(&store,&key).await;
            assert_eq!(idle.last(),Some(&identity),"last physical pin exposes current demand heat");
            drop(_directory);
        }
    });
}

#[test]
fn first_reclaim_subscription_races_pinned_heat_without_missing_final_release() {
    omni_native_runtime::task::block_on(async {
        let Fixture {store,leases,_directory,..}=Fixture::geometry(false,3,8,false).await;
        let key=(*leases[0].key).clone();
        let barrier=Barrier::new(2);
        std::thread::scope(|threads| {
            let barrier_ref=&barrier;
            let demand=threads.spawn(|| {
                barrier_ref.wait();
                for _ in 0..128 {for lease in &leases {lease.record_demand().unwrap();}}
            });
            barrier.wait();store.track_reclaim_targets(std::iter::once(&key));
            demand.join().unwrap();
        });
        assert!(compare_index(&store,&key).await.is_empty());
        drop(leases);assert_eq!(compare_index(&store,&key).await.len(),8);
    });
}

#[test]
fn pinned_heat_keeps_other_layout_backup_and_stale_incarnation_checks() {
    omni_native_runtime::task::block_on(async {
        let Fixture {store,leases,backend,_directory}=Fixture::geometry(true,2,3,false).await;
        let pinned=&leases[0];let identity=pinned.page.identity.clone();
        let backup=ReplicaKey {layout:"backup-layout".into(),location:Location {endpoint:"local".into(),epoch:1,
            pool:"backup".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        // A second physical replica may be idle while the original is pinned.
        // Its own heat and eligibility are independent of that pinned demand.
        backend.register_location(backup.location.clone(),4,8).unwrap();
        // Distinct layouts cannot use copy, and initialize is first-replica
        // only. Adopt the real independent producer after its completed IO.
        let allocation=backend.allocate_replica(&backup.location,8).unwrap();
        assert!(matches!(backend.write_replica(&allocation,&[7;8]),Completion::Complete));
        drop(store.adopt_completed(&[(identity.clone(),backup.clone(),allocation)],||{}).await.unwrap());
        let before=compare_index(&store,&backup).await;
        for _ in 0..1000 {pinned.record_demand().unwrap();}
        assert_eq!(compare_index(&store,&backup).await,before);
        let touched=pinned.page.lock().replicas[&pinned.key].effective_touched();
        {let mut page=pinned.page.lock();page.replicas.get_mut(&pinned.key).unwrap().set_phase(ReplicaPhase::Quarantined);}
        assert!(matches!(pinned.record_demand(),Err(DataFlowError::Stale(_))));
        assert_eq!(pinned.page.lock().replicas[&pinned.key].effective_touched(),touched);
        assert!(pinned.read().is_err());
        {let mut page=pinned.page.lock();page.replicas.get_mut(&pinned.key).unwrap().set_phase(ReplicaPhase::Ready);}
        pinned.record_demand().unwrap();drop(leases);
        assert_eq!(compare_index(&store,&backup).await,before);
    });
}

#[test]
fn source_locator_peek_rechecks_current_publication_and_store_authority() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {
            let f=Fixture::geometry(false,2,3,file).await;let source=&f.leases[0];
            let identity=&source.page.identity;let key=&source.key;
            let same=|| {
                let original=f.store.ready_bytes(identity,key);let retained=f.store.ready_bytes_from_source(identity,key,source);
                assert_eq!(original.as_ref().map(|n|*n).map_err(ToString::to_string),retained.as_ref().map(|n|*n).map_err(ToString::to_string));retained
            };
            assert_eq!(same().unwrap(),8);assert_eq!(f.store.collect_empty(),0);
            {let mut page=source.page.lock();page.replicas.get_mut(key).unwrap().set_phase(ReplicaPhase::Quarantined);}
            assert!(matches!(same(),Err(DataFlowError::Busy(_))));
            {let mut page=source.page.lock();let entry=page.replicas.get_mut(key).unwrap();entry.set_phase(ReplicaPhase::Ready);
                entry.set_publication_owner(Some(adoption::PublicationOwner::unpublished(Vec::new())));}
            assert!(matches!(same(),Err(DataFlowError::Busy(_))),"physical Ready is not committed publication");
            {source.page.lock().replicas.get_mut(key).unwrap().set_publication_owner(None);}
            assert_eq!(same().unwrap(),8);
            let other=ReplicaStore::new(f.backend.clone());
            assert!(matches!(other.ready_bytes_from_source(identity,key,source),Err(DataFlowError::Stale(_))));
            let mut wrong=identity.clone();wrong.schema="wrong".into();
            assert!(matches!(f.store.ready_bytes_from_source(&wrong,key,source),Err(DataFlowError::Stale(_))));
            let mut wrong_key=(**key).clone();wrong_key.layout="other-layout".into();
            assert!(matches!(f.store.ready_bytes_from_source(identity,&wrong_key,source),Err(DataFlowError::Stale(_))));
        }
    });
}

#[test]
fn source_locator_shared_key_keeps_value_equality_and_multiple_replica_lookup() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {
            let f=Fixture::geometry(false,2,3,file).await;let source=&f.leases[0];
            let identity=&source.page.identity;let key=&source.key;
            // Key storage can change without changing its value or the Entry.
            // Sharing a key is an optional equality shortcut, never identity.
            {let mut page=source.page.lock();let entry=page.replicas.remove(key).unwrap();
                page.replicas.insert(Arc::new((**key).clone()),entry);}
            assert_eq!(f.store.ready_bytes_from_source(identity,key,source).unwrap(),8);
            let mut backup=(**key).clone();backup.layout="independent-backup".into();
            backup.location.pool="independent-backup".into();
            if let Some(directory)=&f._directory {
                f.backend.register_temporary_file_location(backup.location.clone(),directory.path(),4,8,
                    crate::memory::FileDurability::SyncData).unwrap();
            } else {f.backend.register_location(backup.location.clone(),4,8).unwrap();}
            // A real second replica moves the canonical map to Many. It must
            // neither mask this source nor satisfy a request for the wrong key.
            let allocation=f.backend.allocate_replica(&backup.location,8).unwrap();
            assert!(matches!(f.backend.write_replica(&allocation,&[9;8]),Completion::Complete));
            drop(f.store.adopt_completed(&[(identity.clone(),backup.clone(),allocation)],||{}).await.unwrap());
            assert_eq!(source.page.lock().replicas.len(),2);
            assert_eq!(f.store.ready_bytes_from_source(identity,key,source).unwrap(),8);
            assert!(matches!(f.store.ready_bytes_from_source(identity,&backup,source),Err(DataFlowError::Stale(_))));
            assert_eq!(source.read().unwrap(),[7;8]);
        }
    });
}

#[test]
#[ignore="same source checks and current canonical Ready: borrowed key versus original shared key CPU AB"]
fn source_locator_shared_key_local_cost() {
    let concurrency=std::env::var("SOURCE_KEY_CONCURRENCY").map(|value|value.parse::<usize>().unwrap()).unwrap_or(1);
    assert!((1..=8).contains(&concurrency));
    for (width,pages) in [(2,128),(8,256),(27,960)] {
        let f=omni_native_runtime::task::block_on(Fixture::geometry(false,width,pages,false));
        let inputs=(0..concurrency).map(|_|f.leases.iter().map(|source| {
            // Native plans have independent deserialized namespace/key values.
            (serde_json::from_slice::<PageIdentity>(&serde_json::to_vec(&source.page.identity).unwrap()).unwrap(),
             serde_json::from_slice::<ReplicaKey>(&serde_json::to_vec(&source.key).unwrap()).unwrap())
        }).collect::<Vec<_>>()).collect::<Vec<_>>();
        for round in 0..7 {for shared in if round%2==0 {[false,true]}else{[true,false]} {
            let barrier=Barrier::new(concurrency);
            let results=std::thread::scope(|threads|inputs.iter().map(|inputs| {
                let f=&f;let barrier=&barrier;
                threads.spawn(move || {
                    barrier.wait();let began=Instant::now();let cpu=crate::util::thread_cpu_ns();
                    let mut total=0;
                    for ((identity,key),source) in inputs.iter().zip(&f.leases) {
                        let bytes=if shared {f.store.ready_bytes_from_source(identity,key,source)} else {
                            f.store.check_source_matches(identity,key,source).and_then(|()|ReplicaStore::ready_bytes_on_page(&source.page,key))
                        };
                        total+=black_box(bytes).unwrap();
                    }
                    let cpu=(crate::util::thread_cpu_ns()-cpu) as f64/1e6;
                    let wall=began.elapsed().as_secs_f64()*1000.;assert_eq!(black_box(total),width*pages*8);(cpu,wall)
                })
            }).collect::<Vec<_>>().into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>());
            eprintln!("source_shared_key width={width} pages={pages} concurrency={concurrency} round={round} shared={shared} cpu_ms={:.6} task_wall_ms={:.6}",
                results.iter().map(|v|v.0).sum::<f64>()/concurrency as f64,results.iter().map(|v|v.1).sum::<f64>()/concurrency as f64);
        }}
    }
}
