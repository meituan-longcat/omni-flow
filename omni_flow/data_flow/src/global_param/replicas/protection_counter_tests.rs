//! Behavioral oracle from legally constructed linear guards, not private-state
//! counter saturation. Frozen map/counter binaries run the same workload below
//! and session_protection_hash_tests::canonical_host_hash_local_cost.
use super::*;
use crate::{global_param::local_transport::LocalTransport,lifecycle::{OwnerToken,RequestScope}};
use std::{collections::BTreeMap,sync::atomic::AtomicBool};

struct Fixture {store:ReplicaStore,key:ReplicaKey,pages:Vec<PageIdentity>,_directory:tempfile::TempDir}
impl Fixture {
    async fn new(file:bool)->Self {
        let directory=tempfile::tempdir().unwrap();let transport=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"counter".into(),
            storage:if file {StorageMedium::File {volume:"fixture".into()}}else{StorageMedium::Host {numa:None,pinned:false}}}};
        if file {transport.register_temporary_file_location(key.location.clone(),directory.path(),3,8,crate::memory::FileDurability::SyncData).unwrap();}
        else {transport.register_location(key.location.clone(),3,8).unwrap();}
        let store=ReplicaStore::new(transport);let pages=(0..3).map(|page_id|PageIdentity {parameter:"counter-resource".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id}).collect::<Vec<_>>();
        for page in &pages {drop(store.initialize(page,&key,&[73;8]).await.unwrap());}
        Self {store,key,pages,_directory:directory}
    }
    fn counts(&self)->Vec<usize> {self.pages.iter().map(|page|self.store.page(page,false).unwrap().lock().protection_count()).collect()}
    async fn retire(&self) {for page in &self.pages {self.store.evict(page,&self.key).await.unwrap();}}
}

#[test]
fn linear_guard_oracle_preserves_same_and_distinct_names_and_diagnostic_totals() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {
            let f=Fixture::new(file).await;
            // Keep the named multiset only in the test oracle. Each admitted
            // element is backed by one original, independently dropped guard.
            let mut expected=vec![BTreeMap::<String,usize>::new();3];
            let mut live=Vec::new();
            for (page,name) in [(0,"same"),(1,"same"),(0,"same"),(0,"other"),(2,"other"),(1,"third")] {
                let guard=f.store.protect_session_page(name,&f.pages[page]).unwrap();
                *expected[page].entry(name.into()).or_default()+=1;live.push(Some((page,name,guard)));
                assert_eq!(f.counts(),expected.iter().map(|names|names.values().sum()).collect::<Vec<usize>>());
            }
            let observed=f.store.inspect_pool_records(&f.key.location,16).await.unwrap();
            assert_eq!(observed["records"]["session_holders"],6);
            assert_eq!(observed["records"]["host_protected_records"],3);
            let capacity=f.store.capacity_events().unwrap().ticket(&f.key.location).unwrap();
            for indices in [vec![2,5],vec![0,4],vec![3,1]] {
                let mut batch=Vec::new();
                for index in indices {let (page,name,guard)=live[index].take().unwrap();
                    let count=expected[page].get_mut(name).unwrap();*count-=1;if *count==0 {expected[page].remove(name);}
                    batch.push(guard);
                }
                SessionPageProtection::release_many(batch);
                assert_eq!(f.counts(),expected.iter().map(|names|names.values().sum()).collect::<Vec<usize>>());
                assert!(capacity.unchanged(),"dropping protection is not a physical free");
            }
            f.retire().await;
        }
    });
}

#[test]
fn arm_boundaries_unwind_without_phantom_protection_or_false_inactive_wakeup() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {for armed in [false,true] {
            let f=Fixture::new(file).await;let events=f.store.capacity_events().unwrap();let before=events.observe();
            let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut guard=SessionPageProtection::inactive(f.store.page(&f.pages[0],false).unwrap(),Some(events.clone()));
                if armed {guard.acquire().unwrap();assert_eq!(f.counts()[0],1);}
                panic!("intentional {}-arm unwind",if armed {"after"}else{"before"});
            }));
            assert!(outcome.is_err());assert_eq!(f.counts(),vec![0,0,0]);
            if armed {assert!(events.observe()>before);}else{assert_eq!(events.observe(),before);}
            f.retire().await;
        }}
    });
}

#[test]
fn failed_arm_and_accept_unwind_keep_original_prefix_and_remaining_guards() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {
            let f=Fixture::new(file).await;
            let resident=f.store.protect_session_page("resident",&f.pages[0]).unwrap();
            let removing=f.store.page(&f.pages[1],false).unwrap();removing.lock().replicas.get_mut(&f.key).unwrap().set_phase(ReplicaPhase::Removing);
            let mut accepted=Vec::new();
            let invalid=PageIdentity {parameter:"".into(),..f.pages[2].clone()};
            assert!(matches!(f.store.protect_session_pages_into("request",vec![f.pages[0].clone(),f.pages[0].clone(),f.pages[1].clone(),invalid],
                |_,guard|accepted.push(guard)),Err(DataFlowError::Busy(_))));
            assert_eq!(f.counts(),vec![3,0,0]);SessionPageProtection::release_many(accepted);assert_eq!(f.counts(),vec![1,0,0]);
            assert!(matches!(f.store.protect_session_pages("provisional",f.pages.iter()),Err(DataFlowError::Busy(_))));
            assert_eq!(f.counts(),vec![1,0,0]);
            removing.lock().replicas.get_mut(&f.key).unwrap().set_phase(ReplicaPhase::Ready);
            let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                f.store.protect_session_pages_into("callback",vec![f.pages[0].clone()],|_,_guard|panic!("accept unwound")).unwrap();
            }));
            assert!(result.is_err());assert_eq!(f.counts(),vec![1,0,0]);drop(resident);f.retire().await;
        }
    });
}

#[test]
fn mixed_owner_release_preserves_real_reader_fences() {
    omni_native_runtime::task::block_on(async {
        let fixtures=[Fixture::new(false).await,Fixture::new(true).await];
        let mut residents=Vec::new();let mut released=Vec::new();let mut readers=Vec::new();
        let events=fixtures.iter().map(|f|f.store.capacity_events().unwrap()).collect::<Vec<_>>();
        for f in &fixtures {
            residents.push(f.store.protect_session_page("retained",&f.pages[0]).unwrap());
            for page in &f.pages {released.push(f.store.protect_session_page("released",page).unwrap());}
            readers.push(f.store.acquire(&f.pages[2],&f.key).unwrap());
        }
        for f in &fixtures {assert_eq!(f.counts(),vec![2,1,1]);assert!(f.store.evict(&f.pages[1],&f.key).await.is_err());}
        let revisions=events.iter().map(|events|events.observe()).collect::<Vec<_>>();
        released.reverse();SessionPageProtection::release_many(released);
        for (index,f) in fixtures.iter().enumerate() {
            assert!(events[index].observe()>revisions[index]);assert_eq!(f.counts(),vec![1,0,0]);
            assert!(f.store.evict(&f.pages[0],&f.key).await.is_err());assert!(f.store.evict(&f.pages[2],&f.key).await.is_err());
            assert_eq!(readers[index].read().unwrap(),vec![73;8]);
        }
        drop(readers);SessionPageProtection::release_many(residents);
        for f in &fixtures {f.retire().await;}
    });
}

#[test]
fn forgotten_guard_keeps_its_original_page_arc_and_protection() {
    // Deliberately leak one small Host guard. This tests the actual forget
    // contract; reclaiming it via fabricated state/raw pointers would invalidate
    // the Arc-based reachability proof. The test process owns this lifetime pin.
    omni_native_runtime::task::block_on(async {
        let f=Fixture::new(false).await;
        let handle=f.store.page(&f.pages[0],false).unwrap();let before=Arc::strong_count(&handle);
        let guard=f.store.protect_session_page("forgotten",&f.pages[0]).unwrap();
        assert_eq!(Arc::strong_count(&handle),before+1);std::mem::forget(guard);
        assert_eq!(Arc::strong_count(&handle),before+1);assert_eq!(f.counts(),vec![1,0,0]);
        assert!(f.store.evict(&f.pages[0],&f.key).await.is_err());
        let observed=f.store.inspect_pool_records(&f.key.location,16).await.unwrap();assert_eq!(observed["records"]["session_holders"],1);
        for page in &f.pages[1..] {f.store.evict(page,&f.key).await.unwrap();}
    });
}

#[test]
fn cancelled_host_cleanup_releases_only_optional_protection_after_real_activation() {
    omni_native_runtime::task::block_on(async {
        for file in [false,true] {
            let Fixture {store,key,pages,_directory}=Fixture::new(file).await;let store=Arc::new(store);
            let metadata=crate::global_param::metadata::redis::RedisMetadata::new_local("counter-cancel").unwrap();
            let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
            let subscriber=crate::global_param::metadata::redis::SessionSubscriber {endpoint:"local".into(),epoch:1,owner:1,request:1,role:"runtime".into(),ipc:"local".into()};
            metadata.heartbeat_mm("local",1,60000).await.unwrap();
            metadata.note_session_pages("session",&scope,&store,pages.iter()).unwrap();
            metadata.activate_session_service("session",&subscriber,&scope,&store,"service").await.unwrap();
            let reader=store.acquire(&pages[0],&key).unwrap();scope.cancel();
            assert!(pages.iter().all(|page|store.page(page,false).unwrap().lock().protection_count()==1));
            assert!(store.evict(&pages[1],&key).await.is_err());
            metadata.refresh_session_hosts().await.unwrap();metadata.cleanup_request_subscriptions().await.unwrap();
            assert!(pages.iter().all(|page|store.page(page,false).unwrap().lock().protection_count()==0));
            assert!(store.evict(&pages[0],&key).await.is_err());assert_eq!(reader.read().unwrap(),vec![73;8]);drop(reader);
            for page in &pages {store.evict(page,&key).await.unwrap();}
        }
    });
}

#[test]
fn activation_and_retry_on_removing_wait_for_transient_replica_removal_and_respect_cancellation() {
    omni_native_runtime::task::block_on(async {
        let Fixture {store,key,pages,_directory}=Fixture::new(false).await;
        let store=Arc::new(store);
        let metadata=crate::global_param::metadata::redis::RedisMetadata::new_local("removing-retry").unwrap();
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let subscriber=crate::global_param::metadata::redis::SessionSubscriber {endpoint:"local".into(),epoch:1,owner:1,request:1,role:"runtime".into(),ipc:"local".into()};
        metadata.heartbeat_mm("local",1,60000).await.unwrap();
        metadata.note_session_pages("session",&scope,&store,pages.iter()).unwrap();
        let removing=store.page(&pages[1],false).unwrap();
        removing.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Removing);
        let release_handle=removing.clone();
        let release_key=key.clone();
        let releaser=std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            release_handle.lock().replicas.get_mut(&release_key).unwrap().set_phase(ReplicaPhase::Ready);
        });
        metadata.activate_session_service("session",&subscriber,&scope,&store,"service").await.unwrap();
        releaser.join().unwrap();
        assert!(pages.iter().all(|page|store.page(page,false).unwrap().lock().protection_count()==1));

        // Cancelled scope must abort promptly instead of waiting indefinitely on Removing.
        let cancelled_scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:2},2,Arc::new(AtomicBool::new(false))));
        removing.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Removing);
        let cancel_target=cancelled_scope.clone();
        let canceller=std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            cancel_target.cancel();
        });
        let events=store.capacity_events();
        let res=SessionPageProtection::retry_on_removing(&cancelled_scope,events.as_ref(),|| {
            store.protect_session_page("cancelled",&pages[1])
        }).await;
        canceller.join().unwrap();
        assert!(matches!(res,Err(DataFlowError::Cancelled)));
        removing.lock().replicas.get_mut(&key).unwrap().set_phase(ReplicaPhase::Ready);
    });
}
