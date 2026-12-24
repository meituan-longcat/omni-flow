//! Control the drain explicitly to prove bounded steps, not timing-dependent
//! latency assertions. Real IO and blocked-worker behavior live in integration tests.
use std::thread;
use super::*;
use crate::global_param::local_transport::LocalTransport;
use crate::global_param::request_refs::GlobalRequestRefs;
use crate::memory::{Location, StorageMedium};

fn key(pool: &str) -> ReplicaKey {
    ReplicaKey { layout: "full".into(), location: Location { endpoint: "local".into(), epoch: 1,
        pool: pool.into(), storage: StorageMedium::Host { numa: None, pinned: false } } }
}
fn plan(id: u64) -> TransferPlan {
    TransferPlan { page: PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(),
        component: "kv".into(), page_id: id }, source: key("a"), target: key("b"),
        kind: TransferKind::Demand, retire_source: false, queue_timeout: None }
}
fn fixture() -> PhysicalTransfers {
    let backend = Arc::new(LocalTransport::default());
    for pool in ["a", "b"] { backend.register_location(key(pool).location, 4, 8).unwrap(); }
    fixture_with_store(Arc::new(ReplicaStore::new(backend)))
}

struct TestDeferredAllocation {
    scope:Arc<crate::lifecycle::RequestScope>,shared:Arc<Shared>,source:u64,
    plan:crate::global_param::allocation_group::AllocationGroup,
    calls:Arc<std::sync::atomic::AtomicUsize>,fail:bool}
impl DeferredAllocationResolver for TestDeferredAllocation {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"plan":self.plan,"source":self.source,"fail":self.fail}))}
    fn resolve(&self)->Result<crate::global_param::session_allocation::AllocationSubmission> {
        self.calls.fetch_add(1,Ordering::AcqRel);
        let state=self.shared.state.lock();
        let id=requests::operation_job(&state,self.scope.owner(),self.scope.request(),self.source)?;
        assert_eq!(state.jobs[&id].progress(),Progress::Committed,"resolution must follow source completion");
        drop(state);
        if self.fail {return Err(DataFlowError::Invalid("explicit resolver failure".into()));}
        Ok(self.plan.clone().into())
    }
}
struct TestPreparationReceipt {scope:Arc<crate::lifecycle::RequestScope>,shared:Arc<Shared>,after:Vec<u64>,calls:Arc<std::sync::atomic::AtomicUsize>}
impl NativeRequestOperation for TestPreparationReceipt {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"after":self.after}))}
    fn dependencies(&self)->Vec<u64> {self.after.clone()}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {Box::pin(async {
        self.scope.check()?;let state=self.shared.state.lock();
        for operation in &self.after {
            let id=requests::operation_job(&state,self.scope.owner(),self.scope.request(),*operation)?;
            assert_eq!(state.jobs[&id].progress(),Progress::Committed);
        }
        self.calls.fetch_add(1,Ordering::AcqRel);Ok(json!({"ready":true}))
    })}
}
fn deferred_test_plan(pool:&str,scratch_pages:usize)->crate::global_param::allocation_group::AllocationGroup {
    crate::global_param::allocation_plan::AllocationPlan {target:key(pool),page_bytes:8,
        read_pages:vec![].into(),cow_sources:vec![],scratch_pages, cow_copy_bytes: Vec::new()}.into()
}
fn await_preparation_terminal(scheduler:&PhysicalTransfers,owner:OwnerToken,request:u64,operation:u64)->TransferStatus {
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let report=scheduler.poll_request(owner,request).unwrap().into_iter().find(|report|report.operation==operation).unwrap();
        if report.status.has_result() {return report.status;}
        assert!(Instant::now()<deadline,"single-worker resource preparation stalled");
        thread::sleep(Duration::from_millis(1));
    }
}
#[test]
fn deferred_preparation_single_worker_requeues_same_job_before_real_allocation() {
    let _identity_parity=deferred_allocation::IdentityParityGuard::new();
    use crate::global_param::request_refs::GlobalRequestRefs;
    let setup=fixture();
    let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));let receipts=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let submit=|receipt_operation,fail|scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty)],refs.clone(),
        vec![DeferredPreparationAllocation {operation:2,resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),shared:scheduler.shared.clone(),source:1,
            plan:deferred_test_plan("b",1),calls:calls.clone(),fail})}],vec![],vec![],None,receipt_operation,
        Arc::new(TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),after:vec![2],calls:receipts.clone()}));
    let admitted=submit(3,false).unwrap();assert_eq!(admitted.len(),3);
    let original_id={let state=scheduler.shared.state.lock();requests::operation_job(&state,owner,1,2).unwrap()};
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,3),TransferStatus::NativeOperation {..}));
    {
        let state=scheduler.shared.state.lock();let id=requests::operation_job(&state,owner,1,2).unwrap();assert_eq!(id,original_id);
        let job=&state.jobs[&id];assert_eq!(job.allocation_pools.as_ref(),&[key("b").location]);
        assert_eq!(job.allocation_write_needs.as_deref(),Some(&[(key("b").location,8,1)][..]));
        assert!(Arc::ptr_eq(job.allocation_scope.as_ref().unwrap(),&scope));
        assert!(matches!(job.status(),TransferStatus::Prepared {..}));assert_eq!(state.jobs.len(),3);
    }
    submit(3,false).unwrap();assert!(submit(4,false).is_err());
    assert!(submit(3,true).is_err(),"changed resolver declaration must fail before replay or execution");
    submit(3,false).unwrap();
    assert_eq!(calls.load(Ordering::Acquire),1);assert_eq!(receipts.load(Ordering::Acquire),1);
    scheduler.release_prepared_allocation(owner,1,2,&refs).unwrap();
}
#[test]
fn deferred_preparation_failure_rejects_receipt_and_readonly_needs_no_allocation() {
    let _identity_parity=deferred_allocation::IdentityParityGuard::new();
    use crate::global_param::request_refs::GlobalRequestRefs;
    let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap();let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    for (request,fail,readonly) in [(1,true,false),(2,false,true),(3,false,false)] {
        let scope=scheduler.request_scopes(&[(owner,request)]).unwrap().remove(0);let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let receipt_calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let allocations=if readonly {vec![]}else{vec![DeferredPreparationAllocation {operation:2,resolver:Arc::new(TestDeferredAllocation {
            scope:scope.clone(),shared:scheduler.shared.clone(),source:1,plan:deferred_test_plan("b",if request==3 {5}else{1}),calls:calls.clone(),fail})}]};
        scheduler.submit_resource_preparation(owner,request,vec![(1,PreparationSource::Empty)],refs.clone(),allocations,vec![],vec![],None,3,
            Arc::new(TestPreparationReceipt {scope,shared:scheduler.shared.clone(),after:if readonly {vec![1]}else{vec![2]},calls:receipt_calls.clone()})).unwrap();
        let terminal=await_preparation_terminal(&scheduler,owner,request,3);
        if readonly {assert!(matches!(terminal,TransferStatus::NativeOperation {..}));assert_eq!(receipt_calls.load(Ordering::Acquire),1);}
        else {assert!(matches!(terminal,TransferStatus::Failed {quarantined:false,..}));assert_eq!(receipt_calls.load(Ordering::Acquire),0);}
        assert_eq!(calls.load(Ordering::Acquire),usize::from(!readonly));
    }
}
#[test]
fn deferred_preparation_multiple_sources_allocations_and_existing_type_validation() {
    let _identity_parity=deferred_allocation::IdentityParityGuard::new();
    use crate::global_param::{request_refs::GlobalRequestRefs,metadata::redis::RedisMetadata};
    let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap();let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let metadata=Arc::new(RedisMetadata::new("redis://127.0.0.1:1/","preparation-local",1,Duration::from_millis(5)).unwrap());
    let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));let receipts=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let allocations=[(3,"a"),(4,"b")].into_iter().map(|(operation,pool)|DeferredPreparationAllocation {operation,
        resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),shared:scheduler.shared.clone(),source:1,
            plan:deferred_test_plan(pool,1),calls:calls.clone(),fail:false})}).collect();
    scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Prefix {templates:vec![(plan(1).page,key("a"))],stripes:None,ids:vec![1],tail_partial_tokens:None,require_complete:false,metadata,materializer:None}),
        (2,PreparationSource::Empty)],refs.clone(),allocations,vec![],vec![],None,5,Arc::new(TestPreparationReceipt {
            scope:scope.clone(),shared:scheduler.shared.clone(),after:vec![3,4],calls:receipts.clone()})).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,5),TransferStatus::NativeOperation {..}));
    assert_eq!(calls.load(Ordering::Acquire),2);assert_eq!(receipts.load(Ordering::Acquire),1);
    let state=scheduler.shared.state.lock();let source2=requests::operation_job(&state,owner,1,2).unwrap();
    assert_eq!(state.jobs[&source2].progress(),Progress::Committed);drop(state);
    let before=scheduler.poll_request(owner,1).unwrap().len();
    // A committed Prefix source is never an ExistingNative receipt, even though
    // both prove their own physical completion.
    assert!(scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::ExistingNative {operation:1})],refs.clone(),vec![],vec![],vec![],None,6,
        Arc::new(TestPreparationReceipt {scope,shared:scheduler.shared.clone(),after:vec![1],calls:receipts})).is_err());
    assert_eq!(scheduler.poll_request(owner,1).unwrap().len(),before);
    for operation in [3,4] {scheduler.release_prepared_allocation(owner,1,operation,&refs).unwrap();}
}
#[test]
fn cancelled_deferred_resolution_does_not_run_or_reserve_slots() {
    use crate::global_param::request_refs::GlobalRequestRefs;
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));let receipt_calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty)],refs,
        vec![DeferredPreparationAllocation {operation:2,resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),shared:scheduler.shared.clone(),source:1,
            plan:deferred_test_plan("b",1),calls:calls.clone(),fail:false})}],vec![],vec![],None,3,
        Arc::new(TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),after:vec![2],calls:receipt_calls.clone()})).unwrap();
    // These are owner/request jobs. The unbound TransferToken cancellation API
    // correctly rejects them; exercise the actual request cancellation contract.
    scheduler.cancel_request(owner,1).unwrap();
    assert!(matches!(scope.check(),Err(DataFlowError::Cancelled)));
    // This fixture has no running workers; drive the original scheduler's
    // cancellation/dependency propagation without launching any physical IO.
    assert!(!matches!(worker::take(&scheduler.shared),Ok(Some(_))));
    assert_eq!(calls.load(Ordering::Acquire),0);assert_eq!(receipt_calls.load(Ordering::Acquire),0);
    assert_eq!(scheduler.shared.store.pool_usage(&key("b").location).unwrap().available,4);
}
struct TestRealizingReceipt {
    scope:Arc<crate::lifecycle::RequestScope>,scheduler:std::sync::Weak<PhysicalTransfers>,
    calls:Arc<std::sync::atomic::AtomicUsize>,fail_after:bool,cancel_before:bool}
impl NativeRequestOperation for TestRealizingReceipt {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"producer":4,"fail_after":self.fail_after,"cancel_before":self.cancel_before}))}
    fn dependencies(&self)->Vec<u64> {vec![2]}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async {
            let scheduler=self.scheduler.upgrade().ok_or(DataFlowError::Stopping)?;
            self.calls.fetch_add(1,Ordering::AcqRel);
            if self.cancel_before {scheduler.cancel_request(self.scope.owner(),self.scope.request())?;}
            scheduler.realize_preparation_producer(self.scope.owner(),self.scope.request(),3,4,ProducerPlan {
                allocation_operation:2,pages:vec![],ranks:vec![crate::global_param::request_refs::RankSelection {
                    participant:crate::global_param::request_refs::RankComponent {rank:0,component:0},branch:0,indices:vec![0]}]})?;
            if self.fail_after {return Err(DataFlowError::Invalid("receipt failure after producer registration".into()));}
            Ok(json!({"producer":4}))
        })
    }
}
#[test]
fn preparation_producer_is_atomic_unsealed_charged_and_replayed_in_original_job() {
    let _identity_parity=deferred_allocation::IdentityParityGuard::new();
    use crate::global_param::request_refs::GlobalRequestRefs;
    let setup=fixture();let scheduler=Arc::new(PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap());
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    for (request,fail_after,cancel_before) in [(1,false,false),(2,true,false),(3,false,true)] {
        let scope=scheduler.request_scopes(&[(owner,request)]).unwrap().remove(0);
        let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));let resolutions=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let submit=||scheduler.submit_resource_preparation(owner,request,vec![(1,PreparationSource::Empty)],refs.clone(),
            vec![DeferredPreparationAllocation {operation:2,resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),
                shared:scheduler.shared.clone(),source:1,plan:deferred_test_plan("b",1),calls:resolutions.clone(),fail:false})}],
            vec![DeferredPreparationProducer {operation:4,allocation_operation:2}],vec![],None,3,
            Arc::new(TestRealizingReceipt {scope:scope.clone(),scheduler:Arc::downgrade(&scheduler),calls:calls.clone(),fail_after,cancel_before}));
        assert_eq!(submit().unwrap().len(),4);
        let original={let state=scheduler.shared.state.lock();requests::operation_job(&state,owner,request,4).unwrap()};
        let receipt=await_preparation_terminal(&scheduler,owner,request,3);
        let mut imported=None;
        if !fail_after && !cancel_before {
            assert!(matches!(receipt,TransferStatus::NativeOperation {cancel_requested:false,..}));
            submit().unwrap();
            let state=scheduler.shared.state.lock();let id=requests::operation_job(&state,owner,request,4).unwrap();
            assert_eq!(id,original);let job=&state.jobs[&id];
            let WorkPlan::Producer(work)=&job.pending.as_ref().unwrap().plan else {panic!("producer not realized");};
            assert!(work.pages.get().is_none());assert!(work.result.get().is_none());
            assert!(!job.releasable());assert_eq!(job.reserved_bytes(),8);
            assert_eq!(state.jobs.values().filter(|job|job.binding.is_some_and(|b|b.owner==owner.id && b.request==request)).count(),4);
            assert_eq!(calls.load(Ordering::Acquire),1);assert_eq!(resolutions.load(Ordering::Acquire),1);
            drop(state);
            let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
            let descriptor=scheduler.export_native_host(owner,request,4,
                crate::global_param::request_refs::RankComponent {rank:0,component:0},server).unwrap();
            imported=Some(unsafe {crate::memory::ImportedHostWrite::open(descriptor,client)}.unwrap());
        }else {assert!(!matches!(receipt,TransferStatus::NativeOperation {cancel_requested:false,..}));}
        scheduler.cancel_request(owner,request).unwrap();
        let released=scheduler.release_request(owner,request).unwrap();
        if let Some(mut imported)=imported {
            assert!(!released,"registered writer cancellation must retain the attached physical fence");
            unsafe {imported.close().unwrap();}
        }
        omni_native_runtime::task::block_on(scheduler.wait_request_released(owner,request)).unwrap();
    }
}
#[test]
fn preparation_producer_id_collision_rejects_whole_batch_before_resolution() {
    use crate::global_param::request_refs::GlobalRequestRefs;
    let scheduler=Arc::new(fixture());let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap());scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    scheduler.submit_owned_native_io(owner,1,4,Arc::new(TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),
        after:vec![],calls:calls.clone()})).unwrap();
    assert!(scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty)],refs,
        vec![DeferredPreparationAllocation {operation:2,resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),shared:scheduler.shared.clone(),
            source:1,plan:deferred_test_plan("b",1),calls:calls.clone(),fail:false})}],
        vec![DeferredPreparationProducer {operation:4,allocation_operation:2}],vec![],None,3,
        Arc::new(TestRealizingReceipt {scope,scheduler:Arc::downgrade(&scheduler),calls:calls.clone(),fail_after:false,cancel_before:false})).is_err());
    assert_eq!(scheduler.poll_request(owner,1).unwrap().iter().map(|r|r.operation).collect::<Vec<_>>(),vec![4]);
    assert_eq!(calls.load(Ordering::Acquire),0);assert_eq!(scheduler.shared.store.pool_usage(&key("b").location).unwrap().available,4);
}
type TestExportedHost=Arc<Mutex<Option<(crate::memory::HostIpcDescriptor,std::os::unix::net::UnixStream)>>>;
struct TestPartialProducerReceipt {
    scope:Arc<crate::lifecycle::RequestScope>,scheduler:std::sync::Weak<PhysicalTransfers>,exported:TestExportedHost}
impl NativeRequestOperation for TestPartialProducerReceipt {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"producers":[4,5],"invalid_second_slot":99}))}
    fn dependencies(&self)->Vec<u64> {vec![2]}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async {
            let scheduler=self.scheduler.upgrade().ok_or(DataFlowError::Stopping)?;
            let participant=crate::global_param::request_refs::RankComponent {rank:0,component:0};
            let plan=|index|ProducerPlan {allocation_operation:2,pages:vec![],ranks:vec![
                crate::global_param::request_refs::RankSelection {participant,branch:0,indices:vec![index]}]};
            scheduler.realize_preparation_producer(self.scope.owner(),self.scope.request(),3,4,plan(0))?;
            // An already-realized sibling can have a real external fence even
            // if a later realization fails. Test that exact lifetime boundary.
            let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
            let descriptor=scheduler.export_native_host(self.scope.owner(),self.scope.request(),4,participant,server)?;
            *self.exported.lock()=Some((descriptor,client));
            scheduler.realize_preparation_producer(self.scope.owner(),self.scope.request(),3,5,plan(99))?;
            Err(DataFlowError::Invalid("invalid second selection unexpectedly accepted".into()))
        })
    }
}
#[test]
fn preparation_partial_producer_failure_preserves_attached_sibling_and_unknown_fence() {
    use crate::global_param::request_refs::GlobalRequestRefs;
    for unknown in [false,true] {
        let setup=fixture();let scheduler=Arc::new(PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
            workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap());
        let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));let exported:TestExportedHost=Arc::new(Mutex::new(None));
        scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty)],refs.clone(),
            vec![DeferredPreparationAllocation {operation:2,resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),shared:scheduler.shared.clone(),
                source:1,plan:deferred_test_plan("b",2),calls,fail:false})}],
            vec![DeferredPreparationProducer {operation:4,allocation_operation:2},DeferredPreparationProducer {operation:5,allocation_operation:2}],vec![],None,3,
            Arc::new(TestPartialProducerReceipt {scope,scheduler:Arc::downgrade(&scheduler),exported:exported.clone()})).unwrap();
        assert!(matches!(await_preparation_terminal(&scheduler,owner,1,3),TransferStatus::Failed {quarantined:false,..}));
        assert!(matches!(await_preparation_terminal(&scheduler,owner,1,5),TransferStatus::Failed {quarantined:false,..}));
        {
            let state=scheduler.shared.state.lock();let id=requests::operation_job(&state,owner,1,4).unwrap();
            assert!(!state.jobs[&id].releasable(),"failed receipt must not discard the realized sibling fence");
            assert_eq!(state.jobs[&id].reserved_bytes(),8);
        }
        assert_eq!(scheduler.shared.store.pool_usage(&key("b").location).unwrap().available,2);
        scheduler.cancel_request(owner,1).unwrap();
        let (descriptor,client)=exported.lock().take().expect("first producer export before second failure");
        if unknown {
            drop(client); // Actual exported host channel EOF without completion.
            assert!(matches!(await_preparation_terminal(&scheduler,owner,1,4),TransferStatus::Failed {quarantined:true,..}));
            assert!(!scheduler.release_request(owner,1).unwrap());
            assert!(scheduler.quarantined_bytes()>=8);
            assert_eq!(refs.private_reserved_pages(),2,"unknown sibling retains its original allocation");
            assert_eq!(scheduler.shared.store.pool_usage(&key("b").location).unwrap().available,2);
        } else {
            let mut imported=unsafe {crate::memory::ImportedHostWrite::open(descriptor,client)}.unwrap();
            assert!(!scheduler.release_request(owner,1).unwrap(),"cancel is not the imported writer completion");
            unsafe {imported.close().unwrap();}
            omni_native_runtime::task::block_on(scheduler.wait_request_released(owner,1)).unwrap();
            assert_eq!(refs.private_reserved_pages(),0);
            assert_eq!(scheduler.shared.store.pool_usage(&key("b").location).unwrap().available,4);
            assert_eq!(scheduler.quarantined_bytes(),0);
        }
    }
}
fn fixture_with_store(store:Arc<ReplicaStore>)->PhysicalTransfers {for id in [1, 2] { drop(omni_native_runtime::task::block_on(store.initialize(&plan(id).page, &key("a"), &[0;8])).unwrap()); }
    let bytes=ByteBudget::new(store.capacity_events().unwrap());
    let runnable_hint=Arc::new(AtomicUsize::new(0));
    let native_obligations_hint=Arc::new(AtomicUsize::new(0));
    let shared = Arc::new(Shared {tier_routes:Mutex::new(None),preload_receiver_capacity:std::sync::OnceLock::new(),peer_sessions:std::sync::OnceLock::new(),peer_page_lookup:std::sync::OnceLock::new(),owner_drain_stats:requests::OwnerDrainStats::default(), native_ready:native_ready::NativeReady::new(store.capacity_events().unwrap(),1024), events: store.capacity_events().unwrap(), store,
        limits: TransferLimits { workers: 1, capacity: 4, reserved_demand: 1, max_records: 1024, max_active_bytes: 32, aging_ms: 1000 },
        state: Mutex::new(State { next_owner: 1, owners: HashMap::new(), requests: 0, closing: VecDeque::new(),preload_sessions:HashMap::new(),preload_receivers:BTreeSet::new(),native_obligations:BTreeSet::new(),native_obligations_hint:Some(native_obligations_hint.clone()),idle_scan:None,idle_scan_fast:None,continuation_deferred:[false;256],multistage_prepares:HashMap::with_hasher(ahash::RandomState::new()),
            next: 1, jobs: HashMap::new(), queue: PendingQueue::with_hint(runnable_hint.clone()), active: 0, progress: None, executing_ids:BTreeSet::new(),bytes,
            background: 0, pages: HashSet::new(), targets: HashMap::new(), stopping: false }), idle_rev_all: AtomicU64::new(u64::MAX), idle_deadline_all_ns: AtomicU64::new(0), idle_rev_fast: AtomicU64::new(u64::MAX), idle_deadline_fast_ns: AtomicU64::new(0), cached_capacity_hint: Mutex::new(None), runnable_hint, native_obligations_hint, stopping_hint: AtomicBool::new(false), progress: Arc::new(TransferProgressMirror::default()), scanning_all: AtomicBool::new(false), scanning_fast: AtomicBool::new(false), scan_bounced_all: AtomicBool::new(false), scan_bounced_fast: AtomicBool::new(false), owner_ready: omni_native_runtime::io::Notify::new() });
    PhysicalTransfers { epoch: 1, shared, tasks:omni_native_runtime::io::AsyncMutex::new(shutdown::TaskDrains::default()) }
}

struct UnwindingCopy {local:Arc<LocalTransport>,fail:AtomicBool,retire:bool}
impl crate::Transport for UnwindingCopy {
    fn capacity_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.local.capacity_events()}
    fn pool_usage(&self,l:&Location)->Result<crate::memory::PoolUsage> {self.local.pool_usage(l)}
    fn allocate_replica(&self,l:&Location,n:usize)->Result<crate::memory::Allocation> {self.local.allocate_replica(l,n)}
    fn allocate_requests(&self,l:&Location,n:usize,c:&[usize])->Result<Vec<Result<Vec<crate::memory::Allocation>>>> {self.local.allocate_requests(l,n,c)}
    fn allocate_group(&self,r:&[(Location,usize,usize)])->Result<Vec<Vec<crate::memory::Allocation>>> {self.local.allocate_group(r)}
    fn write_replica(&self,a:&crate::memory::Allocation,b:&[u8])->crate::memory::Completion {self.local.write_replica(a,b)}
    fn free_group(&self,a:&[crate::memory::Allocation])->Result<()> {
        if self.retire && self.fail.swap(false,Ordering::AcqRel) {panic!("source free unwound");}
        self.local.free_group(a)
    }
    fn copy_replicas_async(self:Arc<Self>,copies:Vec<(crate::memory::Allocation,crate::memory::Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=crate::memory::Completion>+Send>> {
        Box::pin(async move {
            if !self.retire && self.fail.swap(false,Ordering::AcqRel) {panic!("physical copy unwound");}
            self.local.clone().copy_replicas_async(copies).await
        })
    }
    fn transform_replicas(&self,p:&crate::core::layout::BoundPlan,rows:&[crate::memory::LayoutPage])->crate::memory::Completion {
        if self.fail.swap(false,Ordering::AcqRel) {panic!("physical transform unwound");}
        self.local.transform_replicas(p,rows)
    }
}
#[test]
fn copy_and_tier_unwind_quarantine_original_job_and_keep_worker_running() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    use crate::Transport;
    for route in 0..4 {
        let backend=Arc::new(UnwindingCopy {local:Arc::new(LocalTransport::default()),fail:AtomicBool::new(true),retire:route==3});
        for pool in ["a","b"] {backend.local.register_location(key(pool).location,4,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let scheduler=fixture_with_store(store.clone());
        let spec=serde_json::from_value(serde_json::json!({"version":2,"sub_axes":[["k"]],"slice_axes":[["0"]],
            "tensor":{"page_size":1,"mid_shape":[],"post_shape":[8],"dtype":"u8","dummy_prefix_rows":0,"sliding_window":null},
            "codec":{"kind":"l1_block"}})).unwrap();
        store.register_component_layout("full".into(),"kv".into(),spec).unwrap();
        let mut transfer=plan(1);transfer.retire_source=route==3;let reshard=crate::global_param::replicas::ReshardRequest {
            sources:vec![(transfer.page.clone(),transfer.source.clone())],targets:vec![(transfer.page.clone(),transfer.target.clone())]};
        let work_plan=match route {
            0|3=>WorkPlan::Copy(transfer),
            1=>WorkPlan::TierGroup(work::TierGroup {routes:vec![(transfer.source.clone(),transfer.target.clone())],
                source_anchors:vec![transfer.source.clone()],anchor:transfer,merge:Some(reshard),capacity_retry:Mutex::new(None)}),
            _=>WorkPlan::Reshard(reshard)};
        let mut pending=vec![Pending {plan:work_plan,bytes:16,waiting_for:None,after:vec![],frontier:vec![]}];
        let token=scheduler.enqueue(&mut scheduler.shared.state.lock(),&mut pending,false).unwrap().remove(0);
        let mut worker=Box::pin(worker::run(scheduler.shared.clone()));
        let deadline=Instant::now()+Duration::from_secs(5);
        let expected=|status:TransferStatus|if route==3 {
            matches!(status,TransferStatus::Complete {source_retired:false,retirement_error:Some(_),..})
        } else {matches!(status,TransferStatus::Failed {quarantined:true,..})};
        loop {
            assert!(matches!(worker.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
            if expected(scheduler.shared.state.lock().jobs[&token.id].status()) {break;}
            assert!(Instant::now()<deadline);thread::yield_now();
        }
        assert_eq!(backend.pool_usage(&key("b").location).unwrap().available,3);
        assert_eq!(store.acquire(&plan(1).page,&key("b")).is_ok(),route==3);
        let next=scheduler.submit(plan(2)).unwrap();
        loop {
            assert!(matches!(worker.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
            if scheduler.shared.state.lock().jobs[&next.id].releasable() {break;}
            assert!(Instant::now()<deadline);thread::yield_now();
        }
        assert!(matches!(scheduler.shared.state.lock().jobs[&next.id].status(),TransferStatus::Complete {..}));
        assert!(expected(scheduler.shared.state.lock().jobs[&token.id].status()));
        scheduler.shared.state.lock().stopping=true;scheduler.shared.stopping_hint.store(true,Ordering::Release);
        while worker.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending() {assert!(Instant::now()<deadline);}
    }
}

#[test]
fn ready_worker_waves_leave_executor_turns_for_control_and_io() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    let scheduler=fixture();
    let first=scheduler.submit(plan(1)).unwrap();
    let mut background=plan(2);background.kind=TransferKind::Preload;
    let second=scheduler.submit(background).unwrap();
    let mut work=Box::pin(worker::run(scheduler.shared.clone()));
    let mut cx=Context::from_waker(Waker::noop());
    assert!(matches!(work.as_mut().poll(&mut cx),Poll::Pending));
    let complete=||[first,second].iter().filter(|token|
        scheduler.shared.state.lock().jobs[&token.id].releasable()).count();
    assert!(complete()<2,"ready waves must not monopolize one Future poll");
    for _ in 0..8 {
        let before=complete();
        assert!(work.as_mut().poll(&mut cx).is_pending());
        assert!(complete()-before<=1,"distinct priority waves need separate executor turns");
        if complete()==2 {break;}
    }
    assert_eq!(complete(),2,"yielding must retain and finish original work");
    assert_eq!(scheduler.shared.store.acquire(&plan(1).page,&key("b")).unwrap().read().unwrap(),vec![0;8]);
    assert_eq!(scheduler.shared.store.acquire(&plan(2).page,&key("b")).unwrap().read().unwrap(),vec![0;8]);
    scheduler.shared.state.lock().stopping=true;scheduler.shared.stopping_hint.store(true,Ordering::Release);scheduler.shared.events.notify();
    for _ in 0..3 {if work.as_mut().poll(&mut cx).is_ready() {return;}}
    panic!("worker did not observe stop after yielding");
}

#[test]
fn child_request_fanout_is_atomic_and_parent_waits_for_physical_drain() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap()[0].set_allocation_wait([1000,0]).unwrap();
    assert!(scheduler.begin_request_children(owner,1,&[(2,"a".into()),(2,"b".into())]).is_err());
    assert_eq!(scheduler.request_family(owner,1).unwrap(),vec![1]);
    scheduler.begin_request_children(owner,1,&[(2,"a".into()),(3,"b".into())]).unwrap();
    let scopes=scheduler.request_scopes(&[(owner,2),(owner,3)]).unwrap();
    assert_eq!(scopes[0].session_id(),Some("a"));
    assert_eq!(scopes[0].allocation_wait(),Some(Duration::from_millis(1000)));
    scopes[0].mark_allocation_admitted();
    assert_eq!(scopes[0].allocation_wait(),Some(Duration::ZERO));
    let override_work = work::AllocationWork {
        plan: deferred_test_plan("a", 1).into(),
        refs: Arc::new(GlobalRequestRefs::new(1, 32, scheduler.shared.store.clone()).unwrap()),
        scope: scopes[1].clone(),
        operation: 77,
        preload_retry: Mutex::new(None),
        wait_override: Some(Duration::ZERO),
    };
    assert_eq!(scopes[1].allocation_wait(), Some(Duration::from_millis(1000)));
    assert_eq!(override_work.effective_wait(), Some(Duration::ZERO));
    assert_eq!(WorkPlan::Allocation(override_work).timeout(), None);
    assert!(scheduler.begin_request_children(owner,2,&[(4,"nested".into())]).is_err());
    scheduler.submit_request(owner,2,vec![(1,plan(1))]).unwrap();
    let (job_id,pending)={
        let mut state=scheduler.shared.state.lock();
        let id=state.owners[&owner.id].requests[&2].operations[&1].job;
        state.queue.remove(&id);let job=state.jobs.get_mut(&id).unwrap();
        job.launch();(id,job.pending.take().unwrap())
    };
    assert!(!scheduler.release_request(owner,1).unwrap());
    assert!(scopes.iter().all(|scope|scope.check().is_err()));
    assert!(scheduler.request_retired(owner,3));
    assert!(!scheduler.request_retired(owner,1));
    assert!(scheduler.begin_request_children(owner,1,&[(4,"late".into())]).is_err());
    {
        let mut state=scheduler.shared.state.lock();
        state.jobs.get_mut(&job_id).unwrap().finish(Event::AbortConfirmed,Some(Outcome::Failed("drained".into())));
        release_target(&mut state,&pending.plan);
        let retired=reap_request(&mut state,Binding {owner:owner.id,request:2});
        assert_eq!(retired.len(),1);drop(state);drop(pending);retired.dispose(&scheduler.shared);
    }
    assert!(scheduler.request_retired(owner,1));
    assert!(scheduler.request_retired(owner,2));
}

#[test]
fn checked_child_release_rejects_wrong_family_and_shared_operations() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    scheduler.begin_request_children(owner,1,&[(2,"a".into()),(3,"b".into())]).unwrap();
    let scopes=scheduler.request_scopes(&[(owner,1),(owner,2),(owner,3)]).unwrap();
    let guard=|parent,operation|Some(RequestChildRelease {parent,operation});
    assert!(scheduler.release_request_checked(owner,2,guard(99,1)).is_err());
    assert!(scheduler.release_request_checked(owner,1,guard(1,1)).is_err());
    assert!(scheduler.release_request_checked(owner,99,guard(1,1)).is_err());
    assert!(scopes.iter().all(|scope|scope.check().is_ok()));
    // Empty admitted child: a rejected operation needs no manufactured job.
    assert!(scheduler.release_request_checked(owner,2,guard(1,1)).unwrap());
    assert!(scheduler.request_retired(owner,2));
    assert!(scheduler.release_request_checked(owner,2,guard(1,1)).unwrap());
    assert!(scopes[0].check().is_ok() && scopes[2].check().is_ok());
    scheduler.submit_request(owner,3,vec![(1,plan(1)),(2,plan(2))]).unwrap();
    assert!(scheduler.release_request_checked(owner,3,guard(1,1)).is_err());
    assert!(scopes[2].check().is_ok(),"checked cleanup must not cancel sibling operations");
    scheduler.release_request(owner,1).unwrap();
}

#[test]
fn checked_child_release_joins_existing_physical_job_before_retirement() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    scheduler.begin_request_children(owner,1,&[(2,"a".into()),(3,"b".into())]).unwrap();
    scheduler.submit_request(owner,2,vec![(1,plan(1))]).unwrap();
    let (id,pending)={let mut state=scheduler.shared.state.lock();
        let id=operation_job(&state,owner,2,1).unwrap();state.queue.remove(&id);
        let job=state.jobs.get_mut(&id).unwrap();job.launch();(id,job.pending.take().unwrap())};
    assert!(!scheduler.release_request_checked(owner,2,Some(RequestChildRelease {parent:1,operation:1})).unwrap());
    assert!(!scheduler.request_release_status(owner,2).unwrap());
    let observation=scheduler.request_release_observation(owner,2).unwrap();
    assert_eq!(observation["released"],false);
    assert_eq!(observation["pending_operations"],1);
    assert_eq!(observation["operations"][0]["operation"],1);
    assert!(observation["operations"][0]["progress"].as_str().is_some());
    assert!(scheduler.existing_request_scope(owner,1).is_ok());
    assert!(scheduler.existing_request_scope(owner,3).is_ok());
    {let mut state=scheduler.shared.state.lock();
        state.jobs.get_mut(&id).unwrap().finish(Event::AbortConfirmed,Some(Outcome::Failed("drained".into())));
        release_target(&mut state,&pending.plan);
        let retired=reap_request(&mut state,Binding {owner:owner.id,request:2});assert_eq!(retired.len(),1);drop(state);drop(pending);retired.dispose(&scheduler.shared);}
    assert!(scheduler.request_release_status(owner,2).unwrap());
    assert_eq!(scheduler.request_release_observation(owner,2).unwrap(),json!({"released":true}));
    assert!(!scheduler.request_retired(owner,1));
    scheduler.release_request(owner,1).unwrap();
}

#[test]
fn child_request_family_owner_close_uses_existing_bounded_drain() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    scheduler.begin_request_children(owner,1,&[(2,"a".into()),(3,"b".into())]).unwrap();
    let scopes=scheduler.request_scopes(&[(owner,1),(owner,2),(owner,3)]).unwrap();
    scheduler.close_owner(owner).unwrap();
    assert!(scopes.iter().all(|scope|scope.check().is_err()));
    let mut state=scheduler.shared.state.lock();
    while !state.closing.is_empty() {let retired=drain_one(&mut state).unwrap();drop(state);retired.dispose(&scheduler.shared);state=scheduler.shared.state.lock();}
    assert!(state.owners.is_empty());
    assert_eq!(state.requests,0);
}

#[test]
fn remote_prefix_waiter_promotes_only_same_pool_preload_and_cancel_detaches() {
    use crate::{global_param::{request_refs::GlobalRequestRefs,metadata::redis::RedisMetadata},lifecycle::RequestScope};
    struct Never;
    impl SequenceMaterializer for Never {
        fn begin(&self,_:Arc<RequestScope>,_:Vec<SequencePageTarget>)->crate::global_param::transfers::sequence_materializer::MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {panic!("priority-only fixture must not execute IO")}
    }
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let metadata=Arc::new(RedisMetadata::new("redis://127.0.0.1:1/","priority-only",1,Duration::from_millis(5)).unwrap());
    let mut clients=Vec::new();
    for (request,pool) in [(10,"b"),(11,"a")] {
        let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let client=std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server,_)=listener.accept().unwrap();clients.push(client);
        scheduler.submit_preload_receiver(owner,request,1,vec![PreloadBinding {fallback:None,bytes:8,parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),target:key(pool),page_stripe:None}],
            metadata.clone(),Arc::new(Never),server,256,65536,Box::new(||{})).unwrap();
    }
    let refs=Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap());scheduler.bind_global_references(owner,refs.clone()).unwrap();
    scheduler.submit_prefix_match(owner,12,1,vec![vec![(plan(1).page,key("b"))]],refs,metadata,Some(Arc::new(Never))).unwrap();
    let mut state=scheduler.shared.state.lock();let id=|request|state.jobs.iter().find(|(_,job)|job.binding.is_some_and(|b|b.request==request)).unwrap().0.to_owned();
    let ids=[id(10),id(11),id(12)];
    state.jobs.get_mut(&ids[2]).unwrap().pending.as_mut().unwrap().waiting_for=Some(vec![scheduler.shared.events.ticket(&key("b").location).unwrap()]);
    let priorities=worker::priorities(&state,Instant::now(),1000);
    assert_eq!(priorities[&ids[0]],(4,false));assert_eq!(priorities[&ids[1]],(1,false));
    state.jobs.get_mut(&ids[2]).unwrap().cancel();
    assert_eq!(worker::priorities(&state,Instant::now(),1000)[&ids[0]],(1,false));
    drop(state);drop(clients);
}

#[test]
#[ignore="explicit release-mode priority CPU benchmark; does not execute transfer IO"]
fn benchmark_priority_graph_with_idle_preloads() {
    use crate::{global_param::metadata::redis::RedisMetadata,lifecycle::RequestScope};
    struct Never;
    impl SequenceMaterializer for Never {
        fn begin(&self,_:Arc<RequestScope>,_:Vec<SequencePageTarget>)->sequence_materializer::MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
            panic!("priority-only fixture must not execute IO")
        }
    }
    for width in [2,96] {
        let mut scheduler=fixture();
        let shared=Arc::get_mut(&mut scheduler.shared).unwrap();
        shared.limits.capacity=1024;shared.limits.max_records=4096;
        let owner=scheduler.open_owner().unwrap();
        let metadata=Arc::new(RedisMetadata::new("redis://127.0.0.1:1/","priority-only",1,Duration::from_millis(5)).unwrap());
        let mut clients=Vec::new();
        for request in 1..=128 {
            let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            clients.push(std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap());
            let (channel,_)=listener.accept().unwrap();
            let bindings=(0..width).map(|index|PreloadBinding {fallback:None,bytes:8,parameter:"kv".into(),revision:"r".into(),schema:"s".into(),
                component:format!("c{index}"),target:key(&format!("pool{index}")),page_stripe:None}).collect();
            scheduler.submit_preload_receiver(owner,request,1,bindings,metadata.clone(),Arc::new(Never),channel,256,1<<20,Box::new(||{})).unwrap();
        }
        let mut dependency=plan(1);dependency.kind=TransferKind::Preload;
        let first=scheduler.submit(dependency).unwrap().id;
        let demand=scheduler.submit(plan(2)).unwrap().id;
        let mut state=scheduler.shared.state.lock();
        state.jobs.get_mut(&demand).unwrap().pending.as_mut().unwrap().after=vec![first];
        let now=Instant::now();
        for repeat in 0..4 {
            let began=Instant::now();
            for _ in 0..1000 {std::hint::black_box(worker::priorities(&state,now,1000));}
            eprintln!("priority_graph preload_jobs=128 targets_per_job={width} repeat={repeat} ns_per_call={:.0}",began.elapsed().as_nanos() as f64/1000.);
        }
        let priorities=worker::priorities(&state,now,1000);
        assert_eq!(priorities[&first],priorities[&demand]);
        assert_eq!(priorities.len(),130);
        drop(state);drop(clients);
    }
}

#[test]
fn fixed_priority_edges_preserve_age_donation_and_cancelled_recipients() {
    let scheduler=fixture();
    drop(omni_native_runtime::task::block_on(scheduler.shared.store.initialize(&plan(3).page,&key("a"),&[0;8])).unwrap());
    let ids=(0..3).map(|i|scheduler.submit(plan(i+1)).unwrap().id).collect::<Vec<_>>();
    let mut state=scheduler.shared.state.lock();let now=Instant::now();
    for i in 1..3 {state.jobs.get_mut(&ids[i]).unwrap().pending.as_mut().unwrap().after=vec![ids[i-1]];}
    let maintenance=state.maintenance_queue();
    let check=|state:&State|assert_eq!(worker::priorities(state,now,1000),worker::priority_graph(state,now,1000,&maintenance));
    check(&state);
    assert!(worker::priorities(&state,now,1000).values().all(|value|*value==(TransferKind::Demand.rank(),false)));
    state.jobs.get_mut(&ids[2]).unwrap().created=now-Duration::from_secs(2);
    check(&state);
    assert!(worker::priorities(&state,now,1000).values().all(|value|value.1));
    state.jobs.get_mut(&ids[1]).unwrap().cancel();check(&state);
    assert_eq!(worker::priorities(&state,now,1000)[&ids[0]].1,false,"a cancelled intermediary cannot donate age");
}

#[test]
#[ignore="explicit fixed-point priority graph CPU comparison, no physical IO"]
fn benchmark_fixed_priority_dependencies() {
    for count in [128,1024] {
        let backend=Arc::new(LocalTransport::default());
        for pool in ["a","b"] {backend.register_location(key(pool).location,count as usize,8).unwrap();}
        let mut scheduler=fixture_with_store(Arc::new(ReplicaStore::new(backend)));
        for id in 3..=count {drop(omni_native_runtime::task::block_on(scheduler.shared.store.initialize(&plan(id).page,&key("a"),&[0;8])).unwrap());}
        let shared=Arc::get_mut(&mut scheduler.shared).unwrap();
        shared.limits.capacity=2048;shared.limits.max_records=4096;
        let ids=(0..count).map(|i|scheduler.submit(plan(i+1)).unwrap().id).collect::<Vec<_>>();
        let mut state=scheduler.shared.state.lock();
        for i in 1..ids.len() {state.jobs.get_mut(&ids[i]).unwrap().pending.as_mut().unwrap().after=vec![ids[i-1]];}
        let now=Instant::now();let maintenance=state.maintenance_queue();
        for scenario in ["fixed","age_donation","rank_donation"] {
        state.jobs.get_mut(ids.last().unwrap()).unwrap().created=if scenario=="age_donation" {now-Duration::from_secs(2)}else {now};
        let WorkPlan::Copy(first)=&mut state.jobs.get_mut(&ids[0]).unwrap().pending.as_mut().unwrap().plan else {unreachable!()};
        first.kind=if scenario=="rank_donation" {TransferKind::Preload}else {TransferKind::Demand};
        assert_eq!(worker::priorities(&state,now,1000),worker::priority_graph(&state,now,1000,&maintenance));
        for sample in 0..12 {
            for candidate in [sample%2==0,sample%2!=0] {
                let start=Instant::now();
                for _ in 0..100 {
                    if candidate {std::hint::black_box(worker::priorities(&state,now,1000));}
                    else {std::hint::black_box(worker::priority_graph(&state,now,1000,&maintenance));}
                }
                eprintln!("priority_fixedpoint jobs={count} scenario={scenario} sample={sample} candidate={candidate} ns={}",start.elapsed().as_nanos()/100);
            }
        }
        }
    }
}

#[test]
fn dependency_priority_is_transitive_and_cancel_detaches_donation() {
    let scheduler=fixture();
    let mut a=plan(1);a.kind=TransferKind::Preload;
    let mut b=plan(2);b.kind=TransferKind::Preload;
    let ids=[scheduler.submit(a).unwrap().id,scheduler.submit(b).unwrap().id,scheduler.submit(plan(1)).unwrap().id];
    let mut state=scheduler.shared.state.lock();
    state.jobs.get_mut(&ids[1]).unwrap().pending.as_mut().unwrap().after=vec![ids[0]];
    state.jobs.get_mut(&ids[2]).unwrap().pending.as_mut().unwrap().after=vec![ids[1]];
    let priorities=worker::priorities(&state,Instant::now(),1000);
    assert_eq!(priorities[&ids[0]],(TransferKind::Demand.rank(),false));
    assert_eq!(priorities[&ids[1]],priorities[&ids[2]]);
    state.jobs.get_mut(&ids[2]).unwrap().cancel();
    let priorities=worker::priorities(&state,Instant::now(),1000);
    assert_eq!(priorities[&ids[0]],(TransferKind::Preload.rank(),false));
}

#[test]
fn aged_queue_preserves_rank_and_dependency_donation() {
    let scheduler=fixture();
    let mut background=plan(1);background.kind=TransferKind::Preload;
    let ids=[scheduler.submit(background).unwrap().id,scheduler.submit(plan(2)).unwrap().id];
    let mut state=scheduler.shared.state.lock();
    state.jobs.get_mut(&ids[1]).unwrap().pending.as_mut().unwrap().after=vec![ids[0]];
    let now=Instant::now()+Duration::from_secs(2);
    let priorities=worker::priorities(&state,now,1000);
    assert_eq!(priorities[&ids[0]],(TransferKind::Demand.rank(),true));
    assert_eq!(priorities[&ids[1]],(TransferKind::Demand.rank(),true));
    state.jobs.get_mut(&ids[1]).unwrap().cancel();
    let priorities=worker::priorities(&state,now,1000);
    assert_eq!(priorities.len(),1);
    assert_eq!(priorities[&ids[0]],(TransferKind::Preload.rank(),true));
}

#[test]
fn aged_background_cannot_delay_fresh_foreground_without_dependency() {
    let scheduler=fixture();
    let mut background=plan(1);background.kind=TransferKind::Preload;
    let ids=[scheduler.submit(background).unwrap().id,scheduler.submit(plan(2)).unwrap().id];
    let mut state=scheduler.shared.state.lock();
    let now=Instant::now();
    state.jobs.get_mut(&ids[0]).unwrap().created=now-Duration::from_secs(2);
    state.jobs.get_mut(&ids[1]).unwrap().created=now;
    let priorities=worker::priorities(&state,now,1000);
    assert_eq!(priorities[&ids[0]],(TransferKind::Preload.rank(),true));
    assert_eq!(priorities[&ids[1]],(TransferKind::Demand.rank(),false));
    assert!(priorities[&ids[1]]>priorities[&ids[0]]);
}

#[test]
fn allocation_capacity_wait_donates_only_to_reclaim_of_its_real_pool() {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let mut reclaim=plan(1);reclaim.kind=TransferKind::Offload;reclaim.retire_source=true;
    let mut unrelated=plan(2);unrelated.kind=TransferKind::Offload;unrelated.retire_source=true;
    let ids=[scheduler.submit(reclaim).unwrap().id,scheduler.submit(unrelated).unwrap().id,scheduler.submit(plan(1)).unwrap().id];
    let mut state=scheduler.shared.state.lock();
    if let WorkPlan::Copy(plan)=&mut state.jobs.get_mut(&ids[1]).unwrap().pending.as_mut().unwrap().plan {plan.source=key("other");}
    let pending=state.jobs.get_mut(&ids[2]).unwrap().pending.as_mut().unwrap();
    pending.plan=WorkPlan::Allocation(work::AllocationWork {plan:crate::global_param::allocation_group::AllocationGroup::from(AllocationPlan {target:key("a"),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}).into(),
        refs:Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap()),scope,operation:1,preload_retry:Mutex::new(None),wait_override:None});
    pending.waiting_for=Some(vec![scheduler.shared.events.ticket(&key("a").location).unwrap()]);
    let priorities=worker::priorities(&state,Instant::now(),1000);
    assert_eq!(priorities[&ids[0]],(5,false));
    assert_eq!(priorities[&ids[1]],(TransferKind::Offload.rank(),false));
    // Restore the admitted kind so normal destructor accounting is unchanged.
    state.jobs.get_mut(&ids[2]).unwrap().pending.as_mut().unwrap().plan=WorkPlan::Copy(plan(1));
}

#[test]
fn request_retirement_never_jumps_over_unadmitted_lower_ids() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let later=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);
    assert!(scheduler.release_request(owner,2).unwrap());assert!(later.check().is_err());
    assert_eq!(scheduler.shared.state.lock().owners[&owner.id].retired_through,0);
    let earlier=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);assert!(earlier.check().is_ok());
    assert!(matches!(scheduler.request_scopes(&[(owner,2)]),Err(DataFlowError::Stale(_))));
    scheduler.release_request(owner,1).unwrap();
    assert_eq!(scheduler.shared.state.lock().owners[&owner.id].retired_through,2);
    assert_eq!(scheduler.shared.state.lock().requests,0);
    assert!(scheduler.request_scopes(&[(owner,3)]).is_ok());
}

#[test]
fn permanent_model_scope_does_not_accumulate_per_request_tombstones() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let model=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    for id in 2..(scheduler.shared.limits.max_records as u64*4) {
        let business=scheduler.request_scopes(&[(owner,id)]).unwrap().remove(0);
        assert!(scheduler.release_request(owner,id).unwrap());assert!(business.check().is_err());
        assert!(model.check().is_ok());
        let state=scheduler.shared.state.lock();assert_eq!(state.requests,2);
        assert_eq!(state.owners[&owner.id].requests.len(),1);assert_eq!(state.owners[&owner.id].retired_ranges.len(),1);
    }
    assert!(matches!(scheduler.request_scopes(&[(owner,40)]),Err(DataFlowError::Stale(_))));
    scheduler.release_request(owner,1).unwrap();assert_eq!(scheduler.shared.state.lock().requests,0);
    assert!(model.check().is_err());
}

#[test]
fn retired_ranges_merge_both_neighbors_without_marking_live_gaps() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    for id in [2,4,6,3] {scheduler.release_request(owner,id).unwrap();}
    let missing=scheduler.request_scopes(&[(owner,5)]).unwrap().remove(0);assert!(missing.check().is_ok());
    {let state=scheduler.shared.state.lock();assert_eq!(state.owners[&owner.id].retired_ranges.iter().map(|(a,b)|(*a,*b)).collect::<Vec<_>>(),vec![(2,4),(6,6)]);}
    scheduler.release_request(owner,5).unwrap();
    {let state=scheduler.shared.state.lock();assert_eq!(state.owners[&owner.id].retired_ranges.iter().map(|(a,b)|(*a,*b)).collect::<Vec<_>>(),vec![(2,6)]);}
    scheduler.release_request(owner,1).unwrap();assert_eq!(scheduler.shared.state.lock().requests,0);
}

#[test]
fn sparse_released_request_tombstones_remain_bounded_without_false_retirement() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    for id in 1..=scheduler.shared.limits.max_records as u64 {scheduler.release_request(owner,id*2).unwrap();}
    assert_eq!(scheduler.shared.state.lock().requests,scheduler.shared.limits.max_records);
    assert_eq!(scheduler.shared.state.lock().owners[&owner.id].retired_through,0);
    assert!(matches!(scheduler.request_scopes(&[(owner,1)]),Err(DataFlowError::Exhausted(_))));
    assert!(matches!(scheduler.request_scopes(&[(owner,2)]),Err(DataFlowError::Stale(_))));
    assert!(scheduler.release_request(owner,2).unwrap()); // idempotent actual tombstone
    scheduler.close_owner(owner).unwrap();
}

#[test]
fn retired_publication_id_floor_also_fences_generic_operations_but_not_retained_replays() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    scheduler.shared.state.lock().owners.get_mut(&owner.id).unwrap().requests.get_mut(&1).unwrap().retired_operation=Some(20);
    // A retained low ID still denotes the same original job; a missing low ID
    // cannot become a copy/allocation by changing the operation kind.
    scheduler.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    for id in [0,2,20] {
        assert!(matches!(scheduler.submit_request(owner,1,vec![(id,plan(2))]),Err(DataFlowError::Stale(_))));
    }
    scheduler.submit_request(owner,1,vec![(21,plan(2))]).unwrap();
    assert_eq!(scheduler.poll_request(owner,1).unwrap().len(),2);
    assert!(scheduler.release_request(owner,1).unwrap());
}

#[test]
fn facade_scope_reuses_physical_request_and_its_cancel_release_watermark() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    let scopes=scheduler.request_scopes(&[(owner,1),(owner,1)]).unwrap();
    assert!(Arc::ptr_eq(&scopes[0],&scopes[1])); assert!(scopes[0].check().is_ok());
    assert_eq!(scheduler.shared.state.lock().requests,1);
    scheduler.cancel_request(owner,1).unwrap(); assert!(scopes[0].check().is_err());
    assert!(scheduler.request_scopes(&[(owner,1)]).is_err());
    assert!(scheduler.release_request(owner,1).unwrap());
    assert_eq!(scheduler.shared.state.lock().requests,0);
    assert!(scheduler.request_scopes(&[(owner,1)]).is_err());
    let next=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);
    assert!(scheduler.poll_request(owner,2).unwrap().is_empty());
    scheduler.close_owner(owner).unwrap(); assert!(next.check().is_err());
}

#[test]
fn scope_batch_preflights_all_owners_and_cancelled_requests_before_insertion() {
    let scheduler=fixture();let a=scheduler.open_owner().unwrap();let b=scheduler.open_owner().unwrap();
    scheduler.cancel_request(b,2).unwrap();
    for invalid in [(b,2),(a,0),(OwnerToken {epoch:9,id:a.id},1)] {
        assert!(scheduler.request_scopes(&[(a,1),invalid]).is_err());
        assert_eq!(scheduler.shared.state.lock().requests,1);
        assert!(scheduler.poll_request(a,1).is_err());
    }
    assert!(scheduler.release_request(b,2).unwrap());
    assert!(scheduler.request_scopes(&[(a,1),(b,2)]).is_err());
    assert!(scheduler.poll_request(a,1).is_err());
}

#[test]
fn scope_quota_counts_unique_requests_and_retirement_recovers_capacity() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    for id in 1..=scheduler.shared.limits.max_records as u64 {
        scheduler.request_scopes(&[(owner,id),(owner,id)]).unwrap();
    }
    assert_eq!(scheduler.shared.state.lock().requests,scheduler.shared.limits.max_records);
    assert!(scheduler.request_scopes(&[(owner,2000)]).is_err());
    assert!(scheduler.request_scopes(&[(owner,1)]).is_ok());
    assert!(scheduler.release_request(owner,1).unwrap());
    assert!(scheduler.request_scopes(&[(owner,2000)]).is_ok());
}

#[test]
fn scope_admission_racing_cancel_never_returns_a_live_scope_after_join() {
    for _ in 0..100 {
        let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let barrier=std::sync::Barrier::new(2);
        let admitted=std::thread::scope(|s| {
            let admission=s.spawn(||{barrier.wait();scheduler.request_scopes(&[(owner,1)])});
            let cancel=s.spawn(||{barrier.wait();scheduler.cancel_request(owner,1).unwrap();});
            cancel.join().unwrap();admission.join().unwrap()
        });
        if let Ok(scopes)=admitted { assert!(scopes[0].check().is_err()); }
        assert!(scheduler.request_scopes(&[(owner,1)]).is_err());
        assert!(scheduler.release_request(owner,1).unwrap());
    }
}

#[test]
fn close_only_sets_intent_and_drain_rotates_one_request_per_owner() {
    let scheduler = fixture();
    let owners = [scheduler.open_owner().unwrap(), scheduler.open_owner().unwrap()];
    for owner in owners {
        // Out-of-order released tombstones must be drained too, without one
        // final bulk drop when the last unreleased request completes.
        for request in 2..=257 { scheduler.release_request(owner, request).unwrap(); }
        scheduler.cancel_request(owner, 258).unwrap();
        scheduler.cancel_request(owner, u64::MAX).unwrap();
        scheduler.close_owner(owner).unwrap(); scheduler.close_owner(owner).unwrap();
    }
    let mut state = scheduler.shared.state.lock();
    assert_eq!(state.closing.len(), 2);
    assert_eq!(state.requests, 6, "each owner retains two live entries and one exact retired interval; close does not reclaim them");
    assert!(!state.owners[&owners[0].id].requests[&258].releasing);
    let before = state.requests;
    let retired=drain_one(&mut state).unwrap();drop(state);retired.dispose(&scheduler.shared);state=scheduler.shared.state.lock(); assert_eq!(state.requests, before - 1);
    assert_eq!(state.owners[&owners[0].id].requests.len(), 1);
    assert_eq!(state.owners[&owners[1].id].requests.len(), 2);
    let retired=drain_one(&mut state).unwrap();drop(state);retired.dispose(&scheduler.shared);state=scheduler.shared.state.lock();
    assert_eq!(state.owners[&owners[1].id].requests.len(), 1);
    while !state.closing.is_empty() {
        let before = state.requests; let retired=drain_one(&mut state).unwrap();drop(state);retired.dispose(&scheduler.shared);state=scheduler.shared.state.lock();
        assert_eq!(state.requests, before - 1);
    }
    assert_eq!(state.requests, 0); assert!(state.owners.is_empty());
}

#[test]
fn close_fences_publication_before_drain_and_queued_admission_cannot_be_reaped_early() {
    let scheduler = fixture(); let owner = scheduler.open_owner().unwrap();
    scheduler.submit_request(owner, 1, vec![(1, plan(1)), (2, plan(2))]).unwrap();
    // Simulate only executor state transitions, not an IO completion guarantee.
    let pending = {
        let mut state = scheduler.shared.state.lock();
        state.queue.remove(&1); let job = state.jobs.get_mut(&1).unwrap(); job.launch(); job.pending.take().unwrap()
    };
    scheduler.close_owner(owner).unwrap();
    assert!(scheduler.submit_request(owner, 2, vec![(3, plan(1))]).is_err());
    let reports = scheduler.poll_request(owner, 1).unwrap();
    assert!(matches!(reports[0].status, TransferStatus::CancelRequested));
    assert!(matches!(reports[1].status, TransferStatus::Cancelled));
    assert!(!scheduler.request_retired(owner,1),"active IO still fences closed owner retirement");
    let mut state = scheduler.shared.state.lock();
    assert!(!state.jobs.get_mut(&1).unwrap().admit_publication());
    state.jobs.get_mut(&1).unwrap().finish(Event::AbortConfirmed, Some(Outcome::Failed("drained".into())));
    release_target(&mut state, &pending.plan);
    assert!(reap_request(&mut state, Binding { owner: owner.id, request: 1 }).is_empty());
    assert_eq!(state.jobs.len(), 2); assert_eq!(state.queue.len(), 1);
    let retired = drain_one(&mut state).unwrap();
    assert!(!retired.is_empty());
    // The original Request cannot disappear while cancelled payloads remain.
    assert!(!state.owners.is_empty());
    assert!(state.queue.is_empty()); assert!(state.targets.is_empty());
    drop(state);retired.dispose(&scheduler.shared);
    assert!(scheduler.request_retired(owner,1));
}

#[test]
fn completion_can_reap_a_closed_request_before_its_drain_turn_without_leaking_queue_entries() {
    let scheduler = fixture(); let owner = scheduler.open_owner().unwrap();
    scheduler.cancel_request(owner, 1).unwrap(); scheduler.cancel_request(owner, 2).unwrap();
    scheduler.close_owner(owner).unwrap();
    // Explicit release and completion use the same reaper. The second request
    // keeps the owner alive; removing request 1 must still report released=true.
    assert!(scheduler.release_request(owner, 1).unwrap());
    assert!(scheduler.release_request(owner, 2).unwrap());
    let mut state = scheduler.shared.state.lock();
    assert_eq!(state.requests, 0);
    assert_eq!(state.owners.len(), 1, "keep the drain-queue anchor until consumed");
    assert_eq!(state.closing.len(), 1);
    let retired=drain_one(&mut state).unwrap();drop(state);retired.dispose(&scheduler.shared);state=scheduler.shared.state.lock();
    assert!(state.closing.is_empty()); assert!(state.owners.is_empty());
}

struct ResourceProbe { scheduler: std::sync::Weak<Shared>, released: Arc<AtomicBool> }
impl OwnerResources for ResourceProbe {fn release_request(&self,_:u64)->Result<()> {Ok(())}}
impl Drop for ResourceProbe {
    fn drop(&mut self) {
        if let Some(shared) = self.scheduler.upgrade() {
            assert!(shared.state.try_lock().is_some(), "facade cleanup must run outside scheduler lock");
        }
        assert!(!self.released.swap(true, Ordering::AcqRel), "resource guard released twice");
    }
}

#[test]
fn empty_owner_still_drains_its_facade_guard_outside_the_scheduler_lock() {
    let scheduler = fixture(); let owner = scheduler.open_owner().unwrap();
    let released = Arc::new(AtomicBool::new(false));
    scheduler.bind_owner_resources(owner, |closed| {
        assert!(!closed.load(Ordering::Acquire));
        assert!(scheduler.shared.state.try_lock().is_some(), "binding must also run unlocked");
        Ok(Arc::new(ResourceProbe { scheduler: Arc::downgrade(&scheduler.shared), released: released.clone() }))
    }).unwrap();
    assert!(scheduler.bind_owner_resources(owner, |_| panic!("duplicate binder executed")).is_err());
    scheduler.close_owner(owner).unwrap();
    assert!(!released.load(Ordering::Acquire));
    let retired = { let mut state = scheduler.shared.state.lock(); drain_one(&mut state).unwrap() };
    assert!(!released.load(Ordering::Acquire)); retired.dispose(&scheduler.shared);
    assert!(released.load(Ordering::Acquire));
    assert!(scheduler.shared.state.lock().owners.is_empty());
}

#[test]
fn close_racing_facade_registration_rolls_back_the_guard_without_resurrection() {
    let scheduler = fixture(); let owner = scheduler.open_owner().unwrap();
    let released = Arc::new(AtomicBool::new(false));
    let result = scheduler.bind_owner_resources(owner, |closed| {
        scheduler.close_owner(owner).unwrap(); assert!(closed.load(Ordering::Acquire));
        Ok(Arc::new(ResourceProbe { scheduler: Arc::downgrade(&scheduler.shared), released: released.clone() }))
    });
    assert!(result.is_err()); assert!(released.load(Ordering::Acquire));
    assert!(scheduler.shared.state.lock().owners.is_empty());
}

#[test]
fn quarantined_global_request_still_fences_and_releases_independent_cpu_tmp_refs() {
    use crate::tmp_param::{TmpParams,TmpLimits,TmpOutput};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let tmp=TmpParams::new(1,TmpLimits {capacity_bytes:8,max_owners:2,max_outputs_per_owner:2,
        max_output_bytes:8,max_cache_entries:0}).unwrap();
    let closed=scheduler.shared.state.lock().owners[&owner.id].closed.clone();tmp.bind_owner(owner,closed).unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let reader=tmp.publish_request_batch(&scope,vec![TmpOutput {name:"x".into(),bytes:vec![1,2]}]).unwrap().pop().unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    {
        let mut state=scheduler.shared.state.lock();state.queue.remove(&1);
        let job=state.jobs.get_mut(&1).unwrap();job.launch();job.pending.take();
        job.finish(Event::CompletionUnknown,Some(Outcome::Failed("unknown IO".into())));
    }
    assert!(!scheduler.release_request(owner,1).unwrap());assert!(scope.check().is_err());
    assert_eq!(tmp.release_request(owner,1).unwrap(),1);assert!(tmp.acquire(owner,"x").is_err());
    assert_eq!(reader.bytes(),&[1,2]);assert_eq!(tmp.used_bytes(),2);drop(reader);assert_eq!(tmp.used_bytes(),0);
    assert!(!scheduler.release_request(owner,1).unwrap());assert_eq!(tmp.release_request(owner,1).unwrap(),0);
    assert!(matches!(scheduler.poll_request(owner,1).unwrap()[0].status,TransferStatus::Failed {quarantined:true,..}));
    assert_eq!(scheduler.shared.state.lock().jobs.len(),1);
    assert!(!scheduler.request_retired(owner,1),"quarantine must never certify retirement");
}

#[test]
fn unknown_transfer_does_not_prevent_independent_facade_reference_cleanup() {
    let scheduler = fixture(); let owner = scheduler.open_owner().unwrap();
    let released = Arc::new(AtomicBool::new(false));
    scheduler.bind_owner_resources(owner, |_| Ok(Arc::new(ResourceProbe {
        scheduler: Arc::downgrade(&scheduler.shared), released: released.clone() }))).unwrap();
    scheduler.submit_request(owner, 1, vec![(1, plan(1))]).unwrap();
    {
        let mut state = scheduler.shared.state.lock(); state.queue.remove(&1);
        let job = state.jobs.get_mut(&1).unwrap(); job.launch(); job.pending.take();
        job.finish(Event::CompletionUnknown, Some(Outcome::Failed("unknown IO".into())));
    }
    scheduler.close_owner(owner).unwrap();
    let retired = { let mut state = scheduler.shared.state.lock(); drain_one(&mut state).unwrap() };
    retired.dispose(&scheduler.shared); assert!(released.load(Ordering::Acquire));
    assert!(matches!(scheduler.poll_request(owner, 1).unwrap()[0].status, TransferStatus::Failed { quarantined: true, .. }));
    assert_eq!(scheduler.shared.state.lock().jobs.len(), 1);
    assert!(!scheduler.request_retired(owner,1),"owner EOF is not a retirement proof");
}

#[test]
fn retirement_query_needs_exact_epoch_and_recorded_request_not_cancel_or_gaps() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,2),(owner,4)]).unwrap();
    assert!(!scheduler.request_retired(owner,2));
    scheduler.cancel_request(owner,2).unwrap();
    assert!(!scheduler.request_retired(owner,2),"cancel is not request drain");
    assert!(scheduler.release_request(owner,2).unwrap());
    assert!(scheduler.request_retired(owner,2));
    assert!(!scheduler.request_retired(owner,1));
    assert!(!scheduler.request_retired(owner,3),"unadmitted gaps are not retired");
    assert!(!scheduler.request_retired(owner,4));
    assert!(!scheduler.request_retired(OwnerToken {epoch:owner.epoch+1,..owner},2));
    let other=scheduler.open_owner().unwrap();
    assert!(!scheduler.request_retired(other,2));
    let requests=scheduler.shared.state.lock().requests;
    assert!(!scheduler.request_retired(owner,10000));
    assert_eq!(scheduler.shared.state.lock().requests,requests,"query must not admit work");
}

#[test]
fn issued_owner_removal_proves_drain_without_preserving_request_tombstones() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let scope=scheduler.request_scopes(&[(owner,7)]).unwrap().remove(0);
    scheduler.close_owner(owner).unwrap();
    assert!(!scheduler.request_retired(owner,7),"EOF alone must not certify drain");
    let retired={let mut state=scheduler.shared.state.lock();drain_one(&mut state).unwrap()};
    retired.dispose(&scheduler.shared);
    assert!(scope.released());
    assert!(!scheduler.shared.state.lock().owners.contains_key(&owner.id));
    assert!(scheduler.request_retired(owner,7),"issued owner cannot disappear before all request jobs drain");
    assert!(scheduler.request_retired(owner,10000),"whole-owner drain fences even never-admitted future requests");
    assert!(!scheduler.request_retired(owner,0));
    assert!(!scheduler.request_retired(OwnerToken {epoch:owner.epoch+1,..owner},7));
    assert!(!scheduler.request_retired(OwnerToken {id:0,..owner},7));
    assert!(!scheduler.request_retired(OwnerToken {id:owner.id+1,..owner},7));
    let next=scheduler.open_owner().unwrap();
    assert!(next.id>owner.id);assert!(!scheduler.request_retired(next,7));
    assert!(scheduler.request_scopes(&[(owner,7)]).is_err(),"closed owner IDs never reopen");
    assert_eq!(scheduler.shared.state.lock().requests,0,"proof adds no tombstone ledger");
}

#[test]
fn selected_poll_preserves_scope_missing_and_cancel_semantics() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let other=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1)),(2,plan(2))]).unwrap();
    for cancelled in [false,true] {
        if cancelled {scheduler.cancel_request(owner,1).unwrap();}
        let all=scheduler.poll_request(owner,1).unwrap();
        for id in [0,1,2,3,u64::MAX] {
            let selected=scheduler.poll_request_operation(owner,1,Some(id)).unwrap();
            let expected=all.iter().filter(|r|r.operation==id).collect::<Vec<_>>();
            assert_eq!(serde_json::to_value(selected).unwrap(),serde_json::to_value(expected).unwrap());
        }
    }
    assert!(matches!(scheduler.poll_request_operation(other,1,Some(1)),Err(DataFlowError::NotFound(_))));
    assert!(matches!(scheduler.poll_request_operation(OwnerToken {epoch:owner.epoch+1,..owner},1,Some(1)),Err(DataFlowError::Stale(_))));
    scheduler.release_request(owner,1).unwrap();
    assert!(matches!(scheduler.poll_request_operation(owner,1,Some(1)),Err(DataFlowError::Stale(_))));
    scheduler.close_owner(other).unwrap();
    assert!(scheduler.poll_request_operation(other,1,Some(1)).is_err());
}

#[test]
fn multi_poll_is_bounded_sorted_and_preserves_lifecycle_checks() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1)),(2,plan(2))]).unwrap();
    for cancelled in [false,true] {
        if cancelled {scheduler.cancel_request(owner,1).unwrap();}
        for ids in [vec![],vec![2,1,2,0,u64::MAX],vec![2;256]] {
            let reports=scheduler.poll_request_selected(owner,1,Some(&ids)).unwrap();
            let expected=scheduler.poll_request(owner,1).unwrap().into_iter().filter(|r|ids.contains(&r.operation)).collect::<Vec<_>>();
            assert_eq!(serde_json::to_value(reports).unwrap(),serde_json::to_value(expected).unwrap());
        }
    }
    assert!(matches!(scheduler.poll_request_selected(owner,1,Some(&[1;257])),Err(DataFlowError::Invalid(_))));
    scheduler.release_request(owner,1).unwrap();
    assert!(matches!(scheduler.poll_request_selected(owner,1,Some(&[])),Err(DataFlowError::Stale(_))));
}

#[test]
#[ignore = "explicit release-mode bounded status projection benchmark"]
fn benchmark_selected_poll_projection() {
    use std::hint::black_box;
    let mut scheduler=fixture();
    Arc::get_mut(&mut scheduler.shared).unwrap().limits.capacity=256;
    let owner=scheduler.open_owner().unwrap();
    for id in 1..=256 {scheduler.submit_request(owner,1,vec![(id,plan(1))]).unwrap();}
    let selected=[1,65,129,256];
    assert_eq!(scheduler.poll_request(owner,1).unwrap().len(),256);
    assert_eq!(scheduler.poll_request_selected(owner,1,Some(&selected)).unwrap().len(),4);
    for sample in 0..20 {
        let mut times=[0u128;2];let mut bytes=[0usize;2];
        for variant in [sample%2,1-sample%2] {
            let start=Instant::now();
            for _ in 0..1000 {
                let reports=scheduler.poll_request_selected(owner,1,if variant==0 {None}else{Some(&selected)}).unwrap();
                let wire=serde_json::to_vec(&reports).unwrap();bytes[variant]=wire.len();black_box(wire);
            }
            times[variant]=start.elapsed().as_nanos()/1000;
        }
        println!("sample={sample} full_ns={} selected_ns={} full_bytes={} selected_bytes={}",times[0],times[1],bytes[0],bytes[1]);
    }
    scheduler.release_request(owner,1).unwrap();
}

#[test]
fn admission_failure_identifies_limits_without_admitting_partial_work() {
    for (background, records) in [(false,false),(true,false),(false,true)] {
        let mut scheduler=fixture();
        if records {Arc::get_mut(&mut scheduler.shared).unwrap().limits.max_records=4;}
        let mut transfer=plan(1);
        if background {transfer.kind=TransferKind::Preload;}
        let count=if background {3}else{4};
        for _ in 0..count {scheduler.submit(TransferPlan {page:transfer.page.clone(),source:transfer.source.clone(),
            target:transfer.target.clone(),kind:transfer.kind,retire_source:false,queue_timeout:None}).unwrap();}
        // Terminal receipts still consume records, while no longer consuming
        // queue slots. Model that accounting independently of IO worker timing.
        if records {scheduler.shared.state.lock().queue.clear();}
        let before={let state=scheduler.shared.state.lock();(state.next,state.jobs.len(),state.queue.len(),state.background)};
        let error=scheduler.submit(transfer).unwrap_err();
        let DataFlowError::Exhausted(message)=error else {panic!("wrong error class")};
        assert!(message.contains(&format!("records_full={records}")),"{message}");
        assert!(message.contains(&format!("inflight_full={}",!background && !records)),"{message}");
        assert!(message.contains(&format!("background_full={background}")),"{message}");
        assert!(message.contains("incoming=1"));
        let mut state=scheduler.shared.state.lock();
        assert_eq!(before,(state.next,state.jobs.len(),state.queue.len(),state.background));
        // Restore membership for fixture teardown.
        if records {state.queue=state.jobs.keys().copied().collect();}
    }
}


#[test]
fn selection_keeps_blocked_waiter_priority_donation_and_cancel_detaches() {
    let scheduler=fixture();
    let mut prior=plan(1);prior.kind=TransferKind::Preload;
    let ids=[scheduler.submit(prior).unwrap().id,scheduler.submit(plan(1)).unwrap().id,scheduler.submit(plan(2)).unwrap().id];
    let mut state=scheduler.shared.state.lock();
    state.jobs.get_mut(&ids[1]).unwrap().pending.as_mut().unwrap().after=vec![ids[0]];
    let now=Instant::now();
    let selected=worker::candidates(&state,now,1000);
    assert_eq!(selected.iter().map(|v|v.0).collect::<Vec<_>>(),vec![ids[0],ids[2]]);
    assert_eq!(selected[0].1,selected[1].1);
    state.jobs.get_mut(&ids[1]).unwrap().cancel();
    let selected=worker::candidates(&state,now,1000);
    assert_eq!(selected.iter().map(|v|v.0).collect::<Vec<_>>(),vec![ids[2],ids[0]]);
}

#[test]
#[ignore = "explicit release-mode scheduler selection benchmark; no model speedup claim"]
fn benchmark_blocked_queue_selection() {
    use std::hint::black_box;
    for blocked in [0,1000,4000] {
        for mode in ["page","capacity"] {
            let mut scheduler=fixture();
            let shared=Arc::get_mut(&mut scheduler.shared).unwrap();
            shared.limits.capacity=8192;shared.limits.max_records=8192;
            for _ in 0..blocked {scheduler.submit(plan(1)).unwrap();}
            let ready=scheduler.submit(plan(2)).unwrap().id;
            let mut state=scheduler.shared.state.lock();
            if mode=="page" {state.pages.insert(plan(1).page);} else {
                let ticket=scheduler.shared.events.ticket(&key("b").location).unwrap();
                for (id,job) in &mut state.jobs {
                    if *id!=ready {job.pending.as_mut().unwrap().waiting_for=Some(vec![ticket.clone()]);}
                }
            }
            let now=Instant::now();
            for ready_count in [0,1] {
                if ready_count==0 {state.pages.insert(plan(2).page);} else {state.pages.remove(&plan(2).page);}
                let selected=worker::candidates(&state,now,1000);
                assert_eq!(selected.len(),ready_count);
                if ready_count==1 {assert_eq!(selected[0].0,ready);}
                for sample in 0..10 {
                    let start=Instant::now();
                    for _ in 0..100 {black_box(worker::candidates(black_box(&state),now,1000));}
                    println!("blocked={blocked} mode={mode} ready={ready_count} sample={sample} ns={}",start.elapsed().as_nanos()/100);
                }
            }
            drop(state);
        }
    }
}

#[test]
fn async_operation_observers_share_ledger_and_do_not_cancel_on_drop() {
    use std::{future::Future, task::{Context, Wake, Waker}};
    struct Count(std::sync::atomic::AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) { self.0.fetch_add(1, Ordering::SeqCst); }
        fn wake_by_ref(self: &Arc<Self>) { self.0.fetch_add(1, Ordering::SeqCst); }
    }
    let scheduler = fixture();
    let owner = scheduler.open_owner().unwrap();
    scheduler.submit_request(owner, 1, vec![(1, plan(1))]).unwrap();
    let count = Arc::new(Count(std::sync::atomic::AtomicUsize::new(0)));
    let waker = Waker::from(count.clone());
    let mut cx = Context::from_waker(&waker);
    let mut observers: Vec<_> = (0..32).map(|_| Box::pin(scheduler.wait_request_selected(owner, 1, &[1]))).collect();
    for observer in &mut observers { assert!(observer.as_mut().poll(&mut cx).is_pending()); }
    drop(observers.pop());
    // Pool churn and unrelated operations must not fan out to these observers.
    for _ in 0..256 {scheduler.shared.events.notify();}
    assert_eq!(count.0.load(Ordering::SeqCst),0);
    assert!(matches!(scheduler.poll_request_operation(owner, 1, Some(1)).unwrap()[0].status, TransferStatus::Queued));
    scheduler.cancel_request(owner, 1).unwrap();
    assert_eq!(count.0.load(Ordering::SeqCst), 31);
    for observer in &mut observers {
        let std::task::Poll::Ready(Ok(reports)) = observer.as_mut().poll(&mut cx) else { panic!("cancelled operation must notify observers"); };
        assert!(matches!(reports[0].status, TransferStatus::Cancelled));
    }
    let mut missing = Box::pin(scheduler.wait_request_selected(owner, 1, &[2]));
    assert!(matches!(missing.as_mut().poll(&mut cx), std::task::Poll::Ready(Err(DataFlowError::Stale(_)))));
    let mut empty = Box::pin(scheduler.wait_request_selected(owner, 1, &[]));
    assert!(matches!(empty.as_mut().poll(&mut cx), std::task::Poll::Ready(Err(DataFlowError::Invalid(_)))));
}

#[test]
fn request_release_observation_requires_retirement_not_cancellation_or_unknown_identity() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    assert!(matches!(scheduler.request_release_status(owner,1),Err(DataFlowError::Invalid(_))));
    scheduler.cancel_request(owner,1).unwrap();
    assert!(matches!(scheduler.request_release_status(owner,1),Err(DataFlowError::Invalid(_))));
    assert!(scheduler.release_request(owner,1).unwrap());
    assert_eq!(scheduler.request_release_status(owner,1).unwrap(),true);
    assert!(matches!(scheduler.request_release_status(owner,2),Err(DataFlowError::NotFound(_))));
    assert!(matches!(scheduler.request_release_status(OwnerToken {epoch:owner.epoch+1,..owner},1),Err(DataFlowError::Stale(_))));
    assert!(matches!(scheduler.request_release_status(owner,0),Err(DataFlowError::Stale(_))));
}

#[test]
fn sparse_native_ack_reclaims_jobs_without_merging_unacknowledged_holes() {
    use crate::global_param::{request_refs::GlobalRequestRefs,metadata::redis::RedisMetadata};
    let setup=fixture();
    let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:4,reserved_demand:1,max_records:1024,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,1024,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let metadata=Arc::new(RedisMetadata::new("redis://127.0.0.1:1/","local-ack",1,Duration::from_millis(5)).unwrap());
    let submit=|operation|scheduler.submit_prefix_match(owner,1,operation,
        vec![vec![(plan(1).page,key("a"))]],refs.clone(),metadata.clone(),None);
    for operation in (2..=1024).step_by(2) {
        submit(operation).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            if scheduler.poll_request(owner,1).unwrap().iter().any(|row|row.operation==operation && matches!(row.status,TransferStatus::PrefixMatched {..})) {break;}
            assert!(Instant::now()<deadline,"local prefix did not complete");
            thread::sleep(Duration::from_millis(1));
        }
        // Native ACK consumes a real completed receipt. Its optional early
        // compaction must not fail an otherwise successful terminal cleanup.
        scheduler.retire_native_operations(owner,1,vec![operation]).unwrap();
    }
    {
        let state=scheduler.shared.state.lock();let request=&state.owners[&owner.id].requests[&1];
        assert_eq!(request.retired_native.len(),512);
        assert_eq!(request.operations.len(),0,"sparse ACKs must release resource-bearing jobs");
        assert_eq!(state.jobs.len(),0);
    }
    assert!(matches!(submit(2),Err(DataFlowError::Stale(_))));
    assert!(matches!(submit(1024),Err(DataFlowError::Stale(_))));
    assert_eq!(scheduler.retire_native_operations(owner,1,vec![1024]).unwrap(),0);
    assert!(matches!(scheduler.retire_native_operations(owner,1,vec![3]),Err(DataFlowError::NotFound(_))));
    assert!(matches!(scheduler.retire_native_operations(owner,1,vec![1024,1025]),Err(DataFlowError::NotFound(_))));
    assert_eq!(scheduler.poll_request(owner,1).unwrap().len(),0,"failed ACK stays atomic");
    // An unacknowledged gap remains usable, then coalesces adjacent ranges.
    submit(3).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    while !scheduler.poll_request(owner,1).unwrap().iter().any(|row|row.operation==3 && matches!(row.status,TransferStatus::PrefixMatched {..})) {
        assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(scheduler.retire_native_operations(owner,1,vec![3]).unwrap(),1);
    assert_eq!(scheduler.retire_native_operations(owner,1,vec![514]).unwrap(),0);
    assert!(matches!(scheduler.private_native_producer_retired(owner,1,514),Err(DataFlowError::Stale(_))),
        "a real retired prefix receipt is not a private producer receipt");
    scheduler.release_request(owner,1).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    while !scheduler.request_retired(owner,1) {
        assert!(Instant::now()<deadline,"retained receipts did not drain");thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(scheduler.shared.state.lock().jobs.len(),0);
    assert_eq!(scheduler.retire_native_operations(owner,1,vec![1024]).unwrap(),0);
    scheduler.close_owner(owner).unwrap();
}

#[test]
fn full_native_ack_index_never_acknowledges_unfinished_work() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,vec![(1024,plan(1))]).unwrap();
    {
        let mut state=scheduler.shared.state.lock();
        state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&1).unwrap().retired_native=
            (1..=256).map(|id|(id*2,(id*2,false))).collect();
    }
    assert!(matches!(scheduler.retire_native_operations(owner,1,vec![1024]),Err(DataFlowError::Busy(_))));
    assert_eq!(scheduler.poll_request(owner,1).unwrap().len(),1);
    scheduler.cancel_request(owner,1).unwrap();
    // Cancelling a copy does not supply a successful native receipt.
    assert!(matches!(scheduler.retire_native_operations(owner,1,vec![1024]),Err(DataFlowError::Busy(_))));
    scheduler.release_request(owner,1).unwrap();
}


#[test]
fn retired_ranges_share_request_index_admission_budget() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    {
        let mut state=scheduler.shared.state.lock();
        state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&1).unwrap().retired_native=
            (1..=REQUEST_OPERATION_LIMIT as u64).map(|id|(id*2,(id*2,false))).collect();
    }
    assert!(matches!(scheduler.submit_request(owner,1,vec![(100000,plan(1))]),
        Err(DataFlowError::Exhausted(message)) if message=="request operation limit"));
    assert!(scheduler.shared.state.lock().jobs.is_empty());
    assert!(scheduler.release_request(owner,1).unwrap());
}

#[test]
fn prefix_discovery_can_join_an_existing_fill_without_a_capacity_wake() {
    use crate::global_param::{metadata::redis::{PublishedReplica,RedisMetadata},request_refs::GlobalRequestRefs};
    use crate::service::remote::RemoteMaterializer;
    use omni_native_runtime::task::block_on;

    let setup=fixture();
    let store=setup.shared.store.clone();
    let layout=serde_json::from_value(serde_json::json!({"version":2,"sub_axes":[["k"]],"slice_axes":[["0"]],
        "tensor":{"page_size":1,"mid_shape":[],"post_shape":[8],"dtype":"u8","dummy_prefix_rows":0,"sliding_window":null},
        "codec":{"kind":"l1_block"}})).unwrap();
    store.register_component_layout("full".into(),"kv".into(),layout).unwrap();
    let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {
        workers:1,capacity:4,reserved_demand:1,max_records:16,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,16,store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let page=plan(1).page;
    let source=key("a");let target=key("b");
    let lease=store.acquire(&page,&source).unwrap();
    let published=PublishedReplica::from_allocation(&source,lease.allocation()).unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let materializer=Arc::new(RemoteMaterializer::local(store.clone(),32).unwrap());
    let fill=block_on(materializer.begin(scope,vec![SequencePageTarget {
        page:page.clone(),sources:vec![published],target:target.clone(),valid_bytes:None,
    }])).unwrap();
    assert!(store.acquire(&page,&target).is_err(),"the existing fill is still unpublished");

    let metadata=Arc::new(RedisMetadata::new_local("prefix-existing-fill").unwrap());
    scheduler.submit_prefix_match(owner,2,1,vec![vec![(page.clone(),target.clone())]],
        refs,metadata,Some(materializer)).unwrap();
    let deadline=Instant::now()+Duration::from_secs(2);
    loop {
        let report=scheduler.poll_request(owner,2).unwrap().remove(0);
        if let TransferStatus::PrefixMatched {pages,..}=report.status {
            assert_eq!(pages,1,"the follower must match the page filled by the original owner");
            break;
        }
        if Instant::now()>=deadline {
            scheduler.cancel_request(owner,2).unwrap();
            panic!("shared prefix wait did not resume: {:?}",report.status);
        }
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(store.acquire(&page,&target).unwrap().read().unwrap(),vec![0;8]);
    drop(fill);
}

#[test]
fn prefix_reference_capacity_parks_then_resumes_and_cancel_does_not_commit() {
    use crate::global_param::{request_refs::GlobalRequestRefs,metadata::redis::RedisMetadata};
    let setup=fixture();
    let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:4,reserved_demand:1,max_records:16,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,16,1,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let first=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let borrowed=refs.acquire_batch(&first,&[(plan(1).page,key("a"))]).unwrap();
    let metadata=Arc::new(RedisMetadata::new("redis://127.0.0.1:1/","ref-capacity",1,Duration::from_millis(5)).unwrap());
    let submit=|request|scheduler.submit_prefix_match(owner,request,1,
        vec![vec![(plan(2).page,key("a"))]],refs.clone(),metadata.clone(),None).unwrap();
    let parked=|request| {
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let state=scheduler.shared.state.lock();
            let ready=state.jobs.values().any(|job|job.binding.is_some_and(|b|b.request==request)
                && job.pending.as_ref().is_some_and(|pending|pending.waiting_for.is_some()));
            drop(state);if ready {break;}
            assert!(Instant::now()<deadline,"prefix reference waiter did not park");
            thread::sleep(Duration::from_millis(1));
        }
    };
    submit(2);parked(2);
    assert_eq!(refs.held_references(),1);
    first.cancel();refs.release_request(owner,1).unwrap();
    assert_eq!(refs.held_references(),1,"borrowed readers remain charged");
    drop(borrowed);
    let report=omni_native_runtime::task::block_on(scheduler.wait_request_selected(owner,2,&[1])).unwrap();
    assert!(matches!(report[0].status,TransferStatus::PrefixMatched {..}));
    assert_eq!(refs.held_references(),1);
    submit(3);parked(3);scheduler.cancel_request(owner,3).unwrap();
    let report=omni_native_runtime::task::block_on(scheduler.wait_request_selected(owner,3,&[1])).unwrap();
    assert!(matches!(report[0].status,TransferStatus::Cancelled));
    assert_eq!(refs.held_references(),1,"cancel cannot discard another request's pin");
    scheduler.cancel_request(owner,2).unwrap();refs.release_request(owner,2).unwrap();
    assert_eq!(refs.held_references(),0);
}

#[test]
fn admission_pressure_survives_retry_selection_and_detaches_on_cancel_or_expiry() {
    let scheduler=fixture();
    let one=scheduler.submit(plan(1)).unwrap();let two=scheduler.submit(plan(2)).unwrap();
    let pool=key("b").location;let domains=HashSet::from([pool.clone()]);
    {
        let mut state=scheduler.shared.state.lock();
        for id in [one.id,two.id] {
            let job=state.jobs.get_mut(&id).unwrap();job.capacity_pressure=vec![pool.clone()];job.capacity_busy_at=Some(Instant::now());
            job.pending.as_mut().unwrap().waiting_for=Some(vec![scheduler.shared.events.ticket(&pool).unwrap()]);
        }
    }
    assert_eq!(scheduler.capacity_pressure(&domains,Duration::from_secs(60)),vec![pool.clone()]);
    // A release invalidates readiness tickets but is not a reservation promise.
    scheduler.shared.events.freed(&pool);
    assert_eq!(scheduler.capacity_pressure(&domains,Duration::from_secs(60)),vec![pool.clone()]);
    let wave=worker::take(&scheduler.shared).unwrap().unwrap();assert_eq!(wave.len(),2);
    assert_eq!(scheduler.capacity_pressure(&domains,Duration::from_secs(60)),vec![pool.clone()],"moving pending into a worker cannot erase pressure");
    {
        let mut state=scheduler.shared.state.lock();state.jobs.get_mut(&one.id).unwrap().cancel();
    }
    assert_eq!(scheduler.capacity_pressure(&domains,Duration::from_secs(60)),vec![pool.clone()]);
    {
        let mut state=scheduler.shared.state.lock();state.jobs.get_mut(&two.id).unwrap().finish(Event::AbortConfirmed,Some(Outcome::Expired));
    }
    assert!(scheduler.capacity_pressure(&domains,Duration::from_secs(60)).is_empty());
    drop(wave);
    // Queue expiry also removes pressure without a successful re-allocation.
    let scheduler=fixture();let token=scheduler.submit(plan(1)).unwrap();
    {let mut state=scheduler.shared.state.lock();let job=state.jobs.get_mut(&token.id).unwrap();
        job.capacity_pressure=vec![pool];job.capacity_busy_at=Some(Instant::now());job.deadline=Some(Instant::now());}
    let _=worker::take(&scheduler.shared);
    assert!(scheduler.capacity_pressure(&domains,Duration::from_secs(60)).is_empty());
}

#[test]
fn admission_busy_age_expires_without_polling_renewal_or_resource_release() {
    let scheduler=fixture();let token=scheduler.submit(plan(1)).unwrap();
    let pool=key("b").location;let domains=HashSet::from([pool.clone()]);
    let at=Instant::now()-Duration::from_secs(1);
    {let mut state=scheduler.shared.state.lock();let job=state.jobs.get_mut(&token.id).unwrap();
        job.capacity_pressure=vec![pool.clone()];job.capacity_busy_at=Some(at);}
    for _ in 0..3 {
        assert_eq!(scheduler.capacity_pressure(&domains,Duration::from_secs(60)),vec![pool.clone()]);
        assert!(scheduler.capacity_pressure(&domains,Duration::from_millis(20)).is_empty());
    }
    let state=scheduler.shared.state.lock();let job=&state.jobs[&token.id];
    assert_eq!(job.capacity_busy_at,Some(at),"querying Busy must not renew its age");
    assert_eq!(job.capacity_pressure,vec![pool],"expiry is advisory, not allocator cleanup");
}

#[test]
fn existing_scope_lookup_does_not_admit_cleanup_requests() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    assert!(scheduler.existing_request_scope(owner,u64::MAX).is_err());
    assert_eq!(scheduler.shared.state.lock().requests,0);
    let scope=scheduler.request_scopes(&[(owner,7)]).unwrap().remove(0);
    assert!(Arc::ptr_eq(&scope,&scheduler.existing_request_scope(owner,7).unwrap()));
    assert!(scheduler.existing_request_scope(owner,8).is_err());
    assert!(scheduler.existing_request_scope(OwnerToken {epoch:owner.epoch+1,id:owner.id},7).is_err());
    assert_eq!(scheduler.shared.state.lock().requests,1);
    scheduler.cancel_request(owner,7).unwrap();
    assert!(scheduler.existing_request_scope(owner,7).is_err());
    assert_eq!(scheduler.shared.state.lock().requests,1);
}

#[test]
fn preload_session_index_routes_across_request_owners_without_owning_jobs() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let producer=scheduler.open_owner().unwrap();
    let metadata=Arc::new(crate::global_param::metadata::redis::RedisMetadata::new("redis://127.0.0.1:1/","routing",1,Duration::from_millis(5)).unwrap());
    let config=crate::service::remote::RemoteConfig {bind:"127.0.0.1:1".parse().unwrap(),namespace:"routing".into(),token_env:"unused".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None,preload_max_metadata_bytes:65536,preload_collection_timeout_ms:300000};
    scheduler.submit_preload_source(owner,1,1,"shared".into(),PreloadTarget {role:"consumer".into(),endpoint:"127.0.0.1:2".into(),parameters:vec!["kv".into()],revision:"r".into(),placement:Default::default(),direction:Default::default()},metadata,config).unwrap();
    scheduler.request_scopes(&[(producer,1)]).unwrap()[0].bind_session("shared").unwrap();
    scheduler.request_scopes(&[(producer,2)]).unwrap()[0].bind_session("unrelated").unwrap();
    {
        let state=scheduler.shared.state.lock();
        assert_eq!(preload_mailboxes(&state,Binding {owner:producer.id,request:1}).len(),1);
        assert!(preload_mailboxes(&state,Binding {owner:producer.id,request:2}).is_empty());
    }
    scheduler.cancel_preload(owner,1,1).unwrap();
    assert!(preload_mailboxes(&scheduler.shared.state.lock(),Binding {owner:producer.id,request:1}).is_empty());
    assert!(!scheduler.release_request(owner,1).unwrap(),"cancellation alone is not a physical drain");
    // This fixture has no worker tasks. Drive the original source cancellation
    // Future and apply its actual terminal receipt before checking retirement.
    let (id,pending)={let mut state=scheduler.shared.state.lock();
        let id=state.owners[&owner.id].requests[&1].operations[&1].job;
        state.queue.remove(&id);let job=state.jobs.get_mut(&id).unwrap();job.launch();(id,job.pending.take().unwrap())};
    let finished=omni_native_runtime::task::block_on(preload_source::run(&scheduler.shared,vec![(id,pending)]));
    for (id,pending,event,outcome) in finished {
        let mut state=scheduler.shared.state.lock();state.jobs.get_mut(&id).unwrap().finish(event,outcome);release_target(&mut state,&pending.plan);
    }
    assert!(scheduler.release_request(owner,1).unwrap());
    assert!(scheduler.shared.state.lock().preload_sessions.is_empty());
    assert!(scheduler.request_scopes(&[(producer,1)]).unwrap()[0].check().is_ok());
    scheduler.close_owner(producer).unwrap();scheduler.close_owner(owner).unwrap();
}

#[test]
fn cancelled_preload_source_drains_before_live_aged_background() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let metadata=Arc::new(crate::global_param::metadata::redis::RedisMetadata::new("redis://127.0.0.1:1/","cancel-drain",1,Duration::from_millis(5)).unwrap());
    for request in [1,2] {
        let config=crate::service::remote::RemoteConfig {bind:"127.0.0.1:1".parse().unwrap(),namespace:"cancel-drain".into(),token_env:"unused".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None,preload_max_metadata_bytes:65536,preload_collection_timeout_ms:300000};
        scheduler.submit_preload_source(owner,request,1,format!("session-{request}"),PreloadTarget {role:"consumer".into(),endpoint:"127.0.0.1:2".into(),parameters:vec!["kv".into()],revision:"r".into(),placement:Default::default(),direction:Default::default()},metadata.clone(),config).unwrap();
    }
    {
        let mut state=scheduler.shared.state.lock();
        for job in state.jobs.values_mut() {job.created=Instant::now()-Duration::from_secs(2);}
    }
    assert!(!scheduler.release_request(owner,1).unwrap(),"intent cannot retire the original source before its close Future");
    // Use the production selector, not a manually forced queue removal. An
    // active aged subscription must not indefinitely preempt physical drain.
    let wave=match worker::take(&scheduler.shared) {Ok(Some(wave))=>wave,_=>panic!("cancelled source must remain runnable")};
    assert_eq!(wave.len(),1);
    assert_eq!(scheduler.shared.state.lock().jobs[&wave[0].0].binding.unwrap().request,1,
        "live aged subscriptions must not starve an accepted request release");
    assert!(!scheduler.request_release_status(owner,1).unwrap());
    let finished=omni_native_runtime::task::block_on(preload_source::run(&scheduler.shared,wave));
    for (id,pending,event,outcome) in finished {
        assert_eq!(event,Event::AbortConfirmed);
        let mut state=scheduler.shared.state.lock();
        state.jobs.get_mut(&id).unwrap().finish(event,outcome);
        state.end_execution(id);
        release_target(&mut state,&pending.plan);
    }
    assert!(scheduler.release_request(owner,1).unwrap());
    assert!(scheduler.existing_request_scope(owner,2).unwrap().check().is_ok(),"draining one request preserves its live sibling");
    scheduler.close_owner(owner).unwrap();
}

#[test]
fn demand_without_assigned_preloads_does_not_construct_another_page_inventory() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    let scope=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);
    let target=key("b");let built=std::cell::Cell::new(0usize);
    let pages=(0..4096).map(|id| {
        built.set(built.get()+1);
        (plan(id).page,&target)
    });
    assert!(preload::demand_ready(&scheduler.shared,&scope,pages).unwrap());
    assert_eq!(built.get(),0,"normal demand must not allocate a duplicate KV page inventory");
}

#[test]
fn exclusive_receiver_scope_survives_original_job_retirement() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    {
        let mut state=scheduler.shared.state.lock();
        let request=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&1).unwrap();
        // Completion/compaction may remove all jobs, but not scope ownership.
        request.exclusive_receiver=true;
        request.retired_operation=Some(1);
    }
    assert!(scheduler.submit_request(owner,1,vec![(2,plan(2))]).is_err());
    assert!(scope.check().is_ok(),"rejected admission must not cancel the receiver scope");
    scheduler.submit_request(owner,2,vec![(1,plan(1))]).unwrap();
}

#[test]
#[ignore = "diagnostic microbenchmark; no latency assertion or model CI claim"]
fn measure_demand_without_preloads_against_live_job_inventory() {
    for jobs in [0,128,1024,4096] {
        let mut scheduler=fixture();
        let limits=&mut Arc::get_mut(&mut scheduler.shared).unwrap().limits;
        limits.capacity=8192;limits.max_records=16384;
        let owner=scheduler.open_owner().unwrap();
        for operation in 1..=jobs {
            scheduler.submit_request(owner,1,vec![(operation,plan(1))]).unwrap();
        }
        let scope=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);
        let target=key("b");let page=plan(1).page;
        assert_eq!(scheduler.shared.state.lock().jobs.len(),jobs as usize);
        let mut samples=Vec::new();
        for _ in 0..5 {
            let start=std::time::Instant::now();
            for _ in 0..2000 {
                assert!(preload::demand_ready(&scheduler.shared,&scope,
                    std::iter::once((std::hint::black_box(&page),&target))).unwrap());
            }
            samples.push(start.elapsed().as_nanos() as f64/2000.0);
        }
        samples.sort_by(f64::total_cmp);
        eprintln!("DEMAND_NO_PRELOAD jobs={jobs} median_ns={} samples_ns={samples:?}",samples[2]);
    }
}

#[test]
fn receiver_index_retains_cancelled_job_until_original_physical_drain() {
    use crate::{global_param::metadata::redis::RedisMetadata,lifecycle::RequestScope};
    struct Never;
    impl SequenceMaterializer for Never {
        fn begin(&self,_:Arc<RequestScope>,_:Vec<SequencePageTarget>)->crate::global_param::transfers::sequence_materializer::MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
            panic!("cancelled collection must not start copying")
        }
    }
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let metadata=Arc::new(RedisMetadata::new("redis://127.0.0.1:1/","receiver-index",1,Duration::from_millis(5)).unwrap());
    let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let _peer=std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    scheduler.submit_preload_receiver(owner,1,1,vec![PreloadBinding {fallback:None,parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),bytes:8,target:key("b"),page_stripe:None}],
        metadata,Arc::new(Never),listener.accept().unwrap().0,16,1<<20,Box::new(||{})).unwrap();
    scheduler.submit_request(owner,2,vec![(1,plan(1))]).unwrap();
    let id={let state=scheduler.shared.state.lock();
        let id=state.owners[&owner.id].requests[&1].operations[&1].job;
        assert_eq!(state.preload_receivers,BTreeSet::from([id]));id};
    assert!(!scheduler.release_request(owner,1).unwrap());
    let pending={let mut state=scheduler.shared.state.lock();
        assert!(state.preload_receivers.contains(&id),"cancel is not physical retirement");
        state.queue.remove(&id);let job=state.jobs.get_mut(&id).unwrap();job.launch();job.pending.take().unwrap()};
    for (id,pending,event,outcome) in omni_native_runtime::task::block_on(preload::run(&scheduler.shared,vec![(id,pending)])) {
        let mut state=scheduler.shared.state.lock();state.jobs.get_mut(&id).unwrap().finish(event,outcome);release_target(&mut state,&pending.plan);
    }
    assert!(scheduler.release_request(owner,1).unwrap());
    let state=scheduler.shared.state.lock();
    assert!(state.preload_receivers.is_empty());assert!(!state.jobs.contains_key(&id));
    assert!(!state.jobs.is_empty(),"unrelated jobs remain in their original ledger");
}

#[test]
fn repeated_child_batches_preserve_retirement_and_original_parent() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    let first=vec![(2,"first".into()),(3,"empty".into())];
    scheduler.begin_request_child_batch(owner,1,11,&first).unwrap();
    assert!(scheduler.release_request(owner,2).unwrap());
    assert!(scheduler.request_retired(owner,2));
    scheduler.begin_request_child_batch(owner,1,11,&first).unwrap();
    assert!(scheduler.request_retired(owner,2),"replay cannot recreate a retired child");
    assert!(scheduler.begin_request_child_batch(owner,1,11,&[(4,"changed".into())]).is_err());
    assert!(scheduler.begin_request_child_batch(owner,1,12,&[(3,"overlap".into()),(4,"new".into())]).is_err());
    assert!(!scheduler.shared.state.lock().owners[&owner.id].requests.contains_key(&4));
    scheduler.begin_request_child_batch(owner,1,12,&[(4,"second".into())]).unwrap();
    assert_eq!(scheduler.request_family(owner,1).unwrap(),vec![2,3,4,1]);
    assert!(scheduler.begin_request_children(owner,1,&[(5,"legacy".into())]).is_err());
    assert!(scheduler.begin_request_child_batch(owner,4,1,&[(5,"nested".into())]).is_err());
    let children=scheduler.request_scopes(&[(owner,3),(owner,4)]).unwrap();
    assert!(scheduler.release_request(owner,1).unwrap());
    assert!(children.iter().all(|scope|scope.check().is_err()));
    for id in 1..=4 {assert!(scheduler.request_retired(owner,id));}
    assert!(scheduler.begin_request_child_batch(owner,1,11,&first).is_err());
    scheduler.close_owner(owner).unwrap();
}

#[test]
fn child_batch_cannot_append_to_legacy_or_exceed_history_bound() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    scheduler.begin_request_children(owner,1,&[(2,"legacy".into())]).unwrap();
    assert!(scheduler.begin_request_child_batch(owner,1,1,&[(3,"batch".into())]).is_err());
    scheduler.release_request(owner,1).unwrap();
    scheduler.request_scopes(&[(owner,10)]).unwrap();
    let bound=scheduler.shared.limits.max_records;
    for index in 0..bound {
        let child=11+index as u64;
        scheduler.begin_request_child_batch(owner,10,index as u64+1,&[(child,"session".into())]).unwrap();
        assert!(scheduler.release_request(owner,child).unwrap());
    }
    assert!(matches!(scheduler.begin_request_child_batch(owner,10,bound as u64+1,
        &[(11+bound as u64,"excess".into())]),Err(DataFlowError::Exhausted(_))));
    // Bounded history must still permit an exact old replay, without revival.
    scheduler.begin_request_child_batch(owner,10,1,&[(11,"session".into())]).unwrap();
    assert!(scheduler.request_retired(owner,11));
    scheduler.release_request(owner,10).unwrap();scheduler.close_owner(owner).unwrap();
}

#[test]
fn checkpoint_staging_multirank_credit_waits_for_delivery_and_release() {
    use std::{future::Future,task::{Context,Poll,Wake,Waker}};
    struct Noop; impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let declaration=CheckpointStagingDeclaration {rows:1,participants:vec![0,1],first_end:4,stride:4,lookahead:0,identity_prefix:vec![]};
    scheduler.register_checkpoint_staging(owner,1,1,declaration.clone()).unwrap();
    assert!(scheduler.register_checkpoint_staging(owner,1,1,CheckpointStagingDeclaration {rows:2,..declaration}).is_err());
    for participant in [0,1] {
        let value=omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,participant,4)).unwrap();
        assert_eq!(value["row"],0);
    }
    let mut next=std::pin::pin!(scheduler.next_checkpoint_staging(owner,1,1));
    scheduler.complete_checkpoint_staging(owner,1,1,0,4,Some(vec!["a".into();4])).unwrap();
    assert!(matches!(next.as_mut().poll(&mut cx),Poll::Pending));
    scheduler.complete_checkpoint_staging(owner,1,1,1,4,None).unwrap();
    assert!(matches!(next.as_mut().poll(&mut cx),Poll::Ready(Ok(_))));
    let mut waiting=std::pin::pin!(scheduler.acquire_checkpoint_staging(owner,1,1,0,8));
    assert!(matches!(waiting.as_mut().poll(&mut cx),Poll::Pending));
    assert!(scheduler.release_checkpoint_staging(owner,1,1,8).is_err());
    scheduler.release_checkpoint_staging(owner,1,1,4).unwrap();
    assert!(matches!(waiting.as_mut().poll(&mut cx),Poll::Ready(Ok(_))));
    assert!(scheduler.complete_checkpoint_staging(owner,1,1,1,4,None).is_err());
    assert!(omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,1,4)).is_err());
}

#[test]
fn checkpoint_staging_cancel_wakes_capacity_and_completion_waiters() {
    use std::{future::Future,task::{Context,Poll,Wake,Waker}};
    struct Noop; impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.register_checkpoint_staging(owner,1,1,CheckpointStagingDeclaration {rows:1,participants:vec![0],first_end:1,stride:1,lookahead:0,identity_prefix:vec![]}).unwrap();
    omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,0,1)).unwrap();
    let mut waiting=std::pin::pin!(scheduler.acquire_checkpoint_staging(owner,1,1,0,2));
    let mut next=std::pin::pin!(scheduler.next_checkpoint_staging(owner,1,1));
    assert!(matches!(waiting.as_mut().poll(&mut cx),Poll::Pending));
    assert!(matches!(next.as_mut().poll(&mut cx),Poll::Pending));
    scheduler.cancel_request(owner,1).unwrap();
    assert!(matches!(waiting.as_mut().poll(&mut cx),Poll::Ready(Err(DataFlowError::Cancelled))));
    assert!(matches!(next.as_mut().poll(&mut cx),Poll::Ready(Err(DataFlowError::Cancelled))));
}

#[test]
fn checkpoint_staging_closed_empty_stream_terminates_without_credit_fabrication() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.register_checkpoint_staging(owner,1,1,CheckpointStagingDeclaration {rows:1,participants:vec![0],first_end:1,stride:1,lookahead:0,identity_prefix:vec![]}).unwrap();
    scheduler.close_checkpoint_staging(owner,1,1,None,false).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(scheduler.next_checkpoint_staging(owner,1,1)).unwrap(),serde_json::Value::Null);
    assert!(omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,0,1)).is_err());
    assert!(scheduler.release_checkpoint_staging(owner,1,1,1).is_err());
}

#[test]
fn checkpoint_staging_authorization_and_stop_clipping_do_not_publish_speculation() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.register_checkpoint_staging(owner,1,1,CheckpointStagingDeclaration {rows:2,participants:vec![0],first_end:2,stride:2,lookahead:0,identity_prefix:vec![]}).unwrap();
    for end in [2,4] {
        omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,0,end)).unwrap();
        scheduler.complete_checkpoint_staging(owner,1,1,0,end,None).unwrap();
    }
    assert!(scheduler.close_checkpoint_staging(owner,1,1,Some(2),false).is_err());
    scheduler.authorize_checkpoint_staging(owner,1,1,2,vec!["a".into(),"b".into()]).unwrap();
    scheduler.close_checkpoint_staging(owner,1,1,Some(2),false).unwrap();
    let receipt=omni_native_runtime::task::block_on(scheduler.next_checkpoint_staging(owner,1,1)).unwrap();
    assert_eq!(receipt["end"],2);
    scheduler.release_checkpoint_staging(owner,1,1,2).unwrap();
    assert!(omni_native_runtime::task::block_on(scheduler.next_checkpoint_staging(owner,1,1)).unwrap().is_null());
}

#[test]
fn checkpoint_staging_abort_admission_does_not_fabricate_row_release() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.register_checkpoint_staging(owner,1,1,CheckpointStagingDeclaration {rows:1,participants:vec![0],first_end:1,stride:1,lookahead:0,identity_prefix:vec![]}).unwrap();
    omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,0,1)).unwrap();
    scheduler.close_checkpoint_staging(owner,1,1,None,true).unwrap();
    assert!(matches!(omni_native_runtime::task::block_on(scheduler.next_checkpoint_staging(owner,1,1)),Err(DataFlowError::Cancelled)));
    assert!(matches!(omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,0,2)),Err(DataFlowError::Cancelled)));
    assert!(scheduler.release_checkpoint_staging(owner,1,1,1).is_err());
    // Existing physical copy may still complete after admission stops.
    scheduler.complete_checkpoint_staging(owner,1,1,0,1,None).unwrap();
}

#[test]
fn checkpoint_staging_lookahead_requires_successor_identity_before_publication() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.register_checkpoint_staging(owner,1,1,CheckpointStagingDeclaration {
        rows:1,participants:vec![0],first_end:4,stride:4,lookahead:1,identity_prefix:vec![]}).unwrap();
    omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,0,4)).unwrap();
    assert!(scheduler.complete_checkpoint_staging(owner,1,1,0,4,Some(vec!["a".into();4])).is_err());
    scheduler.complete_checkpoint_staging(owner,1,1,0,4,None).unwrap();
    assert!(scheduler.authorize_checkpoint_staging(owner,1,1,4,vec!["a".into();4]).is_err());
    let identities=vec!["a".into(),"b".into(),"c".into(),"d".into(),"successor".into()];
    scheduler.authorize_checkpoint_staging(owner,1,1,4,identities.clone()).unwrap();
    let mut changed=identities.clone();changed[4]="different".into();
    assert!(scheduler.authorize_checkpoint_staging(owner,1,1,4,changed).is_err());
    scheduler.close_checkpoint_staging(owner,1,1,Some(4),false).unwrap();
    let receipt=omni_native_runtime::task::block_on(scheduler.next_checkpoint_staging(owner,1,1)).unwrap();
    assert_eq!(receipt["hash_ids"],serde_json::json!(identities));
    scheduler.release_checkpoint_staging(owner,1,1,4).unwrap();
}

#[test]
fn read_holder_reclaim_wake_does_not_cycle_through_an_unblocked_pool() {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan,
        allocation_group::{AllocationGroup,AllocationBranch}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let group=AllocationGroup {persistent_workspace:false,reuse:None,
        aligned:false,branches:[key("a"),key("b")].into_iter().enumerate()
            .map(|(branch,target)|AllocationBranch {branch:branch as u64,plan:AllocationPlan {
                target,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}}).collect()};
    for request in [1,2] {scheduler.submit_allocation_groups(owner,request,vec![(1,group.clone())],refs.clone()).unwrap();}
    let pool=key("a").location;
    let old=scheduler.shared.events.ticket(&pool).unwrap();
    scheduler.shared.events.freed(&pool);
    let current=scheduler.shared.events.ticket(&pool).unwrap();
    let reclaim=scheduler.shared.events.reclaim_ticket(&pool).unwrap();
    scheduler.shared.events.reclaimable(std::slice::from_ref(&pool));
    let mut state=scheduler.shared.state.lock();
    let ids=state.queue.iter().copied().collect::<Vec<_>>();assert_eq!(ids.len(),2);
    // Earlier newcomer observes a physical free; the later reader-holder has
    // only a reclaim wake. Both need the other, currently unblocked pool too.
    let newcomer=state.jobs.get_mut(&ids[0]).unwrap();
    newcomer.allocation_blocked=vec![(pool.clone(),old.clone())];
    newcomer.pending.as_mut().unwrap().waiting_for=Some(vec![old]);
    let holder=state.jobs.get_mut(&ids[1]).unwrap();
    holder.allocation_growth=true;holder.allocation_read_pools=vec![pool.clone()];
    holder.allocation_blocked=vec![(pool,current.clone())];
    holder.pending.as_mut().unwrap().waiting_for=Some(vec![current,reclaim]);
    let eligible=worker::candidates(&state,Instant::now(),1000).into_iter().map(|(id,_,_)|id).collect::<Vec<_>>();
    assert_eq!(eligible,vec![ids[1]],"holder must retry reclaim without acquiring a FIFO claim on the free pool");
}

#[test]
fn deployment_shutdown_racing_child_admission_never_leaves_partial_family() {
    for iteration in 0..64 {
        let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
        let fence=Arc::new(crate::lifecycle::AdmissionFence::new("root".into()));
        scheduler.request_scopes(&[(owner,1)]).unwrap()[0].bind_admission(fence.clone()).unwrap();
        let children=(2..258).map(|id|(id,format!("child-{id}"))).collect::<Vec<_>>();
        let barrier=Arc::new(std::sync::Barrier::new(2));let other=barrier.clone();
        let closer=thread::spawn(move || {other.wait();for _ in 0..iteration {thread::yield_now();}fence.close();});
        barrier.wait();let result=scheduler.begin_request_children(owner,1,&children);closer.join().unwrap();
        {
            let state=scheduler.shared.state.lock();let record=&state.owners[&owner.id];
            let expected=if result.is_ok() {257}else{1};
            assert_eq!(record.requests.len(),expected);
            assert_eq!(record.requests[&1].children.len(),expected-1);
            assert_eq!(state.requests,expected);
            assert_eq!(record.unreleased,expected);
        }
        scheduler.cancel_request(owner,1).unwrap();
        assert!(scheduler.shared.state.lock().owners[&owner.id].requests.values().all(|record|record.cancelled));
    }
}

#[test]
fn atomic_request_batch_resolves_backward_edges_and_replays_original_jobs() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let specs=||vec![(10,(plan(1),vec![])),(20,(plan(2),vec![10]))];
    scheduler.submit_request_work(owner,1,"atomic_copy",specs(),|items|Ok(items.into_iter().map(|(_, (plan,after))|
        Pending {plan:WorkPlan::Copy(plan),bytes:8,waiting_for:None,after,frontier:vec![]}).collect())).unwrap();
    {
        let state=scheduler.shared.state.lock();
        let first=operation_job(&state,owner,1,10).unwrap();let second=operation_job(&state,owner,1,20).unwrap();
        assert_eq!(state.jobs[&second].pending.as_ref().unwrap().after,vec![first]);
        assert_eq!(state.jobs.len(),2);
    }
    scheduler.submit_request_work(owner,1,"atomic_copy",specs(),|_|panic!("replay must not construct replacement work")).unwrap();
    assert_eq!(scheduler.shared.state.lock().jobs.len(),2);
    assert!(scheduler.submit_request_work(owner,1,"atomic_copy",vec![(20,(plan(2),Vec::<u64>::new()))],|_|panic!("changed replay must fail before preparation")).is_err());
    scheduler.cancel_request(owner,1).unwrap();
    assert!(scheduler.poll_request(owner,1).unwrap().iter().all(|report|matches!(report.status,TransferStatus::Cancelled)));
}

#[test]
fn atomic_request_batch_rejects_forward_edges_and_capacity_without_partial_admission() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let submit=|request,items|scheduler.submit_request_work(owner,request,"atomic_copy",items,|items:Vec<(u64,(TransferPlan,Vec<u64>))>|Ok(items.into_iter().map(|(_, (plan,after))|
        Pending {plan:WorkPlan::Copy(plan),bytes:8,waiting_for:None,after,frontier:vec![]}).collect()));
    assert!(submit(1,vec![(10,(plan(1),vec![20])),(20,(plan(2),vec![]))]).is_err());
    assert!(scheduler.shared.state.lock().jobs.is_empty());
    scheduler.submit_request(owner,2,vec![(1,plan(1)),(2,plan(2))]).unwrap();
    assert!(submit(1,vec![(10,(plan(1),vec![])),(20,(plan(2),vec![10])),(30,(plan(1),vec![20]))]).is_err());
    let state=scheduler.shared.state.lock();
    assert_eq!(state.jobs.len(),2);
    assert!(operation_job(&state,owner,1,10).is_err());
}

#[test]
fn allocation_pipeline_bounds_each_pool_and_allows_queued_cancel() {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan,
        allocation_group::{AllocationGroup,AllocationBranch}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    for (request,targets) in [(1,vec![key("a")]),(2,vec![key("a"),key("b")]),(3,vec![key("a")]),(4,vec![key("b")])] {
        let group=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,
            branches:targets.into_iter().enumerate().map(|(branch,target)|AllocationBranch {branch:branch as u64,
                plan:AllocationPlan {target,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}}).collect()};
        scheduler.submit_allocation_groups(owner,request,vec![(1,group)],refs.clone()).unwrap();
    }
    let mut state=scheduler.shared.state.lock();let ids=state.queue.iter().copied().collect::<Vec<_>>();
    let eligible=|state:&State|worker::candidates(state,Instant::now(),1000).into_iter().map(|(id,_,_)|id).collect::<Vec<_>>();
    assert_eq!(eligible(&state),vec![ids[0]],"a waiting head must retain FIFO order across both pools");
    let first=state.jobs.get_mut(&ids[0]).unwrap().pending.take();state.queue.remove(&ids[0]);state.executing_ids.insert(ids[0]);
    assert!(eligible(&state).contains(&ids[1]),"one successor may overlap a running owner");
    let second=state.jobs.get_mut(&ids[1]).unwrap().pending.take();state.queue.remove(&ids[1]);state.executing_ids.insert(ids[1]);
    assert!(!eligible(&state).contains(&ids[2]),"two active owners block a third newcomer in A");
    assert!(eligible(&state).contains(&ids[3]),"B still has only one active owner");
    drop(state);
    scheduler.cancel_request(owner,3).unwrap();
    let mut state=scheduler.shared.state.lock();
    assert!(state.jobs.get(&ids[2]).is_none_or(|job|job.progress().terminal()),"queued cancellation must complete despite occupied admission slots");
    state.jobs.get_mut(&ids[0]).unwrap().pending=first;
    state.jobs.get_mut(&ids[1]).unwrap().pending=second;
    state.executing_ids.remove(&ids[0]);state.queue.insert(ids[0]);state.executing_ids.remove(&ids[1]);state.queue.insert(ids[1]);
}

#[test]
fn allocation_capacity_hint_preserves_queued_fifo_and_invalidates_changed_demand() {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,128,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let submit=|request|scheduler.submit_allocation_groups(owner,request,vec![(1,AllocationPlan {
        target:key("b"),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}.into())],refs.clone()).unwrap();
    for request in 1..=3 {submit(request);}
    let hint={let state=scheduler.shared.state.lock();worker::AllocationDemandSnapshot::capture(&state).unwrap()}
        .sample(&scheduler.shared.store);
    let mut state=scheduler.shared.state.lock();let ids=state.queue.iter().copied().collect::<Vec<_>>();
    assert_eq!(worker::candidates_with_capacity(&state,&hint),vec![ids[0]],"free capacity cannot pass a queued head");
    let first=state.jobs.get_mut(&ids[0]).unwrap().pending.take();state.queue.remove(&ids[0]);state.executing_ids.insert(ids[0]);
    let second=state.jobs.get_mut(&ids[1]).unwrap().pending.take();state.queue.remove(&ids[1]);state.executing_ids.insert(ids[1]);
    assert!(worker::candidates_with_capacity(&state,&hint).is_empty(),"queued-to-executing invalidates the sampled prefix budget");
    let fresh=worker::AllocationDemandSnapshot::capture(&state).unwrap();drop(state);
    let fresh=fresh.sample(&scheduler.shared.store);let state=scheduler.shared.state.lock();
    assert_eq!(worker::candidates_with_capacity(&state,&fresh),vec![ids[2]],"a fresh prefix fits beside the original executing jobs");
    drop(state);submit(4);
    let mut state=scheduler.shared.state.lock();
    assert!(worker::candidates_with_capacity(&state,&hint).is_empty(),"a newly admitted allocation invalidates the pool sample");
    let fresh=worker::AllocationDemandSnapshot::capture(&state).unwrap();drop(state);
    let fresh=fresh.sample(&scheduler.shared.store);let mut state=scheduler.shared.state.lock();
    assert_eq!(worker::candidates_with_capacity(&state,&fresh),vec![ids[2]],"even ample capacity cannot pass the older queued allocation");
    state.jobs.get_mut(&ids[0]).unwrap().pending=first;state.executing_ids.remove(&ids[0]);state.queue.insert(ids[0]);
    state.jobs.get_mut(&ids[1]).unwrap().pending=second;state.executing_ids.remove(&ids[1]);state.queue.insert(ids[1]);drop(state);
    scheduler.cancel_request(owner,4).unwrap();
    let state=scheduler.shared.state.lock();
    assert_eq!(worker::candidates_with_capacity(&state,&hint),vec![ids[0]],"original FIFO remains after cancellation");
}

#[test]
fn allocation_capacity_hint_samples_queued_burst_before_launch_and_preserves_idle_skip() {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan};
    // This test exercises a usable ample-capacity hint across queued→active
    // movement. Scarce and independent-pool cases have separate real pools.
    let backend=Arc::new(LocalTransport::default());
    for pool in ["a","b"] {backend.register_location(key(pool).location,16,8).unwrap();}
    let mut scheduler=fixture_with_store(Arc::new(ReplicaStore::new(backend)));
    Arc::get_mut(&mut scheduler.shared).unwrap().limits.capacity=16;
    let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,128,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let submit=|request|scheduler.submit_allocation_groups(owner,request,vec![(1,AllocationPlan {
        target:key("b"),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}.into())],refs.clone()).unwrap();
    submit(1);
    assert!(!worker::samples_allocation_capacity(&scheduler.shared),"C1 needs neither a full inventory scan nor pool queries");
    for request in 2..=8 {submit(request);}
    assert!(worker::samples_allocation_capacity(&scheduler.shared),"queued8/active0 must sample before any launch can publish a negative scan");
    let mut state=scheduler.shared.state.lock();let ids=state.queue.iter().copied().collect::<Vec<_>>();
    let mut work=Vec::new();for id in &ids[..2] {
        work.push(state.jobs.get_mut(id).unwrap().pending.take());state.queue.remove(id);state.begin_execution(*id);
    }
    drop(state);
    assert!(worker::samples_allocation_capacity(&scheduler.shared),"queued→active movement cannot invalidate the sampling threshold");
    let mut state=scheduler.shared.state.lock();
    state.idle_scan=Some((scheduler.shared.events.observe(),None));drop(state);
    assert!(!worker::samples_allocation_capacity(&scheduler.shared),"same-revision negative scans retain their original fast path");
    let mut state=scheduler.shared.state.lock();state.idle_scan=None;scheduler.shared.idle_rev_all.store(u64::MAX,Ordering::Release);
    for (id,pending) in ids.iter().zip(work) {
        state.jobs.get_mut(id).unwrap().pending=pending;state.end_execution(*id);state.queue.insert(*id);
    }
}

#[test]
fn allocation_capacity_projection_overflow_and_pool_query_failure_keep_fifo() {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan,
        allocation_group::{AllocationGroup,AllocationBranch}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,128,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let build=|group:AllocationGroup|Job::new(Pending {plan:WorkPlan::Allocation(AllocationWork {
        plan:group.into(),refs:refs.clone(),scope:scope.clone(),operation:1,preload_retry:Mutex::new(None),wait_override:None}),
        bytes:8,waiting_for:None,after:vec![],frontier:vec![]},Instant::now(),None,false);
    let branch=|target:ReplicaKey,scratch_pages|AllocationBranch {branch:0,plan:AllocationPlan {
        target,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages, cow_copy_bytes: Vec::new()}};
    let overflow=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,
        branches:vec![branch(key("b"),usize::MAX),branch(key("b"),1)]};
    assert!(build(overflow).allocation_write_needs.is_none());
    let mut ids=Vec::new();let mut pending=Vec::new();
    {let mut state=scheduler.shared.state.lock();
        for id in 10..13 {
            let job=build(AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,
                branches:vec![branch(key("unregistered"),1)]});
            state.jobs.insert(id,job);state.queue.insert(id);ids.push(id);
        }
        for id in &ids[..2] {pending.push(state.jobs.get_mut(id).unwrap().pending.take());state.queue.remove(id);state.executing_ids.insert(*id);}
    }
    let hint={let state=scheduler.shared.state.lock();worker::AllocationDemandSnapshot::capture(&state).unwrap()}
        .sample(&scheduler.shared.store);
    let mut state=scheduler.shared.state.lock();
    assert!(worker::candidates_with_capacity(&state,&hint).is_empty(),"pool query errors cannot grant overlap");
    for (id,work) in ids.iter().zip(pending) {state.jobs.get_mut(id).unwrap().pending=work;state.executing_ids.remove(id);state.queue.insert(*id);}
    for id in ids {state.queue.remove(&id);state.jobs.remove(&id);}
}

#[test]
#[ignore = "controlled real Host COW scheduler A/B; run alone on the benchmark worker"]
fn allocation_capacity_hint_local_cost() {omni_native_runtime::task::block_on(async {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan,
        allocation_group::{AllocationGroup,AllocationBranch}};
    use crate::Transport;
    let concurrency=std::env::var("CAPACITY_BENCH_CONCURRENCY").ok().map(|v|v.parse::<usize>().unwrap()).unwrap_or(128);
    assert!([1,8,128].contains(&concurrency));
    async fn one(concurrency:usize,candidate:bool)->(f64,f64,f64) {
        let backend=Arc::new(LocalTransport::default());
        for pool in ["a","b"] {backend.register_location(key(pool).location,4,8).unwrap();}
        let bytes=[262144,2048,256,256];
        let source_keys=(0..4).map(|field|key(&format!("source-{field}"))).collect::<Vec<_>>();
        let target_keys=(0..4).map(|field|key(&format!("target-{field}"))).collect::<Vec<_>>();
        for field in 0..4 {
            backend.register_location(source_keys[field].location.clone(),2,bytes[field]).unwrap();
            backend.register_location(target_keys[field].location.clone(),concurrency*2+8,bytes[field]).unwrap();
        }
        let store=Arc::new(ReplicaStore::new(backend.clone()));let mut scheduler=fixture_with_store(store.clone());
        {let shared=Arc::get_mut(&mut scheduler.shared).unwrap();
            shared.limits=TransferLimits {workers:8,capacity:1024,reserved_demand:128,
                max_records:4096,max_active_bytes:1<<30,aging_ms:100};}
        let mut branches=Vec::new();
        for field in 0..4 {
            let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),
                component:format!("field-{field}").into(),page_id:10};
            drop(store.initialize(&page,&source_keys[field],&vec![field as u8+3;bytes[field]]).await.unwrap());
            branches.push(AllocationBranch {branch:field as u64,plan:AllocationPlan {target:target_keys[field].clone(),
                page_bytes:bytes[field],read_pages:vec![].into(),cow_sources:vec![(page,source_keys[field].clone())],scratch_pages:0, cow_copy_bytes: Vec::new()}});
        }
        let group=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches};
        let refs=Arc::new(GlobalRequestRefs::new(1,concurrency*8+32,store).unwrap());
        let owner=scheduler.open_owner().unwrap();scheduler.bind_global_references(owner,refs.clone()).unwrap();
        // Linux process CPU includes original background workers; thread CPU
        // across these awaits would be invalid. This experiment runs alone.
        #[repr(C)] struct Timespec {seconds:i64,nanoseconds:i64}
        unsafe extern "C" {fn clock_gettime(clock:i32,time:*mut Timespec)->i32;}
        let cpu=||{let mut time=Timespec {seconds:0,nanoseconds:0};
            assert_eq!(unsafe {clock_gettime(2,&mut time)},0);time.seconds as f64*1000.0+time.nanoseconds as f64/1e6};
        let before_cpu=cpu();let started=Instant::now();let mut arrivals=Vec::new();
        for request in 1..=concurrency as u64 {
            arrivals.push(Instant::now());scheduler.submit_allocation_groups(owner,request,vec![(1,group.clone())],refs.clone()).unwrap();
        }
        let shared=scheduler.shared.clone();scheduler.tasks.get_mut().start(async move {requests::drain(shared).await}).unwrap();
        let shared=scheduler.shared.clone();scheduler.tasks.get_mut().start(async move {native_ready::watch(shared).await;Ok(())}).unwrap();
        for _ in 0..8 {
            let shared=scheduler.shared.clone();scheduler.tasks.get_mut().start(async move {
                if candidate {worker::run(shared).await;} else {worker::run_without_capacity_hint(shared).await;}Ok(())
            }).unwrap();
        }
        let scheduler=Arc::new(scheduler);let arrivals=Arc::new(arrivals);let refs_for_work=refs.clone();
        let client=scheduler.clone();let local=backend.clone();
        let waits=omni_native_runtime::task::map_bounded((1..=concurrency as u64).collect::<Vec<_>>(),concurrency,move |request| {
            let scheduler=client.clone();let arrivals=arrivals.clone();let refs=refs_for_work.clone();let local=local.clone();
            async move {
                let reports=scheduler.wait_request_selected(owner,request,&[1]).await.unwrap();
                assert!(matches!(reports[0].status,TransferStatus::PreparedGroup {..}));
                let waited=arrivals[request as usize-1].elapsed().as_secs_f64()*1000.0;
                let scope=scheduler.request_scopes(&[(owner,request)]).unwrap().remove(0);
                let prepared=refs.borrow_allocation_group(&scope,1).unwrap();
                for (branch,part) in prepared.branches().unwrap() {
                    for allocation in part.allocations().unwrap() {
                        assert!(local.read_replica(allocation).unwrap().iter().all(|byte|*byte==*branch as u8+3));
                    }
                }
                drop(prepared);scheduler.release_prepared_allocation(owner,request,1,&refs).unwrap();
                scheduler.release_request(owner,request).unwrap();waited
            }
        }).await.unwrap();
        let wall=started.elapsed().as_secs_f64()*1000.0;let process_cpu=cpu()-before_cpu;
        scheduler.close_owner(owner).unwrap();scheduler.shutdown().await.unwrap();
        assert_eq!(refs.private_reserved_pages(),0);
        for target in target_keys {assert_eq!(backend.pool_usage(&target.location).unwrap().available,concurrency*2+8);}
        (wall,process_cpu,waits.iter().sum::<f64>()/waits.len() as f64)
    }
    // Alternate AB/BA; each side uses fresh pools and the same production
    // submit/worker/COW/reservation/completion paths. Only the hint is omitted
    // on the old side; there is no delay, fake allocation or identity branch.
    for round in 0..7 {
        let (original,candidate)=if round%2==0 {(one(concurrency,false).await,one(concurrency,true).await)}
            else {let candidate=one(concurrency,true).await;(one(concurrency,false).await,candidate)};
        eprintln!("allocation_capacity_hint round={round} concurrency={concurrency} requests={concurrency} fields=4 cow_bytes_per_request=264704 original_wall_ms={:.6} candidate_wall_ms={:.6} original_process_cpu_ms={:.6} candidate_process_cpu_ms={:.6} original_terminal_ms={:.6} candidate_terminal_ms={:.6}",
            original.0,candidate.0,original.1,candidate.1,original.2,candidate.2);
    }
})}

#[test]
fn allocation_capacity_hint_requires_every_pool_and_exact_geometry() {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan,
        allocation_group::{AllocationGroup,AllocationBranch,AllocationReuse,ReuseBranch}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,128,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    for request in 1..=3 {
        let group=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,
            branches:[("a",1),("b",if request==3 {2}else{1})].into_iter().enumerate().map(|(index,(pool,count))|
                AllocationBranch {branch:index as u64,plan:AllocationPlan {target:key(pool),page_bytes:8,
                    read_pages:vec![].into(),cow_sources:vec![],scratch_pages:count, cow_copy_bytes: Vec::new()}}).collect()};
        scheduler.submit_allocation_groups(owner,request,vec![(1,group)],refs.clone()).unwrap();
    }
    let snapshot={let state=scheduler.shared.state.lock();worker::AllocationDemandSnapshot::capture(&state).unwrap()};
    let hint=snapshot.sample(&scheduler.shared.store);
    let mut state=scheduler.shared.state.lock();let ids=state.queue.iter().copied().collect::<Vec<_>>();
    let first=state.jobs.get_mut(&ids[0]).unwrap().pending.take();state.queue.remove(&ids[0]);state.executing_ids.insert(ids[0]);
    let second=state.jobs.get_mut(&ids[1]).unwrap().pending.take();state.queue.remove(&ids[1]);state.executing_ids.insert(ids[1]);
    assert!(worker::candidates_with_capacity(&state,&hint).is_empty(),"A has two occupied sources; enough B alone cannot permit overlap");
    // Inspect a new Job's original immutable plan projection, including COW,
    // unequal branch counts and reused scratch. This acquires no reservation.
    let mut pending=first.unwrap();let WorkPlan::Allocation(work)=&mut pending.plan else {unreachable!()};
    let original=work.plan.clone();let mut group=(*work.plan).clone();group.branches[0].plan.scratch_pages=3;
    group.branches[0].plan.cow_sources=vec![(plan(1).page,key("a"))];
    group.reuse=Some(AllocationReuse {operation:9,branches:vec![ReuseBranch {branch:0,indices:vec![0,1]}]});
    work.plan=group.into();let job=Job::new(pending,Instant::now(),None,false);
    let needs=job.allocation_write_needs.as_ref().unwrap();
    assert!(needs.contains(&(key("a").location,8,2)));
    assert!(needs.contains(&(key("b").location,8,1)));
    let mut pending=job.pending.unwrap();let WorkPlan::Allocation(work)=&mut pending.plan else {unreachable!()};
    work.plan=original;
    state.jobs.get_mut(&ids[0]).unwrap().pending=Some(pending);state.executing_ids.remove(&ids[0]);state.queue.insert(ids[0]);
    state.jobs.get_mut(&ids[1]).unwrap().pending=second;state.executing_ids.remove(&ids[1]);state.queue.insert(ids[1]);
    state.jobs.get_mut(&ids[2]).unwrap().allocation_write_needs=None;
    assert!(worker::AllocationDemandSnapshot::capture(&state).is_none(),"unknown geometry retains old FIFO");
}

#[test]
fn checkpoint_staging_retains_prefix_and_accepts_only_exact_suffix() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let descriptor=scheduler.register_checkpoint_staging(owner,1,1,CheckpointStagingDeclaration {
        rows:2,participants:vec![0],first_end:2,stride:2,lookahead:1,
        identity_prefix:vec!["a".into(),"b".into(),"c".into()]}).unwrap();
    assert!(descriptor["declaration"].get("identity_prefix").is_none());
    assert_eq!(descriptor["identity_prefix_len"],3);
    for end in [2,4] {
        omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,0,end)).unwrap();
        scheduler.complete_checkpoint_staging(owner,1,1,0,end,None).unwrap();
    }
    // An anchor entirely inside the admitted prompt needs no returned hashes.
    scheduler.authorize_checkpoint_staging_range(owner,1,1,2,3,vec![]).unwrap();
    assert!(scheduler.authorize_checkpoint_staging_range(owner,1,1,4,2,vec!["d".into(),"e".into()]).is_err());
    assert!(scheduler.authorize_checkpoint_staging_range(owner,1,1,4,3,vec!["d".into()]).is_err());
    scheduler.authorize_checkpoint_staging_range(owner,1,1,4,3,vec!["d".into(),"e".into()]).unwrap();
    assert!(scheduler.authorize_checkpoint_staging(owner,1,1,4,vec!["wrong".into();5]).is_err());
    for (end,hashes) in [(2,vec!["a","b","c"]),(4,vec!["a","b","c","d","e"])] {
        let row=omni_native_runtime::task::block_on(scheduler.next_checkpoint_staging(owner,1,1)).unwrap();
        assert_eq!(row["hash_ids"],serde_json::json!(hashes));
        scheduler.release_checkpoint_staging(owner,1,1,end).unwrap();
    }
}

#[test]
fn checkpoint_staging_identity_conflict_does_not_partially_authorize() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.register_checkpoint_staging(owner,1,1,CheckpointStagingDeclaration {
        rows:2,participants:vec![0],first_end:2,stride:2,lookahead:0,
        identity_prefix:vec!["a".into(),"b".into()]}).unwrap();
    for end in [2,4] {
        omni_native_runtime::task::block_on(scheduler.acquire_checkpoint_staging(owner,1,1,0,end)).unwrap();
        let hashes=if end==4 {Some(vec!["a".into(),"b".into(),"old".into(),"d".into()])} else {None};
        scheduler.complete_checkpoint_staging(owner,1,1,0,end,hashes).unwrap();
    }
    assert!(scheduler.authorize_checkpoint_staging_range(owner,1,1,4,2,
        vec!["new".into(),"d".into()]).is_err());
    // Row 2 must remain unauthorized after the later row's conflict.
    assert!(scheduler.close_checkpoint_staging(owner,1,1,Some(4),false).is_err());
    scheduler.authorize_checkpoint_staging_range(owner,1,1,4,2,
        vec!["old".into(),"d".into()]).unwrap();
    scheduler.close_checkpoint_staging(owner,1,1,Some(4),false).unwrap();
}

#[test]
fn request_cleanup_failure_retries_without_retiring_or_skipping_family_members() {
    struct Cleanup {shared:std::sync::Weak<Shared>, fail:AtomicBool, calls:Mutex<Vec<u64>>}
    impl OwnerResources for Cleanup {
        fn release_request(&self,request:u64)->Result<()> {
            let shared=self.shared.upgrade().unwrap();
            assert!(shared.state.try_lock().is_some(),"cleanup must run off scheduler lock");
            self.calls.lock().push(request);
            if request==2 && self.fail.swap(false,Ordering::AcqRel) {
                Err(DataFlowError::Transfer("injected cleanup failure".into()))
            } else {Ok(())}
        }
    }
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let cleanup=Arc::new(Cleanup {shared:Arc::downgrade(&scheduler.shared),fail:AtomicBool::new(true),calls:Mutex::new(vec![])});
    scheduler.bind_owner_resources(owner,|_|Ok(cleanup.clone())).unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    scheduler.begin_request_children(owner,1,&[(2,"a".into()),(3,"b".into())]).unwrap();
    assert!(scheduler.release_request(owner,1).is_err());
    assert_eq!(*cleanup.calls.lock(),vec![2,3,1],"one error must not skip other cleanups");
    for request in [1,2,3] {
        assert!(!scheduler.request_retired(owner,request));
        assert!(scheduler.request_scopes(&[(owner,request)]).is_err());
    }
    assert!(scheduler.release_request(owner,1).unwrap());
    for request in [1,2,3] {assert!(scheduler.request_retired(owner,request));}
    assert_eq!(*cleanup.calls.lock(),vec![2,3,1,2,3,1]);
    assert!(scheduler.release_request(owner,1).unwrap());
    assert_eq!(cleanup.calls.lock().len(),6,"retired requests do not replay cleanup");
}

#[test]
fn request_is_not_retired_while_off_lock_reference_cleanup_is_running() {
    struct Cleanup {entered:crossbeam_channel::Sender<()>,resume:crossbeam_channel::Receiver<()>}
    impl OwnerResources for Cleanup {
        fn release_request(&self,_:u64)->Result<()> {
            self.entered.send(()).unwrap();
            self.resume.recv_timeout(Duration::from_secs(5)).unwrap();Ok(())
        }
    }
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let (entered,wait)=crossbeam_channel::bounded(1);let (resume,gate)=crossbeam_channel::bounded(1);
    scheduler.bind_owner_resources(owner,|_|Ok(Arc::new(Cleanup {entered,resume:gate}))).unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    thread::scope(|threads| {
        let ending=threads.spawn(||scheduler.release_request(owner,1));
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(scheduler.request_release_status(owner,1),Err(DataFlowError::Invalid(_))),
            "release admission must wait for successful reference cleanup");
        assert!(!scheduler.request_retired(owner,1));
        assert!(scheduler.request_scopes(&[(owner,1)]).is_err());
        assert!(scheduler.shared.state.try_lock().is_some());
        resume.send(()).unwrap();assert!(ending.join().unwrap().unwrap());
    });
    assert!(scheduler.request_retired(owner,1));
}

#[test]
fn checkpoint_staging_next_round_requires_released_credit_and_fences_late_calls() {
    use omni_native_runtime::task::block_on;
    use std::{future::Future,task::{Context,Poll,Wake,Waker}};
    struct Noop; impl Wake for Noop {fn wake(self:Arc<Self>) {}}
    let waker=Waker::from(Arc::new(Noop));let mut cx=Context::from_waker(&waker);
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let declaration=CheckpointStagingDeclaration {rows:1,participants:vec![0],first_end:2,stride:2,lookahead:0,identity_prefix:vec![]};
    assert_eq!(scheduler.register_checkpoint_staging(owner,1,10,declaration.clone()).unwrap()["stream"],10);
    block_on(scheduler.acquire_checkpoint_staging(owner,1,10,0,2)).unwrap();
    scheduler.complete_checkpoint_staging(owner,1,10,0,2,Some(vec!["old".into();2])).unwrap();
    block_on(scheduler.next_checkpoint_staging(owner,1,10)).unwrap();
    let mut waiting=std::pin::pin!(scheduler.acquire_checkpoint_staging(owner,1,10,0,4));
    assert!(matches!(waiting.as_mut().poll(&mut cx),Poll::Pending));
    scheduler.close_checkpoint_staging(owner,1,10,Some(2),false).unwrap();
    // A delivered row still belongs to its copy/publication consumer.
    assert!(matches!(scheduler.register_checkpoint_staging(owner,1,11,declaration.clone()),Err(DataFlowError::Busy(_))));
    scheduler.release_checkpoint_staging(owner,1,10,2).unwrap();
    scheduler.register_checkpoint_staging(owner,1,11,declaration.clone()).unwrap();
    assert!(matches!(waiting.as_mut().poll(&mut cx),Poll::Ready(Err(DataFlowError::Stale(_)))));
    block_on(scheduler.acquire_checkpoint_staging(owner,1,11,0,2)).unwrap();
    assert!(matches!(scheduler.complete_checkpoint_staging(owner,1,10,0,2,None),Err(DataFlowError::Stale(_))));
    assert!(matches!(scheduler.authorize_checkpoint_staging(owner,1,10,2,vec!["old".into();2]),Err(DataFlowError::Stale(_))));
    assert!(matches!(scheduler.close_checkpoint_staging(owner,1,10,None,true),Err(DataFlowError::Stale(_))));
    assert!(matches!(scheduler.release_checkpoint_staging(owner,1,10,2),Err(DataFlowError::Stale(_))));
    assert!(matches!(block_on(scheduler.next_checkpoint_staging(owner,1,10)),Err(DataFlowError::Stale(_))));
    assert!(matches!(scheduler.register_checkpoint_staging(owner,1,10,declaration),Err(DataFlowError::Stale(_))));
    scheduler.complete_checkpoint_staging(owner,1,11,0,2,Some(vec!["new".into();2])).unwrap();
    let row=block_on(scheduler.next_checkpoint_staging(owner,1,11)).unwrap();
    assert_eq!(row["hash_ids"],serde_json::json!(["new","new"]));
    scheduler.release_checkpoint_staging(owner,1,11,2).unwrap();
    scheduler.close_checkpoint_staging(owner,1,11,Some(2),false).unwrap();
}

#[test]
fn checkpoint_staging_aborted_stream_cannot_be_reopened_by_registration() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let declaration=CheckpointStagingDeclaration {rows:1,participants:vec![0],first_end:1,stride:1,lookahead:0,identity_prefix:vec![]};
    scheduler.register_checkpoint_staging(owner,1,1,declaration.clone()).unwrap();
    scheduler.close_checkpoint_staging(owner,1,1,None,true).unwrap();
    assert!(matches!(scheduler.register_checkpoint_staging(owner,1,2,declaration),Err(DataFlowError::Busy(_))));
}

#[test]
fn mixed_reader_release_waits_for_physical_completion_without_self_wakes() {
    use crate::{global_param::{replicas::ReplicaLease,request_refs::RankComponent},memory::ImportedHostRead};
    use std::{future::Future,os::unix::net::UnixStream,task::{Context,Poll,Waker}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let fences:Vec<_>=(0..2).map(|_| {
        let leases=vec![Arc::new(scheduler.shared.store.acquire(&plan(1).page,&key("a")).unwrap())];
        let read=ReplicaLease::prepare_host_read(&leases).unwrap();
        native_fence::NativeFence::host_reader(scope.clone(),leases,read)
    }).collect();
    let mut readers=Vec::new();
    for fence in &fences {
        let (server,client)=UnixStream::pair().unwrap();
        let descriptor=fence.export_host(RankComponent {rank:0,component:0},server).unwrap();
        readers.push(unsafe {ImportedHostRead::open(descriptor,client).unwrap()});
    }
    let reports=scheduler.submit_request_work(owner,1,"reader_release",vec![(1,()),(2,())],|_|Ok(
        fences.iter().map(|fence|Pending {plan:WorkPlan::Reader(reader::ReaderWork {
            events:fence.clone(),pool:false,pool_location:None}),bytes:0,waiting_for:None,after:vec![],frontier:vec![]}).collect()
    )).unwrap();
    let finish=|index:usize,cancelled:bool| {
        let deadline=Instant::now()+Duration::from_secs(3);
        while !fences[index].ready() {
            fences[index].poll(cancelled);assert!(Instant::now()<deadline,"physical Host mapping did not finish");thread::yield_now();
        }
        let mut state=scheduler.shared.state.lock();let id=operation_job(&state,owner,1,reports[index].operation).unwrap();
        state.queue.remove(&id);state.clear_native(id);
        let job=state.jobs.get_mut(&id).unwrap();job.launch();let pending=job.pending.take();
        if cancelled {assert!(!job.admit_publication());job.finish(Event::AbortConfirmed,Some(Outcome::NativeRead));}
        else {assert!(job.admit_publication());job.finish(Event::CommitConfirmed,Some(Outcome::NativeRead));}
        drop(state);drop(pending);
    };
    unsafe {readers[0].close().unwrap();}finish(0,false);
    scheduler.release_native_readers(owner,1,vec![1,2]).unwrap();
    let revision=scheduler.shared.events.observe();
    for _ in 0..64 {scheduler.release_native_readers(owner,1,vec![1,2]).unwrap();}
    assert_eq!(scheduler.shared.events.observe(),revision,"unchanged release must not notify its own waiter");
    let mut waiting=Box::pin(scheduler.release_native_readers_and_wait(owner,1,&[1,2]));
    let mut cx=Context::from_waker(Waker::noop());
    assert!(waiting.as_mut().poll(&mut cx).is_pending());
    fences[1].poll(true);assert!(!fences[1].ready(),"cancellation cannot replace the live mapping's IO fence");
    assert_eq!(scheduler.shared.state.lock().jobs.len(),2);
    unsafe {readers[1].close().unwrap();}finish(1,true);
    scheduler.shared.events.notify();
    assert!(matches!(waiting.as_mut().poll(&mut cx),Poll::Ready(Ok(()))));
    assert!(scheduler.shared.state.lock().jobs.is_empty());
}

#[test]
#[ignore = "explicit operation-observer wake fanout benchmark; no physical IO"]
fn benchmark_selected_operation_wake_fanout() {
    use std::{future::Future,task::{Context,Wake,Waker}};
    struct Count(std::sync::atomic::AtomicUsize);
    impl Wake for Count {fn wake(self:Arc<Self>) {self.0.fetch_add(1,Ordering::Relaxed);}}
    let mut scheduler=fixture();
    Arc::get_mut(&mut scheduler.shared).unwrap().limits.capacity=128;
    let owner=scheduler.open_owner().unwrap();
    for request in 1..=64 {scheduler.submit_request(owner,request,vec![(1,plan(1))]).unwrap();}
    let count=Arc::new(Count(std::sync::atomic::AtomicUsize::new(0)));
    let waker=Waker::from(count.clone());let mut cx=Context::from_waker(&waker);
    let operations=[1];
    let mut observers=(1..=64).map(|request|Box::pin(scheduler.wait_request_selected(owner,request,&operations))).collect::<Vec<_>>();
    for observer in &mut observers {assert!(observer.as_mut().poll(&mut cx).is_pending());}
    let began=Instant::now();let mut polls=0;
    for _ in 0..1000 {
        let before=count.0.load(Ordering::Relaxed);scheduler.shared.events.notify();
        if count.0.load(Ordering::Relaxed)!=before {
            for observer in &mut observers {assert!(observer.as_mut().poll(&mut cx).is_pending());polls+=1;}
        }
    }
    println!("operation_wake_fanout waves=1000 observers=64 wakes={} polls={} elapsed_us={}",
        count.0.load(Ordering::Relaxed),polls,began.elapsed().as_micros());
    for request in 1..=64 {scheduler.cancel_request(owner,request).unwrap();}
    for observer in &mut observers {assert!(matches!(observer.as_mut().poll(&mut cx),std::task::Poll::Ready(Ok(_))));}
}

// Compare the original wait loop with the current production owned waiter.
// Queued real jobs isolate notification/projection CPU, without claiming IO gain.
#[test]
#[ignore="explicit native observer CPU A/B; no model or publication speedup claim"]
fn benchmark_pending_observer_projection() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    async fn legacy(s:&PhysicalTransfers,owner:OwnerToken,ops:&[u64])->Result<Vec<OperationReport>> {
        let count=ops.iter().copied().collect::<BTreeSet<_>>().len();
        loop {
            let observed=s.shared.events.observe();
            let reports=s.poll_request_projection(owner,1,Some(ops),true)?;
            if reports.len()!=count {return Err(DataFlowError::Stale("missing observed operation".into()));}
            if reports.iter().all(|r|r.status.has_result()) || reports.iter().any(|r|matches!(r.status,TransferStatus::Failed {..}|TransferStatus::Cancelled|TransferStatus::Expired)) {return Ok(reports);}
            s.shared.events.wait_changed_async(observed).await;
        }
    }
    for count in [1,8,128] {
        let mut s=fixture();Arc::get_mut(&mut s.shared).unwrap().limits.capacity=256;
        let owner=s.open_owner().unwrap();let ops=(1..=count).collect::<Vec<_>>();
        for op in &ops {s.submit_request(owner,1,vec![(*op,plan(1))]).unwrap();}
        let signal={let state=s.shared.state.lock();
            let job=state.owners[&owner.id].requests[&1].operations[&ops[0]].job;
            state.jobs[&job].observation_signal()};
        let mut old=Box::pin(legacy(&s,owner,&ops));
        let mut new=Box::pin(s.wait_request_projection(owner,1,&ops,true));
        let mut cx=Context::from_waker(Waker::noop());
        assert!(old.as_mut().poll(&mut cx).is_pending());assert!(new.as_mut().poll(&mut cx).is_pending());
        for sample in 0..12 {
            let mut times=[0;2];
            for variant in [sample%2,1-sample%2] {
                let start=Instant::now();
                for _ in 0..1000 {
                    s.shared.events.notify();
                    signal.notify_waiters();
                    if variant==0 {assert!(old.as_mut().poll(&mut cx).is_pending());}
                    else {assert!(new.as_mut().poll(&mut cx).is_pending());}
                }
                times[variant]=start.elapsed().as_nanos()/1000;
            }
            println!("observer_ab count={count} sample={sample} old_ns={} new_ns={}",times[0],times[1]);
        }
        s.cancel_request(owner,1).unwrap();
        let Poll::Ready(Ok(a))=old.as_mut().poll(&mut cx) else {panic!("old cancellation")};
        let Poll::Ready(Ok(b))=new.as_mut().poll(&mut cx) else {panic!("new cancellation")};
        assert_eq!(serde_json::to_value(a).unwrap(),serde_json::to_value(b).unwrap());
        s.release_request(owner,1).unwrap();
    }
}

#[test]
fn selected_wait_returns_failed_member_with_pending_sibling_and_rejects_missing_ids() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1)),(2,plan(2))]).unwrap();
    let ids=[2,1,2];let mut wait=Box::pin(scheduler.wait_request_selected(owner,1,&ids));
    let mut cx=Context::from_waker(Waker::noop());assert!(wait.as_mut().poll(&mut cx).is_pending());
    {let mut state=scheduler.shared.state.lock();
        let job=state.owners[&owner.id].requests[&1].operations[&2].job;
        state.jobs.get_mut(&job).unwrap().cancel();}
    scheduler.shared.events.notify();
    let Poll::Ready(Ok(reports))=wait.as_mut().poll(&mut cx) else {panic!("failed member must not await queued sibling")};
    assert_eq!(reports.iter().map(|r|r.operation).collect::<Vec<_>>(),vec![1,2]);
    assert!(matches!(reports[0].status,TransferStatus::Queued));assert!(matches!(reports[1].status,TransferStatus::Cancelled));
    let mut missing=Box::pin(scheduler.wait_request_selected(owner,1,&[2,3]));
    assert!(matches!(missing.as_mut().poll(&mut cx),Poll::Ready(Err(DataFlowError::Stale(_)))));
    scheduler.cancel_request(owner,1).unwrap();scheduler.release_request(owner,1).unwrap();

}

#[test]
fn ready_dependency_continuations_alternate_fifo_and_preserve_age_and_edges() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    for older_independent in [false,true] {
        let directory=tempfile::tempdir().unwrap();let backend=Arc::new(LocalTransport::default());
        let mut first=plan(1);first.target.location.pool="first-file".into();
        first.target.location.storage=StorageMedium::File {volume:"first-volume".into()};
        let mut second=plan(2);second.target.location.pool="second-file".into();
        second.target.location.storage=StorageMedium::File {volume:"second-volume".into()};
        for location in [key("a").location,key("b").location] {backend.register_location(location,4,8).unwrap();}
        for location in [first.target.location.clone(),second.target.location.clone()] {
            backend.register_temporary_file_location(location,directory.path(),4,8,crate::memory::FileDurability::SyncData).unwrap();
        }
        let scheduler=fixture_with_store(Arc::new(ReplicaStore::new(backend)));
        let root=scheduler.submit(plan(1)).unwrap().id;
        let mut work=Box::pin(worker::run(scheduler.shared.clone()));
        let mut cx=Context::from_waker(Waker::noop());
        let deadline=Instant::now()+Duration::from_secs(2);
        while !scheduler.shared.state.lock().jobs[&root].releasable() {
            assert!(matches!(work.as_mut().poll(&mut cx),Poll::Pending));
            assert!(Instant::now()<deadline);thread::yield_now();
        }
        assert!(scheduler.shared.state.lock().jobs[&root].releasable());drop(work);
        let independent=scheduler.submit(plan(2)).unwrap().id;
        let mut blocked=plan(2);blocked.target=second.target.clone();
        let mut plans=vec![Pending {plan:WorkPlan::Copy(first),bytes:8,waiting_for:None,after:vec![root],frontier:vec![]},
            Pending {plan:WorkPlan::Copy(second),bytes:8,waiting_for:None,after:vec![root],frontier:vec![]},
            Pending {plan:WorkPlan::Copy(blocked),bytes:8,waiting_for:None,after:vec![independent],frontier:vec![]}];
        let children=scheduler.enqueue(&mut scheduler.shared.state.lock(),&mut plans,false).unwrap();
        if older_independent {scheduler.shared.state.lock().jobs.get_mut(&independent).unwrap().created=Instant::now()-Duration::from_secs(2);}
        let wave=worker::take(&scheduler.shared).unwrap().unwrap();
        assert_eq!(wave[0].0,if older_independent {independent}else{children[0].id});
        if !older_independent {
            let next=worker::take(&scheduler.shared).unwrap().unwrap();
            assert_eq!(next[0].0,independent,"one preferred continuation cannot starve original FIFO work");drop(next);
        }
        let state=scheduler.shared.state.lock();
        assert!(!state.jobs[&children[2].id].pending.as_ref().unwrap().after.is_empty(),"unconfirmed predecessor is still a hard gate");
        assert!(state.queue.contains(&children[2].id));drop(state);drop(wave);
    }
}

#[test]
fn resource_admission_completion_keeps_fifo_age_and_dependency_gates() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    struct Projection {scope:Arc<crate::lifecycle::RequestScope>,class:NativeOperationPriority}
    impl NativeRequestOperation for Projection {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"projection":true}))}
        fn priority(&self)->NativeOperationPriority {self.class}
        fn execute(&self)->std::pin::Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {
            Box::pin(async {panic!("selection test must not execute a projection")})
        }
    }
    for aged in [false,true] {
        let mut scheduler=fixture();
        Arc::get_mut(&mut scheduler.shared).unwrap().limits.capacity=16;
        let root=scheduler.submit(plan(1)).unwrap().id;
        let mut work=Box::pin(worker::run(scheduler.shared.clone()));
        let mut cx=Context::from_waker(Waker::noop());
        let deadline=Instant::now()+Duration::from_secs(2);
        while !scheduler.shared.state.lock().jobs[&root].releasable() {
            assert!(matches!(work.as_mut().poll(&mut cx),Poll::Pending));
            assert!(Instant::now()<deadline);thread::yield_now();
        }
        drop(work);
        let owner=scheduler.open_owner().unwrap();
        let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let refs=Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap());
        let allocation=WorkPlan::Allocation(AllocationWork {plan:deferred_test_plan("b",1).into(),refs,
            scope:scope.clone(),operation:99,preload_retry:Mutex::new(None),wait_override:None});
        let mut fresh=vec![Pending {plan:allocation,bytes:8,waiting_for:None,after:vec![],frontier:vec![]}];
        let independent=scheduler.enqueue(&mut scheduler.shared.state.lock(),&mut fresh,false).unwrap()[0].id;
        let projection=|class,after|Pending {plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {
            operation:Arc::new(Projection {scope:scope.clone(),class})})),bytes:0,waiting_for:None,after,frontier:vec![]};
        let mut pending=vec![projection(NativeOperationPriority::ResourceAdmission,vec![root]),
            projection(NativeOperationPriority::ResourceAdmission,vec![root]),
            projection(NativeOperationPriority::ResourceAdmission,vec![independent]),
            projection(NativeOperationPriority::Demand,vec![root])];
        let children=scheduler.enqueue(&mut scheduler.shared.state.lock(),&mut pending,false).unwrap();
        {
            let mut state=scheduler.shared.state.lock();
            assert_eq!(state.jobs[&children[0].id].pending.as_ref().unwrap().plan.rank(),state.jobs[&independent].pending.as_ref().unwrap().plan.rank());
            assert!(state.jobs[&children[3].id].pending.as_ref().unwrap().plan.rank()<state.jobs[&independent].pending.as_ref().unwrap().plan.rank());
            if aged {state.jobs.get_mut(&independent).unwrap().created=Instant::now()-Duration::from_secs(2);}
        }
        let selected=worker::take(&scheduler.shared).unwrap().unwrap();
        assert_eq!(selected[0].0,if aged {independent}else{children[0].id});
        if !aged {
            let next=worker::take(&scheduler.shared).unwrap().unwrap();
            assert_eq!(next[0].0,independent,"completion preference must alternate with fresh admission FIFO");
            drop(next);
        }
        let state=scheduler.shared.state.lock();
        assert!(!state.jobs[&children[2].id].pending.as_ref().unwrap().after.is_empty(),"priority is not predecessor completion");
        assert!(state.jobs[&children[3].id].pending.is_some(),"ordinary native operations retain their priority");
        drop(state);drop(selected);
    }
}

#[test]
fn capacity_interrupt_preserves_request_io_and_bounds_future_waits() {
    use std::{future::Future,task::{Context,Waker}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let held=(10..14).map(|id|omni_native_runtime::task::block_on(
        scheduler.shared.store.initialize(&plan(id).page,&key("b"),&[0;8])).unwrap()).collect::<Vec<_>>();
    scheduler.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    let job=|operation|scheduler.shared.state.lock().owners[&owner.id].requests[&1].operations[&operation].job;
    let first=job(1);let mut work=Box::pin(worker::run(scheduler.shared.clone()));
    let mut cx=Context::from_waker(Waker::noop());
    for _ in 0..32 {
        assert!(work.as_mut().poll(&mut cx).is_pending());
        if matches!(scheduler.shared.state.lock().jobs[&first].status(),TransferStatus::WaitingCapacity) {break;}
    }
    assert!(matches!(scheduler.shared.state.lock().jobs[&first].status(),TransferStatus::WaitingCapacity));
    scheduler.interrupt_request_capacity_waits(owner,1).unwrap();
    assert!(scope.check().is_ok());assert!(!scope.released());
    assert!(matches!(scheduler.shared.state.lock().jobs[&first].status(),TransferStatus::Cancelled));
    // The same owner may still finish already-produced content if capacity is
    // available, but a later capacity miss must not park indefinitely.
    scheduler.submit_request(owner,1,vec![(2,plan(2))]).unwrap();let second=job(2);
    for _ in 0..32 {
        assert!(work.as_mut().poll(&mut cx).is_pending());
        if scheduler.shared.state.lock().jobs[&second].releasable() {break;}
    }
    assert!(matches!(scheduler.shared.state.lock().jobs[&second].status(),TransferStatus::Cancelled));
    drop(held);
    for id in 10..14 {omni_native_runtime::task::block_on(scheduler.shared.store.evict(&plan(id).page,&key("b"))).unwrap();}
    scheduler.submit_request(owner,1,vec![(3,plan(1))]).unwrap();let third=job(3);
    for _ in 0..32 {
        assert!(work.as_mut().poll(&mut cx).is_pending());
        if scheduler.shared.state.lock().jobs[&third].releasable() {break;}
    }
    assert!(matches!(scheduler.shared.state.lock().jobs[&third].status(),TransferStatus::Complete {..}));
    assert_eq!(scheduler.shared.store.acquire(&plan(1).page,&key("b")).unwrap().read().unwrap(),vec![0;8]);
    scheduler.shared.state.lock().stopping=true;scheduler.shared.stopping_hint.store(true,Ordering::Release);scheduler.shared.events.notify();
    for _ in 0..32 {if work.as_mut().poll(&mut cx).is_ready() {return;}}
    panic!("worker did not stop");
}

#[test]
fn capacity_interrupt_does_not_cancel_active_io_or_sibling_requests() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let scopes=scheduler.request_scopes(&[(owner,1),(owner,2)]).unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    scheduler.submit_request(owner,2,vec![(1,plan(2))]).unwrap();
    let (first,second,pending)={
        let mut state=scheduler.shared.state.lock();
        let first=state.owners[&owner.id].requests[&1].operations[&1].job;
        let second=state.owners[&owner.id].requests[&2].operations[&1].job;
        state.queue.remove(&first);let job=state.jobs.get_mut(&first).unwrap();
        job.launch();let pending=job.pending.take().unwrap();(first,second,pending)
    };
    scheduler.interrupt_request_capacity_waits(owner,1).unwrap();
    assert!(scopes.iter().all(|scope|scope.check().is_ok() && !scope.released()));
    let state=scheduler.shared.state.lock();
    assert!(!state.jobs[&first].cancelled());assert!(!state.jobs[&first].releasable());
    assert!(!state.jobs[&second].cancelled());
    drop(state);drop(pending);
}

#[test]
fn capacity_interrupt_is_inherited_by_late_fanout_without_cancelling_grants() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    scheduler.interrupt_request_capacity_waits(owner,1).unwrap();
    scheduler.begin_request_children(owner,1,&[(2,"child".into())]).unwrap();
    let scope=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);
    assert!(scope.check().is_ok());
    assert!(capacity_waits_closed(&scheduler.shared.state.lock(),Binding {owner:owner.id,request:2}));
    scheduler.interrupt_request_capacity_waits(owner,1).unwrap();
}

#[test]
fn capacity_interrupt_covers_byte_admission_before_first_attempt_and_after_stop() {
    use std::{future::Future,task::{Context,Waker}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let charge=scheduler.shared.state.lock().bytes.reserve(32,32).unwrap();
    scheduler.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    let job=|operation|scheduler.shared.state.lock().owners[&owner.id].requests[&1].operations[&operation].job;
    let first=job(1);let mut work=Box::pin(worker::run(scheduler.shared.clone()));
    let mut cx=Context::from_waker(Waker::noop());
    assert!(work.as_mut().poll(&mut cx).is_pending());
    assert!(scheduler.shared.state.lock().jobs[&first].last_selected.is_none());
    scheduler.interrupt_request_capacity_waits(owner,1).unwrap();
    assert!(matches!(scheduler.shared.state.lock().jobs[&first].status(),TransferStatus::Cancelled));
    scheduler.submit_request(owner,1,vec![(2,plan(2))]).unwrap();let second=job(2);
    for _ in 0..32 {
        assert!(work.as_mut().poll(&mut cx).is_pending());
        if scheduler.shared.state.lock().jobs[&second].releasable() {break;}
    }
    assert!(matches!(scheduler.shared.state.lock().jobs[&second].status(),TransferStatus::Cancelled));
    assert!(scope.check().is_ok() && !scope.released());
    drop(charge);scheduler.shared.state.lock().stopping=true;scheduler.shared.stopping_hint.store(true,Ordering::Release);scheduler.shared.events.notify();
    for _ in 0..32 {if work.as_mut().poll(&mut cx).is_ready() {return;}}
    panic!("worker did not stop");
}

#[test]
fn empty_capacity_hint_is_validated_without_losing_an_independent_sufficient_pool() {
    use crate::global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan};
    let mut scheduler=fixture();
    Arc::get_mut(&mut scheduler.shared).unwrap().limits.capacity=16;
    scheduler.shared.limits.validate().unwrap();
    let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,128,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    for request in 1..=3 {
        scheduler.submit_allocation_groups(owner,request,vec![(1,AllocationPlan {target:key("a"),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![],scratch_pages:3, cow_copy_bytes: Vec::new()}.into())],refs.clone()).unwrap();
    }
    let old=worker::allocation_capacity_validation_for_test(&scheduler.shared,true);
    let new=worker::allocation_capacity_validation_for_test(&scheduler.shared,false);
    assert_eq!((old.0,old.1),(true,true));
    assert_eq!((new.0,new.1),(true,true),"even an empty prefix retains its observation for strong validation before a negative scan");
    {
        let state=scheduler.shared.state.lock();
        let empty=worker::AllocationDemandSnapshot::capture(&state).unwrap().sample(&scheduler.shared.store);
        let ordinary=worker::candidates(&state,Instant::now(),1000).into_iter().map(|item|item.0).collect::<Vec<_>>();
        assert_eq!(worker::candidates_with_capacity(&state,&empty),ordinary);
    }
    for request in 4..=6 {
        scheduler.submit_allocation_groups(owner,request,vec![(1,AllocationPlan {target:key("b"),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}.into())],refs.clone()).unwrap();
    }
    let mixed=worker::allocation_capacity_validation_for_test(&scheduler.shared,false);
    assert_eq!((mixed.0,mixed.1),(true,true),"the sufficient B pool must survive insufficient A");
    {
        // Eligibility-only snapshot; restore these original pending objects
        // before request cleanup. Real overlap is covered by GatedCow IO.
        let mut state=scheduler.shared.state.lock();let ids=state.queue.iter().copied().collect::<Vec<_>>();
        let mut running=Vec::new();
        for id in [ids[3],ids[4]] {let pending=state.jobs.get_mut(&id).unwrap().pending.take().unwrap();
            state.queue.remove(&id);state.executing_ids.insert(id);running.push((id,pending));}
        state.active=2;
        let hint=worker::AllocationDemandSnapshot::capture(&state).unwrap().sample(&scheduler.shared.store);
        let ordinary=worker::candidates(&state,Instant::now(),1000).into_iter().map(|item|item.0).collect::<Vec<_>>();
        let hinted=worker::candidates_with_capacity(&state,&hint);
        assert!(!ordinary.contains(&ids[5]));assert!(hinted.contains(&ids[5]));
        assert!(hinted.contains(&ids[0]));assert!(!hinted.contains(&ids[1]),"queued A FIFO remains intact");
        for (id,pending) in running {state.jobs.get_mut(&id).unwrap().pending=Some(pending);state.executing_ids.remove(&id);state.queue.insert(id);}
        state.active=0;
    }
    for request in 1..=6 {assert!(scheduler.release_request(owner,request).unwrap());}
    scheduler.close_owner(owner).unwrap();
    loop {let retired={let mut state=scheduler.shared.state.lock();if state.closing.is_empty() {break;}drain_one(&mut state).unwrap()};retired.dispose(&scheduler.shared);}
    assert_eq!(refs.private_reserved_pages(),0);
}

#[test]
#[ignore="explicit exact-old empty-hint sample/validation CPU with real retained Copy receipts"]
fn empty_capacity_hint_retained_ledger_local_cost() {omni_native_runtime::task::block_on(async {
    use crate::{global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan},Transport};
    for retained in [0usize,128,1024,4096] {
        let backend=Arc::new(LocalTransport::default());
        for pool in ["a","b"] {backend.register_location(key(pool).location,retained+4,8).unwrap();}
        backend.register_location(key("pressure").location,4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let mut scheduler=fixture_with_store(store.clone());
        let limits=&mut Arc::get_mut(&mut scheduler.shared).unwrap().limits;
        limits.capacity=(retained+128).min(4096);limits.max_records=retained+256;limits.max_active_bytes=16*1024*1024;
        limits.validate().unwrap();
        for id in 3..=retained {
            drop(store.initialize(&plan(id as u64).page,&key("a"),&[0;8]).await.unwrap());
        }
        let mut tokens=Vec::new();
        for chunk in (1..=retained as u64).collect::<Vec<_>>().chunks(256) {
            tokens.extend(scheduler.submit_batch(chunk.iter().map(|id|plan(*id)).collect()).unwrap());
        }
        while !scheduler.shared.state.lock().queue.is_empty() {
            worker::complete_copy_wave_for_test(&scheduler.shared).await;
        }
        assert_eq!(scheduler.shared.state.lock().jobs.len(),retained);
        for token in &tokens {assert!(matches!(scheduler.status(*token).unwrap(),TransferStatus::Complete {..}));}
        if retained>0 {assert_eq!(backend.read_replica(&store.acquire(&plan(retained as u64).page,&key("b")).unwrap().allocation()).unwrap(),[0;8]);}
        for id in 0..3 {
            let page=PageIdentity {parameter:"pressure".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:id};
            drop(store.initialize(&page,&key("pressure"),&[11;8]).await.unwrap());
        }
        assert_eq!(backend.pool_usage(&key("pressure").location).unwrap().available,1);
        let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,128,store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        for request in 1..=3 {
            scheduler.submit_allocation_groups(owner,request,vec![(1,AllocationPlan {target:key("pressure"),page_bytes:8,
                read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}.into())],refs.clone()).unwrap();
        }
        let one=|original:bool| {
            let mut sample=0u64;let mut validate=0u64;let mut wall=0u64;
            for _ in 0..256 {
                let (sampled,valid,s,v,w)=worker::allocation_capacity_validation_for_test(&scheduler.shared,original);
                assert_eq!((sampled,valid),(true,true),"prefix-empty observations now require the same strong validation as nonempty ones");
                sample+=s;validate+=v;wall+=w;
            }
            (sample as f64/256000.,validate as f64/256000.,wall as f64/256000.)
        };
        for round in 0..7 {
            let (old,new)=if round%2==0 {(one(true),one(false))}else{let new=one(false);(one(true),new)};
            eprintln!("empty_hint_ledger retained={retained} unfinished=3 round={round} iterations=256 original_sample_us={:.6} candidate_sample_us={:.6} original_validation_us={:.6} candidate_validation_us={:.6} original_wall_us={:.6} candidate_wall_us={:.6}",old.0,new.0,old.1,new.1,old.2,new.2);
        }
        for request in 1..=3 {assert!(scheduler.release_request(owner,request).unwrap());}
        scheduler.close_owner(owner).unwrap();
        loop {let retired={let mut state=scheduler.shared.state.lock();if state.closing.is_empty() {break;}drain_one(&mut state).unwrap()};retired.dispose(&scheduler.shared);}
        for chunk in tokens.chunks(256) {scheduler.forget_batch(chunk).unwrap();}
        assert!(scheduler.shared.state.lock().jobs.is_empty());assert_eq!(refs.private_reserved_pages(),0);
        scheduler.shutdown().await.unwrap();
    }
})}

#[test]
#[ignore="explicit exact-old full-ledger vs production execution inventory; real retained Copy receipts"]
fn allocation_execution_inventory_retained_local_cost() {omni_native_runtime::task::block_on(async {
    use crate::{global_param::{request_refs::GlobalRequestRefs,allocation_plan::AllocationPlan},Transport};
    for retained in [0usize,128,1024,4096] {
        let backend=Arc::new(LocalTransport::default());
        for pool in ["a","b"] {backend.register_location(key(pool).location,retained+4,8).unwrap();}
        backend.register_location(key("pressure").location,4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend.clone()));
        let mut scheduler=fixture_with_store(store.clone());
        let limits=&mut Arc::get_mut(&mut scheduler.shared).unwrap().limits;
        limits.capacity=(retained+128).min(4096);limits.max_records=retained+256;limits.max_active_bytes=16*1024*1024;
        limits.validate().unwrap();
        for id in 3..=retained {
            drop(store.initialize(&plan(id as u64).page,&key("a"),&[0;8]).await.unwrap());
        }
        let mut tokens=Vec::new();
        for chunk in (1..=retained as u64).collect::<Vec<_>>().chunks(256) {
            tokens.extend(scheduler.submit_batch(chunk.iter().map(|id|plan(*id)).collect()).unwrap());
        }
        while !scheduler.shared.state.lock().queue.is_empty() {
            worker::complete_copy_wave_for_test(&scheduler.shared).await;
        }
        assert_eq!(scheduler.shared.state.lock().jobs.len(),retained);
        for token in &tokens {assert!(matches!(scheduler.status(*token).unwrap(),TransferStatus::Complete {..}));}
        if retained>0 {assert_eq!(backend.read_replica(&store.acquire(&plan(retained as u64).page,&key("b")).unwrap().allocation()).unwrap(),[0;8]);}
        for id in 0..3 {
            let page=PageIdentity {parameter:"pressure".into(),revision:"r".into(),schema:"s".into(),component:"field".into(),page_id:id};
            drop(store.initialize(&page,&key("pressure"),&[11;8]).await.unwrap());
        }
        assert_eq!(backend.pool_usage(&key("pressure").location).unwrap().available,1);
        let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,128,store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        for request in 1..=3 {
            scheduler.submit_allocation_groups(owner,request,vec![(1,AllocationPlan {target:key("pressure"),page_bytes:8,
                read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}.into())],refs.clone()).unwrap();
        }
        worker::assert_execution_inventory_for_test(&scheduler.shared);
        let one=|original:bool| {
            let mut sample=0u64;let mut validate=0u64;let mut wall=0u64;
            for _ in 0..256 {
                let started=Instant::now();let (s,v)=worker::allocation_inventory_cost_for_test(&scheduler.shared,original);
                sample+=s;validate+=v;wall+=started.elapsed().as_nanos() as u64;
            }
            (sample as f64/256000.,validate as f64/256000.,wall as f64/256000.)
        };
        for round in 0..7 {
            let (old,new)=if round%2==0 {(one(true),one(false))}else{let new=one(false);(one(true),new)};
            eprintln!("execution_inventory retained={retained} unfinished=3 round={round} iterations=256 original_sample_us={:.6} candidate_sample_us={:.6} original_validation_us={:.6} candidate_validation_us={:.6} original_wall_us={:.6} candidate_wall_us={:.6}",old.0,new.0,old.1,new.1,old.2,new.2);
        }
        for request in 1..=3 {assert!(scheduler.release_request(owner,request).unwrap());}
        scheduler.close_owner(owner).unwrap();
        loop {let retired={let mut state=scheduler.shared.state.lock();if state.closing.is_empty() {break;}drain_one(&mut state).unwrap()};retired.dispose(&scheduler.shared);}
        for chunk in tokens.chunks(256) {scheduler.forget_batch(chunk).unwrap();}
        assert!(scheduler.shared.state.lock().jobs.is_empty());assert_eq!(refs.private_reserved_pages(),0);
        scheduler.shutdown().await.unwrap();
    }
})}

#[path="priority_no_edge_tests.rs"]
mod priority_no_edge_tests;

#[test]
fn preparation_context_enqueue_rejection_leaves_no_operation_or_context_and_retries_exact_ids() {
    let _identity_parity=deferred_allocation::IdentityParityGuard::new();
    use crate::global_param::{request_refs::GlobalRequestRefs,transfers::{PublicationContextDeclaration,PublicationLane,PublicationDomain,PublicationKind,PublicationAllocation}};
    use super::requests::publication_context::PublicationContextAdmission;
    struct ContextReceipt {inner:TestPreparationReceipt,context:PublicationContextAdmission}
    impl NativeRequestOperation for ContextReceipt {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {self.inner.scope()}
        fn identity(&self)->Result<Value> {self.inner.identity()}
        fn dependencies(&self)->Vec<u64> {self.inner.dependencies()}
        fn publication_context_admission(&self)->Option<PublicationContextAdmission> {Some(self.context.clone())}
        fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {self.inner.execute()}
    }
    let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:3,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));let receipts=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let submit=|extra:bool| {
        let mut sources=vec![(1,PreparationSource::Empty)];if extra {sources.push((4,PreparationSource::Empty));}
        let context=PublicationContextAdmission::Create {context:100,declaration:PublicationContextDeclaration {
            lanes:vec![PublicationLane {lane:0,domains:vec![PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"kv".into(),rank:0,identity:None}]}],
            allocations:vec![PublicationAllocation {request:1,operation:2}]}};
        scheduler.submit_resource_preparation(owner,1,sources,refs.clone(),vec![DeferredPreparationAllocation {operation:2,
            resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),shared:scheduler.shared.clone(),source:1,
                plan:deferred_test_plan("b",1),calls:calls.clone(),fail:false})}],vec![],vec![],None,3,
            Arc::new(ContextReceipt {context,inner:TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),after:vec![2],calls:receipts.clone()}}))
    };
    assert!(matches!(submit(true),Err(DataFlowError::Exhausted(_))));
    {let state=scheduler.shared.state.lock();assert!(state.jobs.is_empty());
        for operation in [1,2,3,4] {assert!(requests::operation_job(&state,owner,1,operation).is_err());}
        assert!(state.owners[&owner.id].requests[&1].producers.is_none());}
    assert_eq!(calls.load(Ordering::Acquire),0);
    assert_eq!(submit(false).unwrap().len(),3);
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,3),TransferStatus::NativeOperation {..}));
    submit(false).unwrap();assert_eq!(calls.load(Ordering::Acquire),1);assert_eq!(receipts.load(Ordering::Acquire),1);
    scheduler.release_prepared_allocation(owner,1,2,&refs).unwrap();
}

#[test]
fn preparation_batch_cancel_waits_for_real_host_sibling_and_preserves_unknown() {
    use crate::global_param::request_refs::GlobalRequestRefs;
    for unknown in [false,true] {
        let setup=fixture();let scheduler=Arc::new(PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
            workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap());
        let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));let exported:TestExportedHost=Arc::new(Mutex::new(None));
        scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty)],refs.clone(),
            vec![DeferredPreparationAllocation {operation:2,resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),shared:scheduler.shared.clone(),
                source:1,plan:deferred_test_plan("b",2),calls,fail:false})}],
            vec![DeferredPreparationProducer {operation:4,allocation_operation:2},DeferredPreparationProducer {operation:5,allocation_operation:2}],vec![],None,3,
            Arc::new(TestPartialProducerReceipt {scope,scheduler:Arc::downgrade(&scheduler),exported:exported.clone()})).unwrap();
        assert!(matches!(await_preparation_terminal(&scheduler,owner,1,3),TransferStatus::Failed {quarantined:false,..}));
        assert!(matches!(await_preparation_terminal(&scheduler,owner,1,5),TransferStatus::Failed {quarantined:false,..}));
        {
            let state=scheduler.shared.state.lock();let id=requests::operation_job(&state,owner,1,4).unwrap();
            assert!(!state.jobs[&id].releasable(),"failed receipt must not discard the realized sibling fence");
            assert_eq!(state.jobs[&id].reserved_bytes(),8);
        }
        assert_eq!(scheduler.shared.store.pool_usage(&key("b").location).unwrap().available,2);
let mut cleanup=Box::pin(scheduler.cancel_resource_preparation_and_wait(owner,1,3,&refs));
let mut concurrent=Box::pin(scheduler.cancel_resource_preparation_and_wait(owner,1,3,&refs));
let initial=omni_native_runtime::task::block_on(std::future::poll_fn(|cx|
    std::task::Poll::Ready(std::future::Future::poll(cleanup.as_mut(),cx))));
assert!(initial.is_pending(),"batch cancel cannot finish before exported host fence");let second=omni_native_runtime::task::block_on(std::future::poll_fn(|cx|
    std::task::Poll::Ready(std::future::Future::poll(concurrent.as_mut(),cx))));
assert!(second.is_pending(),"concurrent cancellation shares the original physical fence");


        let (descriptor,client)=exported.lock().take().expect("first producer export before second failure");
        if unknown {
            drop(client); // Actual exported host channel EOF without completion.
            assert!(matches!(await_preparation_terminal(&scheduler,owner,1,4),TransferStatus::Failed {quarantined:true,..}));
            assert!(matches!(omni_native_runtime::task::block_on(cleanup),Err(DataFlowError::Quarantined(_))));
            assert!(matches!(omni_native_runtime::task::block_on(concurrent),Err(DataFlowError::Quarantined(_))));
            assert!(scheduler.quarantined_bytes()>=8);
            assert_eq!(refs.private_reserved_pages(),2,"unknown sibling retains its original allocation");
            assert_eq!(scheduler.shared.store.pool_usage(&key("b").location).unwrap().available,2);
        } else {
            let mut imported=unsafe {crate::memory::ImportedHostWrite::open(descriptor,client)}.unwrap();
            assert_eq!(refs.private_reserved_pages(),2,"batch cancellation retains live writer allocation");
            unsafe {imported.close().unwrap();}
let results=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(vec![cleanup,concurrent],std::num::NonZeroUsize::new(2).unwrap()));
for result in results {result.unwrap();}

omni_native_runtime::task::block_on(scheduler.cancel_resource_preparation_and_wait(owner,1,3,&refs)).unwrap();
assert!(scheduler.poll_request(owner,1).unwrap().is_empty());
assert!(scheduler.request_scopes(&[(owner,1)]).is_ok(),"batch cancellation must keep request admission open");

            assert_eq!(refs.private_reserved_pages(),0);
            assert_eq!(scheduler.shared.store.pool_usage(&key("b").location).unwrap().available,4);
            assert_eq!(scheduler.quarantined_bytes(),0);
        }
    }
}

#[test]
fn preparation_cancel_before_admission_joins_cancelled_request_without_reopening_it() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,32,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    scheduler.cancel_request(owner,1).unwrap();
    for _ in 0..2 {
        assert!(matches!(omni_native_runtime::task::block_on(
            scheduler.cancel_preparation_identity_and_wait(owner,1,2,"never_admitted",&refs)),
            Ok(PreparationCancellation::Drained)));
    }
    let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let result=scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty)],
        refs.clone(),vec![],vec![],vec![],None,2,
        Arc::new(TestPreparationReceipt {scope,shared:scheduler.shared.clone(),after:vec![1],calls:calls.clone()}));
    assert!(matches!(result,Err(DataFlowError::Cancelled)));
    assert_eq!(calls.load(Ordering::Acquire),0);
    let state=scheduler.shared.state.lock();let record=&state.owners[&owner.id].requests[&1];
    assert!(record.operations.is_empty() && record.retired_native.is_empty());
}

#[test]
fn preparation_cancel_retires_failed_unbound_create_without_retiring_request() {
    use crate::global_param::{request_refs::GlobalRequestRefs,transfers::{PublicationContextDeclaration,PublicationLane,PublicationDomain,PublicationKind,PublicationAllocation}};
    use super::requests::publication_context::PublicationContextAdmission;
    struct ContextReceipt {inner:TestPreparationReceipt,context:PublicationContextAdmission}
    impl NativeRequestOperation for ContextReceipt {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {self.inner.scope()}
        fn identity(&self)->Result<Value> {self.inner.identity()}
        fn dependencies(&self)->Vec<u64> {self.inner.dependencies()}
        fn publication_context_admission(&self)->Option<PublicationContextAdmission> {Some(self.context.clone())}
        fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {self.inner.execute()}
    }
    let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:3,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));let receipts=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let submit=|extra:bool| {
        let mut sources=vec![(1,PreparationSource::Empty)];if extra {sources.push((4,PreparationSource::Empty));}
        let context=PublicationContextAdmission::Create {context:100,declaration:PublicationContextDeclaration {
            lanes:vec![PublicationLane {lane:0,domains:vec![PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"kv".into(),rank:0,identity:None}]}],
            allocations:vec![PublicationAllocation {request:1,operation:2}]}};
        scheduler.submit_resource_preparation(owner,1,sources,refs.clone(),vec![DeferredPreparationAllocation {operation:2,
            resolver:Arc::new(TestDeferredAllocation {scope:scope.clone(),shared:scheduler.shared.clone(),source:1,
                plan:deferred_test_plan("b",1),calls:calls.clone(),fail:true})}],vec![],vec![],None,3,
            Arc::new(ContextReceipt {context,inner:TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),after:vec![2],calls:receipts.clone()}}))
    };
    assert_eq!(submit(false).unwrap().len(),3);
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,3),TransferStatus::Failed {quarantined:false,..}));
    assert_eq!(receipts.load(Ordering::Acquire),0,"failed allocation must prevent receipt resolution/binding");
    omni_native_runtime::task::block_on(scheduler.cancel_resource_preparation_and_wait(owner,1,3,&refs)).unwrap();
    {
        let state=scheduler.shared.state.lock();let record=&state.owners[&owner.id].requests[&1];
        assert!(record.operations.is_empty());
        assert!(record.producers.as_ref().unwrap().contexts.is_empty(),"unbound Create must not leak original context");
    }
    assert!(scope.check().is_ok(),"only the original preparation is cancelled");
    assert_eq!(refs.private_reserved_pages(),0);
    assert!(submit(false).is_err(),"original R/context IDs cannot reopen after cancellation");
}

#[test]
fn cancelling_join_preparation_preserves_original_context_and_next_join() {
    let _identity_parity=deferred_allocation::IdentityParityGuard::new();
    use crate::global_param::{request_refs::GlobalRequestRefs,transfers::{PublicationContextDeclaration,PublicationLane,PublicationDomain,PublicationKind,PublicationAllocation,PublicationContextLane}};
    use super::requests::publication_context::PublicationContextAdmission;
    struct ContextReceipt {inner:TestPreparationReceipt,context:PublicationContextAdmission}
    impl NativeRequestOperation for ContextReceipt {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {self.inner.scope()}
        fn identity(&self)->Result<Value> {self.inner.identity()}
        fn dependencies(&self)->Vec<u64> {self.inner.dependencies()}
        fn publication_context_admission(&self)->Option<PublicationContextAdmission> {Some(self.context.clone())}
        fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {self.inner.execute()}
    }
    let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:12,reserved_demand:1,max_records:64,max_active_bytes:64,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,64,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let submit=|base:u64,fail:bool| {
        let context=if base==0 {PublicationContextAdmission::Create {context:100,declaration:PublicationContextDeclaration {
            lanes:vec![PublicationLane {lane:0,domains:vec![PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"kv".into(),rank:0,identity:None}]}],
            allocations:vec![PublicationAllocation {request:1,operation:2}]}}}
        else {PublicationContextAdmission::Join {lane:PublicationContextLane {owner,request:1,context:100,lane:0},
            allocations:vec![PublicationAllocation {request:1,operation:base+2}]}};
        scheduler.submit_resource_preparation(owner,1,vec![(base+1,PreparationSource::Empty)],refs.clone(),
            vec![DeferredPreparationAllocation {operation:base+2,resolver:Arc::new(TestDeferredAllocation {
                scope:scope.clone(),shared:scheduler.shared.clone(),source:base+1,plan:deferred_test_plan("b",1),
                calls:Arc::new(std::sync::atomic::AtomicUsize::new(0)),fail})}],vec![],vec![],None,base+3,
            Arc::new(ContextReceipt {context,inner:TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),
                after:vec![base+2],calls:Arc::new(std::sync::atomic::AtomicUsize::new(0))}}))
    };
    submit(0,false).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,3),TransferStatus::NativeOperation {..}));
    submit(10,true).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,13),TransferStatus::Failed {quarantined:false,..}));
    omni_native_runtime::task::block_on(scheduler.cancel_resource_preparation_and_wait(owner,1,13,&refs)).unwrap();
    assert_eq!(refs.private_reserved_pages(),1,"failed Join must not release original allocation");
    assert!(scope.check().is_ok());
    {
        let state=scheduler.shared.state.lock();let record=&state.owners[&owner.id].requests[&1];
        assert!(record.operations.contains_key(&2));
        assert!(!record.operations.contains_key(&13));
        assert_eq!(record.producers.as_ref().unwrap().contexts.len(),1);
    }
    // Admission, not merely context presence, proves cancellation did not seal
    // the original lane or mark its context cancelled/completed.
    submit(20,false).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,23),TransferStatus::NativeOperation {..}));
    omni_native_runtime::task::block_on(scheduler.cancel_resource_preparation_and_wait(owner,1,23,&refs)).unwrap();
    assert_eq!(refs.private_reserved_pages(),1);
    omni_native_runtime::task::block_on(scheduler.cancel_resource_preparation_and_wait(owner,1,3,&refs)).unwrap();
    assert_eq!(refs.private_reserved_pages(),0);
    assert!(scheduler.poll_request(owner,1).unwrap().is_empty());
}

#[test]
fn cancelling_create_waits_for_external_join_fence_before_releasing_own_allocation() {
    use crate::global_param::{request_refs::GlobalRequestRefs,transfers::{PublicationContextDeclaration,PublicationLane,PublicationDomain,PublicationKind,PublicationAllocation,PublicationContextLane}};
    use super::requests::publication_context::PublicationContextAdmission;
    struct ContextReceipt {inner:TestPreparationReceipt,context:PublicationContextAdmission,scheduler:std::sync::Weak<PhysicalTransfers>}
    impl NativeRequestOperation for ContextReceipt {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {self.inner.scope()}
        fn identity(&self)->Result<Value> {self.inner.identity()}
        fn dependencies(&self)->Vec<u64> {self.inner.dependencies()}
        fn publication_context_admission(&self)->Option<PublicationContextAdmission> {Some(self.context.clone())}
        fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
            Box::pin(async {
                let result=self.inner.execute().await?;
                if matches!(&self.context,PublicationContextAdmission::Join {..}) {
                    self.scheduler.upgrade().unwrap().realize_preparation_producer(self.inner.scope.owner(),1,13,14,ProducerPlan {
                        allocation_operation:12,pages:vec![],ranks:vec![crate::global_param::request_refs::RankSelection {
                            participant:crate::global_param::request_refs::RankComponent {rank:0,component:0},branch:0,indices:vec![0]}]})?;
                }
                Ok(result)
            })
        }
    }
    let setup=fixture();let scheduler=Arc::new(PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:12,reserved_demand:1,max_records:64,max_active_bytes:64,aging_ms:1000}).unwrap());
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,64,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let submit=|base:u64,fail:bool| {
        let context=if base==0 {PublicationContextAdmission::Create {context:100,declaration:PublicationContextDeclaration {
            lanes:vec![PublicationLane {lane:0,domains:vec![PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"kv".into(),rank:0,identity:None}]}],
            allocations:vec![PublicationAllocation {request:1,operation:2}]}}}
        else {PublicationContextAdmission::Join {lane:PublicationContextLane {owner,request:1,context:100,lane:0},
            allocations:vec![PublicationAllocation {request:1,operation:base+2}]}};
        scheduler.submit_resource_preparation(owner,1,vec![(base+1,PreparationSource::Empty)],refs.clone(),
            vec![DeferredPreparationAllocation {operation:base+2,resolver:Arc::new(TestDeferredAllocation {
                scope:scope.clone(),shared:scheduler.shared.clone(),source:base+1,plan:deferred_test_plan("b",1),
                calls:Arc::new(std::sync::atomic::AtomicUsize::new(0)),fail})}],if base==10 {vec![DeferredPreparationProducer {operation:14,allocation_operation:12}]} else {vec![]},vec![],None,base+3,
            Arc::new(ContextReceipt {context,scheduler:Arc::downgrade(&scheduler),inner:TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),
                after:vec![base+2],calls:Arc::new(std::sync::atomic::AtomicUsize::new(0))}}))
    };
    submit(0,false).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,3),TransferStatus::NativeOperation {..}));
    submit(10,false).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,13),TransferStatus::NativeOperation {..}));
    let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
    let descriptor=scheduler.export_native_host(owner,1,14,
        crate::global_param::request_refs::RankComponent {rank:0,component:0},server).unwrap();
    let mut imported=unsafe {crate::memory::ImportedHostWrite::open(descriptor,client)}.unwrap();
    let mut create=Box::pin(scheduler.cancel_resource_preparation_and_wait(owner,1,3,&refs));
    let mut join=Box::pin(scheduler.cancel_resource_preparation_and_wait(owner,1,13,&refs));
    let waker=std::task::Waker::noop();let mut cx=std::task::Context::from_waker(waker);
    assert!(std::future::Future::poll(create.as_mut(),&mut cx).is_pending());
    assert_eq!(refs.private_reserved_pages(),2,"external affiliation must block Create allocation release before any side effects");
    assert!(std::future::Future::poll(join.as_mut(),&mut cx).is_pending());
    assert_eq!(refs.private_reserved_pages(),2,"Join cancellation must retain the exported physical writer fence");
    unsafe {imported.close().unwrap();}
    let results=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(
        vec![create,join],std::num::NonZeroUsize::new(2).unwrap()));
    for result in results {result.unwrap();}
    assert_eq!(refs.private_reserved_pages(),0);
    assert!(scope.check().is_ok());
    assert!(scheduler.poll_request(owner,1).unwrap().is_empty());
}

#[test]
fn native_preparation_source_and_cleanup_are_atomic_and_batch_cancel_waits_physical_source() {
    let _identity_parity=deferred_allocation::IdentityParityGuard::new();
    use crate::global_param::request_refs::GlobalRequestRefs;
    use std::{future::Future,task::{Context,Waker}};
    struct Source {
        scope:Arc<crate::lifecycle::RequestScope>,started:std::sync::atomic::AtomicBool,
        finished:std::sync::atomic::AtomicBool,closed:std::sync::atomic::AtomicUsize,
        gate:Mutex<Option<omni_native_runtime::promise::Promise<()>>>}
    impl NativeRequestOperation for Source {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"kind":"native_source_test"}))}
        fn dependencies(&self)->Vec<u64> {vec![1]}
        fn execute(&self)->std::pin::Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {
            Box::pin(async move {
                let pending=self.gate.lock().take().expect("source executes once");
                self.started.store(true,Ordering::Release);
                assert_eq!(pending.await,Some(()));
                self.finished.store(true,Ordering::Release);Ok(json!({"read":true}))
            })
        }
    }
    impl RequestCleanup for Source {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"kind":"native_source_cleanup_test"}))}
        fn close(&self)->std::pin::Pin<Box<dyn Future<Output=Result<()>>+Send+'_>> {
            Box::pin(async move {
                assert!(self.finished.load(Ordering::Acquire),"cleanup overtook physical read");
                self.closed.fetch_add(1,Ordering::AcqRel);Ok(())
            })
        }
    }
    let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let (release,pending)=omni_native_runtime::promise::promise();
    let source=Arc::new(Source {scope:scope.clone(),started:std::sync::atomic::AtomicBool::new(false),
        finished:std::sync::atomic::AtomicBool::new(false),closed:std::sync::atomic::AtomicUsize::new(0),gate:Mutex::new(Some(pending))});
    let submit=|cleanup|scheduler.submit_resource_preparation(owner,1,
        vec![(1,PreparationSource::Empty),(2,PreparationSource::Native {work:source.clone(),cleanup:Some((cleanup,source.clone()))})],refs.clone(),
        vec![],vec![],vec![],None,4,Arc::new(TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),after:vec![1,2],
            calls:Arc::new(std::sync::atomic::AtomicUsize::new(0))}));
    assert!(submit(1).is_err(),"cleanup cannot alias original source");
    assert!(scheduler.poll_request(owner,1).unwrap().is_empty(),"rejection must not admit a partial source");
    assert_eq!(submit(3).unwrap().len(),4);
    assert_eq!(submit(3).unwrap().len(),4,"exact batch replay retains cleanup");
    let deadline=Instant::now()+Duration::from_secs(5);
    while !source.started.load(Ordering::Acquire) {assert!(Instant::now()<deadline);thread::yield_now();}
    let mut cancel=Box::pin(scheduler.cancel_resource_preparation_and_wait(owner,1,4,&refs));
    assert!(cancel.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
    assert_eq!(source.closed.load(Ordering::Acquire),0);
    assert!(scope.check().is_ok(),"batch close must not cancel original request");
    assert!(release.resolve(()));
    omni_native_runtime::task::block_on(cancel).unwrap();
    assert_eq!(source.closed.load(Ordering::Acquire),1);
    assert!(scheduler.poll_request(owner,1).unwrap().is_empty());
    assert!(scope.check().is_ok());
    // The existing request remains usable after this acquired read is drained.
    scheduler.submit_resource_preparation(owner,1,vec![(10,PreparationSource::Empty)],refs.clone(),vec![],vec![],vec![],None,11,
        Arc::new(TestPreparationReceipt {scope,shared:scheduler.shared.clone(),after:vec![10],calls:Arc::new(std::sync::atomic::AtomicUsize::new(0))})).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,11),TransferStatus::NativeOperation {..}));
}

#[test]
fn native_source_cleanup_waits_running_transitive_consumer_and_preserves_unknown() {
    use crate::global_param::request_refs::GlobalRequestRefs;
    use std::{future::Future,task::{Context,Waker}};
    struct Dispose {scope:Arc<crate::lifecycle::RequestScope>,calls:Arc<std::sync::atomic::AtomicUsize>}
    impl RequestCleanup for Dispose {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"kind":"source_dispose"}))}
        fn close(&self)->std::pin::Pin<Box<dyn Future<Output=Result<()>>+Send+'_>> {
            Box::pin(async move {self.calls.fetch_add(1,Ordering::AcqRel);Ok(())})
        }
    }
    struct Consumer {scope:Arc<crate::lifecycle::RequestScope>,gate:Mutex<Option<omni_native_runtime::promise::Promise<()>>>,started:Arc<std::sync::atomic::AtomicBool>,mode:u8}
    impl NativeRequestOperation for Consumer {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"kind":"native_consumer","mode":self.mode}))}
        fn dependencies(&self)->Vec<u64> {vec![5]}
        fn execute(&self)->std::pin::Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {
            Box::pin(async move {
                let gate=self.gate.lock().take().unwrap();self.started.store(true,Ordering::Release);assert_eq!(gate.await,Some(()));
                match self.mode {0=>Ok(json!({"consumed":true})),1=>Err(DataFlowError::OperationFailed("injected physically safe failure".into())),
                    _=>Err(DataFlowError::Quarantined("injected native completion loss".into()))}
            })
        }
    }
    for mode in 0..3 {
        let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
            workers:1,capacity:12,reserved_demand:1,max_records:32,max_active_bytes:32,aging_ms:1000}).unwrap();
        let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let closes=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let receipt=|after|Arc::new(TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),after,calls:Arc::new(std::sync::atomic::AtomicUsize::new(0))});
        scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty),(2,PreparationSource::Native {
            work:receipt(vec![1]),cleanup:Some((3,Arc::new(Dispose {scope:scope.clone(),calls:closes.clone()})))} )],
            refs.clone(),vec![],vec![],vec![],None,4,receipt(vec![1,2])).unwrap();
        assert!(matches!(await_preparation_terminal(&scheduler,owner,1,4),TransferStatus::NativeOperation {..}));
        scheduler.submit_owned_native_io(owner,1,5,receipt(vec![4])).unwrap();
        assert!(matches!(await_preparation_terminal(&scheduler,owner,1,5),TransferStatus::NativeOperation {..}));
        let (release,gate)=omni_native_runtime::promise::promise();
        let started=Arc::new(std::sync::atomic::AtomicBool::new(false));
        scheduler.submit_owned_native_io(owner,1,6,Arc::new(Consumer {scope:scope.clone(),gate:Mutex::new(Some(gate)),started:started.clone(),mode})).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let state=scheduler.shared.state.lock();let id=requests::operation_job(&state,owner,1,6).unwrap();let job=&state.jobs[&id];
            if started.load(Ordering::Acquire) {assert_eq!(job.progress(),Progress::MetadataPending);assert!(job.pending.is_none());assert_eq!(job.preparation_borrows.len(),1);break;}
            assert!(Instant::now()<deadline);drop(state);thread::yield_now();
        }
        let mut cancelled=Box::pin(scheduler.cancel_resource_preparation_and_wait(owner,1,4,&refs));
        assert!(cancelled.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
        assert_eq!(closes.load(Ordering::Acquire),0,"consumed edges are not disposal proof");
        assert!(scheduler.submit_owned_native_io(owner,1,7,receipt(vec![5])).is_err(),"closed transitive source cannot admit a new consumer");
        assert!(release.resolve(()));
        let result=omni_native_runtime::task::block_on(cancelled);
        if mode==2 {assert!(matches!(result,Err(DataFlowError::Quarantined(_))));assert_eq!(closes.load(Ordering::Acquire),0);}
        else {result.unwrap();assert_eq!(closes.load(Ordering::Acquire),1);}
        assert!(scope.check().is_ok());
    }
}

#[test]
fn preparation_stage_parent_replay_and_cancel_follow_accepted_original_jobs() {
    use std::{future::Future,pin::Pin,task::{Context,Poll,Waker}};
    struct Stage {
        scope:Arc<crate::lifecycle::RequestScope>,parent:Option<u64>,after:Vec<u64>,
        gate:Mutex<Option<omni_native_runtime::promise::Promise<()>>>,started:Arc<std::sync::atomic::AtomicBool>,
        calls:Arc<std::sync::atomic::AtomicUsize>}
    impl NativeRequestOperation for Stage {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"stage_parent":self.parent,"after":self.after}))}
        fn dependencies(&self)->Vec<u64> {self.after.clone()}
        fn preparation_parent(&self)->Option<u64> {self.parent}
        fn execute(&self)->Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {Box::pin(async move {
            self.calls.fetch_add(1,Ordering::AcqRel);
            let gate=self.gate.lock().take();self.started.store(true,Ordering::Release);
            if let Some(gate)=gate {assert_eq!(gate.await,Some(()));}
            Ok(json!({"stage_parent":self.parent}))
        })}
    }
    let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:16,reserved_demand:1,max_records:64,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let stage=|parent,after,gate,started|Arc::new(Stage {scope:scope.clone(),parent,after,gate:Mutex::new(gate),started,calls:calls.clone()});
    let root=stage(None,vec![1],None,Arc::default());
    scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty)],refs.clone(),vec![],vec![],vec![],None,2,root).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,2),TransferStatus::NativeOperation {..}));
    let child=stage(Some(2),vec![2,3],None,Arc::default());
    for _ in 0..2 {
        scheduler.submit_resource_preparation(owner,1,vec![(2,PreparationSource::ExistingNative {operation:2}),(3,PreparationSource::Empty)],
            refs.clone(),vec![],vec![],vec![],None,4,child.clone()).unwrap();
        assert!(matches!(await_preparation_terminal(&scheduler,owner,1,4),TransferStatus::NativeOperation {..}));
    }
    assert_eq!(calls.load(Ordering::Acquire),2,"exact phase replay executes neither predecessor nor stage twice");
    let (release,gate)=omni_native_runtime::promise::promise();let started=Arc::new(std::sync::atomic::AtomicBool::new(false));
    scheduler.submit_resource_preparation(owner,1,vec![(4,PreparationSource::ExistingNative {operation:4}),(5,PreparationSource::Empty)],
        refs.clone(),vec![],vec![],vec![],None,6,stage(Some(4),vec![4,5],Some(gate),started.clone())).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    while !started.load(Ordering::Acquire) {assert!(Instant::now()<deadline);thread::yield_now();}
    let mut cancelled=Box::pin(scheduler.cancel_resource_preparation_and_wait(owner,1,2,&refs));
    assert!(matches!(cancelled.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
    assert!(scheduler.submit_resource_preparation(owner,1,vec![(4,PreparationSource::ExistingNative {operation:4}),(7,PreparationSource::Empty)],
        refs.clone(),vec![],vec![],vec![],None,8,stage(Some(4),vec![4,7],None,Arc::default())).is_err());
    assert!(release.resolve(()));omni_native_runtime::task::block_on(cancelled).unwrap();
    assert!(scheduler.poll_request(owner,1).unwrap().is_empty());scope.check().unwrap();
    scheduler.submit_resource_preparation(owner,1,vec![(10,PreparationSource::Empty)],refs.clone(),vec![],vec![],vec![],None,11,
        stage(None,vec![10],None,Arc::default())).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,11),TransferStatus::NativeOperation {..}));
}

#[test]
fn preparation_unknown_stage_still_drains_known_running_sibling() {
    use std::{future::Future,pin::Pin,task::{Context,Waker}};
    struct Stage {
        scope:Arc<crate::lifecycle::RequestScope>,parent:Option<u64>,after:Vec<u64>,unknown:bool,
        gate:Mutex<Option<omni_native_runtime::promise::Promise<()>>>,started:Arc<std::sync::atomic::AtomicBool>}
    impl NativeRequestOperation for Stage {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"parent":self.parent,"after":self.after,"unknown":self.unknown}))}
        fn preparation_parent(&self)->Option<u64> {self.parent}
        fn preparation_identity(&self)->Option<Arc<str>> {Some(Arc::from("original_pipeline"))}
        fn dependencies(&self)->Vec<u64> {self.after.clone()}
        fn execute(&self)->Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {Box::pin(async move {
            let gate=self.gate.lock().take();self.started.store(true,Ordering::Release);
            if let Some(gate)=gate {assert_eq!(gate.await,Some(()));}
            if self.unknown {Err(DataFlowError::Quarantined("injected native completion loss".into()))}
            else {Ok(json!({"physical_done":true}))}
        })}
    }
    let setup=fixture();let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:2,capacity:16,reserved_demand:1,max_records:64,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new(1,32,setup.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let stage=|parent,after,unknown,gate,started|Arc::new(Stage {scope:scope.clone(),parent,after,unknown,gate:Mutex::new(gate),started});
    scheduler.submit_resource_preparation(owner,1,vec![(1,PreparationSource::Empty)],refs.clone(),vec![],vec![],vec![],None,2,
        stage(None,vec![1],false,None,Arc::default())).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,2),TransferStatus::NativeOperation {..}));
    let (release,gate)=omni_native_runtime::promise::promise();let started=Arc::new(std::sync::atomic::AtomicBool::new(false));
    scheduler.submit_resource_preparation(owner,1,vec![(2,PreparationSource::ExistingNative {operation:2}),(3,PreparationSource::Empty)],
        refs.clone(),vec![],vec![],vec![],None,4,stage(Some(2),vec![2,3],false,Some(gate),started.clone())).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    while !started.load(Ordering::Acquire) {assert!(Instant::now()<deadline);thread::yield_now();}
    scheduler.submit_resource_preparation(owner,1,vec![(2,PreparationSource::ExistingNative {operation:2}),(5,PreparationSource::Empty)],
        refs.clone(),vec![],vec![],vec![],None,6,stage(Some(2),vec![2,5],true,None,Arc::default())).unwrap();
    assert!(matches!(await_preparation_terminal(&scheduler,owner,1,6),TransferStatus::Failed {quarantined:true,..}));
    assert!(matches!(omni_native_runtime::task::block_on(scheduler.cancel_preparation_identity_and_wait(owner,1,2,"changed_pipeline",&refs)),
        Ok(PreparationCancellation::DeclarationConflict)));
    {
        let state=scheduler.shared.state.lock();let id=requests::operation_job(&state,owner,1,4).unwrap();
        assert!(!state.jobs[&id].cancelled(),"identity conflict cannot close the accepted pipeline");
    }
    let mut cancel=Box::pin(scheduler.cancel_preparation_identity_and_wait(owner,1,2,"original_pipeline",&refs));
    assert!(cancel.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending(),"Unknown must not skip known running IO");
    assert!(release.resolve(()));
    assert!(matches!(omni_native_runtime::task::block_on(cancel),Err(DataFlowError::Quarantined(_))));
    let state=scheduler.shared.state.lock();
    let known=requests::operation_job(&state,owner,1,4).unwrap();assert!(state.jobs[&known].releasable());
    let unknown=requests::operation_job(&state,owner,1,6).unwrap();assert_eq!(state.jobs[&unknown].progress(),Progress::Quarantined);
    assert!(!state.jobs[&unknown].releasable(),"unknown original owner cannot be retired");
    drop(state);scope.check().unwrap();
}

#[test]
fn request_retirement_waits_for_all_original_disposal_waves_and_duplicate_release() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    let (first,second)={let mut state=scheduler.shared.state.lock();
        let mut first=Disposals::default();let mut second=Disposals::default();
        first.hold(&mut state,Some(Binding {owner:owner.id,request:1}));
        second.hold(&mut state,Some(Binding {owner:owner.id,request:1}));(first,second)};
    assert!(!scheduler.release_request(owner,1).unwrap());
    first.dispose(&scheduler.shared);
    assert!(!scheduler.release_request(owner,1).unwrap());
    assert!(!scheduler.request_release_status(owner,1).unwrap());
    second.dispose(&scheduler.shared);
    assert!(scheduler.request_release_status(owner,1).unwrap());
    assert!(scheduler.release_request(owner,1).unwrap());
}

#[test]
fn failed_original_resource_release_cannot_publish_retirement_until_explicit_successful_retry() {
    struct Failing(Arc<AtomicBool>);
    impl OwnerResources for Failing {fn release_request(&self,_:u64)->Result<()> {
        if self.0.load(Ordering::Acquire) {Err(DataFlowError::Quarantined("original facade release".into()))} else {Ok(())}
    }}
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    let failed=Arc::new(AtomicBool::new(false));
    scheduler.bind_owner_resources(owner,|_|Ok(Arc::new(Failing(failed.clone())))).unwrap();
    let mut prior=Disposals::default();
    prior.hold(&mut scheduler.shared.state.lock(),Some(Binding {owner:owner.id,request:1}));
    assert!(!scheduler.release_request(owner,1).unwrap());
    failed.store(true,Ordering::Release);
    assert!(matches!(scheduler.release_request(owner,1),Err(DataFlowError::Quarantined(_))));
    prior.dispose(&scheduler.shared);
    assert!(!scheduler.request_release_status(owner,1).unwrap());
    failed.store(false,Ordering::Release);
    assert!(scheduler.release_request(owner,1).unwrap());
}

#[test]
fn native_ack_detached_original_job_blocks_concurrent_duplicate_release() {
    use crate::global_param::{request_refs::GlobalRequestRefs,metadata::redis::RedisMetadata};
    use std::{sync::mpsc,future::Future,task::{Context,Poll,Wake,Waker}};
    struct ReleaseWake(mpsc::Sender<()>);
    impl Wake for ReleaseWake {fn wake(self:Arc<Self>) {let _=self.0.send(());}fn wake_by_ref(self:&Arc<Self>) {let _=self.0.send(());}}
    let setup=fixture();
    let scheduler=PhysicalTransfers::new(1,setup.shared.store.clone(),TransferLimits {
        workers:1,capacity:4,reserved_demand:1,max_records:1024,max_active_bytes:32,aging_ms:1000}).unwrap();
    let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,1024,scheduler.shared.store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let metadata=Arc::new(RedisMetadata::new("redis://127.0.0.1:1/","ack-disposal",1,Duration::from_millis(5)).unwrap());
    scheduler.submit_prefix_match(owner,1,1,vec![vec![(plan(1).page,key("a"))]],refs,metadata,None).unwrap();
    let reports=omni_native_runtime::task::block_on(scheduler.wait_request_selected(owner,1,&[1])).unwrap();
    assert!(matches!(reports[0].status,TransferStatus::PrefixMatched {..}));
    // Successful observation may precede the completion-wave payload drop.
    // Join that original accounting before isolating the ACK disposal event.
    omni_native_runtime::task::block_on(async {loop {
        let observed=scheduler.shared.events.observe();
        if scheduler.shared.state.lock().owners[&owner.id].requests[&1].inflight_disposals==0 {break;}
        scheduler.shared.events.wait_changed_async(observed).await;
    }});
    let detached={let mut state=scheduler.shared.state.lock();
        retire_native_ready(&mut state,Binding {owner:owner.id,request:1},vec![1]).unwrap().0};
    assert_eq!(detached.len(),1);
    let (entered_tx,entered_rx)=mpsc::channel();let (allow_tx,allow_rx)=mpsc::channel();
    let shared=scheduler.shared.clone();
    let disposer=thread::spawn(move || {entered_tx.send(()).unwrap();allow_rx.recv().unwrap();detached.dispose(&shared);});
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let first=scheduler.release_request(owner,1).unwrap();
    let replay=scheduler.release_request(owner,1).unwrap();
    let before=scheduler.request_release_status(owner,1).unwrap();
let (wake_tx,wake_rx)=mpsc::channel();let waker=Waker::from(Arc::new(ReleaseWake(wake_tx)));
    let mut cx=Context::from_waker(&waker);let mut wait=Box::pin(scheduler.wait_request_released(owner,1));
    assert!(matches!(wait.as_mut().poll(&mut cx),Poll::Pending));
    // Reproduce worker::take: an early event wakes the waiter, which sees the
    // still-held original ACK and registers again before final disposal.
    scheduler.shared.events.notify();
    assert!(matches!(wait.as_mut().poll(&mut cx),Poll::Pending));
    while wake_rx.try_recv().is_ok() {}
    allow_tx.send(()).unwrap();disposer.join().unwrap();
    wake_rx.recv_timeout(Duration::from_secs(5)).expect("retirement disposal must wake the re-registered observer without caller notification");
    assert!(matches!(wait.as_mut().poll(&mut cx),Poll::Ready(Ok(()))));
    assert!(!first && !replay && !before,"an ACK removed from the Job map still owns its original resources");
    omni_native_runtime::task::block_on(scheduler.wait_request_released(owner,1)).unwrap();
    assert!(scheduler.release_request(owner,1).unwrap());
}

#[test]
fn owner_shutdown_waits_for_aggregate_resource_destructor_notification() {
    use std::sync::mpsc;
    struct HeldFacade {entered:mpsc::Sender<()>,allow:std::sync::Mutex<mpsc::Receiver<()>>,shared:std::sync::Weak<Shared>}
    impl OwnerResources for HeldFacade {fn release_request(&self,_:u64)->Result<()> {Ok(())}}
    impl Drop for HeldFacade {fn drop(&mut self) {
        assert!(self.shared.upgrade().unwrap().state.try_lock().is_some());
        self.entered.send(()).unwrap();self.allow.lock().unwrap().recv().unwrap();
    }}
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    let (entered_tx,entered_rx)=mpsc::channel();let (allow_tx,allow_rx)=mpsc::channel();
    scheduler.bind_owner_resources(owner,|_|Ok(Arc::new(HeldFacade {entered:entered_tx,
        allow:std::sync::Mutex::new(allow_rx),shared:Arc::downgrade(&scheduler.shared)}))).unwrap();
    stop(&scheduler.shared);
    let detached={let mut state=scheduler.shared.state.lock();drain_one(&mut state).unwrap()};
    let shared=scheduler.shared.clone();let disposer=thread::spawn(move ||detached.dispose(&shared));
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let retired=scheduler.request_retired(owner,1);
    let ready=shutdown_disposals_ready(&scheduler.shared.state.lock());
    omni_native_runtime::task::block_on(scheduler.shared.owner_ready.notified());
    let mut completed=Box::pin(scheduler.shared.owner_ready.notified());
    use std::{future::Future,task::{Context,Poll,Waker}};
    let mut cx=Context::from_waker(Waker::noop());
    assert!(matches!(completed.as_mut().poll(&mut cx),Poll::Pending));
    allow_tx.send(()).unwrap();disposer.join().unwrap();
    assert!(!retired && !ready,"neither owner absence nor shutdown may precede the facade destructor");
    assert!(matches!(completed.as_mut().poll(&mut cx),Poll::Ready(())),"final disposal must notify shutdown without polling");
    assert!(shutdown_disposals_ready(&scheduler.shared.state.lock()));
    assert!(scheduler.request_retired(owner,1));
}

#[test]
fn older_successful_release_cannot_clear_concurrent_failure_epoch() {
    use std::sync::{mpsc,atomic::AtomicUsize};
    struct RacingFacade {calls:AtomicUsize,entered:mpsc::Sender<()>,allow:std::sync::Mutex<mpsc::Receiver<()>>}
    impl OwnerResources for RacingFacade {fn release_request(&self,_:u64)->Result<()> {
        match self.calls.fetch_add(1,Ordering::AcqRel) {
            1=>{self.entered.send(()).unwrap();self.allow.lock().unwrap().recv().unwrap();Ok(())},
            2=>Err(DataFlowError::Quarantined("newer release failure".into())),
            _=>Ok(())}
    }}
    let scheduler=Arc::new(fixture());let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    let (entered_tx,entered_rx)=mpsc::channel();let (allow_tx,allow_rx)=mpsc::channel();
    scheduler.bind_owner_resources(owner,|_|Ok(Arc::new(RacingFacade {calls:AtomicUsize::new(0),entered:entered_tx,allow:std::sync::Mutex::new(allow_rx)}))).unwrap();
    let mut original=Disposals::default();original.hold(&mut scheduler.shared.state.lock(),Some(Binding {owner:owner.id,request:1}));
    assert!(!scheduler.release_request(owner,1).unwrap());
    let old=scheduler.clone();let slow=thread::spawn(move ||old.release_request(owner,1));
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    // Leave only the slow release wave alive before the newer failure.
    original.dispose(&scheduler.shared);
    let failed=scheduler.release_request(owner,1);
    allow_tx.send(()).unwrap();let older=slow.join().unwrap();
    assert!(matches!(failed,Err(DataFlowError::Quarantined(_))));
    assert!(!older.unwrap());
    assert!(!scheduler.request_release_status(owner,1).unwrap());
    assert!(scheduler.release_request(owner,1).unwrap(),"a subsequent explicit successful retry may retire");
}

#[test]
fn ordinary_disposal_does_not_wake_owner_maintenance_or_duplicate_events() {
    use std::{future::Future,task::{Context,Poll,Waker}};
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    scheduler.request_scopes(&[(owner,1)]).unwrap();
    let mut completed=Box::pin(scheduler.shared.owner_ready.notified());
    let mut cx=Context::from_waker(Waker::noop());
    assert!(matches!(completed.as_mut().poll(&mut cx),Poll::Pending));
    let mut batch=Disposals::default();batch.hold(&mut scheduler.shared.state.lock(),Some(Binding {owner:owner.id,request:1}));
    let observed=scheduler.shared.events.observe();
    batch.dispose(&scheduler.shared);
    assert_eq!(scheduler.shared.events.observe(),observed);
    assert!(matches!(completed.as_mut().poll(&mut cx),Poll::Pending));
    scheduler.release_request(owner,1).unwrap();
}

#[test]
fn failed_reclaiming_shell_finishes_shutdown_as_quarantined_without_retirement() {
    struct RejectRelease;
    impl OwnerResources for RejectRelease {fn release_request(&self,_:u64)->Result<()> {
        Err(DataFlowError::Quarantined("repeated facade release failed".into()))
    }}
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    scheduler.bind_owner_resources(owner,|_|Ok(Arc::new(RejectRelease))).unwrap();
    // Stop exactly at the original reaper's detach phase. This bookkeeping
    // fixture has no IO work; no physical fence or job outcome is fabricated.
    let detached={let mut state=scheduler.shared.state.lock();
        state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&1).unwrap().releasing=true;
        let detached=reap_request(&mut state,Binding {owner:owner.id,request:1});
        assert!(state.owners[&owner.id].requests[&1].reclaiming);detached};
    assert!(matches!(scheduler.release_request(owner,1),Err(DataFlowError::Quarantined(_))));
    detached.dispose(&scheduler.shared);
    {let state=scheduler.shared.state.lock();let request=&state.owners[&owner.id].requests[&1];
        assert!(request.reclaiming && request.reclaim_failed);assert_eq!(request.inflight_disposals,0);}
    assert!(!scheduler.request_release_status(owner,1).unwrap());
    stop(&scheduler.shared);
    let drained=omni_native_runtime::task::block_on(drain(scheduler.shared.clone()));
    assert!(matches!(drained,Err(DataFlowError::Quarantined(_))));
    assert!(!scope.released());assert!(!scheduler.request_retired(owner,1));
}

#[test]
fn panicking_original_resource_destructor_never_certifies_retirement_or_shutdown() {
    struct PanicDrop;
    impl OwnerResources for PanicDrop {fn release_request(&self,_:u64)->Result<()> {Ok(())}}
    impl Drop for PanicDrop {fn drop(&mut self) {panic!("original resource destructor panic");}}
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    scheduler.bind_owner_resources(owner,|_|Ok(Arc::new(PanicDrop))).unwrap();
    stop(&scheduler.shared);
    let detached={let mut state=scheduler.shared.state.lock();drain_one(&mut state).unwrap()};
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||detached.dispose(&scheduler.shared)));
    assert!(result.is_err());
    let state=scheduler.shared.state.lock();
    assert!(state.owners[&owner.id].inflight_disposals>0,"unwinding is not proof that the physical disposer completed");
    assert!(!shutdown_disposals_ready(&state));drop(state);
    assert!(!scope.released());assert!(!scheduler.request_retired(owner,1));
}

#[test]
fn encoded_prepare_original_ledger_replay_conflict_bounds_and_atomic_failure() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let declaration=json!({"ids":(0..1024u64).collect::<Vec<_>>(),"metadata":{"$serde_json::private::RawValue":"ordinary metadata"}});
    let encoding=PreparationEncoding::new(&declaration).unwrap();let encode=|p:&(u8,&Value),out:&mut Vec<u8>|encoding.append_tagged(p.0,out);
    let builds=std::sync::atomic::AtomicUsize::new(0);
    let make=|ops:Vec<(u64,(u8,&Value))>| {builds.fetch_add(1,Ordering::SeqCst);Ok(ops.into_iter().map(|_|Pending {bytes:0,waiting_for:None,after:vec![],frontier:vec![],plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:Arc::new(TestPreparationReceipt {scope:scope.clone(),shared:scheduler.shared.clone(),after:vec![],calls:Arc::new(std::sync::atomic::AtomicUsize::new(0))})}))}).collect())};
    let submit=|ops,prepare|scheduler.submit_producer_work_encoded(owner,1,"encoded-test",None,vec![],vec![],true,None,None,vec![],ops,Some(&encode),prepare);
    scheduler.submit_producer_work_admitted(owner,1,"encoded-test",None,vec![],vec![],true,None,None,vec![],vec![(1,(0,&declaration)),(2,(1,&declaration))],&make).unwrap();
    assert_eq!(builds.load(Ordering::SeqCst),1);
    let before={let state=scheduler.shared.state.lock();state.jobs.keys().copied().collect::<BTreeSet<_>>()};
    submit(vec![(1,(0,&declaration)),(2,(1,&declaration))],&make).unwrap();
    assert_eq!(builds.load(Ordering::SeqCst),1,"encoded replay must not rebuild default-admitted jobs");
    assert!(submit(vec![(1,(0,&declaration)),(3,(1,&declaration))],&make).is_err());
    assert!(submit(vec![(3,(0,&declaration)),(3,(1,&declaration))],&make).is_err());
    let changed=json!({"changed":true});let changed_encoding=PreparationEncoding::new(&changed).unwrap();let changed_encode=|p:&(u8,&Value),out:&mut Vec<u8>|changed_encoding.append_tagged(p.0,out);
    assert!(scheduler.submit_producer_work_encoded(owner,1,"encoded-test",None,vec![],vec![],true,None,None,vec![],vec![(1,(0,&changed)),(2,(1,&changed))],Some(&changed_encode),&make).is_err());
    let large=json!({"large":"x".repeat(3*1024*1024)});let large_encoding=PreparationEncoding::new(&large).unwrap();let large_encode=|p:&(u8,&Value),out:&mut Vec<u8>|large_encoding.append_tagged(p.0,out);
    let error=scheduler.submit_producer_work_encoded(owner,1,"encoded-test",None,vec![],vec![],true,None,None,vec![],vec![(3,(0,&large)),(4,(1,&large)),(5,(2,&large))],Some(&large_encode),&make).unwrap_err();
    assert!(matches!(error,DataFlowError::Invalid(ref s) if s=="request payload bounds"));
    assert_eq!(before,scheduler.shared.state.lock().jobs.keys().copied().collect());
    scheduler.cancel_request(owner,1).unwrap();assert!(scheduler.release_request(owner,1).unwrap());
    let scope2=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);let builds2=std::sync::atomic::AtomicUsize::new(0);
    let make2=|ops:Vec<(u64,(u8,&Value))>| {builds2.fetch_add(1,Ordering::SeqCst);Ok(ops.into_iter().map(|_|Pending {bytes:0,waiting_for:None,after:vec![],frontier:vec![],plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:Arc::new(TestPreparationReceipt {scope:scope2.clone(),shared:scheduler.shared.clone(),after:vec![],calls:Arc::new(std::sync::atomic::AtomicUsize::new(0))})}))}).collect())};
    scheduler.submit_producer_work_encoded(owner,2,"encoded-test",None,vec![],vec![],true,None,None,vec![],vec![(1,(0,&declaration)),(2,(1,&declaration))],Some(&encode),&make2).unwrap();
    let ids2=scheduler.shared.state.lock().jobs.keys().copied().collect::<BTreeSet<_>>();
    scheduler.submit_producer_work_admitted(owner,2,"encoded-test",None,vec![],vec![],true,None,None,vec![],vec![(1,(0,&declaration)),(2,(1,&declaration))],&make2).unwrap();
    assert_eq!(builds2.load(Ordering::SeqCst),1,"default replay must not rebuild encoded-admitted jobs");
    assert_eq!(ids2,scheduler.shared.state.lock().jobs.keys().copied().collect());
    scheduler.cancel_request(owner,2).unwrap();assert!(scheduler.release_request(owner,2).unwrap());

}

#[test]
fn encoded_prepare_tuple_oracle_all_envelopes_and_metadata_keys() {
    for pages in [0,1,1024] {
        let value:Value=serde_json::from_str(&format!(r#"{{"z":"中文\\\"","$serde_json::private::RawValue":"ordinary","big":123456789012345678901234567890,"fraction":1.234567890123456789,"negative":-0.0,"ids":{},"a":null}}"#,serde_json::to_string(&(0..pages).collect::<Vec<_>>()).unwrap())).unwrap();
        assert_eq!(value["$serde_json::private::RawValue"],"ordinary");
        let encoding=PreparationEncoding::new(&value).unwrap();let encode=|p:&(u8,&Value),out:&mut Vec<u8>|encoding.append_tagged(p.0,out);
        for role in 0u8..8 {let plan=(role,&value);for nonempty in [false,true] {
            let serving=if nonempty {json!([[7,{"epoch":1}]])}else{json!([])};let attachments=if nonempty {vec![(1u64,2u64)]}else{vec![]};let context=json!({"declaration":{"domains":[],"metadata":value}});
            let pairs=[(serde_json::to_vec(&("kind",plan)).unwrap(),encoded_payload(&("kind",),&plan,&encode).unwrap()),
                (serde_json::to_vec(&("kind",&serving,plan)).unwrap(),encoded_payload(&("kind",&serving),&plan,&encode).unwrap()),
                (serde_json::to_vec(&("kind",&serving,&attachments,plan)).unwrap(),encoded_payload(&("kind",&serving,&attachments),&plan,&encode).unwrap()),
                (serde_json::to_vec(&("kind",&serving,&attachments,&context,plan)).unwrap(),encoded_payload(&("kind",&serving,&attachments,&context),&plan,&encode).unwrap()),
                (serde_json::to_vec(&("kind",11u64,23u64,plan)).unwrap(),encoded_payload(&("kind",11u64,23u64),&plan,&encode).unwrap())];
            for(a,b)in pairs{assert_eq!(a,b);assert_eq!(blake3::hash(&a),blake3::hash(&b));}
        }}
    }
}

#[test]
#[ignore="exclusive CPU performance window; encoded plan bytes/hash not MM IO"]
fn preparation_encoded_plan_actual_helper_cost() {
    use std::{hint::black_box,sync::Barrier};
    for c in [1,64] {for entries in [1,3,6,8] {for round in 0..=6 {for encoded in if round%2==0 {[false,true]}else{[true,false]} {
        let gate=Arc::new(Barrier::new(c+1));let started=Instant::now();
        let samples=std::thread::scope(|scope| {
            let jobs=(0..c).map(|_|{let gate=gate.clone();scope.spawn(move|| {
                let schema=json!({"source":{"page_ids":(0..1024u64).collect::<Vec<_>>(),"total_len":65536},"metadata":{"$serde_json::private::RawValue":"literal"}});
                let declaration=json!({"sources":[{"ids":(0..1024u64).collect::<Vec<_>>()}],"allocations":[{"schema":schema},{"schema":schema}],"receipt":{"schema":schema}});
                let serving=Vec::<(u64,ServingBorrow)>::new();let attachments=vec![(1u64,2u64)];
                let parity=PreparationEncoding::new(&declaration).unwrap();let parity_encoder=|p:&(u8,&Value),out:&mut Vec<u8>|parity.append_tagged(p.0,out);
                for role in 0..entries {assert_eq!(serde_json::to_vec(&("resource_preparation",&serving,&attachments,(role as u8,&declaration))).unwrap(),encoded_payload(&("resource_preparation",&serving,&attachments),&(role as u8,&declaration),&parity_encoder).unwrap());}drop(parity);
                gate.wait();let wall=Instant::now();let cpu=crate::util::thread_cpu_ns();
                for _ in 0..32 {
                    let encoding=encoded.then(||PreparationEncoding::new(black_box(&declaration)).unwrap());
                    let mut total=0usize;
                    for role in 0..entries {
                        let plan=(role as u8,&declaration);
                        let payload=if let Some(encoding)=&encoding {encoded_payload(&("resource_preparation",&serving,&attachments),&plan,&|p,out|encoding.append_tagged(p.0,out)).unwrap()}
                            else{serde_json::to_vec(&("resource_preparation",&serving,&attachments,plan)).unwrap()};
                        total+=payload.len();black_box(blake3::hash(&payload));
                    }assert!(total<8*1024*1024);drop(encoding);
                }
                (wall.elapsed().as_nanos(),crate::util::thread_cpu_ns().saturating_sub(cpu))
            })}).collect::<Vec<_>>();gate.wait();jobs.into_iter().map(|j|j.join().unwrap()).collect::<Vec<_>>()
        });let batch=started.elapsed().as_nanos();
        for(lane,(wall,cpu))in samples.into_iter().enumerate(){println!("C33 c={c} entries={entries} round={round} arm={} lane={lane} calls=32 wall_ns={wall} cpu_ns={cpu} batch_ns={batch}",if encoded{"encoded"}else{"value"});}
    }}}}
}

#[test]
fn encoded_prepare_tuple_actual_serving_and_context_types() {
    let value=json!({"ids":[1,2],"metadata":{"$serde_json::private::RawValue":"ordinary"}});
    let encoding=PreparationEncoding::new(&value).unwrap();let encode=|p:&(u8,&Value),out:&mut Vec<u8>|encoding.append_tagged(p.0,out);
    let serving=vec![(2u64,ServingBorrow {serving_owner:OwnerToken {epoch:11,id:13},serving_request:17,epoch:19})];
    let attachments=vec![(1u64,2u64)];
    let context=publication_context::PublicationContextAdmission::Create {context:7,declaration:publication_context::PublicationContextDeclaration {
        lanes:vec![publication_context::PublicationLane {lane:0,domains:vec![]}],allocations:vec![publication_context::PublicationAllocation {request:1,operation:2}]}};
    for role in 0u8..8 {
        let old=serde_json::to_vec(&("resource_preparation",&serving,&attachments,&context,(role,&value))).unwrap();
        let new=encoded_payload(&("resource_preparation",&serving,&attachments,&context),&(role,&value),&encode).unwrap();
        assert_eq!(old,new);assert_eq!(blake3::hash(&old),blake3::hash(&new));
    }
}

#[test]
fn native_phase_replacement_preserves_admission_priority_before_execution() {
    use std::future::Future;
    struct Phase {
        scope:Arc<crate::lifecycle::RequestScope>,
        priority:NativeOperationPriority,
        successor:Option<NativeOperationPriority>}
    impl NativeRequestOperation for Phase {
        fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
        fn identity(&self)->Result<Value> {Ok(json!({"phase_test":true}))}
        fn priority(&self)->NativeOperationPriority {self.priority}
        fn prepare_execution(&self)->Result<Option<Arc<dyn NativeRequestOperation>>> {
            Ok(self.successor.map(|priority|Arc::new(Self {
                scope:self.scope.clone(),priority,successor:None}) as Arc<dyn NativeRequestOperation>))
        }
        fn execute(&self)->std::pin::Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {
            Box::pin(async {panic!("phase replacement must requeue before any physical execution")})
        }
    }
    for original in [NativeOperationPriority::Demand,NativeOperationPriority::ResourceAdmission] {
        for successor in [NativeOperationPriority::Demand,NativeOperationPriority::ResourceAdmission] {
            let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
            let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
            let pending=Pending {plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {
                operation:Arc::new(Phase {scope,priority:original,successor:Some(successor)})
            })),bytes:0,waiting_for:None,after:vec![],frontier:vec![]};
            let mut finished=omni_native_runtime::task::block_on(native_operation::run(&scheduler.shared,vec![(1,pending)]));
            assert_eq!(finished.len(),1);
            let (_,pending,event,outcome)=finished.pop().unwrap();
            if original==successor {
                assert!(matches!(event,Event::CapacityUnavailable));
                assert!(outcome.is_none());
                assert_eq!(pending.plan.rank(),original.rank());
            }else {
                assert!(matches!(event,Event::AbortConfirmed));
                assert!(outcome.is_some(),"priority change must fail, not requeue or execute");
                assert_eq!(pending.plan.rank(),original.rank());
            }
        }
    }
}

#[test]
fn verified_release_treats_preload_source_as_best_effort_without_blocking() {
    let scheduler=fixture();let owner=scheduler.open_owner().unwrap();
    let metadata=Arc::new(crate::global_param::metadata::redis::RedisMetadata::new("redis://127.0.0.1:1/","verify-preload",1,Duration::from_millis(5)).unwrap());
    let config=crate::service::remote::RemoteConfig {bind:"127.0.0.1:1".parse().unwrap(),namespace:"verify-preload".into(),token_env:"unused".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:None,preload_max_metadata_bytes:65536,preload_collection_timeout_ms:300000};
    scheduler.submit_preload_source(owner,1,1,"session-1".into(),PreloadTarget {role:"consumer".into(),endpoint:"127.0.0.1:2".into(),parameters:vec!["kv".into()],revision:"r".into(),placement:Default::default(),direction:Default::default()},metadata,config).unwrap();
    // Push an undelivered preload notice; best-effort preload must NEVER fail or block verified release.
    {
        let state = scheduler.shared.state.lock();
        let job_id = operation_job(&state, owner, 1, 1).unwrap();
        let mailbox = state.jobs[&job_id].preload.clone().unwrap();
        mailbox.push(preload_source::Notice::Prefix(Arc::new(vec![
            PageIdentity {
                parameter: "kv".into(),
                revision: "r".into(),
                schema: "s".into(),
                component: "kv".into(),
                page_id: 1},
        ])));
    }
    assert!(scheduler.verify_request_global_integrity(owner, 1).is_ok());
    let released = omni_native_runtime::task::block_on(
        scheduler.release_request_verified_async(owner, 1, None, true, Duration::from_millis(50))
    ).unwrap();
    assert!(!released, "preload source enters normal cancellation drain without blocking caller");
    assert!(scheduler.request_release_status(owner, 1).is_ok());
}
