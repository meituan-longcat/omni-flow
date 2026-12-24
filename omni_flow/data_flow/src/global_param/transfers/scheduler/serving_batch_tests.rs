use super::*;
use crate::{global_param::local_transport::LocalTransport,lifecycle::AdmissionFence};

fn fixture()->(PhysicalTransfers,OwnerToken,ServingBorrow) {
    let scheduler=PhysicalTransfers::new(1,Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default()))),
        TransferLimits {workers:1,capacity:16,reserved_demand:1,max_records:64,max_active_bytes:64,aging_ms:100}).unwrap();
    let owner=scheduler.open_owner().unwrap();
    scheduler.register_serving(owner,1,ServingDeclaration {revision:"revision".into(),participants:vec![0],bundle:vec!["engine".into()]}).unwrap();
    scheduler.request_scopes(&[(owner,2)]).unwrap();
    (scheduler,owner,ServingBorrow {serving_owner:owner,serving_request:1,epoch:1})
}
#[test]
fn batch_validation_never_partially_installs_borrows() {
    let (scheduler,owner,borrow)=fixture();let state=scheduler.shared.state.lock();
    let stale=ServingBorrow {epoch:2,..borrow};
    for bindings in [vec![(1,borrow),(2,stale)],vec![(1,borrow),(1,borrow)],vec![(0,borrow)],
        vec![(1,ServingBorrow {serving_request:2,..borrow})],
        vec![(1,ServingBorrow {serving_owner:OwnerToken {epoch:2,..owner},..borrow})]] {
        assert!(scheduler.validate_serving_admissions_locked(&state,owner,2,&bindings).is_err());
        assert!(state.owners[&owner.id].requests[&2].serving_borrows.is_empty());
        assert!(state.owners[&owner.id].requests[&2].abandoned_serving.is_empty());
    }
}
#[test]
fn batch_drain_blocks_new_admission_but_preserves_exact_existing_borrow() {
    let (scheduler,owner,borrow)=fixture();
    {let mut state=scheduler.shared.state.lock();
        scheduler.validate_serving_admissions_locked(&state,owner,2,&[(10,borrow)]).unwrap();
        PhysicalTransfers::commit_serving_admissions_locked(&mut state,owner,2,&[(10,borrow)]);
    }
    scheduler.begin_serving_drain(owner,1,1,100).unwrap();
    let state=scheduler.shared.state.lock();
    scheduler.validate_serving_admissions_locked(&state,owner,2,&[(10,borrow)]).unwrap();
    assert!(scheduler.validate_serving_admissions_locked(&state,owner,2,&[(10,borrow),(11,borrow)]).is_err());
    assert_eq!(state.owners[&owner.id].requests[&2].serving_borrows.len(),1);
    assert!(scheduler.validate_serving_admissions_locked(&state,owner,2,&[(10,ServingBorrow {epoch:2,..borrow})]).is_err());
}
#[test]
fn batch_rejects_closed_worker_and_abandoned_or_retired_ids() {
    let (scheduler,owner,borrow)=fixture();let worker=scheduler.open_owner().unwrap();
    scheduler.bind_serving_participants(owner,1,vec![ServingParticipant {participant:0,owner:worker}]).unwrap();
    // An existing borrow may replay after worker EOF, but new admissions must
    // reject while the worker's original owner record still awaits real drain.
    scheduler.admit_serving_operation(owner,2,9,borrow).unwrap();
    scheduler.shared.state.lock().owners[&worker.id].closed.store(true,Ordering::Release);
    assert!(scheduler.admit_serving_operation(owner,2,10,borrow).is_err());
    scheduler.admit_serving_operation(owner,2,9,borrow).unwrap();
    let mut state=scheduler.shared.state.lock();
    scheduler.validate_serving_admissions_locked(&state,owner,2,&[(9,borrow)]).unwrap();
    assert!(scheduler.validate_serving_admissions_locked(&state,owner,2,&[(10,borrow)]).is_err());
    state.owners[&worker.id].closed.store(false,Ordering::Release);
    state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&2).unwrap().abandoned_serving.insert(10,borrow);
    assert!(scheduler.validate_serving_admissions_locked(&state,owner,2,&[(10,borrow)]).is_err());
    state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&2).unwrap().retired_operation=Some(20);
    assert!(scheduler.validate_serving_admissions_locked(&state,owner,2,&[(20,borrow)]).is_err());
    assert_eq!(state.owners[&owner.id].requests[&2].serving_borrows.keys().copied().collect::<Vec<_>>(),vec![9]);
}
#[test]
fn failed_enqueue_leaves_only_monotonic_admission_fence() {
    let (scheduler,owner,borrow)=fixture();
    let scopes=scheduler.request_scopes(&[(owner,1),(owner,2)]).unwrap();
    scopes[0].bind_admission(Arc::new(AdmissionFence::new("deployment".into()))).unwrap();
    {let state=scheduler.shared.state.lock();
        scheduler.validate_serving_admissions_locked(&state,owner,2,&[(10,borrow)]).unwrap();
        // Caller may reject enqueue after validation: omit commit exactly as
        // that error path does. No resource or borrowed operation was installed.
        assert!(state.owners[&owner.id].requests[&2].serving_borrows.is_empty());
        assert!(state.owners[&owner.id].requests[&2].abandoned_serving.is_empty());
    }
    assert_eq!(scopes[1].admission_id(),Some("deployment"));
    assert!(scopes[1].bind_admission(Arc::new(AdmissionFence::new("another".into()))).is_err());
}
#[test]
fn admission_scope_mismatch_does_not_install_batch() {
    let (scheduler,owner,borrow)=fixture();let scopes=scheduler.request_scopes(&[(owner,1),(owner,2)]).unwrap();
    scopes[0].bind_admission(Arc::new(AdmissionFence::new("first".into()))).unwrap();
    scopes[1].bind_admission(Arc::new(AdmissionFence::new("second".into()))).unwrap();
    let state=scheduler.shared.state.lock();
    assert!(scheduler.validate_serving_admissions_locked(&state,owner,2,&[(10,borrow),(11,borrow)]).is_err());
    assert_eq!(scopes[1].admission_id(),Some("second"));
    assert!(state.owners[&owner.id].requests[&2].serving_borrows.is_empty());
}

struct EmptyOperation {scope:Arc<crate::lifecycle::RequestScope>}
impl NativeRequestOperation for EmptyOperation {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"kind":"serving_batch_test"}))}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async {self.scope.check()?;Ok(json!({}))})
    }
}
fn prepare(scope:Arc<crate::lifecycle::RequestScope>,count:usize)->Vec<Pending> {
    (0..count).map(|_|Pending {plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {
        operation:Arc::new(EmptyOperation {scope:scope.clone()})})),bytes:0,waiting_for:None,after:vec![],frontier:vec![]}).collect()
}
#[test]
fn serving_wrapper_commits_complete_batch_and_replays_during_drain() {
    let (scheduler,owner,borrow)=fixture();let scope=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);
    let bindings=vec![(10,borrow),(11,borrow)];let operations=vec![(10,0u8),(11,1u8)];
    scheduler.submit_request_work_serving(owner,2,"test",bindings.clone(),operations.clone(),|_|Ok(prepare(scope,2))).unwrap();
    {let state=scheduler.shared.state.lock();let record=&state.owners[&owner.id].requests[&2];
        assert_eq!(record.operations.len(),2);assert_eq!(record.serving_borrows.len(),2);
    }
    scheduler.begin_serving_drain(owner,1,1,100).unwrap();
    scheduler.submit_request_work_serving(owner,2,"test",bindings.clone(),operations.clone(),|_|panic!("replay must not prepare")).unwrap();
    let changed=vec![(10,ServingBorrow {epoch:2,..borrow}),(11,borrow)];
    assert!(scheduler.submit_request_work_serving(owner,2,"test",changed,operations.clone(),|_|panic!("changed replay must fail first")).is_err());
    // Simulate canonical allocation release removing loans while reports still
    // exist. An exact replay must not recreate those released admissions.
    scheduler.shared.state.lock().owners.get_mut(&owner.id).unwrap().requests.get_mut(&2).unwrap().serving_borrows.clear();
    scheduler.submit_request_work_serving(owner,2,"test",bindings,operations,|_|panic!("released replay must not prepare")).unwrap();
    assert!(scheduler.shared.state.lock().owners[&owner.id].requests[&2].serving_borrows.is_empty());
}
#[test]
fn serving_wrapper_failures_and_drain_race_leave_no_partial_batch() {
    let (scheduler,owner,borrow)=fixture();let scope=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);
    assert!(scheduler.submit_request_work_serving(owner,2,"test",vec![(10,borrow)],vec![(10,0u8)],|_|
        Err(DataFlowError::Invalid("prepare failed".into()))).is_err());
    // Capacity rejects the whole batch after successful serving validation.
    let operations=(10..30).map(|id|(id,0u8)).collect();
    assert!(scheduler.submit_request_work_serving(owner,2,"test",vec![(10,borrow)],operations,|_|Ok(prepare(scope.clone(),20))).is_err());
    // Drain wins between first replay validation and final commit lock.
    assert!(scheduler.submit_request_work_serving(owner,2,"test",vec![(10,borrow)],vec![(10,0u8)],|_| {
        scheduler.begin_serving_drain(owner,1,1,100)?;Ok(prepare(scope,1))
    }).is_err());
    let state=scheduler.shared.state.lock();let record=&state.owners[&owner.id].requests[&2];
    assert!(record.operations.is_empty());assert!(record.serving_borrows.is_empty());assert!(record.abandoned_serving.is_empty());
    assert!(state.jobs.is_empty());
}

#[test]
fn existing_future_serving_dependency_never_mints_or_consumes_a_loan() {
    let (scheduler,owner,borrow)=fixture();
    {let state=scheduler.shared.state.lock();
        assert!(scheduler.validate_existing_serving_dependencies_locked(&state,owner,2,&[(10,borrow)]).is_err());
        assert!(state.owners[&owner.id].requests[&2].serving_borrows.is_empty());
    }
    scheduler.admit_serving_operation(owner,2,10,borrow).unwrap();
    scheduler.begin_serving_drain(owner,1,1,100).unwrap();
    {let state=scheduler.shared.state.lock();
        scheduler.validate_existing_serving_dependencies_locked(&state,owner,2,&[(10,borrow)]).unwrap();
        assert!(scheduler.validate_existing_serving_dependencies_locked(&state,owner,2,&[(10,borrow),(11,borrow)]).is_err());
        assert!(scheduler.validate_existing_serving_dependencies_locked(&state,owner,2,&[(10,borrow),(10,borrow)]).is_err());
        assert!(scheduler.validate_existing_serving_dependencies_locked(&state,owner,2,&[(10,ServingBorrow{epoch:2,..borrow})]).is_err());
        assert_eq!(state.owners[&owner.id].requests[&2].serving_borrows.len(),1);
    }
    scheduler.abort_unsubmitted_serving_operation(owner,2,10,borrow).unwrap();
    let state=scheduler.shared.state.lock();
    assert!(scheduler.validate_existing_serving_dependencies_locked(&state,owner,2,&[(10,borrow)]).is_err());
    assert!(state.owners[&owner.id].requests[&2].serving_borrows.is_empty());
}

struct ExistingServingOperation {scope:Arc<crate::lifecycle::RequestScope>,binding:(u64,ServingBorrow)}
impl NativeRequestOperation for ExistingServingOperation {
    fn scope(&self)->&Arc<crate::lifecycle::RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"existing_serving":self.binding}))}
    fn existing_serving_dependencies(&self)->Vec<(u64,ServingBorrow)> {vec![self.binding]}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async {self.scope.check()?;Ok(json!({}))})
    }
}
#[test]
fn existing_serving_dependency_rechecks_race_but_exact_replay_needs_no_live_loan() {
    let (scheduler,owner,borrow)=fixture();
    let scope=scheduler.request_scopes(&[(owner,2)]).unwrap().remove(0);
    scheduler.admit_serving_operation(owner,2,10,borrow).unwrap();
    let prepare_existing=||vec![Pending {
        plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {
            operation:Arc::new(ExistingServingOperation{scope:scope.clone(),binding:(10,borrow)})})),
        bytes:0,waiting_for:None,after:vec![],frontier:vec![],
    }];
    let identity=json!({"existing_serving":(10u64,borrow)});
    scheduler.submit_request_work(owner,2,"existing_serving_test",vec![(20,identity.clone())],|_|Ok(prepare_existing())).unwrap();
    scheduler.abort_unsubmitted_serving_operation(owner,2,10,borrow).unwrap();
    scheduler.submit_request_work(owner,2,"existing_serving_test",vec![(20,identity.clone())],|_|panic!("exact replay must precede loan validation")).unwrap();
    assert!(scheduler.submit_request_work(owner,2,"existing_serving_test",vec![(21,identity)],|_|Ok(prepare_existing())).is_err());
    let state=scheduler.shared.state.lock();
    assert!(!state.owners[&owner.id].requests[&2].operations.contains_key(&21));
    assert!(state.owners[&owner.id].requests[&2].serving_borrows.is_empty());
}
