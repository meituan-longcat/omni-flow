use super::*;
use crate::global_param::local_transport::LocalTransport;
fn fixture()->(PhysicalTransfers,OwnerToken) {
    let scheduler=PhysicalTransfers::new(1,Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default()))),
        TransferLimits {workers:1,capacity:16,reserved_demand:1,max_records:16,max_active_bytes:64,aging_ms:100}).unwrap();
    let owner=scheduler.open_owner().unwrap();scheduler.request_scopes(&[(owner,1)]).unwrap();
    (scheduler,owner)
}
#[test]
fn ephemeral_stage_drop_is_no_admission_and_commit_uses_original_scope() {
    let (scheduler,owner)=fixture();
    let mut state=scheduler.shared.state.lock();
    let rows=vec![(2,"activation".into())];
    let stage=scheduler.stage_ephemeral_child_batch(&state,owner,1,1,&rows).unwrap().unwrap();
    assert_eq!(stage.scopes().count(),1);
    assert!(!state.owners[&owner.id].requests.contains_key(&2));
    drop(stage);
    assert!(state.owners[&owner.id].requests[&1].child_batches.is_empty());
    let stage=scheduler.stage_ephemeral_child_batch(&state,owner,1,1,&rows).unwrap().unwrap();
    let scope=stage.scopes().next().unwrap().1.clone();
    stage.commit(&mut state);
    assert!(Arc::ptr_eq(&scope,state.owners[&owner.id].requests[&2].scope.as_ref().unwrap()));
    assert!(scheduler.stage_ephemeral_child_batch(&state,owner,1,1,&rows).unwrap().is_none());
    assert!(scheduler.stage_ephemeral_child_batch(&state,owner,1,1,&[(3,"changed".into())]).is_err());
}
#[test]
fn ephemeral_long_session_reclaims_rosters_but_never_reopens_retired_batch() {
    let (scheduler,owner)=fixture();
    for batch in 1..=128u64 {
        let child=batch+1;let rows=vec![(child,format!("activation-{batch}"))];
        scheduler.begin_ephemeral_child_batch(owner,1,batch,&rows).unwrap();
        assert_eq!(scheduler.request_family(owner,1).unwrap(),vec![child,1]);
        assert!(scheduler.release_request(owner,child).unwrap());
        assert!(scheduler.request_retired(owner,child));
        let state=scheduler.shared.state.lock();let parent=&state.owners[&owner.id].requests[&1];
        assert!(parent.children.is_empty());assert!(parent.child_batches.is_empty());
        assert_eq!(parent.ephemeral_child_high,Some(batch));drop(state);
        assert!(matches!(scheduler.begin_ephemeral_child_batch(owner,1,batch,&rows),Err(DataFlowError::Stale(_))));
    }
    assert!(scheduler.begin_request_child_batch(owner,1,1000,&[(200,"legacy".into())]).is_err());
}
#[test]
fn ephemeral_partial_retirement_keeps_replay_until_last_physical_reap() {
    let (scheduler,owner)=fixture();let rows=vec![(2,"a".into()),(3,"b".into())];
    scheduler.begin_ephemeral_child_batch(owner,1,10,&rows).unwrap();
    // Merely requesting cancellation does not remove original family entries.
    scheduler.cancel_request(owner,2).unwrap();
    assert_eq!(scheduler.request_family(owner,1).unwrap(),vec![2,3,1]);
    scheduler.release_request(owner,2).unwrap();
    scheduler.begin_ephemeral_child_batch(owner,1,10,&rows).unwrap();
    assert!(scheduler.request_retired(owner,2));
    assert_eq!(scheduler.request_family(owner,1).unwrap(),vec![3,1]);
    scheduler.release_request(owner,3).unwrap();
    assert!(matches!(scheduler.begin_ephemeral_child_batch(owner,1,10,&rows),Err(DataFlowError::Stale(_))));
}
#[test]
fn ephemeral_contract_does_not_change_legacy_replay_or_allow_nested_family() {
    let (scheduler,owner)=fixture();let rows=vec![(2,"legacy".into())];
    scheduler.begin_request_child_batch(owner,1,1,&rows).unwrap();
    scheduler.release_request(owner,2).unwrap();
    scheduler.begin_request_child_batch(owner,1,1,&rows).unwrap();
    assert!(scheduler.begin_ephemeral_child_batch(owner,1,2,&[(3,"mixed".into())]).is_err());
    let (scheduler,owner)=fixture();
    scheduler.begin_ephemeral_child_batch(owner,1,1,&rows).unwrap();
    assert!(scheduler.begin_ephemeral_child_batch(owner,2,2,&[(3,"nested".into())]).is_err());
    assert!(scheduler.begin_ephemeral_child_batch(owner,1,2,&[(2,"used".into()),(3,"new".into())]).is_err());
    assert!(!scheduler.shared.state.lock().owners[&owner.id].requests.contains_key(&3));
}
