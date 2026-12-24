//! A single real session snapshot survives model callbacks, queueing and COW.
use super::*;
use super::{groups::group,scheduled::{wait,status}};
use crate::global_param::{sessions::{SessionStore,SessionLimits,SessionToken,SessionResources,StreamUpdate,StreamQuery,PageRef},
    session_allocation::SessionAllocation,transfers::TransferStatus};

fn sessions(f:&Fixture)->(SessionStore,SessionToken) {
    let sessions=SessionStore::new(1,SessionLimits {max_sessions:8,max_streams:2,max_pages_per_session:8,
        max_retained_pages:32,max_publication_pages:32,max_retained_bytes:16*1024*1024},f.store.clone()).unwrap();
    let token=sessions.open().unwrap();
    sessions.commit(token,0,vec![
        StreamUpdate {stream:"history".into(),start:0,pages:vec![PageRef {page:page(2),replica:f.source.clone()}]},
        StreamUpdate {stream:"kv".into(),start:0,pages:vec![PageRef {page:page(1),replica:f.source.clone()}]},
    ]).unwrap();(sessions,token)
}
fn snapshot(f:&Fixture,s:&SessionStore,t:SessionToken)->Arc<SessionResources> {
    s.resolve(f.scope.clone(),t,vec![StreamQuery {stream:"history".into(),page_ids:vec![2]},
        StreamQuery {stream:"kv".into(),page_ids:vec![1]}]).unwrap()
}
fn submit(f:&Fixture,allocation:SessionAllocation) {
    f.scheduler.submit_session_allocation(allocation,f.refs.clone()).unwrap();
}

#[test]
fn pinned_version_survives_callbacks_mutation_queue_and_cow_without_rematching() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);let snapshot=snapshot(&f,&s,t);
    let identity=snapshot.identity().unwrap().clone();let weak=Arc::downgrade(&snapshot);
    let calls=AtomicUsize::new(0);
    let selected=SessionAllocation::select(snapshot,1,|snapshot| {
        calls.fetch_add(1,Ordering::AcqRel);
        assert_eq!(snapshot.identity().unwrap().version,1);
        assert_eq!(snapshot.read("history",0).unwrap(),vec![2;8]);
        s.commit(t,1,vec![StreamUpdate {stream:"history".into(),start:0,pages:vec![]},
            StreamUpdate {stream:"kv".into(),start:0,pages:vec![]}]).unwrap();
        Ok(group(&f))
    },|snapshot,_| {
        calls.fetch_add(1,Ordering::AcqRel);
        assert_eq!(snapshot.identity().unwrap(),&identity);
        assert_eq!(snapshot.page_ids("kv").unwrap(),vec![1]);
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);
        assert_eq!(f.refs.private_reserved_pages(),0);
        s.close(t,2).unwrap();Ok(())
    }).unwrap();
    f.backend.block.store(true,Ordering::Release);let replay=selected.clone();
    assert!(std::ptr::eq(selected.plan().unwrap(),replay.plan().unwrap()),"handoff shares the immutable plan");
    assert_eq!(serde_json::to_vec(&selected.submission).unwrap(),
        serde_json::to_vec(&(selected.plan().unwrap(),Some(selected.resources().unwrap().replay_identity()))).unwrap(),
        "shared ownership preserves the exact replay description");
    submit(&f,selected);
    f.entered.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1,"snapshot pin reused by prefix and COW");
    assert_eq!(f.store.snapshot(&page(2)).unwrap()[0].readers,1);
    assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
    f.resume.send(()).unwrap();wait(||matches!(status(&f,1),TransferStatus::PreparedGroup {..}));
    let prepared=f.refs.borrow_allocation_group(&f.scope,1).unwrap();
    assert_eq!(prepared.branches().unwrap()[1].1.read_leases().unwrap()[0].read().unwrap(),vec![1;8]);
    submit(&f,replay);assert_eq!(calls.load(Ordering::Acquire),2);
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);assert_eq!(f.backend.copy.load(Ordering::Acquire),1);
    let branch=prepared.branches().unwrap()[1].1.clone();drop(prepared);f.cancel();
    assert!(weak.upgrade().is_none(),"completed allocation does not retain match metadata");
    assert_eq!(s.retained_pages(),0);
    assert!(omni_native_runtime::task::block_on(f.store.evict(&page(1),&f.source)).is_err(),"actual allocation reader still pins its source");
    assert_eq!(f.store.snapshot(&page(2)).unwrap()[0].readers,0,"unrelated history is no longer pinned");
    drop(branch);wait(||weak.upgrade().is_none());assert_eq!(s.retained_pages(),0);f.release();f.assert_free();
}) }

#[test]
fn cancelled_or_failed_model_callbacks_cannot_submit_or_leak_snapshot() {
    for stage in ["select_cancel","admit_cancel","admit_owner","select_error","admit_error","panic"] {
        let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);let snapshot=snapshot(&f,&s,t);
        let weak=Arc::downgrade(&snapshot);s.close(t,1).unwrap();let admitted=AtomicUsize::new(0);
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||SessionAllocation::select(snapshot,1,|_| {
            if stage=="select_cancel" {f.cancel();}
            if stage=="select_error" {return Err(DataFlowError::Invalid("model policy failure".into()));}
            if stage=="panic" {panic!("model policy unwound");}
            Ok(group(&f))
        },|_,_| {
            admitted.fetch_add(1,Ordering::AcqRel);
            if stage=="admit_cancel" {f.cancel();}
            if stage=="admit_owner" {f.scheduler.close_owner(f.owner).unwrap();}
            if stage=="admit_error" {return Err(DataFlowError::Exhausted("model admission failure".into()));}
            Ok(())
        })));
        assert!(result.is_err() || result.unwrap().is_err());
        if stage.starts_with("select_") || stage=="panic" {assert_eq!(admitted.load(Ordering::Acquire),0);}
        assert!(weak.upgrade().is_none());assert_eq!(s.retained_pages(),0);assert!(!s.active());
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);f.assert_free();
    }
}

#[test]
fn callback_holds_no_worker_or_request_lock_and_cancel_only_reclaims_after_callback_returns() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);let snapshot=snapshot(&f,&s,t);
    let weak=Arc::downgrade(&snapshot);s.close(t,1).unwrap();
    let (entered,blocked)=bounded(1);let (resume,gate)=bounded(1);
    std::thread::scope(|threads| {
        let call=threads.spawn(||SessionAllocation::select(snapshot,1,|_|Ok(group(&f)),|_,_| {
            entered.send(()).unwrap();gate.recv_timeout(Duration::from_secs(3)).unwrap();Ok(())
        }));
        blocked.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);f.cancel();
        assert!(weak.upgrade().is_some());assert!(omni_native_runtime::task::block_on(f.store.evict(&page(1),&f.source)).is_err());
        super::scheduled::submit(&f,2,AllocationPlan {target:f.target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()});
        wait(||matches!(status(&f,2),TransferStatus::Prepared {..}));
        resume.send(()).unwrap();assert!(call.join().unwrap().is_err());
    });
    assert!(weak.upgrade().is_none());assert_eq!(s.retained_pages(),0);
    f.scheduler.release_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();f.release();f.assert_free();
}) }

#[test]
fn capacity_retries_keep_the_same_snapshot_but_never_rerun_callbacks() {
    let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);let snapshot=snapshot(&f,&s,t);
    let weak=Arc::downgrade(&snapshot);s.close(t,1).unwrap();
    let held=f.backend.local.allocate_replicas(&f.source.location,8,1).unwrap();let calls=AtomicUsize::new(0);
    submit(&f,SessionAllocation::select(snapshot,1,|_|Ok(group(&f)),|_,_| {calls.fetch_add(1,Ordering::AcqRel);Ok(())}).unwrap());
    wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
    assert!(weak.upgrade().is_some());assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.refs.held_references(),0);
    assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1,"only the fixed snapshot, no attempt-local pin");
    for _ in 0..100 {assert!(matches!(status(&f,1),TransferStatus::WaitingCapacity));}
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);
    f.backend.local.free_replicas(&held).unwrap();wait(||matches!(status(&f,1),TransferStatus::PreparedGroup {..}));
    assert_eq!(calls.load(Ordering::Acquire),1);assert_eq!(f.backend.alloc.load(Ordering::Acquire),2);
    assert_eq!(f.refs.borrow_allocation_group(&f.scope,1).unwrap().branches().unwrap()[1].1.read_leases().unwrap()[0].read().unwrap(),vec![1;8]);
    assert!(weak.upgrade().is_none(),"capacity retry drops matching metadata after preparation");
    f.release();
    // The snapshot was already gone above. Scheduler completion drops retired
    // plans outside its state lock, so snapshot absence does not fence the last
    // session-page holder. Wait for actual reclamation before checking pools.
    wait(||weak.upgrade().is_none() && s.retained_pages()==0);f.assert_free();
}

#[test]
fn session_holder_can_finish_behind_a_capacity_blocked_newcomer() {
    for source_file in [false,true] {
    let f=Fixture::new(source_file,true,16);let (s,t)=sessions(&f);
    let pinned=snapshot(&f,&s,t);s.close(t,1).unwrap();
    // Two snapshot pins leave two slots. A new request needs three, while
    // the existing holder only needs one to finish and release its pins.
    super::scheduled::submit(&f,2,AllocationPlan {target:f.source.clone(),page_bytes:8,
        read_pages:vec![].into(),cow_sources:vec![],scratch_pages:3, cow_copy_bytes: Vec::new()});
    wait(||matches!(status(&f,2),TransferStatus::WaitingCapacity));
    submit(&f,SessionAllocation::select(pinned,1,|_|Ok(AllocationPlan {
        target:f.source.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()
    }.into()),|_,_|Ok(())).unwrap());
    wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));
    f.release();
    wait(||matches!(status(&f,2),TransferStatus::Prepared {..}));
    f.scheduler.release_request(f.owner,2).unwrap();
    f.refs.release_request(f.owner,2).unwrap();
    assert_eq!(f.refs.private_reserved_pages(),0);
    assert_eq!(f.refs.private_quarantined_pages(),0);
    for id in [1,2] {assert!(f.store.snapshot(&page(id)).unwrap().iter().all(|r|r.readers==0));}
    }
}

#[test]
fn last_snapshot_reader_release_wakes_reclaim_without_a_physical_free() {
    for source_file in [false,true] { for protected in [false,true] {
        let f=Fixture::new(source_file,true,16);let (s,t)=sessions(&f);
        let pinned=snapshot(&f,&s,t);s.close(t,1).unwrap();
        let protection=protected.then(||[1,2].map(|id|f.store.protect_session_page("held",&page(id)).unwrap()));
        super::scheduled::submit(&f,2,AllocationPlan {target:f.source.clone(),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![],scratch_pages:3, cow_copy_bytes: Vec::new()});
        wait(||matches!(status(&f,2),TransferStatus::WaitingCapacity));
        let attempts=f.backend.alloc.load(Ordering::Acquire);
        // Merely polling a parked allocation cannot drive retries.
        for _ in 0..100 {assert!(matches!(status(&f,2),TransferStatus::WaitingCapacity));}
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),attempts);
        drop(pinned);
        if protected {assert!(matches!(status(&f,2),TransferStatus::WaitingCapacity));}
        drop(protection);
        wait(||matches!(status(&f,2),TransferStatus::Prepared {..}));
        f.scheduler.release_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();
        assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.refs.private_quarantined_pages(),0);
        f.release();
    }}
}

#[test]
fn waiting_snapshot_is_released_on_cancel_release_or_owner_loss() {
    for end in ["cancel","release","owner"] {
        let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);let snapshot=snapshot(&f,&s,t);
        let weak=Arc::downgrade(&snapshot);s.close(t,1).unwrap();
        let held=f.backend.local.allocate_replicas(&f.source.location,8,1).unwrap();
        submit(&f,SessionAllocation::select(snapshot,1,|_|Ok(group(&f)),|_,_|Ok(())).unwrap());
        wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
        match end {"cancel"=>f.cancel(),"release"=>f.release(),_=>f.scheduler.close_owner(f.owner).unwrap()}
        // Weak::upgrade becomes None when the last Arc starts destruction,
        // not after off-lock pin/charge teardown has finished on the worker.
        wait(||weak.upgrade().is_none() && s.retained_pages()==0);assert_eq!(f.backend.copy.load(Ordering::Acquire),0);
        f.backend.local.free_replicas(&held).unwrap();f.assert_free();
    }
}

#[test]
fn sources_outside_snapshot_and_snapshot_self_deadlock_fail_before_admission() {
    let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);
    let partial=s.resolve(f.scope.clone(),t,vec![StreamQuery {stream:"kv".into(),page_ids:vec![1]}]).unwrap();
    let result=SessionAllocation::select(partial,1,|_| {
        let mut p=group(&f);p.branches[0].plan.cow_sources[0].0=page(2);Ok(p)
    },|_,_|panic!("bad source reached admission"));assert!(matches!(result,Err(DataFlowError::Invalid(_))));
    let result=SessionAllocation::select(snapshot(&f,&s,t),1,|_| {
        // A plain group fits: one prefix + three writes = four. The snapshot's
        // history page also stays pinned, making this footprint impossible.
        Ok(AllocationPlan {target:f.source.clone(),page_bytes:8,read_pages:vec![page(1)].into(),cow_sources:vec![],scratch_pages:3, cow_copy_bytes: Vec::new()}.into())
    },|_,_|panic!("impossible snapshot footprint reached admission"));
    assert!(matches!(result,Err(DataFlowError::Exhausted(_))));assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);
    s.close(t,1).unwrap();f.release();f.assert_free();
}

#[test]
fn same_plan_replays_without_snapshot_identity_but_changed_plan_and_foreign_scope_fail() {
    let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);
    submit(&f,SessionAllocation::select(snapshot(&f,&s,t),1,|_|Ok(group(&f)),|_,_|Ok(())).unwrap());
    wait(||matches!(status(&f,1),TransferStatus::PreparedGroup {..}));
    let different=SessionAllocation::select(snapshot(&f,&s,t),1,|_|Ok(group(&f)),|_,_|Ok(())).unwrap();
    f.scheduler.submit_session_allocation(different,f.refs.clone()).unwrap();
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),1,"identical page plan reuses the original allocation");
    let changed=SessionAllocation::select(snapshot(&f,&s,t),1,|_| {
        let mut plan=group(&f);plan.branches[0].plan.scratch_pages=0;Ok(plan)
    },|_,_|Ok(())).unwrap();
    assert!(matches!(f.scheduler.submit_session_allocation(changed,f.refs.clone()),Err(DataFlowError::Invalid(_))));
    let other=PhysicalTransfers::new(1,f.store.clone(),TransferLimits {workers:1,capacity:4,reserved_demand:1,
        max_records:8,max_active_bytes:64,aging_ms:100}).unwrap();
    let owner=other.open_owner().unwrap();assert_eq!(owner,f.owner);
    let foreign=other.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let snapshot=s.resolve(foreign,t,vec![StreamQuery {stream:"kv".into(),page_ids:vec![1]}]).unwrap();
    let selected=SessionAllocation::select(snapshot,2,|_|Ok(group(&f)),|_,_|Ok(())).unwrap();
    assert!(matches!(f.scheduler.submit_session_allocation(selected,f.refs.clone()),Err(DataFlowError::Stale(_))));
    s.close(t,1).unwrap();f.release();f.assert_free();
}

#[test]
fn unknown_copy_retains_only_actual_cow_sources_not_unrelated_session_history() {
    for outcome in [2,3] {
        let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);let snapshot=snapshot(&f,&s,t);
        let weak=Arc::downgrade(&snapshot);s.close(t,1).unwrap();f.backend.outcome.store(outcome,Ordering::Release);
        submit(&f,SessionAllocation::select(snapshot,1,|_|Ok(group(&f)),|_,_|Ok(())).unwrap());
        wait(||matches!(status(&f,1),TransferStatus::Failed {quarantined:true,..}));
        wait(||weak.upgrade().is_none() && s.retained_pages()==0);
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);assert_eq!(f.store.snapshot(&page(2)).unwrap()[0].readers,0);
        assert_eq!(f.refs.private_quarantined_pages(),4);f.cancel();assert!(!f.scheduler.release_request(f.owner,1).unwrap());
    }
}

#[test]
fn pinned_content_pages_feed_existing_boundary_policy_and_slot_assignment() {
    use crate::global_param::allocation_plan::SequenceBoundary;
    let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);
    s.commit(t,1,vec![StreamUpdate {stream:"kv".into(),start:1,
        pages:vec![PageRef {page:page(2),replica:f.source.clone()}]}]).unwrap();
    let snapshot=s.resolve(f.scope.clone(),t,vec![StreamQuery {stream:"kv".into(),page_ids:vec![1,2]}]).unwrap();
    let selected=SessionAllocation::select(snapshot,1,|snapshot| {
        let boundary=SequenceBoundary {total_len:9,kv_hit_len:8,prefix_len:7,kv:true};
        let intent=boundary.contiguous_plan(4,3,&snapshot.page_ids("kv")?)?;
        Ok(AllocationPlan::from_intent(&page(0),f.source.clone(),f.source.clone(),8,&intent)?.into())
    },|_,plan| {
        assert_eq!(plan.branches[0].plan.read_pages,crate::global_param::allocation_plan::ReadPages::from(vec![page(1)]));
        assert_eq!(plan.branches[0].plan.cow_sources,vec![(page(2),f.source.clone())]);
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);Ok(())
    }).unwrap();s.close(t,2).unwrap();submit(&f,selected);
    wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));
    let prepared=f.refs.borrow_allocation(&f.scope,1).unwrap();let assignment=prepared.assignment().unwrap();
    assert_eq!(assignment.read_slots.len(),1);assert!(assignment.cow_slot.is_some());assert_eq!(assignment.private_slots.len(),1);
    assert_eq!(f.backend.read_replica(&prepared.allocations().unwrap()[0]).unwrap(),vec![2;8]);
    drop(prepared);f.release();
    // Prepared is an allocation receipt, not the worker's drop fence. Retired
    // session holders are destroyed outside the scheduler lock; wait for the
    // actual retention counter, as in the capacity-retry test above.
    wait(||s.retained_pages()==0);f.assert_free();
}

#[cfg(feature="native-transfer-tests")]
#[test]
fn native_snapshot_continuation_uses_registered_host_file_group_and_common_cleanup() {
    use crate::{transfer_engine::{NativeEngine,Protocol,transport::MooncakeTransport},
        global_param::allocation_group::{AllocationGroup,AllocationBranch}};
    let library=std::path::PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap());
    let host=std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_|"127.0.0.1".into());
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref() {
        Ok("tcp")=>Protocol::Tcp,Ok("rdma")=>Protocol::Rdma,_=>panic!("explicit native protocol required")};
    let engine=NativeEngine::new(&library,&host,0,protocol).unwrap();
    let transport=Arc::new(MooncakeTransport::new(engine,"local".into(),1,Duration::from_secs(10)).unwrap());
    let source=key("native",false);let file=key("file",true);let dir=tempfile::tempdir().unwrap();
    transport.register_location(source.location.clone(),4,4096).unwrap();
    transport.register_temporary_file_location(file.location.clone(),dir.path(),2,4096,crate::global_param::FileDurability::SyncData).unwrap();
    let store=Arc::new(ReplicaStore::new(transport.clone()));drop(omni_native_runtime::task::block_on(store.initialize(&page(1),&source,&vec![7;4096])).unwrap());
    let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:4,reserved_demand:1,
        max_records:8,max_active_bytes:16384,aging_ms:100}).unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,8,store.clone()).unwrap());let owner=scheduler.open_owner().unwrap();
    scheduler.bind_owner_resources(owner,|closed| {
        refs.bind_owner(owner,closed)?;Ok(Arc::new(OwnerGuard {refs:refs.clone(),owner}))
    }).unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let sessions=SessionStore::new(1,SessionLimits {max_sessions:2,max_streams:2,max_pages_per_session:4,
        max_retained_pages:8,max_publication_pages:8,max_retained_bytes:16*1024*1024},store.clone()).unwrap();let token=sessions.open().unwrap();
    sessions.commit(token,0,vec![StreamUpdate {stream:"kv".into(),start:0,
        pages:vec![PageRef {page:page(1),replica:source.clone()}]}]).unwrap();
    let snapshot=sessions.resolve(scope.clone(),token,vec![StreamQuery {stream:"kv".into(),page_ids:vec![1]}]).unwrap();
    let allocation=SessionAllocation::select(snapshot,1,|s| {
        let source_page=s.reference("kv",0)?;
        Ok(AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:[source.clone(),file.clone()].into_iter().enumerate().map(|(i,target)|
            AllocationBranch {branch:i as u64+10,plan:AllocationPlan {target,page_bytes:4096,
                read_pages:(if i==0 {vec![source_page.page.clone()]} else {vec![]}).into(),
                cow_sources:vec![(source_page.page.clone(),source_page.replica.clone())],scratch_pages:1, cow_copy_bytes: Vec::new()}}).collect()})
    },|snapshot,_| {assert_eq!(snapshot.read("kv",0)?,vec![7;4096]);assert_eq!(refs.private_reserved_pages(),0);Ok(())}).unwrap();
    sessions.close(token,1).unwrap();
    scheduler.submit_session_allocation(allocation,refs.clone()).unwrap();
    wait(||matches!(scheduler.poll_request(owner,1).unwrap()[0].status,TransferStatus::PreparedGroup {..}));
    let prepared=refs.borrow_allocation_group(&scope,1).unwrap();
    assert_eq!(prepared.branches().unwrap()[0].1.read_leases().unwrap()[0].read().unwrap(),vec![7;4096]);
    for (_,branch) in prepared.branches().unwrap() {
        assert_eq!(transport.read_replica(&branch.allocations().unwrap()[0]).unwrap(),vec![7;4096]);
    }
    scheduler.release_request(owner,1).unwrap();refs.release_request(owner,1).unwrap();
    assert_eq!(refs.private_reserved_pages(),4);drop(prepared);
    assert_eq!(refs.private_reserved_pages(),0);assert_eq!(refs.held_references(),0);assert_eq!(sessions.retained_pages(),0);
    let fresh=transport.allocate_group(&[(source.location.clone(),4096,3),(file.location,4096,2)]).unwrap();
    transport.free_group(&fresh.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    // Registered local Host shortcut/File bytes, not remote/GPU model execution.
}

#[test]
fn session_page_holders_survive_metadata_rebuild_without_duplicate_references() {
    let f=Fixture::new(false,true,16);let (s,initial)=sessions(&f);s.close(initial,1).unwrap();
    let commit=|token|s.commit(token,0,vec![StreamUpdate {stream:"data".into(),start:0,
        pages:vec![PageRef {page:page(1),replica:f.source.clone()}]}]).unwrap();
    let view=|token|s.resolve(f.scope.clone(),token,vec![StreamQuery {stream:"data".into(),page_ids:vec![1]}]).unwrap();
    let first=s.open_with_retention_key("parameter-a/session").unwrap();commit(first);let upstream=view(first);
    s.close(first,1).unwrap();
    let second=s.open_with_retention_key("parameter-a/session").unwrap();commit(second);let downstream=view(second);
    assert_ne!(first,second);
    assert_eq!(s.retained_sessions(),1);assert_eq!(s.retained_pages(),1);
    assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
    let other=s.open_with_retention_key("parameter-b/session").unwrap();commit(other);
    assert_eq!(s.retained_sessions(),2,"parameter namespaces remain isolated");assert_eq!(s.retained_pages(),2);
    s.close(other,1).unwrap();s.close(second,1).unwrap();drop(upstream);
    assert_eq!(s.retained_pages(),1,"downstream still owns the underlying page");
    assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
    drop(downstream);assert_eq!(s.retained_pages(),0);assert_eq!(s.retained_sessions(),0);
    assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,0);
}

#[test]
#[ignore="explicit shared allocation validation benchmark"]
fn immutable_selection_validation_local_cost() {
    use crate::global_param::allocation_group::{AllocationGroup,AllocationBranch};
    for (branches,width) in [(8usize,32usize),(64,128)] {
        let n=branches*width;
        let f=Fixture::with_capacity(false,false,n*4,n+branches+4);
        omni_native_runtime::task::block_on(async {
            for id in 3..=n as u64 {drop(f.store.initialize(&page(id),&f.source,&[id as u8;8]).await.unwrap());}
        });
        let store=SessionStore::new(1,SessionLimits {max_sessions:2,max_streams:2,max_pages_per_session:n+1,
            max_retained_pages:n*3,max_publication_pages:n*3,max_retained_bytes:n*32},f.store.clone()).unwrap();
        let token=store.open().unwrap();
        store.commit(token,0,vec![StreamUpdate {stream:"data".into(),start:0,
            pages:(1..=n as u64).map(|id|PageRef {page:page(id),replica:f.source.clone()}).collect()}]).unwrap();
        let resources=store.resolve(f.scope.clone(),token,vec![StreamQuery {stream:"data".into(),page_ids:(1..=n as u64).collect()}]).unwrap();
        for round in 0..6 {
            for reference in if round%2==0 {[true,false]} else {[false,true]} {
                let began=std::time::Instant::now();
                for iteration in 0..20 {
                    // Every selection changes order and coverage. Proof reuse is
                    // confined to that one immutable native submission only.
                    let plan=AllocationGroup {persistent_workspace:false,aligned:false,reuse:None,
                        branches:(0..branches).map(|branch|AllocationBranch {branch:branch as u64,
                            plan:AllocationPlan {target:f.source.clone(),page_bytes:8,
                                read_pages:(0..width-iteration%3).map(|i|page((branch*width+(i+iteration)%width+1) as u64)).collect(),
                                cow_sources:vec![],scratch_pages:1,cow_copy_bytes:Vec::new()}}).collect()};
                    let selected=SessionAllocation::select(resources.clone(),iteration as u64+1,|_|Ok(plan),|_,_|Ok(())).unwrap();
                    if reference {
                        resources.validate_plan(selected.plan().unwrap()).unwrap();
                        for branch in &selected.plan().unwrap().branches {
                            for page in branch.plan.read_pages.as_slice() {
                                assert_eq!(resources.source(&(page.clone(),branch.plan.target.clone())).unwrap().allocation().bytes,8);
                            }
                        }
                        resources.validate_plan(selected.plan().unwrap()).unwrap();
                    } else {
                        // Original canonical scope/store checks remain at both
                        // scheduler admission and physical allocation.
                        selected.submission.check_resources(&f.scope,&f.store).unwrap();
                        selected.submission.check_resources(&f.scope,&f.store).unwrap();
                    }
                    std::hint::black_box(selected);
                }
                eprintln!("allocation_validation_bench branches={branches} width={width} round={round} reference={reference} total_ms={:.6}",began.elapsed().as_secs_f64()*1000.);
            }
        }
        drop(resources);store.close(token,1).unwrap();f.release();
        assert_eq!(store.retained_pages(),0);assert_eq!(f.refs.private_reserved_pages(),0);
    }
}

#[test]
fn validated_selection_rechecks_changed_pool_capacity_before_submit_and_execute() {
    for execution in [false,true] {
        let f=Fixture::new(false,true,16);let (s,t)=sessions(&f);let resources=snapshot(&f,&s,t);
        let selected=SessionAllocation::select(resources.clone(),1,|_|Ok(group(&f)),|_,_|Ok(())).unwrap();
        let events=f.store.capacity_events().unwrap();
        // The plan alone fits three source slots, but the original snapshot
        // also pins page 2. Cached structural validation cannot waive this.
        events.reserved_prefix(&f.source.location,3);
        selected.plan().unwrap().check_footprint(&events).unwrap();
        assert!(matches!(selected.submission.check_footprint(&events),Err(DataFlowError::Exhausted(_))));
        if execution {
            assert!(matches!(omni_native_runtime::task::block_on(f.refs.prepare_allocation_group_from_resources(&f.scope,1,selected.submission.clone())),Err(DataFlowError::Exhausted(_))));
        } else {
            assert!(matches!(f.scheduler.submit_session_allocation(selected.clone(),f.refs.clone()),Err(DataFlowError::Exhausted(_))));
        }
        assert_eq!(f.refs.private_reserved_pages(),0);
        events.reserved_prefix(&f.source.location,4);
        assert!(selected.submission.check_resources(&f.scope,&f.store).is_ok());
        f.cancel();
        assert!(matches!(selected.submission.check_resources(&f.scope,&f.store),Err(DataFlowError::Cancelled)));
        drop(selected);drop(resources);s.close(t,1).unwrap();f.release();f.assert_free();
    }
}

#[test]
#[ignore="explicit immutable allocation handoff and footprint benchmark"]
fn immutable_allocation_handoff_local_cost() {
    use crate::global_param::allocation_group::{AllocationGroup,AllocationBranch};
    for (branches,width) in [(2usize,128usize),(8,256),(27,960)] {
        let n=branches*width;
        let f=Fixture::with_capacity(false,false,n*2,n+branches+4);
        omni_native_runtime::task::block_on(async {
            for id in 3..=n as u64 {drop(f.store.initialize(&page(id),&f.source,&[id as u8;8]).await.unwrap());}
        });
        let store=SessionStore::new(1,SessionLimits {max_sessions:2,max_streams:2,max_pages_per_session:n+1,
            max_retained_pages:n*3,max_publication_pages:n*3,max_retained_bytes:n*32},f.store.clone()).unwrap();
        let token=store.open().unwrap();
        store.commit(token,0,vec![StreamUpdate {stream:"data".into(),start:0,
            pages:(1..=n as u64).map(|id|PageRef {page:page(id),replica:f.source.clone()}).collect()}]).unwrap();
        let resources=store.resolve(f.scope.clone(),token,vec![StreamQuery {stream:"data".into(),page_ids:(1..=n as u64).collect()}]).unwrap();
        let plan=AllocationGroup {persistent_workspace:false,aligned:false,reuse:None,
            branches:(0..branches).map(|branch|AllocationBranch {branch:branch as u64,
                plan:AllocationPlan {target:f.source.clone(),page_bytes:8,
                    read_pages:(0..width).map(|i|page((branch*width+i+1) as u64)).collect(),
                    cow_sources:vec![],scratch_pages:1,cow_copy_bytes:Vec::new()}}).collect()};
        let selected=SessionAllocation::select(resources.clone(),1,|_|Ok(plan),|_,_|Ok(())).unwrap();
        let events=f.store.capacity_events().unwrap();
        for round in 0..6 {
            for reference in if round%2==0 {[true,false]} else {[false,true]} {
                let began=std::time::Instant::now();
                for _ in 0..16 {
                    if reference {
                        // Previous worker-to-IO handoff deep-copied the plan;
                        // both admission and IO
                        // preparation independently rebuilt the page sets.
                        let plan=selected.plan().unwrap().clone();
                        plan.check_footprint(&events).unwrap();
                        plan.check_footprint(&events).unwrap();
                        std::hint::black_box(plan);
                    } else {
                        selected.submission.check_footprint(&events).unwrap();
                        let submission=selected.submission.clone();
                        submission.check_resources(&f.scope,&f.store).unwrap();
                        std::hint::black_box(submission);
                    }
                }
                eprintln!("allocation_handoff_bench branches={branches} width={width} round={round} reference={reference} mean_ms={:.6}",began.elapsed().as_secs_f64()*1000./16.);
            }
            // Ordinary KV allocations bind no SessionResources. Each fresh
            // immutable submission must still compute its initial footprint;
            // preparation can reuse only that submission's derived demand.
            let submissions=(0..16).map(|_|crate::global_param::session_allocation::AllocationSubmission::from(
                selected.plan().unwrap().clone())).collect::<Vec<_>>();
            let began=std::time::Instant::now();
            for submission in submissions {
                submission.check_footprint(&events).unwrap();
                let handoff=submission.clone();
                handoff.check_footprint(&events).unwrap();
                std::hint::black_box(handoff);
            }
            eprintln!("allocation_handoff_raw_bench branches={branches} width={width} round={round} mean_ms={:.6}",began.elapsed().as_secs_f64()*1000./16.);
        }
        drop(selected);drop(resources);store.close(token,1).unwrap();f.release();
        assert_eq!(store.retained_pages(),0);assert_eq!(f.refs.private_reserved_pages(),0);
    }
}

#[test]
fn raw_immutable_footprint_keeps_live_capacity_and_replay_identity() {
    for file in [false,true] {
        let f=Fixture::new(file,!file,16);
        let submission=crate::global_param::session_allocation::AllocationSubmission::from(group(&f));
        let replay=submission.clone();let events=f.store.capacity_events().unwrap();
        let identity=serde_json::to_vec(&submission).unwrap();
        std::thread::scope(|threads| {
            for _ in 0..8 {threads.spawn(||submission.check_footprint(&events).unwrap());}
        });
        assert!(std::ptr::eq(&*submission,&*replay));
        assert!(submission.resources().is_none());
        events.reserved_prefix(&f.source.location,2);
        assert!(matches!(replay.check_footprint(&events),Err(DataFlowError::Exhausted(_))));
        events.reserved_prefix(&f.source.location,3);
        replay.check_footprint(&events).unwrap();
        assert_eq!(serde_json::to_vec(&replay).unwrap(),identity);
        let mut invalid=group(&f);invalid.branches.push(invalid.branches[0].clone());
        let invalid=crate::global_param::session_allocation::AllocationSubmission::from(invalid);
        for _ in 0..2 {assert!(matches!(invalid.check_footprint(&events),Err(DataFlowError::Invalid(_))));}
        f.release();f.assert_free();
    }
}
