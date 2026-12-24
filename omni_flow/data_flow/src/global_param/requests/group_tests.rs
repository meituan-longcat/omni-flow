//! Related-branch admission uses real pools and the same request/reducer paths.
use super::*;
use super::scheduled::{wait,status};
use crate::global_param::{allocation_group::{AllocationBranch,AllocationGroup},transfers::TransferStatus};

pub(super) fn group(f:&Fixture)->AllocationGroup {
    AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:vec![
        AllocationBranch {branch:10,plan:AllocationPlan {target:f.target.clone(),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![(page(1),f.source.clone())],scratch_pages:1, cow_copy_bytes: Vec::new()}},
        AllocationBranch {branch:20,plan:AllocationPlan {target:f.source.clone(),page_bytes:8,
            read_pages:vec![page(1)].into(),cow_sources:vec![(page(1),f.source.clone())],scratch_pages:0, cow_copy_bytes: Vec::new()}},
        AllocationBranch {branch:30,plan:AllocationPlan {target:f.source.clone(),page_bytes:8,
            read_pages:vec![page(1)].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}},
    ]}
}
fn submit_group(f:&Fixture,request:u64,plan:AllocationGroup)->Result<Vec<crate::global_param::transfers::OperationReport>> {
    f.scheduler.submit_allocation_groups(f.owner,request,vec![(1,plan)],f.refs.clone())
}
fn prepared(f:&Fixture,request:u64) {wait(||matches!(status(f,request),TransferStatus::PreparedGroup {..}));}

fn scratch(f:&Fixture,pages:usize,prior:Option<(u64,Vec<usize>)>)->AllocationGroup {
    AllocationGroup {persistent_workspace:false,reuse:prior.map(|(operation,indices)|crate::global_param::allocation_group::AllocationReuse {
        operation,branches:vec![crate::global_param::allocation_group::ReuseBranch {branch:0,indices}]}),
        aligned:false,
        branches:vec![AllocationBranch {branch:0,plan:AllocationPlan {target:f.target.clone(),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![],scratch_pages:pages, cow_copy_bytes: Vec::new()}}]}
}

#[test]
fn registered_owner_continuation_validates_reused_row_positions() {
    use crate::global_param::allocation_group::{AllocationReuse,ReuseBranch};
    let f=Fixture::new(false,false,16);
    let mut plan=scratch(&f,3,None);
    let mut second=plan.branches[0].clone();second.branch=1;second.plan.target=f.source.clone();
    plan.branches.push(second);plan.aligned=true;
    plan.reuse=Some(AllocationReuse {operation:1,branches:vec![
        ReuseBranch {branch:0,indices:vec![0]},ReuseBranch {branch:1,indices:vec![0]}]});
    plan.check_reuse_members(&[0,1]).unwrap();
    // Equal total counts, but COW would shift the reused row on only one side.
    plan.branches[1].plan.scratch_pages=2;
    plan.branches[1].plan.cow_sources=vec![(page(1),f.source.clone())];
    assert!(plan.check_reuse_members(&[0,1]).is_err());
    plan.branches[1].plan.cow_sources.clear();plan.branches[1].plan.scratch_pages=3;
    plan.reuse.as_mut().unwrap().branches.pop();assert!(plan.check_reuse_members(&[0,1]).is_err());
    // Separate groups may reuse independently, with different demand sizes.
    plan.branches[1].plan.scratch_pages=1;
    plan.counts().unwrap();
    // The actual registered owner, not the request, determines reuse membership.
    assert!(plan.check_reuse_members(&[0,1]).is_err());
    f.release();f.assert_free();
}

#[test]
fn persistent_workspace_capacity_tracks_all_owners_and_physical_borrows() {
    for file in [false,true] {
        let f=Fixture::new(false,file,16);
        let owner=f.scheduler.open_owner().unwrap();
        f.scheduler.bind_owner_resources(owner,|closed| {
            f.refs.bind_owner(owner,closed)?;Ok(Arc::new(OwnerGuard {refs:f.refs.clone(),owner}))
        }).unwrap();
        let scope=f.scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let mut plan=scratch(&f,1,None);plan.persistent_workspace=true;
        let first=f.refs.prepare_allocation_group(&f.scope,1,plan.clone()).unwrap();
        let second=f.refs.prepare_allocation_group(&scope,1,plan.clone()).unwrap();
        let replay=f.refs.prepare_allocation_group(&scope,1,plan).unwrap();
        assert!(second.ptr_eq(&replay));drop(replay);
        assert_ne!(first.branches().unwrap()[0].1.allocations().unwrap()[0].slot,
            second.branches().unwrap()[0].1.allocations().unwrap()[0].slot);
        let events=f.store.capacity_events().unwrap();
        assert!(matches!(scratch(&f,3,None).check_footprint(&events),Err(DataFlowError::Exhausted(_))));
        assert!(matches!(f.scheduler.submit_allocation_groups(f.owner,2,vec![(1,scratch(&f,3,None))],f.refs.clone()),Err(DataFlowError::Exhausted(_))));
        let ordinary=f.refs.prepare_allocation_group(&f.scope,2,scratch(&f,2,None)).unwrap();
        drop(ordinary);f.refs.release_prepared_allocation(&f.scope,2).unwrap();
        assert!(matches!(f.refs.release_prepared_allocation(&f.scope,1),Err(DataFlowError::Busy(_))));
        assert!(scratch(&f,3,None).check_footprint(&events).is_err());
        drop(first);f.refs.release_prepared_allocation(&f.scope,1).unwrap();
        scratch(&f,3,None).check_footprint(&events).unwrap();
        assert!(scratch(&f,4,None).check_footprint(&events).is_err());
        drop(second);f.refs.release_prepared_allocation(&scope,1).unwrap();
        scratch(&f,4,None).check_footprint(&events).unwrap();
        f.scheduler.release_request(owner,1).unwrap();f.refs.release_request(owner,1).unwrap();
        f.release();f.assert_free();
    }
}

#[test]
fn persistent_workspace_failed_free_keeps_capacity_charge() {
    let f=Fixture::new(false,false,16);
    let mut plan=scratch(&f,1,None);plan.persistent_workspace=true;
    drop(f.refs.prepare_allocation_group(&f.scope,1,plan).unwrap());
    f.backend.fail_free.store(true,Ordering::Release);
    f.refs.release_prepared_allocation(&f.scope,1).unwrap();
    assert_eq!(f.refs.private_quarantined_pages(),1);
    assert!(matches!(scratch(&f,4,None).check_footprint(&f.store.capacity_events().unwrap()),Err(DataFlowError::Exhausted(_))));
    f.backend.fail_free.store(false,Ordering::Release);
    omni_native_runtime::task::block_on(f.store.reap_publications()).unwrap();
    wait(||f.refs.private_reserved_pages()==0);
    assert_eq!(f.refs.private_quarantined_pages(),0);
    scratch(&f,4,None).check_footprint(&f.store.capacity_events().unwrap()).unwrap();

}

#[test]
fn persistent_workspace_rechecks_already_waiting_oversize_request() {
    let f=Fixture::new(false,false,16);
    let occupied=f.backend.local.allocate_replicas(&f.target.location,8,2).unwrap();
    submit_group(&f,2,scratch(&f,3,None)).unwrap();
    wait(||matches!(status(&f,2),TransferStatus::WaitingCapacity));
    let mut plan=scratch(&f,1,None);plan.persistent_workspace=true;
    drop(f.refs.prepare_allocation_group(&f.scope,1,plan.clone()).unwrap());
    drop(f.refs.prepare_allocation_group(&f.scope,2,plan).unwrap());
    // No slot was freed: the changed permanent ceiling itself must wake the
    // native waiter and reject an unsatisfiable request instead of hanging.
    wait(||matches!(status(&f,2),TransferStatus::Failed {quarantined:false,..}));
    f.backend.local.free_replicas(&occupied).unwrap();
    f.refs.release_prepared_allocation(&f.scope,1).unwrap();
    f.refs.release_prepared_allocation(&f.scope,2).unwrap();
    f.scheduler.release_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();
    f.release();f.assert_free();
}

#[test]
fn persistent_workspace_failed_allocation_does_not_charge_capacity() {
    let f=Fixture::new(false,false,16);
    let occupied=f.backend.local.allocate_replicas(&f.target.location,8,3).unwrap();
    let mut plan=scratch(&f,2,None);plan.persistent_workspace=true;
    assert!(matches!(f.refs.prepare_allocation_group(&f.scope,1,plan),Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_))));
    scratch(&f,4,None).check_footprint(&f.store.capacity_events().unwrap()).unwrap();
    assert_eq!(f.refs.private_reserved_pages(),0);
    f.backend.local.free_replicas(&occupied).unwrap();f.release();f.assert_free();
}

#[test]
fn persistent_workspace_cannot_reuse_or_borrow_content_pages() {
    let f=Fixture::new(false,false,16);
    let mut plan=scratch(&f,1,None);plan.persistent_workspace=true;
    drop(f.refs.prepare_allocation_group(&f.scope,1,plan.clone()).unwrap());
    assert!(matches!(f.refs.prepare_allocation_group(&f.scope,2,scratch(&f,1,Some((1,vec![0])))),Err(DataFlowError::Invalid(_))));
    plan.branches[0].plan.read_pages.expanded_mut().push(page(1));assert!(plan.counts().is_err());
    plan.branches[0].plan.read_pages.expanded_mut().clear();
    plan.branches[0].plan.cow_sources.push((page(1),f.source.clone()));assert!(plan.counts().is_err());
    f.refs.release_prepared_allocation(&f.scope,1).unwrap();f.release();f.assert_free();
}

#[test]
fn continuation_reuses_slots_and_allocates_only_delta_without_double_free() {
    for file in [false,true] {
        let f=Fixture::new(file,file,16);
        let first=f.refs.prepare_allocation_group(&f.scope,1,scratch(&f,2,None)).unwrap();
        let slots=first.branches().unwrap()[0].1.allocations().unwrap().to_vec();
        assert!(matches!(f.backend.write_replica(&slots[1],&[7;8]),Completion::Complete));
        let calls=f.backend.alloc.load(Ordering::Acquire);
        // Even a bare physical branch handle is a reader/writer lifetime.
        assert!(matches!(f.refs.prepare_allocation_group(&f.scope,2,scratch(&f,2,Some((1,vec![1])))),Err(DataFlowError::Busy(_))));
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),calls);
        drop(first);
        let next=f.refs.prepare_allocation_group(&f.scope,2,scratch(&f,2,Some((1,vec![1])))).unwrap();
        let rows=next.branches().unwrap()[0].1.allocations().unwrap();
        assert_eq!(rows[0],slots[1]);assert_eq!(f.backend.read_replica(&rows[0]).unwrap(),vec![7;8]);
        assert_eq!(f.refs.private_reserved_pages(),3,"two original slots plus one delta");
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),calls+1);
        assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
        f.refs.release_prepared_allocation(&f.scope,1).unwrap();
        let slots=rows.to_vec();drop(next);
        let calls=f.backend.alloc.load(Ordering::Acquire);
        let last=f.refs.prepare_allocation_group(&f.scope,3,scratch(&f,2,Some((2,vec![0,1])))).unwrap();
        assert_eq!(last.branches().unwrap()[0].1.allocations().unwrap(),slots);
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),calls,"no capacity growth must not allocate");
        f.refs.release_prepared_allocation(&f.scope,2).unwrap();drop(last);
        f.refs.release_prepared_allocation(&f.scope,3).unwrap();
        assert_eq!(f.refs.private_reserved_pages(),0);
        f.release();f.assert_free();
    }
}

#[test]
fn failed_continuation_preserves_predecessor_and_returns_delta() {
    let f=Fixture::new(false,false,16);
    drop(f.refs.prepare_allocation_group(&f.scope,1,scratch(&f,3,None)).unwrap());
    let occupied=f.backend.local.allocate_replicas(&f.target.location,8,1).unwrap();
    assert!(matches!(f.refs.prepare_allocation_group(&f.scope,2,scratch(&f,4,Some((1,vec![0,1,2])))),Err(DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_))));
    assert_eq!(f.refs.private_reserved_pages(),3);
    let old=f.refs.borrow_allocation_group(&f.scope,1).unwrap();assert_eq!(old.branches().unwrap()[0].1.allocations().unwrap().len(),3);drop(old);
    f.backend.local.free_replicas(&occupied).unwrap();
    let next=f.refs.prepare_allocation_group(&f.scope,2,scratch(&f,4,Some((1,vec![0,1,2])))).unwrap();
    assert_eq!(f.refs.private_reserved_pages(),4);drop(next);
    f.refs.release_prepared_allocation(&f.scope,1).unwrap();f.refs.release_prepared_allocation(&f.scope,2).unwrap();
    f.release();f.assert_free();
}

#[test]
fn closing_predecessor_during_growth_never_reopens_or_installs_successor() {
    let f=Fixture::new(false,false,16);
    drop(f.refs.prepare_allocation_group(&f.scope,1,scratch(&f,2,None)).unwrap());
    let mut plan=scratch(&f,1,Some((1,vec![1])));
    plan.branches[0].plan.cow_sources=vec![(page(1),f.source.clone())];
    f.backend.block.store(true,Ordering::Release);
    let refs=f.refs.clone();let scope=f.scope.clone();
    let worker=std::thread::spawn(move||refs.prepare_allocation_group(&scope,2,plan));
    f.entered.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(f.refs.borrow_allocation_group(&f.scope,1),Err(DataFlowError::Busy(_))));
    assert!(matches!(f.refs.release_prepared_allocation(&f.scope,1),Err(DataFlowError::Busy(_))));
    f.resume.send(()).unwrap();
    assert!(matches!(worker.join().unwrap(),Err(DataFlowError::Stale(_))));
    assert!(matches!(f.refs.borrow_allocation_group(&f.scope,1),Err(DataFlowError::Stale(_))));
    assert!(f.refs.borrow_allocation_group(&f.scope,2).is_err());
    assert_eq!(f.refs.private_reserved_pages(),2);
    f.refs.release_prepared_allocation(&f.scope,1).unwrap();f.release();f.assert_free();
}

#[test]
fn original_host_cow_topology_matrix_preserves_source_selection_and_isolation() {
    // Original Python contract: three layers, single/mirror/shards, individual
    // versus collected copies. Native request groups replace Python fences.
    // 300 layers additionally cross the real native 128-copy wave boundary.
    for layers in [3,300] {for topology in ["single","mirror","shards"] {for batched in [false,true] {
        let f=Fixture::with_capacity(false,false,2048,512);
        let second=key("second-target",false);
        f.backend.local.register_location(second.location.clone(),512,8).unwrap();
        let targets=if topology=="single" {vec![f.target.clone()]} else {vec![f.target.clone(),second.clone()]};
        let mut batches=Vec::new();
        let mut next_operation=1;
        for layer_start in (0..layers).step_by(if batched {layers} else {1}) {
            let count=if batched {layers} else {1};
            let branches=targets.iter().enumerate().map(|(index,target)| {
                let source_id=if topology=="shards" {index as u64+1} else {1};
                AllocationBranch {branch:index as u64+1,plan:AllocationPlan {target:target.clone(),page_bytes:8,
                    read_pages:vec![].into(),cow_sources:vec![(page(source_id),f.source.clone());count],scratch_pages:0, cow_copy_bytes: Vec::new()}}
            }).collect();
            let batch=f.refs.prepare_allocation_group(&f.scope,next_operation,AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches}).unwrap();
            next_operation+=1;
            for (index,(_,branch)) in batch.branches().unwrap().iter().enumerate() {
                let expected=if topology=="shards" {index as u8+1} else {1};
                for allocation in branch.allocations().unwrap() {
                    assert_eq!(f.backend.read_replica(&allocation).unwrap(),vec![expected;8],"{topology}/{batched}/{layer_start}");
                    assert!(matches!(f.backend.write_replica(&allocation,&[9;8]),Completion::Complete));
                    // Mirror's unused source1 remains distinct and unchanged too.
                    for id in [1,2] {assert_eq!(f.store.acquire(&page(id),&f.source).unwrap().read().unwrap(),vec![id as u8;8]);}
                }
            }
            batches.push(batch);
        }
        let copies=layers*targets.len();
        let expected_waves=if batched {(copies+127)/128} else {layers};
        assert_eq!(f.backend.copy.load(Ordering::Acquire),expected_waves);
        assert_eq!(f.refs.private_reserved_pages(),copies);
        f.release();assert_eq!(f.refs.private_reserved_pages(),copies,"live capabilities retain the physical group");
        drop(batches);assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.refs.held_references(),0);
        assert_eq!(f.refs.private_quarantined_pages(),0);
        for target in targets {let all=f.backend.local.allocate_replicas(&target.location,8,512).unwrap();f.backend.local.free_replicas(&all).unwrap();}
        for id in [1,2] {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,0);}
    }}}
}

#[test]
fn individual_allocation_retirement_waits_for_borrowers_and_preserves_parent_and_replay() {
    let f=Fixture::new(false,false,16);let plan=group(&f);submit_group(&f,1,plan.clone()).unwrap();prepared(&f,1);
    let batch=f.refs.borrow_allocation_group(&f.scope,1).unwrap();let branch=batch.branches().unwrap()[0].1.clone();drop(batch);
    assert!(matches!(f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs),Err(DataFlowError::Busy(_))));
    assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());assert!(f.scope.check().is_ok());
    assert_eq!(f.refs.private_reserved_pages(),4);drop(branch);
    f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs).unwrap();assert_eq!(f.refs.private_reserved_pages(),0);
    f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs).unwrap();
    submit_group(&f,1,plan.clone()).unwrap();assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
    f.scheduler.submit_allocation_groups(f.owner,1,vec![(2,plan)],f.refs.clone()).unwrap();
    wait(||f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::PreparedGroup {..})));
    assert!(f.scope.check().is_ok());assert_eq!(f.refs.private_reserved_pages(),4);
    f.scheduler.release_prepared_allocation(f.owner,1,2,&f.refs).unwrap();assert_eq!(f.refs.private_reserved_pages(),0);
}

#[test]
fn individual_retirement_cancels_unsealed_producer_but_unknown_never_fakes_release() {
    use crate::global_param::{transfers::ProducerPlan,request_refs::{RankSelection,RankComponent}};
    for exposed in [false,true] {
        let f=Fixture::new(false,false,16);submit_group(&f,1,group(&f)).unwrap();prepared(&f,1);
        let participant=RankComponent {rank:0,component:0};
        f.scheduler.submit_native_producer(f.owner,1,2,ProducerPlan {allocation_operation:1,pages:vec![],ranks:vec![RankSelection {participant,branch:10,indices:vec![0,1]}]},f.refs.clone()).unwrap();
        if exposed {
            let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
            f.scheduler.export_native_host(f.owner,1,2,participant,server).unwrap();drop(client);
            wait(||f.scheduler.poll_request(f.owner,1).unwrap().iter().any(|r|r.operation==2 && matches!(r.status,TransferStatus::Failed {quarantined:true,..})));
            assert!(matches!(f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs),Err(DataFlowError::Quarantined(_))));
            assert_eq!(f.refs.private_reserved_pages(),4);
            f.cancel();
            assert!(matches!(f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs),Err(DataFlowError::Quarantined(_))));
        } else {
            assert!(matches!(f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs),Err(DataFlowError::Busy(_))));
            wait(||f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs).is_ok());
            assert_eq!(f.refs.private_reserved_pages(),0);
        }
        if !exposed {assert!(f.scope.check().is_ok(),"retiring one allocation never cancels parent request");
            f.cancel();f.scheduler.release_prepared_allocation(f.owner,1,1,&f.refs).unwrap();}
    }
}

#[test]
fn semantic_group_over_65536_writes_reserves_once_and_rolls_back_late_io_waves() {
    const PER_POOL:usize=35_000;const TOTAL:usize=PER_POOL*2;
    for (cow_count,fail_wave) in [(1025,17),(PER_POOL,513)] {for outcome in [0,1,2] {
        let f=Fixture::with_limits(false,false,8,TOTAL,PER_POOL+2,TOTAL*8);
        f.backend.outcome.store(outcome,Ordering::Release);f.backend.outcome_wave.store(fail_wave,Ordering::Release);
        let branch=|branch,target|AllocationBranch {branch,plan:AllocationPlan {target,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![(page(1),f.source.clone());cow_count],scratch_pages:PER_POOL-cow_count, cow_copy_bytes: Vec::new()}};
        submit_group(&f,1,AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:vec![branch(0,f.target.clone()),branch(1,f.source.clone())]}).unwrap();
        wait(||matches!(status(&f,1),TransferStatus::PreparedGroup {..}|TransferStatus::Failed {..}));
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),1,"one whole-group physical admission precedes every IO wave");
        if outcome==0 {
            assert!(matches!(status(&f,1),TransferStatus::PreparedGroup {..}),"{}",serde_json::to_string(&status(&f,1)).unwrap());
            assert_eq!(f.backend.copy.load(Ordering::Acquire),(cow_count*2).div_ceil(128));
            let batch=f.refs.borrow_allocation_group(&f.scope,1).unwrap();
            for (_,branch) in batch.branches().unwrap() {let allocations=branch.allocations().unwrap();
                assert_eq!(allocations.len(),PER_POOL);for index in [0,cow_count-1] {assert_eq!(f.backend.read_replica(&allocations[index]).unwrap(),vec![1;8]);}}
            drop(batch);f.release();assert_eq!(f.refs.private_reserved_pages(),0);
        } else {
            assert_eq!(f.backend.copy.load(Ordering::Acquire),fail_wave);
            assert!(matches!(status(&f,1),TransferStatus::Failed {quarantined,..} if quarantined==(outcome==2)));
            assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
        }
        if outcome!=2 {
            wait(||f.refs.private_reserved_pages()==0);
            assert_eq!(f.backend.local.pool_usage(&f.target.location).unwrap().available,PER_POOL+2);
            assert_eq!(f.backend.local.pool_usage(&f.source.location).unwrap().available,PER_POOL);
        } else {
            assert_eq!(f.refs.private_reserved_pages(),TOTAL);assert_eq!(f.refs.private_quarantined_pages(),TOTAL);
            assert_eq!(f.scheduler.quarantined_bytes(),TOTAL*8);assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
        }
    }}
}

#[test]
fn group_installs_once_preserves_branch_order_and_shares_prefix_cow_source() {
    for target_file in [false,true] {
        let f=Fixture::new(false,target_file,16);
        f.backend.block.store(true,Ordering::Release);
        submit_group(&f,1,group(&f)).unwrap();f.entered.recv_timeout(Duration::from_secs(2)).unwrap();
        // Two COW destinations plus two duplicate prefixes pin ONE physical source.
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
        assert_eq!(f.refs.held_references(),0,"nothing installed before the whole COW wave completes");
        assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
        f.resume.send(()).unwrap();prepared(&f,1);
        let batch=f.refs.borrow_allocation_group(&f.scope,1).unwrap();
        let branches=batch.branches().unwrap();
        assert_eq!(branches.iter().map(|(id,_)|*id).collect::<Vec<_>>(),vec![10,20,30]);
        assert!(Arc::ptr_eq(&branches[1].1.read_leases().unwrap()[0],&branches[2].1.read_leases().unwrap()[0]));
        assert_eq!(f.refs.held_references(),1);assert_eq!(f.refs.private_reserved_pages(),4);
        for (_,b) in &branches[..2] {assert_eq!(f.backend.read_replica(&b.allocations().unwrap()[0]).unwrap(),vec![1;8]);}
        let distinct:HashSet<_>=branches.iter().flat_map(|(_,b)|b.allocations().unwrap())
            .map(|a|(&a.location,a.slot)).collect();assert_eq!(distinct.len(),4);
        for (_,b) in branches {b.assignment().unwrap();}
        submit_group(&f,1,group(&f)).unwrap();
        assert!(batch.ptr_eq(&f.refs.borrow_allocation_group(&f.scope,1).unwrap()));
        let mut changed=group(&f);changed.branches.swap(0,1);
        assert!(matches!(submit_group(&f,1,changed),Err(DataFlowError::Invalid(_))));
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);assert_eq!(f.backend.copy.load(Ordering::Acquire),1);
        // A live branch capability retains its physical group across cleanup.
        let consumer=branches[1].1.clone();f.cancel();assert!(batch.branches().is_err());drop(batch);
        assert!(consumer.allocations().is_err());assert_eq!(f.refs.private_reserved_pages(),4);
        drop(consumer);f.assert_free();assert_eq!(f.refs.held_references(),0);
        assert_eq!(f.backend.free.load(Ordering::Acquire),1);f.release();
    }
}

#[test]
fn group_waits_without_partial_slots_or_pins_and_wakes_on_either_pool() {
    for full_source in [false,true] {
        let f=Fixture::new(false,true,16);
        let location=if full_source {&f.source.location} else {&f.target.location};
        let held=f.backend.local.allocate_replicas(location,8,if full_source {1} else {3}).unwrap();
        // Capacity reclamation may evict an unrelated idle source page. Keep
        // that page actively leased so this test exercises a real wait.
        let unrelated_source=full_source.then(||f.store.acquire(&page(2),&f.source).unwrap());
        submit_group(&f,1,group(&f)).unwrap();wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
        assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.refs.held_references(),0);
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,0);
        for _ in 0..100 {assert!(matches!(status(&f,1),TransferStatus::WaitingCapacity));}
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);
        // Unrelated pool work proves the only worker isn't occupied by the wait.
        let other=key("other",false);f.backend.local.register_location(other.location.clone(),2,8).unwrap();
        super::scheduled::submit(&f,2,AllocationPlan {target:other,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()});
        wait(||matches!(status(&f,2),TransferStatus::Prepared {..}));
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),2,"unrelated notifications do not retry the group");
        assert!(f.scheduler.release_request(f.owner,2).unwrap());f.refs.release_request(f.owner,2).unwrap();
        f.backend.local.free_replicas(&held).unwrap();prepared(&f,1);
        drop(unrelated_source);
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),3);assert_eq!(f.backend.copy.load(Ordering::Acquire),1);
        f.release();f.assert_free();
    }
}

#[test]
fn group_capacity_wait_cancel_release_and_owner_close_never_leave_resources() {
    for end in ["cancel","release","owner"] {
        let f=Fixture::new(false,true,16);
        let held=f.backend.local.allocate_replicas(&f.source.location,8,1).unwrap();
        let unrelated_source=f.store.acquire(&page(2),&f.source).unwrap();
        submit_group(&f,1,group(&f)).unwrap();wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
        match end {"cancel"=>f.cancel(),"release"=>f.release(),_=>f.scheduler.close_owner(f.owner).unwrap()}
        wait(||!f.scheduler.active());
        f.backend.local.free_replicas(&held).unwrap();
        drop(unrelated_source);
        assert_eq!(f.backend.copy.load(Ordering::Acquire),0);assert_eq!(f.refs.held_references(),0);
        f.assert_free();assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
    }
}

#[test]
fn group_cow_cancel_release_owner_close_keep_live_io_then_free_whole_group() {
    for end in ["cancel","release","owner"] {for outcome in [0,1] {
        let f=Fixture::new(false,true,16);
        f.backend.block.store(true,Ordering::Release);f.backend.outcome.store(outcome,Ordering::Release);
        submit_group(&f,1,group(&f)).unwrap();f.entered.recv_timeout(Duration::from_secs(2)).unwrap();
        match end {"cancel"=>f.cancel(),"release"=>f.release(),_=>f.scheduler.close_owner(f.owner).unwrap()}
        assert_eq!(f.refs.private_reserved_pages(),4);
        assert!(f.backend.local.allocate_replicas(&f.source.location,8,1).is_err());
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
        assert_eq!(f.refs.held_references(),0);assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
        f.resume.send(()).unwrap();wait(||!f.scheduler.active());wait(||f.refs.private_reserved_pages()==0);
        f.assert_free();assert_eq!(f.backend.free.load(Ordering::Acquire),1);
    }}
}

#[test]
fn group_unknown_or_unwind_quarantines_all_cow_evidence_without_stopping_worker() {
    for outcome in [2,3] {
        let f=Fixture::new(false,true,16);f.backend.outcome.store(outcome,Ordering::Release);
        submit_group(&f,1,group(&f)).unwrap();wait(||matches!(status(&f,1),TransferStatus::Failed {quarantined:true,..}));
        assert_eq!(f.refs.private_reserved_pages(),4);assert_eq!(f.refs.private_quarantined_pages(),4);
        assert_eq!(f.scheduler.quarantined_bytes(),32);assert_eq!(f.refs.held_references(),0);
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
        assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
        f.cancel();assert!(!f.scheduler.release_request(f.owner,1).unwrap());
        assert!(f.backend.local.allocate_replicas(&f.source.location,8,1).is_err());
        super::scheduled::submit(&f,2,AllocationPlan {target:f.target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()});
        wait(||matches!(status(&f,2),TransferStatus::Prepared {..}));
        assert!(f.scheduler.release_request(f.owner,2).unwrap());f.refs.release_request(f.owner,2).unwrap();
        assert_eq!(f.refs.private_reserved_pages(),4);
    }
}

#[test]
fn group_aggregate_impossibility_and_bad_branch_fail_before_queue_or_allocation() {
    let f=Fixture::new(false,true,16);
    let mut cases=Vec::new();
    let mut p=group(&f);p.branches[2].branch=20;cases.push(p);
    let mut p=group(&f);p.branches[0].plan.scratch_pages=usize::MAX;cases.push(p);
    let mut p=group(&f);p.branches[1].plan.cow_sources.clear();p.branches[1].plan.scratch_pages=3;
    // Source pool needs page1 + page2 (other branch COW) + three writes.
    p.branches[0].plan.cow_sources=vec![(page(2),f.source.clone())];p.branches.pop();cases.push(p);
    let mut p=group(&f);p.branches[0].plan.target=f.source.clone();p.branches[0].plan.scratch_pages=2;cases.push(p);
    let mut p=group(&f);p.branches[2].plan.read_pages=vec![page(99)].into();cases.push(p);
    for p in cases {
        assert!(submit_group(&f,1,p).is_err());assert!(f.scheduler.poll_request(f.owner,1).unwrap().is_empty());
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);assert_eq!(f.refs.private_reserved_pages(),0);
        assert_eq!(f.refs.held_references(),0);
    }
    f.release();f.assert_free();
}

#[test]
fn concurrent_group_replays_reserve_and_copy_only_once() {
    let f=Fixture::new(false,true,16);
    std::thread::scope(|threads| {
        let calls:Vec<_>=(0..16).map(|_|threads.spawn(||submit_group(&f,1,group(&f)).unwrap())).collect();
        for call in calls {call.join().unwrap();}
    });
    prepared(&f,1);assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);assert_eq!(f.backend.copy.load(Ordering::Acquire),1);
    f.release();f.assert_free();
}

#[test]
fn group_free_between_failed_reserve_and_wait_registration_is_not_lost() {
    let f=Fixture::new(false,true,16);
    let held=f.backend.local.allocate_replicas(&f.source.location,8,1).unwrap();
    *f.backend.free_after_failure.lock()=Some(held);
    submit_group(&f,1,group(&f)).unwrap();prepared(&f,1);
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),2);
    f.release();f.assert_free();
}

#[test]
fn group_late_reference_capacity_wait_rolls_back_then_resumes_without_releasing_other_requests() {
    let f=Fixture::new(false,true,4);f.backend.block.store(true,Ordering::Release);
    submit_group(&f,1,group(&f)).unwrap();f.entered.recv_timeout(Duration::from_secs(2)).unwrap();
    let scopes=f.scheduler.request_scopes(&[(f.owner,2),(f.owner,3)]).unwrap();
    for scope in &scopes {drop(f.refs.acquire_batch(scope,&[(page(1),f.source.clone()),(page(2),f.source.clone())]).unwrap());}
    assert_eq!(f.refs.held_references(),4);
    f.resume.send(()).unwrap();wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
    assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());assert_eq!(f.refs.private_reserved_pages(),0);
    assert_eq!(f.refs.held_references(),4);
    for scope in &scopes {
        assert_eq!(f.refs.borrow_batch(scope,&[(page(1),f.source.clone())]).unwrap()[0].read().unwrap(),vec![1;8]);
    }
    f.backend.block.store(false,Ordering::Release);
    assert!(f.scheduler.release_request(f.owner,2).unwrap());
    f.refs.release_request(f.owner,2).unwrap();
    prepared(&f,1);
    assert_eq!(f.refs.held_references(),3);
    assert_eq!(f.refs.borrow_batch(&scopes[1],&[(page(1),f.source.clone())]).unwrap()[0].read().unwrap(),vec![1;8]);
    f.release();
    assert_eq!(f.refs.held_references(),2);
    assert!(f.scheduler.release_request(f.owner,3).unwrap());
    f.refs.release_request(f.owner,3).unwrap();
    f.assert_free();
}

#[test]
fn group_safe_copy_failure_rolls_back_all_branches_and_allows_new_operation() {
    let f=Fixture::new(false,true,16);f.backend.outcome.store(1,Ordering::Release);
    submit_group(&f,1,group(&f)).unwrap();wait(||matches!(status(&f,1),TransferStatus::Failed {quarantined:false,..}));
    f.assert_free();assert_eq!(f.refs.held_references(),0);assert!(f.refs.borrow_allocation_group(&f.scope,1).is_err());
    f.backend.outcome.store(0,Ordering::Release);submit_group(&f,2,group(&f)).unwrap();prepared(&f,2);
    assert!(f.scheduler.release_request(f.owner,2).unwrap());f.refs.release_request(f.owner,2).unwrap();
    f.release();f.assert_free();
}

#[test]
fn group_failed_free_retains_all_backing_and_record_charge() {
    let f=Fixture::new(false,true,16);submit_group(&f,1,group(&f)).unwrap();prepared(&f,1);
    f.backend.fail_free.store(true,Ordering::Release);f.release();
    assert_eq!(f.refs.private_reserved_pages(),4);assert_eq!(f.refs.private_quarantined_pages(),4);
    assert_eq!(f.refs.held_references(),0);
    assert!(f.backend.local.allocate_replicas(&f.source.location,8,1).is_err());
    assert!(f.backend.local.allocate_replicas(&f.target.location,8,3).is_err());
}

#[test]
fn group_mixed_page_sizes_and_read_only_branches_preserve_slices_and_accounting() {
    let f=Fixture::new(false,true,16);let wide=key("history",false);
    f.backend.local.register_location(wide.location.clone(),2,16).unwrap();
    let p=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:vec![
        AllocationBranch {branch:8,plan:AllocationPlan {target:f.source.clone(),page_bytes:8,
            read_pages:vec![page(1)].into(),cow_sources:vec![],scratch_pages:0, cow_copy_bytes: Vec::new()}},
        AllocationBranch {branch:16,plan:AllocationPlan {target:wide,page_bytes:16,
            read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()}},
        AllocationBranch {branch:32,plan:AllocationPlan {target:f.target.clone(),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![(page(1),f.source.clone())],scratch_pages:0, cow_copy_bytes: Vec::new()}},
    ]};
    submit_group(&f,1,p).unwrap();prepared(&f,1);
    let batch=f.refs.borrow_allocation_group(&f.scope,1).unwrap();let branches=batch.branches().unwrap();
    assert!(branches[0].1.allocations().unwrap().is_empty());
    assert_eq!(branches[1].1.allocations().unwrap()[0].bytes,16);
    assert_eq!(f.backend.read_replica(&branches[2].1.allocations().unwrap()[0]).unwrap(),vec![1;8]);
    assert_eq!(f.refs.private_reserved_pages(),2);assert_eq!(f.refs.held_references(),1);
    drop(batch);f.release();f.assert_free();
}

#[test]
fn group_pure_read_has_no_physical_alloc_copy_or_free() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new(false,true,16);
    drop(f.store.initialize(&page(3),&f.target,&[3;8]).await.unwrap());
    let p=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:[&f.source,&f.target].into_iter().enumerate().map(|(id,key)|
        AllocationBranch {branch:id as u64,plan:AllocationPlan {target:key.clone(),page_bytes:8,
            read_pages:vec![page(if id==0 {1} else {3});2].into(),cow_sources:vec![],scratch_pages:0, cow_copy_bytes: Vec::new()}}).collect()};
    submit_group(&f,1,p).unwrap();prepared(&f,1);
    assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.refs.held_references(),2);
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);assert_eq!(f.backend.copy.load(Ordering::Acquire),0);
    f.release();assert_eq!(f.backend.free.load(Ordering::Acquire),0);
    f.store.evict(&page(3),&f.target).await.unwrap();f.assert_free();
}) }

#[test]
fn large_group_reserves_once_copies_in_bounded_waves_and_installs_once() {
    let f=Fixture::with_capacity(false,true,2048,512);
    let plan=AllocationGroup {persistent_workspace:false,reuse:None,aligned:false,branches:vec![
        AllocationBranch {branch:1,plan:AllocationPlan {target:f.target.clone(),page_bytes:8,
            read_pages:vec![].into(),cow_sources:vec![(page(1),f.source.clone());300],scratch_pages:0, cow_copy_bytes: Vec::new()}},
        AllocationBranch {branch:2,plan:AllocationPlan {target:f.source.clone(),page_bytes:8,
            read_pages:vec![page(2)].into(),cow_sources:vec![],scratch_pages:300, cow_copy_bytes: Vec::new()}},
    ]};
    let batch=f.refs.prepare_allocation_group(&f.scope,1,plan).unwrap();
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);
    assert_eq!(f.backend.copy.load(Ordering::Acquire),3);
    assert_eq!(f.refs.private_reserved_pages(),600);
    for allocation in batch.branches().unwrap()[0].1.allocations().unwrap() {
        assert_eq!(f.backend.read_replica(allocation).unwrap(),vec![1;8]);
    }
    drop(batch);f.release();assert_eq!(f.refs.private_reserved_pages(),0);
    let target=f.backend.local.allocate_replicas(&f.target.location,8,512).unwrap();
    f.backend.local.free_replicas(&target).unwrap();
    assert_eq!(f.backend.free.load(Ordering::Acquire),1);
}

#[test]
fn later_cow_wave_safe_failure_rolls_back_all_and_unknown_retains_whole_charge() {
    for outcome in [1,2,3] {
        let f=Fixture::with_capacity(false,false,1024,512);
        f.backend.outcome.store(outcome,Ordering::Release);f.backend.outcome_wave.store(2,Ordering::Release);
        let plan=AllocationPlan {target:f.target.clone(),page_bytes:8,read_pages:vec![].into(),
            cow_sources:vec![(page(1),f.source.clone());300],scratch_pages:0, cow_copy_bytes: Vec::new()};
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||f.refs.prepare_allocation(&f.scope,1,plan)));
        assert!(result.is_err() || result.unwrap().is_err());
        assert_eq!(f.backend.copy.load(Ordering::Acquire),2);
        assert_eq!(f.refs.held_references(),0);
        if outcome==1 {
            assert_eq!(f.refs.private_reserved_pages(),0);
            let all=f.backend.local.allocate_replicas(&f.target.location,8,512).unwrap();
            f.backend.local.free_replicas(&all).unwrap();
        } else {
            assert_eq!(f.refs.private_reserved_pages(),300);assert_eq!(f.refs.private_quarantined_pages(),300);
            assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
            let independent=f.backend.local.allocate_replicas(&f.target.location,8,212).unwrap();
            f.backend.local.free_replicas(&independent).unwrap();
        }
    }
}
