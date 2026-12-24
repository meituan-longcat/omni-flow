//! Whole-prefix + writes, sharing the physical scheduler and reader inventory.
use super::*;
use super::scheduled::{wait,status,submit};
use crate::global_param::{allocation_plan::PageAllocationIntent,transfers::TransferStatus};

fn plan(f:&Fixture)->AllocationPlan {
    AllocationPlan::from_intent(&page(0),f.source.clone(),f.source.clone(),8,
        &PageAllocationIntent {read_page_ids:vec![1],cow_source_page_id:Some(2),private_pages:1,cow_valid_bytes:None}).unwrap()
}

#[test]
fn forgotten_allocation_inventory_requires_real_drain_and_remains_bounded() {
    let f=Fixture::new(false,false,8);
    let scratch=AllocationPlan {target:f.target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()};
    for operation in 1..=600 {
        let allocation=f.refs.prepare_allocation(&f.scope,operation,scratch.clone()).unwrap();
        assert!(matches!(f.refs.forget_retired_allocation(&f.scope,operation),Err(DataFlowError::Busy(_))));
        assert!(matches!(f.refs.release_prepared_allocation(&f.scope,operation),Err(DataFlowError::Busy(_))));
        assert!(matches!(f.refs.forget_retired_allocation(&f.scope,operation),Err(DataFlowError::Busy(_))));
        drop(allocation);
        f.refs.release_prepared_allocation(&f.scope,operation).unwrap();
        f.refs.forget_retired_allocation(&f.scope,operation).unwrap();
        f.refs.forget_retired_allocation(&f.scope,operation).unwrap();
        assert_eq!(f.refs.private_reserved_pages(),0);
        assert!(f.refs.owner(f.owner).unwrap().lock().requests[&1].allocations.is_empty());
    }
    assert!(f.scope.check().is_ok());
}

#[test]
fn prefix_and_writes_install_together_replay_and_share_existing_request_readers() { omni_native_runtime::task::block_on(async {
    for file in [false,true] {
        let f=Fixture::new(file,false,8);
        f.refs.acquire_batch(&f.scope,&[(page(1),f.source.clone())]).unwrap();
        let mut p=plan(&f);p.read_pages.expanded_mut().push(page(1));
        std::thread::scope(|threads| {
            let calls:Vec<_>=(0..8).map(|_|threads.spawn(||submit(&f,1,p.clone()))).collect();
            for call in calls {call.join().unwrap();}
        });
        wait(||matches!(status(&f,1),TransferStatus::Prepared {read_pages:2,pages:2,..}));
        let batch=f.refs.borrow_allocation(&f.scope,1).unwrap();let assignment=batch.assignment().unwrap();
        assert_eq!(batch.target().unwrap(),&f.source);assert_eq!(assignment.read_slots.len(),2);
        assert_eq!(assignment.read_slots[0],assignment.read_slots[1]);
        assert_ne!(assignment.cow_slot.unwrap(),assignment.read_slots[0]);
        assert_eq!(assignment.private_slots.len(),1);assert_eq!(f.refs.held_references(),1);
        let ready=f.refs.borrow_batch(&f.scope,&[(page(1),f.source.clone())]).unwrap();
        assert!(Arc::ptr_eq(&ready[0],&batch.read_leases().unwrap()[0]));drop(ready);
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
        assert_eq!(f.backend.alloc.load(Ordering::Acquire),1);assert_eq!(f.backend.copy.load(Ordering::Acquire),1);
        assert_eq!(batch.read_leases().unwrap()[0].read().unwrap(),vec![1;8]);
        assert_eq!(f.backend.read_replica(&batch.allocations().unwrap()[0]).unwrap(),vec![2;8]);
        assert!(f.store.evict(&page(1),&f.source).await.is_err());
        f.release();assert!(batch.assignment().is_err());assert!(batch.read_leases().is_err());
        assert_eq!(f.refs.held_references(),1);assert_eq!(f.refs.private_reserved_pages(),2);
        drop(batch);assert_eq!(f.refs.held_references(),0);f.assert_free();
    }
}) }

#[test]
fn missing_prefix_and_safe_cow_failure_never_install_partial_reads_or_writes() {
    let f=Fixture::new(false,true,8);
    f.refs.acquire_batch(&f.scope,&[(page(2),f.source.clone())]).unwrap();
    let mut missing=plan(&f);missing.read_pages.expanded_mut().push(page(99));missing.scratch_pages=0;
    assert!(matches!(f.refs.prepare_allocation(&f.scope,1,missing),Err(DataFlowError::NotFound(_))));
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);assert_eq!(f.refs.held_references(),1);
    f.backend.outcome.store(1,Ordering::Release);
    assert!(matches!(f.refs.prepare_allocation(&f.scope,1,plan(&f)),Err(DataFlowError::Transfer(_))));
    assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.refs.held_references(),1);
    assert!(f.refs.borrow_batch(&f.scope,&[(page(1),f.source.clone())]).is_err());
    assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,0);
    assert_eq!(f.store.snapshot(&page(2)).unwrap()[0].readers,1);
    assert!(f.refs.borrow_allocation(&f.scope,1).is_err());
    f.backend.outcome.store(0,Ordering::Release);
    submit(&f,1,plan(&f));wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));
    f.release();assert_eq!(f.refs.held_references(),0);f.assert_free();
}

#[test]
fn capacity_wait_drops_only_temporary_prefix_refs_and_retry_installs_whole_result() {
    let f=Fixture::new(false,true,8);
    f.refs.acquire_batch(&f.scope,&[(page(2),f.source.clone())]).unwrap();
    let occupied=f.backend.local.allocate_replicas(&f.source.location,8,1).unwrap();
    submit(&f,1,plan(&f));wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
    assert_eq!(f.refs.private_reserved_pages(),0);assert_eq!(f.refs.held_references(),1);
    assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,0);
    assert_eq!(f.store.snapshot(&page(2)).unwrap()[0].readers,1);
    assert!(f.refs.borrow_batch(&f.scope,&[(page(1),f.source.clone())]).is_err());
    f.backend.local.free_replicas(&occupied).unwrap();
    wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));assert_eq!(f.refs.held_references(),2);
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),2);
    f.release();assert_eq!(f.refs.held_references(),0);f.assert_free();
}

#[test]
fn prefix_cancel_release_or_owner_loss_during_cow_never_installs_a_late_result() { omni_native_runtime::task::block_on(async {
    for file in [false,true] {for mode in ["cancel","release","owner"] {
        let f=Fixture::new(file,false,8);f.backend.block.store(true,Ordering::Release);
        submit(&f,1,plan(&f));f.entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(f.refs.borrow_batch(&f.scope,&[(page(1),f.source.clone())]).is_err());
        for id in [1,2] {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,1);}
        match mode {"cancel"=>f.cancel(),"release"=>f.release(),_=>f.scheduler.close_owner(f.owner).unwrap()}
        for id in [1,2] {assert!(f.store.evict(&page(id),&f.source).await.is_err());}
        f.resume.send(()).unwrap();wait(||!f.scheduler.active());
        assert!(f.refs.borrow_allocation(&f.scope,1).is_err());assert_eq!(f.refs.held_references(),0);
        f.assert_free();
    }}
}) }

#[test]
fn concurrent_ready_acquire_is_reused_and_late_reference_capacity_wait_rolls_back_writes() {
    for quota_failure in [false,true] {
        let f=Fixture::new(false,true,1);let mut p=plan(&f);p.scratch_pages=0;
        f.backend.block.store(true,Ordering::Release);submit(&f,1,p);
        f.entered.recv_timeout(Duration::from_secs(2)).unwrap();
        let other=f.scheduler.request_scopes(&[(f.owner,2)]).unwrap().remove(0);
        // A competing request can consume the last reference record while COW
        // runs. A same-request acquire instead contributes exactly the same Arc.
        let scope=if quota_failure {&other} else {&f.scope};
        f.refs.acquire_batch(scope,&[(page(1),f.source.clone())]).unwrap();
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,2);
        f.resume.send(()).unwrap();
        if quota_failure {
            wait(||matches!(status(&f,1),TransferStatus::WaitingCapacity));
            assert_eq!(f.refs.private_reserved_pages(),0);
            assert!(f.refs.borrow_batch(&f.scope,&[(page(1),f.source.clone())]).is_err());
            assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);
            assert_eq!(f.refs.held_references(),1);
            f.backend.block.store(false,Ordering::Release);
            f.scheduler.release_request(f.owner,2).unwrap();
            f.refs.release_request(f.owner,2).unwrap();
        }
        wait(||matches!(status(&f,1),TransferStatus::Prepared {..}));
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,1);assert_eq!(f.refs.held_references(),1);
        f.release();f.scheduler.release_request(f.owner,2).unwrap();f.refs.release_request(f.owner,2).unwrap();
        assert_eq!(f.refs.held_references(),0);f.assert_free();
    }
}

#[test]
fn readonly_prefix_exceeding_io_batch_size_preserves_order_and_never_allocates() { omni_native_runtime::task::block_on(async {
    let f=Fixture::with_capacity(false,false,512,304);
    for id in 3..=300 {drop(f.store.initialize(&page(id),&f.source,&[3;8]).await.unwrap());}
    let mut pages:Vec<_>=(1..=300).map(page).collect();pages.extend([page(1),page(2)]);
    let plan=AllocationPlan {target:f.source.clone(),page_bytes:8,read_pages:pages.into(),cow_sources:vec![],scratch_pages:0, cow_copy_bytes: Vec::new()};
    submit(&f,1,plan);wait(||matches!(status(&f,1),TransferStatus::Prepared {read_pages:302,pages:0,..}));
    let batch=f.refs.borrow_allocation(&f.scope,1).unwrap();let assignment=batch.assignment().unwrap();
    assert_eq!(assignment.read_slots.len(),302);assert_eq!(assignment.read_slots[0],assignment.read_slots[300]);
    assert!(batch.allocations().unwrap().is_empty());assert!(assignment.writable_slots().is_empty());
    assert_eq!(f.refs.held_references(),300);assert_eq!(f.refs.private_reserved_pages(),0);
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);assert_eq!(f.backend.copy.load(Ordering::Acquire),0);
    f.release();drop(batch);assert_eq!(f.refs.held_references(),0);
    for id in 1..=300 {assert_eq!(f.store.snapshot(&page(id)).unwrap()[0].readers,0);}
}) }

#[test]
fn impossible_combined_footprint_fails_before_queue_or_allocation() {
    let f=Fixture::new(false,true,8);let mut p=plan(&f);p.scratch_pages=2;
    // Three writable pages fit separately; read + COW source + writes do not.
    assert!(matches!(f.scheduler.submit_allocation_request(f.owner,1,vec![(1,p)],f.refs.clone()),Err(DataFlowError::Exhausted(_))));
    assert_eq!(f.backend.alloc.load(Ordering::Acquire),0);assert_eq!(f.refs.held_references(),0);
    assert!(!f.scheduler.active());f.release();f.assert_free();
}

#[test]
fn unknown_cow_retains_dma_sources_but_not_uninstalled_unrelated_prefix() { omni_native_runtime::task::block_on(async {
    let f=Fixture::new(false,true,8);f.backend.outcome.store(2,Ordering::Release);
    submit(&f,1,plan(&f));wait(||matches!(status(&f,1),TransferStatus::Failed {quarantined:true,..}));
    assert_eq!(f.refs.held_references(),0);assert_eq!(f.refs.private_quarantined_pages(),2);
    assert_eq!(f.scheduler.quarantined_bytes(),16);
    assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,0);
    assert_eq!(f.store.snapshot(&page(2)).unwrap()[0].readers,1);
    f.cancel();assert!(f.refs.borrow_allocation(&f.scope,1).is_err());
    f.store.evict(&page(1),&f.source).await.unwrap();assert!(f.store.evict(&page(2),&f.source).await.is_err());
    assert!(!f.scheduler.release_request(f.owner,1).unwrap());
    assert_eq!(f.refs.private_reserved_pages(),2);
}) }

#[test]
#[ignore = "local allocation preparation benchmark; run without model CI"]
fn large_prefix_allocation_preparation_benchmark() { omni_native_runtime::task::block_on(async {
    let f=Fixture::with_capacity(false,false,16384,6020);
    for id in 3..=6016 {drop(f.store.initialize(&page(id),&f.source,&[3;8]).await.unwrap());}
    let items=(1..=6016).map(|id|(page(id),f.source.clone())).collect::<Vec<_>>();
    for wave in items.chunks(256) {f.refs.acquire_batch(&f.scope,wave).unwrap();}
    for cow in [false,true] {for trial in 0..3 {
        let plan=AllocationPlan {target:f.source.clone(),page_bytes:8,
            read_pages:items.iter().map(|(p,_)|p.clone()).collect(),
            cow_sources:if cow {vec![items[0].clone()]}else{vec![]},scratch_pages:1, cow_copy_bytes: Vec::new()};
        let mut elapsed=0.0;
        for iteration in 0..8 {
            let operation=1+(cow as u64)*100+(trial*8+iteration) as u64;
            let input=plan.clone();let began=std::time::Instant::now();
            let allocation=f.refs.prepare_allocation(&f.scope,operation,input).unwrap();
            elapsed+=began.elapsed().as_secs_f64()*1000.0;
            assert_eq!(allocation.assignment().unwrap().read_slots.len(),6016);
            drop(allocation);f.refs.release_prepared_allocation(&f.scope,operation).unwrap();
            f.refs.forget_retired_allocation(&f.scope,operation).unwrap();
        }
        eprintln!("large_prefix_allocation cow={cow} trial={trial} mean_ms={:.3}",elapsed/8.0);
    }}
    f.release();assert_eq!(f.refs.held_references(),0);assert_eq!(f.refs.private_reserved_pages(),0);
    for (p,_) in items {assert_eq!(f.store.snapshot(&p).unwrap()[0].readers,0);}
}) }

#[test]
fn retained_prefix_export_uses_original_read_quota_and_survives_cancel_until_fence() {
    for unknown in [false,true] {
        let f=Fixture::new(false,false,8);
        let group=f.refs.prepare_allocation_group(&f.scope,71,plan(&f).into()).unwrap();
        let selection=RankSelection {participant:RankComponent {rank:3,component:2},branch:0,indices:vec![0]};
        assert!(group.retain_read_ranges(&[]).is_err());
        assert!(group.retain_read_ranges(&[RankSelection {indices:vec![1],..selection.clone()}]).is_err());
        assert!(group.retain_read_ranges(&[selection.clone(),selection.clone()]).is_err());
        let frozen=group.retain_read_ranges(&[selection]).unwrap();
        assert_eq!(frozen.rows().len(),1);
        assert_eq!(frozen.row(0).unwrap().participant,RankComponent {rank:3,component:2});
        assert_eq!(frozen.row(0).unwrap().replica,&f.source);
        assert_eq!(frozen.row(0).unwrap().immutable_identity,Some(&page(1)));
        let branch=&group.branches[0].1;
        assert!(std::ptr::eq(frozen.row(0).unwrap().immutable_identity.unwrap(),branch.read_identity(0).unwrap()));
        assert!(std::ptr::eq(frozen.row(0).unwrap().allocation,branch.reads.lease_at(0).unwrap().allocation()));
        assert!(std::ptr::eq(frozen.row(0).unwrap().replica,branch.reads.lease_at(0).unwrap().replica_key()));
        let original=group.branches().unwrap()[0].1.read_leases().unwrap()[0].read().unwrap();
        assert_eq!(f.backend.read_replica(&frozen.row(0).unwrap().allocation).unwrap(),original);
        assert_eq!(f.refs.held_references(),1,"snapshot must reuse the original charged reader");
        let mut read=frozen.retain(&[0]).unwrap();
        assert!(read.uses_store(&f.store));
        read.arm().unwrap();read.fenced();read.arm().unwrap();
        f.release();
        assert!(frozen.retain(&[0]).is_err(),"cancelled source cannot grant new readers");
        drop(frozen);drop(group);
        assert_eq!(f.refs.held_references(),1,"in-flight export keeps original quota after cancellation");
        if !unknown {read.fenced();}
        drop(read);
        assert_eq!(f.refs.held_references(),usize::from(unknown));
        assert_eq!(f.store.snapshot(&page(1)).unwrap()[0].readers,u32::from(unknown));
        if !unknown {f.assert_free();}
    }
}

#[test]
fn export_staged_sources_verifies_exact_prefix_alignment_and_rejects_partial_offset() {
    let f = Fixture::with_capacity(false, false, 32, 16);
    let plan = AllocationPlan {
        target: f.source.clone(),
        page_bytes: 8,
        read_pages: vec![page(1)].into(),
        cow_sources: vec![],
        scratch_pages: 2,
        cow_copy_bytes: Vec::new(),
    };
    let group = f.refs.prepare_allocation_group(&f.scope, 90, plan.into()).unwrap();
    // 1. Exact sequence starting at prefix page(1), followed by new write pages (2, 3):
    //    exports read descriptor for page(1) and staged write slots for page(2) and page(3).
    let exact = f
        .refs
        .export_staged_sources_for_pages(f.scope.owner(), f.scope.request(), &[page(1), page(2), page(3)], None)
        .unwrap();
    assert_eq!(exact.len(), 3);
    assert!(exact.contains_key(&page(1)));
    assert!(exact.contains_key(&page(2)));
    assert!(exact.contains_key(&page(3)));

    // 2. Partial/chunked slice omitting prefix page(1) must NOT mis-index write slot 0
    //    as page(2) or read slot 0 as page(2): returns empty safely.
    let misaligned = f
        .refs
        .export_staged_sources_for_pages(f.scope.owner(), f.scope.request(), &[page(2), page(3)], None)
        .unwrap();
    assert!(misaligned.is_empty(), "misaligned partial slice must never fabricate wrong slot mapping");

    // 2b. Explicit logical `page_offset = Some(1)` exports write slots 0 and 1
    //     for delta chunk pages [page(2), page(3)] with exact slot coordinates.
    let offset_export = f
        .refs
        .export_staged_sources_for_pages_at(
            f.scope.owner(),
            f.scope.request(),
            &[page(2), page(3)],
            None,
            Some(1),
        )
        .unwrap();
    assert_eq!(offset_export.len(), 2);
    assert_eq!(offset_export[&page(2)], exact[&page(2)]);
    assert_eq!(offset_export[&page(3)], exact[&page(3)]);

    // 3. Releasing prepared allocation clears staged source retentions immediately.
    drop(group);
    f.refs.release_prepared_allocation(&f.scope, 90).unwrap();
    assert!(f.store.staged_source_bytes(&page(2), &f.source).is_none());
    f.release();
    f.assert_free();
}

#[test]
fn canonical_coordinates_follow_original_prefix_and_cow_not_selection_order() {
    let f=Fixture::with_capacity(false,false,32,16);
    let mut input=plan(&f);
    // Repeated immutable content still occupies distinct logical positions.
    input.read_pages=vec![page(2),page(1),page(2)].into();
    let group=f.refs.prepare_allocation_group(&f.scope,81,input.into()).unwrap();
    let allocation=&group.branches().unwrap()[0].1;
    let assignment=allocation.assignment().unwrap();
    assert_eq!(assignment.read_slots[0],assignment.read_slots[2]);
    assert_eq!(allocation.canonical_read_position(2).unwrap(),Some(2));
    assert_eq!(allocation.canonical_write_position(0).unwrap(),Some(3),"COW tail follows full prefix");
    assert_eq!(allocation.canonical_write_position(1).unwrap(),Some(4),"scratch follows COW tail");
    assert!(allocation.canonical_read_position(3).is_err());
    assert!(allocation.canonical_write_position(2).is_err());
    let rows=group.retain_read_ranges(&[RankSelection {participant:RankComponent {rank:0,component:0},
        branch:0,indices:vec![2,0]}]).unwrap();
    assert_eq!(rows.rows().map(|r|(r.index,r.canonical_position)).collect::<Vec<_>>(),
        vec![(2,Some(2)),(0,Some(0))]);
    drop(rows);drop(group);f.release();f.assert_free();
}

#[test]
fn multiple_cow_seams_do_not_claim_contiguous_coordinates() {
    let f=Fixture::with_capacity(false,false,32,16);
    let mut input=plan(&f);input.cow_sources.push((page(1),f.source.clone()));
    let group=f.refs.prepare_allocation_group(&f.scope,82,input.into()).unwrap();
    let allocation=&group.branches().unwrap()[0].1;
    assert!(allocation.assignment().is_err());
    assert_eq!(allocation.canonical_read_position(0).unwrap(),None);
    assert_eq!(allocation.canonical_write_position(1).unwrap(),None);
    let rows=group.retain_read_ranges(&[RankSelection {participant:RankComponent {rank:0,component:0},
        branch:0,indices:vec![0]}]).unwrap();
    assert_eq!(rows.row(0).unwrap().canonical_position,None);
    drop(rows);drop(group);f.release();f.assert_free();
}

#[test]
fn retained_identity_comes_from_complete_original_plan_not_numeric_page_id() {
    let f=Fixture::with_capacity(false,false,32,16);
    let mut identities=vec![page(1)];
    for (field,value) in [("revision","other-r"),("schema","other-s"),("component","other-c")] {
        let mut identity=page(1);
        match field {"revision"=>identity.revision=value.into(),"schema"=>identity.schema=value.into(),_=>identity.component=value.into()}
        let held=omni_native_runtime::task::block_on(f.store.initialize(&identity,&f.source,&[3;8])).unwrap();
        drop(held);identities.push(identity);
    }
    let mut input=plan(&f);input.read_pages=identities.clone().into();
    let group=f.refs.prepare_allocation_group(&f.scope,83,input.into()).unwrap();
    let rows=group.retain_read_ranges(&[RankSelection {participant:RankComponent {rank:0,component:0},
        branch:0,indices:vec![3,1,0,2]}]).unwrap();
    for (row,index) in rows.rows().zip([3,1,0,2]) {
        assert_eq!(row.immutable_identity,Some(&identities[index]));
        assert_eq!(row.index,index);
        assert_eq!(row.canonical_position,Some(index));
        let wire=crate::service::remote::FrozenRangeDescriptor::from(row);
        assert_eq!(serde_json::to_value(&row).unwrap(),serde_json::to_value(&wire).unwrap(),
            "original source job authentication must include full immutable identity");
        let mut forged=wire.clone();forged.immutable_identity=Some(page(1));
        if index!=0 {assert_ne!(serde_json::to_vec(&row).unwrap(),serde_json::to_vec(&forged).unwrap());}
        let mut absent=wire;absent.immutable_identity=None;
        assert_ne!(serde_json::to_vec(&row).unwrap(),serde_json::to_vec(&absent).unwrap());
    }
    drop(rows);drop(group);f.release();f.assert_free();
}

#[test]
fn mixed_landing_retains_original_read_quota_until_its_physical_fence() {
    for unknown in [false,true] {
        let f=Fixture::with_capacity(false,false,32,16);
        let group=f.refs.prepare_allocation_group(&f.scope,84,plan(&f).into()).unwrap();
        assert!(group.prepare_mixed_landing_targets(&f.scope,[(0,0,true),(0,0,true)].into_iter()).is_err());
        assert!(group.prepare_mixed_landing_targets(&f.scope,[(0,1,true)].into_iter()).is_err());
        // This fixture has no physical private-range retention API; the real
        // Host TE suite covers mixed writes. Here isolate original read quota.
        let mut landing=group.prepare_mixed_landing_targets(&f.scope,[(0,0,true)].into_iter()).unwrap();
        assert_eq!(landing.reused_identity(0),Some(&page(1)));
        assert_eq!(landing.reused_identity(1),None);
        let branch=&group.branches[0].1;
        assert!(std::ptr::eq(landing.reused_identity(0).unwrap(),branch.read_identity(0).unwrap()));
        let (key,allocation)=landing.physical_targets().next().unwrap();
        assert!(std::ptr::eq(key,branch.reads.lease_at(0).unwrap().replica_key()));
        assert!(std::ptr::eq(allocation,branch.reads.lease_at(0).unwrap().allocation()));
        assert_eq!(f.refs.held_references(),1,"landing borrows the original quota");
        landing.arm().unwrap();f.release();drop(group);
        assert_eq!(f.refs.held_references(),1);
        if !unknown {landing.fenced();}
        drop(landing);
        assert_eq!(f.refs.held_references(),usize::from(unknown),"unknown IO cannot free immutable read quota");
        if !unknown {f.assert_free();}
    }
}

#[test]
fn staged_write_sequence_assembles_macro_blocks_across_chunked_prefill_batches() {
    let f = Fixture::with_capacity(false, false, 16, 16);
    let mut input = plan(&f);
    input.read_pages = vec![page(1)].into();
    input.cow_sources = vec![];
    input.scratch_pages = 7;
    let group = f.refs.prepare_allocation_group(&f.scope, 85, input.into()).unwrap();
    let branch = &group.branches[0].1;
    // Chunk 1 stages write positions [1..4) (read_len=1 + 3 writes = 4 pages).
    let seq1 = branch.record_staged_write_sequence(&[(1, 101), (2, 102), (3, 103)]);
    assert_eq!(seq1, vec![1, 101, 102, 103]);
    assert_eq!(
        crate::global_param::replicas::macro_page::complete_macro_blocks(&seq1, 4).len(),
        1
    );
    // Out-of-order Chunk 3 stages positions [6..8) before [4..6): contiguous
    // prefix remains 4 until the gap [4..6) is filled.
    let seq2 = branch.record_staged_write_sequence(&[(6, 106), (7, 107)]);
    assert_eq!(seq2, vec![1, 101, 102, 103]);
    // Chunk 2 fills [4..6), completing the second 4-page macro block [4..8).
    let seq3 = branch.record_staged_write_sequence(&[(4, 104), (5, 105)]);
    assert_eq!(seq3, vec![1, 101, 102, 103, 104, 105, 106, 107]);
    let blocks = crate::global_param::replicas::macro_page::complete_macro_blocks(&seq3, 4);
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].1, 103);
    assert_eq!(blocks[1].1, 107);
    drop(group);
    f.release();
    f.assert_free();
}
