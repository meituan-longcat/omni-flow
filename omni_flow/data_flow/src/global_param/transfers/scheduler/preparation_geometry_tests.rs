//! Full original-lock oracle; these tests do not replace the method with merge-only work.
use super::*;
use crate::{global_param::{local_transport::LocalTransport,replicas::AllocationPlan,request_refs::{GlobalRequestRefs,RankComponent}},memory::{Location,StorageMedium},Transport};
use std::{sync::{Arc,Barrier},time::{Duration,Instant},hint::black_box};
struct Fixture {scheduler:PhysicalTransfers,refs:Arc<GlobalRequestRefs>,owner:OwnerToken,backend:Arc<LocalTransport>,target:ReplicaKey,requests:usize,allocations:usize,slots:usize}
impl Fixture {
    fn new(requests:usize,allocations:usize,slots:usize)->Self {
        let backend=Arc::new(LocalTransport::default());let target=ReplicaKey {layout:"geometry".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"geometry".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(target.location.clone(),requests*allocations*slots+8,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend.clone()));let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:2,capacity:1024,reserved_demand:1,max_records:8192,max_active_bytes:64*1024*1024,aging_ms:100}).unwrap();
        let owner=scheduler.open_owner().unwrap();let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,8192,requests*allocations*slots+8,store).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        for request in 1..=requests as u64 {
            let plans=(1..=allocations as u64).map(|operation|(operation,AllocationPlan {target:target.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:slots, cow_copy_bytes: Vec::new()})).collect();
            scheduler.submit_allocation_request(owner,request,plans,refs.clone()).unwrap();
            let operations=(1..=allocations as u64).collect::<Vec<_>>();
            let reports=omni_native_runtime::task::block_on(scheduler.wait_request_selected(owner,request,&operations)).unwrap();
            assert!(reports.iter().all(|row|matches!(row.status,TransferStatus::Prepared {..})),"fixture allocation request={request}: {reports:?}");
        }
        Self {scheduler,refs,owner,backend,target,requests,allocations,slots}
    }
    fn rows(&self,request:u64)->Vec<PublicationSlotRange> {
        (1..=self.allocations as u64).flat_map(|operation|(0..self.slots).map(move |index|PublicationSlotRange {
            allocation:PublicationAllocation {request,operation},participant:RankComponent {rank:0,component:0},branch:0,index,
            range:PublicationRange {domain:PublicationDomain {kind:PublicationKind::Kv,resource:"kv".into(),component:"k".into(),rank:0,
                identity:Some(PublicationIdentity::Request {owner_id:self.owner.id,owner_epoch:self.owner.epoch,request,context:100})},start:index as u64*4,end:index as u64*4+4}})).collect()
    }
    fn snapshot(&self,request:u64)->Vec<Vec<PublicationSlotRange>> {
        let state=self.scheduler.shared.state.lock();(1..=self.allocations as u64).map(|operation|{
            let id=operation_job(&state,self.owner,request,operation).unwrap();state.jobs[&id].publication_slots.clone()
        }).collect()
    }
    fn clear(&self) {let mut state=self.scheduler.shared.state.lock();for request in 1..=self.requests as u64 {for operation in 1..=self.allocations as u64 {
        let id=operation_job(&state,self.owner,request,operation).unwrap();state.jobs.get_mut(&id).unwrap().publication_slots.clear();
    }}}
    fn finish(&self) {for request in 1..=self.requests as u64 {self.scheduler.release_request(self.owner,request).unwrap();omni_native_runtime::task::block_on(self.scheduler.wait_request_released(self.owner,request)).unwrap();}
        assert_eq!(self.backend.pool_usage(&self.target.location).unwrap().available,self.requests*self.allocations*self.slots+8);
    }
}
fn outcome(result:Result<()>)->String {format!("{result:?}")}
#[test]
fn grouped_geometry_preserves_order_duplicates_layout_identity_and_atomic_errors() {
    let f=Fixture::new(1,2,8);let mut rows=f.rows(1);
    rows.push(rows[1].clone());let mut layout=rows[0].clone();layout.participant.component=1;layout.range.domain.component="v".into();rows.push(layout);
    f.scheduler.bind_preparation_geometry(f.owner,1,rows.clone()).unwrap();let expected=f.snapshot(1);f.clear();
    f.scheduler.bind_preparation_geometry_runlength(f.owner,1,rows.clone()).unwrap();assert_eq!(f.snapshot(1),expected);
    for row in &mut rows {row.range.domain.identity=None;row.range.start+=1;}
    f.scheduler.bind_preparation_geometry(f.owner,1,rows.clone()).unwrap();let updated=f.snapshot(1);
    f.clear();f.scheduler.bind_preparation_geometry_runlength(f.owner,1,f.rows(1)).unwrap();
    // Preserve the second layout from the original seed too.
    let mut seed=f.rows(1);let mut layout=seed[0].clone();layout.participant.component=1;layout.range.domain.component="v".into();seed.push(layout);
    f.scheduler.bind_preparation_geometry_runlength(f.owner,1,seed).unwrap();
    f.scheduler.bind_preparation_geometry_runlength(f.owner,1,rows).unwrap();assert_eq!(f.snapshot(1),updated);
    let mut stale=f.rows(1)[0].clone();stale.allocation.operation=999;
    let mut invalid=f.rows(1)[1].clone();invalid.range.end=invalid.range.start;
    for rows in [vec![stale.clone(),invalid.clone()],vec![invalid.clone(),stale.clone()],vec![f.rows(1)[0].clone(),stale]] {
        let before=f.snapshot(1);let expected=outcome(f.scheduler.bind_preparation_geometry(f.owner,1,rows.clone()));
        assert_eq!(outcome(f.scheduler.bind_preparation_geometry_runlength(f.owner,1,rows)),expected);assert_eq!(f.snapshot(1),before);
    }
    f.scheduler.cancel_request(f.owner,1).unwrap();let before=f.snapshot(1);
    assert_eq!(outcome(f.scheduler.bind_preparation_geometry_runlength(f.owner,1,f.rows(1))),outcome(f.scheduler.bind_preparation_geometry(f.owner,1,f.rows(1))));
    assert_eq!(f.snapshot(1),before);f.finish();
}
#[test]
fn grouped_geometry_rejects_released_allocation_without_committing_valid_sibling() {
    let f=Fixture::new(1,2,4);let seed=f.rows(1);
    f.scheduler.bind_preparation_geometry_runlength(f.owner,1,seed.clone()).unwrap();
    f.scheduler.release_prepared_allocation(f.owner,1,2,&f.refs).unwrap();
    let before=f.snapshot(1);let mut rows=seed;for row in &mut rows {row.range.start+=1;}
    let expected=outcome(f.scheduler.bind_preparation_geometry(f.owner,1,rows.clone()));
    assert!(expected.contains("Stale"));
    assert_eq!(outcome(f.scheduler.bind_preparation_geometry_runlength(f.owner,1,rows)),expected);
    assert_eq!(f.snapshot(1),before);f.finish();
}
#[test]
#[ignore="exclusive benchmark: real allocation jobs and full scheduler-lock binding, six paired rounds"]
fn preparation_geometry_grouped_lockful_matrix() {
    fn cpu()->u128 {unsafe {let mut t=std::mem::zeroed::<libc::timespec>();assert_eq!(libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t),0);t.tv_sec as u128*1_000_000_000+t.tv_nsec as u128}}
    for concurrency in [1usize,64] {for allocations in [1usize,4,64] {for total_slots in [1usize,4,64,1024] {
        if allocations>total_slots {continue;}let slots=total_slots/allocations;
        let f=Fixture::new(concurrency,allocations,slots);
        let expected=(1..=concurrency as u64).map(|request|{f.scheduler.bind_preparation_geometry(f.owner,request,f.rows(request)).unwrap();f.snapshot(request)}).collect::<Vec<_>>();
        for interleaved in [false,true] {for existing in [false,true] {for round in 0usize..7 {for arm in [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]][round.saturating_sub(1)] {
            f.clear();if existing {for request in 1..=concurrency as u64 {f.scheduler.bind_preparation_geometry(f.owner,request,f.rows(request)).unwrap();}}
            let gate=Barrier::new(concurrency+1);
            std::thread::scope(|threads| {
                let handles=(1..=concurrency as u64).map(|request|{let f=&f;let gate=&gate;threads.spawn(move || {
                    let mut rows=f.rows(request);if interleaved {rows.sort_by_key(|r|(r.index,r.allocation.operation));}gate.wait();let start=Instant::now();let began=cpu();
                    // One real full method call; input clone is identical in both arms.
                    if arm==2 {f.scheduler.bind_preparation_geometry_runlength(f.owner,request,black_box(rows)).unwrap();}
                    else if arm==1 {f.scheduler.bind_preparation_geometry_map(f.owner,request,black_box(rows)).unwrap();}
                    else {f.scheduler.bind_preparation_geometry(f.owner,request,black_box(rows)).unwrap();}
                    let cpu=cpu()-began;let wall=start.elapsed().as_nanos();
                    (wall,cpu)
                })}).collect::<Vec<_>>();let start=Instant::now();gate.wait();let samples=handles.into_iter().map(|h|h.join().unwrap()).collect::<Vec<_>>();
                let wall=start.elapsed().as_nanos();
                for request in 1..=concurrency as u64 {assert_eq!(black_box(f.snapshot(request)),expected[request as usize-1]);}
                if round!=0 {println!("geometry_bind c={concurrency} allocations={allocations} total_slots={total_slots} slots_per_allocation={slots} existing={existing} interleaved={interleaved} round={round} arm={arm} calls_per_thread=1 batch_wall_ns={wall} per_thread_wall_cpu_ns={samples:?}");}
            });
        }}}}f.finish();
    }}}
}

#[test]
fn runlength_geometry_matches_map_and_original_for_interleaved_revisits() {
    let f=Fixture::new(1,4,8);
    for interleaved in [false,true] {
        let mut rows=f.rows(1);
        if interleaved {rows.sort_by_key(|r|(r.index,r.allocation.operation));}
        assert_eq!(rows.windows(2).filter(|pair|pair[0].allocation.operation!=pair[1].allocation.operation).count(),if interleaved {31} else {3});
        rows.push(rows[0].clone());
        f.clear();f.scheduler.bind_preparation_geometry(f.owner,1,rows.clone()).unwrap();let expected=f.snapshot(1);
        f.clear();f.scheduler.bind_preparation_geometry_map(f.owner,1,rows.clone()).unwrap();assert_eq!(f.snapshot(1),expected);
        f.clear();f.scheduler.bind_preparation_geometry_runlength(f.owner,1,rows).unwrap();assert_eq!(f.snapshot(1),expected);
    }
    f.finish();
}

// These fixtures never create a session or enable LLM session retention. The
// capability is an ordinary registered allocation and per-invocation context.
impl Fixture {
    fn rebind_context(&self,request:u64,width:usize)->PublicationContextRef {
        let identity=PublicationIdentity::Request {owner_id:self.owner.id,owner_epoch:self.owner.epoch,request,context:100};
        let domains=(0..width).map(|i|PublicationDomain {kind:if i%3==0 {PublicationKind::History}else{PublicationKind::Kv},
            resource:format!("registered-{i}"),component:format!("component-{i}"),rank:0,identity:Some(identity.clone())}).collect::<Vec<_>>();
        let rows=(1..=self.allocations as u64).flat_map(|operation|domains.iter().flat_map(move|domain|(0..self.slots).map(move|index|
            PublicationSlotRange {allocation:PublicationAllocation {request,operation},participant:RankComponent {rank:0,component:0},branch:0,index,
                range:PublicationRange {domain:domain.clone(),start:index as u64*4,end:index as u64*4+4}}))).collect::<Vec<_>>();
        self.scheduler.bind_preparation_geometry(self.owner,request,rows).unwrap();
        let scope=self.scheduler.request_scopes(&[(self.owner,request)]).unwrap().remove(0);
        let reference=self.scheduler.register_publication_context(scope,100,PublicationContextDeclaration {
            lanes:vec![PublicationLane {lane:0,domains}],allocations:(1..=self.allocations as u64).map(|operation|PublicationAllocation {request,operation}).collect()}).unwrap().reference();
        // Use the real attachment constructor and original request operation
        // ledger. Empty selections model deferred preparation geometry capture.
        let mut state=self.scheduler.shared.state.lock();
        for operation in 1..=self.allocations as u64 {
            let allocation=PublicationAllocation {request,operation};
            let attachment=prepare_producer_attachment_locked(&state,PublicationProducerBinding {reference,submission_lanes:vec![0]},allocation,vec![]).unwrap();
            let id=operation_job(&state,self.owner,request,operation).unwrap();commit_attachment_locked(&mut state,id,attachment);
        }
        reference
    }
    fn captured(&self,request:u64)->Vec<Vec<PublicationSlotRange>> {
        let state=self.scheduler.shared.state.lock();(1..=self.allocations as u64).map(|operation| {
            let id=operation_job(&state,self.owner,request,operation).unwrap();state.jobs[&id].publication_context.as_ref().unwrap().slots.clone()
        }).collect()
    }
    fn reset_capture(&self,request:u64) {
        let previous={let mut state=self.scheduler.shared.state.lock();(1..=self.allocations as u64).map(|operation| {
            let id=operation_job(&state,self.owner,request,operation).unwrap();std::mem::take(&mut state.jobs.get_mut(&id).unwrap().publication_context.as_mut().unwrap().slots)
        }).collect::<Vec<_>>()};
        drop(previous);
    }
}
#[test]
fn registered_layout_rebind_matches_frozen_projection_capture_and_failures_without_sessions() {
    for (allocations,pages,width) in [(1,1,1),(2,4,2),(3,17,27),(3,49,96)] {
        let f=Fixture::new(1,allocations,pages);let reference=f.rebind_context(1,width);let base=f.snapshot(1);
        let mut selected=(1..=allocations as u64).rev().map(|operation|PublicationAllocation {request:1,operation}).collect::<Vec<_>>();
        selected.push(selected[0]); // preserve duplicate input capture semantics
        f.scheduler.reference_rebind_existing_slot_ranges(f.owner,1,reference,&selected).unwrap();let expected=f.captured(1);
        assert_eq!(f.snapshot(1),base);f.reset_capture(1);
        f.scheduler.rebind_existing_slot_ranges(f.owner,1,reference,&selected).unwrap();assert_eq!(f.captured(1),expected);assert_eq!(f.snapshot(1),base);
        f.scheduler.rebind_existing_slot_ranges(f.owner,1,reference,&selected).unwrap();assert_eq!(f.captured(1),expected);
        let mut invalid=selected.clone();invalid.push(PublicationAllocation {request:1,operation:999});
        let before=f.captured(1);
        assert_eq!(outcome(f.scheduler.rebind_existing_slot_ranges(f.owner,1,reference,&invalid)),
            outcome(f.scheduler.reference_rebind_existing_slot_ranges(f.owner,1,reference,&invalid)));
        assert_eq!(f.captured(1),before);assert_eq!(f.snapshot(1),base);
        f.scheduler.seal_publication_lane(reference,0,false).unwrap();
        assert_eq!(outcome(f.scheduler.rebind_existing_slot_ranges(f.owner,1,reference,&selected)),
            outcome(f.scheduler.reference_rebind_existing_slot_ranges(f.owner,1,reference,&selected)));
        assert_eq!(f.captured(1),before);assert_eq!(f.snapshot(1),base);f.finish();
    }
}
#[test]
fn registered_layout_rebind_preserves_partial_extent_updates_and_order_without_sessions() {
    for allocations in [1usize,3] {
        let f=Fixture::new(1,allocations,17);let reference=f.rebind_context(1,3);
        let selected=(1..=allocations as u64).rev().map(|operation|PublicationAllocation {request:1,operation}).collect::<Vec<_>>();
        for generation in 0..12usize {
            // Use the real allocation layout writer, including duplicates,
            // partial extents and changing update order. Rebind must observe
            // the current layout rather than an earlier invocation's rows.
            let mut updates=f.snapshot(1).into_iter().flatten().enumerate().filter_map(|(ordinal,mut row)| {
                if (ordinal+generation)%3!=0 {return None;}
                row.range.start=row.index as u64*4+(generation%2) as u64;
                row.range.end=row.index as u64*4+4-(generation%3==0) as u64;
                Some(row)
            }).collect::<Vec<_>>();
            if generation%2==0 {updates.reverse();}
            updates.push(updates[0].clone());
            f.scheduler.bind_preparation_geometry(f.owner,1,updates).unwrap();
            let current=f.snapshot(1);assert!(current.iter().flatten().all(|row|row.range.domain.identity.is_none()));
            f.reset_capture(1);
            f.scheduler.reference_rebind_existing_slot_ranges(f.owner,1,reference,&selected).unwrap();
            let expected=f.captured(1);assert_eq!(f.snapshot(1),current);
            f.reset_capture(1);
            f.scheduler.rebind_existing_slot_ranges(f.owner,1,reference,&selected).unwrap();
            assert_eq!(f.snapshot(1),current);assert_eq!(f.captured(1),expected);
        }
        f.finish();
    }
}
#[test]
#[ignore="exclusive real-registry CPU/lock benchmark; no session policy or GPU/IO speed claim"]
fn registered_layout_rebind_local_matrix() {
    for concurrency in [1usize,32] {for (pages,width) in [(1usize,1usize),(17,96),(49,96)] {
        let f=Fixture::new(concurrency,1,pages);
        let references=(1..=concurrency as u64).map(|request|f.rebind_context(request,width)).collect::<Vec<_>>();
        let expected=(1..=concurrency as u64).zip(&references).map(|(request,reference)| {
            f.scheduler.reference_rebind_existing_slot_ranges(f.owner,request,*reference,&[PublicationAllocation {request,operation:1}]).unwrap();f.captured(request)
        }).collect::<Vec<_>>();
        for round in 0..5 {for optimized in if round%2==0 {[false,true]}else{[true,false]} {
            let gate=Arc::new(Barrier::new(concurrency+1));
            std::thread::scope(|scope| {
                let f=&f;let references=&references;
                let handles=(0..concurrency).map(|i| {let gate=gate.clone();scope.spawn(move|| {
                    let request=i as u64+1;gate.wait();let mut elapsed=0u128;
                    for _ in 0..20 {
                        f.reset_capture(request);let begin=Instant::now();
                        if optimized {f.scheduler.rebind_existing_slot_ranges(f.owner,request,references[i],&[PublicationAllocation {request,operation:1}]).unwrap();}
                        else {f.scheduler.reference_rebind_existing_slot_ranges(f.owner,request,references[i],&[PublicationAllocation {request,operation:1}]).unwrap();}
                        elapsed+=begin.elapsed().as_nanos();
                    }
                    elapsed/20
                })}).collect::<Vec<_>>();
                let begin=Instant::now();gate.wait();let values=handles.into_iter().map(|handle|handle.join().unwrap()).collect::<Vec<_>>();
                let elapsed=begin.elapsed().as_nanos();
                for (i,expected) in expected.iter().enumerate() {assert_eq!(f.captured(i as u64+1),*expected);}
                println!("registered_layout_rebind concurrency={concurrency} pages={pages} domains={width} round={round} optimized={optimized} batch_wall_ns={elapsed} ns_per_call={values:?}");
            });
        }}
        f.finish();
    }}
}
