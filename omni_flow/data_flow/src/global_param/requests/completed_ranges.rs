//! Completed native sources retain original reservations and slot selections.
//! Descriptors are borrowed projections, not a second physical ownership table.
use super::*;
use crate::memory::Allocation;

#[derive(Clone,Copy,Debug,serde::Serialize)]
pub struct CompletedRequestRange<'a> {
    pub participant:RankComponent,
    pub branch:u64,
    pub index:usize,
    #[serde(skip_serializing_if="Option::is_none")]
    pub canonical_position:Option<usize>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub immutable_identity:Option<&'a crate::global_param::replicas::PageIdentity>,
    pub replica:&'a ReplicaKey,
    pub allocation:&'a Allocation,
}
pub struct CompletedRequestRanges {
    scope:Arc<RequestScope>,
    reservations:Vec<(u64,crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>)>,
    // Participant, original reservation position, slot index. Source kind is
    // uniform: either completed private writes or immutable prefix readers.
    selected:Vec<(RankComponent,usize,usize)>,
    readonly:bool,
}
impl RequestRankWrites {
    pub(crate) fn freeze_for_transfer(&mut self)->Result<Arc<CompletedRequestRanges>> {
        if self.adopted || self.poll()!=Poll::Ready(ProducerOutcome::Complete) {
            return Err(DataFlowError::Busy("frozen ranges require complete uncancelled native rank coverage".into()));
        }
        let scope=self.members[0].reservation.scope.clone();scope.check()?;
        let mut selected=Vec::new();let mut reservations:Vec<(u64,crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>)>=Vec::new();
        for member in &self.members {
            member.reservation.writes.check_publishable()?;
            let branch=match reservations.iter().position(|(id,_)|*id==member.branch) {
                Some(position)=>position,
                None=>{reservations.push((member.branch,member.reservation.clone()));reservations.len()-1},
            };
            for index in &member.indices {
                member.reservation.canonical_write_position(*index)?;
                member.reservation.allocations()?.get(*index)
                    .ok_or_else(||DataFlowError::Stale("completed private slot absent".into()))?;
                selected.push((member.participant,branch,*index));
            }
        }
        self.adopted=true;
        for member in &mut self.members {member.write.lock().native.release_completed_pins();}
        Ok(Arc::new(CompletedRequestRanges {scope,reservations,selected,readonly:false}))
    }
}
impl PreparedAllocationGroup {
    /// Only immutable prefix rows installed by the original allocation. This
    /// grants no private writer completion and publishes no cache entry.
    pub(crate) fn retain_read_ranges(&self,selections:&[RankSelection])->Result<Arc<CompletedRequestRanges>> {
        self.scope.check()?;
        if selections.is_empty() || selections.len()>crate::types::MAX_MODEL_COMPONENTS {
            return Err(DataFlowError::Invalid("retained read component coverage bound".into()));
        }
        let mut selected=Vec::new();let mut reservations:Vec<(u64,crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>)>=Vec::new();
        let mut seen=HashSet::new();
        for selection in selections {
            let reservation=&self.branches.iter().find(|(branch,_)|*branch==selection.branch)
                .ok_or_else(||DataFlowError::Invalid("retained read branch absent".into()))?.1;
            let branch=match reservations.iter().position(|(id,_)|*id==selection.branch) {
                Some(position)=>position,
                None=>{reservations.push((selection.branch,reservation.clone()));reservations.len()-1},
            };
            for index in &selection.indices {
                if selected.len()>=65536 || !seen.insert((selection.branch,*index)) {
                    return Err(DataFlowError::Invalid("retained read selection bound/duplicate".into()));
                }
                reservation.reads.lease_at(*index).ok_or_else(||DataFlowError::Invalid("retained read index absent".into()))?;
                reservation.read_identity(*index).ok_or_else(||DataFlowError::Stale("original read identity absent".into()))?;
                reservation.canonical_read_position(*index)?;
                selected.push((selection.participant,branch,*index));
            }
        }
        if selected.is_empty() {return Err(DataFlowError::Invalid("retained read selection empty".into()));}
        Ok(Arc::new(CompletedRequestRanges {scope:self.scope.clone(),reservations,selected,readonly:true}))
    }

    /// Retain a pre-publish subset of private write slots for one completed
    /// production stage (layer group) gated by a CUDA-Graph-friendly monotonic
    /// `StageStepCounter`.
    ///
    /// Unlike `RequestRankWrites::freeze_for_transfer`, this does NOT mark the
    /// rank writes as adopted or retire the terminal producer fence: physical
    /// slot release and cache publication still require the terminal fence.
    pub(crate) fn retain_stage_write_ranges(
        &self,
        selections: &[RankSelection],
        stage_fence: &crate::global_param::transfers::StageStepCounter,
        stage_id: u32,
    ) -> Result<Arc<CompletedRequestRanges>> {
        self.scope.check()?;
        if !stage_fence.is_stage_ready(stage_id) {
            return Err(DataFlowError::Busy(
                "production stage has not completed on compute stream".into(),
            ));
        }
        if selections.is_empty() || selections.len() > crate::types::MAX_MODEL_COMPONENTS {
            return Err(DataFlowError::Invalid(
                "staged write component coverage bound".into(),
            ));
        }
        let mut selected = Vec::new();
        let mut reservations: Vec<(
            u64,
            crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>,
        )> = Vec::new();
        let mut seen = HashSet::new();
        for selection in selections {
            let reservation = &self
                .branches
                .iter()
                .find(|(branch, _)| *branch == selection.branch)
                .ok_or_else(|| DataFlowError::Invalid("staged write branch absent".into()))?
                .1;
            let branch_idx = match reservations.iter().position(|(id, _)| *id == selection.branch) {
                Some(position) => position,
                None => {
                    reservations.push((selection.branch, reservation.clone()));
                    reservations.len() - 1
                }
            };
            for index in &selection.indices {
                if selected.len() >= 65536 || !seen.insert((selection.branch, *index)) {
                    return Err(DataFlowError::Invalid(
                        "staged write selection bound/duplicate".into(),
                    ));
                }
                reservation.canonical_write_position(*index)?;
                reservation
                    .allocations()?
                    .get(*index)
                    .ok_or_else(|| DataFlowError::Stale("staged private write slot absent".into()))?;
                selected.push((selection.participant, branch_idx, *index));
            }
        }
        if selected.is_empty() {
            return Err(DataFlowError::Invalid(
                "staged write selection empty".into(),
            ));
        }
        Ok(Arc::new(CompletedRequestRanges {
            scope: self.scope.clone(),
            reservations,
            selected,
            readonly: false,
        }))
    }
}
impl CompletedRequestRanges {
    pub(crate) fn row(&self,position:usize)->Option<CompletedRequestRange<'_>> {
        let &(participant,branch,index)=self.selected.get(position)?;
        let (branch,reservation)=&self.reservations[branch];
        let (canonical_position,immutable_identity,replica,allocation)=if self.readonly {
            let lease=reservation.reads.lease_at(index).expect("validated read lease");
            (reservation.canonical_read_position(index).expect("validated read slot"),reservation.read_identity(index),
                lease.replica_key(),lease.allocation())
        } else {
            (reservation.canonical_write_position(index).expect("validated private slot"),None,
                &reservation.target,&reservation.writes.descriptors()[reservation.range.start+index])
        };
        Some(CompletedRequestRange {participant,branch:*branch,index,canonical_position,immutable_identity,replica,allocation})
    }
    pub(crate) fn rows(&self)->impl ExactSizeIterator<Item=CompletedRequestRange<'_>>+DoubleEndedIterator {
        (0..self.selected.len()).map(|index|self.row(index).unwrap())
    }
    pub(crate) fn check_scope(&self,scope:&Arc<RequestScope>)->Result<()> {
        scope.check()?;
        if !Arc::ptr_eq(&self.scope,scope) {return Err(DataFlowError::Stale("frozen producer scope differs".into()));}
        Ok(())
    }
    pub(crate) fn retain(self:&Arc<Self>,indices:&[usize])->Result<CompletedRangeRead> {
        self.scope.check()?;
        if indices.is_empty() || indices.len()>256 || indices.iter().copied().collect::<HashSet<_>>().len()!=indices.len() {
            return Err(DataFlowError::Invalid("frozen source selection bounds".into()));
        }
        if indices.iter().any(|index|*index>=self.selected.len()) {
            return Err(DataFlowError::Invalid("frozen source row absent".into()));
        }
        let mut private=std::collections::BTreeMap::<usize,Vec<usize>>::new();let mut read_leases=Vec::new();
        for position in indices {
            let (_,branch,index)=self.selected[*position];
            let reservation=&self.reservations[branch].1;
            if self.readonly {
                let lease=reservation.reads.ref_at(index).expect("validated read ref");lease.validate_read()?;read_leases.push(lease);
            } else {private.entry(branch).or_default().push(index);}
        }
        let mut retention=Vec::with_capacity(private.len());
        for (branch,indices) in private {
            let reservation=&self.reservations[branch].1;
            retention.push(reservation.writes.retain_request_range(reservation.range.clone(),&indices)?);
        }
        Ok(CompletedRangeRead {io:RequestIoRetention::new(retention,read_leases),source:self.clone(),indices:indices.to_vec()})
    }
}
/// Original job IO references plus selection order; no copied descriptors.
pub struct CompletedRangeRead {
    io:RequestIoRetention,
    source:Arc<CompletedRequestRanges>,
    indices:Vec<usize>,
}
impl CompletedRangeRead {
    pub(crate) fn check_scope(&self,scope:&Arc<RequestScope>)->Result<()> {self.source.check_scope(scope)}
    pub(crate) fn validate_read(&self)->Result<()> {self.source.scope.check()?;self.io.validate_read()}
    pub(crate) fn rows(&self)->impl ExactSizeIterator<Item=CompletedRequestRange<'_>>+DoubleEndedIterator {
        self.indices.iter().map(|index|self.source.row(*index).unwrap())
    }
    pub(crate) fn uses_store(&self,store:&ReplicaStore)->bool {
        self.source.reservations.iter().all(|(_,reservation)|reservation.writes.uses_store(store))
    }
    pub(crate) fn arm(&mut self)->Result<()> {self.source.scope.check()?;self.io.arm()}
    pub(crate) fn fenced(&mut self) {self.io.fenced();}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Transport,global_param::{local_transport::LocalTransport,request_refs::GlobalRequestRefs,
        replicas::AllocationPlan},memory::{Location,StorageMedium,ImportedHostWrite}};
    use std::{os::unix::net::UnixStream,sync::atomic::AtomicBool,time::{Duration,Instant}};
    #[test]
    fn frozen_private_ranges_require_all_actual_rank_fences_and_never_publish() {
        for unknown in [false,true] {
            let backend=Arc::new(LocalTransport::default());
            let target=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"private-source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            backend.register_location(target.location.clone(),2,8).unwrap();
            let store=Arc::new(ReplicaStore::new(backend.clone()));
            let refs=Arc::new(GlobalRequestRefs::new(1,16,store.clone()).unwrap());
            let owner=crate::lifecycle::OwnerToken {epoch:1,id:1};
            let closed=Arc::new(AtomicBool::new(false));refs.bind_owner(owner,closed.clone()).unwrap();
            let scope=Arc::new(RequestScope::new(owner,1,closed));
            let group=refs.prepare_allocation_group(&scope,1,AllocationPlan {target:target.clone(),page_bytes:8,
                read_pages:vec![].into(),cow_sources:vec![],scratch_pages:2, cow_copy_bytes: Vec::new()}.into()).unwrap();
            let mut writes=group.prepare_rank_writes(vec![
                RankSelection {participant:RankComponent {rank:0,component:0},branch:0,indices:vec![1]},
                RankSelection {participant:RankComponent {rank:1,component:0},branch:0,indices:vec![0]}]).unwrap();
            let mut hosts=Vec::new();
            for rank in 0..2 {
                let (server,client)=UnixStream::pair().unwrap();
                let descriptor=writes.export_host(RankComponent {rank,component:0},server).unwrap();
                hosts.push(unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap());
            }
            assert!(writes.freeze_for_transfer().is_err());
            unsafe {hosts[0].close().unwrap();}
            assert!(writes.freeze_for_transfer().is_err(),"first rank cannot prove the second rank completed");
            unsafe {hosts[1].close().unwrap();}
            let deadline=Instant::now()+Duration::from_secs(5);
            while writes.poll()!=Poll::Ready(ProducerOutcome::Complete) {assert!(Instant::now()<deadline);std::thread::yield_now();}
            let frozen=writes.freeze_for_transfer().unwrap();
            assert_eq!(frozen.reservations.len(),1,"two ranks retain their shared original branch only once");
            assert_eq!(frozen.reservations[0].0,0);
            assert!(frozen.reservations[0].1.ptr_eq(&group.branches[0].1));
            assert!(writes.freeze_for_transfer().is_err(),"one native proof cannot hand off twice");
            assert!(frozen.rows().all(|row|row.immutable_identity.is_none()),"private completed ranges must not claim published content identity");
            assert_eq!(frozen.row(0).unwrap().index,1);assert_eq!(frozen.row(0).unwrap().participant.rank,0);
            assert_eq!(frozen.row(1).unwrap().index,0);assert_eq!(frozen.row(1).unwrap().participant.rank,1);
            assert!(std::ptr::eq(frozen.row(0).unwrap().allocation,&group.branches[0].1.allocations().unwrap()[1]));
            assert!(std::ptr::eq(frozen.row(0).unwrap().replica,&group.branches[0].1.target));
            frozen.check_scope(&scope).unwrap();
            let other=Arc::new(RequestScope::new(owner,1,Arc::new(AtomicBool::new(false))));
            assert!(frozen.check_scope(&other).is_err());
            assert!(frozen.retain(&[0,0]).is_err());assert!(frozen.retain(&[2]).is_err());
            let mut read=frozen.retain(&[1]).unwrap();
            assert_eq!(read.rows().next().unwrap().index,0);
            assert!(std::ptr::eq(read.rows().next().unwrap().allocation,frozen.row(1).unwrap().allocation),"selected rows borrow the original descriptor");
            let reverse=frozen.retain(&[1,0]).unwrap();
            assert_eq!(reverse.rows().len(),2);
            assert_eq!(reverse.io.allocations.len(),1,"one physical retention per original branch");
            assert!(reverse.rows().zip([1,0]).all(|(row,index)|std::ptr::eq(row.allocation,frozen.row(index).unwrap().allocation)));
            assert!(std::ptr::eq(reverse.rows().next_back().unwrap().allocation,frozen.row(0).unwrap().allocation));drop(reverse);
            read.arm().unwrap();
            backend.read_replica(&read.rows().next().unwrap().allocation).unwrap();read.fenced();
            read.arm().unwrap(); // completed staging then remote export reuse the same pin
            scope.cancel();assert!(frozen.retain(&[0]).is_err());
            assert_eq!(frozen.rows().map(|row|row.index).collect::<Vec<_>>(),vec![1,0]);
            assert!(read.arm().is_err(),"cancelled metadata projection cannot authorize another IO");
            refs.release_request(owner,1).unwrap();drop(frozen);drop(group);drop(writes);drop(hosts);
            assert_eq!(backend.pool_usage(&target.location).unwrap().available,0,"source IO retains original allocation");
            if !unknown {read.fenced();}
            drop(read);
            // The original PrivateBatch frees its group atomically. One
            // quarantined read therefore retains that whole original batch;
            // this borrowed capability must not add partial-free authority.
            assert_eq!(backend.pool_usage(&target.location).unwrap().available,if unknown {0}else{2});
            assert_eq!(refs.private_quarantined_pages(),if unknown {2}else{0});
        }
    }

    #[test]
    fn retain_stage_write_ranges_gates_on_stage_step_counter_and_keeps_private_ownership() {
        let backend = Arc::new(LocalTransport::default());
        let target = ReplicaKey {
            layout: "rows".into(),
            location: Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "staged-source".into(),
                storage: StorageMedium::Host {
                    numa: None,
                    pinned: false,
                },
            },
        };
        backend.register_location(target.location.clone(), 2, 8).unwrap();
        let store = Arc::new(ReplicaStore::new(backend.clone()));
        let refs = Arc::new(GlobalRequestRefs::new(1, 16, store.clone()).unwrap());
        let owner = crate::lifecycle::OwnerToken { epoch: 1, id: 1 };
        let closed = Arc::new(AtomicBool::new(false));
        refs.bind_owner(owner, closed.clone()).unwrap();
        let scope = Arc::new(RequestScope::new(owner, 1, closed));
        let group = refs
            .prepare_allocation_group(
                &scope,
                1,
                AllocationPlan {
                    target: target.clone(),
                    page_bytes: 8,
                    read_pages: vec![].into(),
                    cow_sources: vec![],
                    scratch_pages: 2,
                    cow_copy_bytes: Vec::new(),
                }
                .into(),
            )
            .unwrap();
        let fence = crate::global_param::transfers::StageStepCounter::new(2, 0).unwrap();
        let selection = vec![RankSelection {
            participant: RankComponent {
                rank: 0,
                component: 0,
            },
            branch: 0,
            indices: vec![0],
        }];
        assert!(matches!(
            group.retain_stage_write_ranges(&selection, &fence, 0),
            Err(DataFlowError::Busy(_))
        ));
        fence.signal_stage_completed(0).unwrap();
        let staged = group
            .retain_stage_write_ranges(&selection, &fence, 0)
            .unwrap();
        assert_eq!(staged.rows().len(), 1);
        assert!(staged.row(0).unwrap().immutable_identity.is_none());
        assert!(matches!(
            group.retain_stage_write_ranges(&selection, &fence, 1),
            Err(DataFlowError::Busy(_))
        ));
        let mut read = staged.retain(&[0]).unwrap();
        read.arm().unwrap();
        scope.cancel();
        refs.release_request(owner, 1).unwrap();
        drop(staged);
        drop(group);
        assert_eq!(backend.pool_usage(&target.location).unwrap().available, 0);
        read.fenced();
        drop(read);
        assert_eq!(backend.pool_usage(&target.location).unwrap().available, 2);
    }
}
